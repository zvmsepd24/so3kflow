"""EDM (Karras et al. 2022) on orientation fields, with three diffusion states:

  mixture   the nine cubic harmonics f(q) (so3.py), scaled to sigma_data 0.5, with the mixture head below
  euler     three Bunge angles in the cubic fundamental zone (euler.py), plain EDM head
  rogsh     three ROGSH coefficients (rogsh.py), plain EDM head, read back with their inversion

Mixture head: the clean estimate is a mixture of valid orientations, D = SCALE sum_i w_i f(q_i). Per pixel the
network writes k quaternions (normalised) and k logits (softmax). Every component is an orientation, so a decided
pixel (one weight near 1) lies exactly on the embedded manifold, and the sample is read off as the winning
component's orientation, with no decoder. An undecided pixel is a blend inside the convex hull of the manifold, where
the best denoiser's output (a posterior mean) lies. f is invariant under the crystal symmetry, so any of the 48
quaternions of an orientation serves, and with k >= 4 components can hand over across the cuts that any single
continuous choice of representative must have.

Training: fresh synthetic fields at every step, each used once; EDM preconditioning; log-normal noise levels
(optionally truncated to the sampler's range); EDM2's learned per-level loss weighting; EMA with ramp-up. At milestones
(log-spaced, then every 10^6 fields) the EMA model samples `--fields` fields, which are saved and measured
(measures.py).

    python -m so3kflow.edm train --out runs/mixture --head mix --rep harm
    python -m so3kflow.edm train --out runs/euler --head plain --rep euler
"""
import argparse
import collections
import copy
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import euler, rogsh
from .measures import measures
from .so3 import Cubic, FastEmbed
from .synth import Twins
from .unet import TimeEmbed, UNet

SD = .5                                          # sigma_data
SCALE = .5                                       # embedding (unit RMS per channel) -> sigma_data


def cap_memory(dev, fraction=.85):
    """Raise out-of-memory instead of letting the process grow past this share of the GPU's memory."""
    if str(dev).startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(fraction)


class FieldEDM(nn.Module):
    """head 'plain': D = c_skip x + c_out F (rep 'euler' or 'rogsh'). head 'mix': the mixture head (rep 'harm')."""

    def __init__(self, width=128, depth=2, patch=2, head='mix', k=4, rep='harm'):
        super().__init__()
        assert (head == 'mix') == (rep == 'harm'), 'the mixture head writes into the harmonics; euler and rogsh are plain'
        self.head, self.k, self.rep = head, k, rep
        self.nc = 9 if rep == 'harm' else 3
        self.clean = False                                        # rogsh: their cleaning before the inversion
        if head == 'plain':
            self.net = UNet(self.nc, width, (1, 2, 2), depth, (16, 8), 64, patch)
            return
        self.net = UNet(9, width, (1, 2, 2), depth, (16, 8), 64, patch, cout=5 * k, fp32_out=True)
        self.embed = FastEmbed()
        nn.init.normal_(self.net.out.weight, std=1e-3)
        with torch.no_grad():                                     # distinct starting orientations, equal weights
            b = self.net.out.bias.view(5 * k, patch * patch)
            b.zero_()
            b[:4 * k] = F.normalize(torch.randn(k, 4, generator=torch.Generator().manual_seed(0)), dim=-1).reshape(4 * k, 1)

    def forward(self, x, sigma, parts=False):
        s = sigma.view(-1, 1, 1, 1)
        c_skip, c_out, c_in = SD ** 2 / (s ** 2 + SD ** 2), s * SD / (s ** 2 + SD ** 2).sqrt(), 1 / (s ** 2 + SD ** 2).sqrt()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            f = self.net(c_in * x, sigma.log() / 4)
        if self.head == 'plain':
            return c_skip * x + c_out * f.float()
        f = f.float()
        B, _, H, W = x.shape
        k = self.k
        q = F.normalize(f[:, :4 * k].reshape(B, k, 4, H, W).movedim(2, -1), dim=-1)        # (B, k, H, W, 4)
        w = torch.softmax(f[:, 4 * k:], 1)                                                  # (B, k, H, W)
        D = (w[..., None] * self.embed(q)).sum(1).movedim(-1, 1) * SCALE
        return (D, q, w) if parts else D

    @torch.no_grad()
    def readout(self, x, sigma):
        """Mixture head at the last step: the winning component's orientation (B, H, W, 4), and the mean top
        weight (1: every pixel decided)."""
        _, q, w = self(x, sigma, parts=True)
        win = q.gather(1, w.argmax(1)[:, None, :, :, None].expand(-1, 1, -1, -1, 4))[:, 0]
        return win, float(w.amax(1).mean())


def read_plain(model, d):
    """A plain head's clean estimate (B, 3, H, W) -> orientations (B, H, W, 4)."""
    if model.rep == 'euler':
        return euler.decode(d.movedim(1, -1))
    return rogsh.decode(d.movedim(1, -1), clean=model.clean).to(d.device)


def noise(shape, gen):
    return torch.randn(shape, device=gen.device, generator=gen)


@torch.no_grad()
def sample(model, n, gen, guide=None, wg=1., lo=0., hi=1e9, steps=40, smin=.002, smax=80., rho=7., churn=0.,
           tmin=0., tmax=1e9):
    """Heun sampler (EDM's schedule) -> n orientation fields (n, 64, 64, 4).

    guide, wg, [lo, hi]: autoguidance (Karras et al. 2024), D = D_g + wg (D - D_g) for noise levels in [lo, hi], with
    a smaller, shorter-trained model of the same kind as the guide. churn, [tmin, tmax]: EDM's stochastic churn on
    that range of noise levels. The last step lands on the clean estimate: the mixture head reads the winning
    component; a plain head's estimate is decoded (read_plain)."""
    dev = gen.device
    t = torch.arange(steps, device=dev) / (steps - 1)
    sig = torch.cat(((smax ** (1 / rho) + t * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho, torch.zeros(1, device=dev)))
    x = noise((n, model.nc, 64, 64), gen) * smax
    gamma = min(churn / steps, math.sqrt(2) - 1)

    def den(xx, s):
        dm = model(xx, s.expand(n))
        if guide is None or wg == 1 or not lo <= float(s) <= hi:
            return dm
        dg = guide(xx, s.expand(n))
        return dg + wg * (dm - dg)

    for i in range(steps):
        s, s2 = sig[i], sig[i + 1]
        if s2 == 0:
            if model.head == 'plain':
                return read_plain(model, den(x, s))
            out, model.wmax = model.readout(x, s.expand(n))
            return out
        if gamma > 0 and tmin <= float(s) <= tmax:
            sh = s * (1 + gamma)
            x = x + (sh ** 2 - s ** 2).sqrt() * noise(x.shape, gen)
            s = sh
        d = (x - den(x, s)) / s
        x2 = x + (s2 - s) * d
        x = x + (s2 - s) * (d + (x2 - den(x2, s2)) / s2) / 2


class LossWeight(nn.Module):
    """EDM2's learned uncertainty weighting (Karras et al. 2024): u(sigma), loss = l / exp(u) + u, so exp(u) tracks the
    mean weighted loss at each noise level and every level contributes about equally."""

    def __init__(self, emb=64):
        super().__init__()
        self.embed, self.out = TimeEmbed(emb), nn.Linear(emb, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, sigma):
        return self.out(self.embed(sigma.log() / 4))[:, 0]


def build(cfg):
    return FieldEDM(cfg['width'], cfg.get('depth', 2), cfg.get('patch', 2), cfg.get('head', 'mix'), cfg.get('k', 4),
                    cfg.get('rep', 'harm'))


def load(run, dev='cuda'):
    """The EMA model of a run directory (model.pt) and its checkpoint dict."""
    ck = torch.load(Path(run) / 'model.pt', map_location=dev, weights_only=False)
    model = build(ck['cfg']).to(dev)
    model.load_state_dict(ck['ema'])
    return model.eval(), ck


def fresh(src, G, n, gen, rep='harm'):
    """n new fields as diffusion states (n, C, 64, 64): nine scaled harmonics, or three Euler or ROGSH channels."""
    q = src.draw(n, gen)
    if rep == 'euler':
        return torch.cat([euler.encode(c, G.q).movedim(-1, 1) for c in q.split(128)]).contiguous()
    if rep == 'rogsh':
        return torch.cat([rogsh.encode(c).movedim(-1, 1) for c in q.split(128)]).contiguous()
    return torch.cat([(G.embed(c) * SCALE).movedim(-1, 1) for c in q.split(128)]).contiguous()


def train(a):
    dev = 'cuda'
    cap_memory(dev)
    torch.set_num_threads(2)                     # the milestone measures run on the CPU
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    G = Cubic(dev)
    src = Twins()
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    model = build(vars(a)).to(dev).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    print(f'{a.head} head, {a.rep}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, batch {a.batch}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .99), weight_decay=0., fused=True)
    uw = LossWeight().to(dev) if a.adaptive else None
    opt_u = torch.optim.Adam(uw.parameters(), lr=a.ulr) if a.adaptive else None
    miles = sorted({*(m for m in (2 ** k * 62500 for k in range(5)) if m <= a.images),
                    *range(1000000, int(a.images) + 1, 1000000), int(a.images)})
    seen, step, t0, log, acc, nacc, pool, tsamp, gmax, nskip = 0, 0, time.time(), [], 0., 0, [], 0., 0., 0
    nspike, hist = 0, collections.deque(maxlen=256)
    phi = lambda v: .5 * math.erfc(-v / math.sqrt(2))
    p_lo, p_hi = phi((math.log(a.smin) - a.pmean) / a.pstd), phi((math.log(a.smax) - a.pmean) / a.pstd)
    ck_path, ck_time = out / 'ckpt.pt', time.time()
    if a.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        if uw is not None:
            uw.load_state_dict(ck['uw'])
            opt_u.load_state_dict(ck['opt_u'])
        gen.set_state(ck['gen'].cpu())
        seen, step, log = ck['seen'], ck['step'], ck['log']
        t0 = time.time() - ck['train_sec']
        print(f'resumed at {seen:,} fields', flush=True)
    miles = [m for m in miles if m > seen]

    def checkpoint():
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                        seen=seen, step=step, log=log, train_sec=time.time() - t0 - tsamp, cfg=vars(a),
                        uw=uw.state_dict() if uw is not None else None,
                        opt_u=opt_u.state_dict() if uw is not None else None), out / 'ckpt.tmp')
        (out / 'ckpt.tmp').replace(ck_path)

    while seen < a.images:
        step += 1
        for g_ in opt.param_groups:                               # warm-up over the first 250,000 fields
            g_['lr'] = a.lr * min(1., seen / 250000 + .02)
        if not pool:                                              # new fields, drawn once, used once
            with torch.no_grad():
                pool = list(fresh(src, G, 8 * a.batch, gen, rep=a.rep).split(a.batch))
        y = pool.pop()
        if a.trunc:      # log-normal truncated to the sampler's range: nothing is trained where it is never used
            z = torch.special.ndtri(p_lo + (p_hi - p_lo) * torch.rand(a.batch, device=dev, generator=gen))
        else:
            z = torch.randn(a.batch, device=dev, generator=gen)
        sigma = torch.exp(a.pmean + a.pstd * z)
        # nine noise channels drawn whatever the state, so every state sees the same fields and noise from one seed
        noisy = y + sigma.view(-1, 1, 1, 1) * noise((y.shape[0], 9) + y.shape[2:], gen)[:, :y.shape[1]]
        w = (sigma ** 2 + SD ** 2) / (SD ** 2 * (sigma ** 2 + a.wfloor ** 2))    # EDM's weight, floored for 'mix'
        opt.zero_grad(set_to_none=True)
        if uw is not None:
            opt_u.zero_grad(set_to_none=True)
        D = model(noisy, sigma)
        per = (w.view(-1, 1, 1, 1) * (D - y) ** 2).mean((1, 2, 3))
        if uw is None:
            loss = per.mean()
        else:
            u = uw(sigma).clamp(-30., 30.)
            loss = (per / u.exp() + u).mean()
        ok = math.isfinite(float(loss.detach()))
        if ok:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip))
            gu = float(torch.nn.utils.clip_grad_norm_(uw.parameters(), a.clip)) if uw is not None else 0.
            ok = math.isfinite(gn) and math.isfinite(gu)
            if ok and a.spike > 0:
                # skip, not clip, an outlier step: clipped, its direction is still that of the few samples behind it
                if len(hist) >= 64 and gn > a.spike * statistics.median(hist):
                    ok, nspike = False, nspike + 1
                hist.append(gn)
        if ok:
            opt.step()
            if uw is not None:
                opt_u.step()
            gmax = max(gmax, gn)
            acc, nacc = acc + float(per.detach().sum()) / a.batch, nacc + 1
        else:
            nskip += 1
        seen += a.batch
        beta = .5 ** (a.batch / max(min(a.ema_half, .05 * seen), a.batch))          # EMA half-life, 5 % ramp-up
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - beta)
        if time.time() - ck_time > a.ckpt_min * 60:
            checkpoint()
            ck_time = time.time()
        if miles and seen >= miles[0]:
            m = miles.pop(0)
            sgen = torch.Generator(device=dev).manual_seed(1234 + 1000)
            ts = time.time()
            xs, wm = [], []
            for _ in range(a.fields // 32):
                xs.append(sample(ema, 32, sgen).cpu())
                wm.append(getattr(ema, 'wmax', None))
            x = torch.cat(xs)
            tsamp += time.time() - ts
            train_sec = time.time() - t0 - tsamp
            torch.save(dict(x=x, seen=seen, sec=train_sec), out / f'samples_{m:09d}.pt')
            torch.save(dict(ema=ema.state_dict(), model=model.state_dict(), cfg=vars(a), seen=seen), out / 'model.pt')
            row = dict(seen=seen, step=step, loss=round(acc / max(nacc, 1), 4), train_sec=round(train_sec, 1),
                       fields_per_sec=round(seen / train_sec), sample_sec=round(time.time() - ts, 1),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), grad_max=round(gmax, 2),
                       skipped=nskip, spikes=nspike, grad_median=round(statistics.median(hist), 2) if hist else None)
            if a.head == 'mix':
                row['wmax'] = round(sum(wm) / len(wm), 4)            # mean top weight at the last step (1 = decided)
            row.update({k: round(v, 3) for k, v in measures(x).items()})
            tsamp += time.time() - ts - row['sample_sec']
            acc, nacc, gmax, nskip, nspike = 0., 0, 0., 0, 0
            log.append(row)
            (out / 'log.json').write_text(json.dumps(log))
            print(json.dumps(row), flush=True)
            checkpoint()
            ck_time = time.time()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--out', required=True)
    t.add_argument('--head', default='mix', choices=('mix', 'plain'))
    t.add_argument('--rep', default='harm', choices=('harm', 'euler', 'rogsh'),
                   help='diffusion state: the nine harmonics (mix head), Euler angles or ROGSH coefficients (plain head)')
    t.add_argument('--k', type=int, default=4, help='mix: components per pixel')
    t.add_argument('--images', type=float, default=7e6, help='training fields (each used once)')
    t.add_argument('--batch', type=int, default=128)
    t.add_argument('--width', type=int, default=128)
    t.add_argument('--depth', type=int, default=2, help='blocks per U-Net level')
    t.add_argument('--patch', type=int, default=2)
    t.add_argument('--lr', type=float, default=2e-4)
    t.add_argument('--clip', type=float, default=10., help='gradient-norm ceiling')
    t.add_argument('--ema-half', type=float, default=5e5, help='EMA half-life in fields')
    t.add_argument('--fields', type=int, default=64, help='fields sampled at every milestone')
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--resume', action='store_true', help='continue from OUT/ckpt.pt if it exists')
    t.add_argument('--ckpt-min', type=float, default=15., help='minutes between resumable checkpoints')
    t.add_argument('--pmean', type=float, default=-.4, help='mean of log sigma in training')
    t.add_argument('--pstd', type=float, default=2.)
    t.add_argument('--adaptive', action=argparse.BooleanOptionalAction, default=True,
                   help="EDM2's learned per-noise-level loss weighting")
    t.add_argument('--ulr', type=float, default=1e-2, help='learning rate of the loss weighting')
    t.add_argument('--trunc', action=argparse.BooleanOptionalAction, default=True,
                   help='truncate the log-normal of sigma to [smin, smax], the sampler\'s range')
    t.add_argument('--smin', type=float, default=.002)
    t.add_argument('--smax', type=float, default=80.)
    t.add_argument('--spike', type=float, default=20.,
                   help='skip any step whose gradient norm exceeds this multiple of the median of the last 256 (0: off)')
    t.add_argument('--wfloor', type=float, default=.002,
                   help='floor of sigma in the loss weight. The mix head has no skip connection, so its error does not '
                        'shrink with sigma, and the unfloored weight 1 / sigma^2 lets the smallest noise levels dominate')
    a = p.parse_args()
    if (a.head == 'mix') != (a.rep == 'harm'):
        p.error('use --head mix with --rep harm, or --head plain with --rep euler / rogsh')
    train(a)


if __name__ == '__main__':
    main()
