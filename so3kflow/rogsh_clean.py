"""The cleaning Buzzy et al. apply to a generated ROGSH field before inverting it, as in the PolyMicros code
(code_periodicpadding.py: cluster_cleaning, then median_filter_algorithm with width 5 and tolerance 0.010).

numpy, scipy and scikit-learn only, so it can also run on its own in another environment:

    python rogsh_clean.py IN.npy OUT.npy      # (B, H, W, 3) raw ROGSH values
"""
import sys
from functools import partial

import numpy as np
from scipy import ndimage, stats


def cluster_cleaning(micro, cluster_selection_epsilon=0.020, min_cluster_size=8):
    """HDBSCAN on the pixels' values; every cluster set to its mean, unclustered pixels to the nearest centre."""
    from sklearn.cluster import HDBSCAN
    micro_shape = micro.shape
    clusterer = HDBSCAN(cluster_selection_epsilon=cluster_selection_epsilon, min_cluster_size=min_cluster_size)
    micro = micro.reshape(-1, 3)
    labels = clusterer.fit_predict(micro)
    centers = []
    for label in np.unique(labels):
        if label != -1:
            center = micro[labels == label, :].mean(axis=0)
            micro[labels == label, :] = center
            centers.append(center)
    centers = np.array(centers)
    for n, label in enumerate(labels):
        if label == -1:
            vec = micro[n]
            min_index = np.linalg.norm(centers - vec, axis=-1).argmin()
            micro[n, :] = centers[min_index, :]
    return micro.reshape(*micro_shape)


def median_filter_algorithm(micro, width=3, tolerances=(3.0, 3.0, 3.0)):
    """Per channel: a pixel that agrees with fewer than a third of its width x width window (within the tolerance)
    is replaced by the window's mode; periodic edges."""
    assert micro.shape[-1] == len(tolerances)

    def generated_filter(arr, tolerance, width):
        center_pixel = arr.reshape(width, width)[width // 2, width // 2]
        if np.isclose(center_pixel, arr, atol=tolerance).sum() < (width ** 2 * 0.34):
            return stats.mode(arr)[0]
        else:
            return center_pixel

    def mode_filter(image, width=width, tolerance=1.0):
        footprint = np.ones((width, width), dtype=bool)
        lowlevel_filter = partial(generated_filter, tolerance=tolerance, width=width)
        return ndimage.generic_filter(image, lowlevel_filter, footprint=footprint, mode='wrap')

    return np.concatenate([mode_filter(micro[..., n], tolerance=tolerances[n])[..., None]
                           for n in range(len(tolerances))], axis=-1)


def clean(field):
    """One field (H, W, 3): cluster cleaning, then the mode filter (width 5, tolerance 0.010)."""
    return median_filter_algorithm(cluster_cleaning(field.copy()), width=5, tolerances=[0.010 for _ in range(3)])


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning)
    v = np.load(sys.argv[1], allow_pickle=False)
    np.save(sys.argv[2], np.stack([clean(f) for f in v]))
