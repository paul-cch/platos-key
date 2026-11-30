"""A centered Procrustes fit with one scale, using rows for observations."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd


@dataclass
class Alignment:
    source_mean: np.ndarray
    target_mean: np.ndarray
    rotation: np.ndarray
    scale: float

    def __call__(self, states):
        return self.target_mean + self.displacement(states - self.source_mean)

    def displacement(self, vector):
        return self.scale * (vector @ self.rotation)


def fit(source, target, *, shuffle=None, random=None):
    """Align corresponding rows or build a control with the same means and scale."""
    source = source.astype(np.float64)
    target = target.astype(np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    scale = np.linalg.norm(y) / np.linalg.norm(x)
    if random is not None:
        wide, narrow = max(x.shape[1], y.shape[1]), min(x.shape[1], y.shape[1])
        q, r = np.linalg.qr(random.standard_normal((wide, narrow)))
        q = q * np.where(np.diag(r) < 0, -1, 1)
        rotation = q if x.shape[1] >= y.shape[1] else q.T
    else:
        if shuffle is not None:
            y = y[shuffle.permutation(len(y))]
        u, _, vt = svd(x.T @ y, full_matrices=False)
        rotation = u @ vt
    return Alignment(source_mean, target_mean, rotation, scale)
