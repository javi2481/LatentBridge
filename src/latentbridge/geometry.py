"""Reference geometry, not POLYDIM's mathematical kernel."""
import numpy as np
from scipy.linalg import orthogonal_procrustes


def rows_unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix of row vectors")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero vectors cannot be normalized")
    return x / norms


def stiefel_defect(q):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < q.shape[1]:
        raise ValueError("Expected tall or square frame")
    return float(np.linalg.norm(q.T @ q - np.eye(q.shape[1]), 'fro'))


def polar_retract(x):
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def align(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Paired matrices must have equal shapes")
    r, _ = orthogonal_procrustes(a, b)
    return r


def cosine_rows(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError("Shape mismatch")
    return np.clip(np.sum(rows_unit(a) * rows_unit(b), axis=1), -1, 1)
