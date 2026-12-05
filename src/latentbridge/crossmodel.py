"""E07: can an orthonormal (Stiefel) map translate between two different embedding spaces?

Compares, on held-out pairs only:
- stiefel: semi-orthogonal map (Procrustes generalised to d_a != d_b), the
  geometric constraint POLYDIM relies on;
- linear: unconstrained ridge regression (no geometric constraint);
- relative: Relative Representations (Moschella et al., 2023), cosines to shared anchors;
- shuffled_control: stiefel fitted on mismatched pairs (must fall to chance);
- no_alignment: raw vectors compared directly (only when dimensions match).

The synthetic generator is NOT a language model. It builds two "models" from a
shared latent factor; `distortion` moves model B from an exact rotation of A
(0.0) to a non-orthogonal, non-linear transform with extra noise (1.0).
Real embeddings can be passed as two .npy files with paired rows.
"""
import numpy as np
from .geometry import rows_unit, stiefel_defect


def synthetic_pair(n=2000, k=32, dim_a=64, dim_b=64, distortion=0.0, noise=0.3, private=0.8, seed=0):
    """Model A = shared factor z (+ its own private factor, weight `private`) + noise.
    Model B = a rotation of A, blended toward an independent view of z, a tanh
    non-linearity and B's own private factor as `distortion` grows."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k))
    wa = rng.normal(size=(k, dim_a)) / np.sqrt(k)
    a = z @ wa + private * rng.normal(size=(n, dim_a)) / np.sqrt(2) + noise * rng.normal(size=(n, dim_a))
    if dim_a == dim_b:
        q, _ = np.linalg.qr(rng.normal(size=(dim_a, dim_a)))
        rotated = a @ q
    else:  # semi-orthogonal embedding of A's space into B's
        q, _ = np.linalg.qr(rng.normal(size=(max(dim_a, dim_b), min(dim_a, dim_b))))
        rotated = a @ (q if dim_a > dim_b else q.T)
    other = z @ (rng.normal(size=(k, dim_b)) / np.sqrt(k)) + private * rng.normal(size=(n, dim_b)) / np.sqrt(2)
    theta = distortion * np.pi / 2
    u = np.cos(theta) * rotated + np.sin(theta) * other
    b = (1 - distortion) * u + distortion * np.tanh(2 * u) + noise * rng.normal(size=(n, dim_b))
    return rows_unit(a), rows_unit(b)


def fit_stiefel(a, b):
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return u @ vt  # shape (d_a, d_b), orthonormal columns or rows


def fit_linear(a, b, ridge=1e-3):
    d = a.shape[1]
    return np.linalg.solve(a.T @ a + ridge * len(a) * np.eye(d), a.T @ b)


def recall(query, corpus, k=1):
    """Fraction of queries whose paired row (same index) ranks in the top k.

    Counts strictly better-scoring rows instead of sorting every row, which is
    O(n^2) and exact; ties are resolved in the target's favour.
    """
    scores = rows_unit(query) @ rows_unit(corpus).T
    target = scores[np.arange(len(query)), np.arange(len(query))][:, None]
    better = np.sum(scores > target, axis=1)
    return float(np.mean(better < k))


def evaluate(a, b, train_frac=0.5, anchors=256, seed=0):
    a, b = rows_unit(a), rows_unit(b)
    if len(a) != len(b) or len(a) < 20:
        raise ValueError('Need at least 20 paired rows')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(a))
    cut = int(len(a) * train_frac)
    tr, te = order[:cut], order[cut:]
    a_tr, b_tr, a_te, b_te = a[tr], b[tr], a[te], b[te]
    r = fit_stiefel(a_tr, b_tr)
    w = fit_linear(a_tr, b_tr)
    r_shuffled = fit_stiefel(a_tr, b_tr[rng.permutation(len(b_tr))])
    m = min(anchors, len(tr))
    rel_a, rel_b = a_te @ a_tr[:m].T, b_te @ b_tr[:m].T
    methods = {'stiefel': a_te @ r, 'linear': a_te @ w, 'shuffled_control': a_te @ r_shuffled}
    out = {name: {'recall_at_1': recall(q, b_te), 'recall_at_10': recall(q, b_te, 10)}
           for name, q in methods.items()}
    out['relative'] = {'recall_at_1': recall(rel_a, rel_b), 'recall_at_10': recall(rel_a, rel_b, 10)}
    if a.shape[1] == b.shape[1]:
        out['no_alignment'] = {'recall_at_1': recall(a_te, b_te), 'recall_at_10': recall(a_te, b_te, 10)}
    frame = r if r.shape[0] >= r.shape[1] else r.T
    return {'train_pairs': len(tr), 'test_pairs': len(te), 'anchors': m,
            'chance_recall_at_1': 1 / len(te), 'stiefel_map_defect': stiefel_defect(frame),
            'methods': out}


def run_synthetic(seeds=(0, 1, 2), distortions=(0.0, 0.25, 0.5, 0.75, 1.0),
                  n=2000, dim_a=64, dim_b=48):
    from .multiseed import summarize
    levels = {}
    for d in distortions:
        runs = [evaluate(*synthetic_pair(n=n, dim_a=dim_a, dim_b=dim_b, distortion=d, seed=s), seed=s)
                for s in seeds]
        levels[f'distortion={d}'] = summarize(runs)
    return {'scope': 'synthetic two-space generator; not language models',
            'seeds': list(seeds), 'rows': n, 'dim_a': dim_a, 'dim_b': dim_b, 'levels': levels}


def run_files(path_a, path_b, seeds=(0, 1, 2)):
    from .multiseed import summarize
    a, b = np.load(path_a), np.load(path_b)
    return {'scope': 'user-supplied embeddings (paired rows)', 'files': [str(path_a), str(path_b)],
            'rows': int(len(a)), 'dim_a': int(a.shape[1]), 'dim_b': int(b.shape[1]), 'seeds': list(seeds),
            'summary': summarize([evaluate(a, b, seed=s) for s in seeds])}
