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
import json
from pathlib import Path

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


RIDGE_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
ANCHOR_GRID = (64, 128, 256, 512, 1024, 2048)


def split_indices(n, train_frac, seed):
    """Train/test split used by `evaluate` (same RNG stream, so results stay comparable)."""
    order = np.random.default_rng(seed).permutation(n)
    cut = int(n * train_frac)
    return order[:cut], order[cut:]


def _inner_split(a_tr, b_tr, val_frac, seed):
    """Split TRAINING pairs into fit/validation; test pairs are never passed in."""
    order = np.random.default_rng([seed, 1]).permutation(len(a_tr))
    cut = int(len(a_tr) * (1 - val_frac))
    f, v = order[:cut], order[cut:]
    return a_tr[f], b_tr[f], a_tr[v], b_tr[v]


def tune_ridge(a_tr, b_tr, grid=RIDGE_GRID, val_frac=0.2, seed=0):
    """Pick the ridge value with the best validation recall@1, using training pairs only."""
    fa, fb, va, vb = _inner_split(a_tr, b_tr, val_frac, seed)
    scores = {str(r): recall(va @ fit_linear(fa, fb, r), vb) for r in grid}
    best = max(grid, key=lambda r: scores[str(r)])  # first (smallest) wins ties
    return best, scores


def tune_anchors(a_tr, b_tr, grid=ANCHOR_GRID, val_frac=0.2, seed=0):
    """Pick the anchor count for Relative Representations, using training pairs only.
    Anchors come from the fit part; grid values above the available rows are capped."""
    fa, fb, va, vb = _inner_split(a_tr, b_tr, val_frac, seed)
    cands = sorted({min(m, len(fa)) for m in grid})
    scores = {str(m): recall(va @ fa[:m].T, vb @ fb[:m].T) for m in cands}
    best = max(cands, key=lambda m: scores[str(m)])
    return best, scores


def evaluate(a, b, train_frac=0.5, anchors=256, seed=0, tune=False):
    a, b = rows_unit(a), rows_unit(b)
    if len(a) != len(b) or len(a) < 20:
        raise ValueError('Need at least 20 paired rows')
    tr, te = split_indices(len(a), train_frac, seed)
    rng = np.random.default_rng(seed)
    rng.permutation(len(a))  # keep the RNG stream identical to v0.2 for the shuffled control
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
    result = {'train_pairs': len(tr), 'test_pairs': len(te), 'anchors': m,
              'chance_recall_at_1': 1 / len(te), 'stiefel_map_defect': stiefel_defect(frame),
              'methods': out}
    if tune:
        best_r, r_scores = tune_ridge(a_tr, b_tr, seed=seed)
        best_m, m_scores = tune_anchors(a_tr, b_tr, seed=seed)
        q = a_te @ fit_linear(a_tr, b_tr, best_r)  # refit on all training pairs
        out['linear_tuned'] = {'recall_at_1': recall(q, b_te), 'recall_at_10': recall(q, b_te, 10)}
        ra, rb = a_te @ a_tr[:best_m].T, b_te @ b_tr[:best_m].T
        out['relative_tuned'] = {'recall_at_1': recall(ra, rb), 'recall_at_10': recall(ra, rb, 10)}
        result['tuning'] = {'ridge': best_r, 'anchors': best_m, 'val_frac': 0.2,
                            'val_recall_at_1_by_ridge': r_scores, 'val_recall_at_1_by_anchors': m_scores}
    return result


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


def run_files(path_a, path_b, seeds=(0, 1, 2), tune=False):
    from .multiseed import summarize
    a, b = np.load(path_a), np.load(path_b)
    runs = [evaluate(a, b, seed=s, tune=tune) for s in seeds]
    out = {'scope': 'user-supplied embeddings (paired rows)', 'files': [str(path_a), str(path_b)],
           'rows': int(len(a)), 'dim_a': int(a.shape[1]), 'dim_b': int(b.shape[1]), 'seeds': list(seeds),
           'summary': summarize(runs)}
    meta = Path(path_a).parent / 'meta.json'  # written by scripts/make_embeddings.py
    if meta.exists():
        out['embedding_meta'] = json.loads(meta.read_text(encoding='utf-8'))
    if tune:
        out['tuning_grid'] = {'ridge': list(RIDGE_GRID), 'anchors': list(ANCHOR_GRID),
                              'selection': 'validation recall@1 on 20% of training pairs; test pairs unused'}
        out['tuning_per_seed'] = [r['tuning'] for r in runs]
    return out
