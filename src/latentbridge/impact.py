"""Audit vs impact (README question 1): which changed documents does an audit flag, and which
actually change a retrieval ranking?

Impact is isolated per document: document d "affects" the ranking if replacing only d by its
perturbed vector changes the top-k (set, or order) of at least one query. That makes impact
attributable to one document; the joint effect of perturbing every document at once is measured
separately with per-query nDCG (see scripts/audit_impact.py).
Ties are broken by corpus index, as a stable sort does.
"""
import numpy as np

from .audit import codes
from .geometry import rows_unit


def _before(score_a, idx_a, score_b, idx_b):
    """True where (score_a, idx_a) ranks ahead of (score_b, idx_b)."""
    return (score_a > score_b) | ((score_a == score_b) & (idx_a < idx_b))


def isolated_impact(queries, corpus, perturbed, k=10):
    q, c, p = rows_unit(queries), rows_unit(corpus), rows_unit(perturbed)
    n = len(c)
    if k >= n:
        raise ValueError('k must be smaller than the corpus')
    s_old, s_new = q @ c.T, q @ p.T
    top = np.argsort(-s_old, axis=1, kind='stable')[:, :k + 1]
    idx = np.arange(n)[None, :]
    kth = top[:, k - 1][:, None]
    kth_score = np.take_along_axis(s_old, kth, axis=1)
    in_top = np.zeros_like(s_old, dtype=bool)
    np.put_along_axis(in_top, top[:, :k], True, axis=1)
    enters = _before(s_new, idx, kth_score, kth) & ~in_top
    changes_set, changes_order = enters.any(axis=0), enters.any(axis=0)
    for qi in range(len(q)):
        row = top[qi]
        for r in range(k):
            d = row[r]
            others = np.delete(row, r)
            new_pos = int(np.sum(_before(s_old[qi, others], others, s_new[qi, d], d)))
            if new_pos >= k:
                changes_set[d] = True
            if new_pos != r:
                changes_order[d] = True
    return {'changes_top_k_set': changes_set, 'changes_top_k_order': changes_order, 'k': k}


def reference_audit_flags(reference, candidate, bits=4):
    """Rows whose uniform reference codes (NOT SEMQ) differ."""
    return np.any(codes(reference, bits) != codes(candidate, bits), axis=1)


def semq_floor_flags(reference, candidate, ids, bins=8, nulls=5, null_scale=1e-5, seed=0):
    """SEMQ Floor per row, calibrated from simulated null rebuilds (as in E06).
    flagged: rows SEMQ reports above floor.max_hamming; changed: rows with any code change."""
    from semq import Codec, Floor
    rng = np.random.default_rng(seed)
    ids = [str(i) for i in ids]
    pos = {i: k for k, i in enumerate(ids)}
    ref = np.ascontiguousarray(rows_unit(reference), dtype=np.float32)
    codec = Codec.quant(dim=ref.shape[1], bins=bins)

    def enc(v):
        return codec.encode(np.ascontiguousarray(rows_unit(v), dtype=np.float32), ids=ids, manifest={})

    base = enc(ref)
    floor = Floor.measure([base.diff(enc(ref + rng.normal(scale=null_scale, size=ref.shape)))
                           for _ in range(nulls)], per_row=True)
    diff = base.diff(enc(candidate))
    verdict = diff.evaluate(floor, per_row=True)
    flagged, changed = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    for r in verdict.rows:
        flagged[pos[str(r[0] if isinstance(r, tuple) else r)]] = True
    for r, _ in diff.changed:
        changed[pos[str(r)]] = True
    return {'flagged': flagged, 'changed': changed, 'within_floor': bool(verdict.passed),
            'floor': {'changed_rows': floor.changed_rows, 'hamming_p99': floor.hamming,
                      'max_hamming': floor.max_hamming, 'null_rebuilds': nulls, 'null_scale': null_scale}}


def confusion(detected, affects):
    detected, affects = np.asarray(detected, bool), np.asarray(affects, bool)
    return {'detected_and_affects': int((detected & affects).sum()),
            'detected_not_affects': int((detected & ~affects).sum()),
            'not_detected_affects': int((~detected & affects).sum()),
            'not_detected_not_affects': int((~detected & ~affects).sum()),
            'documents': int(len(detected))}
