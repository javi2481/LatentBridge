"""E09: cross-model retrieval on a labelled benchmark (BEIR SciFact).

Queries are embedded with model A, mapped into model B's space, and searched
against a corpus embedded with B. Reference points:
- ceiling: queries embedded with B directly;
- floor: raw A query vectors against the B corpus (only when dimensions match);
- a_native: queries and corpus both embedded with A (what A alone would get).
Maps are fitted on paired texts that never include the evaluation queries.
"""
import numpy as np

from .crossmodel import fit_linear, fit_stiefel, tune_anchors, tune_ridge
from .geometry import rows_unit


def ndcg_at_k(ranked, relevant, k=10):
    """ranked: doc ids in rank order; relevant: {doc_id: grade>0}."""
    dcg = sum(relevant.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, relevant, k=10):
    rel = {d for d, g in relevant.items() if g > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def score_run(query_vecs, corpus_vecs, query_ids, doc_ids, qrels, k=10):
    """Mean nDCG@k and Recall@k over queries present in qrels (cosine ranking)."""
    scores = rows_unit(query_vecs) @ rows_unit(corpus_vecs).T
    top = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    nd, rc = [], []
    for qi, qid in enumerate(query_ids):
        rel = qrels.get(qid)
        if not rel:
            continue
        ranked = [doc_ids[j] for j in top[qi]]
        nd.append(ndcg_at_k(ranked, rel, k))
        rc.append(recall_at_k(ranked, rel, k))
    return {f'ndcg_at_{k}': float(np.mean(nd)), f'recall_at_{k}': float(np.mean(rc)), 'queries': len(nd)}


def evaluate_retrieval(q_a, q_b, c_a, c_b, fit_a, fit_b, query_ids, doc_ids, qrels, seed=0, k=10):
    """q_*: queries embedded by A/B; c_*: corpus by A/B; fit_*: paired training texts by A/B."""
    fit_a, fit_b = rows_unit(fit_a), rows_unit(fit_b)
    run = lambda q, c: score_run(q, c, query_ids, doc_ids, qrels, k)
    out = {'ceiling_b': run(q_b, c_b), 'a_native': run(q_a, c_a)}
    if q_a.shape[1] == c_b.shape[1]:
        out['floor_unaligned'] = run(q_a, c_b)
    ridge, _ = tune_ridge(fit_a, fit_b, seed=seed)
    anchors, _ = tune_anchors(fit_a, fit_b, seed=seed)
    shuffled = fit_b[np.random.default_rng(seed).permutation(len(fit_b))]
    out['stiefel'] = run(rows_unit(q_a) @ fit_stiefel(fit_a, fit_b), c_b)
    out['linear_tuned'] = run(rows_unit(q_a) @ fit_linear(fit_a, fit_b, ridge), c_b)
    out['relative_tuned'] = run(rows_unit(q_a) @ fit_a[:anchors].T, rows_unit(c_b) @ fit_b[:anchors].T)
    out['shuffled_control'] = run(rows_unit(q_a) @ fit_stiefel(fit_a, shuffled), c_b)
    return {'methods': out, 'ridge': ridge, 'anchors': anchors, 'fit_pairs': len(fit_a)}
