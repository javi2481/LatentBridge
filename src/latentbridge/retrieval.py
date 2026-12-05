"""E09: cross-model retrieval on a labelled benchmark (BEIR SciFact, NFCorpus).

Queries are embedded with model A, mapped into model B's space, and searched
against a corpus embedded with B. Reference points:
- ceiling: queries embedded with B directly;
- floor: raw A query vectors against the B corpus (only when dimensions match);
- a_native: queries and corpus both embedded with A (what A alone would get).
Maps are fitted on paired texts that never include the evaluation queries.
"""
import numpy as np

from .crossmodel import _inner_split, fit_linear, fit_stiefel, recall, tune_anchors, tune_ridge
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


def per_query_scores(query_vecs, corpus_vecs, query_ids, doc_ids, qrels, k=10, exclude_same_id=False):
    """nDCG@k and Recall@k per query (cosine ranking), for queries present in qrels.
    exclude_same_id: drop the document whose id equals the query id (BEIR ignore_identical_ids, e.g. ArguAna)."""
    scores = rows_unit(query_vecs) @ rows_unit(corpus_vecs).T
    if exclude_same_id:
        pos = {d: j for j, d in enumerate(doc_ids)}
        for qi, qid in enumerate(query_ids):
            if qid in pos:
                scores[qi, pos[qid]] = -np.inf
    top = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    kept, nd, rc = [], [], []
    for qi, qid in enumerate(query_ids):
        rel = qrels.get(qid)
        if not rel:
            continue
        ranked = [doc_ids[j] for j in top[qi]]
        kept.append(qid)
        nd.append(ndcg_at_k(ranked, rel, k))
        rc.append(recall_at_k(ranked, rel, k))
    return {'query_ids': kept, f'ndcg_at_{k}': np.array(nd), f'recall_at_{k}': np.array(rc)}


def score_run(query_vecs, corpus_vecs, query_ids, doc_ids, qrels, k=10, exclude_same_id=False):
    """Mean nDCG@k and Recall@k over queries present in qrels (cosine ranking)."""
    pq = per_query_scores(query_vecs, corpus_vecs, query_ids, doc_ids, qrels, k, exclude_same_id)
    return {f'ndcg_at_{k}': float(np.mean(pq[f'ndcg_at_{k}'])),
            f'recall_at_{k}': float(np.mean(pq[f'recall_at_{k}'])), 'queries': len(pq['query_ids'])}


def tune_centering(fit_a, fit_b, kind, val_frac=0.2, seed=0):
    """Choose whether to center before mapping, using only the given fit pairs.
    Criterion: recall@1 of the paired document on an internal validation split (no queries,
    no relevance labels). kind: 'stiefel' or 'linear'. Returns (center: bool, scores)."""
    fa, fb, va, vb = _inner_split(rows_unit(fit_a), rows_unit(fit_b), val_frac, seed)
    scores = {}
    for name, center in (('plain', False), ('centered', True)):
        mu_a = fa.mean(axis=0) if center else 0.0
        mu_b = fb.mean(axis=0) if center else 0.0
        xa, xb = fa - mu_a, fb - mu_b
        if kind == 'stiefel':
            w = fit_stiefel(xa, xb)
        else:
            w = fit_linear(xa, xb, tune_ridge(xa, xb, seed=seed)[0])
        scores[name] = recall((va - mu_a) @ w, vb)
    return scores['centered'] > scores['plain'], scores  # ties keep the plain map


def build_methods(q_a, q_b, c_a, c_b, fit_a, fit_b, seed=0):
    """Return {'methods': {name: (query_vecs, corpus_vecs)}, 'ridge', 'anchors', 'fit_pairs'}."""
    fit_a, fit_b = rows_unit(fit_a), rows_unit(fit_b)
    qa = rows_unit(q_a)
    methods = {'ceiling_b': (q_b, c_b), 'a_native': (q_a, c_a)}
    if q_a.shape[1] == c_b.shape[1]:
        methods['floor_unaligned'] = (q_a, c_b)
    ridge, _ = tune_ridge(fit_a, fit_b, seed=seed)
    anchors, _ = tune_anchors(fit_a, fit_b, seed=seed)
    shuffled = fit_b[np.random.default_rng(seed).permutation(len(fit_b))]
    methods['stiefel'] = (qa @ fit_stiefel(fit_a, fit_b), c_b)
    methods['linear_tuned'] = (qa @ fit_linear(fit_a, fit_b, ridge), c_b)
    methods['relative_tuned'] = (qa @ fit_a[:anchors].T, rows_unit(c_b) @ fit_b[:anchors].T)
    methods['shuffled_control'] = (qa @ fit_stiefel(fit_a, shuffled), c_b)
    # Centered variants: subtract the sender's fit mean (and fit on centered pairs) before mapping.
    # A pure rotation keeps a large shared offset of an anisotropic sender, which becomes a
    # per-document bias in the receiver space; translation + rotation removes it.
    mu_a, mu_b = fit_a.mean(axis=0), fit_b.mean(axis=0)
    ca, cb = fit_a - mu_a, fit_b - mu_b
    ridge_c, _ = tune_ridge(ca, cb, seed=seed)
    methods['stiefel_centered'] = ((qa - mu_a) @ fit_stiefel(ca, cb), c_b)
    methods['linear_centered'] = ((qa - mu_a) @ fit_linear(ca, cb, ridge_c), c_b)
    # Auto: pick plain or centered per map with tune_centering (fit pairs only).
    centering = {kind: tune_centering(fit_a, fit_b, kind, seed=seed)[0] for kind in ('stiefel', 'linear')}
    methods['stiefel_auto'] = methods['stiefel_centered' if centering['stiefel'] else 'stiefel']
    methods['linear_auto'] = methods['linear_centered' if centering['linear'] else 'linear_tuned']
    return {'methods': methods, 'ridge': ridge, 'anchors': anchors, 'fit_pairs': len(fit_a),
            'centering': centering}


def evaluate_retrieval(q_a, q_b, c_a, c_b, fit_a, fit_b, query_ids, doc_ids, qrels, seed=0, k=10,
                       exclude_same_id=False):
    """q_*: queries embedded by A/B; c_*: corpus by A/B; fit_*: paired training texts by A/B."""
    built = build_methods(q_a, q_b, c_a, c_b, fit_a, fit_b, seed)
    out = {name: score_run(q, c, query_ids, doc_ids, qrels, k, exclude_same_id)
           for name, (q, c) in built['methods'].items()}
    return {'methods': out, 'ridge': built['ridge'], 'anchors': built['anchors'], 'fit_pairs': built['fit_pairs']}


def fit_mask(doc_ids, query_ids):
    """Boolean mask over the corpus: False for documents that are also evaluation queries,
    so a transductive map is never fitted on query texts."""
    qs = set(query_ids)
    return np.array([d not in qs for d in doc_ids])


def paired_bootstrap(diff, n_boot=10000, seed=0):
    """Percentile bootstrap over queries for the mean of per-query differences.
    p_two_sided is the bootstrap approximation 2 * min(P(mean <= 0), P(mean >= 0)), capped at 1."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(means <= 0), np.mean(means >= 0)))
    return {'mean_diff': float(diff.mean()), 'ci_low': float(lo), 'ci_high': float(hi),
            'p_two_sided': float(p), 'n': int(len(diff)), 'n_boot': int(n_boot)}


def holm(pvalues):
    """Holm–Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
