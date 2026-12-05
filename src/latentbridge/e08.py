"""E08 on retrieval: does compressing the stored corpus change nDCG@10 / Recall@10?

Only the corpus is compressed; queries (direct or mapped from another model) stay FP32.
Each SEMQ setting is paired with the uniform reference baseline at the largest bit width
whose real container is not larger. A row-shuffled FP32 corpus is the negative control.
"""
import numpy as np

from .compression import fp32_serialize, matched_uniform_bits, semq_roundtrip, uniform_roundtrip
from .geometry import cosine_rows
from .retrieval import holm, paired_bootstrap, per_query_scores

METRICS = ('ndcg_at_10', 'recall_at_10')


def _meta(corpus, rec, nbytes, fp32_bytes):
    return {'bytes_total': int(nbytes), 'bytes_per_vector': nbytes / len(corpus),
            'ratio_vs_fp32': nbytes / fp32_bytes, 'mean_cosine': float(cosine_rows(corpus, rec).mean())}


def build_variants(corpus, ids, bins_list=(2, 4, 8, 16), uniform_bits=(), shuffle_seed=0):
    """Return ({name: reconstructed corpus}, {name: size and fidelity}). `corpus` is not modified."""
    fp32_bytes = len(fp32_serialize(corpus, ids))
    variants = {'fp32': np.array(corpus, dtype=np.float32, copy=True)}
    meta = {'fp32': _meta(corpus, variants['fp32'], fp32_bytes, fp32_bytes)}

    def add_uniform(bits):
        name = f'uniform_{bits}bit'
        if name not in variants:
            rec, nb = uniform_roundtrip(corpus, ids, bits)
            variants[name], meta[name] = rec, {**_meta(corpus, rec, nb, fp32_bytes), 'bits': bits}
        return name

    for bins in bins_list:
        name = f'semq_bins{bins}'
        rec, nb = semq_roundtrip(corpus, ids, bins)
        variants[name], meta[name] = rec, {**_meta(corpus, rec, nb, fp32_bytes), 'bins': bins}
        bits = matched_uniform_bits(corpus, ids, nb)
        meta[name]['matched_uniform'] = add_uniform(bits) if bits else None
    for bits in uniform_bits:
        add_uniform(bits)
    perm = np.random.default_rng(shuffle_seed).permutation(len(corpus))
    variants['shuffled_fp32'] = variants['fp32'][perm]
    meta['shuffled_fp32'] = {**meta['fp32'], 'mean_cosine': float(cosine_rows(corpus, variants['shuffled_fp32']).mean()),
                             'control': 'rows permuted: vectors no longer match their document ids'}
    return variants, meta


def per_query_table(query_sets, variants, query_ids, doc_ids, qrels, exclude_same_id=False):
    """{mode: {variant: {metric: per-query scores averaged over the mode's query matrices}}}."""
    out = {}
    for mode, qsets in query_sets.items():
        out[mode] = {}
        for name, corpus in variants.items():
            runs = [per_query_scores(q, corpus, query_ids, doc_ids, qrels, exclude_same_id=exclude_same_id)
                    for q in qsets]
            out[mode][name] = {m: np.mean([r[m] for r in runs], axis=0) for m in METRICS}
    return out


def compare_variants(tables, pairs, n_boot=10000):
    """Paired bootstrap over queries of x - y for every (dataset, mode, pair, metric).
    Holm is applied within each family: (vs_fp32 or vs_matched_uniform) x metric."""
    rows = []
    for ds, table in tables.items():
        for mode, scores in table.items():
            for x, y in pairs:
                if x not in scores or y not in scores:
                    continue
                for m in METRICS:
                    kind = 'vs_fp32' if y == 'fp32' else 'vs_matched_uniform'
                    rows.append({'dataset': ds, 'mode': mode, 'variant': x, 'reference': y, 'metric': m,
                                 'family': f'{kind}/{m}', 'mean_x': float(scores[x][m].mean()),
                                 'mean_y': float(scores[y][m].mean()),
                                 **paired_bootstrap(scores[x][m] - scores[y][m], n_boot, seed=0)})
    for fam in {r['family'] for r in rows}:
        members = [r for r in rows if r['family'] == fam]
        for r, adj in zip(members, holm([r['p_two_sided'] for r in members])):
            r['p_holm'] = adj
    return rows
