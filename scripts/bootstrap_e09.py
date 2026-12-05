"""Paired bootstrap over queries for E09: is Stiefel really better than tuned linear?

Rebuilds every E09 condition from the embedding cache written by scripts/beir_retrieval.py
(same models, prefixes, fits and seeds), computes per-query nDCG@10 averaged over seeds,
and bootstraps the per-query differences:
- stiefel - linear_tuned  (does the orthonormal constraint help?)
- stiefel - a_native and linear_tuned - a_native  (does translating ever beat model A alone?)
p-values are Holm-adjusted within each comparison family (12 conditions).

    python scripts/bootstrap_e09.py --downloads downloads --cache data/retrieval --output results/bootstrap_e09.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_retrieval import _tag, embed, read_jsonl, read_qrels  # noqa: E402
from scifact_texts import to_line  # noqa: E402

MODEL_A = 'sentence-transformers/all-MiniLM-L6-v2'
PAIRS = {  # name: (model B, query prefix B, document prefix B)
    'bge': ('BAAI/bge-small-en-v1.5', '', ''),
    'mpnet': ('sentence-transformers/all-mpnet-base-v2', '', ''),
    'me5': ('intfloat/multilingual-e5-small', 'query: ', 'passage: '),
}
DATASETS = {'scifact': 'nfcorpus', 'nfcorpus': 'scifact'}  # target: external corpus
COMPARISONS = (('stiefel', 'linear_tuned'), ('stiefel', 'a_native'), ('linear_tuned', 'a_native'))


def load(downloads, cache, ds, ext_name, model, qp, dp):
    base = downloads / ds / ds
    qrels = read_qrels(base / 'qrels' / 'test.tsv')
    doc_ids, docs = read_jsonl(base / 'corpus.jsonl', to_line)
    q_ids, queries = read_jsonl(base / 'queries.jsonl', lambda d: ' '.join(d['text'].split()))
    keep = [i for i, q in enumerate(q_ids) if q in qrels]
    q_ids, queries = [q_ids[i] for i in keep], [queries[i] for i in keep]
    _, ext = read_jsonl(downloads / ext_name / ext_name / 'corpus.jsonl', to_line)
    v = {'c': embed(model, [dp + d for d in docs], cache, _tag(f'{ds}_corpus', dp)),
         'q': embed(model, [qp + q for q in queries], cache, _tag(f'{ds}_test_queries', qp)),
         'x': embed(model, [dp + d for d in ext], cache, _tag(f'external_{ext_name}', dp))}
    return v, q_ids, doc_ids, qrels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--downloads', type=Path, default=Path('downloads'))
    p.add_argument('--cache', type=Path, default=Path('data/retrieval'))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from latentbridge.retrieval import build_methods, holm, paired_bootstrap, per_query_scores

    conditions = []
    for ds, ext_name in DATASETS.items():
        va, q_ids, doc_ids, qrels = load(args.downloads, args.cache, ds, ext_name, MODEL_A, '', '')
        for pair, (model_b, qp, dp) in PAIRS.items():
            vb, _, _, _ = load(args.downloads, args.cache, ds, ext_name, model_b, qp, dp)
            for fit, (fa, fb) in {'target_corpus': (va['c'], vb['c']), 'external': (va['x'], vb['x'])}.items():
                per_method = {}
                for s in args.seeds:
                    sub = np.random.default_rng(s).permutation(len(fa))[:int(0.8 * len(fa))]
                    built = build_methods(va['q'], vb['q'], va['c'], vb['c'], fa[sub], fb[sub], seed=s)
                    for name in ('stiefel', 'linear_tuned', 'a_native'):
                        q, c = built['methods'][name]
                        per_method.setdefault(name, []).append(
                            per_query_scores(q, c, q_ids, doc_ids, qrels)['ndcg_at_10'])
                avg = {k: np.mean(v, axis=0) for k, v in per_method.items()}  # per query, over seeds
                cond = {'dataset': ds, 'pair': f'minilm_to_{pair}', 'fit': fit, 'queries': int(len(avg['stiefel'])),
                        'mean_ndcg_at_10': {k: float(v.mean()) for k, v in avg.items()}}
                for x, y in COMPARISONS:
                    cond[f'{x}_minus_{y}'] = paired_bootstrap(avg[x] - avg[y], args.n_boot, seed=0)
                conditions.append(cond)
                print(f"{ds:8s} {pair:5s} {fit:13s} " + '  '.join(
                    f"{x}-{y}: {cond[f'{x}_minus_{y}']['mean_diff']:+.3f} "
                    f"[{cond[f'{x}_minus_{y}']['ci_low']:+.3f}, {cond[f'{x}_minus_{y}']['ci_high']:+.3f}]"
                    for x, y in COMPARISONS), flush=True)
    for x, y in COMPARISONS:
        key = f'{x}_minus_{y}'
        for cond, adj in zip(conditions, holm([c[key]['p_two_sided'] for c in conditions])):
            cond[key]['p_holm'] = adj
    out = {'task': 'E09 paired bootstrap over queries (nDCG@10, per-query mean over seeds)',
           'model_a': MODEL_A, 'pairs': {k: v[0] for k, v in PAIRS.items()}, 'seeds': args.seeds,
           'n_boot': args.n_boot, 'ci': '95% percentile', 'multiplicity': 'Holm within each comparison, 12 conditions',
           'conditions': conditions}
    args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
