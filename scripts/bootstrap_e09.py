"""Paired bootstrap over queries for E09: is Stiefel really better than tuned linear?

Rebuilds E09 conditions from the embedding cache written by scripts/beir_retrieval.py
(same models, prefixes, fits and seeds), computes per-query nDCG@10 averaged over seeds,
and bootstraps the per-query differences:
- stiefel - linear_tuned  (does the orthonormal constraint help?)
- stiefel - a_native and linear_tuned - a_native  (does translating ever beat model A alone?)
- stiefel_centered vs linear_centered, vs stiefel and vs a_native (translation + rotation)
- stiefel_auto vs linear_auto and vs a_native (centering chosen on fit pairs only), and whether
  that label-free choice matches the variant that is better on the test queries (oracle)
p-values are Holm-adjusted within each comparison family (all conditions of the run).

Without --config it reproduces the v0.3 run (3 pairs from MiniLM, SciFact and NFCorpus).
A config file has the shape of DEFAULT_CONFIG:
  models: {short_name: {name, query_prefix, doc_prefix}}
  datasets: {beir_name: {external: beir_name, ignore_identical_ids: bool}}
  pairs: [[sender, receiver], ...]

    python scripts/bootstrap_e09.py --output results/bootstrap_e09.json
    python scripts/bootstrap_e09.py --config configs/e09_phase1.json --output results/bootstrap_e09_phase1.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_retrieval import _tag, embed, read_jsonl, read_qrels  # noqa: E402
from scifact_texts import to_line  # noqa: E402

DEFAULT_CONFIG = {
    'models': {
        'minilm': {'name': 'sentence-transformers/all-MiniLM-L6-v2'},
        'bge': {'name': 'BAAI/bge-small-en-v1.5'},
        'mpnet': {'name': 'sentence-transformers/all-mpnet-base-v2'},
        'me5': {'name': 'intfloat/multilingual-e5-small', 'query_prefix': 'query: ', 'doc_prefix': 'passage: '},
    },
    'datasets': {'scifact': {'external': 'nfcorpus'}, 'nfcorpus': {'external': 'scifact'}},
    'pairs': [['minilm', 'bge'], ['minilm', 'mpnet'], ['minilm', 'me5']],
}
COMPARISONS = (('stiefel', 'linear_tuned'), ('stiefel', 'a_native'), ('linear_tuned', 'a_native'),
               ('stiefel_centered', 'linear_centered'), ('stiefel_centered', 'stiefel'),
               ('stiefel_centered', 'a_native'), ('stiefel_auto', 'linear_auto'), ('stiefel_auto', 'a_native'))


def _model(cfg, key):
    m = cfg['models'][key]
    return {'key': key, 'name': m['name'], 'query_prefix': m.get('query_prefix', ''),
            'doc_prefix': m.get('doc_prefix', '')}


def expand_conditions(cfg):
    """One entry per (dataset, pair); each is evaluated with both fits (target corpus, external)."""
    out = []
    for ds, d in cfg['datasets'].items():
        for a, b in cfg['pairs']:
            out.append({'dataset': ds, 'external': d['external'],
                        'ignore_identical_ids': bool(d.get('ignore_identical_ids', False)),
                        'pair': f'{a}_to_{b}', 'a': _model(cfg, a), 'b': _model(cfg, b)})
    return out


def load_dataset(downloads, ds):
    base = downloads / ds / ds
    qrels = read_qrels(base / 'qrels' / 'test.tsv')
    doc_ids, docs = read_jsonl(base / 'corpus.jsonl', to_line)
    q_ids, queries = read_jsonl(base / 'queries.jsonl', lambda d: ' '.join(d['text'].split()))
    keep = [i for i, q in enumerate(q_ids) if q in qrels]
    return {'qrels': qrels, 'doc_ids': doc_ids, 'docs': docs,
            'q_ids': [q_ids[i] for i in keep], 'queries': [queries[i] for i in keep]}


def load_vectors(cache, data, ds, ext_name, ext_docs, model, record=None):
    qp, dp, name = model['query_prefix'], model['doc_prefix'], model['name']
    return {'c': embed(name, [dp + d for d in data['docs']], cache, _tag(f'{ds}_corpus', dp), record),
            'q': embed(name, [qp + q for q in data['queries']], cache, _tag(f'{ds}_test_queries', qp), record),
            'x': embed(name, [dp + d for d in ext_docs], cache, _tag(f'external_{ext_name}', dp), record)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, help='JSON with models, datasets and pairs (default: the v0.3 run)')
    p.add_argument('--downloads', type=Path, default=Path('downloads'))
    p.add_argument('--cache', type=Path, default=Path('data/retrieval'))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from latentbridge.retrieval import build_methods, fit_mask, holm, paired_bootstrap, per_query_scores

    cfg = json.loads(args.config.read_text(encoding='utf-8')) if args.config else DEFAULT_CONFIG
    datasets, conditions, files = {}, [], {}
    for spec in expand_conditions(cfg):
        ds, ext_name = spec['dataset'], spec['external']
        if ds not in datasets:
            datasets[ds] = load_dataset(args.downloads, ds)
        data = datasets[ds]
        _, ext_docs = read_jsonl(args.downloads / ext_name / ext_name / 'corpus.jsonl', to_line)
        va = load_vectors(args.cache, data, ds, ext_name, ext_docs, spec['a'], files)
        vb = load_vectors(args.cache, data, ds, ext_name, ext_docs, spec['b'], files)
        mask = fit_mask(data['doc_ids'], data['q_ids'])
        fits = {'target_corpus': (va['c'][mask], vb['c'][mask]), 'external': (va['x'], vb['x'])}
        for fit, (fa, fb) in fits.items():
            per_method, choices = {}, []
            for s in args.seeds:
                sub = np.random.default_rng(s).permutation(len(fa))[:int(0.8 * len(fa))]
                built = build_methods(va['q'], vb['q'], va['c'], vb['c'], fa[sub], fb[sub], seed=s)
                choices.append(built['centering'])
                for name in ('stiefel', 'linear_tuned', 'a_native', 'ceiling_b', 'stiefel_centered', 'linear_centered',
                             'stiefel_auto', 'linear_auto'):
                    q, c = built['methods'][name]
                    per_method.setdefault(name, []).append(per_query_scores(
                        q, c, data['q_ids'], data['doc_ids'], data['qrels'],
                        exclude_same_id=spec['ignore_identical_ids'])['ndcg_at_10'])
            avg = {k: np.mean(v, axis=0) for k, v in per_method.items()}  # per query, over seeds
            cond = {'dataset': ds, 'pair': spec['pair'], 'model_a': spec['a']['name'], 'model_b': spec['b']['name'],
                    'fit': fit, 'external': ext_name, 'ignore_identical_ids': spec['ignore_identical_ids'],
                    'queries': int(len(avg['stiefel'])), 'mean_ndcg_at_10': {k: float(v.mean()) for k, v in avg.items()}}
            for x, y in COMPARISONS:
                cond[f'{x}_minus_{y}'] = paired_bootstrap(avg[x] - avg[y], args.n_boot, seed=0)
            # Did the label-free choice match the variant that is actually better on the test queries?
            oracle = {'stiefel': bool(avg['stiefel_centered'].mean() > avg['stiefel'].mean()),
                      'linear': bool(avg['linear_centered'].mean() > avg['linear_tuned'].mean())}
            cond['centering'] = {k: {'chosen_per_seed': [c[k] for c in choices], 'oracle': oracle[k],
                                     'agreement': float(np.mean([c[k] == oracle[k] for c in choices]))}
                                 for k in oracle}
            conditions.append(cond)
            m = cond['mean_ndcg_at_10']
            print(f"{ds:8s} {spec['pair']:15s} {fit:13s} ceil {m['ceiling_b']:.3f} A {m['a_native']:.3f} "
                  f"S {m['stiefel']:.3f} L {m['linear_tuned']:.3f} Sc {m['stiefel_centered']:.3f} "
                  f"Lc {m['linear_centered']:.3f} Sa {m['stiefel_auto']:.3f} La {m['linear_auto']:.3f} "
                  f"agree S {cond['centering']['stiefel']['agreement']:.1f} | S-L "
                  f"{cond['stiefel_minus_linear_tuned']['mean_diff']:+.3f} "
                  f"[{cond['stiefel_minus_linear_tuned']['ci_low']:+.3f}, "
                  f"{cond['stiefel_minus_linear_tuned']['ci_high']:+.3f}]", flush=True)
    for x, y in COMPARISONS:
        key = f'{x}_minus_{y}'
        for cond, adj in zip(conditions, holm([c[key]['p_two_sided'] for c in conditions])):
            cond[key]['p_holm'] = adj
    out = {'task': 'E09 paired bootstrap over queries (nDCG@10, per-query mean over seeds)',
           'config': cfg, 'seeds': args.seeds, 'n_boot': args.n_boot, 'ci': '95% percentile',
           'multiplicity': f'Holm within each comparison, {len(conditions)} conditions',
           'embedding_files': dict(sorted(files.items())), 'conditions': conditions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
