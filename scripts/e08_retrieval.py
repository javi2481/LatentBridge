"""E08 on real retrieval: compress the receiver's corpus embeddings and measure nDCG@10 / Recall@10.

Needs the SEMQ SDK (optional, noncommercial research: pip install -e '.[semq]') and the E09
embedding cache (scripts/beir_retrieval.py or scripts/bootstrap_e09.py). Receiver: multilingual-e5-small.
Query modes, all against the same compressed corpus:
- direct: queries embedded by the receiver;
- mapped_target / mapped_external: MiniLM queries mapped with stiefel_auto, fitted on FP32 document
  pairs (target corpus minus query ids, or the external corpus), 5 seeds as in E09, per-query mean.
The original corpus array is hashed before and after; the run fails if it changed.

    python scripts/e08_retrieval.py --output results/e08_retrieval.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_retrieval import read_jsonl  # noqa: E402
from bootstrap_e09 import DEFAULT_CONFIG, _model, load_dataset, load_vectors  # noqa: E402
from scifact_texts import to_line  # noqa: E402

DATASETS = {'scifact': 'nfcorpus', 'nfcorpus': 'scifact'}


def mapped_queries(va, vb, fit_a, fit_b, seeds):
    from latentbridge.retrieval import build_methods
    qs, choices = [], []
    for s in seeds:
        sub = np.random.default_rng(s).permutation(len(fit_a))[:int(0.8 * len(fit_a))]
        built = build_methods(va['q'], vb['q'], va['c'], vb['c'], fit_a[sub], fit_b[sub], seed=s)
        qs.append(built['methods']['stiefel_auto'][0])
        choices.append(built['centering']['stiefel'])
    return qs, choices


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--downloads', type=Path, default=Path('downloads'))
    p.add_argument('--cache', type=Path, default=Path('data/retrieval'))
    p.add_argument('--bins', type=int, nargs='+', default=[2, 4, 8, 16])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from latentbridge.audit import digest
    from latentbridge.e08 import build_variants, compare_variants, per_query_table
    from latentbridge.retrieval import fit_mask

    sender, receiver = _model(DEFAULT_CONFIG, 'minilm'), _model(DEFAULT_CONFIG, 'me5')
    files, tables, datasets = {}, {}, {}
    for ds, ext in DATASETS.items():
        data = load_dataset(args.downloads, ds)
        _, ext_docs = read_jsonl(args.downloads / ext / ext / 'corpus.jsonl', to_line)
        va = load_vectors(args.cache, data, ds, ext, ext_docs, sender, files)
        vb = load_vectors(args.cache, data, ds, ext, ext_docs, receiver, files)
        corpus, before = vb['c'], digest(vb['c'])
        variants, meta = build_variants(corpus, data['doc_ids'], bins_list=args.bins)
        mask = fit_mask(data['doc_ids'], data['q_ids'])
        q_target, c_target = mapped_queries(va, vb, va['c'][mask], vb['c'][mask], args.seeds)
        q_ext, c_ext = mapped_queries(va, vb, va['x'], vb['x'], args.seeds)
        query_sets = {'direct': [vb['q']], 'mapped_target': q_target, 'mapped_external': q_ext}
        tables[ds] = per_query_table(query_sets, variants, data['q_ids'], data['doc_ids'], data['qrels'])
        after = digest(vb['c'])
        if after != before:
            raise RuntimeError(f'{ds}: the original corpus array changed during the experiment')
        datasets[ds] = {'external': ext, 'queries': len(data['q_ids']), 'corpus_docs': len(data['doc_ids']),
                        'corpus_sha256_before': before, 'corpus_sha256_after': after, 'variants': meta,
                        'stiefel_centering_chosen': {'mapped_target': c_target, 'mapped_external': c_ext},
                        'mean': {mode: {v: {m: float(s[m].mean()) for m in s} for v, s in t.items()}
                                 for mode, t in tables[ds].items()}}
        for mode, t in tables[ds].items():
            line = '  '.join(f"{v} {s['ndcg_at_10'].mean():.3f}" for v, s in t.items())
            print(f'{ds:8s} {mode:15s} {line}', flush=True)

    pairs = [(v, 'fp32') for v in next(iter(datasets.values()))['variants'] if v != 'fp32']
    pairs += sorted({(v, m['matched_uniform']) for d in datasets.values() for v, m in d['variants'].items()
                     if m.get('matched_uniform')})
    out = {'task': 'E08 on retrieval: corpus compression vs FP32 (BEIR test split)',
           'receiver': receiver, 'sender_for_mapped_queries': sender, 'map': 'stiefel_auto (fitted on FP32 pairs)',
           'seeds': args.seeds, 'semq_bins': args.bins, 'n_boot': args.n_boot, 'ci': '95% percentile',
           'p_value_note': f'bootstrap p; 0.0 means no resample crossed zero (p < {1 / args.n_boot:g})',
           'multiplicity': 'Holm within each family (vs_fp32 or vs_matched_uniform) x metric, '
                           'across datasets, query modes and variants',
           'bytes_note': 'bytes_total is the length of the serialized container: header, ids, codes and '
                         'per-vector metadata (uniform: one float32 scale per row; SEMQ: Encoding.save)',
           'embedding_files': dict(sorted(files.items())), 'datasets': datasets,
           'comparisons': compare_variants(tables, pairs, args.n_boot)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
