"""Audit vs impact (README question 1) on real retrieval: SciFact and NFCorpus, receiver
multilingual-e5-small, direct test queries. Needs the optional SEMQ SDK and the E09 cache.

For each perturbation of the corpus (SEMQ decode, uniform quantization at matched bytes,
Gaussian noise, and identity as control), cross per document:
- detected by SEMQ (Floor per row, calibrated from simulated null rebuilds as in E06);
- detected by the uniform reference audit (4-bit codes; NOT SEMQ);
- affects the ranking: replacing only that document changes the top-10 of >= 1 query.
The joint effect of the whole perturbation on nDCG@10 / Recall@10 is bootstrapped over queries (Holm).

    python scripts/audit_impact.py --output results/audit_impact.json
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
NOISE = (1e-3, 1e-2, 3e-2)


def perturbations(corpus, ids, bins_list, seed=0):
    from latentbridge.e08 import build_variants
    from latentbridge.geometry import rows_unit
    variants, meta = build_variants(corpus, ids, bins_list=bins_list)
    out = {'identity': np.array(corpus, copy=True)}
    for b in bins_list:
        out[f'semq_bins{b}'] = variants[f'semq_bins{b}']
        u = meta[f'semq_bins{b}']['matched_uniform']
        if u is not None:  # None: no uniform width fits SEMQ's byte budget
            out[u] = variants[u]
    rng = np.random.default_rng(seed)
    for s in NOISE:
        out[f'noise_{s:g}'] = rows_unit(corpus + rng.normal(scale=s, size=corpus.shape)).astype(np.float32)
    return out, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--downloads', type=Path, default=Path('downloads'))
    p.add_argument('--cache', type=Path, default=Path('data/retrieval'))
    p.add_argument('--bins', type=int, nargs='+', default=[4, 8])
    p.add_argument('--audit-bins', type=int, default=8, help='SEMQ codec bins used to audit (E06 setting)')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from latentbridge.audit import digest
    from latentbridge.e08 import compare_variants, per_query_table
    from latentbridge.impact import confusion, isolated_impact, reference_audit_flags, semq_floor_flags

    files, tables, datasets = {}, {}, {}
    receiver = _model(DEFAULT_CONFIG, 'me5')
    for ds, ext in DATASETS.items():
        data = load_dataset(args.downloads, ds)
        _, ext_docs = read_jsonl(args.downloads / ext / ext / 'corpus.jsonl', to_line)
        vb = load_vectors(args.cache, data, ds, ext, ext_docs, receiver, files)
        corpus, before = vb['c'], digest(vb['c'])
        ids = data['doc_ids']
        perts, meta = perturbations(corpus, ids, args.bins)
        rows = {}
        for name, pert in perts.items():
            impact = isolated_impact(vb['q'], corpus, pert, k=args.k)
            semq = semq_floor_flags(corpus, pert, ids, bins=args.audit_bins)
            ref = reference_audit_flags(corpus, pert)
            detectors = {'semq_floor': semq['flagged'], 'semq_any_code_change': semq['changed'],
                         'reference_uniform_4bit': ref}
            rows[name] = {'affects_top_k_set': int(impact['changes_top_k_set'].sum()),
                          'affects_top_k_order': int(impact['changes_top_k_order'].sum()),
                          'semq_within_floor': semq['within_floor'], 'semq_floor': semq['floor'],
                          'confusion': {f'{det}|{imp}': confusion(flags, impact[f'changes_top_k_{imp}'])
                                        for det, flags in detectors.items() for imp in ('set', 'order')}}
            c = rows[name]['confusion']
            print(f"{ds:8s} {name:15s} affects(set) {rows[name]['affects_top_k_set']:5d}  "
                  f"semq_floor {c['semq_floor|set']}  ref {c['reference_uniform_4bit|set']}", flush=True)
        tables[ds] = per_query_table({'direct': [vb['q']]}, {'fp32': corpus, **perts},
                                     data['q_ids'], ids, data['qrels'])
        after = digest(vb['c'])
        if after != before:
            raise RuntimeError(f'{ds}: the original corpus array changed during the audit')
        datasets[ds] = {'queries': len(data['q_ids']), 'corpus_docs': len(ids), 'corpus_sha256_before': before,
                        'corpus_sha256_after': after, 'compression_meta': meta, 'perturbations': rows}
    names = [n for n in next(iter(tables.values()))['direct'] if n != 'fp32']
    out = {'task': 'Audit vs impact: flagged documents vs documents that change the top-k (BEIR test split)',
           'receiver': receiver, 'queries': 'direct (receiver) test queries', 'k': args.k,
           'impact_definition': 'isolated: replacing only this document changes the top-k set (or order) '
                                'of at least one test query; ties broken by corpus index',
           'semq_audit': f'Codec.quant(dim, bins={args.audit_bins}); Floor.measure(per_row=True) on 5 simulated '
                         'null rebuilds (Gaussian 1e-5); flagged = Verdict.rows (hamming above floor.max_hamming)',
           'reference_audit': 'uniform 4-bit codes on [-1, 1] (latentbridge.audit.codes); NOT SEMQ',
           'noise_note': 'Gaussian noise per coordinate, then rows renormalized; seed 0',
           'n_boot': args.n_boot, 'p_value_note': f'0.0 means p < {1 / args.n_boot:g}',
           'multiplicity': 'Holm within each metric across datasets and perturbations',
           'embedding_files': dict(sorted(files.items())), 'datasets': datasets,
           'joint_effect_vs_fp32': compare_variants(tables, [(n, 'fp32') for n in names], args.n_boot)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
