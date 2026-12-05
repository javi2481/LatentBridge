"""E09: cross-model retrieval on a BEIR dataset (run on your own machine; needs sentence-transformers).

Test queries are embedded with model A, mapped into model B's space and searched in the
BEIR corpus (e.g. SciFact, NFCorpus) embedded with B. Maps are fitted on paired document embeddings, never on queries:
- fit=target_corpus: the searched corpus itself (transductive: the search corpus, but no queries
  and no relevance labels are used; called scifact_corpus in the first SciFact results);
- fit=external: another public corpus, disjoint from the target dataset.
Each seed fits on a random 80% of the fit pairs (and re-runs the internal tuning split).

    python scripts/beir_retrieval.py downloads/scifact/scifact \
        --external downloads/nfcorpus/nfcorpus/corpus.jsonl \
        --model-a sentence-transformers/all-MiniLM-L6-v2 --model-b BAAI/bge-small-en-v1.5 \
        --cache data/retrieval --output results/retrieval_scifact_minilm_to_bge.json
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_embeddings import _revision, _versions  # noqa: E402
from scifact_texts import to_line  # noqa: E402


def read_jsonl(path, text_fn):
    ids, texts = [], []
    with open(path, encoding='utf-8') as f:
        for raw in f:
            d = json.loads(raw)
            t = text_fn(d)
            if t:
                ids.append(str(d['_id']))
                texts.append(t)
    return ids, texts


def read_qrels(path):
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if int(row['score']) > 0:
                qrels.setdefault(row['query-id'], {})[row['corpus-id']] = int(row['score'])
    return qrels


def _tag(base, prefix):
    """Cache tag; texts embedded with a prefix get their own file."""
    return base + (f'__prefix_{hashlib.sha256(prefix.encode()).hexdigest()[:8]}' if prefix else '')


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def texts_sha256(texts):
    """Digest of the exact input texts, in order (each text is length-prefixed)."""
    h = hashlib.sha256()
    for t in texts:
        b = t.encode('utf-8')
        h.update(len(b).to_bytes(8, 'little') + b)
    return h.hexdigest()


def embed(name, texts, cache, tag, record=None):
    """Load or compute embeddings. The cache key is (model, tag), not the texts, so a cache file
    whose row count differs from the texts is rejected. With `record`, store the file's SHA-256,
    shape and the digest of the texts under the file name."""
    path = cache / f"{name.replace('/', '__')}__{tag}.npy"
    if path.exists():
        emb = np.load(path)
    else:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(name).encode(texts, normalize_embeddings=True, batch_size=64,
                                               show_progress_bar=True).astype(np.float32)
        np.save(path, emb)
    if len(emb) != len(texts):
        raise ValueError(f'{path.name} has {len(emb)} rows but {len(texts)} texts were given (stale cache?)')
    if record is not None:
        record[path.name] = {'sha256': file_sha256(path), 'rows': int(emb.shape[0]), 'dim': int(emb.shape[1]),
                             'texts_sha256': texts_sha256(texts)}
    return emb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('beir_dir', type=Path, help='folder with corpus.jsonl, queries.jsonl, qrels/test.tsv')
    p.add_argument('--external', type=Path, required=True, help='corpus.jsonl of a disjoint dataset')
    p.add_argument('--model-a', required=True)
    p.add_argument('--model-b', required=True)
    p.add_argument('--cache', type=Path, default=Path('data/retrieval'))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--query-prefix-a', default='', help='instruction prepended to queries for model A')
    p.add_argument('--query-prefix-b', default='', help='instruction prepended to queries for model B '
                   '(e.g. bge: "Represent this sentence for searching relevant passages: ")')
    p.add_argument('--doc-prefix-a', default='', help='prepended to corpus and external documents for model A')
    p.add_argument('--doc-prefix-b', default='', help='prepended to documents for model B (e.g. e5: "passage: ")')
    p.add_argument('--ignore-identical-ids', action='store_true',
                   help='exclude the document whose id equals the query id from ranking (BEIR default for ArguAna)')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from latentbridge.multiseed import summarize
    from latentbridge.retrieval import evaluate_retrieval, fit_mask

    args.cache.mkdir(parents=True, exist_ok=True)
    qrels = read_qrels(args.beir_dir / 'qrels' / 'test.tsv')
    doc_ids, docs = read_jsonl(args.beir_dir / 'corpus.jsonl', to_line)
    q_ids, queries = read_jsonl(args.beir_dir / 'queries.jsonl', lambda d: ' '.join(d['text'].split()))
    keep = [i for i, q in enumerate(q_ids) if q in qrels]
    q_ids, queries = [q_ids[i] for i in keep], [queries[i] for i in keep]
    _, ext = read_jsonl(args.external, to_line)

    vec, files = {}, {}
    ds = args.beir_dir.name  # cache tags must depend on the dataset
    prefixes = {'a': (args.query_prefix_a, args.doc_prefix_a), 'b': (args.query_prefix_b, args.doc_prefix_b)}
    for tag, name in (('a', args.model_a), ('b', args.model_b)):
        qp, dp = prefixes[tag]
        vec[f'c_{tag}'] = embed(name, [dp + d for d in docs], args.cache, _tag(f'{ds}_corpus', dp), files)
        vec[f'q_{tag}'] = embed(name, [qp + q for q in queries], args.cache, _tag(f'{ds}_test_queries', qp), files)
        vec[f'x_{tag}'] = embed(name, [dp + d for d in ext], args.cache,
                                _tag(f'external_{args.external.parent.name}', dp), files)

    mask = fit_mask(doc_ids, q_ids)  # never fit a transductive map on documents that are test queries
    fits = {'target_corpus': (vec['c_a'][mask], vec['c_b'][mask]), 'external': (vec['x_a'], vec['x_b'])}
    result = {'task': f'E09 cross-model retrieval, BEIR {ds} test split', 'dataset': ds, 'k': 10,
              'queries': len(q_ids), 'corpus_docs': len(doc_ids), 'external_docs': len(ext),
              'external_file': str(args.external), 'seeds': args.seeds,
              'ignore_identical_ids': args.ignore_identical_ids,
              'target_fit_docs_excluded_as_queries': int((~mask).sum()),
              'model_a': args.model_a, 'revision_a': _revision(args.model_a), 'dim_a': int(vec['q_a'].shape[1]),
              'model_b': args.model_b, 'revision_b': _revision(args.model_b), 'dim_b': int(vec['q_b'].shape[1]),
              'query_prefix_a': args.query_prefix_a, 'query_prefix_b': args.query_prefix_b,
              'doc_prefix_a': args.doc_prefix_a, 'doc_prefix_b': args.doc_prefix_b, 'versions': _versions(),
              'embedding_files': files, 'fits': {}}
    for fit_name, (fa, fb) in fits.items():
        runs = []
        for s in args.seeds:
            sub = np.random.default_rng(s).permutation(len(fa))[:int(0.8 * len(fa))]
            runs.append(evaluate_retrieval(vec['q_a'], vec['q_b'], vec['c_a'], vec['c_b'], fa[sub], fb[sub],
                                           q_ids, doc_ids, qrels, seed=s,
                                           exclude_same_id=args.ignore_identical_ids))
        result['fits'][fit_name] = {'summary': summarize(runs),
                                    'per_seed': [{'ridge': r['ridge'], 'anchors': r['anchors']} for r in runs]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for fit_name, f in result['fits'].items():
        print(f'fit={fit_name}')
        for k, v in f['summary'].items():
            if k.endswith(('ndcg_at_10', 'recall_at_10')):
                print(f"  {k:42s} {v['mean']:.3f} +- {v['std']:.3f}")


if __name__ == '__main__':
    main()
