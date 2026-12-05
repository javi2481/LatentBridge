"""Build paired word embeddings from two independently trained word-vector models.

Input: two word2vec-text files (optionally .gz), e.g. the GloVe releases
published by gensim-data on GitHub:
  https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
  https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-100/glove-twitter-100.gz
Files are parsed as plain numbers here; no downloaded code is executed.

Rows are the N most frequent words of model A (file order) that are lowercase
alphabetic and also exist in model B. Output: a.npy, b.npy, words.txt, meta.json.

    python scripts/glove_pairs.py wiki.gz twitter.gz --rows 20000 --out data/glove
    latentbridge-crossmodel --emb-a data/glove/a.npy --emb-b data/glove/b.npy
"""
import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

WORD = re.compile(r'^[a-z]{2,}$')


def _open(path):
    return gzip.open(path, 'rt', encoding='utf-8', errors='replace') if str(path).endswith('.gz') \
        else open(path, encoding='utf-8', errors='replace')


def read_vectors(path, wanted=None, limit=None):
    """Return {word: vector}; keep only `wanted` words if given, stop after `limit` kept words."""
    out = {}
    with _open(path) as f:
        header = f.readline().split()
        dim = int(header[1]) if len(header) == 2 else len(header) - 1
        for line in f:
            parts = line.rstrip().split(' ')
            if len(parts) != dim + 1:
                continue
            w = parts[0]
            if (wanted is None and WORD.match(w)) or (wanted is not None and w in wanted):
                out[w] = np.asarray(parts[1:], dtype=np.float32)
                if limit and len(out) >= limit:
                    break
    return out, dim


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model_a', type=Path)
    p.add_argument('model_b', type=Path)
    p.add_argument('--rows', type=int, default=20000)
    p.add_argument('--out', type=Path, default=Path('data/glove'))
    args = p.parse_args()
    cand, dim_a = read_vectors(args.model_a, limit=args.rows * 2)
    vec_b, dim_b = read_vectors(args.model_b, wanted=set(cand))
    words = [w for w in cand if w in vec_b][:args.rows]
    if len(words) < 100:
        raise SystemExit('Fewer than 100 shared words')
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / 'a.npy', np.stack([cand[w] for w in words]))
    np.save(args.out / 'b.npy', np.stack([vec_b[w] for w in words]))
    (args.out / 'words.txt').write_text('\n'.join(words) + '\n', encoding='utf-8')
    meta = {'model_a': args.model_a.name, 'model_b': args.model_b.name, 'rows': len(words),
            'dim_a': dim_a, 'dim_b': dim_b, 'selection': 'most frequent lowercase alphabetic words of A present in B'}
    (args.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
