"""Generate paired embeddings from two models for E07 (run on your own machine).

Not executed in the lab's CI or in the environment that produced v0.2 results
(model downloads were blocked there). Requires: pip install sentence-transformers

Usage:
    python scripts/make_embeddings.py textos.txt \
        --model-a sentence-transformers/all-MiniLM-L6-v2 \
        --model-b BAAI/bge-small-en-v1.5 --out data/
    latentbridge-crossmodel --emb-a data/a.npy --emb-b data/b.npy --output results/crossmodel_real.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('texts', type=Path, help='UTF-8 file, one text per line')
    p.add_argument('--model-a', required=True)
    p.add_argument('--model-b', required=True)
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--limit', type=int, default=5000)
    args = p.parse_args()
    from sentence_transformers import SentenceTransformer
    texts = [t.strip() for t in args.texts.read_text(encoding='utf-8').splitlines() if t.strip()][:args.limit]
    if len(texts) < 100:
        raise SystemExit('Use at least 100 distinct texts')
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {'texts_file': str(args.texts), 'rows': len(texts)}
    for tag, name in (('a', args.model_a), ('b', args.model_b)):
        model = SentenceTransformer(name)
        emb = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
        np.save(args.out / f'{tag}.npy', emb.astype(np.float32))
        meta[f'model_{tag}'] = name
        meta[f'dim_{tag}'] = int(emb.shape[1])
    (args.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
