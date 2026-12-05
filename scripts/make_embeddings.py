"""Generate paired embeddings from two models for E07 (run on your own machine).

Not executed in CI. Requires: pip install sentence-transformers
meta.json records library versions and the Hugging Face commit of each model.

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


def _versions():
    import platform
    import sentence_transformers
    import torch
    import transformers
    return {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
            'transformers': transformers.__version__, 'sentence_transformers': sentence_transformers.__version__}


def _revision(name):
    """Hugging Face commit of the cached model snapshot (None if it cannot be resolved)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(name, local_files_only=True)).name
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('texts', type=Path, help='UTF-8 file, one text per line')
    p.add_argument('--model-a', required=True)
    p.add_argument('--model-b', required=True)
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--prefix-a', default='', help='prepended to every text for model A')
    p.add_argument('--prefix-b', default='', help='prepended to every text for model B (e.g. e5: "passage: ")')
    p.add_argument('--limit', type=int, default=5000)
    args = p.parse_args()
    from sentence_transformers import SentenceTransformer
    texts = [t.strip() for t in args.texts.read_text(encoding='utf-8').splitlines() if t.strip()][:args.limit]
    if len(texts) < 100:
        raise SystemExit('Use at least 100 distinct texts')
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {'texts_file': str(args.texts), 'rows': len(texts), 'versions': _versions()}
    for tag, name in (('a', args.model_a), ('b', args.model_b)):
        model = SentenceTransformer(name)
        pre = args.prefix_a if tag == 'a' else args.prefix_b
        meta[f'prefix_{tag}'] = pre
        emb = model.encode([pre + t for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
        np.save(args.out / f'{tag}.npy', emb.astype(np.float32))
        meta[f'model_{tag}'] = name
        meta[f'revision_{tag}'] = _revision(name)
        meta[f'max_seq_length_{tag}'] = int(model.max_seq_length)
        meta[f'dim_{tag}'] = int(emb.shape[1])
    (args.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
