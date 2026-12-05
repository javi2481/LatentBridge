"""Turn the BEIR SciFact corpus into one text per line for scripts/make_embeddings.py.

Input: corpus.jsonl from the public BEIR release
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
(SciFact, Wadden et al. 2020, CC BY-NC 2.0). The file is parsed as JSON; no downloaded code runs.

Each line is "title. abstract" with whitespace collapsed. Writes texts.txt and ids.txt (same order).

    python scripts/scifact_texts.py downloads/scifact/scifact/corpus.jsonl --out data/scifact
"""
import argparse
import json
from pathlib import Path


def to_line(doc):
    title, text = doc.get('title', '').strip(), doc.get('text', '').strip()
    joined = f'{title}. {text}' if title and text else (title or text)
    return ' '.join(joined.split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('corpus', type=Path)
    p.add_argument('--out', type=Path, default=Path('data/scifact'))
    args = p.parse_args()
    ids, lines = [], []
    with open(args.corpus, encoding='utf-8') as f:
        for raw in f:
            doc = json.loads(raw)
            line = to_line(doc)
            if line:
                ids.append(str(doc['_id']))
                lines.append(line)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'texts.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (args.out / 'ids.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
    print(f'{len(lines)} documents -> {args.out}')


if __name__ == '__main__':
    main()
