"""Attach embedding-file SHA-256s to a committed result JSON, only if a re-run reproduces it.

The re-run must be produced by the current scripts (which record `embedding_files`) from the
same cache. Every number and string in the committed file must appear unchanged at the same
path in the re-run (fields the re-run adds are ignored); otherwise nothing is written.

    python scripts/attach_embedding_hashes.py results/retrieval_scifact_minilm_to_me5.json rerun.json
"""
import argparse
import json
from pathlib import Path

IGNORED = ('versions', 'revision_a', 'revision_b')  # environment metadata, not results


def numeric_mismatches(committed, rerun, ignore=IGNORED, path='', rename=None):
    """[(path, committed_value, rerun_value)] for every leaf of `committed` that differs in `rerun`.
    `rename` maps a committed key to the key the current scripts write (e.g. a renamed fit)."""
    rename = rename or {}
    out = []
    if isinstance(committed, dict):
        for k, v in committed.items():
            if k in ignore:
                continue
            p = f'{path}.{k}' if path else str(k)
            k2 = rename.get(k, k)
            if not isinstance(rerun, dict) or k2 not in rerun:
                out.append((p, v, None))
            else:
                out += numeric_mismatches(v, rerun[k2], ignore, p, rename)
    elif isinstance(committed, list):
        for i, v in enumerate(committed):
            p = f'{path}[{i}]'
            if not isinstance(rerun, list) or i >= len(rerun):
                out.append((p, v, None))
            else:
                out += numeric_mismatches(v, rerun[i], ignore, p, rename)
    elif committed != rerun:
        out.append((path, committed, rerun))
    return out


def attach(committed_path, rerun_path, note, ignore=IGNORED, rename=None):
    committed = json.loads(Path(committed_path).read_text(encoding='utf-8'))
    rerun = json.loads(Path(rerun_path).read_text(encoding='utf-8'))
    bad = numeric_mismatches(committed, rerun, ignore, rename=rename)
    if bad:
        shown = '; '.join(f'{p}: {a!r} != {b!r}' for p, a, b in bad[:5])
        raise ValueError(f'{len(bad)} values differ, nothing written: {shown}')
    committed['embedding_files'] = rerun['embedding_files']
    committed['embedding_files_note'] = note
    Path(committed_path).write_text(json.dumps(committed, indent=2) + '\n', encoding='utf-8')
    return len(rerun['embedding_files'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('committed', type=Path)
    p.add_argument('rerun', type=Path)
    p.add_argument('--ignore', nargs='*', default=[], help='extra descriptive keys to skip (e.g. task)')
    p.add_argument('--rename', nargs='*', default=[], help='old=new key renames')
    p.add_argument('--note', default='SHA-256 recorded after the original run; a re-run from these files '
                   'reproduced every value in this file exactly.')
    args = p.parse_args()
    rename = dict(r.split('=', 1) for r in args.rename)
    n = attach(args.committed, args.rerun, args.note, IGNORED + tuple(args.ignore), rename)
    print(f'{args.committed}: attached {n} files')


if __name__ == '__main__':
    main()
