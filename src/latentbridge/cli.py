import argparse
import json
from pathlib import Path
from .experiment import run


def _emit(result, output):
    text = json.dumps(result, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)


def main():
    p = argparse.ArgumentParser(description='LatentBridge research lab')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--seeds', type=int, nargs='+', help='Run several seeds and report mean/std instead of one run')
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--output', type=Path)
    p.add_argument('--semq', action='store_true',
                   help='Add real SEMQ controls with a calibrated Floor and SEMQ compression (noncommercial research only)')
    p.add_argument('--upstream', action='store_true', help='Execute actual optional SEMQ and PMTP (noncommercial research only)')
    args = p.parse_args()
    if args.seeds:
        from .multiseed import run_seeds
        _emit(run_seeds(args.seeds, args.dim, args.rows, with_semq=args.semq), args.output)
        return
    result = run(args.seed, args.dim, args.rows, args.upstream)
    if args.semq:
        import numpy as np
        from .semq_lab import controls, compression
        x = np.random.default_rng(args.seed).normal(size=(args.rows, args.dim))
        result['semq_controls'] = controls(x, seed=args.seed)
        result['semq_compression'] = compression(x)
    _emit(result, args.output)


def crossmodel_main():
    p = argparse.ArgumentParser(description='E07: cross-model alignment (Stiefel vs linear vs relative)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--emb-a', type=Path, help='.npy embeddings from model A (rows paired with --emb-b)')
    p.add_argument('--emb-b', type=Path, help='.npy embeddings from model B')
    p.add_argument('--tune', action='store_true',
                   help='also report ridge/anchors tuned on an internal split of training pairs (real embeddings)')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    from .crossmodel import run_synthetic, run_files
    if bool(args.emb_a) != bool(args.emb_b):
        p.error('--emb-a and --emb-b must be given together')
    if args.tune and not args.emb_a:
        p.error('--tune is only supported with --emb-a/--emb-b')
    result = run_files(args.emb_a, args.emb_b, args.seeds, args.tune) if args.emb_a else run_synthetic(args.seeds)
    _emit(result, args.output)


if __name__ == '__main__':
    main()
