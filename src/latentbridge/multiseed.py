"""Repeat experiments across seeds and report mean, standard deviation and range."""
import numpy as np


def flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(flatten(v, key + '.'))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def summarize(runs):
    """runs: list of nested dicts with the same numeric leaves."""
    flat = [flatten(r) for r in runs]
    keys = sorted(set.intersection(*(set(f) for f in flat)))
    summary = {}
    for k in keys:
        vals = np.array([f[k] for f in flat])
        summary[k] = {'mean': float(vals.mean()), 'std': float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                      'min': float(vals.min()), 'max': float(vals.max())}
    return summary


def reference_metrics(result):
    """Keep the metrics that are comparable across seeds (drop timings and sizes)."""
    return {'comparisons': {k: {m: v[m] for m in ('recall_at_1', 'recall_at_5', 'changed_code_rows', 'mean_cosine')}
                            for k, v in result['comparisons'].items()},
            'geometry': result['geometry'],
            'hops': {f"hop_{h['hops']}": {'mean_cosine': h['mean_cosine'], 'recall_at_1': h['recall_at_1']}
                     for h in result['hops']}}


def semq_metrics(ctrl, comp):
    return {'floor': {k: v for k, v in ctrl['floor'].items() if v is not None},
            'controls': {k: {'semq_changed_rows': v['semq']['changed_rows'],
                             'semq_within_floor': float(v['semq']['within_floor']),
                             'uniform_changed_rows': v['uniform_baseline_changed_rows']}
                         for k, v in ctrl['variants'].items()},
            'compression': {'semq_' + k: v['mean_cosine'] for k, v in comp['semq_quant'].items()}
            | {'uniform_' + k: v['mean_cosine'] for k, v in comp['uniform_baseline'].items()}}


def run_seeds(seeds, dim=64, n=256, with_semq=False):
    from .experiment import run
    ref_runs, semq_runs = [], []
    for s in seeds:
        ref_runs.append(reference_metrics(run(seed=s, dim=dim, n=n)))
        if with_semq:
            from .semq_lab import controls, compression
            x = np.random.default_rng(s).normal(size=(n, dim))
            semq_runs.append(semq_metrics(controls(x, seed=s), compression(x)))
    out = {'scope': 'synthetic vectors; mean/std across seeds', 'seeds': list(seeds),
           'dim': dim, 'rows': n, 'reference': summarize(ref_runs)}
    if with_semq:
        out['semq'] = summarize(semq_runs)
    return out
