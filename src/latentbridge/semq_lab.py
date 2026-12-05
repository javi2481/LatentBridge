"""E06/E08: real SEMQ SDK controls (optional, noncommercial research only).

Requires `pip install -e '.[semq]'`. Every function here calls the actual SEMQ
library; nothing falls back to the uniform reference baseline silently.
Null rebuilds are SIMULATED as small float32 perturbations of the same corpus,
standing in for re-embedding on other hardware or batch sizes.
"""
import numpy as np
from .geometry import rows_unit, cosine_rows
from .audit import audit, codes, decode
from .evaluation import recall_at_k


def _unit32(x):
    return np.ascontiguousarray(rows_unit(x), dtype=np.float32)


def _summary(diff, floor):
    hams = sorted(h for _, h in diff.changed)
    p99 = hams[len(hams) - len(hams) // 100 - 1] if hams else 0
    verdict = diff.evaluate(floor, per_row=True)
    return {'changed_rows': len(hams), 'p99_hamming': int(p99),
            'max_hamming': int(hams[-1]) if hams else 0,
            'within_floor': bool(verdict.passed),
            'reasons': list(verdict.reasons)}


def controls(x, bins=8, nulls=5, null_scale=1e-5, seed=0):
    """Calibrate a SEMQ Floor from simulated null rebuilds, then score controls."""
    from semq import Codec, Floor
    rng = np.random.default_rng(seed)
    ref = _unit32(x)
    n, dim = ref.shape
    ids = [f'row-{i:06d}' for i in range(n)]
    manifest = {'encoder': 'synthetic', 'encoder_revision': '1'}
    codec = Codec.quant(dim=dim, bins=bins)
    reference = codec.encode(ref, ids=ids, manifest=manifest)

    def enc(v):
        return codec.encode(_unit32(v), ids=ids, manifest=manifest)

    null_diffs = [reference.diff(enc(ref + rng.normal(scale=null_scale, size=ref.shape)))
                  for _ in range(nulls)]
    floor = Floor.measure(null_diffs, per_row=True)
    swapped = ref.copy()
    swapped[0] = _unit32(rng.normal(size=(1, dim)))[0]
    variants = {
        'identity': ref.copy(),
        'held_out_null': ref + rng.normal(scale=null_scale, size=ref.shape),
        'noise_1e-6': ref + rng.normal(scale=1e-6, size=ref.shape),
        'noise_1e-3': ref + rng.normal(scale=1e-3, size=ref.shape),
        'noise_1e-2': ref + rng.normal(scale=1e-2, size=ref.shape),
        'one_row_replaced': swapped,
        'rows_shifted': np.roll(ref, 1, axis=0),
        'random': rng.normal(size=ref.shape),
    }
    results = {}
    for name, v in variants.items():
        results[name] = {'semq': _summary(reference.diff(enc(v)), floor),
                         'uniform_baseline_changed_rows': audit(ref, v)['changed_code_rows']}
    return {'config': f'quant(dim={dim}, bins={bins})', 'null_rebuilds': nulls,
            'null_scale_simulated': null_scale,
            'floor': {'changed_rows': floor.changed_rows, 'total_rows': floor.total_rows,
                      'hamming_p99': floor.hamming, 'max_hamming': floor.max_hamming},
            'variants': results}


def compression(x, bins_list=(4, 8, 16)):
    """Lossy reconstruction from SEMQ decode vs the uniform reference baseline."""
    from semq import Codec
    ref = _unit32(x)
    n, dim = ref.shape
    ids = [f'row-{i:06d}' for i in range(n)]
    targets = np.arange(n)
    out = {'fp32_bytes_per_vector': dim * 4, 'semq_quant': {}, 'uniform_baseline': {}}
    for bins in bins_list:
        codec = Codec.quant(dim=dim, bins=bins)
        rec = codec.decode(codec.encode(ref, ids=ids, manifest={}))
        out['semq_quant'][f'bins={bins}'] = {
            'bytes_per_vector': int(codec.config.bytes_per_vector),
            'mean_cosine': float(cosine_rows(ref, rec).mean()),
            'recall_at_1': recall_at_k(rec, ref, targets)}
    for bits in (2, 4, 8):
        rec = decode(codes(ref, bits), bits)
        out['uniform_baseline'][f'bits={bits}'] = {
            'ideal_packed_bytes_per_vector': (dim * bits + 7) // 8,
            'mean_cosine': float(cosine_rows(ref, rec).mean()),
            'recall_at_1': recall_at_k(rec, ref, targets)}
    return out
