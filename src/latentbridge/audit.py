"""Separate exact bytes, numeric drift and discrete-code changes."""
import hashlib
import numpy as np
from .geometry import rows_unit, cosine_rows


def digest(x):
    x = np.ascontiguousarray(x)
    header = f'{x.dtype.str}:{x.shape}:'.encode()
    return hashlib.sha256(header + x.tobytes()).hexdigest()


def codes(x, bits=4):
    """Independent uniform baseline, NOT the SEMQ algorithm."""
    if not 2 <= bits <= 8:
        raise ValueError('bits must be 2..8')
    unit = rows_unit(x)
    levels = (1 << bits) - 1
    return np.rint((unit + 1) * levels / 2).astype(np.uint8)


def decode(q, bits=4):
    return np.asarray(q, dtype=np.float64) * 2 / ((1 << bits) - 1) - 1


def audit(a, b, bits=4):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError('shape mismatch')
    ca, cb = codes(a, bits), codes(b, bits)
    changed = np.any(ca != cb, axis=1)
    return {'exact_digest_match': digest(a) == digest(b),
            'max_abs_error': float(np.max(np.abs(a.astype(float)-b.astype(float)))),
            'mean_cosine': float(cosine_rows(a,b).mean()),
            'changed_code_rows': int(changed.sum()),
            'mean_code_hamming_fraction': float(np.mean(ca != cb))}


def semq_audit(a, b, bins=8):
    """Optional real SDK adapter; requires explicit noncommercial use."""
    from semq import Codec
    if np.shape(a) != np.shape(b):
        raise ValueError('shape mismatch')
    a, b = (np.ascontiguousarray(rows_unit(v), dtype=np.float32) for v in (a,b))
    ids = [f'row-{i:06d}' for i in range(len(a))]
    codec = Codec.quant(dim=a.shape[1], bins=bins)
    manifest = {'experiment': 'latentbridge-audit-v1'}
    reference = codec.encode(a, ids=ids, manifest=manifest)
    candidate = codec.encode(b, ids=ids, manifest=manifest)
    return reference.diff(candidate).as_dict()
