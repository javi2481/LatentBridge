"""E08 on retrieval: compress a corpus of embeddings and count the real bytes stored.

Every method writes an actual byte string (header, ids, codes and any per-vector metadata)
and its size is what is reported; nothing is estimated from bits per coordinate.
- fp32: raw float32 rows, the uncompressed reference container;
- uniform: reference scalar quantization, NOT SEMQ. Per row, a float32 scale (max |x|) and
  `bits` bits per coordinate on a mid-rise grid that uses all 2**bits levels;
- semq (optional, noncommercial): `Codec.quant(dim, bins)` encode, `Encoding.save`, `Codec.decode`.
Inputs are never modified: every function works on a normalized copy.
"""
import io
import struct

import numpy as np

from .geometry import rows_unit

_UNIFORM, _FP32 = b'LBUQ', b'LBF4'


def _unit32(x):
    return np.ascontiguousarray(rows_unit(x), dtype=np.float32)


def _ids_bytes(ids):
    out = bytearray()
    for i in ids:
        b = str(i).encode('utf-8')
        out += struct.pack('<H', len(b)) + b
    return bytes(out)


def _read_ids(buf, pos, n):
    ids = []
    for _ in range(n):
        (k,) = struct.unpack_from('<H', buf, pos)
        ids.append(buf[pos + 2:pos + 2 + k].decode('utf-8'))
        pos += 2 + k
    return ids, pos


def _quantize(unit, bits):
    levels = 1 << bits
    scale = np.abs(unit).max(axis=1).astype(np.float32)
    step = (2 * scale / levels)[:, None]
    q = np.clip(np.floor(unit / step + levels // 2), 0, levels - 1).astype(np.uint8)
    return q, scale


def _dequantize(q, scale, bits):
    levels = 1 << bits
    step = (2 * scale.astype(np.float64) / levels)[:, None]
    return ((q.astype(np.float64) + 0.5 - levels // 2) * step).astype(np.float32)


def uniform_serialize(x, ids, bits):
    if not 1 <= bits <= 8:
        raise ValueError('bits must be 1..8')
    unit = _unit32(x)
    n, dim = unit.shape
    q, scale = _quantize(unit, bits)
    planes = ((q[:, :, None] >> np.arange(bits - 1, -1, -1, dtype=np.uint8)) & 1).reshape(n, dim * bits)
    packed = np.packbits(planes, axis=1)
    return (_UNIFORM + struct.pack('<IIB', n, dim, bits) + _ids_bytes(ids)
            + packed.tobytes() + scale.astype('<f4').tobytes())


def uniform_deserialize(blob):
    if blob[:4] != _UNIFORM:
        raise ValueError('not a uniform container')
    n, dim, bits = struct.unpack_from('<IIB', blob, 4)
    ids, pos = _read_ids(blob, 13, n)
    row = (dim * bits + 7) // 8
    packed = np.frombuffer(blob, np.uint8, n * row, pos).reshape(n, row)
    planes = np.unpackbits(packed, axis=1)[:, :dim * bits].reshape(n, dim, bits)
    q = (planes * (1 << np.arange(bits - 1, -1, -1))).sum(axis=2).astype(np.uint8)
    scale = np.frombuffer(blob, '<f4', n, pos + n * row)
    return ids, _dequantize(q, scale, bits)


def uniform_roundtrip(x, ids, bits):
    """(reconstruction float32 [n, dim], bytes stored)."""
    blob = uniform_serialize(x, ids, bits)
    return uniform_deserialize(blob)[1], len(blob)


def fp32_serialize(x, ids):
    unit = _unit32(x)
    n, dim = unit.shape
    return _FP32 + struct.pack('<II', n, dim) + _ids_bytes(ids) + unit.astype('<f4').tobytes()


def matched_uniform_bits(x, ids, budget):
    """Largest bit width whose real container fits in `budget` bytes (None if not even 1 bit)."""
    fits = [b for b in range(1, 9) if len(uniform_serialize(x, ids, b)) <= budget]
    return max(fits) if fits else None


def semq_roundtrip(x, ids, bins):
    """SEMQ `Codec.quant` encode -> saved bytes -> decode. Returns (reconstruction, bytes stored)."""
    from semq import Codec
    unit = _unit32(x)
    ids = [str(i) for i in ids]
    pos = {i: k for k, i in enumerate(ids)}
    if len(pos) != len(ids):
        raise ValueError('ids must be unique')
    codec = Codec.quant(dim=unit.shape[1], bins=bins)
    enc = codec.encode(unit, ids=ids, manifest={})
    buf = io.BytesIO()
    enc.save(buf)
    # decode() returns rows in encoding.ids order, which SEMQ sorts; put them back in input order.
    dec = np.asarray(codec.decode(enc), dtype=np.float32)
    rec = np.empty_like(dec)
    rec[[pos[str(i)] for i in enc.ids]] = dec
    return rec, len(buf.getvalue())
