"""E08 on retrieval: corpus compression with real byte counts (uniform baseline always; SEMQ optional)."""
import numpy as np
import pytest

from latentbridge.audit import digest
from latentbridge.compression import (fp32_serialize, matched_uniform_bits, uniform_deserialize,
                                      uniform_roundtrip, uniform_serialize)
from latentbridge.geometry import cosine_rows, rows_unit


@pytest.fixture(scope='module')
def corpus():
    return rows_unit(np.random.default_rng(3).normal(size=(64, 48))).astype(np.float32)


IDS = [f'doc-{i}' for i in range(64)]


def test_uniform_serialization_round_trips_exactly(corpus):
    blob = uniform_serialize(corpus, IDS, bits=3)
    ids, rec = uniform_deserialize(blob)
    assert ids == IDS
    rec2, nbytes = uniform_roundtrip(corpus, IDS, bits=3)
    assert nbytes == len(blob)
    assert np.array_equal(rec, rec2)


def test_uniform_byte_count_includes_codes_scales_ids_and_header(corpus):
    blob = uniform_serialize(corpus, IDS, bits=4)
    codes = 64 * (48 * 4 // 8)
    scales = 64 * 4
    ids = sum(len(i.encode()) for i in IDS)
    assert len(blob) > codes + scales + ids  # header and id lengths are counted too
    assert len(blob) < codes + scales + ids + 64 * 4 + 256


def test_more_bits_reconstruct_better(corpus):
    cos = [cosine_rows(corpus, uniform_roundtrip(corpus, IDS, b)[0]).mean() for b in (2, 4, 8)]
    assert cos[0] < cos[1] < cos[2] and cos[2] > 0.999


def test_fp32_container_is_larger_than_any_quantized_one(corpus):
    assert len(fp32_serialize(corpus, IDS)) > len(uniform_serialize(corpus, IDS, 8))


def test_matched_bits_never_exceed_the_budget(corpus):
    budget = len(uniform_serialize(corpus, IDS, 3)) + 5
    bits = matched_uniform_bits(corpus, IDS, budget)
    assert bits == 3
    assert matched_uniform_bits(corpus, IDS, 10) is None


def test_roundtrip_does_not_modify_the_original(corpus):
    before = digest(corpus)
    uniform_roundtrip(corpus, IDS, 2)
    fp32_serialize(corpus, IDS)
    assert digest(corpus) == before


def test_semq_roundtrip_counts_real_bytes_and_leaves_input_untouched(corpus):
    pytest.importorskip('semq')
    from latentbridge.compression import semq_roundtrip
    before = digest(corpus)
    rec, nbytes = semq_roundtrip(corpus, IDS, bins=8)
    assert digest(corpus) == before
    assert rec.shape == corpus.shape
    assert nbytes > 64 * 48 * 4 // 8  # 4 bits per coordinate plus metadata
    assert cosine_rows(corpus, rec).min() > 0.9  # row i reconstructs input row i


def test_semq_roundtrip_keeps_input_order_with_ids_semq_sorts_differently(corpus):
    pytest.importorskip('semq')
    from latentbridge.compression import semq_roundtrip
    ids = [str(i) for i in range(len(corpus))]  # SEMQ orders '10' before '2'
    rec, _ = semq_roundtrip(corpus, ids, bins=8)
    assert cosine_rows(corpus, rec).min() > 0.9
    with pytest.raises(ValueError, match='unique'):
        semq_roundtrip(corpus, ['a'] * len(corpus), bins=8)
