"""Audit vs impact: which perturbed documents are flagged, and which change a top-k ranking."""
import numpy as np
import pytest

from latentbridge.audit import digest
from latentbridge.geometry import rows_unit
from latentbridge.impact import confusion, isolated_impact, reference_audit_flags


def _brute_force(queries, corpus, perturbed, k):
    q, c = rows_unit(queries), rows_unit(corpus)
    base = np.argsort(-(q @ c.T), axis=1, kind='stable')[:, :k]
    in_set, in_order = np.zeros(len(c), bool), np.zeros(len(c), bool)
    for d in range(len(c)):
        c2 = c.copy()
        c2[d] = rows_unit(perturbed[d:d + 1])[0]
        top = np.argsort(-(q @ c2.T), axis=1, kind='stable')[:, :k]
        in_order[d] = not np.array_equal(top, base)
        in_set[d] = any(set(a) != set(b) for a, b in zip(top, base))
    return in_set, in_order


def test_isolated_impact_matches_brute_force():
    rng = np.random.default_rng(0)
    queries, corpus = rng.normal(size=(7, 6)), rows_unit(rng.normal(size=(40, 6)))
    perturbed = corpus + rng.normal(scale=0.3, size=corpus.shape)
    got = isolated_impact(queries, corpus, perturbed, k=5)
    exp_set, exp_order = _brute_force(queries, corpus, perturbed, 5)
    assert np.array_equal(got['changes_top_k_set'], exp_set)
    assert np.array_equal(got['changes_top_k_order'], exp_order)
    assert exp_set.any() and (~exp_set).any()  # the case is not trivial


def test_isolated_impact_of_identity_is_empty():
    rng = np.random.default_rng(1)
    q, c = rng.normal(size=(5, 4)), rng.normal(size=(20, 4))
    got = isolated_impact(q, c, c.copy(), k=3)
    assert not got['changes_top_k_set'].any() and not got['changes_top_k_order'].any()


def test_reference_audit_flags_only_changed_rows_and_keeps_inputs():
    rng = np.random.default_rng(2)
    c = rows_unit(rng.normal(size=(10, 8)))
    p = c.copy()
    p[3] = rows_unit(rng.normal(size=(1, 8)))[0]
    before = digest(c)
    flags = reference_audit_flags(c, p)
    assert digest(c) == before
    assert flags.tolist() == [i == 3 for i in range(10)]


def test_confusion_counts_cover_every_document():
    det = np.array([1, 1, 0, 0, 1], bool)
    aff = np.array([1, 0, 1, 0, 0], bool)
    out = confusion(det, aff)
    assert out == {'detected_and_affects': 1, 'detected_not_affects': 2, 'not_detected_affects': 1,
                   'not_detected_not_affects': 1, 'documents': 5}


def test_semq_floor_flags_a_replaced_row_but_not_the_identity():
    pytest.importorskip('semq')
    from latentbridge.impact import semq_floor_flags
    rng = np.random.default_rng(3)
    c = rows_unit(rng.normal(size=(64, 32))).astype(np.float32)
    ids = [str(i) for i in range(64)]  # SEMQ sorts these differently from input order
    same = semq_floor_flags(c, c.copy(), ids, seed=0)
    assert not same['flagged'].any() and not same['changed'].any()
    p = c.copy()
    p[11] = rows_unit(rng.normal(size=(1, 32)))[0]
    one = semq_floor_flags(c, p, ids, seed=0)
    assert one['flagged'].tolist() == [i == 11 for i in range(64)]


def test_perturbations_skip_a_semq_level_with_no_uniform_that_fits(monkeypatch):
    """If no uniform width fits SEMQ's byte budget, the level is kept without a matched baseline."""
    pytest.importorskip('semq')
    import latentbridge.e08
    monkeypatch.setattr(latentbridge.e08, 'matched_uniform_bits', lambda *a, **k: None)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from audit_impact import perturbations
    c = rows_unit(np.random.default_rng(4).normal(size=(20, 4))).astype(np.float32)
    perts, meta = perturbations(c, [f'd{i}' for i in range(20)], bins_list=(2,))
    assert meta['semq_bins2']['matched_uniform'] is None
    assert None not in perts and 'semq_bins2' in perts
