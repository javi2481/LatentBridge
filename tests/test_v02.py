import numpy as np
import pytest
from latentbridge.crossmodel import synthetic_pair, fit_stiefel, evaluate, run_synthetic
from latentbridge.geometry import stiefel_defect
from latentbridge.multiseed import summarize, run_seeds


def test_stiefel_map_is_orthonormal_for_unequal_dims():
    a, b = synthetic_pair(n=300, dim_a=32, dim_b=24, seed=1)
    r = fit_stiefel(a, b)
    assert r.shape == (32, 24) and stiefel_defect(r) < 1e-12


def test_pure_rotation_is_recovered_and_shuffle_fails():
    a, b = synthetic_pair(n=400, dim_a=16, dim_b=16, distortion=0.0, noise=0.0, private=0.0, seed=2)
    m = evaluate(a, b, seed=2)['methods']
    assert m['stiefel']['recall_at_1'] == 1.0
    assert m['shuffled_control']['recall_at_1'] < 0.05


def test_distortion_makes_alignment_harder():
    easy = evaluate(*synthetic_pair(n=600, distortion=0.0, seed=3), seed=3)['methods']['stiefel']['recall_at_1']
    hard = evaluate(*synthetic_pair(n=600, distortion=1.0, seed=3), seed=3)['methods']['stiefel']['recall_at_1']
    assert hard < easy


def test_evaluate_rejects_mismatched_rows():
    with pytest.raises(ValueError):
        evaluate(np.ones((30, 4)), np.ones((29, 4)))


def test_summarize_mean_std():
    s = summarize([{'a': {'x': 1.0}}, {'a': {'x': 3.0}}])
    assert s['a.x']['mean'] == 2.0 and s['a.x']['min'] == 1.0 and s['a.x']['max'] == 3.0


def test_run_seeds_reference_only():
    r = run_seeds([1, 2], dim=16, n=64)
    assert r['reference']['comparisons.aligned_heldout.recall_at_1']['mean'] == 1.0
    assert 'semq' not in r


def test_run_synthetic_shape():
    r = run_synthetic(seeds=(0,), distortions=(0.0,), n=200, dim_a=16, dim_b=12)
    assert 'distortion=0.0' in r['levels']
