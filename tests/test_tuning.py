"""Hyperparameter search for E07 must only see training pairs."""
import numpy as np

from latentbridge.crossmodel import (ANCHOR_GRID, RIDGE_GRID, evaluate, split_indices, synthetic_pair,
                                     tune_anchors, tune_ridge)


def _train(seed=0, distortion=0.75):
    a, b = synthetic_pair(n=1200, dim_a=32, dim_b=24, distortion=distortion, seed=seed)
    tr, _ = split_indices(len(a), 0.5, seed)
    return a[tr], b[tr]


def test_split_indices_is_disjoint_and_deterministic():
    tr, te = split_indices(100, 0.5, 3)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == 100
    tr2, te2 = split_indices(100, 0.5, 3)
    assert np.array_equal(tr, tr2) and np.array_equal(te, te2)


def test_tune_ridge_picks_a_grid_value_and_reports_scores():
    a_tr, b_tr = _train()
    best, scores = tune_ridge(a_tr, b_tr, seed=0)
    assert best in RIDGE_GRID
    assert set(scores) == {str(r) for r in RIDGE_GRID}
    assert scores[str(best)] == max(scores.values())


def test_tune_anchors_caps_at_available_fit_rows():
    a_tr, b_tr = _train()
    best, scores = tune_anchors(a_tr, b_tr, seed=0)
    fit_rows = int(len(a_tr) * 0.8)
    assert best <= fit_rows
    assert all(int(m) <= fit_rows for m in scores)


def test_tuning_is_blind_to_test_rows():
    """Replacing every held-out row with noise must not change the chosen hyperparameters."""
    a, b = synthetic_pair(n=1200, dim_a=32, dim_b=24, distortion=0.75, seed=1)
    _, te = split_indices(len(a), 0.5, 1)
    rng = np.random.default_rng(99)
    a2, b2 = a.copy(), b.copy()
    a2[te] = rng.normal(size=a2[te].shape)
    b2[te] = rng.normal(size=b2[te].shape)
    t1 = evaluate(a, b, seed=1, tune=True)['tuning']
    t2 = evaluate(a2, b2, seed=1, tune=True)['tuning']
    assert t1['ridge'] == t2['ridge'] and t1['anchors'] == t2['anchors']


def test_evaluate_without_tune_is_unchanged():
    a, b = synthetic_pair(n=600, dim_a=16, dim_b=16, distortion=0.5, seed=2)
    out = evaluate(a, b, seed=2)
    assert 'tuning' not in out and 'linear_tuned' not in out['methods']


def test_evaluate_with_tune_adds_tuned_methods():
    a, b = synthetic_pair(n=600, dim_a=16, dim_b=16, distortion=0.5, seed=2)
    out = evaluate(a, b, seed=2, tune=True)
    assert {'linear_tuned', 'relative_tuned', 'stiefel', 'linear'} <= set(out['methods'])
    assert out['tuning']['ridge'] in RIDGE_GRID and out['tuning']['anchors'] in ANCHOR_GRID + (len(a) // 2 * 4 // 5,)


def test_run_files_attaches_embedding_metadata(tmp_path):
    import json
    from latentbridge.crossmodel import run_files
    a, b = synthetic_pair(n=200, dim_a=16, dim_b=12, distortion=0.0, seed=0)
    np.save(tmp_path / 'a.npy', a)
    np.save(tmp_path / 'b.npy', b)
    assert 'embedding_meta' not in run_files(tmp_path / 'a.npy', tmp_path / 'b.npy', seeds=(0,))
    (tmp_path / 'meta.json').write_text(json.dumps({'model_a': 'x', 'revision_a': 'abc'}))
    out = run_files(tmp_path / 'a.npy', tmp_path / 'b.npy', seeds=(0,))
    assert out['embedding_meta'] == {'model_a': 'x', 'revision_a': 'abc'}
