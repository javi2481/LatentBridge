import numpy as np
import pytest

from latentbridge.crossmodel import synthetic_pair
from latentbridge.retrieval import evaluate_retrieval, ndcg_at_k, recall_at_k, score_run


def test_ndcg_perfect_and_hand_computed():
    assert ndcg_at_k(['d1', 'd2'], {'d1': 1}) == 1.0
    # single relevant doc at rank 2 -> 1/log2(3)
    assert ndcg_at_k(['x', 'd1'], {'d1': 1}) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k(['x', 'y'], {'d1': 1}) == 0.0


def test_recall_counts_fraction_of_relevant_in_top_k():
    assert recall_at_k(['a', 'b', 'c'], {'a': 1, 'z': 1}, k=3) == 0.5
    assert recall_at_k(['b', 'a'], {'a': 1}, k=1) == 0.0


def test_score_run_skips_queries_without_qrels():
    q = np.eye(3)
    out = score_run(q, q, ['q0', 'q1', 'q2'], ['d0', 'd1', 'd2'], {'q0': {'d0': 1}, 'q2': {'d2': 1}}, k=1)
    assert out['queries'] == 2 and out['ndcg_at_1'] == 1.0


def test_evaluate_retrieval_rotation_reaches_ceiling_and_shuffle_fails():
    a, b = synthetic_pair(n=900, dim_a=24, dim_b=24, distortion=0.0, noise=0.05, seed=0)
    corpus, queries, fit = slice(0, 300), slice(300, 400), slice(400, 900)
    doc_ids = [f'd{i}' for i in range(300)]
    # query i is "relevant" to doc i: the query text is a noisy copy of the doc
    q_a = a[corpus][:100] + 0.01 * np.random.default_rng(1).normal(size=(100, 24))
    q_b = b[corpus][:100]
    qids = [f'q{i}' for i in range(100)]
    qrels = {f'q{i}': {f'd{i}': 1} for i in range(100)}
    out = evaluate_retrieval(q_a, q_b, a[corpus], b[corpus], a[fit], b[fit], qids, doc_ids, qrels)['methods']
    assert out['stiefel']['ndcg_at_10'] > 0.95
    assert out['stiefel']['ndcg_at_10'] == pytest.approx(out['ceiling_b']['ndcg_at_10'], abs=0.05)
    assert out['shuffled_control']['ndcg_at_10'] < 0.2
    assert out['floor_unaligned']['ndcg_at_10'] < 0.2


def test_per_query_scores_average_to_score_run():
    from latentbridge.retrieval import per_query_scores
    rng = np.random.default_rng(0)
    q, c = rng.normal(size=(30, 8)), rng.normal(size=(50, 8))
    qids, dids = [f'q{i}' for i in range(30)], [f'd{i}' for i in range(50)]
    qrels = {f'q{i}': {f'd{i}': 1, f'd{i + 1}': 2} for i in range(0, 30, 2)}
    pq = per_query_scores(q, c, qids, dids, qrels)
    agg = score_run(q, c, qids, dids, qrels)
    assert pq['query_ids'] == [f'q{i}' for i in range(0, 30, 2)]
    assert np.mean(pq['ndcg_at_10']) == pytest.approx(agg['ndcg_at_10'])
    assert np.mean(pq['recall_at_10']) == pytest.approx(agg['recall_at_10'])


def test_paired_bootstrap_constant_and_null_differences():
    from latentbridge.retrieval import paired_bootstrap
    const = paired_bootstrap(np.full(50, 0.1), n_boot=500, seed=0)
    assert const['mean_diff'] == pytest.approx(0.1)
    assert const['ci_low'] == pytest.approx(0.1) and const['ci_high'] == pytest.approx(0.1)
    assert const['p_two_sided'] < 0.01
    null = paired_bootstrap(np.tile([0.2, -0.2], 100), n_boot=2000, seed=0)
    assert null['ci_low'] < 0 < null['ci_high'] and null['p_two_sided'] > 0.5
    assert paired_bootstrap(np.arange(10.0), n_boot=300, seed=3) == paired_bootstrap(np.arange(10.0), n_boot=300, seed=3)


def test_holm_adjustment_is_monotone_and_capped():
    from latentbridge.retrieval import holm
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert all(0 <= p <= 1 for p in holm([0.6, 0.7]))


def test_build_methods_names():
    from latentbridge.retrieval import build_methods
    a, b = synthetic_pair(n=400, dim_a=16, dim_b=16, distortion=0.5, seed=0)
    m = build_methods(a[:20], b[:20], a[20:120], b[20:120], a[120:], b[120:], seed=0)
    assert {'ceiling_b', 'a_native', 'floor_unaligned', 'stiefel', 'linear_tuned', 'relative_tuned',
            'shuffled_control'} <= set(m['methods'])
    q, c = m['methods']['stiefel']
    assert q.shape == (20, 16) and c.shape == (100, 16)


def test_exclude_same_id_removes_the_query_document_from_ranking():
    from latentbridge.retrieval import per_query_scores
    q = np.array([[1.0, 0.0]])
    c = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])  # doc 'q0' is the query itself
    qrels = {'q0': {'d1': 1}}
    plain = per_query_scores(q, c, ['q0'], ['q0', 'd1', 'd2'], qrels, k=1)
    excl = per_query_scores(q, c, ['q0'], ['q0', 'd1', 'd2'], qrels, k=1, exclude_same_id=True)
    assert plain['ndcg_at_1'][0] == 0.0 and excl['ndcg_at_1'][0] == 1.0


def test_fit_mask_drops_documents_that_are_queries():
    from latentbridge.retrieval import fit_mask
    mask = fit_mask(['a', 'q1', 'b', 'q2'], ['q1', 'q2', 'q3'])
    assert mask.tolist() == [True, False, True, False]


def test_centered_maps_fix_an_anisotropic_sender():
    """A rotation pair where A carries a large shared offset (high mean cosine): plain Stiefel
    turns the offset into a per-document bias; centering before rotating removes it."""
    from latentbridge.retrieval import build_methods
    from latentbridge.geometry import rows_unit
    a, b = synthetic_pair(n=1400, dim_a=24, dim_b=24, distortion=0.0, noise=0.05, seed=4)
    offset = np.zeros(24)
    offset[0] = 4.0
    a = rows_unit(a + offset)  # anisotropic sender
    corpus, fit = slice(0, 400), slice(400, 1400)
    q_a, q_b = a[corpus][:150], b[corpus][:150]
    qids = [f'q{i}' for i in range(150)]
    dids = [f'd{i}' for i in range(400)]
    qrels = {f'q{i}': {f'd{i}': 1} for i in range(150)}
    built = build_methods(q_a, q_b, a[corpus], b[corpus], a[fit], b[fit], seed=0)['methods']
    run = lambda m: score_run(*built[m], qids, dids, qrels)['ndcg_at_10']
    assert {'stiefel_centered', 'linear_centered'} <= set(built)
    assert run('stiefel_centered') > 0.9
    assert run('stiefel_centered') > run('stiefel') + 0.2


def _anisotropic_rotation_pair(seed=4, offset=4.0):
    from latentbridge.geometry import rows_unit
    a, b = synthetic_pair(n=1400, dim_a=24, dim_b=24, distortion=0.0, noise=0.05, seed=seed)
    shift = np.zeros(24)
    shift[0] = offset
    return rows_unit(a + shift), b


def test_tune_centering_picks_centered_for_anisotropic_sender():
    from latentbridge.retrieval import tune_centering
    a, b = _anisotropic_rotation_pair()
    choice, scores = tune_centering(a[400:], b[400:], 'stiefel', seed=0)
    assert choice is True
    assert set(scores) == {'plain', 'centered'} and scores['centered'] > scores['plain']


def test_tune_centering_uses_only_the_pairs_it_is_given():
    from latentbridge.retrieval import tune_centering
    a, b = _anisotropic_rotation_pair()
    first = tune_centering(a[400:], b[400:], 'linear', seed=1)
    a2, b2 = a.copy(), b.copy()
    a2[:400] = np.random.default_rng(5).normal(size=(400, 24))  # rows never passed in
    assert tune_centering(a2[400:], b2[400:], 'linear', seed=1) == first


def test_build_methods_reports_auto_choices():
    from latentbridge.retrieval import build_methods
    a, b = _anisotropic_rotation_pair()
    built = build_methods(a[:150], b[:150], a[:400], b[:400], a[400:], b[400:], seed=0)
    assert {'stiefel_auto', 'linear_auto'} <= set(built['methods'])
    assert built['centering']['stiefel'] is True
    q_auto, _ = built['methods']['stiefel_auto']
    q_cent, _ = built['methods']['stiefel_centered']
    assert np.allclose(q_auto, q_cent)
