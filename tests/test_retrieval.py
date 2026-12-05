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
