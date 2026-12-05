"""E08 on retrieval: corpus variants, per-query scoring and paired comparisons."""
import numpy as np
import pytest

from latentbridge.audit import digest
from latentbridge.crossmodel import synthetic_pair
from latentbridge.e08 import build_variants, compare_variants, per_query_table


@pytest.fixture(scope='module')
def toy():
    a, b = synthetic_pair(n=400, dim_a=32, dim_b=32, distortion=0.0, noise=0.05, seed=0)
    corpus = b[:300].astype(np.float32)
    doc_ids = [f'd{i}' for i in range(300)]
    queries = b[:60] + 0.02 * np.random.default_rng(1).normal(size=(60, 32))
    qids = [f'q{i}' for i in range(60)]
    qrels = {f'q{i}': {f'd{i}': 1} for i in range(60)}
    return corpus, doc_ids, queries, qids, qrels


def test_build_variants_reports_real_bytes_and_keeps_the_original(toy):
    corpus, doc_ids, *_ = toy
    before = digest(corpus)
    variants, meta = build_variants(corpus, doc_ids, bins_list=(), uniform_bits=(2, 4))
    assert digest(corpus) == before
    assert {'fp32', 'uniform_2bit', 'uniform_4bit', 'shuffled_fp32'} <= set(variants)
    assert meta['uniform_2bit']['bytes_total'] < meta['uniform_4bit']['bytes_total'] < meta['fp32']['bytes_total']
    assert meta['fp32']['mean_cosine'] == pytest.approx(1.0)
    assert meta['shuffled_fp32']['bytes_total'] == meta['fp32']['bytes_total']


def test_shuffled_control_collapses_and_fp32_is_perfect(toy):
    corpus, doc_ids, queries, qids, qrels = toy
    variants, _ = build_variants(corpus, doc_ids, bins_list=(), uniform_bits=(4,))
    table = per_query_table({'direct': [queries]}, variants, qids, doc_ids, qrels)
    assert table['direct']['fp32']['ndcg_at_10'].mean() > 0.95
    assert table['direct']['shuffled_fp32']['ndcg_at_10'].mean() < 0.2


def test_per_query_table_averages_query_sets_over_seeds(toy):
    corpus, doc_ids, queries, qids, qrels = toy
    variants = {'fp32': corpus}
    bad = np.random.default_rng(2).normal(size=queries.shape)
    t = per_query_table({'m': [queries, bad]}, variants, qids, doc_ids, qrels)
    good = per_query_table({'m': [queries]}, variants, qids, doc_ids, qrels)
    worse = per_query_table({'m': [bad]}, variants, qids, doc_ids, qrels)
    for metric in ('ndcg_at_10', 'recall_at_10'):
        expect = (good['m']['fp32'][metric] + worse['m']['fp32'][metric]) / 2
        assert np.allclose(t['m']['fp32'][metric], expect)


def test_compare_variants_applies_holm_within_each_family(toy):
    corpus, doc_ids, queries, qids, qrels = toy
    variants, _ = build_variants(corpus, doc_ids, bins_list=(), uniform_bits=(1, 4))
    table = per_query_table({'direct': [queries]}, variants, qids, doc_ids, qrels)
    pairs = [('uniform_1bit', 'fp32'), ('uniform_4bit', 'fp32'), ('shuffled_fp32', 'fp32')]
    rows = compare_variants({'toy': table}, pairs, n_boot=500)
    assert len(rows) == 2 * 3  # two metrics x three pairs
    for metric in ('ndcg_at_10', 'recall_at_10'):
        fam = [r for r in rows if r['metric'] == metric]
        assert all(r['p_holm'] >= r['p_two_sided'] for r in fam)
        assert all(r['family'] == f'vs_fp32/{metric}' for r in fam)
    shuffled = next(r for r in rows if r['variant'] == 'shuffled_fp32' and r['metric'] == 'ndcg_at_10')
    assert shuffled['ci_high'] < 0
