"""Runs only when the optional SEMQ SDK is installed (noncommercial research)."""
import numpy as np
import pytest

pytest.importorskip('semq')
from latentbridge.semq_lab import controls, compression  # noqa: E402
from latentbridge.audit import semq_audit  # noqa: E402


@pytest.fixture(scope='module')
def x():
    return np.random.default_rng(7).normal(size=(128, 32))


def test_floor_accepts_identity_and_rejects_real_changes(x):
    v = controls(x, seed=7)['variants']
    assert v['identity']['semq']['within_floor']
    assert v['identity']['semq']['changed_rows'] == 0
    assert not v['one_row_replaced']['semq']['within_floor']
    assert v['one_row_replaced']['semq']['changed_rows'] == 1
    assert not v['random']['semq']['within_floor']


def test_semq_compression_reports_sizes(x):
    c = compression(x)
    assert c['semq_quant']['bins=8']['bytes_per_vector'] < c['fp32_bytes_per_vector']
    assert 0.9 < c['semq_quant']['bins=8']['mean_cosine'] <= 1.0


def test_semq_audit_adapter_runs(x):
    d = semq_audit(x, x)
    assert d['changed'] == [] and d['n_unchanged'] == len(x)
