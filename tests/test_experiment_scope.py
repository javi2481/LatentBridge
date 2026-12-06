"""The result's scope label must match what was actually run."""
import latentbridge.experiment as experiment


def test_default_scope_makes_no_upstream_claims():
    r = experiment.run(dim=16, n=64)
    assert r['scope'] == 'synthetic reference experiment; no LLM or upstream claims'


def test_upstream_scope_names_the_pmtp_run(monkeypatch):
    monkeypatch.setattr(experiment, 'pmtp_roundtrip', lambda v: v.copy())
    monkeypatch.setattr(experiment, 'semq_audit', lambda a, b: {})
    r = experiment.run(dim=16, n=64, upstream=True)
    assert r['upstream']['status'] == 'executed'
    assert 'no LLM or upstream claims' not in r['scope']
    assert 'single-process PMTP' in r['scope']
