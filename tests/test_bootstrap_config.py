"""E09 bootstrap configuration: the default must reproduce the v0.3 conditions."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bootstrap_e09 import DEFAULT_CONFIG, expand_conditions  # noqa: E402


def test_default_config_matches_v03_conditions():
    conds = expand_conditions(DEFAULT_CONFIG)
    assert len(conds) == 6  # 2 datasets x 3 pairs (x 2 fits inside)
    names = {(c['dataset'], c['pair']) for c in conds}
    assert ('scifact', 'minilm_to_me5') in names and ('nfcorpus', 'minilm_to_bge') in names
    me5 = next(c for c in conds if c['pair'] == 'minilm_to_me5')
    assert me5['b']['query_prefix'] == 'query: ' and me5['b']['doc_prefix'] == 'passage: '
    assert all(not c['ignore_identical_ids'] for c in conds)


def test_config_file_with_reverse_pair_and_identical_ids(tmp_path):
    cfg = {'models': {'x': {'name': 'm/x'}, 'y': {'name': 'm/y', 'query_prefix': 'q: '}},
           'datasets': {'arguana': {'external': 'scifact', 'ignore_identical_ids': True}},
           'pairs': [['x', 'y'], ['y', 'x']]}
    conds = expand_conditions(json.loads(json.dumps(cfg)))
    assert [c['pair'] for c in conds] == ['x_to_y', 'y_to_x']
    assert conds[1]['a']['query_prefix'] == 'q: ' and conds[1]['b']['doc_prefix'] == ''
    assert all(c['ignore_identical_ids'] and c['external'] == 'scifact' for c in conds)
