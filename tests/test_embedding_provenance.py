"""Embedding cache provenance: every cache file a run reads is hashed into its result JSON."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from attach_embedding_hashes import attach, numeric_mismatches  # noqa: E402
from beir_retrieval import embed, file_sha256, texts_sha256  # noqa: E402


def _cached(tmp_path, rows=3, dim=4):
    arr = np.arange(rows * dim, dtype=np.float32).reshape(rows, dim)
    path = tmp_path / 'org__model__ds_corpus.npy'
    np.save(path, arr)
    return arr, path


def test_file_sha256_matches_hashlib(tmp_path):
    _, path = _cached(tmp_path)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_embed_records_hash_rows_and_texts_of_a_cache_hit(tmp_path):
    arr, path = _cached(tmp_path)
    record = {}
    out = embed('org/model', ['a', 'b', 'c'], tmp_path, 'ds_corpus', record=record)
    assert np.array_equal(out, arr)
    entry = record[path.name]
    assert entry['sha256'] == file_sha256(path)
    assert entry['rows'] == 3 and entry['dim'] == 4
    assert entry['texts_sha256'] == texts_sha256(['a', 'b', 'c'])


def test_texts_sha256_is_unambiguous():
    assert texts_sha256(['ab', 'c']) != texts_sha256(['a', 'bc'])
    assert texts_sha256(['a']) == texts_sha256(['a'])


def test_embed_rejects_a_cache_file_with_the_wrong_number_of_rows(tmp_path):
    _cached(tmp_path, rows=3)
    with pytest.raises(ValueError, match='rows'):
        embed('org/model', ['a', 'b'], tmp_path, 'ds_corpus')


def test_numeric_mismatches_compares_every_leaf_of_the_committed_file():
    committed = {'a': 1.0, 'b': {'c': [0.5, 2]}, 'versions': {'numpy': '1'}, 'name': 'x'}
    same = {'a': 1.0, 'b': {'c': [0.5, 2], 'extra': 9}, 'versions': {'numpy': '2'}, 'name': 'x'}
    assert numeric_mismatches(committed, same, ignore=('versions',)) == []
    diff = {'a': 1.0 + 1e-6, 'b': {'c': [0.5]}, 'name': 'y'}
    found = numeric_mismatches(committed, diff, ignore=('versions',))
    assert {m[0] for m in found} == {'a', 'b.c[1]', 'name'}


def test_numeric_mismatches_follows_renamed_keys():
    committed = {'fits': {'scifact_corpus': {'x': 1.0}}}
    rerun = {'fits': {'target_corpus': {'x': 1.0}}}
    assert numeric_mismatches(committed, rerun, rename={'scifact_corpus': 'target_corpus'}) == []
    rerun_bad = {'fits': {'target_corpus': {'x': 1.5}}}
    found = numeric_mismatches(committed, rerun_bad, rename={'scifact_corpus': 'target_corpus'})
    assert found == [('fits.scifact_corpus.x', 1.0, 1.5)]


def test_attach_refuses_when_numbers_differ(tmp_path):
    committed, rerun = tmp_path / 'c.json', tmp_path / 'r.json'
    committed.write_text(json.dumps({'x': 1.0}), encoding='utf-8')
    rerun.write_text(json.dumps({'x': 2.0, 'embedding_files': {'f.npy': {'sha256': '0'}}}), encoding='utf-8')
    with pytest.raises(ValueError, match='x'):
        attach(committed, rerun, note='n')
    assert json.loads(committed.read_text(encoding='utf-8')) == {'x': 1.0}  # untouched


def test_attach_adds_only_the_hash_block(tmp_path):
    committed, rerun = tmp_path / 'c.json', tmp_path / 'r.json'
    committed.write_text(json.dumps({'x': 1.0, 'y': [1, 2]}, indent=2) + '\n', encoding='utf-8')
    files = {'f.npy': {'sha256': 'ab', 'rows': 2, 'dim': 3, 'texts_sha256': 'cd'}}
    rerun.write_text(json.dumps({'x': 1.0, 'y': [1, 2], 'z': 3, 'embedding_files': files}), encoding='utf-8')
    attach(committed, rerun, note='verified')
    out = json.loads(committed.read_text(encoding='utf-8'))
    assert out == {'x': 1.0, 'y': [1, 2], 'embedding_files': files, 'embedding_files_note': 'verified'}
