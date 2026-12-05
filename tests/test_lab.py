import numpy as np
import pytest
from latentbridge.audit import audit, codes, decode, digest
from latentbridge.geometry import rows_unit, stiefel_defect, polar_retract, align
from latentbridge.transport import shared_memory_roundtrip
from latentbridge.evaluation import recall_at_k
from latentbridge.experiment import run


def test_transport_and_digest():
    x=np.arange(12,dtype=np.float32)
    y=shared_memory_roundtrip(x)
    assert np.array_equal(x,y) and digest(x)==digest(y)
    y[0]=5
    assert digest(x)!=digest(y)


def test_normalization_rejects_invalid():
    with pytest.raises(ValueError): rows_unit([[0,0]])
    with pytest.raises(ValueError): rows_unit([[np.nan,1]])


def test_geometry():
    rng=np.random.default_rng(42)
    q,_=np.linalg.qr(rng.normal(size=(12,4)))
    assert stiefel_defect(q)<1e-12
    assert stiefel_defect(polar_retract(q+.01))<1e-12


def test_alignment_heldout():
    rng=np.random.default_rng(10)
    a=rng.normal(size=(100,8)); b=rng.normal(size=(20,8))
    q,_=np.linalg.qr(rng.normal(size=(8,8)))
    r=align(a@q,a)
    np.testing.assert_allclose(b@q@r,b,atol=1e-12)


def test_codes_and_audit():
    x=np.eye(4,dtype=np.float32)
    assert audit(x,x)['changed_code_rows']==0
    assert audit(x,np.roll(x,1,axis=0))['changed_code_rows']==4
    assert decode(codes(x)).shape==x.shape


def test_retrieval_controls():
    x=np.eye(8)
    assert recall_at_k(x,x,np.arange(8))==1
    assert recall_at_k(np.roll(x,1,axis=0),x,np.arange(8))==0


def test_experiment():
    r=run(dim=16,n=64)
    assert r['upstream']['status']=='not requested'
    assert r['transport']['reference_exact']
    assert r['comparisons']['aligned_heldout']['recall_at_1']==1
    assert r['comparisons']['wrong_row']['recall_at_1']==0
    assert r['geometry']['retracted_defect']<1e-12
