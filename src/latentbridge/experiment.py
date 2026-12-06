"""Deterministic inputs, held-out alignment and explicit negative controls."""
import platform
import time
import numpy as np
import scipy
from .geometry import rows_unit, align, stiefel_defect, polar_retract, cosine_rows
from .audit import audit, codes, decode, semq_audit
from .evaluation import recall_at_k
from .transport import shared_memory_roundtrip, pmtp_roundtrip


def run(seed=42, dim=64, n=256, upstream=False):
    if not 4 <= dim <= 512 or n < 32 or n > 2048:
        raise ValueError('Use 4..512 dimensions and 32..2048 rows')
    rng = np.random.default_rng(seed)
    x = rows_unit(rng.normal(size=(n,dim))).astype(np.float32)
    train = rows_unit(rng.normal(size=(max(2*dim,128),dim)))
    rotation, _ = np.linalg.qr(rng.normal(size=(dim,dim)))
    # Ground truth deliberately orthogonal; realistic heterogeneous LLMs are harder.
    learned = align(train @ rotation, train)
    variants = {'identity': x.copy(),
                'tiny_noise': rows_unit(x + rng.normal(scale=1e-6,size=x.shape)).astype(np.float32),
                'wrong_row': np.roll(x,1,axis=0),
                'random': rows_unit(rng.normal(size=x.shape)).astype(np.float32),
                'unaligned': x @ rotation,
                'aligned_heldout': (x @ rotation) @ learned}
    sent = x[0].copy()
    start = time.perf_counter_ns()
    received = shared_memory_roundtrip(sent)
    transport_ns = time.perf_counter_ns()-start
    variants['reference_quant4'] = decode(codes(x,4),4)
    targets = np.arange(n)
    comparisons = {name: {**audit(x,y), 'recall_at_1': recall_at_k(y,x,targets),
                         'recall_at_5': recall_at_k(y,x,targets,5)} for name,y in variants.items()}
    frame = rotation[:, :min(8,dim)]
    # Quantize columns as unit vectors; this can destroy frame orthogonality.
    quant_frame = decode(codes(frame.T,4),4).T
    geometry = {'original_defect': stiefel_defect(frame),
                'quantized_defect': stiefel_defect(quant_frame),
                'retracted_defect': stiefel_defect(polar_retract(quant_frame)),
                'retracted_mean_column_cosine': float(cosine_rows(frame.T,polar_retract(quant_frame).T).mean())}
    # Alternate orthogonal coordinate systems and requantize; no LLM inference.
    current = x.astype(float)
    hops = []
    for i in range(1,21):
        current = rows_unit(decode(codes(current @ rotation,4),4)) @ rotation.T
        if i in (1,2,5,10,20):
            hops.append({'hops':i,'mean_cosine':float(cosine_rows(x,current).mean()),
                         'recall_at_1':recall_at_k(current,x,targets)})
    result = {'scope':'synthetic reference experiment; no LLM or upstream claims',
              'seed':seed,'dim':dim,'rows':n,
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},
              'transport':{'reference_exact':bool(np.array_equal(sent,received)),
                           'roundtrip_ns_single_observation':transport_ns},
              'comparisons':comparisons,'geometry':geometry,'hops':hops,
              'compression':{'fp32_bytes':x.nbytes,'baseline_uint8_bytes':codes(x,4).nbytes,
                             'ideal_packed_4bit_bytes':(x.size*4+7)//8},
              'upstream':{'status':'not requested'}}
    if upstream:
        # Fail visibly if dependencies or real upstream calls fail.
        sent64 = rows_unit(x[:1])[0]
        got = pmtp_roundtrip(sent64)
        result['scope'] = ('synthetic reference experiment plus a single-process PMTP upstream roundtrip; '
                           'no LLM, IPC, zero-copy or latency claims')
        result['upstream'] = {'status':'executed','pmtp_audit':audit(sent64[None,:],got[None,:]),
                              'semq_transport_diff':semq_audit(sent64[None,:],got[None,:]),
                              'semq_controls':{k:semq_audit(x,variants[k]) for k in ('identity','tiny_noise','wrong_row','random')}}
    return result
