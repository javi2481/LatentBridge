"""Two transport backends; local reference does not claim zero-copy IPC."""
import uuid
from multiprocessing import shared_memory
import numpy as np


def shared_memory_roundtrip(x):
    x = np.ascontiguousarray(x)
    owner = shared_memory.SharedMemory(create=True, size=x.nbytes)
    try:
        np.ndarray(x.shape, dtype=x.dtype, buffer=owner.buf)[:] = x
        receiver = shared_memory.SharedMemory(name=owner.name)
        try:
            return np.ndarray(x.shape, dtype=x.dtype, buffer=receiver.buf).copy()
        finally:
            receiver.close()
    finally:
        owner.close()
        owner.unlink()


def pmtp_roundtrip(x):
    """Calls the documented upstream PMTP interface; no fallback."""
    from pmtp import PmtpShmBus
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite vector')
    bus = PmtpShmBus(prefix='lb'+uuid.uuid4().hex[:12], max_slabs=8, max_dim=len(x))
    try:
        descriptor = bus.publish_tensor(x)
        return np.asarray(bus.read_tensor(descriptor)).copy()
    finally:
        try:
            bus.cleanup()
        finally:
            # cleanup() does not stop the upstream watchdog thread (docs/pmtp_review.md).
            bus.stop_watchdog()
