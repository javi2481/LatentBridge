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
        received = np.asarray(bus.read_tensor(descriptor)).copy()
    except BaseException as error:
        _shutdown(bus, primary=error)
        raise
    _shutdown(bus)
    return received


def _shutdown(bus, primary=None):
    """Run every shutdown step; never let a shutdown error hide the primary one."""
    # cleanup() does not stop the upstream watchdog thread (docs/pmtp_review.md).
    errors = []
    for step in (bus.cleanup, bus.stop_watchdog):
        try:
            step()
        except Exception as exc:
            errors.append(exc)
    if primary is not None:
        for exc in errors:
            primary.add_note(f'PMTP shutdown also failed: {exc!r}')
        return
    if errors:
        for exc in errors[1:]:
            errors[0].add_note(f'PMTP shutdown also failed: {exc!r}')
        raise errors[0]
