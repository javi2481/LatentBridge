"""Contract tests for the PMTP adapter using a fake bus (no upstream code runs)."""
import sys
import types

import numpy as np
import pytest

from latentbridge.transport import pmtp_roundtrip


class FakeBus:
    instances = []

    def __init__(self, prefix, max_slabs, max_dim, fail_read=False):
        self.calls = []
        self.fail_read = fail_read
        self._stored = None
        FakeBus.instances.append(self)

    def publish_tensor(self, vec):
        self.calls.append('publish')
        self._stored = np.array(vec, dtype=np.float64)
        return 'slab-1'

    def read_tensor(self, descriptor):
        self.calls.append('read')
        if self.fail_read:
            raise RuntimeError('read failed')
        return self._stored.copy()

    def cleanup(self):
        self.calls.append('cleanup')

    def stop_watchdog(self):
        self.calls.append('stop_watchdog')


@pytest.fixture
def fake_pmtp(monkeypatch):
    FakeBus.instances = []
    module = types.ModuleType('pmtp')
    module.PmtpShmBus = FakeBus
    monkeypatch.setitem(sys.modules, 'pmtp', module)
    return module


def test_roundtrip_stops_watchdog_after_cleanup(fake_pmtp):
    x = np.ones(4) / 2.0
    got = pmtp_roundtrip(x)
    assert np.array_equal(got, x)
    assert FakeBus.instances[0].calls == ['publish', 'read', 'cleanup', 'stop_watchdog']


def test_watchdog_stopped_even_when_read_fails(fake_pmtp):
    class FailingBus(FakeBus):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, fail_read=True, **kwargs)

    fake_pmtp.PmtpShmBus = FailingBus
    with pytest.raises(RuntimeError):
        pmtp_roundtrip(np.ones(4) / 2.0)
    assert FakeBus.instances[0].calls[-2:] == ['cleanup', 'stop_watchdog']


def test_watchdog_stopped_even_when_cleanup_fails(fake_pmtp):
    class CleanupFails(FakeBus):
        def cleanup(self):
            self.calls.append('cleanup')
            raise RuntimeError('cleanup failed')

    fake_pmtp.PmtpShmBus = CleanupFails
    with pytest.raises(RuntimeError):
        pmtp_roundtrip(np.ones(4) / 2.0)
    assert FakeBus.instances[0].calls[-1] == 'stop_watchdog'


def test_input_vector_is_not_modified(fake_pmtp):
    x = (np.ones(4) / 2.0).astype(np.float32)
    before = x.copy()
    pmtp_roundtrip(x)
    assert np.array_equal(x, before) and x.dtype == np.float32


def test_read_error_is_not_masked_by_failing_stop_watchdog(fake_pmtp):
    class BothFail(FakeBus):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, fail_read=True, **kwargs)

        def stop_watchdog(self):
            self.calls.append('stop_watchdog')
            raise RuntimeError('watchdog failed')

    fake_pmtp.PmtpShmBus = BothFail
    with pytest.raises(RuntimeError, match='read failed') as info:
        pmtp_roundtrip(np.ones(4) / 2.0)
    assert any('watchdog failed' in note for note in info.value.__notes__)


def test_cleanup_error_reaches_caller(fake_pmtp):
    class CleanupFails(FakeBus):
        def cleanup(self):
            self.calls.append('cleanup')
            raise RuntimeError('cleanup failed')

    fake_pmtp.PmtpShmBus = CleanupFails
    with pytest.raises(RuntimeError, match='cleanup failed'):
        pmtp_roundtrip(np.ones(4) / 2.0)


def test_stop_watchdog_error_raises_after_successful_roundtrip(fake_pmtp):
    class WatchdogFails(FakeBus):
        def stop_watchdog(self):
            self.calls.append('stop_watchdog')
            raise RuntimeError('watchdog failed')

    fake_pmtp.PmtpShmBus = WatchdogFails
    with pytest.raises(RuntimeError, match='watchdog failed'):
        pmtp_roundtrip(np.ones(4) / 2.0)
