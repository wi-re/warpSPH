"""Bootstrap the runtime before anything imports ``warpSPH``.

pytest imports ``conftest.py`` before collecting test modules, which is the only
place precision can still be chosen -- see :mod:`warpSPHBootstrap`.
"""

import os

import pytest

from warpSPHBootstrap import bootstrap

# float32 unless the environment asks otherwise (tests/test_reconstruction.py reruns itself in float64 this way)
RUNTIME = bootstrap(precision=os.environ.get('warpSPHCore_PRECISION', 'float32'))


@pytest.fixture(scope='session')
def runtime():
    return RUNTIME


@pytest.fixture(scope='session')
def exportRoot(tmp_path_factory):
    """Keep any test that stores output out of the repo's `export/` tree."""
    return str(tmp_path_factory.mktemp('export'))


@pytest.fixture
def capture_without_device_gc():
    """Finalize prior reference allocations before entering native CUDA capture.

    Warp's cyclic array finalizers may call cudaFree on its default stream.
    Running those unrelated finalizers during a Torch capture invalidates it.
    Keep cleanup outside capture without changing the tested kernel execution.
    """
    import gc
    gc.collect()
    enabled=gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:gc.enable()
