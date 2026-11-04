"""Frontend prebuilt loading must precede JIT and bind the shared header revision."""
from pathlib import Path
import pytest
import torch
from warpSPH.native import _build as frontend
from warpSPHCore.native import _build as core,_loader
from warpSPHCore.native._sources import source_digest


def test_matching_prebuilt_never_enters_compilation(monkeypatch):
    monkeypatch.setattr(frontend,'_extension',None)
    monkeypatch.setattr(core,'load_extension',lambda *a,**k:pytest.fail('JIT entered for prebuilt frontend'))
    def prebuilt(package,*,environment,dependency_check):
        assert environment=='WARPSPH_FRONTEND_NATIVE_LOAD'
        assert package==Path(frontend.__file__).resolve().parents[1]
        digest=source_digest(Path(core.get_include()).parents[1])
        assert dependency_check({'namespace':'warpsph_frontend','core_source_digest':digest}) is None
        assert 'namespace' in dependency_check({'namespace':'other','core_source_digest':digest})
        assert 'dependency' in dependency_check({'namespace':'warpsph_frontend','core_source_digest':'stale'})
        return True
    monkeypatch.setattr(_loader,'load_prebuilt',prebuilt)
    assert frontend.build() is torch.ops.warpsph_frontend
    # A completed selection stays cached; no repeat loader/compiler work.
    monkeypatch.setattr(_loader,'load_prebuilt',lambda *a,**k:pytest.fail('selection repeated'))
    assert frontend.build() is torch.ops.warpsph_frontend
