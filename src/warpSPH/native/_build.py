"""Use core source manifests, compiler flags and stable Torch ABI."""
from pathlib import Path
from threading import Lock
import torch

_extension = None
_lock = Lock()


def build():
    global _extension
    if _extension is not None:
        return _extension
    with _lock:
        if _extension is None:
            from warpSPHCore.native._build import load_extension, get_include
            from warpSPHCore.native._sources import discover_sources, source_digest
            from warpSPHCore.native._loader import load_prebuilt
            package = Path(__file__).resolve().parents[1]
            core = Path(get_include())
            def dependencies(metadata):
                if metadata.get('namespace') != 'warpsph_frontend':
                    return 'frontend operator namespace differs'
                if metadata.get('core_source_digest') != source_digest(core.parents[1]):
                    return 'shared core source/header dependency differs'
                return None
            if load_prebuilt(package,environment='WARPSPH_FRONTEND_NATIVE_LOAD',dependency_check=dependencies):
                _extension=torch.ops.warpsph_frontend
                return _extension
            cpu, gpu = discover_sources(package)
            # Shared metadata validation has no module physics or registration.
            cpu.append(str(core / 'torch/validation.cpp'))
            load_extension('warpsph_frontend', cpu, gpu,
                           include_paths=(package, core.parents[1]))
            _extension = torch.ops.warpsph_frontend
    return _extension
