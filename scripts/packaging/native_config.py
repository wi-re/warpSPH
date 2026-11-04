"""Build module-owned frontend sources against an installed native core header tree."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import torch

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'src/warpSPH'
core_spec=importlib.util.find_spec('warpSPHCore')
if core_spec is None or core_spec.origin is None:
    raise RuntimeError('A native frontend build requires warpSPHCore installed; source/JIT wheels do not')
CORE=Path(core_spec.origin).resolve().parent
spec=importlib.util.spec_from_file_location('_frontend_native_sources',CORE/'native/_sources.py')
sources=importlib.util.module_from_spec(spec);spec.loader.exec_module(sources)


def generate(backend,cpu_arch,architectures,output,metadata):
    if tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))<(2,10):
        raise RuntimeError('Native code requires Torch >= 2.10')
    if backend=='cuda' and (not torch.version.cuda or torch.version.hip):
        raise RuntimeError('CUDA wheels must be built with CUDA Torch')
    if backend=='hip' and not torch.version.hip:
        raise RuntimeError('ROCm wheels must be built with ROCm Torch')
    cpu,gpu=sources.discover_sources(PACKAGE)
    cpu.append(str(CORE/'native/csrc/torch/validation.cpp'))
    includes=[str(PACKAGE),str(CORE),str(CORE/'native/csrc')]
    if backend=='hip':cpu,gpu,includes=sources.prepare_hip_sources(cpu,gpu,includes,output.parent/'hipified')
    includes.append(str(Path(torch.__file__).parent/'include'))
    flags=[]
    if cpu_arch!='portable':flags.append(('-mcpu=' if platform.machine().lower() in ('aarch64','arm64') else '-march=')+cpu_arch)
    values=dict(NATIVE_CPU_SOURCES=cpu,NATIVE_GPU_SOURCES=gpu,NATIVE_INCLUDE_DIRS=includes,
        NATIVE_TORCH_LIB_DIR=[str(Path(torch.__file__).parent/'lib')],NATIVE_CPU_FLAGS=flags)
    output.write_text('\n'.join('set('+key+' '+' '.join('"'+str(v).replace('\\','/')+'"' for v in vals)+')' for key,vals in values.items())+'\n')
    metadata.write_text(json.dumps(dict(schema=1,stable_abi='2.10',namespace='warpsph_frontend',library='libwarpsph_frontend.so',
        torch_version=torch.__version__,backend=backend,runtime=(torch.version.hip if backend=='hip' else torch.version.cuda) if backend!='cpu' else None,
        machine=platform.machine(),cpu_arch=cpu_arch,cpu_features=sources.cpu_flags() if cpu_arch=='native' else [],
        gpu_architectures=architectures.split(';') if architectures else [],source_digest=sources.source_digest(PACKAGE),
        core_source_digest=sources.source_digest(CORE)),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['cpu','cuda','hip'],required=True)
    parser.add_argument('--cpu-arch',default='portable');parser.add_argument('--architectures',default='')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--metadata',type=Path,required=True)
    args=parser.parse_args();generate(args.backend,args.cpu_arch,args.architectures,args.output,args.metadata)
