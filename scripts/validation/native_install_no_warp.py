"""Install source/native-JIT wheels in an isolated environment without Warp.

Dependencies are shared offline from explicitly resolved installed distributions;
no system site-packages, editable installs, dependency bypass, or source
PYTHONPATH enters the execution environment. Each output owns a fresh extension
cache. CPU and CUDA qualifications are separate invocations.
"""
import argparse
from collections import deque
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import venv

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=Path, required=True)
    parser.add_argument('--integrators', type=Path, required=True)
    parser.add_argument('--boundaries', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--gpu-lock', type=Path)
    args = parser.parse_args()
    frontend = Path(__file__).resolve().parents[2]
    roots = dict(warpsph=frontend, warpsphcore=args.core.resolve(),
                 warpsphintegrators=args.integrators.resolve(),
                 warpsphboundaries=args.boundaries.resolve())
    revisions = {key: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
                 for key, root in roots.items()}
    projects = {key: tomllib.loads((root / 'pyproject.toml').read_text())['project']
                for key, root in roots.items()}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    wheels = output / 'wheels'
    wheels.mkdir()
    env = os.environ | dict(PYTHONPATH='', PYTHONNOUSERSITE='1', PIP_NO_INDEX='1',
        PIP_DISABLE_PIP_VERSION_CHECK='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')

    def run(command, label, *, environment=env, cwd=output):
        print(label, flush=True)
        with (output / (label + '.log')).open('w') as log:
            subprocess.run(command, cwd=cwd, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True)

    # Build tools may be provided by the invoking interpreter's explicit overlay.
    build_env = env | dict(PYTHONPATH=os.environ.get('PYTHONPATH', ''))
    for key, root in roots.items():
        stage = output / 'source' / key
        stage.mkdir(parents=True)
        for name in ('pyproject.toml', 'README.md', 'LICENSE', 'license.md',
                     'CMakeLists.txt', 'cmake', 'src', 'scripts/packaging'):
            path = root / name
            if not path.exists():
                continue
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, destination, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.egg-info'))
            else:
                shutil.copy2(path, destination)
        run([sys.executable, '-m', 'pip', 'wheel', '--no-build-isolation', '--no-deps',
             '--wheel-dir', str(wheels), str(stage)], 'build-' + key, environment=build_env)

    prefix = output / 'environment'
    venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix)
    python = prefix / 'bin/python'
    site = Path(subprocess.check_output([str(python), '-I', '-c',
        'import sysconfig;print(sysconfig.get_paths()["purelib"])'], text=True).strip())
    queue = deque((name, set()) for name in ('pip', 'setuptools', 'wheel', 'packaging', 'pytest'))
    queue.extend((name, {'native'} if name in ('warpsph', 'warpsphcore', 'warpsphboundaries') else set())
                 for name in roots)
    selected, extras = {}, {}
    while queue:
        name, requested = queue.popleft()
        key = canonicalize_name(name)
        if key in ('warp-lang', 'warpsphplotting'):
            raise RuntimeError('Forbidden native dependency: ' + name)
        previous = extras.get(key)
        merged = (previous or set()) | requested
        if previous is not None and previous == merged:
            continue
        extras[key] = merged
        if key in projects:
            project = projects[key]
            requirements = list(project.get('dependencies', []))
            for extra in merged:
                requirements.extend(project.get('optional-dependencies', {}).get(extra, []))
        else:
            distribution = metadata.distribution(name)
            selected[key] = distribution
            requirements = distribution.requires or []
        for text in requirements:
            requirement = Requirement(text)
            if requirement.marker is not None and not any(
                    requirement.marker.evaluate({'extra': extra}) for extra in ('', *merged)):
                continue
            dependency = canonicalize_name(requirement.name)
            version = projects[dependency]['version'] if dependency in projects else metadata.version(requirement.name)
            if requirement.specifier and not requirement.specifier.contains(version, prereleases=True):
                raise RuntimeError('Unsatisfied invoking dependency: ' + text)
            queue.append((requirement.name, set(requirement.extras)))

    links = {}
    for key, distribution in selected.items():
        if not distribution.files:
            raise RuntimeError('Dependency has no manifest: ' + key)
        for entry in (*distribution.files, Path(distribution._path).name):
            parts = Path(entry).parts
            if not parts or parts[0] in ('.', '..') or Path(entry).is_absolute():
                continue
            name = parts[0]
            if name.lower().startswith(('warp', '_warpsph', '__editable__')):
                raise RuntimeError('Forbidden dependency file: ' + name)
            source = Path(distribution.locate_file(name))
            if not source.exists():
                continue
            destination = site / name
            if destination.exists() or destination.is_symlink():
                if destination.resolve() != source.resolve():
                    raise RuntimeError('Dependency link collision: ' + name)
            else:
                destination.symlink_to(source, target_is_directory=source.is_dir())
            links[name] = str(source)
    (output / 'dependencies.json').write_text(json.dumps(dict(
        distributions={key: d.version for key, d in sorted(selected.items())}, links=links), indent=2) + '\n')
    run([str(python), '-I', '-m', 'pip', 'install', '--no-index', '--find-links', str(wheels),
         'warpSPH[native]', 'warpSPHCore[native]', 'warpSPHIntegrators', 'warpSPHBoundaries[native]'], 'install')
    run([str(python), '-I', '-m', 'pip', 'check'], 'pip-check')
    probe = output / 'probe'
    probe.mkdir()
    for name in ('test_nativeWholeRun.py', 'test_nativeParticleOrder.py', 'test_chunkedMeshless.py'):
        shutil.copy2(frontend / 'tests' / name, probe / name)
    shutil.copy2(Path(__file__).with_name('native_installed_runtime.py'), probe / 'runtime.py')
    shutil.copy2(roots['warpsphboundaries'] / 'tests/native/scene_import_probe.py',
                 probe / 'scene.py')
    gpu = args.device.startswith('cuda')
    env.update(WARPSPHCORE_BACKEND='native', WARPSPHCORE_OPERATORS='native',
        WARPSPH_FRONTEND_OPERATORS='native', WARPSPHBOUNDARIES_BACKEND='native',
        WARPSPHCORE_NATIVE_BUILD='gpu' if gpu else 'cpu',
        WARPSPHBOUNDARIES_NATIVE_BUILD='cuda' if gpu else 'cpu',
        WARPSPH_TEST_DEVICE=args.device, WARPSPHCORE_TEST_DEVICE=args.device,
        TORCH_EXTENSIONS_DIR=str(output / 'extensions'), MAX_JOBS='2',
        WARPSPHCORE_NATIVE_VERBOSE='1',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        NUMBA_CACHE_DIR=str(output / 'numba'), MPLCONFIGDIR=str(output / 'matplotlib'))
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    for precision in ('float32', 'float64'):
        command = [str(python), '-I', str(probe / 'runtime.py'), '--prefix', str(prefix),
                   '--precision', precision, '--output', str(output / ('execution-' + precision + '.json'))]
        if args.gpu_lock is not None:
            command = ['flock', str(args.gpu_lock), *command]
        run(command, 'execution-' + precision,
            environment=env | dict(warpSPHCore_PRECISION=precision))
        scene = [str(python), '-I', str(probe / 'scene.py'), '--device', args.device,
                 '--output', str(output / ('scene-' + precision + '.pt'))]
        if args.gpu_lock is not None:
            scene = ['flock', str(args.gpu_lock), *scene]
        run(scene, 'scene-' + precision,
            environment=env | dict(warpSPHCore_PRECISION=precision))
    (output / 'receipt.json').write_text(json.dumps(dict(
        device=args.device, wheels={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in wheels.glob('*.whl')},
        revisions=revisions,
        pip_check=(output / 'pip-check.log').read_text().strip(),
        execution={precision: json.loads((output / ('execution-' + precision + '.json')).read_text())
                   for precision in ('float32', 'float64')}), indent=2) + '\n')
    print('QUALIFIED ' + str(output), flush=True)


if __name__ == '__main__':
    main()
