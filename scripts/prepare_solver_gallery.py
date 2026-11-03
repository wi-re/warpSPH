"""Extract exact whole-particle frames for the Remote renderer; never rerun physics."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--dams', type=Path)
    ap.add_argument('--from-selections', action='store_true',
                    help='Rebuild render inputs from portable selected HDF5 states and scenes.json')
    args = ap.parse_args()
    root = args.output.resolve()
    data_dir = root / 'render-data'
    data_dir.mkdir(parents=True, exist_ok=True)
    if args.from_selections:
        scenes = json.loads((root / 'scenes.json').read_text())
        for scene in scenes:
            with h5py.File(root / scene['selectedRecording'], 'r') as h:
                for name, field in scene['arrays'].items():
                    group = 'particles' if name in ('masses', 'kinds', 'UIDs') else 'frames'
                    values = h[group + '/' + name][...]
                    values = values if group == 'particles' else values[0]
                    assert list(values.shape) == field['shape'] and np.isfinite(values).all()
                    np.asarray(values, dtype='<f4').tofile(root / field['url'])
        print(f'Rebuilt render inputs from {len(scenes)} portable selected states')
        return
    if args.dams is None:
        ap.error('--dams is required unless --from-selections is used')
    selected_dir = root / 'selected'
    selected_dir.mkdir(exist_ok=True)
    sys.path.insert(0, str(Path(__file__).parent / 'acsph_reference'))
    from render import read_snapshot
    scenes = []

    def save(key, title, subtitle, source, time, arrays, field, bounds, limits,
             palette='viridis', domain=None, normalization='linear'):
        n = arrays['positions'].shape[0]
        assert all(np.isfinite(a).all() for a in arrays.values())
        fluid = arrays['kinds'] == 0
        values = (np.linalg.norm(arrays[field], axis=1)
                  if arrays[field].ndim == 2 else arrays[field])
        fields = {}
        selected = selected_dir / f'{key}.h5'
        with h5py.File(selected, 'w') as h:
            h.attrs.update(format='warpSPHRemote-stacked-v1', completed=True,
                           source=str(source), selection='All particles at one saved time; retained display fields; no resampling')
            h['time'] = [float(time)]
            if domain:
                for name, value in domain.items():
                    h['domain/' + name] = value
            for name, a in arrays.items():
                group = 'particles' if name in ('masses', 'kinds', 'UIDs') else 'frames'
                a = np.asarray(a)
                h.create_dataset(group + '/' + name, data=a if group == 'particles' else a[None],
                                 compression='gzip', compression_opts=4, shuffle=True)
        for name, a in arrays.items():
            a = np.asarray(a, dtype='<f4')
            file = data_dir / f'{key}-{name}.bin'
            a.tofile(file)
            fields[name] = dict(url='render-data/' + file.name, shape=list(a.shape))
        scenes.append(dict(id=key, title=title, subtitle=subtitle, source=str(source),
                           sourceSha256=hashlib.file_digest(open(source, 'rb'), 'sha256').hexdigest()
                           if Path(source).suffix == '.bin' else None,
                           time=float(time), particles=n, fluidParticles=int(fluid.sum()),
                           arrays=fields, field=field, bounds=bounds, limits=limits,
                           palette=palette, domain=domain, normalization=normalization,
                           actualRange=[float(values[fluid].min()), float(values[fluid].max())],
                           clippedFraction=float(np.mean((values[fluid] < limits[0]) |
                                                        (values[fluid] > limits[1])))))
        scenes[-1]['selectedRecording'] = str(selected.relative_to(root))

    for variant in ['00-michel-baseline', '01-michel-transport', '02-michel-bdf']:
        files = []
        for path in (args.dams / variant / 'snapshots').glob('*.bin'):
            with path.open('rb') as f:
                _, t = struct.unpack('<id', f.read(12))
            files.append((t, path))
        for target in [.75, 1.15, 1.53]:
            t, path = min(files, key=lambda x: abs(x[0] - target))
            d = read_snapshot(path)
            arrays = dict(positions=d['x'], velocities=d['v'], densities=d['rho'], pressures=d['p'],
                          masses=d['rho'] * d['volume'],
                          kinds=np.where(d['bc'] == 1, 0, 1).astype('i4'),
                          UIDs=np.arange(len(d['x']), dtype='i8'))
            save(f'dam-{variant}-{target:.2f}', 'Lobovsky dam break',
                 f'ACSPH · {variant[3:]} · 30 Oct 2026', path.resolve(), t, arrays,
                 'velocities', [[-.025, -.025], [1.635, 1.025]], [0, 3.2])

    recipes = [
        ('triple-128', 'Triple-point interaction', 'CRKSPH · equal mass · nx 128',
         [2, 3.5, 5], 'densities', [[0, 0], [7, 3]], [.1, 5.5], 'magma', 'log'),
        ('triple-256', 'Triple-point interaction', 'CRKSPH · equal mass · nx 256',
         [2, 3.5, 5], 'densities', [[0, 0], [7, 3]], [.1, 7], 'magma', 'log'),
        ('khh-512', 'Kelvin–Helmholtz instability', 'CRKSPH · 512² particles',
         [1.5, 2.5, 4], 'densities', [[0, 0], [1, 1]], [.8, 2.2], 'magma', 'linear'),
        ('sloshing-400', 'Sloshing tank', 'deltaSPH · nx 400',
         [2.4, 3.5, 4.8], 'velocities', [[-.49, -.04], [.49, .56]], [0, 2.5], 'viridis', 'linear'),
        ('random-256', 'Decaying turbulence', 'deltaSPH · 256² particles · unforced',
         [1, 3, 6], 'velocities', [[-1, -1], [1, 1]], [0, .75], 'viridis', 'linear'),
        ('wake-periodic-768', 'Flow past a cylinder', 'deltaSPH · 24D × 12D periodic box · initial Re 100',
         [20, 30, 35], 'velocities', [[4, 1], [24, 11]], [0, 1.6], 'viridis', 'linear'),
    ]
    for name, title, subtitle, targets, field, bounds, limits, palette, norm in recipes:
        source = root / 'runs' / name / 'trajectory.h5'
        summary = source.parent / 'summary.json'
        if not summary.exists():
            print('Pending:', name)
            continue
        run_summary = json.loads(summary.read_text())
        with h5py.File(source, 'r') as h:
            curated_window = run_summary.get('status') == 'curated_window' and h.attrs.get('recordingClosed')
            if not h.attrs.get('completed') and not curated_window:
                raise ValueError(f'Incomplete trajectory: {source}')
            times = h['time'][...]
            domain = {k: h['domain/' + k][...].tolist() for k in ['min', 'max', 'periodic']}
            for target in targets:
                i = int(np.abs(times - target).argmin())
                arrays = {k: h['frames/' + k][i] for k in h['frames']}
                arrays.update({k: h['particles/' + k][...] for k in ['masses', 'kinds', 'UIDs']})
                save(f'{name}-{target:.2f}', title, subtitle + ' · 3 Nov 2026',
                     source, times[i], arrays, field, bounds, limits, palette, domain, norm)
                scenes[-1]['sourceFrameIndex'] = i
                scenes[-1]['sourceFrameTime'] = float(times[i])
                scenes[-1]['sourceRunStatus'] = run_summary.get('status', 'completed')
                if name == 'triple-256':
                    scenes[-1]['particleSizeRatio'] = 2.5
                with h5py.File(root / scenes[-1]['selectedRecording'], 'r+') as selected:
                    selected.attrs.update(sourceFrameIndex=i,
                                          sourceRunStatus=scenes[-1]['sourceRunStatus'],
                                          sourceSolverTargetReached=bool(h.attrs.get('completed', False)))
                if name in ('random-256', 'wake-periodic-768'):
                    scenes[-1]['streamlines'] = dict(resolution=256, seeds=14, steps=700)
                if name == 'wake-periodic-768':
                    scenes[-1]['streamlines'] = dict(resolution=512, seeds=14, steps=700,
                                                     seedLayout='staggered', seedCount=120)
                    scenes[-1]['body'] = dict(shape='disk', center=[6, 6], radius=.5,
                                              source='cylinderWake case geometry: xb=6, Ly=12, D=1')
                    scenes[-1]['boundaryConditions'] = 'Fully periodic in x and y; no pinned velocity bands; unforced initial uniform flow'
    (root / 'scenes.json').write_text(json.dumps(scenes, indent=2) + '\n')
    print(f'Prepared {len(scenes)} scenes in {root}')


if __name__ == '__main__':
    main()
