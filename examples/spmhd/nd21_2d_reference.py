"""Capture original and instrumented planar NDSPMHD v2.1 releases."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

from nd21_reference import (COLUMNS, EXTRA, TRACE, instrument, record, resistivityInputs,
                            resistivityLabel, reuseBinary, run, unpack)
from nd21_blast_setup import blastSetup
from nd21_layer_setup import LAYER_INPUT, LAYER_SETUP, layerSetup
from nd21_ohmic_setup import OHMIC_SETUP, ohmicInputControls, ohmicSetup
from nd21_sheet_setup import SHEET_SETUP, sheetSetup
from nd21_tensile_setup import equilibriumOptions, equilibriumSetup


from warpSPH.configurations.spmhdPresets import (
    BRIO2D, GAMMA, KH, KH_FIELDS, LAYER_END, LAYER_RESOLUTIONS, LOOP, PLANE as CASES, ROTOR, SHEET,
    SHEET_STRESS_CASES, UNSTABLE, VORTEX, WAVE, Deck, deckMetadata, equilibriumDeck,
)


HISTORY = TRACE + EXTRA + 'y psi dpsi divB gradPsiX gradPsiY gradPsiZ'.split()
CLOCKS = ('time', 'dt', 'dtCourant', 'dtForce', 'dtAV')
PUBLIC = ['x', 'y', *COLUMNS[1:]]


def inputs(text, deck):
    """Only change declared controls, checking the unmodified deck first."""
    original = KH if deck.layer else CASES[deck.key if deck.name == 'mshk1' else deck.template]
    controls = (('psep', 'psep'), ('C_cour', 'courant'), ('tmax', 'end'),
                ('tout', 'interval'), ('idivbzero', 'cleaning'), ('imagforce', 'imagforce'))
    if deck.blast or deck.sheet:
        controls += (('gamma', 'gamma'),)
    if deck.layer:
        controls += (('iavlim', 'iavlim'), ('alphaumin', 'alphaUMin'))
    values = [(key, getattr(original, attr), getattr(deck, attr)) for key, attr in controls]
    if deck.layer:
        values.append(('imhd', 0, 1))
    if deck.ohmicEta is not None:
        values.extend(ohmicInputControls(deck.ohmicEta))
    if deck.sheet:
        values.extend((('alphaBmin', 1., deck.alphaBMin), ('iavlimB', 0, deck.iavlimB)))
    for key, old, new in values:
        pattern = rf'(?m)^( *{key} *= *)(\S+)'
        tokens = re.findall(pattern, text)
        if len(tokens) != 1 or float(tokens[0][1]) != old:
            raise ValueError(f'Unexpected original {key}')
        if new != old:
            text = re.sub(pattern, rf'\g<1>{new}', text)
    if deck.alphaBMin is not None and not deck.sheet:
        text = resistivityInputs(text, (deck.alphaBMin, deck.iavlimB), originalSwitch=0)
    return text


def perturbationSigns(seed, n):
    """Absolute nextafter directions, ordered by particle then velocity component."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, 2, size=(n, 2), dtype=np.int8)*2 - 1


def captureEnsemble(root, archives):
    """One build, eight independently seeded sign files, unchanged timestepper."""
    binary = root / 'build'
    build(binary, archives, VORTEX, False, perturb=True, randomSigns=True)
    for seed in range(1, 9):
        directory = root / f'seed{seed}'
        directory.mkdir()
        for filename in ('2DSPMHD', 'morstang.in'):
            shutil.copy2(binary / filename, directory / filename)
        signs = perturbationSigns(seed, 128**2)
        signs.tofile(directory / 'directions.bin')
        metadata = dict(deckMetadata(VORTEX), seed=seed, perturbVelocity=True, generator='PCG64')
        (directory / 'case.json').write_text(json.dumps(metadata)+'\n')
        steps = run(directory, VORTEX, binary='2DSPMHD', timeout=300.)
        dumps = capture(directory, steps, VORTEX)
        render(directory, VORTEX, steps, dumps, control=True)


def perturbVelocity(path, *, randomSigns=False, wave=False):
    """Change the setup alone, by one binary64 spacing in each velocity."""
    text = path.read_text()
    marker = ' ntotal = npart' if wave else '!--allow for tracing flow'
    if text.count(marker) != 1:
        raise ValueError('Unexpected velocity perturbation site')
    update = """ vel(1:2,1:npart) = nearest(vel(1:2,1:npart),sign(1.,vel(1:2,1:npart)))
"""
    if randomSigns:
        update = """ block
    integer(kind=1) :: direction(2,npart)
    integer :: unit
    open(newunit=unit,file='directions.bin',access='stream',form='unformatted',status='old')
    read(unit) direction
    close(unit)
    if (any(abs(direction) /= 1)) error stop 'invalid ULP signs'
    vel(1:2,1:npart) = nearest(vel(1:2,1:npart),real(direction))
 end block
"""
    date = '2026-12-26' if wave else '2026-12-25'
    notice = f'! Modified by warpSPH on {date} for a one-ULP velocity sensitivity control.\n'
    path.write_text(notice + text.replace(marker, update + marker))


def build(root, archives, deck, diagnostic, *, perturb=False, randomSigns=False, diagnosticHook=None,
          reuseEquilibrium=None, reuseBuild=None):
    if reuseBuild is not None and (reuseEquilibrium is not None or perturb or diagnosticHook is not None):
        raise ValueError('Build reuse requires a standard capture without custom source hooks')
    if reuseEquilibrium is not None and (deck.equilibrium is None or perturb or diagnosticHook is not None):
        raise ValueError('Reusable binaries are available for standard equilibrium captures')
    unpack(root, archives)
    if deck.layer:
        path = root / 'ndspmhd/src' / LAYER_SETUP
        source = path.read_text()
        patched = layerSetup(source, contact=deck.contact, bx=deck.layerBx, unseeded=deck.unseeded)
        if patched != source:
            path.write_text(patched)
    if deck.blast:
        path = root / 'ndspmhd/src/setup_rotor2D_mhd.f90'
        path.write_text(blastSetup(path.read_text()))
    if deck.sheet:
        path = root / 'ndspmhd/src' / SHEET_SETUP
        path.write_text(sheetSetup(path.read_text()))
    if deck.ohmicEta is not None:
        path = root / 'ndspmhd/src' / OHMIC_SETUP
        path.write_text(ohmicSetup(path.read_text()))
    if deck.equilibrium is not None:
        path = root / 'ndspmhd/src/setup_alfvenwaveND.f90'
        path.write_text(equilibriumSetup(path.read_text()))
        (root / 'equilibrium.in').write_text(equilibriumOptions(deck.equilibrium, deck.perturbed))
    if perturb:
        if deck not in (VORTEX, UNSTABLE, WAVE):
            raise ValueError('The velocity control requires an archived vortex or wave')
        source = 'setup_alfvenwaveND.f90' if deck.wave else 'setup_orszagtang2D_mhd.f90'
        perturbVelocity(root / 'ndspmhd/src' / source, randomSigns=randomSigns, wave=deck.wave)
    if diagnostic:
        instrument(root / 'ndspmhd/src/evolve.f90', deck, planar=True, conductivity=deck.loop)
    if diagnosticHook is not None:
        if not diagnostic:
            raise ValueError('A diagnostic hook requires the recorder')
        diagnosticHook(root / 'ndspmhd/src')
    previous = reuseEquilibrium if reuseEquilibrium is not None else reuseBuild
    if previous is not None:
        reuseBinary(root, previous, deck.path, '2DSPMHD')
    else:
        env = dict(os.environ, NDSPMHD_DIR=str((root / 'ndspmhd').resolve()), SYSTEM='gfortran')
        with (root / 'build.log').open('w') as log:
            subprocess.run(['make', '2D'], cwd=root / deck.path, stdout=log, stderr=subprocess.STDOUT,
                           env=env, check=True)
        shutil.copy2(root / deck.path / '2DSPMHD', root / '2DSPMHD')
    if deck == BRIO2D:
        shutil.copy2(root / deck.path / 'mshk1.shk', root / 'mshk1.shk')
    template = deck.template + '.in'
    (root / (deck.name + '.in')).write_text(inputs((root / deck.path / template).read_text(), deck))


def readDump(path, deck):
    with path.open('rb') as stream:
        header = record(stream)
        t, n, total, gamma, hfact, *flags, x0, y0, x1, y1 = struct.unpack_from('<diidd6i4d', header)
        xBoundary = 1 if deck == BRIO2D else 3
        if ((gamma, hfact) != (deck.gamma, 1.2) or flags != [2, 3, 26, 2, xBoundary, 3] or not 0 < n <= total
                or not np.allclose([[x0, y0], [x1, y1]], deck.bounds, rtol=0., atol=1.e-14)):
            raise ValueError(f'Unexpected header {header!r}')
        row = {k: np.frombuffer(record(stream), '<f8') for k in PUBLIC}
        row['kind'] = np.frombuffer(record(stream), '<i4')
        if stream.read(1) or any(v.size != total for v in row.values()) or not np.isin(
                row['kind'][:n], (0, 1) if deck == BRIO2D else (0,)).all():
            raise ValueError(f'Invalid particles in {path}')
        return dict(time=t, **{k: v[:n] for k, v in row.items()})


def traceColumns(deck):
    return HISTORY + (['alphaU', 'dalphaU'] if deck.loop else [])


def capture(root, steps, deck):
    rows = [readDump(root / f'{deck.name}_{i:05d}.dat', deck) for i in range(len(steps))]
    dumps = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if not np.array_equal(dumps['time'], deck.times):
        raise ValueError('Incorrect reference schedule')
    np.savez(root / 'dumps.npz', step=steps, **dumps)
    if (root / 'accepted.bin').exists():
        n = dumps['x'].shape[1]
        columns = traceColumns(deck)
        data = np.memmap(root / 'accepted.bin', dtype='<f8', mode='r').reshape(steps[-1]+1, 5 + n*len(columns))
        trace = dict(zip(CLOCKS, data[:, :5].T, strict=True))
        trace.update({key: data[:, 5+j*n:5+(j+1)*n] for j, key in enumerate(columns)})
        if not np.array_equal(trace['time'][steps], deck.times):
            raise ValueError('Diagnostic schedule mismatch')
        if deck.evolvesRatio:
            for key in ('Bx', 'By', 'Bz'):
                trace[key+'OverRho'] = trace[key]
                trace[key] = trace[key] * trace['rho']
        np.savez(root / 'trace.npz', **trace)
    return dumps


def makeFrames(root, deck, label):
    if deck == BRIO2D:
        from nd21_brio2d import Brio2DFrames
        return Brio2DFrames(root, label)
    from nd21_2d_frames import Frames
    return Frames(root, deck, label)


def render(root, deck, steps, dumps, *, control=False, label=None):
    from warpSPH.runner.media import encodeFrames
    title = 'NDSPMHD 1 ULP control' if control else 'NDSPMHD v2.1'
    title = label or title
    if deck.alphaBMin is not None:
        title += '   /   ' + resistivityLabel(deck.alphaBMin, deck.iavlimB)
    frames = makeFrames(root, deck, title)
    try:
        for i, step in enumerate(steps):
            frames.draw({k: v[i] for k, v in dumps.items()}, step)
    finally:
        frames.close()
    if not encodeFrames(str(root), framerate=8, gif=False):
        raise RuntimeError('Could not encode reference movie')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    reusePaths = parser.add_mutually_exclusive_group()
    reusePaths.add_argument('--reuseEquilibrium', type=Path,
                            help='Reuse both binaries from a completed equilibrium reference capture')
    reusePaths.add_argument('--reuseBuild', type=Path,
                            help='Reuse both binaries from a completed reference capture with the same setup')
    perturbations = parser.add_mutually_exclusive_group()
    perturbations.add_argument('--ensemble', action='store_true', help='Eight one-ULP morstang controls')
    perturbations.add_argument('--perturbVelocity', action='store_true',
                        help='Run one sensitivity control, separately from the unmodified release')
    args = parser.parse_args()
    deck = CASES[args.case]
    if args.reuseEquilibrium is not None and deck.equilibrium is None:
        parser.error('--reuseEquilibrium requires an equilibrium case')
    if (args.reuseBuild is not None or args.reuseEquilibrium is not None) and (args.ensemble or args.perturbVelocity):
        parser.error('Build reuse requires a standard reference capture')
    clean, trace = (args.exportRoot / name for name in ('release', 'diagnostic'))
    if args.ensemble:
        if deck != VORTEX:
            parser.error('--ensemble requires morstang')
        captureEnsemble(args.exportRoot, args.archives)
        return
    if args.perturbVelocity:
        root = args.exportRoot
        build(root, args.archives, deck, False, perturb=True)
        (root / 'case.json').write_text(json.dumps(dict(deckMetadata(deck), perturbVelocity=True)) + '\n')
        steps = run(root, deck, binary='2DSPMHD', timeout=300.)
        render(root, deck, steps, capture(root, steps, deck), control=True)
        return
    for root in (clean, trace):
        equilibriumSource = args.reuseEquilibrium / root.name if args.reuseEquilibrium is not None else None
        reuse = args.reuseBuild / root.name if args.reuseBuild is not None else None
        build(root, args.archives, deck, root == trace, reuseEquilibrium=equilibriumSource, reuseBuild=reuse)
        (root / 'case.json').write_text(json.dumps(deckMetadata(deck)) + '\n')
        steps = run(root, deck, binary='2DSPMHD', timeout=300.)
        dumps = capture(root, steps, deck)
        render(root, deck, steps, dumps)
    for i in range(len(deck.times)):
        name = f'{deck.name}_{i:05d}.dat'
        if (clean / name).read_bytes() != (trace / name).read_bytes():
            raise ValueError(f'Diagnostic build changed {name}')
    print(f'All {len(deck.times)} public dumps byte-identical.', flush=True)


if __name__ == '__main__':
    main()
