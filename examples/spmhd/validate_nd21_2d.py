"""Validate independent periodic histories and measure wave and divergence errors."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from nd21_2d_frames import divergence, wavePhase
from nd21_2d_reference import BRIO2D, CASES, CLOCKS, PUBLIC, UNSTABLE, WAVE, deckMetadata, inputs, readDump, traceColumns
from validate_nd21 import load


STATE = 'x y m rho h vx vy vz Bx By Bz u alpha alphaB gradh psi'.split()
FIELD = ('Bx', 'By', 'Bz')
VELOCITY = ('vx', 'vy', 'vz')


def waveError(row):
    """Complex polarization Bz + i B_perp. The positive v=B wave travels along -n."""
    phase = np.exp(-1j*wavePhase(row))
    def measure(x, y, z):
        mode = (z + 1j * (np.sqrt(.75)*y - .5*x)) * phase / .1
        fundamental = mode.mean()
        return dict(relativeRMS=float(np.sqrt(np.mean(np.abs(mode-1)**2))),
                    amplitude=float(abs(fundamental)), phaseRadians=float(np.angle(fundamental)),
                    scatter=float(np.sqrt(np.mean(np.abs(mode-fundamental)**2))))
    return dict(field=measure(*(row[k] for k in FIELD)), velocity=measure(*(row[k] for k in VELOCITY)))


def historyKeys(deck, active):
    keys = traceColumns(deck)
    if deck.evolvesRatio:
        keys += [k+'OverRho' for k in FIELD]
    if active:
        keys.remove('psi')
        keys.remove('dpsi')
        keys += ['phi', 'dphi', 'cleaningDivB']
    return keys


def checkTrace(trace, dumps, deck, active=False):
    t, steps = trace['time'], dumps['step']
    n = dumps['x'].shape[1]
    if (len(t) < 3 or steps.shape != deck.times.shape or steps.dtype.kind not in 'iu'
            or steps[0] != 0 or steps[-1] != len(t)-1 or np.any(np.diff(steps) <= 0)
            or t[0] != 0 or t[1] != 0 or np.any(np.diff(t[1:]) <= 0.)
            or not np.array_equal(t[steps], deck.times) or not np.array_equal(dumps['time'], deck.times)
            or not np.array_equal(t[:-1] + trace['dt'][:-1], t[1:])):
        raise ValueError('Broken bootstrap, clock or dump schedule')
    scalars = CLOCKS + (('dtClean', 'cleaningEnergy', 'cleaningDamping') if active else ())
    for k in [*historyKeys(deck, active), *scalars]:
        expected = (len(t),) if k in scalars else (len(t), n)
        if trace[k].shape != expected or trace[k].dtype != np.float64 or not np.isfinite(trace[k]).all():
            raise ValueError(f'Invalid FP64 history for {k}')
        if k in (*STATE, 'alphaU', 'phi', 'divB', 'dvx', 'dvy', 'dvz') and not np.array_equal(trace[k][steps], dumps[k]):
            raise ValueError(f'Public and internal values differ for {k}')
    if deck.evolvesRatio:
        for k in FIELD:
            if not np.array_equal(trace[k+'OverRho']*trace['rho'], trace[k]):
                raise ValueError('Incorrect physical magnetic field')
    if (any(trace[k].min() <= 0. for k in ('rho', 'h', 'u', 'm'))
            or np.any(trace['m'] != trace['m'][0])
            or not np.allclose((deck.gamma-1.) * dumps['rho'] * dumps['u'], dumps['p'], atol=1.e-14, rtol=1.e-14)):
        raise ValueError('Lost positivity, constant mass or EOS consistency')
    for j, key in enumerate(('x', 'y')):
        if deck == BRIO2D and key == 'x':
            continue
        if trace[key].min() < deck.bounds[0, j]-1.e-13 or trace[key].max() > deck.bounds[1, j]+1.e-13:
            raise ValueError(f'Particle outside periodic domain along {key}')


def metric(a, b, length=None):
    delta = np.abs(a-b)
    if length is not None:
        # Correct only actual wraps, preserving small errors near zero.
        delta = np.minimum(delta, np.abs(length-delta))
    peak = float(delta.max())
    return dict(peak=peak, scaled=peak/max(1., float(np.max(np.abs(b)))),
                worst=list(map(int, np.unravel_index(delta.argmax(), delta.shape))))


def trajectoryPrefix(a, b, lengths, fields):
    """Diagnose the same-step prefix without realigning unequal steps.

    Include the first discrepant accepted clock row in the diagnosis. Beyond
    that, only common scheduled snapshots represent the same physical time.
    The final dt proposal has no outgoing step and is excluded here only.
    """
    n = min(len(a['time']), len(b['time']))
    dtError = np.abs(a['dt'][:n-1]-b['dt'][:n-1])
    timeError = np.abs(a['time'][:n]-b['time'][:n])
    drift = np.flatnonzero(timeError >= 1.e-10)
    count = int(drift[0])+1 if drift.size else n
    first = {'states': None, 'rates': None}
    for key in fields:
        delta = np.abs(a[key][:count]-b[key][:count])
        if key in lengths:
            delta = np.minimum(delta, np.abs(lengths[key]-delta))
        errors = delta.max(axis=1)/max(1., np.abs(b[key]).max())
        crossed = np.flatnonzero(errors >= 1.e-7)
        if crossed.size:
            j = int(crossed[0])
            group = 'states' if key in STATE or key.endswith('OverRho') else 'rates'
            if first[group] is None or j < first[group]['step']:
                first[group] = dict(step=j, time=float(b['time'][j]), field=key, scaled=float(errors[j]))
    return dict(rows=count, firstExceedance=first, firstTimeDrift=int(drift[0]) if drift.size else None,
                maxTimeError=float(timeError[:count].max()), maxUsedDtError=float(dtError[:count-1].max(initial=0.)))


def clockSelection(trace, dumps, courantFactor):
    """Measure the NDSPMHD decision on intervals that advance time."""
    # Row 0 bootstraps with dt=0. The final row has no outgoing interval.
    used = slice(1, -1)
    force = .25 * trace['dtForce'][used]
    courant = courantFactor * trace['dtCourant'][used]
    nextDump = np.searchsorted(dumps['step'], np.arange(1, len(trace['time'])-1), side='right')
    remaining = dumps['time'][nextDump] - trace['time'][used]
    withoutForce = np.minimum(courant, remaining)
    selected = np.minimum(force, withoutForce)
    ratio = force / courant
    return dict(minForceToCourant=float(ratio.min()),
                forceBelowCourant=int(np.count_nonzero(force < courant)),
                forceShortensStep=int(np.count_nonzero(force < withoutForce)),
                peakForceStepReduction=float((withoutForce-selected).max()),
                peakSelectedDtError=float(np.abs(selected-trace['dt'][used]).max()))


def budget(trace, dumps, deck, active):
    m, rho, u = trace['m'], trace['rho'], trace['u']
    t = trace['time']
    v2 = sum(trace[k]**2 for k in VELOCITY)
    b2 = sum(trace[k]**2 for k in FIELD)
    magnetic = (.5*m*b2/rho).sum(axis=1)
    energy = (m*(u+.5*v2)).sum(axis=1) + magnetic
    entropy = (m*np.log((deck.gamma-1.)*u*rho**(1.-deck.gamma))).sum(axis=1)
    momentum = np.stack([(m*trace[k]).sum(axis=1) for k in VELOCITY], axis=1)
    div = divergence(trace)
    mean = div.mean(axis=1)
    results = dict(steps=len(t)-1, n=m.shape[1], minRho=float(rho.min()), minP=float(((deck.gamma-1.)*rho*u).min()),
                   minU=float(u.min()), entropyChange=float(entropy[-1]-entropy[0]),
                   energyChange=float(energy[-1]/energy[0]-1.), peakEnergyChange=float(abs(energy/energy[0]-1.).max()),
                   magneticChange=float(magnetic[-1]/magnetic[0]-1.),
                   peakImpulse=float(np.linalg.norm(momentum-momentum[0], axis=1).max()),
                   divTimeMean=float(np.trapezoid(mean, t)/t[-1]), divFinalMean=float(mean[-1]),
                   divFinalP99=float(np.quantile(div[-1], .99)), divPeak=float(div.max()),
                   peakPsi=None if active else float(abs(trace['psi']).max()))
    if deck.sheet:
        from sheet_metrics import sheetDivergence
        results['sheetDivergence'] = sheetDivergence(trace, div, b2)
    if active:
        cleaning = (.5*m*trace['phi']**2/rho).sum(axis=1)
        loss = np.trapezoid(trace['cleaningDamping'], t)
        results.update(finalCleaningFraction=float(cleaning[-1]/energy[0]),
                       dampingFraction=float(loss/energy[0]),
                       accountedEnergyChange=float((energy[-1]+cleaning[-1]+loss)/energy[0]-1),
                       cleaningBoundSmaller=int(np.count_nonzero(trace['dtClean'] < trace['dtCourant'])))
    if not active:
        results.update(clockSelection(trace, dumps, deck.courant))
    profiles = []
    for step in dumps['step']:
        point = dict(time=float(t[step]), mean=float(mean[step]), peak=float(div[step].max()),
                     energyChange=float(energy[step]/energy[0]-1.))
        if deck.wave and deck.equilibrium is None and deck.ohmicEta is None:
            point.update(waveError({k: trace[k][step] for k in ('time', 'x', 'y', *VELOCITY, *FIELD)}))
        profiles.append(point)
    if deck in (WAVE, UNSTABLE) or deck.equilibrium is not None:
        from tensile_metrics import tensileMetrics
        columns = None
        if deck.equilibrium is not None:
            from warpSPH.sample.spmhd import latticeShape
            nx, ny = latticeShape(*(deck.bounds[1]-deck.bounds[0]), deck.psep)
            columns = np.tile(np.arange(nx), ny)
        results['tensile'] = tensileMetrics(dumps, deck.bounds, deck.psep, wave=deck.equilibrium is None,
                                            gamma=deck.gamma, columns=columns)
    if deck.loop:
        from nd21_loop_scores import loopProfiles
        results['loopProfiles'] = loopProfiles(dumps, deck)
    if deck == BRIO2D:
        mobile = dumps['kind'][0] == 0
        length = deck.bounds[1, 1] - deck.bounds[0, 1]
        dy = dumps['y'][:, mobile] - dumps['y'][0, mobile]
        dy -= np.rint(dy/length)*length
        results['transverseRMS'] = np.sqrt(np.mean(dy**2, axis=1)).tolist()
    return dict(results, profiles=profiles)


def checkPublic(reference, deck):
    clean, diagnostic = reference/'release', reference/'diagnostic'
    public = load(clean/'dumps.npz')
    for folder in (clean, diagnostic):
        if deck == BRIO2D and (folder/'mshk1.shk').read_bytes() != (folder/deck.path/'mshk1.shk').read_bytes():
            raise ValueError('Changed shock tube states')
        if deck.equilibrium is not None:
            from nd21_tensile_setup import equilibriumOptions
            if (folder/'equilibrium.in').read_text() != equilibriumOptions(deck.equilibrium, deck.perturbed):
                raise ValueError('Incorrect equilibrium setup parameters')
        name = deck.name+'.in'
        template = deck.template+'.in'
        if (folder/name).read_text() != inputs((folder/deck.path/template).read_text(), deck):
            raise ValueError('Incorrect reference deck or control settings')
    for i, t in enumerate(deck.times):
        name = f'{deck.name}_{i:05d}.dat'
        raw = readDump(clean/name, deck)
        if (raw['time'] != t or (clean/name).read_bytes() != (diagnostic/name).read_bytes()
                or any(not np.array_equal(public[k][i], raw[k]) for k in [*PUBLIC, 'kind'])):
            raise ValueError(f'Changed or corrupted release dump {name}')
    return public


def checkConfiguration(settings, deck):
    from decks import configuration

    expected = asdict(configuration(settings['case'], settings['cleanSigma']))
    # Metadata written before mixed boundary support had only periodic planes.
    candidate = dict(settings['config'])
    candidate.setdefault('fixedX', False)
    # NDSPMHD caps alpha at one. Only Phantom decks serialize a variable cap.
    candidate.setdefault('alphaMax', 1.)
    for key in ('xmin', 'xmax'):
        candidate[key] = tuple(candidate[key])
    candidate.setdefault('equilibriumBeta', None)
    candidate.setdefault('contact', False)
    candidate.setdefault('unseeded', False)
    candidate.setdefault('ohmicEta', None)
    candidate.setdefault('layerBx', None)
    candidate.setdefault('perturbed', False)
    if settings['deck'] != deckMetadata(deck) or candidate != expected:
        raise ValueError('Candidate does not match requested controls')


def compare(reference, candidate):
    settings = json.loads((candidate/'case.json').read_text())
    case = settings['case']
    deck = CASES[case]
    active = settings['cleanSigma'] is not None
    checkConfiguration(settings, deck)
    a, outputs = load(candidate/'trace.npz'), load(candidate/'dumps.npz')
    checkTrace(a, outputs, deck, active)
    public = checkPublic(reference, deck)
    b = load(reference/'diagnostic/trace.npz')
    checkTrace(b, public, deck)
    if a['x'].shape[1] != b['x'].shape[1]:
        raise ValueError('Particle counts differ')
    lengths = dict(zip(('x', 'y'), deck.bounds[1]-deck.bounds[0], strict=True))
    if not np.array_equal(outputs['kind'], public['kind']):
        raise ValueError('Candidate particle kinds differ from the reference')
    if deck == BRIO2D:
        lengths.pop('x')
    def compareRows(left, right, fields, select):
        return {k: metric(left[k][select], right[k][select], lengths.get(k)) for k in fields}
    fields = historyKeys(deck, False)
    common = [k for k in fields if k in a]
    startup = compareRows(a, b, common, slice(0, 2))
    matched = np.array_equal(outputs['step'], public['step'])
    gates = {'startup': max(d['scaled'] for d in startup.values()) < 1.e-7}
    trajectory = {}
    if not active:
        gates['sameSteps'] = matched
        if matched:
            trajectory = compareRows(a, b, fields+list(CLOCKS), slice(None))
            gates['clocks'] = max(trajectory[k]['peak'] for k in CLOCKS) < 1.e-10
            states = STATE + (['alphaU'] if deck.loop else [])
            gates['states'] = max(trajectory[k]['scaled'] for k in states) < 1.e-7
            gates['statesAndRates'] = max(trajectory[k]['scaled'] for k in fields) < 1.e-7
    physical = [k for k in (*STATE, 'alphaU', 'p', 'divB') if k in outputs]
    snapshots = compareRows(outputs, public, physical, slice(None))
    diagnostic = {}
    if not active and (deck in (WAVE, UNSTABLE) or deck.blast or deck.layer or deck.sheet
                       or deck.equilibrium is not None or deck.ohmicEta is not None):
        diagnostic['prefix'] = trajectoryPrefix(a, b, lengths, fields)
    return dict(**diagnostic, case=case, cleanSigma=settings['cleanSigma'], gates=gates, startup=startup,
                trajectory=trajectory, outputErrors=snapshots, warpSPH=budget(a, outputs, deck, active),
                ndspmhd=budget(b, public, deck, False),
                timing={key: json.loads((root/'timing.json').read_text()) for key, root in
                        (('warpSPH', candidate), ('ndspmhd', reference/'release'), ('diagnostic', reference/'diagnostic'))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    (args.candidate/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for name, passed in result['gates'].items():
        print('PASS' if passed else 'FAIL', name)
    print({k:v for k,v in result['warpSPH'].items() if k not in ('profiles', 'loopProfiles', 'tensile')})
    raise SystemExit(0 if all(result['gates'].values()) else 1)
