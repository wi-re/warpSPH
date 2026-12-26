"""Compare independent Warp CUDA and pinned Phantom v1.0 wave histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from decks import VOLUME, configuration, settings
from nd21_reference import record
from phantom_alfven import archivedAlfvenNorms, scoreAlfvenWave, waveDirection
from phantom_reference import comparePhantomWave, readPhantomDump, readRuntimeOptions, scorePhantomWave
from seed_controls import scoreSeed, seedDecay, withCourant
from phantom_trace import CLOCK, COLUMNS, readTrace
from warpSPH.sample.spmhd_phantom import SEED_AMPLITUDE, phantomWaveGeometry, phantomWaveResolution
from validate_nd21 import load


FIELD_LIMIT = 1.e-7
CLOCK_LIMIT = 1.e-10
BY_MAE_LIMIT = 1.e-7
SEED_LIMIT = FIELD_LIMIT*SEED_AMPLITUDE
# Companion archive mhd/linwaves/{,slow/}errors.txt at 586e55d.
ARCHIVED_BY = {
    'fast16': (1.35993e-4, 1.78779e-4, 6.20880e-4),
    'fast22': (1.53541e-5, 1.70350e-5, 2.41030e-5),
    'fast32': (4.77318e-6, 5.31304e-6, 7.74159e-6),
    'slow16': (4.39808e-5, 4.88429e-5, 6.87734e-5),
    'slow22': (4.09418e-5, 4.54202e-5, 6.49219e-5),
    'slow32': (2.42116e-5, 2.69080e-5, 3.83789e-5),
}
POSITIONS = tuple('xyz')
VELOCITY = ('vx', 'vy', 'vz')
MAGNETIC = ('Bx', 'By', 'Bz')
NATIVE = tuple(key+'OverRho' for key in MAGNETIC)
RATES = ('dvx', 'dvy', 'dvz', 'den', 'dbx', 'dby', 'dbz', 'dphi')
FIELDS = (*[key for key in COLUMNS if not key.startswith('q') and key != 'divB'],
          *NATIVE, 'm', 'rho', 'p', *MAGNETIC)
FORCE_DIVERGENCE = ('cleaningDivergence', 'symmetricDivergence')


def _payload(path):
    with path.open('rb') as stream:
        preamble = record(stream)
        record(stream)  # Phantom includes the build and timestamp in this record.
        return hashlib.sha256(preamble + stream.read()).hexdigest()


def _checkReferenceRuntime(path, config, prefix):
    if not path.is_file():
        raise ValueError(f'Missing saved Phantom runtime input: {path}')
    options = readRuntimeOptions(path)
    expected = dict(tmax=config.endTime, dtmax=config.outputInterval, C_cour=config.courantFactor,
                    C_force=config.forceFactor, tolv=settings(config.case, config)['tolv'],
                    hfact=config.hfact, tolh=config.tolh, alpha=config.alphaMin,
                    alphamax=config.alphaMax, alphau=config.alphaUMin, alphaB=config.alphaBMin,
                    psidecayfac=config.cleanSigma, overcleanfac=1., beta=config.beta,
                    avdecayconst=config.avdecayconst, etamhd=0., damp=0., ieos=2, ipdv_heating=1,
                    ishock_heating=1, iresistive_heating=1, icooling=0, iexternalforce=0,
                    irealvisc=0, nmax=-1, nmaxdumps=-1, nfulldump=10)
    if config.case.startswith('seed'):
        expected.update(nfulldump=1, psidecayfac=seedDecay(config.cleanSigma))
    if 'maxdensits' in options:
        expected['maxdensits'] = config.maxdensits
    for key, want in expected.items():
        raw = options.get(key, '')
        try:
            got = float(raw.replace('D', 'E').replace('d', 'e'))
        except ValueError:
            raise ValueError(f'Invalid or missing {key} in {path}: {raw!r}') from None
        if got != want:
            raise ValueError(f'Unexpected {key} in {path}: expected {want}, found {raw}')
    startup = f'{prefix}_00000.tmp'
    if options.get('dumpfile') != startup:
        raise ValueError(f'Expected fresh-start dumpfile={startup} in {path}')


def _readReference(path, config, stock=None):
    nx = phantomWaveResolution(config.case)
    prefix = f'wave{nx}'
    initial = path/f'{prefix}_00000'
    _checkReferenceRuntime(path/f'{prefix}.input.in', config, prefix)
    count = int(np.prod(phantomWaveGeometry(nx)))
    trace = readTrace(path/'accepted.bin', count)
    if any(np.any(trace[key] <= 0.) for key in ('dtCourant', 'dtForce')):
        raise ValueError(f'Invalid reference timestep bounds in {path}')
    divergence = path/'force-divergence.bin'
    if divergence.is_file():
        direct = np.fromfile(divergence, dtype='<f8').reshape(len(trace['time']), 2, count)
        if not np.isfinite(direct).all():
            raise ValueError('Non-finite reference force divergence')
        trace.update({key: direct[:, i] for i, key in enumerate(FORCE_DIVERGENCE)})
    schedule = np.linspace(0., config.endTime, round(config.endTime/config.outputInterval) + 1)
    outputCount = len(schedule)
    public = []
    steps = []
    payloads = []
    for index, expectedTime in enumerate(schedule):
        dump = path/f'{prefix}_{index:05d}'
        if not dump.is_file():
            raise ValueError(f'Missing Phantom public sample at t={expectedTime:g}: {dump}')
        snapshot = readPhantomDump(dump)
        # Small dumps save their times and position data in FP32.
        if abs(snapshot['time']-expectedTime) > 1.e-7 or len(snapshot['x']) != count:
            raise ValueError(f'Invalid time or particle count in Phantom dump: {dump}')
        if (config.phantomSeed or index in (0, outputCount-1)) and snapshot['small']:
            raise ValueError(f'Missing full Phantom data at t={expectedTime:g}: {dump}')
        step = int(np.argmin(abs(trace['time']-snapshot['time'])))
        if abs(trace['time'][step]-expectedTime) > CLOCK_LIMIT or (steps and step <= steps[-1]):
            raise ValueError(f'Reference dump has no matching accepted sample: {dump}')
        public.append(snapshot)
        steps.append(step)
        payloads.append(_payload(dump))
    if steps[0] != 0 or steps[-1] != len(trace['time'])-1:
        raise ValueError(f'Incomplete reference accepted time history in {path}')
    trace['m'] = np.broadcast_to(public[0]['mass'], trace['h'].shape)
    trace['rho'] = trace['m']*(config.hfact/trace['h'])**3
    trace['p'] = (config.gamma-1.)*trace['rho']*trace['u']
    for axis, physical, native in zip('xyz', MAGNETIC, NATIVE, strict=True):
        trace[native] = trace.pop('q'+axis)
        trace[physical] = trace[native]*trace['rho']

    if stock is None:
        sibling = path.parent/'stock'
        frozen = Path(__file__).resolve().parents[2]/'reports/spmhd/matched26/phantom'/config.case/'evolution'
        stock = next((folder for folder in (sibling, sibling/config.case, frozen)
                      if (folder/initial.name).is_file()), None)
    expected = []
    source = None
    if stock is not None:
        stockRuntime = stock/f'{prefix}.input.in'
        if stockRuntime.is_file():
            _checkReferenceRuntime(stockRuntime, config, prefix)
        expected = [_payload(stock/f'{prefix}_{index:05d}') for index in range(outputCount)]
        source = str(stock)
    else:
        receipt = path.parent/'verification.json'
        if receipt.is_file():
            data = json.loads(receipt.read_text())['cases'].get(config.case, {})
            expected = [snapshot['payloadSHA256'] for snapshot in data.get('snapshots', [])]
            source = str(receipt)
    return trace, public, np.array(steps), payloads, payloads == expected, source


def _checkCandidate(trace, dumps, config):
    time = trace['time']
    if time.ndim != 1 or len(time) == 0 or trace['x'].ndim != 2 or trace['x'].shape[1] == 0:
        raise ValueError('Empty or invalid CUDA trace shape')
    dimensions = (len(time), trace['x'].shape[1])
    optional = [key for key in FORCE_DIVERGENCE if key in trace]
    for key in (*FIELDS, *optional, *CLOCK, 'dtClean', 'divB'):
        value = trace[key]
        expected = time.shape if key in (*CLOCK, 'dtClean') else dimensions
        if value.shape != expected or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError(f'Invalid FP64 CUDA trace field {key}')
    steps = dumps['step']
    if (steps.ndim != 1 or steps.dtype.kind not in 'iu'
            or np.any(steps < 0) or np.any(steps >= len(time)) or np.any(np.diff(steps) <= 0)):
        raise ValueError('Invalid CUDA public output indices')
    publicFields = (*POSITIONS, *VELOCITY, *MAGNETIC, *NATIVE, 'rho', 'p', 'h', 'u', 'alpha',
                    'phi', 'divB', 'time')
    gates = dict(
        positiveBounds=bool(all(np.all(trace[key] > 0.) for key in ('dtCourant', 'dtForce', 'dtClean'))),
        candidateClock=bool(time[0] == 0. and np.all(np.diff(time) > 0.)
                            and np.all(trace['dt'] > 0.)
                            and np.allclose(time[:-1]+trace['dt'][:-1], time[1:], rtol=0., atol=4.e-15)),
        publicMatchesTrace=all(np.array_equal(dumps[key], trace[key][steps]) for key in publicFields),
        physicalField=all(np.array_equal(trace[key], trace[native]*trace['rho'])
                          for key, native in zip(MAGNETIC, NATIVE, strict=True)),
        eos=bool(np.allclose(trace['p'], (config.gamma-1.)*trace['rho']*trace['u'], rtol=2.e-15, atol=0.)),
        fixedMass=bool(np.all(trace['m'] == trace['m'][0, 0]) and trace['m'][0, 0] > 0.),
    )
    return steps, gates


def _metric(candidate, reference, length=None, *, offset=0):
    error = np.abs(candidate-reference)
    if length is not None:
        error = np.minimum(error, np.abs(length-error))
    index = np.unravel_index(error.argmax(), error.shape)
    peak = float(error[index])
    result = dict(peak=peak, scaled=peak/max(1., float(np.max(abs(reference)))),
                  step=int(index[0])+offset, candidate=float(candidate[index]), reference=float(reference[index]))
    if candidate.ndim == 2:
        result['particle'] = int(index[1])
    return result


def _forceLimits(candidate, native, forceFactor):
    """Compare inactive flags separately from actual force estimates.

    The release assigns bignumber after scaling, while the device marks
    an unbounded particle before scaling. Keep the original arrays intact.
    """
    warp, phantom = candidate['dtForce'], native['dtForce']
    offWarp = warp == forceFactor*1.e6
    offPhantom = phantom == 1.e29
    joint = ~(offWarp | offPhantom)
    relative = np.abs(warp[joint]/phantom[joint]-1.)
    return dict(warpUnbounded=int(offWarp.sum()), phantomUnbounded=int(offPhantom.sum()),
                flagDisagreements=int(np.count_nonzero(offWarp != offPhantom)),
                finitePairs=int(joint.sum()),
                peakFiniteRelativeError=float(relative.max()) if relative.size else None)


def _budgets(trace, gamma, steps):
    t, m, rho, u = (trace[key] for key in ('time', 'm', 'rho', 'u'))
    pressure = (gamma-1.)*rho*u
    minimum = {name: float(value.min()) for name, value in (('rho', rho), ('h', trace['h']), ('u', u), ('p', pressure))}
    result = dict(positivity=minimum, steps=len(t)-1, particles=rho.shape[1])
    if min(minimum.values()) <= 0.:
        return result
    momentum = np.stack([(m*trace[key]).sum(axis=1) for key in VELOCITY], axis=1)
    speed = np.sqrt(sum(trace[key]**2 for key in VELOCITY))
    b2 = sum(trace[key]**2 for key in MAGNETIC)
    magnetic = (.5*m*b2/rho).sum(axis=1)
    cleaning = (.5*m*trace['phi']**2/rho).sum(axis=1)
    energy = (m*(u+.5*speed**2)).sum(axis=1) + magnetic
    entropy = (m*np.log(pressure/rho**gamma)).sum(axis=1)
    div = np.divide(trace['h']*abs(trace['divB']), np.sqrt(b2), out=np.zeros_like(b2), where=b2>0.)
    volume = m/rho
    divVolumeMean = (volume*div).sum(axis=1)/volume.sum(axis=1)
    result.update(momentumInitial=momentum[0].tolist(), momentumFinal=momentum[-1].tolist(),
                  peakImpulse=float(np.linalg.norm(momentum-momentum[0], axis=1).max()),
                  maxSpeed=float(speed.max()), energyInitial=float(energy[0]), energyFinal=float(energy[-1]),
                  relativeEnergyChange=float(energy[-1]/energy[0]-1.),
                  peakRelativeEnergyChange=float(abs(energy/energy[0]-1.).max()),
                  magneticEnergyChange=float(magnetic[-1]-magnetic[0]),
                  finalCleaningEnergy=float(cleaning[-1]), entropyChange=float(entropy[-1]-entropy[0]),
                  peakAbsoluteEntropyChange=float(abs(entropy-entropy[0]).max()),
                  divPeak=float(div.max()), divFinalMean=float(divVolumeMean[-1]),
                  divFinalP99=float(np.quantile(div[-1], .99)),
                  divTimeMean=float(np.trapezoid(divVolumeMean, t)/t[-1]) if t[-1] > 0. else None,
                  alphaPeak=float(trace['alpha'].max()), alphaTargetPeak=float(trace['alphaTarget'].max()),
                  forceBelowCourant=int(np.count_nonzero(trace['dtForce'][:-1]<trace['dtCourant'][:-1])),
                  minForceToCourant=float(np.min(trace['dtForce']/trace['dtCourant'])) if np.all(trace['dtCourant'] > 0.) else None)
    for key in FORCE_DIVERGENCE:
        if key in trace:
            scaled = np.divide(trace['h']*abs(trace[key]), np.sqrt(b2), out=np.zeros_like(b2), where=b2>0.)
            result[key] = dict(peak=float(scaled.max()), finalMean=float((volume[-1]*scaled[-1]).sum()/volume[-1].sum()))
    if 'cleaningDamping' in trace:
        loss = np.trapezoid(trace['cleaningDamping'], t)
        result.update(cleaningDissipatedEnergy=float(loss),
                      relativeAccountedEnergyChange=float((energy[-1]+cleaning[-1]+loss)/(energy[0]+cleaning[0])-1.))
    result['outputs'] = [
        dict(step=int(i), time=float(t[i]), maxVelocity=float(speed[i].max()), maxField=float(np.sqrt(b2[i]).max()),
             scaledDivB=float(div[i].max()), volumeWeightedDivB=float(divVolumeMean[i]),
             energy=float(energy[i]), entropy=float(entropy[i]), momentum=momentum[i].tolist())
        for i in steps
    ]
    return result


def _snapshot(trace, step, box, gamma):
    fields = (*POSITIONS, *VELOCITY, *MAGNETIC, 'rho', 'u', 'h', 'alpha', 'divB', 'time')
    snapshot = {key: trace[key][step] for key in fields}
    return dict(snapshot, psi=trace['phi'][step], gamma=gamma, box=box, mass=trace['m'][step])


def _publicRow(trace, step, reference):
    row = _snapshot(trace, step, reference['box'], reference['gamma'])
    if reference['small']:
        for axis in POSITIONS:
            row[axis] = row[axis].astype(reference['x'].dtype)
        row['h'] = row['h'].astype(np.float32).astype(np.float64)
        row['rho'] = reference['mass']*(reference['hfact']/row['h'])**3
    return row


def _predictMagnetic(trace, step):
    # Phantom caches B after the drift and full-step predictor, before
    # the final kick changes the evolved B/rho. Startup has no predictor.
    previous = max(0, step-1)
    dt = trace['dt'][previous] if step > 0 else 0.
    return {
        field: (trace[native][previous]+dt*trace['db'+axis][previous])*trace['rho'][step]
        for axis, field, native in zip('xyz', MAGNETIC, NATIVE, strict=True)
    }


def _magneticErrors(actual, cached):
    results = {}
    for index, key in enumerate(MAGNETIC):
        error = abs(actual[key]-cached[:, index])
        results[key] = dict(MAE=float(error.mean()), Linf=float(error.max()))
    return results


def compare(cuda, reference, case, stock=None, *, cleanSigma=None, courant=None):
    config = withCourant(configuration(case, cleanSigma), courant)
    seed = case.startswith('seed')
    oblique = case.startswith('alfven')

    def score(snapshot):
        if seed:
            return scoreSeed(snapshot)
        return scoreAlfvenWave(snapshot) if oblique else scorePhantomWave(snapshot, case)

    native, public, refSteps, payloads, agreed, stockSource = _readReference(reference, config, stock)
    candidate, dumps = load(cuda/'trace.npz'), load(cuda/'dumps.npz')
    if 'cleaningDivB' in candidate:
        candidate['cleaningDivergence'] = candidate['cleaningDivB']
    steps, gates = _checkCandidate(candidate, dumps, config)
    controls = json.loads((cuda/'case.json').read_text())
    gates['configuration'] = controls == json.loads(json.dumps(settings(case, config)))
    timing = {name: json.loads((folder/'timing.json').read_text()) for name, folder in
              (('warpSPH', cuda), ('phantom', reference))}
    if stockSource is not None:
        stockTiming = Path(stockSource)/'timing.json'
        if stockTiming.is_file():
            timing['phantomStock'] = json.loads(stockTiming.read_text())
    candidate['dtCourant'] = config.courantFactor*np.minimum(candidate['dtCourant'], candidate['dtClean'])
    candidate['dtForce'] = config.forceFactor*candidate['dtForce']
    box = public[0]['box']
    lengths = dict(zip(POSITIONS, box[1]-box[0], strict=True))
    sameParticles = candidate['x'].shape[1] == native['x'].shape[1]
    rowCount = min(len(candidate['time']), len(native['time']))
    sameRows = len(candidate['time']) == len(native['time'])
    budget = _budgets(candidate, config.gamma, steps)
    referenceBudget = _budgets(native, config.gamma, refSteps)
    gates.update(referenceDumps=agreed, sameParticles=sameParticles, sameStepCount=sameRows,
                 sameOutputIndices=bool(np.array_equal(steps, refSteps)),
                 complete=bool(timing['warpSPH']['completed'] and len(steps) == len(refSteps)
                               and steps[0] == 0 and steps[-1] == len(candidate['time'])-1
                               and abs(candidate['time'][-1]-config.endTime) < CLOCK_LIMIT),
                 positivity=bool(min(budget['positivity'].values()) > 0.
                                 and min(referenceBudget['positivity'].values()) > 0.))
    clocks = {key: _metric(candidate[key][:rowCount], native[key][:rowCount]) for key in ('time', 'dtCourant', 'dtForce')}
    # Trace dt is the *next* step. The last row's proposal is never accepted.
    if rowCount > 1:
        clocks['dt'] = _metric(candidate['dt'][:rowCount-1], native['dt'][:rowCount-1])
    gates['acceptedClocks'] = sameRows and rowCount > 1 and max(clocks[k]['peak'] for k in ('time', 'dt')) < CLOCK_LIMIT
    forceDivergence = tuple(key for key in FORCE_DIVERGENCE if key in native and key in candidate)
    gates['forceDivergenceAvailable'] = forceDivergence == FORCE_DIVERGENCE
    scoredFields = (*FIELDS, *forceDivergence)
    rowFields = (*scoredFields, 'divB', *CLOCK)

    def compareRows(start, end):
        return {key: _metric(candidate[key][start:end], native[key][start:end],
                             lengths.get(key), offset=start)
                for key in rowFields if sameParticles or key in CLOCK}

    startup = compareRows(0, 1)
    first = compareRows(1, 2) if rowCount > 1 else {}
    trajectory = compareRows(0, rowCount)
    stateGate = sameParticles and sameRows and max(trajectory[k]['scaled'] for k in FIELDS) < FIELD_LIMIT
    gates['statesAndRates'] = (stateGate and gates['forceDivergenceAvailable']
                               and max(trajectory[k]['scaled'] for k in scoredFields) < FIELD_LIMIT)
    densityDivergence = dict(
        naiveStatesAndRates=stateGate and trajectory['divB']['scaled'] < FIELD_LIMIT if sameParticles else False,
        reproductionVerified=False,
        detail='Phantom computes density-loop divB from intermediate mixed cell smoothing lengths. '
               'Warp reports its force-loop difference operator in divB. The two force operators are scored independently.',
    )
    forceActive = ((candidate['dtForce'][:rowCount-1] <= candidate['dtCourant'][:rowCount-1])
                   | (native['dtForce'][:rowCount-1] <= native['dtCourant'][:rowCount-1]))
    outputs = []
    for index, (step, refStep, release) in enumerate(zip(steps, refSteps, public)):
        row = _publicRow(candidate, step, release)
        report = dict(index=index, step=int(step), referenceStep=int(refStep),
                      warpSPH=score(row), phantomCached=score(release),
                      phantomEvolved=score(_snapshot(native, refStep, box, config.gamma)))
        if oblique:
            report['warpSPHEvolved'] = score(_snapshot(candidate, step, box, config.gamma))
        if sameParticles:
            report.update(comparePhantomWave(row, release))
        if not release['small']:
            predicted = _predictMagnetic(candidate, step)
            report['warpSPHPredicted'] = score(dict(row, **predicted))
            report['phantomEvolvedVsCached'] = _magneticErrors(
                {key: native[key][refStep] for key in MAGNETIC}, release['B'])
            if sameParticles:
                report['warpSPHPredictedVsPhantomCached'] = _magneticErrors(predicted, release['B'])
        outputs.append(report)
    endpoint = {}
    if seed:
        from seed_metrics import seedMetrics
        # Absolute agreement alone can hide errors on a weak prescribed mode.
        gates['seedFields'] = bool(sameRows and sameParticles and max(
            trajectory[key]['peak'] for key in ('Bx', 'phi')) < SEED_LIMIT)
        physical = dict(seed=dict(sigma=cleanSigma, referenceDecay=seedDecay(cleanSigma),
                                  courant=config.courantFactor, absoluteLimit=SEED_LIMIT,
                                  warpSPH=seedMetrics(candidate, cleanSigma),
                                  phantom=seedMetrics(native, cleanSigma)))
    elif oblique:
        endpoint['archive2015'] = archivedAlfvenNorms(case)
        expectedSamples = (1., config.endTime)
        for target in expectedSamples:
            if not outputs:
                break
            row = min(outputs, key=lambda output: abs(output['warpSPHEvolved']['time']-target))
            if abs(row['warpSPHEvolved']['time']-target) < CLOCK_LIMIT:
                b2 = {name: row[name]['analytic']['B2']
                      for name in ('warpSPHEvolved', 'phantomEvolved', 'phantomCached', 'warpSPHPredicted')
                      if name in row and 'B2' in row[name]['analytic']}
                difference = abs(b2['warpSPHEvolved']['L1']-b2['phantomEvolved']['L1'])
                endpoint[str(target)] = dict(B2=b2, evolvedMAEAbsoluteDifference=difference)
        endpoint['missingSamples'] = [target for target in expectedSamples if str(target) not in endpoint]
        gates['alfvenB2MAE'] = (gates['complete'] and not endpoint['missingSamples'] and all(
            endpoint[str(target)]['evolvedMAEAbsoluteDifference'] < BY_MAE_LIMIT for target in expectedSamples))
        propagation = dict(warpSPH=waveDirection(candidate), phantom=waveDirection(native))
        gates['alfvenPropagationSamples'] = all(
            direction['phaseSpeedAlongE1'] is not None for direction in propagation.values())
        physical = dict(endpointB2=endpoint, propagation=propagation)
    else:
        endpoint = {}
        if case in ARCHIVED_BY:
            endpoint['archived2016'] = dict(zip(('L1', 'L2', 'Linf'), ARCHIVED_BY[case], strict=True))
        if gates['complete']:
            final = outputs[-1]
            for name in ('warpSPH', 'phantomEvolved', 'phantomCached'):
                if 'historicalBy' in final[name]:
                    endpoint[name] = final[name]['historicalBy']
            if 'historicalBy' in final['warpSPHPredicted']:
                endpoint['warpSPHPredicted'] = final['warpSPHPredicted']['historicalBy']
        if all(name in endpoint for name in ('warpSPH', 'phantomEvolved', 'phantomCached')):
            differences = {key: abs(endpoint['warpSPH']['L1']-endpoint[key]['L1'])
                           for key in ('phantomEvolved', 'phantomCached')}
            endpoint['maeAbsoluteDifferences'] = differences
            endpoint['phantomCacheVsEvolvedLinf'] = float(np.max(abs(public[-1]['B'][:, 1]-native['By'][-1])))
        else:
            differences = {}
        gates['endpointByMAE'] = bool(differences and max(differences.values()) < BY_MAE_LIMIT)
        physical = dict(endpointBy=endpoint)
    limits = dict(fields=FIELD_LIMIT, clock=CLOCK_LIMIT)
    if seed:
        limits['seedFields'] = SEED_LIMIT
    else:
        limits['byMAE'] = BY_MAE_LIMIT
    return dict(case=case, gates=gates, limits=limits,
                startup=startup, firstStep=first, trajectory=trajectory, clocks=clocks,
                forceLimitDiagnostics=_forceLimits(candidate, native, config.forceFactor) if sameRows else None,
                comparedRows=rowCount, rates=list(RATES), densityDivergence=densityDivergence,
                forceBoundBelowCourantRows=int(forceActive.sum()),
                nextProposedDt=dict(warpSPH=float(candidate['dt'][-1]), phantom=float(native['dt'][-1])),
                outputIndices=dict(warpSPH=steps.tolist(), phantom=refSteps.tolist()), outputs=outputs,
                phantomPayloadSHA256=payloads, phantomStockSource=stockSource, **physical,
                warpSPH=budget, phantom=referenceBudget, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--stock', type=Path, help='Directory with the uninstrumented Phantom public dumps')
    parser.add_argument('--case', choices=VOLUME, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cleanSigma', type=float, help='For seed cases omit for off, 0 for waves, 1 for damping')
    parser.add_argument('--courant', type=float, choices=(.3, .15))
    args = parser.parse_args()
    try:
        result = compare(args.cuda, args.reference, args.case, args.stock,
                         cleanSigma=args.cleanSigma, courant=args.courant)
    except (OSError, EOFError, ValueError, KeyError, IndexError) as error:
        result = dict(case=args.case, gates={'validEvidence': False}, error=str(error))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for name, passed in result['gates'].items():
        print('PASS' if passed else 'FAIL', name)
    if 'error' in result:
        print(result['error'])
    return 0 if all(result['gates'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
