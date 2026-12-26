"""Read and score the pinned Phantom v1.0-20180313 wave dumps."""
from pathlib import Path
import struct

import numpy as np

from nd21_reference import record
from warpSPH.sample.spmhd_phantom import (
    BACKGROUND_BY, DENSITY_AMPLITUDE, PRESSURE, WAVE_NUMBER, XMAX, XMIN, phantomWaveMode,
)

_DTYPES = ('<i4', '<i1', '<i2', '<i4', '<i8', '<f8', '<f4', '<f8')
_MAGIC = (60769, 60878., 60878, 1, 690706)
_VECTOR_FIELDS = {'v': ('vx', 'vy', 'vz'), 'B': ('Bx', 'By', 'Bz')}


def readRuntimeOptions(path):
    """Read the uncommented assignments from the original Phantom runtime deck."""
    result = {}
    for row in path.read_text().splitlines():
        line = row.partition('!')[0]
        if '=' in line:
            key, value = line.split('=', 1)
            result[key.strip()] = value.strip()
    return result


def _readRecords(path):
    """Read the one-block little-endian gfortran format used by the wave decks."""
    with Path(path).open('rb') as stream:
        preamble = record(stream)
        tag = record(stream)
        if tag.startswith(b'FT:Phantom (mhd+clean)'):
            dtype = 'd'
        elif tag.startswith(b'ST:Phantom (mhd+clean)'):
            dtype = 'f'
        else:
            raise ValueError(f'Unexpected Phantom file identification in {path}')
        if struct.unpack(f'<i{dtype}iii', preamble) != _MAGIC:
            raise ValueError(f'Unsupported Phantom dump precision or layout in {path}')
        types = (*_DTYPES[:5], f'<{dtype}', *_DTYPES[6:])
        header = {}
        for kind in types:
            count, = struct.unpack('<i', record(stream))
            if count:
                names = record(stream)
                values = np.frombuffer(record(stream), kind)
                if len(names) != 16*count or len(values) != count:
                    raise ValueError(f'Malformed Phantom dump header in {path}')
                for i, value in enumerate(values):
                    name = names[16*i:16*(i+1)].decode().strip()
                    header.setdefault(name, []).append(value.item())
        count, = struct.unpack('<i', record(stream))
        if count != 4 or header.get('nblocks') != [1]:
            raise ValueError(f'Expected one gas block and its MHD data in {path}')
        blocks = [struct.unpack('<q8i', record(stream)) for _ in range(count)]
        size = blocks[0][0]
        if size <= 0 or [block[0] for block in blocks] != [size, 0, 0, size]:
            raise ValueError(f'Unexpected Phantom gas/MHD block sizes in {path}')
        fields = {}
        for length, *counts in blocks:
            for kind, columns in zip(types, counts, strict=True):
                for _ in range(columns):
                    name = record(stream).decode().strip()
                    values = np.frombuffer(record(stream), kind)
                    if values.shape != (length,) or name in fields or not np.isfinite(values).all():
                        raise ValueError(f'Malformed Phantom field {name} in {path}')
                    fields[name] = values
        if stream.read(1):
            raise ValueError(f'Unexpected trailing Phantom data in {path}')
    return header, fields, dtype == 'f'


def readPhantomDump(path):
    """Read full/setup or small snapshots in the original gas particle order.

    The small dumps contain only x, y, z and h, stored in FP32. For both
    formats, rho is recovered from the stored h and the uniform setup mass.
    """
    header, fields, small = _readRecords(path)
    box = np.array([[header[axis+bound][0] for axis in 'xyz'] for bound in ('min', 'max')])
    if tuple(box[0]) != XMIN or tuple(box[1]) != XMAX:
        raise ValueError(f'Unexpected wave box in {path}')
    x = np.column_stack([fields[axis] for axis in 'xyz'])
    h = fields['h'].astype(np.float64)
    hfact = header['hfact'][0]
    storedMass = header['massoftype'][0]
    # Small dumps downcast the mass in their headers. The exact value follows
    # from the prescribed uniform background and the gas count in either dump.
    mass = float(np.prod(box[1]-box[0]))/len(h)
    writtenMass = float(np.float32(mass)) if small else mass
    if storedMass != writtenMass or (h <= 0.).any() or hfact <= 0.:
        raise ValueError(f'Unsupported mass or smoothing length in {path}')
    data = dict(x=x, rho=mass*(hfact/h)**3, h=h, mass=mass,
                time=header['time'][0], gamma=header['gamma'][0], hfact=hfact,
                box=box, small=small)
    if not small:
        data.update({key: np.column_stack([fields[k] for k in group])
                     for key, group in _VECTOR_FIELDS.items()})
        data.update({k: fields[k] for k in ('u', 'psi', 'alpha', 'divB', 'divv')})
    return data


def _positions(snapshot):
    x = snapshot['x']
    if x.ndim == 1:
        return np.column_stack([snapshot[axis] for axis in 'xyz'])
    return x


def _componentFields(snapshot):
    fields = {name: snapshot[name] for name in ('rho', 'u', 'h', 'psi', 'alpha', 'divB')
              if name in snapshot}
    for vector, group in _VECTOR_FIELDS.items():
        if vector in snapshot:
            fields.update(zip(group, snapshot[vector].T, strict=True))
        else:
            fields.update({name: snapshot[name] for name in group if name in snapshot})
    return fields


def _norm(error):
    error = np.abs(np.asarray(error, dtype=np.float64))
    return dict(L1=float(error.mean()), L2=float(np.sqrt(np.mean(error*error))),
                Linf=float(error.max()))


def _historicalBy(x, by, amplitude):
    """SPLASH v2.7 unnormalized norm with the saved abscissa limits."""
    lower, upper = -1.77376, 1.77375
    samples = lower + np.arange(1001)*((upper-lower)/1001)
    curve = BACKGROUND_BY + amplitude*np.cos(2.*np.pi*(samples+.5))
    selected = (x >= samples[0]) & (x <= samples[-1])
    return dict(particles=int(selected.sum()),
                **_norm(by[selected] - np.interp(x[selected], samples, curve)))


def scorePhantomWave(snapshot, case):
    """Unweighted physical field errors, density fit, and one-period SPLASH By norm."""
    speed, dvx, dvy, dby, du = phantomWaveMode(case)
    x = _positions(snapshot)[:, 0].astype(np.float64)
    phase = WAVE_NUMBER*(x-XMIN[0]-speed*snapshot['time'])
    cosine, sine = np.cos(phase), np.sin(phase)
    rho = 1.+DENSITY_AMPLITUDE*cosine
    energy = PRESSURE/(5./3.-1.)+du*cosine
    exact = dict(rho=rho, vx=dvx*cosine, vy=dvy*cosine, vz=0.,
                 Bx=1., By=BACKGROUND_BY+dby*cosine, Bz=0., u=energy,
                 p=(5./3.-1.)*rho*energy)
    fields = _componentFields(snapshot)
    if 'u' in fields:
        fields['p'] = (snapshot.get('gamma', 5./3.)-1.)*fields['rho']*fields['u']
    result = {'time': float(snapshot['time']),
              'analytic': {name: _norm(fields[name]-value) for name, value in exact.items()
                           if name in fields},
              'positivity': {name: float(fields[name].min()) for name in ('rho', 'u', 'p')
                             if name in fields}}
    design = np.column_stack([np.ones(len(phase)), cosine, sine])
    mean, cosCoefficient, sinCoefficient = np.linalg.lstsq(design, fields['rho'], rcond=None)[0]
    result['densityFit'] = dict(mean=float(mean),
                                amplitude=float(np.hypot(cosCoefficient, sinCoefficient)),
                                phaseLagRadians=float(np.arctan2(sinCoefficient, cosCoefficient)))
    if 'divB' in fields:
        fieldMagnitude = np.sqrt(sum(fields[name]**2 for name in _VECTOR_FIELDS['B']))
        result['maxScaledDivB'] = float(np.max(fields['h']*np.abs(fields['divB'])/fieldMagnitude))
    if 'By' in fields and abs(snapshot['time']*speed-1.) < 1.e-12:
        result['historicalBy'] = _historicalBy(x, fields['By'], dby)
    return result


def comparePhantomWave(candidate, reference):
    """Minimum-image position and same-label field differences from a release dump."""
    x, referenceX = _positions(candidate), _positions(reference)
    if x.shape != referenceX.shape:
        raise ValueError(f'Particle counts differ: {x.shape} vs {referenceX.shape}')
    box = np.asarray(reference['box'])
    length = box[1]-box[0]
    delta = x-referenceX
    delta -= length*np.round(delta/length)
    fields, referenceFields = _componentFields(candidate), _componentFields(reference)
    errors = {axis: _norm(delta[:, i]) for i, axis in enumerate('xyz')}
    errors.update({name: _norm(fields[name]-referenceFields[name])
                   for name in referenceFields if name in fields})
    return dict(timeDifference=float(candidate['time']-reference['time']), fields=errors)
