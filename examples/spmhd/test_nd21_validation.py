"""Regression tests for the release capture and comparison, without a compiler."""
import io
import struct

import numpy as np
import pytest

from nd21_reference import TRACE, inputs, record
from validate_nd21 import CLOCK, FIELDS, TIMES, budget, checkTrace, spatial


def test_record_boundaries_and_input_controls():
    marker = struct.pack('<I', 4)
    assert record(io.BytesIO(marker + b'data' + marker)) == b'data'
    with pytest.raises(ValueError, match='Incomplete'):
        record(io.BytesIO(marker + b'data' + b'xxxx'))
    raw = ' psep =   7.050E-04    ! particle separation\n C_cour =   0.300  ! Courant\n'
    assert inputs(raw, 'mshk1') == raw
    assert inputs(raw, 'coarse') == raw.replace('7.050E-04', '0.00141')
    assert inputs(raw, 'fine') == raw.replace('7.050E-04', '0.0003525')
    assert inputs(raw, 'half-courant') == raw.replace('0.300', '0.15')
    with pytest.raises(ValueError, match='duplicate'):
        inputs(raw + raw, 'coarse')


def fixture():
    time = np.r_[0., TIMES]
    trace = {k: np.ones((len(time), 3)) for k in TRACE}
    trace.update({k: np.ones_like(time) for k in CLOCK})
    trace['x'][:] = [-.5, 0., .5]
    trace['time'] = time
    trace['dt'] = np.r_[np.diff(time), .01]
    steps = np.r_[0, np.arange(2, len(time))]
    dumps = {k: v[steps] for k, v in trace.items()}
    dumps.update(step=steps, p=dumps['rho'] * dumps['u'])
    return trace, dumps


def test_trace_checks_every_step_and_detects_bootstrap_corruption():
    trace, dumps = fixture()
    checkTrace(trace, dumps, 3)
    assert budget(trace)['energyChange'] == 0.
    trace['dt'][1] *= 1.01
    with pytest.raises(ValueError, match='clock'):
        checkTrace(trace, dumps, 3)
    trace, dumps = fixture()
    trace['x'][1, 1] = -.6
    with pytest.raises(ValueError, match='ordering'):
        checkTrace(trace, dumps, 3)
    trace, dumps = fixture()
    dumps['u'][3, 0] = 2.
    with pytest.raises(ValueError, match='disagree'):
        checkTrace(trace, dumps, 3)


def test_spatial_comparison_respects_coordinates_and_reference_range():
    x = np.array([-.5, 0., .5])
    reference = dict.fromkeys(FIELDS, 2*x)
    reference['x'] = x
    candidate = dict(reference, rho=2*x + .02)
    scored = spatial(candidate, reference)
    assert scored['rho']['meanFraction'] == pytest.approx(.01)
    assert scored['rho']['peakFraction'] == pytest.approx(.01)
    assert scored['By']['peak'] == 0.
    shifted = dict(reference, x=x + .01)
    assert spatial(shifted, reference)['vx']['mae'] == pytest.approx(.02)


def test_inflow_deck_changes_only_selected_parameters():
    from nd21_reference import SHOCKS, evolvesRatio
    assert len(SHOCKS['mshk3'].times) == 21
    assert len(SHOCKS['mshk7'].times) == 17
    raw = ' psep = 0.005 ! dx\n imhd = 1 ! magnetic variable\n imagforce = 2 ! stress\n'
    assert inputs(raw, 'mshk7') == raw
    assert inputs(raw, 'mshk7-direct') == raw.replace('imhd = 1', 'imhd = 11')
    assert inputs(raw, 'mshk7-coarse-direct') == inputs(raw, 'mshk7-direct').replace('0.005', '0.01')
    assert inputs(raw, 'mshk3-morris') == raw.replace('imagforce = 2', 'imagforce = 5')
    assert evolvesRatio('mshk7-fine')
    assert not evolvesRatio('mshk7-fine-direct')
    with pytest.raises(ValueError, match='imhd'):
        inputs(' imhd = 11\n', 'mshk7-direct')
    with pytest.raises(ValueError, match='imagforce'):
        inputs(raw * 2, 'mshk3-morris')


def test_material_boundary_work_and_out_of_plane_energy():
    from nd21_reference import RYU, TOTH
    trace, _ = fixture()
    trace.update(vz=np.zeros_like(trace['x']), Bz=np.zeros_like(trace['x']))
    trace['vz'][-1] = 2.
    trace['Bz'][-1] = 3.
    assert budget(trace, RYU)['impulse'] == [0., 0., 6.]
    assert budget(trace, RYU)['energyFinal'] - budget(trace, RYU)['energyInitial'] == 19.5
    assert budget(trace, TOTH)['idealWork'] == pytest.approx(16.8)
    assert budget(trace, TOTH)['idealImpulse'] == pytest.approx([1.52, 0., 0.])


def test_full_wave_fan_and_repeated_riemann_coordinates():
    from validate_nd21 import WIDE_GRID
    reference = dict(x=np.array([-.5, .453, .453, .5]), By=np.array([1., 1., 2., 2.]))
    candidate = dict(x=reference['x'], By=np.ones(4))
    assert spatial(candidate, reference, ('By',))['By']['peak'] == 0.
    assert spatial(candidate, reference, ('By',), WIDE_GRID)['By']['peak'] == 1.


def test_control_comparison_rejects_unqualified_reference(tmp_path):
    from nd21_controls import checkedRiemann
    from nd21_reference import TOTH
    from nd21_riemann import REVISION
    folder = tmp_path / TOTH.name
    folder.mkdir()
    data = {k: np.ones(4) for k in TOTH.fields}
    data.update(case=TOTH.name, x=np.array([-.5, .1, .1, .5]), time=TOTH.end, gamma=TOTH.gamma,
                mu=1., sourceRevision=REVISION, maxJumpResidual=0., maxConservationResidual=0., maxFanResidual=0.)
    np.savez(folder / 'riemann.npz', **data)
    assert checkedRiemann(tmp_path, TOTH)['x'].size == 4
    for k in ('maxJumpResidual', 'maxConservationResidual', 'maxFanResidual'):
        np.savez(folder / 'riemann.npz', **dict(data, **{k: np.nan}))
        with pytest.raises(ValueError, match='Unqualified'):
            checkedRiemann(tmp_path, TOTH)
