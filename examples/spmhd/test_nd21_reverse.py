"""Checks for the diagnostic handoff across the two independent steppers."""
import numpy as np
import pytest

from nd21_2d_reference import BRIO2D, CLOCKS, LOOP, traceColumns
from nd21_brio2d_edge import perturb
from nd21_reference import instrument
from nd21_reverse import addRestore, checkSchedule, pack, score
from replay_cuda import referenceRow


@pytest.mark.parametrize('deck', [BRIO2D, LOOP])
def test_reverse_reuses_exact_recorder_order(tmp_path, deck):
    src = tmp_path/'evolve.f90'
    src.write_text(' call cpu_time(t_start)\n    time = time + dt\n enddo timestepping\n call cpu_time(t_end)\n')
    instrument(src, deck, planar=True, conductivity=deck == LOOP)
    addRestore(tmp_path)
    text = src.read_text()
    assert text.index('call restore_nd21') < text.index('time = time + dt')
    capture = text.split('write(73) ')[1].split('end subroutine')[0]
    restore = text.split('read(74) ')[1].split('end subroutine')[0]
    assert capture == restore
    assert ('alpha(2,:n)' in capture) == (deck == LOOP)

    n, rows = 3, 4
    history = {k: np.arange(rows, dtype=float) + i for i, k in enumerate(CLOCKS)}
    for i, key in enumerate(traceColumns(deck)):
        history[key] = 100*i + np.arange(rows*n, dtype=float).reshape(rows, n)
    shape = (rows, len(CLOCKS)+n*len(traceColumns(deck)))
    packed = pack(tmp_path/'inputs.bin', deck, history, shape, n)
    for j, record in enumerate(packed):
        for key, value in referenceRow(record, n, deck).items():
            np.testing.assert_array_equal(value, history[key][j])
    result = packed.copy()
    result[0] += 1.  # The initial state comes from the release setup.
    result[2, CLOCKS.index('dtForce')] += .25
    result[3, len(CLOCKS)+n*traceColumns(deck).index('vx')+1] += .5
    peaks = score(result, packed, deck, n)
    assert peaks['clocks']['dtForce']['peak'] == .25
    assert peaks['state']['vx']['particle'] == 1
    assert peaks['state']['vx']['step'] == 3
    assert peaks['rates']['dvx']['peak'] == 0.


def test_reverse_rejects_output_shift():
    with pytest.raises(ValueError, match='indices'):
        checkSchedule([0, 93, 176], np.array([0, 93, 175]))


def test_perturb_after_parent_selection(tmp_path):
    src = tmp_path/'initialiseND_mhd.f90'
    src.write_text(' if (any(ibound.eq.1)) call set_fixedbound\n call primitive2conservative\n')
    perturb(src, keepParents=True)
    text = src.read_text()
    assert text.index('call set_fixedbound') < text.index('write(75) ireal') < text.index('nearest(')
    assert text.index('nearest(') < text.index('call primitive2conservative')
