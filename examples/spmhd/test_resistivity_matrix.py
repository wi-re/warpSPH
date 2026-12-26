"""The control matrix preserves strict scores and the accepted-clock distinction."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from decks import configuration
from nd21_matrix import runMatrix
from nd21_reference import RYU, columns
from replay_cuda import referenceRow
from resistivity_matrix import CASES_TO_RUN, clockDiagnostics


def test_matrix_preserves_failures_and_scores_later_rows(tmp_path):
    assert len(CASES_TO_RUN) == len(set(CASES_TO_RUN)) == 21
    cases = ['jadvect-ar-s1', 'mshk3-ar-fixed']
    args = SimpleNamespace(references=tmp_path/'ref', exportRoot=tmp_path, cases=cases,
                           scoreOnly=True, replayFailures=False)
    for case in cases:
        (tmp_path/case).mkdir()

    def score(case, reference, candidate, args):
        assert reference == args.references/case and candidate == args.exportRoot/case
        return dict(case=case, gates=dict(clocks=case != cases[0]))

    with pytest.raises(SystemExit, match='Strict comparison failed for jadvect-ar-s1'):
        runMatrix(args, score)
    for case in cases:
        result = json.loads((tmp_path/case/'comparison.json').read_text())
        assert result['gates']['clocks'] == (case != cases[0])


def test_clock_diagnostics_do_not_count_terminal_proposals():
    config = configuration('jadvect-ar-s2-half')
    a = dict(time=np.array([0., 0., .1]), dt=np.array([0., .1, .3]),
             dtCourant=np.ones(3), dtForce=np.array([.1, 3., .1]))
    b = dict(a, dt=np.array([0., .1, 1.]))
    result = clockDiagnostics(a, b, config)
    assert result['usedDt'] == result['time'] == 0.
    for name in ('warpSPH', 'ndspmhd'):
        assert result[name]['forceBelowCourant'] == 0
        assert result[name]['minForceToCourant'] == pytest.approx(5.)


def test_ryu_replay_reads_the_direct_field_and_out_of_plane_component():
    keys = columns(RYU)
    raw = np.arange(5+2*len(keys), dtype=float)
    data = referenceRow(raw, 2, RYU)
    assert 'BxOverRho' not in data
    for name in ('Bz', 'alphaB', 'dalphaB'):
        start = 5+2*keys.index(name)
        np.testing.assert_array_equal(data[name], raw[start:start+2])
