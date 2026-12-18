import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import probe_squarePatchAreaConservation as probe
from warpSPH.cases.freeSurface.rotatingSquarePatch import rotatingSquarePatchCase
from warpSPH.runner import CaseSpec, prepareContext


@pytest.mark.parametrize('mode', ('surfaceActive', 'surfaceActiveDeltaU'))
def test_detector_disabled_modes_are_rejected(mode, tmp_path):
    export = tmp_path / 'export'
    result = subprocess.run([sys.executable, probe.__file__, '--modes', mode,
                             '--exportRoot', str(export)], capture_output=True, text=True)
    assert result.returncode == 2
    assert f'{mode} disables the required square-patch free-surface detector' in result.stderr
    assert not export.exists()
    with pytest.raises(ValueError, match='free-surface detection is required'):
        probe._case_for_mode(rotatingSquarePatchCase, mode)


@pytest.mark.parametrize(('mode', 'active', 'projection', 'correction', 'scheme'), [
    ('shiftOff', False, 'surfaceNormal', False, 'deltaSPH'),
    ('surfaceZeroed', True, 'surfaceNormal', False, 'deltaSPH'),
    ('surfaceNormal', True, 'surfaceNormal', False, 'deltaSPH'),
    ('deltaU', True, 'surfaceNormal', True, 'deltaSPH'),
    ('surfaceNormalDeltaU', True, 'surfaceNormal', True, 'deltaSPH'),
    ('michel2022', True, 'michel2022', False, 'michel2022'),
])
def test_supported_modes_keep_detection_active(mode, active, projection, correction, scheme):
    original = rotatingSquarePatchCase.configureScheme
    case = probe._case_for_mode(rotatingSquarePatchCase, mode)
    spec = CaseSpec(**case.defaults).merged(device='cpu', scheme=case.scheme, params=case.params)
    config = prepareContext(case, spec).schemeConfig
    assert rotatingSquarePatchCase.configureScheme is original
    assert config.surfaceDetectionConfig.active
    assert (config.shiftProperties.active, config.shiftProperties.projectionScheme.name,
            config.shiftProperties.correctdrhodt, config.shiftProperties.scheme.name) == (
                active, projection, correction, scheme)


def test_default_matrix_uses_monitored_video_and_reports_stopped_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('warpSPHBootstrap.bootstrap', lambda **kwargs: None)
    configured = []

    def run(case, **kwargs):
        configured.append(kwargs)
        return SimpleNamespace(series=lambda key: np.array([]), nSteps=0, diverged=False,
                               stopReason='test stall', wallTime=0.1, ctx=case)

    monkeypatch.setattr('warpSPH.runner.run', run)
    monkeypatch.setattr('warpSPH.runner.resolvedConfiguration', lambda ctx: {'case': ctx.name})
    assert probe.main(['--shapes', 'box', '--exportRoot', str(tmp_path)]) == 1

    assert probe._parse([]).modes == ('shiftOff', 'surfaceNormal', 'surfaceNormalDeltaU', 'michel2022')
    assert len(configured) == 4
    assert len({opts['exportRoot'] for opts in configured}) == 4
    for opts, mode in zip(configured, probe._parse([]).modes, strict=True):
        assert opts['progress'] and opts['plot'] and opts['video']
        assert opts['plotBackend'] == 'vispy'
        assert opts['velocityAlarmPlotInterval'] == 1 and opts['stallProgress'] == 1e-3
        assert opts['params']['freeSurface'] is True
        assert Path(opts['exportRoot']).is_relative_to(tmp_path)
        manifest = json.loads((Path(opts['exportRoot']) / 'resolved.json').read_text())
        assert manifest == {'mode': mode, 'resolved': {'case': 'squarePatch'}}
    output = capsys.readouterr()
    assert 'wall(s)' in output.out and 'ms/step' in output.out
    assert output.err.count('stopped: test stall') == 4
