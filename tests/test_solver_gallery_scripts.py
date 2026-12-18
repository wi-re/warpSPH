from pathlib import Path
import subprocess
import sys

import pytest

from scripts import assemble_solver_gallery as assembler
from scripts import record_solver_gallery as recorder


@pytest.mark.parametrize(('name', 'expected'), [
    ('triple', ('triplePoint', 128, 5.0)),
    ('khh', ('kelvinHelmholtz', 256, 4.0)),
    ('sloshing', ('sloshingTank', 200, 7.0)),
    ('random', ('randomFlow', 128, 6.0)),
    ('tgv', ('tgv-wc', 512, 1.0)),
])
def test_gallery_case_resolves(name, expected):
    case, nx, duration = recorder._case_defaults(name)
    assert (case.name, nx, duration) == expected


def test_retired_wake_fails_before_creating_output(tmp_path):
    output = tmp_path / 'recording'
    result = subprocess.run([sys.executable, recorder.__file__, '--case', 'wake',
                             '--output', str(output)], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'historical preset' in result.stderr and 'f3c8bb97' in result.stderr
    assert not output.exists()


def test_bundle_preserves_frozen_helpers(tmp_path):
    snapshot = tmp_path / 'source/tools'
    snapshot.mkdir(parents=True)
    recorder_path = snapshot / 'record_solver_gallery.py'
    recorder_path.write_bytes(b'# original wake recorder\n')

    assembler._freeze_tools(tmp_path, [{'id': 'wake-a'}])

    assert recorder_path.read_bytes() == b'# original wake recorder\n'
    assert (snapshot / 'prepare_solver_gallery.py').is_file()


@pytest.mark.parametrize('with_wake', (False, True))
def test_bundle_uses_current_recorder_only_for_current_campaign(tmp_path, with_wake):
    if with_wake:
        (tmp_path / 'wake-followup-provenance.json').write_text('{}')
    assembler._freeze_tools(tmp_path, [])
    recorder_path = tmp_path / 'source/tools/record_solver_gallery.py'

    if with_wake:
        assert not recorder_path.exists()
    else:
        assert recorder_path.read_bytes() == Path(recorder.__file__).read_bytes()
