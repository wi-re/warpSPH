from pathlib import Path
from types import SimpleNamespace

import pytest

from warpSPH.io import export
from warpSPH.runner import media, report


def test_flat_output_selects_only_current_numeric_frames(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('WARPSPH_EXPORT_TIMESTAMP', '0')
    monkeypatch.setattr(export, 'configurationToDict', lambda config: {})
    path = Path(export.prepExport('fixture', None, None, 'fixture', lambda cfg: {}, tmp_path))
    images = path / 'images'
    images.mkdir()
    (images / 'frame_00000.png').write_bytes(b'old first frame')
    stale = images / 'frame_01000.png'
    stale.write_bytes(b'older, longer run')
    (images / 'palette.png').write_bytes(b'not a frame')
    (path / 'trajectory').mkdir()
    (path / 'trajectory/finalState.h5').write_bytes(b'old final')
    saved = media._snapshotFrames(str(images))

    with pytest.warns(UserWarning, match='Reusing an occupied flat export directory'):
        assert Path(export.prepExport('fixture', None, None, 'fixture', lambda cfg: {}, tmp_path)) == path
    (images / 'frame_00000.png').write_bytes(b'new first frame')
    (images / 'frame_00010.png').write_bytes(b'new last frame')
    assert stale.read_bytes() == b'older, longer run'
    frames = media._newFrames(str(images), saved)
    assert frames == ['frame_00000.png', 'frame_00010.png']

    commands = []
    monkeypatch.setattr(media.shutil, 'which', lambda command: f'/bin/{command}')

    def encode(argv, *, check, cwd):
        assert check and argv[0] == 'ffmpeg'
        commands.append([p.resolve().name for p in sorted(Path(cwd).glob('f*.png'))])
        (Path(cwd) / 'output.mp4').touch()

    monkeypatch.setattr(media.subprocess, 'run', encode)
    video = media.encodeFrames(str(images), str(path), gif=False, frames=frames)
    assert commands == [frames]
    report._writtenOutput(SimpleNamespace(exportPath=str(path), imagePath=str(images), scratch={
        'renderedFrames': len(frames), 'trajectoryFrames': 0}), SimpleNamespace(videoPath=video))
    output = capsys.readouterr().out
    assert 'trajectory.h5 (0 frames)' in output and '2 frames' in output
    assert 'state file' not in output


@pytest.mark.parametrize('frames', [['palette.png'], ['../frame_00000.png'], ['frame_00000.png']])
def test_explicit_encoder_selection_rejects_wrong_or_missing_inputs(monkeypatch, tmp_path, frames):
    monkeypatch.setattr(media.shutil, 'which', lambda command: f'/bin/{command}')
    with pytest.raises(ValueError, match='distinct frame_.*basenames'):
        media.encodeFrames(str(tmp_path), frames=frames)
