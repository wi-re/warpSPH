"""Lossless archival keeps complete checkpoint contents, including low bits."""
from pathlib import Path
import shutil
import subprocess
import torch
import pytest
from scripts.acsph_reference.diagnostic_state import load_checkpoint


def contents():
    return dict(schema='reference-motion-1',clock=dict(nextDt=.000123),
        system=dict(positionsPrev=torch.tensor([[1.,-.0]]),
            positionLow=torch.tensor([[1e-12,-1e-12]])))


def assert_bits(saved, actual):
    assert saved['schema']==actual['schema'] and saved['clock']==actual['clock']
    for name,value in saved['system'].items():
        assert torch.equal(value.view(torch.int32),actual['system'][name].view(torch.int32))


def test_raw_checkpoint_does_not_require_an_archive_program(tmp_path,monkeypatch):
    saved=contents();path=tmp_path/'state.pt';torch.save(saved,path)
    monkeypatch.setattr(shutil,'which',lambda _:None)
    assert_bits(saved,load_checkpoint(path))


@pytest.mark.skipif(shutil.which('zstd') is None,reason='Optional zstd command is not installed')
@pytest.mark.parametrize('logical_path',[False,True])
def test_archive_preserves_history_low_bits_signed_zero_and_clock(tmp_path,logical_path):
    saved=contents();path=tmp_path/'state.pt';torch.save(saved,path)
    archive=Path(str(path)+'.zst')
    subprocess.run([shutil.which('zstd'),'--quiet','-1','--check',str(path),'-o',str(archive)],check=True)
    path.unlink()
    assert_bits(saved,load_checkpoint(path if logical_path else archive))
