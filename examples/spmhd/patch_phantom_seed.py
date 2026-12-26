"""Patch a fresh Phantom v1.0-20180313 tree for seed IC generation.

Build with `make -C SOURCE setup SETUP=alfven SYSTEM=gfortran`, then pass
SOURCE/bin/phantomsetup to run_phantom_reference.py with --seed-setup.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess


def patchSeedSetup(source):
    """Apply the pinned setup-only patch to the release Alfvén setup."""
    setup = source/'src/setup/setup_alfvenwave.f90'
    digest = hashlib.sha256(setup.read_bytes()).hexdigest()
    if digest != '2ac8fc00cb811122a978b1a85a2d533567300e14522b14dac44263f12378068f':
        raise ValueError(f'Expected the unmodified v1.0-20180313 setup module at {setup}')
    patch = Path(__file__).with_name('phantom_seed_setup.patch')
    subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(patch.resolve())],
                   cwd=source, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Fresh Phantom v1.0-20180313 source tree')
    patchSeedSetup(parser.parse_args().source)
