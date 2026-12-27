"""Regression checks for the 2D shock tube's mixed boundary geometry."""
from dataclasses import replace

import torch

from test_spmhd_density import _config, _rebuild, _rows, _state
from warpSPH.modules.spmhd.neighbors import SPMHDNeighbors
from warpSPH.sample.spmhd import latticeShape
from warpSPHCore import get_torch_precision


def test_brio2d_release_lattice_dimensions():
    psep = .000705
    width, height = .5 + 6*psep, 24*psep
    assert latticeShape(width, height, psep) == (715, 28)
    assert latticeShape(width, height, psep*8**.5) == (253, 10)


def test_fixed_x_periodic_y_neighborhood():
    c = replace(_config(2), xmin=(0., 0.), xmax=(1., 1.), fixedX=True, imagforce=2)
    positions = torch.tensor([[.01, .04], [.01, .87], [.99, .04], [.99, .87]],
                             dtype=get_torch_precision())
    state, _ = _state(positions, .135)
    workspace = SPMHDNeighbors(state, c, maxSupport=.31, neighborsPerParticle=2)
    _rebuild(workspace, state)
    assert workspace.status.numpy().item() == 0
    assert _rows(workspace) == [{1}, {0}, {3}, {2}]


def test_fixed_periodic_image_keeps_input_viscosity():
    from test_spmhd_rates import _config as rateConfig, _pair
    from warpSPH.modules.spmhd.rates import launchRates
    from warpSPH.systems.spmhd import SPMHDUpdate

    c = rateConfig(fixedX=True, imagforce=2)
    state, workspace = _pair('cpu', c)
    state.positions[:, 1] = state.viscosity.new_tensor([-.98, .9])
    state.velocities[0, 1] = -.3
    state.kinds[1] = 1
    current = state.viscosity
    prior = current.new_tensor([.15, .1])

    def gather(ghostViscosity=None):
        rates = SPMHDUpdate.allocate(state)
        rates.drhodt.zero_()
        launchRates(state, c, workspace, rates, ghostViscosity=ghostViscosity)
        return rates.dvdt[0]

    across = gather(prior)
    assert not torch.equal(across, gather())
    state.viscosity = torch.stack((current[0], prior[1]))
    torch.testing.assert_close(across, gather(), rtol=0., atol=0.)
    state.viscosity = current

    state.kinds[1] = 0
    torch.testing.assert_close(gather(prior), gather(), rtol=0., atol=0.)

    state.kinds[1] = 1
    state.positions[:, 1] = current.new_tensor([-.4, -.52])
    torch.testing.assert_close(gather(prior), gather(), rtol=0., atol=0.)
