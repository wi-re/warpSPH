"""Pressure probes observe physical pressure without modifying projection histories."""
from types import SimpleNamespace as S

import pytest
import torch

from warpSPH.cases.freeSurface import dambreak as db
from warpSPH.enumTypes import IncompressibleSPHScheme, WeaklyCompressibleSPHScheme


@pytest.mark.parametrize('scheme,ordering,divergence,expected', [
    (IncompressibleSPHScheme.dfsph, 'df_np_cd', [7., 11.], [9., 16.]),
    (IncompressibleSPHScheme.dfsph, 'np_df_shift', [7., 11.], [7., 11.]),
    (IncompressibleSPHScheme.iisph, 'df_np_cd', None, [2., 5.]),
    (WeaklyCompressibleSPHScheme.deltaSPH, 'df_np_cd', [7., 11.], [2., 5.]),
])
def test_pressure_quantity_keeps_projection_histories(scheme, ordering, divergence, expected):
    density = torch.tensor([2., 5.])
    div = torch.tensor(divergence) if divergence is not None else None
    particles = S(pressures=density, divergencePressures=div)
    ctx = S(scheme=scheme, schemeConfig=S(dfsph=S(ordering=ordering)))
    actual = db._pressureProbeQuantity(ctx, particles)
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=0, atol=0)
    assert particles.pressures is density
    torch.testing.assert_close(density, torch.tensor([2., 5.]), rtol=0, atol=0)
    if div is not None:
        assert particles.divergencePressures is div
        torch.testing.assert_close(div, torch.tensor(divergence), rtol=0, atol=0)


@pytest.mark.parametrize('quantity', [None, torch.tensor([9., 16.])])
def test_mls_observer_uses_supplied_field_on_fresh_and_cached_paths(monkeypatch, quantity):
    particles = S(pressures=torch.tensor([2., 5.]))
    setup = S(probeConfig=object(), supportScale=1.)
    seen = []
    def interpolate(points, **kwargs):
        seen.append(kwargs)
        # A constant, well-conditioned analytic fit, independent of neighbour implementation.
        pressure = kwargs['referenceQuantities'].mean().reshape(1)
        A = torch.eye(3).reshape(1, 3, 3)
        b = torch.zeros(1, 3); b[:, 0] = pressure
        return pressure, None, torch.tensor([8]), A, b, torch.tensor([True])
    monkeypatch.setattr(db, 'interpolateLiuLiu', interpolate)
    cache = object()
    for adjacency in [None, cache]:
        fit = db._mlsPressureDevice(setup, particles, torch.zeros(1, 2), adjacency,
                                     quantity=quantity)
        field = particles.pressures if quantity is None else quantity
        assert seen[-1]['referenceQuantities'] is field
        assert seen[-1]['adjacency'] is adjacency
        assert seen[-1]['syncFree'] == (adjacency is not None)
        torch.testing.assert_close(fit[0], field.mean().reshape(1), rtol=0, atol=0)
