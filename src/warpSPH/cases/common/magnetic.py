"""Standard particle plots and live fields for the SPMHD case families."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from .plotting import Field, ProfileAxis, particlePlot, profilePlot


def _magneticFields(ctx, system):
    return dict(magneticField=system.state.magneticField(ctx.schemeConfig),
                divB=system.rates.divergence,
                cleaning=system.state.cleaning)


def viewerFields(ctx, system):
    """Capture physical B and the retained release divergence and cleaning field."""
    return dict(**_magneticFields(ctx, system), pressures=system.state.pressure(ctx.schemeConfig))


def _signedField(quantity, title, mapping='none'):
    return Field(quantity, title, colorMap='coolwarm', colorMapKind='diverging',
                 scaling='Symmetric', mapping=mapping)


_fields = (
    Field('densities', 'Density'),
    _signedField('magneticField', 'Bx', 'x'),
    _signedField('magneticField', 'By', 'y'),
    _signedField('magneticField', 'Bz', 'z'),
    _signedField('divB', 'div B'),
    _signedField('cleaning', 'Cleaning scalar'),
)
_setup, _update = particlePlot(_fields, figsize=(13, 8), dpi=120, mosaic='ABC\nDEF')
_profileAxes = (
    ProfileAxis('densities', 'Density'),
    ProfileAxis('magneticField', 'Bx', component=0),
    ProfileAxis('magneticField', 'By', component=1),
    ProfileAxis('magneticField', 'Bz', component=2),
    ProfileAxis('divB', 'div B'),
    ProfileAxis('cleaning', 'Cleaning scalar'),
)
_setupProfile, _updateProfile, _ = profilePlot(_profileAxes, shape=(2, 3), vispy=True)


def _plotState(ctx, system):
    s = system.state
    state = SimpleNamespace(positions=s.positions, supports=s.supports, masses=s.masses,
                            densities=s.densities, kinds=s.kinds, **_magneticFields(ctx, system))
    if s.positions.shape[1] > 1 and s.positions.is_cuda:
        # VisPy filters by particle kind for every panel. Transfer the display
        # columns together on the rendering stream before that indexing. Only
        # the small kind codes are cast, never particle IDs or solver storage.
        fields = vars(state)
        packed = torch.cat([v.reshape(-1) for v in fields.values()]).detach().cpu()
        parts = packed.split([v.numel() for v in fields.values()])
        state = SimpleNamespace(**{
            name: part.view_as(v).to(v.dtype)
            for (name, v), part in zip(fields.items(), parts, strict=True)
        })
    return SimpleNamespace(state=state, t=system.t)


def setupPlot(ctx, system):
    frame = _plotState(ctx, system)
    if frame.state.positions.shape[1] == 1:
        return _setupProfile(ctx, frame)
    domain = ctx.config.domain
    if domain.min.is_cuda:
        viewDomain = replace(domain, min=domain.min.cpu(), max=domain.max.cpu(),
                             periodic=domain.periodic.cpu())
        ctx = replace(ctx, config=replace(ctx.config, domain=viewDomain))
    return _setup(ctx, frame)


def updatePlot(ctx, system, plotter, step):
    frame = _plotState(ctx, system)
    if frame.state.positions.shape[1] == 1:
        _updateProfile(ctx, frame, plotter, step)
    else:
        _update(ctx, frame, plotter, step)
