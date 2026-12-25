"""Device-resident NDSPMHD v2.1 leapfrog predictor and corrector."""

from dataclasses import replace

import torch
import warp as wp
from warpSPHCore.type_config import scalar_t

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class _Particles:
    x: wp.array2d(dtype=scalar_t)
    v: wp.array2d(dtype=scalar_t)
    b: wp.array2d(dtype=scalar_t)
    m: wp.array(dtype=scalar_t)
    rho: wp.array(dtype=scalar_t)
    h: wp.array(dtype=scalar_t)
    support: wp.array(dtype=scalar_t)
    omega: wp.array(dtype=scalar_t)
    u: wp.array(dtype=scalar_t)
    alpha: wp.array(dtype=scalar_t)
    alphaB: wp.array(dtype=scalar_t)
    phi: wp.array(dtype=scalar_t)


@wp.struct
class _Derivatives:
    dv: wp.array2d(dtype=scalar_t)
    db: wp.array2d(dtype=scalar_t)
    du: wp.array(dtype=scalar_t)
    da: wp.array(dtype=scalar_t)
    daB: wp.array(dtype=scalar_t)
    dphi: wp.array(dtype=scalar_t)
    dh: wp.array(dtype=scalar_t)


@wp.struct
class _Controls:
    dim: wp.int32
    hMode: wp.int32
    boundary: wp.int32
    alphaSwitch: wp.bool
    alphaBSwitch: wp.bool
    cleaning: wp.bool
    radius: scalar_t
    loX: scalar_t
    loY: scalar_t
    hiX: scalar_t
    hiY: scalar_t


@wp.func
def _shift(x: scalar_t, low: scalar_t, high: scalar_t):
    if x > high:
        return low + x - high
    if x < low:
        return high - (low - x)
    return x


@wp.kernel(enable_backward=False)
def _predict(initial: _Particles, stage: _Particles, rates: _Derivatives, previous: _Derivatives,
             timeStep: wp.array(dtype=scalar_t), kind: wp.array(dtype=wp.int32),
             parent: wp.array(dtype=wp.int32), savedVx: wp.array(dtype=scalar_t), controls: _Controls):
    i = wp.tid()
    dt = timeStep[0]
    halfDt = scalar_t(0.5) * dt
    j = i
    fixed = controls.boundary == 2 and kind[i] == 1
    if fixed and parent[i] >= 0:
        j = parent[i]

    for axis in range(controls.dim):
        stage.x[i, axis] = initial.x[i, axis] + dt * initial.v[j, axis] + halfDt * dt * rates.dv[j, axis]
    for axis in range(3):
        previous.dv[i, axis] = rates.dv[i, axis]
        previous.db[i, axis] = rates.db[i, axis]
        stage.v[i, axis] = initial.v[i, axis]
        stage.b[i, axis] = initial.b[i, axis]
        if not fixed:
            stage.v[i, axis] = initial.v[i, axis] + dt * rates.dv[i, axis]
            stage.b[i, axis] = initial.b[i, axis] + dt * rates.db[i, axis]

    stage.m[i] = initial.m[i]
    stage.rho[i] = initial.rho[i]
    stage.omega[i] = initial.omega[i]
    stage.h[i] = initial.h[i]
    stage.u[i] = initial.u[i]
    stage.alpha[i] = initial.alpha[i]
    stage.alphaB[i] = initial.alphaB[i]
    stage.phi[i] = initial.phi[i]
    previous.dh[i] = rates.dh[i]
    previous.du[i] = rates.du[i]
    previous.da[i] = rates.da[i]
    previous.daB[i] = rates.daB[i]
    previous.dphi[i] = rates.dphi[i]

    if not fixed:
        stage.h[i] = initial.h[i] + dt * rates.dh[i]
        stage.u[i] = initial.u[i] + dt * rates.du[i]
        if controls.alphaSwitch:
            stage.alpha[i] = wp.min(initial.alpha[i] + dt * rates.da[i], scalar_t(1.))
        if controls.alphaBSwitch:
            stage.alphaB[i] = wp.min(initial.alphaB[i] + dt * rates.daB[i], scalar_t(1.))
        if controls.cleaning:
            stage.phi[i] = initial.phi[i] + dt * rates.dphi[i]
    stage.support[i] = controls.radius * stage.h[i]

    savedVx[i] = initial.v[i, 0]
    if controls.boundary == 0:
        stage.x[i, 0] = _shift(stage.x[i, 0], controls.loX, controls.hiX)
        stage.x[i, 1] = _shift(stage.x[i, 1], controls.loY, controls.hiY)
    elif controls.boundary == 1:
        x = stage.x[i, 0]
        if x < controls.loX or x > controls.hiX:
            if x < controls.loX:
                stage.x[i, 0] = controls.loX + (controls.loX - x)
            else:
                stage.x[i, 0] = controls.hiX - (x - controls.hiX)
            stage.v[i, 0] = -stage.v[i, 0]
            savedVx[i] = stage.v[i, 0]


@wp.kernel(enable_backward=False)
def _correct(initial: _Particles, stage: _Particles, rates: _Derivatives, previous: _Derivatives,
             timeStep: wp.array(dtype=scalar_t), kind: wp.array(dtype=wp.int32),
             savedVx: wp.array(dtype=scalar_t), controls: _Controls):
    i = wp.tid()
    halfDt = scalar_t(0.5) * timeStep[0]
    for axis in range(controls.dim):
        initial.x[i, axis] = stage.x[i, axis]

    initial.omega[i] = stage.omega[i]
    fixed = controls.boundary == 2 and kind[i] == 1
    if not fixed:
        for axis in range(3):
            v = initial.v[i, axis]
            if axis == 0:
                v = savedVx[i]
            initial.v[i, axis] = v + halfDt * (rates.dv[i, axis] + previous.dv[i, axis])
            initial.b[i, axis] = initial.b[i, axis] + halfDt * (rates.db[i, axis] + previous.db[i, axis])
        initial.rho[i] = stage.rho[i]
        initial.u[i] = initial.u[i] + halfDt * (rates.du[i] + previous.du[i])
        if controls.hMode == 2:
            initial.h[i] = initial.h[i] + halfDt * (rates.dh[i] + previous.dh[i])
        else:
            initial.h[i] = stage.h[i]
        if controls.alphaSwitch:
            initial.alpha[i] = wp.min(initial.alpha[i] + halfDt * (rates.da[i] + previous.da[i]), scalar_t(1.))
        if controls.alphaBSwitch:
            initial.alphaB[i] = wp.min(initial.alphaB[i] + halfDt * (rates.daB[i] + previous.daB[i]), scalar_t(1.))
        if controls.cleaning:
            initial.phi[i] = initial.phi[i] + halfDt * (rates.dphi[i] + previous.dphi[i])
    initial.support[i] = controls.radius * initial.h[i]

    if controls.boundary == 0:
        initial.x[i, 0] = _shift(initial.x[i, 0], controls.loX, controls.hiX)
        initial.x[i, 1] = _shift(initial.x[i, 1], controls.loY, controls.hiY)
    elif controls.boundary == 1:
        x = initial.x[i, 0]
        if x < controls.loX or x > controls.hiX:
            if x < controls.loX:
                initial.x[i, 0] = controls.loX + (controls.loX - x)
            else:
                initial.x[i, 0] = controls.hiX - (x - controls.hiX)
            initial.v[i, 0] = -initial.v[i, 0]
            rates.dv[i, 0] = scalar_t(0.)


@wp.kernel(enable_backward=False)
def _fieldPerDensity(field: wp.array2d(dtype=scalar_t), density: wp.array(dtype=scalar_t)):
    i = wp.tid()
    inverse = scalar_t(1.) / density[i]
    for axis in range(3):
        field[i, axis] = field[i, axis] * inverse


def _warp(tensor):
    return wp.from_torch(tensor, dtype=scalar_t, requires_grad=False)


def _particleView(state):
    data = _Particles()
    (data.x, data.v, data.b, data.m, data.rho, data.h, data.support, data.omega, data.u,
     data.alpha, data.alphaB, data.phi) = map(_warp, (
        state.positions, state.velocities, state.field, state.masses, state.densities,
        state.smoothingLengths, state.supports, state.omega, state.internalEnergies,
        state.viscosity, state.resistivity, state.cleaning))
    return data


def _controlView(config):
    controls = _Controls()
    controls.dim = config.dim
    controls.hMode = config.ihvar
    controls.boundary = 0 if config.dim == 2 else 1 if config.reflecting else 2
    controls.alphaSwitch = bool(config.iavlim)
    controls.alphaBSwitch = bool(config.iavlimB)
    controls.cleaning = config.idivbzero == 2 or config.cleanSigma is not None
    controls.radius = 3. if config.ikernel == 3 else 2.
    controls.loX, controls.hiX = config.xmin[0], config.xmax[0]
    if config.dim == 2:
        controls.loY, controls.hiY = config.xmin[1], config.xmax[1]
    return controls


class SPMHDLeapfrog:
    """Own the fixed predictor and old derivatives for eager and graphed steps."""

    def __init__(self, state, rates, dt, config):
        self.stage = replace(state, **{
            name: torch.empty_like(getattr(state, name))
            for name in ('positions', 'velocities', 'field', 'masses', 'densities', 'smoothingLengths',
                         'supports', 'omega', 'internalEnergies', 'viscosity', 'resistivity', 'cleaning')
        })
        self.initial = _particleView(state)
        self.stageView = _particleView(self.stage)
        self.rates = _Derivatives()
        self.previous = _Derivatives()
        self.owned = []
        for key, tensor in (
                ('dv', rates.dvdt), ('db', rates.dbdt), ('du', rates.dudt), ('da', rates.dalphadt),
                ('daB', rates.dalphaBdt), ('dphi', rates.dphidt), ('dh', rates.dhdt)):
            setattr(self.rates, key, _warp(tensor))
            old = torch.empty_like(tensor)
            self.owned.append(old)
            setattr(self.previous, key, _warp(old))
        self.savedVx = _warp(torch.empty_like(state.densities))
        self.dt = _warp(dt)
        self.kinds = wp.from_torch(state.kinds, dtype=wp.int32)
        self.parents = wp.from_torch(state.fixedParent, dtype=wp.int32)
        self.controls = _controlView(config)
        self.count = len(state.positions)
        self.device = self.dt.device

    def convertNativeField(self):
        wp.launch(_fieldPerDensity, dim=self.count, inputs=[self.initial.b, self.initial.rho], device=self.device)

    def predict(self):
        wp.launch(_predict, dim=self.count, inputs=[self.initial, self.stageView, self.rates, self.previous,
                                                   self.dt, self.kinds, self.parents, self.savedVx, self.controls],
                  device=self.device)

    def correct(self):
        wp.launch(_correct, dim=self.count, inputs=[self.initial, self.stageView, self.rates, self.previous,
                                                   self.dt, self.kinds, self.savedVx, self.controls],
                  device=self.device)
