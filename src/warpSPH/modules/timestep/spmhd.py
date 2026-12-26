"""Device reductions, release output clock, and accepted-step observations for SPMHD."""

import torch
import warp as wp
from warpSPHCore.type_config import scalar_t

from ..spmhd.neighbors import warpView
from ..eos._warp_ideal_gas import idealGasPressure

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


DECISION_FIELDS = (
    'time', 'dt', 'lastDt', 'step', 'outputIndex', 'outputDue', 'finished',
    'dtCourant', 'dtForce', 'dtAV', 'dtClean',
    'minDensity', 'minPressure', 'minEnergy', 'minH', 'maxSpeed',
    'invalid', 'densityStatus', 'neighborStatus', 'running',
)

_BLOCK = 128


@wp.struct
class _Clock:
    t: wp.array(dtype=scalar_t)
    dt: wp.array(dtype=scalar_t)
    lastDt: wp.array(dtype=scalar_t)
    step: wp.array(dtype=wp.int32)
    outputIndex: wp.array(dtype=wp.int32)
    outputDue: wp.array(dtype=wp.int32)
    finished: wp.array(dtype=wp.int32)
    running: wp.array(dtype=wp.int32)


@wp.struct
class _Observation:
    rho: wp.array(dtype=scalar_t)
    h: wp.array(dtype=scalar_t)
    u: wp.array(dtype=scalar_t)
    m: wp.array(dtype=scalar_t)
    alpha: wp.array(dtype=scalar_t)
    alphaB: wp.array(dtype=scalar_t)
    omega: wp.array(dtype=scalar_t)
    phi: wp.array(dtype=scalar_t)
    positions: wp.array2d(dtype=scalar_t)
    velocity: wp.array2d(dtype=scalar_t)
    field: wp.array2d(dtype=scalar_t)
    acceleration: wp.array2d(dtype=scalar_t)
    induction: wp.array2d(dtype=scalar_t)
    heating: wp.array(dtype=scalar_t)
    continuity: wp.array(dtype=scalar_t)


@wp.kernel(enable_backward=False)
def _limitBlocks(dtCourant: wp.array(dtype=scalar_t), dtForce: wp.array(dtype=scalar_t),
                 dtAV: wp.array(dtype=scalar_t), dtClean: wp.array(dtype=scalar_t), count: wp.int32,
                 blocks: wp.array2d(dtype=scalar_t), checkVelocity: wp.bool,
                 corrected: wp.array2d(dtype=scalar_t), predicted: wp.array2d(dtype=scalar_t)):
    block, lane = wp.tid()
    i = block * wp.block_dim() + lane
    big = scalar_t(wp.inf)
    a, b, c, d = big, big, big, big
    bad = scalar_t(0.)
    if i < count:
        a = scalar_t(dtCourant[i])
        b = scalar_t(dtForce[i])
        c = scalar_t(dtAV[i])
        d = scalar_t(dtClean[i])
        if not wp.isfinite(a) or not wp.isfinite(b) or not wp.isfinite(c) or not wp.isfinite(d):
            bad = scalar_t(1.)
    if checkVelocity:
        error, speed = scalar_t(0.), scalar_t(0.)
        if i < count:
            for axis in range(3):
                v = corrected[i, axis]
                delta = v - predicted[i, axis]
                error += delta * delta
                speed += v * v
        maximum = wp.tile_max(wp.tile(error, preserve_type=True))[0]
        total = wp.tile_sum(wp.tile(speed, preserve_type=True))[0]
        if lane == 0:
            blocks[block, 5] = maximum
            blocks[block, 6] = total
    minimumA = wp.tile_min(wp.tile(a, preserve_type=True))[0]
    minimumB = wp.tile_min(wp.tile(b, preserve_type=True))[0]
    minimumC = wp.tile_min(wp.tile(c, preserve_type=True))[0]
    minimumD = wp.tile_min(wp.tile(d, preserve_type=True))[0]
    anyBad = wp.tile_max(wp.tile(bad, preserve_type=True))[0]
    if lane == 0:
        blocks[block, 0] = minimumA
        blocks[block, 1] = minimumB
        blocks[block, 2] = minimumC
        blocks[block, 3] = minimumD
        blocks[block, 4] = anyBad


@wp.kernel(enable_backward=False)
def _advance(blocks: wp.array2d(dtype=scalar_t), count: wp.int32, limits: wp.array(dtype=scalar_t),
             clock: _Clock, acceptedTime: wp.array(dtype=scalar_t), advance: wp.bool, endTime: scalar_t, interval: scalar_t, maxSteps: wp.int32,
             courantFactor: scalar_t, forceFactor: scalar_t, useCleaning: wp.bool,
             phantom: wp.bool, particles: wp.int32, eps: scalar_t):
    for column in range(4):
        value = scalar_t(wp.inf)
        for block in range(count):
            value = wp.min(value, blocks[block, column])
        limits[column] = value
    bad = scalar_t(0.)
    for block in range(count):
        bad = wp.max(bad, blocks[block, 4])
    limits[4] = bad

    bound = wp.min(forceFactor * limits[1], courantFactor * limits[0])
    if useCleaning:
        bound = wp.min(bound, courantFactor * limits[3])
    if phantom and not advance:
        clock.dt[0] = wp.min(bound, interval)
    if advance:
        previous = clock.dt[0]
        priorTime = clock.t[0]
        t = acceptedTime[0]
        step = clock.step[0] + 1
        # The release deliberately takes one zero-dt iteration. A later
        # nonadvancing time is a stalled step even when dt is positive.
        if (phantom or step > 1) and t <= priorTime:
            limits[4] = scalar_t(1.)
        index = clock.outputIndex[0]
        output = scalar_t(index + 1) * interval
        done = t >= endTime or step >= maxSteps
        due = t >= output or done
        if due:
            index = index + 1
        remaining = scalar_t(index + 1) * interval - t
        if phantom:
            # evolve.F90 clips before incrementing its output counter.
            remaining = wp.min(output, endTime) - t + eps
            if remaining <= eps or remaining >= (scalar_t(1.) - scalar_t(1.e-8)) * interval:
                remaining = interval + eps
            # check_velocity_error uses squared change divided by rms speed.
            error, mean = scalar_t(0.), scalar_t(0.)
            for block in range(count):
                error = wp.max(error, blocks[block, 5])
                mean += blocks[block, 6]
            if mean > scalar_t(0.):
                error /= wp.sqrt(mean / scalar_t(particles))
            else:
                error = scalar_t(0.)
            tolerance = scalar_t(1.) / scalar_t(100.)
            if error >= tolerance or not wp.isfinite(error):
                # No extra force iteration is allowed by the matched wave path.
                limits[4] = scalar_t(1.)
            if error > eps:
                ratio = wp.min(scalar_t(1.), previous / bound)
                bound = wp.min(bound, previous * wp.sqrt(tolerance * ratio * ratio / error))
        clock.t[0] = t
        clock.dt[0] = wp.min(bound, remaining)
        clock.lastDt[0] = previous
        clock.step[0] = step
        clock.outputIndex[0] = index
        clock.outputDue[0] = wp.int32(due)
        clock.finished[0] = wp.int32(done)


@wp.kernel(enable_backward=False)
def _observationBlocks(state: _Observation, count: wp.int32, dim: wp.int32,
                       gamma: scalar_t, blocks: wp.array2d(dtype=scalar_t)):
    block, lane = wp.tid()
    i = block * wp.block_dim() + lane
    big = scalar_t(wp.inf)
    rho, h, u, p = big, big, big, big
    speed, bad = scalar_t(0.), scalar_t(0.)
    if i < count:
        rho = scalar_t(state.rho[i])
        h = scalar_t(state.h[i])
        u = scalar_t(state.u[i])
        p = idealGasPressure(rho, u, gamma)
        valid = (wp.isfinite(rho) and wp.isfinite(h) and wp.isfinite(u) and wp.isfinite(p)
                 and wp.isfinite(state.m[i]) and state.m[i] > scalar_t(0.)
                 and wp.isfinite(state.alpha[i]) and wp.isfinite(state.alphaB[i])
                 and wp.isfinite(state.omega[i]) and state.omega[i] > scalar_t(0.)
                 and wp.isfinite(state.phi[i]) and wp.isfinite(state.heating[i])
                 and wp.isfinite(state.continuity[i]))
        for axis in range(dim):
            valid = valid and wp.isfinite(state.positions[i, axis])
        for axis in range(3):
            v = state.velocity[i, axis]
            speed = speed + v * v
            valid = (valid and wp.isfinite(v) and wp.isfinite(state.field[i, axis])
                     and wp.isfinite(state.acceleration[i, axis]) and wp.isfinite(state.induction[i, axis]))
        valid = valid and wp.isfinite(speed)
        if not valid:
            bad = scalar_t(1.)
    minRho = wp.tile_min(wp.tile(rho, preserve_type=True))[0]
    minPressure = wp.tile_min(wp.tile(p, preserve_type=True))[0]
    minEnergy = wp.tile_min(wp.tile(u, preserve_type=True))[0]
    minH = wp.tile_min(wp.tile(h, preserve_type=True))[0]
    maxSpeed2 = wp.tile_max(wp.tile(speed, preserve_type=True))[0]
    anyBad = wp.tile_max(wp.tile(bad, preserve_type=True))[0]
    if lane == 0:
        blocks[block, 0] = minRho
        blocks[block, 1] = minPressure
        blocks[block, 2] = minEnergy
        blocks[block, 3] = minH
        blocks[block, 4] = maxSpeed2
        blocks[block, 5] = anyBad


@wp.kernel(enable_backward=False)
def _describe(blocks: wp.array2d(dtype=scalar_t), count: wp.int32, limits: wp.array(dtype=scalar_t),
              clock: _Clock, densityStatus: wp.array(dtype=wp.int32), neighborStatus: wp.array(dtype=wp.int32),
              decision: wp.array(dtype=scalar_t)):
    bad = limits[4] != scalar_t(0.)
    for column in range(4):
        minimum = scalar_t(wp.inf)
        for block in range(count):
            minimum = wp.min(minimum, blocks[block, column])
        decision[11 + column] = minimum
        bad = bad or not wp.isfinite(minimum) or minimum <= scalar_t(0.)
    maxSpeed2 = scalar_t(0.)
    for block in range(count):
        maxSpeed2 = wp.max(maxSpeed2, blocks[block, 4])
        bad = bad or blocks[block, 5] != scalar_t(0.)
    bad = bad or densityStatus[0] != 0 or neighborStatus[0] != 0
    bad = bad or not wp.isfinite(clock.t[0]) or not wp.isfinite(clock.dt[0])
    bad = bad or (clock.step[0] != 0 and clock.finished[0] == 0 and clock.dt[0] <= scalar_t(0.))
    clock.running[0] = wp.int32(not bad and clock.finished[0] == 0)
    decision[0] = clock.t[0]
    decision[1] = clock.dt[0]
    decision[2] = clock.lastDt[0]
    decision[3] = scalar_t(clock.step[0])
    decision[4] = scalar_t(clock.outputIndex[0])
    decision[5] = scalar_t(clock.outputDue[0])
    decision[6] = scalar_t(clock.finished[0])
    for i in range(4):
        decision[7 + i] = limits[i]
    decision[15] = wp.sqrt(maxSpeed2)
    decision[16] = scalar_t(bad)
    decision[17] = scalar_t(densityStatus[0])
    decision[18] = scalar_t(neighborStatus[0])
    decision[19] = scalar_t(clock.running[0])


def _real(tensor):
    return wp.from_torch(tensor, dtype=scalar_t, requires_grad=False)


class SPMHDTimestep:
    """Fixed storage for one device clock and two deterministic block reductions."""

    def __init__(self, system, config):
        state, rates = system.state, system.rates
        self.clock = _Clock()
        for name in ('t', 'dt', 'lastDt'):
            setattr(self.clock, name, _real(getattr(system, name)))
        for name in ('step', 'outputIndex', 'outputDue', 'finished', 'running'):
            setattr(self.clock, name, wp.from_torch(getattr(system, name), dtype=wp.int32))
        self.velocityDtype = state.velocities.dtype
        self.count = len(state.positions)
        self.blockCount = (self.count + _BLOCK - 1) // _BLOCK
        self.limitBlocks = _real(state.densities.new_empty((self.blockCount, 7 if config.phantom else 5)))
        self.observationBlocks = _real(state.densities.new_empty((self.blockCount, 6)))
        self.limits = _real(state.densities.new_empty(5))
        self.decision = _real(system.decision)
        self.device = self.decision.device
        self.rateArgs = [_real(getattr(rates, field)) for field in ('dtCourant', 'dtForce', 'dtAV', 'dtClean')]
        self.observation = _Observation()
        for name, tensor in (
                ('rho', state.densities), ('h', state.smoothingLengths), ('u', state.internalEnergies),
                ('m', state.masses), ('alpha', state.viscosity), ('alphaB', state.resistivity), ('omega', state.omega),
                ('phi', state.cleaning), ('positions', state.positions), ('velocity', state.velocities),
                ('field', state.field), ('acceleration', rates.dvdt), ('induction', rates.dbdt),
                ('heating', rates.dudt), ('continuity', rates.drhodt)):
            setattr(self.observation, name, _real(tensor))
        self.config = config
        self.clearStatus = wp.from_torch(torch.zeros_like(system.step), dtype=wp.int32)

    def evaluate(self, acceptedTime=None, predictedVelocity=None):
        """Consume the integrator time and clip the next step to the deck schedule."""
        config = self.config
        advance = acceptedTime is not None
        time = _real(acceptedTime.reshape(1)) if advance else self.clock.t
        check = advance and config.phantom
        velocity = self.observation.velocity
        prediction = _real(predictedVelocity) if check else velocity
        wp.launch_tiled(_limitBlocks, dim=self.blockCount, block_dim=_BLOCK,
                        inputs=[*self.rateArgs, self.count, self.limitBlocks, check, velocity, prediction],
                        device=self.device)
        wp.launch(_advance, dim=1, inputs=[self.limitBlocks, self.blockCount, self.limits, self.clock, time, advance,
                                          config.endTime, config.outputInterval, config.maxSteps,
                                          config.courantFactor, config.forceFactor, config.cleanSigma is not None,
                                          config.phantom, self.count, torch.finfo(self.velocityDtype).eps],
                  device=self.device)

    def observe(self, densityStatus=None, neighborStatus=None):
        density = self.clearStatus if densityStatus is None else warpView(densityStatus, wp.int32)
        neighbors = self.clearStatus if neighborStatus is None else warpView(neighborStatus, wp.int32)
        wp.launch_tiled(_observationBlocks, dim=self.blockCount, block_dim=_BLOCK,
                        inputs=[self.observation, self.count, self.config.dim, self.config.gamma,
                                self.observationBlocks], device=self.device)
        wp.launch(_describe, dim=1, inputs=[self.observationBlocks, self.blockCount, self.limits, self.clock,
                                          density, neighbors, self.decision], device=self.device)
