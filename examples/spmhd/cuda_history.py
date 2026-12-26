"""Batched validation export. No trajectory or timestep enters from a reference."""
import numpy as np
import torch
import warp as wp

from warpSPH.modules.timestep.spmhd import DECISION_FIELDS
from warpSPH.modules.eos.idealGas import idealGasPressure


def fields(system, config):
    """Flatten views once. Preserve native B/rho and predictor derivatives."""
    s, r = system.state, system.rates
    data = dict(x=s.positions[:, 0], m=s.masses, rho=s.densities, h=s.smoothingLengths,
                u=s.internalEnergies, alpha=s.viscosity, alphaB=s.resistivity, omega=s.omega,
                den=r.dudt, dalpha=r.dalphadt, dalphaB=r.dalphaBdt, drho=r.drhodt, dh=r.dhdt)
    if config.iavlimu:
        data.update(alphaU=s.conductivity, dalphaU=r.dalphaUdt)
    for i, axis in enumerate('xyz'):
        data['v'+axis] = s.velocities[:, i]
        data['B'+axis] = s.field[:, i]
        data['dv'+axis] = r.dvdt[:, i]
        data['db'+axis] = r.dbdt[:, i]
    if config.phantom:
        data.update(z=s.positions[:, 2], alphaTarget=r.viscosityTarget,
                    symmetricDivergence=r.symmetricDivergence)
    if config.dim >= 2:
        data.update(y=s.positions[:, 1], divB=r.divergence)
        for i, axis in enumerate('XYZ'):
            data['gradPsi'+axis] = r.cleaningGradient[:, i]
        if config.cleanSigma is None and not config.phantom:
            data.update(psi=s.cleaning, dpsi=r.dphidt)
        else:
            data.update(phi=s.cleaning, dphi=r.dphidt, cleaningDivB=r.cleaningDivergence,
                        cleaningEnergy=r.cleaningEnergy, cleaningDamping=r.cleaningDamping)
    return data


class History:
    """Keep a bounded block on device and export in one transfer per block."""

    def __init__(self, system, config, block):
        self.config = config
        views = fields(system, config)
        self.names = list(views)
        self.sources = [*views.values(), system.decision.view(-1)]
        n, count = len(system.state.positions), len(views)
        self.sweeps = wp.to_torch(system.workspace.density.work.sweeps) if config.phantom else None
        self.n = n
        self.offset = count*n
        self.slab = system.t.new_empty((block, self.offset+len(DECISION_FIELDS)+int(config.phantom)))
        self.slots = [[*row[:self.offset].view(count, n).unbind(0), row[self.offset:self.offset+len(DECISION_FIELDS)]]
                      for row in self.slab]
        self.starts = [torch.cuda.Event(enable_timing=True) for _ in self.slots]
        self.ends = [torch.cuda.Event(enable_timing=True) for _ in self.slots]

        self.pending = 0

    def _copy(self, slot):
        if self.sweeps is not None:
            self.slab[slot, -1:].copy_(self.sweeps)
        torch._foreach_copy_(self.slots[slot], self.sources)

    def append(self):
        """Snapshot a runner-owned accepted state without advancing the solver."""
        self._copy(self.pending)
        self.pending += 1
        if self.pending == len(self.slots):
            yield from self.flush()

    def flush(self):
        if self.pending:
            count, self.pending = self.pending, 0
            yield from self._rows(self.slab[:count].cpu().numpy())

    def capture(self, graph=None):
        """Isolated transition diagnostic with an externally restored input."""
        if len(self.slots) != 1 or self.pending:
            raise ValueError('Isolated replay requires a single empty slot')
        if graph:
            self.starts[0].record()
            graph.step()
            self.ends[0].record()
        clock, data = next(self.append())
        elapsed = self.starts[0].elapsed_time(self.ends[0]) if graph else 0.
        yield clock, data, elapsed

    def _rows(self, batch):
        for row in batch:
            clock = dict(zip(DECISION_FIELDS, row[self.offset:self.offset+len(DECISION_FIELDS)], strict=True))
            data = dict(zip(self.names, row[:self.offset].reshape(-1, self.n), strict=True))
            data['gradh'] = np.reciprocal(data.pop('omega'))
            if self.config.phantom:
                data['sweeps'] = row[-1]
                data['divV'] = 3. * data['dh']/data['h']
            if self.config.imhd == 1:
                for key in ('Bx', 'By', 'Bz'):
                    data[key+'OverRho'] = data[key]
                    data[key] = data[key]*data['rho']
            if self.config.phantom or self.config.cleanSigma is not None:
                for key in ('cleaningEnergy', 'cleaningDamping'):
                    data[key] = data[key].sum()
                data['dtClean'] = clock['dtClean']
            data.update({k: clock[k] for k in ('time', 'dt', 'dtCourant', 'dtForce', 'dtAV')})
            data['p'] = idealGasPressure(data['rho'], data['u'], self.config.gamma)
            yield clock, data
