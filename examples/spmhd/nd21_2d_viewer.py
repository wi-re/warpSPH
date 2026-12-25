"""Publish completed NDSPMHD states through warpSPHRemote's native adapter."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


@dataclass(frozen=True)
class _ViewerSpec:
    tLimit: float
    store: bool = False

    def toDict(self):
        return dict(tLimit=self.tLimit, store=self.store)


class _Particles:
    def __init__(self, state, config, labels, kinds):
        self.state = state
        self.config = config
        self.UIDs, self.kinds = labels, kinds
        self.positions, self.velocities = state.x, state.v
        self.masses, self.densities, self.internalEnergies = state.m, state.rho, state.en

    @property
    def pressures(self):
        return self.state.pressure(self.config)

    @property
    def supports(self):
        return (3. if self.config.ikernel == 3 else 2.) * self.state.h


class Viewer:
    """Register once and use the native pause, stop, and capture workflow."""

    def __init__(self, root, config, title):
        self.publisher = None
        self.config = config
        self.labels = None
        try:
            from warpsph_remote.publisher import SimulationPublisher, SimulationStopped

            self.publisher = SimulationPublisher(title)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            print(f'[warpSPH] Viewer registration failed ({type(error).__name__}): {error}', flush=True)
            return
        self.stoppedError = SimulationStopped

        domain = SimpleNamespace(min=config.xmin, max=config.xmax, periodic=(True, True))
        kernel = 'QuinticSpline' if config.ikernel == 3 else 'CubicSpline'
        self.context = SimpleNamespace(
            spec=_ViewerSpec(config.endTime), case=SimpleNamespace(name=config.case),
            scheme='NDSPMHD v2.1', schemeConfig=config, scratch={},
            config=SimpleNamespace(dt=0., domain=domain, kernel=kernel, integrationScheme='Leapfrog'),
        )
        identity = dict(remoteRunID=self.publisher.id, remoteEndpoint=self.publisher.info['endpoint'],
                        pid=os.getpid())
        try:
            (Path(root) / 'registration.json').write_text(json.dumps(identity, indent=2) + '\n')
        except OSError as error:
            print(f'[warpSPH] Viewer registration receipt could not be saved: {error}', flush=True)
        print(f"[warpSPH] Viewer registered {identity['remoteRunID']} at {identity['remoteEndpoint']}", flush=True)

    def _frame(self, system):
        state = system.state
        if self.labels is None:
            # NDSPMHD keeps row identity through periodic wraps and all steps.
            self.labels = torch.arange(len(state.x), dtype=torch.int64, device=state.x.device)
            self.kinds = torch.zeros_like(self.labels, dtype=torch.int32)
        self.context.config.dt = system.dt
        return SimpleNamespace(t=system.t, state=_Particles(state, self.config, self.labels, self.kinds))

    def step(self, system):
        """Publish a completed boundary, blocking here only when the viewer requests it."""
        if self.publisher is not None:
            self.publisher.post_step(self.context, self._frame(system), system.step)

    def close(self, system, ok):
        publisher = self.publisher
        if publisher is None:
            return
        self.publisher = None
        status = 'stopped' if publisher.stopping.is_set() else 'completed' if ok else 'failed'
        message = 'Stopped from the companion.' if status == 'stopped' else ''
        try:
            publisher.update(step=system.step, time=system.t, dt=system.dt,
                             particles=len(system.state.x), dimension=2)
            if status == 'completed':
                publisher.finish(self.context, self._frame(system), system.step)
        except self.stoppedError:
            status, message = 'stopped', 'Stopped from the companion.'
            raise
        finally:
            publisher.close(status, message)
