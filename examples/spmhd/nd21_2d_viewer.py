"""Publish completed multidimensional SPMHD states through warpSPHRemote's native adapter."""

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


class Viewer:
    """Register once and use the native pause, stop, and capture workflow."""

    def __init__(self, root, config, title, *, kinds=None):
        self.publisher = None
        self.config = config
        self.labels = None
        self.kinds = torch.from_numpy(kinds) if kinds is not None else None
        try:
            from warpsph_remote.publisher import SimulationPublisher, SimulationStopped

            self.publisher = SimulationPublisher(title)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            print(f'[warpSPH] Viewer registration failed ({type(error).__name__}): {error}', flush=True)
            return
        self.stoppedError = SimulationStopped

        domain = SimpleNamespace(min=config.xmin, max=config.xmax, periodic=config.periodic)
        kernel = 'QuinticSpline' if config.ikernel == 3 else 'CubicSpline'
        self.context = SimpleNamespace(
            spec=_ViewerSpec(config.endTime), case=SimpleNamespace(name=config.case),
            scheme='Phantom v1.0' if config.phantom else 'NDSPMHD v2.1', schemeConfig=config, scratch={},
            config=SimpleNamespace(dt=0., domain=domain, kernel=kernel, integrationScheme='Leapfrog'),
        )
        identity = dict(remoteRunID=self.publisher.id, remoteEndpoint=self.publisher.info['endpoint'],
                        pid=os.getpid())
        try:
            (Path(root) / 'registration.json').write_text(json.dumps(identity, indent=2) + '\n')
        except OSError as error:
            print(f'[warpSPH] Viewer registration receipt could not be saved: {error}', flush=True)
        print(f"[warpSPH] Viewer registered {identity['remoteRunID']} at {identity['remoteEndpoint']}", flush=True)

    def step(self, row, step):
        """Use the exact exported row even if later steps are already queued."""
        if self.publisher is None:
            return
        if self.labels is None:
            self.labels = torch.arange(len(row['x']), dtype=torch.int32)
            if self.kinds is None:
                self.kinds = torch.zeros_like(self.labels)
        def columns(*keys):
            return torch.stack([torch.from_numpy(row[k]) for k in keys], dim=1)
        self.context.config.dt = float(row['dt'])
        state = SimpleNamespace(positions=columns(*'xyz'[:self.config.dim]), velocities=columns('vx', 'vy', 'vz'),
            masses=torch.from_numpy(row['m']), densities=torch.from_numpy(row['rho']),
            internalEnergies=torch.from_numpy(row['u']), pressures=torch.from_numpy(row['p']),
            supports=torch.from_numpy(row['h']*self.config.radius), UIDs=self.labels, kinds=self.kinds)
        self.frame = SimpleNamespace(t=float(row['time']), state=state)
        self.lastStep = step
        self.publisher.post_step(self.context, self.frame, step)

    def close(self, ok):
        publisher = self.publisher
        if publisher is None:
            return
        self.publisher = None
        status = 'stopped' if publisher.stopping.is_set() else 'completed' if ok else 'failed'
        message = 'Stopped from the companion.' if status == 'stopped' else ''
        try:
            if self.labels is not None:
                publisher.update(step=self.lastStep, time=self.frame.t, dt=self.context.config.dt,
                                 particles=len(self.labels), dimension=self.config.dim)
                if status == 'completed':
                    publisher.finish(self.context, self.frame, self.lastStep)
        except self.stoppedError:
            status, message = 'stopped', 'Stopped from the companion.'
            raise
        finally:
            publisher.close(status, message)
