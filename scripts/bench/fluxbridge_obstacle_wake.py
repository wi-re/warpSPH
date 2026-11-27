"""Time the registered wake wall stages and its dense Michel characteristic."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import warp as wp

from warpSPH.cases.boundaries.cylinderWake import cylinderWakeCase
from warpSPH.modules.analyticBoundary._obstacle_characteristic import obstacle_characteristic
from warpSPH.runner import run
from warpSPH.runner.caseSpec import CaseSpec

from chain_resources import resources


def measure(device, precision, shape):
    torch.set_num_threads(1)
    case = cylinderWakeCase
    spec = CaseSpec(scheme=case.scheme, params=case.params | {'shape': shape}).merged(**case.defaults).merged(
        nSteps=1, device=device, precision=precision, plot=False, store=False,
        video=False, show=False, quiet=True, progress=False)
    run_result = run(case, spec)
    state = run_result.state.state
    scheme = run_result.ctx.schemeConfig
    wall = scheme._fluxbridgeWall
    assert state.positions.dtype == getattr(torch, precision) and wall.precision == precision
    assert wall.batch.pairs.capacity == wall.batch.work_storage.capacity == 0
    output = torch.zeros_like(state.supports)
    sign = torch.ones_like(output)
    positions = (state.positions, state.positions.clone())

    def synchronize():
        if state.positions.is_cuda:
            wp.synchronize_device(wall.device)
            torch.cuda.synchronize(state.positions.device)

    rows = []

    def record(label, action, count, queries, repeats):
        for _ in range(3):
            action()
        synchronize()
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(repeats):
                action()
            synchronize()
            samples.append((time.perf_counter() - start) / repeats)
        seconds = statistics.median(samples)
        rows.append(dict(operation=label, queries=queries, interactions=count,
                         us=seconds*1e6, M_interactions_s=count/seconds/1e6))

    def update():
        # Alternate identical resident inputs to trigger a real stage refresh.
        state.positions = positions[0] if state.positions is positions[1] else positions[1]
        wall.update(state)

    def contractions():
        wall.pressure(state.pressures, sign, state.densities)
        wall.viscosity(state, False)
        wall.shift(state, .2, volumeWeighted=True)
        scheme._fluxbridgeObstacleLoad.update(state)

    def characteristic():
        return wall.characteristic(state, fluid=output)

    def complete():
        update()
        contractions()
        characteristic()

    wall.update(state)
    active = int(wall.near_wp.numpy().sum())
    pairs = int(wall.batch.offsets.numpy()[-1])
    for label, action, count in (
        ('update_search_moments_contact', update, pairs), ('moments', wall.batch.launch, pairs),
        ('characteristic', characteristic, active), ('pressure_viscosity_shift_load', contractions, active),
        ('complete_wall', complete, pairs),
    ):
        record(label, action, count, wall.n, 8 if state.positions.is_cuda else 3)
    wall.batch.check()

    # Replicate actual active wall rows. Report this single-kernel throughput
    # separately from the sparse case, where most particles are far from a wall.
    mask = wp.to_torch(wall.near_wp)
    kernel = obstacle_characteristic(precision, shape, False)
    geometry = wall.geometry
    geometry_args = [geometry.centers, geometry.radii] if shape == 'disk' else [geometry.facets]
    sizes = (8192, 65536, 524288, 1048576, 4194304) if state.positions.is_cuda else (8192, 65536)
    for n in sizes:
        indices = torch.arange(n, device=state.positions.device) % active

        def repeated(array):
            return array[mask].index_select(0, indices).contiguous()

        q = repeated(wp.to_torch(wall.q))
        velocity = repeated(state.velocities)
        support = repeated(state.supports)
        values = repeated(wp.to_torch(wall.batch.values))
        near = torch.ones(n, dtype=torch.bool, device=state.positions.device)
        result = torch.zeros_like(support)
        args = [wp.from_torch(q, dtype=wall.k.vec), wp.from_torch(velocity), wp.from_torch(support),
                wp.from_torch(values), wp.from_torch(near), wall.k.real(wall._michel_obstacle[1]),
                *geometry_args, geometry.generation, wall.batch.status, wp.from_torch(result)]

        def launch():
            wp.launch(kernel, n, args, device=wall.device)

        record('dense_characteristic', launch, n, n, 20 if state.positions.is_cuda else 5)
        torch.testing.assert_close(result, repeated(output), rtol=0, atol=0)
        assert torch.isfinite(result).all() and float(result.max()) > 0
    report = dict(device=device, precision=precision, shape=shape, particles=wall.n,
                  live_pairs=pairs, active_particles=active, results=rows)
    if state.positions.is_cuda:
        block, = [block for context, block in kernel.module.execs if context == wall.device.context]
        report['kernel'] = resources(kernel, str(wall.device), block)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('precision', choices=('float32', 'float64'))
    parser.add_argument('shape', choices=('disk', 'square'))
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    body = json.dumps(measure(options.device, options.precision, options.shape), indent=2)
    if options.output:
        options.output.write_text(body + '\n')
    print(body)
