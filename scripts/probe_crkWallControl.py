"""Run registered compressible gas-wall controls with VisPy output.

Use the normal warpSPHRun flags, including --plot --video --plotBackend vispy.
The 1D controls keep the VisPy strip and store interval loads in trajectories.
sodCylinder and its periodic sod2d control record stock diagnostics at every
accepted time in accepted.csv. Both use VisPy for these recordings.
The 2D sedovWalls and bowShock probes take --exportRoot and write contact.csv there, with
initial and accepted-step gas clearance and conservation diagnostics. Load
columns report the integrator-weighted body reaction for meshless schemes
and the latest RHS reaction for midpoint SPH, with wallSum the sum of the polygon
force magnitudes for reflected walls or the signed normal reaction for the
sampled Sedov midpoint when retained pair work is available. For the reflected
bow shock, discGasPower is minus the disc reaction dotted with its prescribed
velocity. The fixed outer walls contribute only to impulse. See
docs/crk-analytic-wall-model.md.
"""

import csv
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from warpSPHRun import _main


def _sampled_sedov_reaction(ctx, system):
    import torch
    from warpSPH.enumTypes import CompressibleSPHScheme, EnergyScheme
    from warpSPH.utils.adjacency import cooRows

    pairs = getattr(system, 'pairWork', None)
    gas = system.state
    if (pairs is None or not isinstance(pairs.work, torch.Tensor) or pairs.adjacency is None
            or pairs.weights != (0.0, 1.0) or not pairs.consistent or gas.wallNormals is None
            or ctx.scheme is not CompressibleSPHScheme.CRKSPH or ctx.schemeConfig.energyScheme is not EnergyScheme.CRK):
        return ()

    # The midpoint has the only nonzero RK weight. CRK gives gas-to-wall
    # pairs unit compatible-work share, so this buffer retains their actual
    # pair accelerations, including viscosity. The wall receives -m_i a_ij.
    i = cooRows(pairs.adjacency).long()
    j = pairs.adjacency.paddedJ.long()
    wall = (i >= 0) & (j >= 0) & (gas.kinds[i] == 0) & (gas.kinds[j] == 1)
    reaction = -gas.masses[i[wall]].double()[:, None] * pairs.work[wall].double()
    normal_load = (reaction * gas.wallNormals[j[wall]].double()).sum()
    return normal_load, *reaction.sum(dim=0)


def _launch_planar(case, args):
    from argparse import ArgumentParser

    import torch
    from warpSPH.cases.compressibleWalls.bowShock import bowShockStates
    from warpSPH.rigidBody import BodyLoadChannel
    from warpSPH.runner import caseMain

    from _runWatch import runWithViewer

    if '--help' in args or '-h' in args:
        return caseMain(case, args)
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--exportRoot', type=Path, required=True)
    options, _ = parser.parse_known_args(args)
    output = options.exportRoot
    output.mkdir(parents=True, exist_ok=True)
    def trajectory(ctx, system):
        data = case.trajectoryData(ctx, system) if case.trajectoryData else {}
        if ctx.scheme.name == 'MFV':
            data = dict(data, gasMass=system.state.masses)
        return data or None

    if case.name == 'sod2d':
        from warpSPH.cases.compressibleWalls.shockCylinder import setupPlot, updatePlot
        case = replace(case, setupPlot=setupPlot, updatePlot=updatePlot)
    if case.name in ('sodCylinder', 'sod2d'):
        with (output / 'accepted.csv').open('w', newline='') as stream:
            records = None

            def record(ctx, system):
                nonlocal records
                data = case.diagnostics(ctx, system)
                if records is None:
                    records = csv.DictWriter(stream, fieldnames=['t', *data])
                    records.writeheader()
                records.writerow(dict(t=ctx.readTime(system), **data))
                return data

            return runWithViewer(replace(case, diagnostics=record, trajectoryData=trajectory), lambda bound: caseMain(bound, args),
                                 output, name=f'Gas {output.name}')
    fields = 't gap n row uid vn h rho p u energy px py minU maxRho wallSum Fx Fy'.split()
    if case.name == 'sedovWalls':
        fields.extend(('predictorGap', 'predictorN', 'predictorUID'))
    else:
        fields.extend(('discFx', 'discFy', 'discGasPower'))
    writer = None
    with ExitStack() as files:
        def observed(ctx, system):
            nonlocal writer
            data = case.diagnostics(ctx, system)
            if ctx.spec.dim != 2:
                return data
            if writer is None:
                writer = csv.writer(files.enter_context((output / 'contact.csv').open('w', newline='', buffering=1)))
                writer.writerow(fields)

            state = system.state
            t = ctx.readTime(system)
            gas = state.kinds == 0
            if case.name == 'sedovWalls':
                coord, axis = state.positions.abs().max(dim=1)
                gap = 1 - coord
                vn = -(state.velocities * state.positions.sign()).gather(1, axis[:, None]).flatten()
            else:
                speed = bowShockStates(ctx)['U']
                centre = state.positions.new_tensor([ctx.param('startX') + speed * t, ctx.param('startY')])
                disc_velocity = state.positions.new_tensor([speed, 0.0])
                if ctx.param('wallRepresentation', 'sampled') == 'reflected':
                    if state.bodyPoses is not None:
                        centre = state.bodyPoses[1, :2]
                    if state.bodyVelocities is not None:
                        disc_velocity = state.bodyVelocities[1, :2]
                relative = state.positions - centre
                distance = relative.norm(dim=1)
                gap = distance - ctx.param('radius')
                vn = ((state.velocities - disc_velocity) * relative).sum(dim=1) / distance
            gap = gap.masked_fill(~gas, torch.inf)
            row = gap.argmin()
            mass = state.masses.double() * gas
            velocity = state.velocities.double()
            energy = mass @ (state.internalEnergies.double() + 0.5 * velocity.square().sum(dim=1))
            px, py = mass @ velocity
            values = [gap[row], (gap < 0).sum(), row, state.UIDs[row], vn[row], state.supports[row],
                      state.densities[row], state.pressures[row], state.internalEnergies[row], energy, px, py,
                      state.internalEnergies.masked_fill(~gas, torch.inf).min(),
                      state.densities.masked_fill(~gas, -torch.inf).max()]
            channel = BodyLoadChannel.pressure
            loads = getattr(system, 'stageLoads', None)
            polygon_forces = loads.elements.get(channel, {}).get('polygons') if loads is not None else None
            meshless_load = loads is not None and ctx.scheme.name in ('MFM', 'MFV')
            if polygon_forces is not None:
                reaction = (polygon_forces[:, :2].norm(dim=1).sum(), *loads.bodies[:, channel, :2].sum(dim=0))
            elif meshless_load:
                # A weighted body resultant does not resolve edge magnitudes.
                reaction = tuple(loads.bodies[:, channel, :2].sum(dim=0))
            elif case.name == 'sedovWalls' and ctx.param('wallRepresentation', 'sampled') == 'sampled':
                reaction = _sampled_sedov_reaction(ctx, system)
            else:
                reaction = ()
            recorded = torch.stack([*values, *reaction]).tolist()
            recorded[1:4] = map(int, recorded[1:4])  # count, storage row and particle UID
            if meshless_load and polygon_forces is None:
                recorded.insert(len(values), '')
            else:
                recorded.extend([''] * (3 - len(reaction)))
            if case.name == 'sedovWalls':
                # This case has a constant dt and dx/dt = v. Reconstruct
                # the next trial from the current endpoint, outside the RHS.
                # The final prediction lies beyond the run and is unused.
                if ctx.spec.integrationScheme != 'rungeKutta2':
                    raise ValueError('Sedov contact predictions require explicit midpoint')
                trial = state.positions + (0.5 * ctx.config.dt) * state.velocities
                trial_gap = (1 - trial.abs().amax(dim=1)).masked_fill(~gas, torch.inf)
                first = trial_gap.argmin()
                recorded.extend([trial_gap[first].item(), int((trial_gap < 0).sum()), int(state.UIDs[first])])
            elif meshless_load or (polygon_forces is not None and 'discs' in loads.elements[channel]):
                # The fixed outer rectangle contributes to net impulse but
                # does no mechanical work. Only the disc translates.
                disc_force = loads.bodies[1, channel, :2].double()
                recorded.extend([*disc_force.tolist(), -(disc_force @ disc_velocity.double()).item()])
            else:
                recorded.extend([''] * 3)
            writer.writerow([t, *recorded])
            return data

        watched = replace(case, diagnostics=observed, trajectoryData=trajectory)
        return runWithViewer(watched, lambda bound: caseMain(bound, args), output, name=f'Gas {output.name}')


def launch(case, args):
    if case.name in ('sedovWalls', 'bowShock', 'sodCylinder', 'sod2d'):
        return _launch_planar(case, args)

    from warpSPH.cases.common.plotting import Field, particlePlot
    from warpSPH.cases.compressible.twoGasSod import plotView
    from warpSPH.runner import caseMain

    density, pressure, velocity = {
        "closedBox": ((0.9, 1.1), (0.9, 1.1), (-0.05, 0.05)),
        "shockReflection": ((0, 6), (0, 15), (-1, 2)),
        "piston": ((0, 3), (0, 4), (-1.5, 1.5)),
        "cylinderCompression": ((0, 3), (0, 4), (-0.1, 0.5)),
    }[case.name]
    setup_strip, update_strip = particlePlot([
        Field("densities", "Density", vMin=density[0], vMax=density[1]),
        Field("pressures", "Pressure", vMin=pressure[0], vMax=pressure[1]),
        Field("velocities", "Velocity", mapping="x", vMin=velocity[0], vMax=velocity[1]),
    ], figsize=(12, 3))

    def setup(ctx, system):
        handle = setup_strip(*plotView(ctx, system))
        if ctx.scratch.get("plotBackend") != "vispy":
            handle.close()
            raise RuntimeError("The control requires the VisPy plotting backend")
        return handle

    def update(ctx, system, handle, step):
        display_ctx, view = plotView(ctx, system)
        update_strip(display_ctx, view, handle, step)

    has_piston = case.name in ("piston", "cylinderCompression")

    def trajectory_data(ctx, system):
        from warpSPH.rigidBody import BodyLoadChannel
        data = case.trajectoryData(ctx, system) if case.trajectoryData else {}
        if getattr(system, "stageLoads", None) is not None:
            key = 'weightedReaction' if ctx.scheme.name in ('MFM', 'MFV') else 'lastStageReaction'
            data = dict(data, gasMass=system.state.masses)
            data[key] = system.stageLoads.bodies[:, BodyLoadChannel.pressure, 0]
            if getattr(system, 'pairWork', None) is not None and system.pairWork.wallAcceleration is not None:
                data['meanWallAcceleration'] = system.pairWork.wallAcceleration[:, 0]
            if has_piston:
                import torch
                import warp as wp
                # Accepted poses, since the last search holds midpoint geometry.
                state = system.state
                offsets = torch.stack([wp.to_torch(b.discretization.points)[0, 0, 0] for b in state.rigidBodies])
                data["facePositions"] = state.bodyPoses[:, 0] + offsets
        elif has_piston:
            import torch
            # The registered sampled layers stay in input order.
            nw = ctx.param("wallLayers")
            half = ctx.spec.L / (2 * ctx.spec.nx)
            state = system.state
            x = state.positions[:, 0]
            data = dict(data, gasMass=state.masses[nw:-nw],
                        facePositions=torch.stack((x[nw - 1] + half, x[-nw] - half)))
        return data or None

    return caseMain(replace(case, setupPlot=setup, updatePlot=update, trajectoryData=trajectory_data), args)


if __name__ == "__main__":
    raise SystemExit(_main(None, run_case=launch))
