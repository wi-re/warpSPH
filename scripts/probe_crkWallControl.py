"""Run a registered 1D gas control with the existing 1D VisPy strip.

Use the normal warpSPHRun flags, including --plot --video --plotBackend vispy.
Store interval loads through the trajectory hook when present. See docs/crk-analytic-wall-model.md.
"""

from dataclasses import replace

from warpSPHRun import _main


def launch(case, args):
    from warpSPH.cases.common.plotting import Field, particlePlot
    from warpSPH.cases.compressible.twoGasSod import plotView
    from warpSPH.runner import caseMain

    density, pressure, velocity = {
        "closedBox": ((0.9, 1.1), (0.9, 1.1), (-0.05, 0.05)),
        "shockReflection": ((0, 6), (0, 15), (-1, 2)),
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

    def trajectory_data(ctx, system):
        from warpSPH.rigidBody import BodyLoadChannel
        data = case.trajectoryData(ctx, system) if case.trajectoryData else {}
        if getattr(system, "stageLoads", None) is not None:
            data = dict(data, lastStageReaction=system.stageLoads.bodies[:, BodyLoadChannel.pressure, 0],
                        meanWallAcceleration=system.pairWork.wallAcceleration[:, 0],
                        gasMass=system.state.masses)
        return data or None

    return caseMain(replace(case, setupPlot=setup, updatePlot=update, trajectoryData=trajectory_data), args)


if __name__ == "__main__":
    raise SystemExit(_main(None, run_case=launch))
