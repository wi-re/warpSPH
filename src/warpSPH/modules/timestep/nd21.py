"""The active timestep and output schedule from NDSPMHD v2.1."""
import math


def timestepLimit(rates, config):
    """The force and pair Courant bounds in the shipped Brio–Wu configuration."""
    # The drag and physical-viscosity bounds are inactive. The computed AV
    # diagnostic and leapfrog error estimate do not constrain stepND_leapfrog.
    dt = min(config.forceFactor * float(rates.dtForce), config.courantFactor * float(rates.dtCourant))
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f'Invalid NDSPMHD timestep {dt}')
    return dt


def nextTimestep(rates, config, time, step, outputIndex):
    """Select the next step after evaluating the current output conditions."""
    outputTime = (outputIndex + 1) * config.outputInterval
    finished = time >= config.endTime or step >= config.maxSteps
    outputDue = time >= outputTime or finished
    if outputDue:
        outputIndex += 1
        outputTime = (outputIndex + 1) * config.outputInterval
    # evolve clips to the next output time, including after the final dump.
    dt = min(timestepLimit(rates, config), outputTime - time)
    return dt, outputIndex, outputDue, finished
