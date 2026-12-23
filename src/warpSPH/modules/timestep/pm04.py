"""Pair Courant limit at accepted states for Paper I, eqs. (59)–(60)."""

from ...systems.pm04 import pm04Adjacency


COURANT = 0.8


def timestepLimit(system, config):
    """Return a scalar tensor. The driver may cap it at the output time."""
    from ..spmhd.pm04 import pm04Pairs

    if system.adjacency is None:
        system.adjacency = pm04Adjacency(system.state, config)
    rates = pm04Pairs(system.state, config, system.adjacency, courantOnly=True)
    return COURANT / rates.maxSignalRate.amax()
