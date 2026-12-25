"""Warp-owned material resource types and reference EOS kernel."""
import torch
import warp as wp
from warpSPHCore import scalar_t
from ._warp_ideal_gas import idealGasPressure, idealGasSoundSpeed

_uniformTables = {}

@wp.struct
class EOSParameters:
    eosType: wp.int32
    gamma: scalar_t


@wp.struct
class MaterialTable:
    entries: wp.array(dtype=EOSParameters)
    count: wp.int32


def uniformMaterialTable(device):
    """Count-zero sentinel with a real array for Warp's struct adjoint walker.

    A null array field is valid for forward-only use, but Warp 1.17's Tape
    visits array fields even when the count-zero branch never reads them.
    """
    key = str(device)
    if key not in _uniformTables:
        table = MaterialTable()
        table.entries = wp.zeros(1, dtype=EOSParameters, device=key)
        table.count = 0
        _uniformTables[key] = table
    return _uniformTables[key]


@wp.kernel
def _evaluate(rho: wp.array(dtype=scalar_t), ids: wp.array(dtype=wp.int32),
              values: wp.array(dtype=scalar_t), table: MaterialTable, source: wp.int32,
              entropy: wp.array(dtype=scalar_t), energy: wp.array(dtype=scalar_t),
              pressure: wp.array(dtype=scalar_t), sound: wp.array(dtype=scalar_t)):
    i = wp.tid()
    m = ids[i]
    a = scalar_t(wp.nan)
    u = scalar_t(wp.nan)
    p = scalar_t(wp.nan)
    c = scalar_t(wp.nan)
    if m >= 0 and m < table.count and rho[i] > scalar_t(0.0):
        g = table.entries[m].gamma
        r = rho[i]
        v = values[i]
        if source == 0:
            u = v
            p = idealGasPressure(r, u, g)
            a = u * (g - scalar_t(1.0)) * wp.pow(r, scalar_t(1.0) - g)
            c = wp.sqrt(u * g * (g - scalar_t(1.0)))
        elif source == 1:
            p = v
            u = p / r / (g - scalar_t(1.0))
            a = p / wp.pow(r, g)
            c = idealGasSoundSpeed(r, p, g)
        elif source == 2:
            a = v
            u = a * wp.pow(r, g - scalar_t(1.0)) / (g - scalar_t(1.0))
            p = a * wp.pow(r, g)
            c = wp.sqrt(g * wp.pow(r, g - scalar_t(1.0)) * a)
        else:
            c = wp.where(v >= scalar_t(0.0), v, scalar_t(wp.nan))
            p = c * c * r / g
            u = p / r / (g - scalar_t(1.0))
            a = p / wp.pow(r, g)
    entropy[i] = a
    energy[i] = u
    pressure[i] = p
    sound[i] = c

