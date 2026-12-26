"""Setup-only magnetic controls for the NDSPMHD v2.1 Kelvin–Helmholtz test."""

from warpSPH.configurations.spmhdPresets import (
    CONTACT_BX, CONTACT_PRESSURE, KH_BX, LAYER_INPUT, LAYER_INTERFACE, LAYER_PRESSURE, LAYER_SETUP, layerMetadata,
)


def layerSetup(source, *, contact, bx, unseeded=False):
    """Preserve the release lattice, density assignment and startup density solve."""
    field = '    Bfield(1,i) = 0.5\n'
    initialEnergy = '       uu(i) = przero/((gamma-1.)*dens(i))\n'
    finalEnergy = '       uu(i) = przero/((gamma - 1.)*rho(i))\n'
    if any(source.count(marker) != 1 for marker in (field, initialEnergy, finalEnergy)):
        raise ValueError('Unexpected release Kelvin–Helmholtz setup')
    if not contact and bx == KH_BX and not unseeded:
        return source

    note = 'Modified by warpSPH on 2026-12-26 for a uniform field-strength control.'
    if contact:
        note = 'Modified by warpSPH on 2026-12-26 for a pressure-balanced magnetic contact.'
        inside = f'abs(x(2,i)).lt.{LAYER_INTERFACE}'
        pressure = f'merge({CONTACT_PRESSURE},przero,{inside})'
        source = source.replace(initialEnergy, initialEnergy.replace('przero', pressure))
        source = source.replace(finalEnergy, finalEnergy.replace('przero', pressure))
        source = source.replace(field, f'    vel(:,i) = 0.\n    Bfield(1,i) = merge({CONTACT_BX},{bx},{inside})\n')
    elif bx != KH_BX:
        source = source.replace(field, f'    Bfield(1,i) = {bx}\n')
    if unseeded:
        seed = (
            '       if (abs(x(2,i)-0.25).lt.0.025) then\n'
            '          vel(2,i) = 0.025*sin(-2.*pi*(x(1,i)+0.5)*6.)\n'
            '       elseif (abs(x(2,i)+0.25).lt.0.025) then\n'
            '          vel(2,i) = 0.025*sin(2.*pi*(x(1,i)+0.5)*6.)\n'
            '       endif\n'
        )
        if source.count(seed) != 1:
            raise ValueError('Unexpected release transverse seed')
        source = source.replace(seed, '')
        note = 'Modified by warpSPH on 2026-12-26 for a Kelvin–Helmholtz control without a transverse seed.'
    return f'! {note}\n' + source
