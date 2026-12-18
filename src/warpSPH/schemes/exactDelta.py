"""The exact-delta integrator contract, in one place.

The ACSPH dual-time step and the legacy MFM/MFV compatibility adapter own
their whole time step and hand the integrator the per-step increment as a rate,
``(x^{n+1} - x^n) / dt``. Normal MFM/MFV runs use the package-owned
ConservedLagrangian driver. For the compatibility contract, the outer driver
must evaluate the right-hand side once and apply the full increment with unit
weight. A multi-stage driver evaluates and blends separate complete advances.
An exact-delta step therefore

* resolves its outer driver during setup (`resolveExactDeltaIntegrator`, so the banner reports what actually runs), and
* refuses anything else itself at step entry (`requireExactDeltaIntegrator`).

`forwardEuler` and `explicitEuler` are the two integrators that evaluate the right-hand side once and apply it with a unit weight.
"""

from warpSPHIntegrators.schemes import IntegrationSchemeType

__all__ = ['EXACT_DELTA_INTEGRATORS', 'EXACT_DELTA_INTEGRATOR_NAMES', 'pinExactDeltaIntegrator',
           'resolveExactDeltaIntegrator', 'requireExactDeltaIntegrator']

#: the integrators that evaluate the step exactly once per time step
EXACT_DELTA_INTEGRATORS = frozenset({IntegrationSchemeType.forwardEuler, IntegrationSchemeType.explicitEuler})
EXACT_DELTA_INTEGRATOR_NAMES = tuple(sorted(i.name for i in EXACT_DELTA_INTEGRATORS))


def pinExactDeltaIntegrator(requested: str) -> str:
    """Resolve a legacy inherited choice, defaulting to `forwardEuler`."""
    return resolveExactDeltaIntegrator(requested, 'exact-delta', explicit=False)


def resolveExactDeltaIntegrator(requested, schemeName: str, *, explicit: bool) -> str:
    """Resolve a setup-time outer driver, with a default only for inherited settings."""
    name = getattr(requested, 'name', requested)
    if isinstance(name, str):
        choices = {choice.casefold(): choice for choice in EXACT_DELTA_INTEGRATOR_NAMES}
        if name.casefold() in choices:
            return choices[name.casefold()]
    if not explicit:
        return 'forwardEuler'
    raise ValueError(
        f'integrationScheme: {schemeName} owns its full time step and requires a '
        f'single-evaluation integrator that applies the exact increment with unit weight '
        f'({" or ".join(EXACT_DELTA_INTEGRATOR_NAMES)}); got {name!r}.')


def requireExactDeltaIntegrator(config, schemeName: str) -> None:
    """Require the configured outer integrator to apply the exact-delta map."""
    scheme = getattr(config, 'integrationScheme', None)
    if scheme in EXACT_DELTA_INTEGRATORS:
        return
    raise ValueError(
        f'the {schemeName} step owns its full time step and must run under a single-evaluation integrator '
        f'that applies the exact increment with unit weight '
        f'({" / ".join(EXACT_DELTA_INTEGRATOR_NAMES)}); got {scheme!r}. Set config.integrationScheme to '
        f'IntegrationSchemeType.forwardEuler.')
