"""The exact-delta integrator contract, in one place.

Some direct compatibility steps own their whole time step (the legacy MFM / MFV adapter; the ACSPH dual-time step) and hand the integrator the *exact* per-step
delta ``(x^{n+1} - x^n) / dt``. Normal MFM/MFV runs instead use the package-owned ConservedLagrangian driver. Forward Euler applied to an exact delta is the identity, so the runner reproduces the converged state byte for
byte and no integrator needs to know about the scheme. That only holds for a **single-evaluation** integrator: a multi-stage one (RK2, RK4, ...)
would run the step once per stage and *blend* the results -- a plausible-looking but wrong update. So such a step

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
    """Refuse any integrator that would run the step more than once per time step."""
    scheme = getattr(config, 'integrationScheme', None)
    if scheme in EXACT_DELTA_INTEGRATORS:
        return
    raise ValueError(
        f'the {schemeName} step owns its full time step and must run under a single-evaluation integrator '
        f'that applies the exact increment with unit weight '
        f'({" / ".join(EXACT_DELTA_INTEGRATOR_NAMES)}); got {scheme!r}. Set config.integrationScheme to '
        f'IntegrationSchemeType.forwardEuler.')
