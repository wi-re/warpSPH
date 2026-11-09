"""Explicit controls for the point-implicit coefficient and RK placement.

De Courcy 2024 Eqs. 41–45 specify the leading BDF coefficient. General-RK
placement is a declared interpretation: source uses destination b weights,
while row modes use sums of a and a common final sum of b. The coefficient-only
controls retain source placement. Literal 3/2 is a diagnostic of the C++ typo;
it does not provide the variable-step/BDF1 coefficient supplied by source-bdf.
"""
import math

POINT_IMPLICIT_POLICIES = (
    'source', 'source-3over2', 'source-bdf', 'row-source', 'row-implicit', 'none')


def point_implicit_factors(tableau,dtau,dt,alpha_t,policy):
    if not all(math.isfinite(x) for x in (dtau,dt,alpha_t)) or dtau<=0 or dt<=0 or alpha_t<0:
        raise ValueError('Invalid point-implicit timestep or BDF coefficient')
    stages=len(tableau.b)
    if policy=='source':
        # Preserve the literal integer division and historical operation order.
        factors=[1/(1+float(tableau.b[s])*dtau/dt) for s in range(stages)]
        return factors,list(factors)
    if policy=='none':return [1.]*stages,[1.]*stages
    if policy=='source-3over2':
        factors=[1/(1+float(tableau.b[s])*dtau*1.5/dt) for s in range(stages)]
        return factors,list(factors)
    if policy=='source-bdf':
        factors=[1/(1+float(tableau.b[s])*dtau*alpha_t) for s in range(stages)]
        return factors,list(factors)
    if policy not in ('row-source','row-implicit'):
        raise ValueError('Unknown point-implicit treatment')
    leading=1/dt if policy=='row-source' else alpha_t
    rows=[sum(float(tableau.a[s,l]) for l in range(s)) for s in range(stages)]
    intermediate=[1/(1+weight*dtau*leading) for weight in rows]
    final=1/(1+sum(float(b) for b in tableau.b)*dtau*leading)
    return intermediate,[final]*stages
