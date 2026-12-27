# Local constant-pressure balance on the CRK wall branch

On the nominal geometric-volume `closedBox` lattice, the constant
pressure residual can be removed by changing five existing nearest-neighbour
pressure pairs at each end. A fixed physical endpoint load cannot be balanced
by a local conservative change with the frozen apparent-volume choices.
Those conclusions use the existing arithmetic pair pressure and concern
the constant-pressure force, with no change to the case or its evolution.
[Pressure compatibility](crk-pressure-compatibility.md)

## Exact section and local correction

Use the registered initial spacing $\Delta x=1/200$, 168 gas centres, B7
support radius $H=4\Delta x$, and unit cross section. Take the nominal
geometric volumes $V_i=\Delta x$ first and freeze the stencil. The left
endpoint exerts $p_0\alpha_i$ on row $i$, with $\sum_i\alpha_i=1$ and
nonzero weights only on rows 0–3. The right endpoint is its reflection.
Write $K=D^{\rm col}/2$, so the pressure pair force on $i$ from $j$ is
$-(p_i+p_j)K_{ij}$ and $K$ is skew. Near the left end the residual
in units of $p_0$ is

$$
R_i=\alpha_i-2\sum_jK_{ij}.
$$

For a cut immediately after row $k$, skew symmetry cancels every pair
internal to the left rows. The section residual is
$\sum_{i\le k}R_i=\sum_{i\le k}\alpha_i-2\sum_{i\le k<j}K_{ij}$.
Thus the same section identity gives the exact nearest-edge correction

$$
\delta K_{k,k+1}=-\delta K_{k+1,k}
 = \tfrac12\sum_{i\le k}R_i
 = \tfrac12\sum_{i\le k}\alpha_i-\sum_{i\le k<j}K_{ij}.
$$

Its row sum is $\delta K_{i,i+1}-\delta K_{i-1,i}=R_i/2$. The
second form reads the nearby pairs crossing one cut. On this stencil
it requires no global solve, extra edge, or extrapolated support.
Maple 79 shows the original section residual vanishes after the
sixth gas row for the signed RK trace. Maple 83 checks the corrected
row forces and section forces independently. Edges 0→1 through
4→5 change, and deeper edges are untouched. Row 5 lies $5.5\Delta x$
from the wall and has a nonzero residual with zero wall weight.
A correction confined to endpoint-incident rows therefore cannot
balance it, even if the outer rows' endpoint weights are changed.
A nearest-edge construction is a mathematical witness for this
ordered lattice, without requiring that live particle rows be stored
in spatial order.

For a uniform interior support and constant apparent volume
$v_\infty=V_\infty/\Delta x$, the section's bulk coefficient is
$2\sum_{k=1}^3 kK_k=v_\infty$, by affine reproduction of the one-sided
interior derivative. An untouched cut therefore has residual
$1-v_\infty$ independent of the normalized compact distribution.
At the full B7 lattice sum, the matched, gas-only and occupancy-weighted
volume models of Maple 80 give the same
$v_\infty=2097152/2097151$. The exact residual is $-1/2097151$.
This obstruction applies even to the spatially constant matched
apparent volume. Internal pair transfers confined to the end region
cannot alter the section residual. For example, applying the
nearest-edge formula with those volumes would give a nonzero
$\delta K$ on every uniform interior cut. The sampled reference can
balance its interior because its left wall rows supply
$v_\infty p_0$ at prescribed $p_0$. Replacing a physical unit endpoint
coefficient by $v_\infty$ would change the traction, and merely
changing the weights within the face footprint cannot do that.
[CRK wall model](crk-analytic-wall-model.md)

## Endpoint weights and pair signs

The signed RK endpoint weights recover the endpoint position from
the interior coordinates. A nonnegative unit-sum set of weights
cannot recover it since all gas centres are strictly inside.
Constant balance alone needs just the unit sum and the section
condition. Maple 83 checks both the signed weights from Maple 79
and normalization of the same raw B7 weights used for the convex
gas-state diagnostic in the wall model. Using that convex blend as
a force distribution here is a mathematical comparison. The selection
of gas input to the wall Riemann law remains a separate question.

Both distributions keep all five adjusted nearest-edge coefficients
strictly positive. The largest $|\delta K|$ is $0.00432419$ with the
signed RK weights and $0.32881601$ with the raw-kernel weights. The
original pressure stencil already contains
one attractive pair at each end. On the left its oriented coefficient
is $K_{03}\simeq-1.21045135\times10^{-4}$, and nearest-edge
correction leaves it in place. If all pressure pairs must be
repulsive, a zero-divergence cycle establishes feasibility for the
same frozen state. Increase $K_{03}$ by $-2K_{03}$ and decrease
$K_{01}$ and $K_{13}$ by the same positive amount, applying the skew
counterparts. This flips the sign of $K_{03}$ while the other two
remain positive for both tested distributions. The cycle changes
neither row sums nor section loads. It illustrates the freedom in
the rest constraints. There is no implication of affine reproduction,
stability, monotone dynamics or a rule for a moving wall stencil.

## Affine response after balancing rest

In units of the spacing, apply $p_i=Z_i=i+1/2$ with prescribed
left pressure zero. The unit-slope target force is $-1$. For the
direct split, the error is
$1-\sum_j(K_{ij}+\delta K_{ij})(Z_i+Z_j)$. The signed weak
replacement adds $\alpha_i Z_i/2$ because the fitted endpoint
pressure vanishes. These checks precede the optional cycle.
The largest absolute error is 0.54187 for the signed direct split,
0.18321 for the signed weak split and 0.12378 for the nonnegative
direct split. The last distribution does not reproduce the endpoint
position, so it has no matching signed-trace interpretation.
All rows from index 6 into the uniform interior recover the unit
slope. The corresponding right-end calculation follows by reflection
and a pressure shift, which is valid after balancing constants.
These results quantify a spatial defect. They do not model the
incoming gas state or choose the endpoint distribution.

## Work and available operations

The correction is a gas–gas pressure exchange. For accepted stage
weights $b_s$, its pair impulse on $i$ is
$I_{ij}^\delta=-\Delta t\sum_s b_s(p_i^s+p_j^s)\delta K_{ij}^s$.
It has no body force or external wall power. Its total internal work
for the pair is $(\bar v_j-\bar v_i) I_{ij}^\delta$, using the
same accepted velocity average as the other pair work. The
instantaneous predictor and accepted work must both account for any
pressure force correction. The wall reaction and the work of the
prescribed wall retain the physical traction. A static wall supplies
zero external work, and at exactly balanced rest the accepted
velocity average is zero. The symbolic energy check includes
independent bulk, correction and wall impulses. The ledger alone
does not guarantee positive internal energy away from rest.
[Compatible energy in CRKSPH](https://arxiv.org/pdf/1605.00725#page=11) ·
[warpSPH accepted pair work](../src/warpSPH/modules/compSPH/pairWork.py)

Core provides the existing particle search, pointwise CRK gradients
and row reductions. Core's meshless graph projection targets closure
of its own effective faces and has no physical endpoint target.
warpSPH has the shared CRK pair force and compatible work but neither
it nor Core exposes the ordered, wall-targeted correction above.
Spheral reflects planar ghost fields, including RK coefficients,
and accounts for work with its actual pair accelerations. No
wall-targeted local equivalent was found there. warpSPHPlotting
provides existing case output and no force operation. The explicit
cut identity establishes local solvability in the nominal
geometric-volume diagnostic without supplying a production mechanism.
[Spheral reflection](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Boundary/ReflectingBoundary.cc) ·
[Spheral CRK force](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/CRKSPH/CRKSPH.cc)

Maple 83 reuses the weighted fit and volume cases from Maple 80.
From the boundary checkout its reproduction command is
`bash maple/verify_scripts.sh 83_crk_rest_local`.
