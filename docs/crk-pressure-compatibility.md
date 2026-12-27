# Pressure compatibility on the CRKSPH particle graph

This note uses the pressure split and endpoint trace in the
[CRK wall model](crk-analytic-wall-model.md), with the source revisions
pinned there. The registered `closedBox` nominal rest lattice already
provides the diagnostic. A skew pair correction can cancel its
constant-pressure residual near each end. Reproducing affine pressure
with the same arithmetic pair law, endpoint trace and volumes requires
changing a higher moment of the pair coupling across every uniform
interior section. These statements concern the frozen spatial operator.

## Constant and affine conditions

Use the interval $[a,b]$, particle coordinates $x_i$, vector of
ones $\mathbf 1$, and volume vector $\boldsymbol V$. The two rows
of $R$ contain the signed endpoint RK weights. Set
$B=\operatorname{diag}(-1,1)$, $S=R^\mathsf{T}BR$,
and $r=S\mathbf 1$. Then
$R\mathbf 1=(1,1)^\mathsf{T}$ and $Rx=(a,b)^\mathsf{T}$.
In the existing arithmetic pressure pair rule, write
$K=D^{\rm col}/2=-K^\mathsf{T}$, so
$f_i^{\rm bulk}=-\sum_j K_{ij}(p_i+p_j)$.

For a prescribed endpoint pressure $p^*$, the weak flux replacement
adds $-R^\mathsf{T}Bp^*+\tfrac12(Sp-\operatorname{diag}(r)p)$.
Constant-pressure balance first requires $K\mathbf 1=-r/2$.
With this identity the full weak force is
$-Qp-R^\mathsf{T}B(p^*-Rp)$, where $Q=K+S/2$.
Thus the affine test with matching endpoint data requires
$Qx=\boldsymbol V$. The direct split has the same constant condition,
but its affine test with $p^*=Rp$ uses
$K+S-\operatorname{diag}(r)/2$ in place of $Q$.
The two corrections $\delta K$ would therefore have to satisfy

$$
\begin{aligned}
\delta K\mathbf 1 &= d_0=-r/2-K\mathbf 1,\\
\delta K x &=d_1^{\rm weak}=\boldsymbol V-Sx/2-Kx,\\
\text{or}\qquad
\delta K x &=d_1^{\rm direct}=\boldsymbol V-Sx+
                       \operatorname{diag}(r)x/2-Kx .
\end{aligned}
$$

Skew symmetry requires the following on every independently corrected
graph component $C$, using restrictions of the prescribed defects:

$$
\mathbf 1_C^\mathsf{T}d_0=0,\qquad
\mathbf 1_C^\mathsf{T}d_1+x_C^\mathsf{T}d_0=0,\qquad
x_C^\mathsf{T}d_1=0.
$$

On the full interval the weak conditions reduce to
$\sum V_i=b-a$ and $\sum V_i x_i=(b^2-a^2)/2$.
The direct condition replaces the first-moment target by
$(b^2-a^2)-\tfrac12\sum_i r_i x_i^2$. These are obligations on the
actual volumes and trace. Changing endpoint pressure cannot fix a
constant residual outside its incident rows.

For a fixed pair graph the condition is solvability of the two defect
equations on its edges. A pair $i,j$ adds opposite row increments and
adds $x_j\delta K_{ij}$, $-x_i\delta K_{ij}$ to the two first-moment
rows. A graph can impose additional left-null conditions. On the
nominal 1D graph, which contains each consecutive triple as a triangle,
the three displayed conditions are sufficient on the whole graph.
To see this, any left-null pair $(u,v)$ obeys
$u_i-u_j+v_i x_j-v_j x_i=0$ on each edge. Summing around consecutive
triangles forces $v_i$ to be affine in $x_i$ on each triple, and
overlaps force the same affine function throughout. The edge equation
then fixes $u$ up to one constant. There are exactly three left-null
degrees of freedom. For the constant equation alone, the only
condition on each connected component is that its residual sums to
zero. This is a solvability statement about a pressure stencil. It
does not select weights, justify a wider stencil, or qualify its
dissipation.

## Why the affine correction reaches the interior

Use the same 168 gas rows and two endpoints as Maple 79. Shift the
origin to the left end, set $V_i=\Delta x$, $H=4\Delta x$, and
write $z_i=x_i/\Delta x=i+1/2$. The frozen reference uses nominal
initial geometric values. Live apparent volumes and support can differ. Let $K_k$ be the uniform interior entry
for a rightward offset of $k=1,2,3$. The interior reproduction check
gives $\sum kK_k=1/2$. At the cut $x=c=m\Delta x$, the $k$ pairs
crossing it have coordinates
$x_i=c-(j+1/2)\Delta x$, $x_{i+k}=c+(k-j-1/2)\Delta x$, where
$j=0,\ldots,k-1$.
Their products sum to $kc^2-k(2k^2+1)\Delta x^2/12$.
Skew symmetry cancels the contribution internal to the left rows in
$x_L^\mathsf{T}(Kx)_L$. Only these crossing products remain.
The volume first moment left of the cut is $c^2/2$.
The left trace reproduces $x=0$ and has
$x_L^\mathsf{T}(Sx)_L=0$. For $6\le m\le 162$ all cut pairs have
uniform stencils. The third compatibility defect is

$$
\begin{aligned}
x_L^\mathsf{T}d_{1,L}^{\rm weak}
  &= (\Delta x)^2\sum_{k=1}^3\frac{k(2k^2+1)}{12}K_k,\\
x_L^\mathsf{T}d_{1,L}^{\rm direct}
  &= x_L^\mathsf{T}d_{1,L}^{\rm weak}
            -\tfrac12\sum_i R_{{\rm left},i}x_i^2 .
\end{aligned}
$$

Exact Maple gives $0.2322126975\,(\Delta x)^2$ and
$0.6727495003\,(\Delta x)^2$, respectively, with signed left second
moment $-0.8810736056\,(\Delta x)^2$. The first two compatibility
conditions vanish on each cut and the three whole-interval conditions
hold by reflection and the geometric volumes. Maple 82 checks the
defects from assembled rows and against the section expression on all
157 uniform cuts. Its pressure inputs are the existing Maple 79
lattice and kernel definitions. The left-end residual for constants
has zero sum and first-six-row support, so a constant-only correction
can stay on edges within those rows.

An affine correction must have a nonzero
$\sum_{i\in L,j\notin L}x_i x_j\delta K_{ij}$ at each such cut.
It can preserve the weaker section conditions
$\sum_{i\in L,j\notin L}\delta K_{ij}=0$ and
$\sum_{i\in L,j\notin L}(x_i+x_j)\delta K_{ij}=0$,
which leave constant and affine **total traction** through the cut
unchanged. These sums equal the first two compatibility conditions
on the restricted defects because pairs within either side cancel.
The product moment is independent. At a single cut, the
pairs with offsets $\pm\Delta x/2$ and $\pm3\Delta x/2$
have the same coordinate sum and different products. Opposite
coefficient changes on those two crossing pairs illustrate that
freedom. This does not construct a correction satisfying all cuts
simultaneously, but the whole-graph result above gives algebraic
existence on this nominal lattice. The obstruction applies to one
shared pressure-independent $K$ with the arithmetic pair pressure.
Changing the pressure flux, endpoint weights, volumes or graph
changes the discrete model.

### A sign constraint on any compatible correction

Let $K'$ be the corrected skew matrix, oriented from left to right
across a cut. The two preserved section loads imply
$\sum K'_{ij}=1/2$ and $\sum (x_i+x_j)K'_{ij}=c$, where both sums
run over crossing pairs only. Subtracting the product moment from
these identities gives

$$
\sum a_{ij}K'_{ij}=T,\qquad
a_{ij}=\frac{(c-x_i)(x_j-c)}{(\Delta x)^2},\qquad
T=\begin{cases}
0 & \text{weak},\\
\tfrac12\sum_i R_{{\rm left},i}z_i^2 & \text{direct}.
\end{cases}
$$

All $a_{ij}$ are strictly positive. On the nominal graph restricted to nonzero B7 interactions
(offsets one through three), they range from $1/4$ to $9/4$. Let $N_-$ be the sum of the magnitudes
of negative $K'_{ij}$ crossing this cut. The positive entries sum to
$1/2+N_-$. Consequently $T\ge (1/2+N_-)/4-9N_-/4$.
Every uniform cut needs $N_-\ge 1/16$ in the weak form and
$N_-\ge 0.2827684$ in the direct form. These are necessary lower
bounds. No claim of simultaneous attainment is needed.

With positive pressure on both particles, a negative oriented
coefficient makes their pressure force attractive. This does not by
itself prove dynamical instability. It rules out retaining purely
repulsive interior pressure pairs while imposing both identities
under the stated assumptions. Full affine exactness and preservation
of rest are distinct modeling choices.

Run `bash maple/verify_scripts.sh 79_crk_rest_balance 82_crk_pressure_compatibility`
in the boundary checkout to reproduce both the row and section checks.

## Exact weak operator and work

The exact weak relation $Q_{ij}^{\rm ex}=\int_a^b\psi_i\psi'_j\,dx$
has $Q^{\rm ex}+(Q^{\rm ex})^\mathsf{T}=S$,
$Q^{\rm ex}\mathbf 1=0$ and
$(Q^{\rm ex}x)_i=\int_a^b\psi_i\,dx$. Its affine force is the
projected force with this integral volume. Identifying that volume
with the live CRK apparent volume is an extra condition.
The corresponding pair basis products extend over overlapping
supports, which can include pairs beyond the pointwise Core neighbor
graph. On each polynomial kernel chart the corrected RK basis also
contains geometry-dependent rational factors. No current wall moment
request gives these gas–gas volume integrals. Exact or compatible
weak discretization is mathematical context for the defect.
[Hicken, Del Rey Fernández & Zingg, §3](https://arxiv.org/pdf/1505.03125#page=5)

The pressure power identity at the chosen wall remains
$-p^*n\cdot w$. The weak redistribution has pair momentum
$\tfrac12 S_{ij}(p_j-p_i)$ and pair total-energy rate
$\tfrac12 S_{ij}(p_jv_j-p_iv_i)$, both antisymmetric. Its gas
redistribution has zero summed external work. The general accepted-step
condition for any interior redistribution is to account for its actual
pair impulse $I_{ij}=-I_{ji}$ in the compatible heat ledger. For an
unordered pair its total internal-energy increment is
$(\bar v_j-\bar v_i)I_{ij}$, with complementary row shares, where
$\bar v_i=(v_i^n+v_i^{n+1})/2$ uses the accepted step including the
correction. Add the accepted wall power integral and subtract
$\bar v_i$ times that row's wall impulse. This follows from the exact
kinetic-energy difference, and accounts for cross terms between
baseline and corrected impulses. The predictor, accepted work, replay
and physical loads must use the same stage forces and weights.
Global work closure alone gives no local temperature or entropy bound.
[Frontiere, Raskin & Owen, §3.3](https://arxiv.org/pdf/1605.00725#page=11) ·
[warpSPH compatible reduction](../src/warpSPH/modules/compSPH/pairWork.py)

## Available operators

Core's Warp CRK moments, corrections and gradient evaluation provide the
collocated coefficients. warpSPH's `computeCrkSPHPair` and `PairWork`
provide two-sided pair force and accepted-work machinery. The inspected
operators expose no arbitrary CRK pair coefficient or compatible
endpoint target. The nearest Core implementation is the meshless
closure in `mfm/geometry.py` and `mfm/backend.py`. It projects its
own face vectors to zero row sum, with no nonzero endpoint target or
affine moment constraint. It does not supply this pressure discretization.
Core's shared linear operators and Krylov solvers provide algebraic
building blocks. The survey of warpSPH and warpSPHPlotting found no compatible CRK discretization.
For a different meshfree divergence, Trask and colleagues construct
virtual face moments by solving graph Laplacian systems.
[CRK pair force](../src/warpSPH/modules/crk/_warp_accel.py) ·
[Trask, Bochev & Perego, §4.2.3](https://arxiv.org/pdf/1903.04621#page=13)

The boundary repository's `maple/69_pressure_compatibility.mpl`
already provides an exact compatible operator demonstration for the
equal-volume tank rows with a two-centre endpoint trace, and reports
volume and centroid defects for captured tank data. It constructs a
different pair stencil and does not carry over the CRK interior
section moments. Maple 82 establishes the specific obstacle to a
local CRK fix under the current trace and pair law.
