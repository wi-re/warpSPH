# Larger native trajectory adjoint — 10 November 2026

The requested larger case is implemented and has run with 16,384 fluid particles,
8,192 steps and 144 phase controls. Its checkpointed adjoint fits and reproduces
every checkpoint. **Useful long-run gradients remain blocked:** two independent
directional checks fail despite reverse/JVP agreement. The optimizer correctly
stopped at that gate before its first update. This is bounded capacity and
derivative evidence, not a successful long optimization or a convergence claim.

## Physical task and derivative semantics

Optimize the phases of interacting periodic vortices to increase time-averaged
gas entropy production. Each Fourier mode has fixed amplitude proportional to
|k|^-2 and velocity perpendicular to k. Wavevectors are kx=1..8, ky=-8..8, plus
kx=0, ky=1..8. Remove the mass-weighted mean velocity and normalize initial kinetic
energy to .125 per unit mass. The design changes vortex interactions without
adding energy or choosing shorter initial wavelengths. Sampled modal energies
agree within 3.3e-15 FP64 / 2.1e-5 FP32 under phase changes. Periodic translations
produce equivalent continuum designs; no unique-design or global-optimum claim
is made. A future physical optimizer should fix those two translation phases.

The actual public native CompSPH RHS and package RK2 evolve the flow: B7,
NoScheme supports, expanded compatible-energy pairs, gamma=5/3, initial specific
internal energy u0=3.6 (sound speed 2), fixed dt=.04/nx. At nx=128, T=2.56,
about 1.28 initial-RMS box crossings. There are no walls, forcing, cooling or
actuator work. The declared CompSPH viscosity and conductivity coefficients are
unchanged. Their artificial-viscosity scale depends on support; this is not a
fixed physical-viscosity resolution study.

The scalar objective is

`J = mean_n [u0/K0 sum_i m_i {log(u_i^n/u0) - (gamma-1)log(rho_i^n/rho_i^0)}]`.

It is a dimensionless ideal-gas entropy statistic, proportional to thermodynamic
entropy increase, rather than net energy removed. Density is the actual accepted
CompSPH density, copied from its last stage. The objective quadrature and that
stage timing are included in the matched timestep test. A numerical entropy
residual exists even with dissipative terms disabled; no continuum dissipation
certificate is inferred from a single timestep refinement.

Neighbor membership/rebuild, periodic winding, compression and energy-partition
selections retain existing selected-branch conventions. Their discrete choices
have no derivative; continuous positions, density, energy and geometry remain
attached. The timestep is externally prescribed, not differentiated. No clipping,
detachment, tolerance widening or finite-difference optimizer was used.

For `z[n+1]=F[n](z[n])`, the discrete adjoint applies each transpose Jacobian
backwards and adds the objective cotangent. All 144 initial-phase derivatives
then follow from the initial-condition pullback. This is mathematically backprop
through the finite algorithm, with segment replay replacing a full retained tape.
One JVP instead supplies one phase direction. It is not an implicit pressure-root
adjoint. Large closed IISPH pressure systems still require separately qualified
nullspaces/gauges and scalable primal/transpose solvers; the existing small
Dirichlet residual adapter does not establish that capability.

Every accepted continuous Tensor restart field and cloned native CSR reuse
metadata is retained at chunk boundaries. Replay reconnects continuous fields
and rejects any non-bitwise-reproducing Tensor before accepting its VJP. Cache
resets are identical in forward/replay. Checkpoints plus a local reverse tape
consume memory; this is not a constant-memory trajectory claim. The helper is a
research case implementation, not a newly qualified generic Core checkpoint API.
Higher derivatives, whole-trajectory CUDA graphs and automatic timestep AD are
outside this case.

## Qualified bounded checks

| Selection | Result |
|---|---|
| CPU/CUDA, FP32/FP64, 1,024 particles, 24 controls, H64 | Full gradients agree with direct unrolling: exact on CPU, relative 4.7e-15 FP64 / 1.08e-6 FP32 on CUDA. Two weighted products and independent scalar differences pass each selection. |
| Short uninterrupted comparison | Every accepted Tensor field is bitwise equal. Objective grouping changes at most 5.59e-9 in FP32. |
| CUDA FP64, 4,096 particles, 144 controls, H512 | Bitwise checkpoint replay; weighted errors below 5.5e-15; best independent scalar differences 4.48e-7 / 2.31e-6 relative. |
| Complete CPU FP64 24-column JVP gradient | 306.363 s versus 23.784 s for one adjoint; gradients agree 7.32e-15 relative. Measured sequential-column cost ratio 12.88. |
| CUDA FP32, 16,384 particles, H8192 | Forward and full adjoint complete, with 129 saved states and all 128 chunk replays bitwise. This qualifies capacity, not long-gradient usability. |

The scalar difference criteria were set before the retained matrix: 1e-3 FP64 /
5e-2 FP32. Small FP64 best errors are 1.55e-6–2.58e-6; FP32 .00389–.04094.
Percent-level FP32 differences are not high-accuracy full-state columns.

## Practical cost and the failed long gradient

All times include the primal and synchronized derivative work; setup and media
are excluded. These are co-run observations with active peers, not idle-device
throughput or time-to-convergence measurements.

| CUDA FP32, N=16,384, H=8,192 | Wall time | Additional peak live Torch allocation |
|---|---:|---:|
| Forward | 39.77 s | 149 MB |
| One directional JVP | 158.34 s | 281 MB |
| Full 144-component checkpoint adjoint | 425.57 s | 9.55 GB |

Allocation peaks are relative to the evaluation baseline, not total GPU process
reservation/VRAM. A sequential 144-column sweep extrapolates to 6.33 hours,
53.6 times the measured adjoint cost; that full large sweep was not run. Batched
JVP cost was not measured.

The saved-gradient auditor exits 1 with the unchanged 5% independent criterion:

| Direction seed | Reverse dot | Signed JVP | Central FD eps .01 | FD .003 | FD .001 |
|---|---:|---:|---:|---:|---:|
| 171 | -4.049799 | -4.049623 | +.003840 | +.012517 | -.016823 |
| 391 | +37.985703 | +37.985691 | +.008047 | +.025101 | +.028975 |

Weighted reverse/JVP errors are 4.33e-5 and 3.01e-7, but independent errors remain
about 100%. The finite differences are themselves unresolved; they are not true
derivative oracles. They establish that these long FP32 products do not predict
resolved finite phase perturbations. The queue stops before creating an optimizer
run. Its orchestrator returns normally after the nonzero child exit; that is not
a passing scientific check. Failure-analysis-r2 records both statuses correctly.

Along seed 171, velocity-tangent RMS grows from .03176 to 2,144.78, a factor
67,536; position-tangent RMS reaches 534.29 in a unit box. Actual velocities stay
order one. Decreasing the perturbation to 1e-5 increases rounding sensitivity;
already at the initial-condition map, velocity-column error is .298 versus .00316
at eps .001. At step128 those errors are 4.97 and .188. Independent full-trajectory
columns therefore remain unqualified; the stable scalar forward alone cannot
certify them.

Common FP32-rounded accepted states at steps 1024/4096/8192 were evaluated in
FP32 and FP64, with matching rounded scalar coefficients. Both random and
normalized propagated directions have independent local one-step checks. Best
relative errors range .00192–.03527 FP32; FP64 random directions reach
2.04e-5–5.98e-5 and propagated directions 1.38e-9–3.70e-8. Weighted errors are
below 2.76e-6 / 1.09e-14. These are fresh-search one-step maps, not the historical
CSR schedule and not proof of every individual operator differential.

The evidence points toward accumulated conditioning plus rounding/branch
sensitivity. It has not isolated a defective native owner or established physical
chaos. Unchanged CompSPH owners were not reopened or tuned toward the differences.

## Objective and forward controls

The baseline objective is .1811302304, terminal entropy statistic .3042501509,
and remaining kinetic-energy fraction .68121179. Matched initial fields are
bitwise equal across all forward controls.

| Same T=2.56, 16,384 particles | Objective / comparison |
|---|---|
| Half timestep, H16384 | J=.1811090559, change -.01169%; terminal velocity relative L2 difference 6.270%. |
| Viscosity/conductivity terms disabled | J=-.0005377427, magnitude .2969% of baseline; this residual bounds a remaining numerical contribution. |
| Uninterrupted versus segmented | All five stored physical fields at all 184 saved frames are bitwise equal; objective grouping differs by -2.98e-8. |

The value of the aggregate statistic is much more timestep robust than the
terminal velocity field. Its derivative still fails. No physical optimum,
continuum viscosity convergence or successful long optimization follows.

Final r8 videos register with the native viewer; baseline/no-dissipation/half-dt/
uninterrupted runs have 184/184/182/184 fully decoded frames. All nine preserved
study videos decode 1,725 frames. Saved fields are finite, mass exact, and maximum
saved absolute energy drift in the final controls is below 2.41e-8. Guards run at
segment endpoints, not a full certification of every unsaved intermediate state.
Baseline and control frames and the final scientific plots were inspected.

The final r8 recordings correct the copied solver context supplied to viewer
inspection and reproduce prior stored fields bitwise. Native scalar diffusion
records appear as a type summary in that inspector; every executed scalar is
retained explicitly in r8 entry/summary files. Earlier media/configuration remains
preserved, not overwritten. Representative long controls have media; repeated
numerical/timing trials omit individual media under the study protocol.

## Source closure, evidence and next work

Core remains 2054c77 and frontend package sources b7664d42; later frontend commits
are reports/plans only. Boundaries 5ac7bf1, integrators 33df9b94 and Remote531547ed
are unchanged. Research source closure is 8441068 in the separate native-backend
Git repository. Its README gives commands, source versions and exact limits.
All eleven scientific functions are AST-identical in owners r3/r5/r8. Twenty run
source origins and all four reused native libraries are independently hashed.

Existing byte-pinned binaries were reused: no fresh C++ build or new installation
claim. Launch rejection, import rejection and normal installed-without-Warp remain
separate inherited unchanged-owner gates; observing Warp absent in these runs
is not a replacement for them. No maintained package arithmetic/defaults/tests
or tolerances changed. Core's repository layout guard passes; Focus is byte-exact.

Evidence root:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-long-adjoint-20261110`.
Final numeric/plot owner: `analysis-final-r1`; failed audit: `failure-analysis-r2`;
media checks: `media-qa-final-r2`; sources/libraries: `provenance-final-r1`.
The new checkpoint-r1 snapshot lists 204 payload files / 1,229,351,567 bytes,
independently rehashed; manifest SHA-256
`546966126995c94f8d47f9f660437592af4d8d21a32f7b657394f395c0eb7d6d`.
It is a snapshot of listed files, not a new sealed port receipt. Old sealed
archives/finalizers are untouched. All own workers and queues are joined; GPU
work used gpu.lock, peers were left alone. No merge or push occurred.

Next: trace the first amplification and rounding/selection changes on common
states and validated CSR schedules; establish a usable precision/horizon before
optimizing this objective. Preserve the failed long gate. A genuinely large
implicit-pressure benchmark separately needs validated pressure restrictions /
nullspaces and scalable transpose solves. Full ACSPH/dynGPUSPH wrappers and I8's
analytic-boundary products remain outside this qualified scope.

## Literature interpretation

The [chaotic-sensitivity assessment](native_chaotic_sensitivity_2026_11_10.md)
compares these measurements with primary turbulence literature. Its conclusions
do not change this report's failed independent-gradient gate. Ordinary pathwise
AD, statistical response and transient initial-condition design are distinct
questions; no physical chaos or shadowing applicability is newly qualified.
