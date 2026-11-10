# Native inverse simulations: practical checkpoint, 10 November 2026

This follow-up uses the actual CompSPH RHS and package RK2, not a substitute
particle model. The completed native port and original evidence remain sealed.
The reference is the [diffSPH paper](https://arxiv.org/html/2507.21684v1) and its
local inverse-simulation demo; these are new native experiments, not a claim to
reproduce every published setting or result.

## Supported experiments

A periodic mirrored 1D Sod problem uses B7, prescribed acoustic step
`dt=.12*(2/N)/2`, NoScheme supports, real native CSR rebuilding/reuse, and
expanded pair storage for both derivatives and controls. Initial specific
internal energy stays fixed when gamma varies. Topology, limiter/contact/floor
selection and the timestep policy are discrete; continuous positions, mass,
geometry and EOS dependencies remain live. All experiments differentiate the
finite explicit trajectory, not a converged-root solve.

At N=1600 the separate synthetic recovery tasks give:

| Task | Steps / optimizer updates | Initial loss | Best loss | Held-out loss at 2x horizon |
|---|---:|---:|---:|---:|
| Gamma, CPU FP32 | 50 /70 | .131609 | 3.03736e-6 |4.25965e-6 |
| Gamma, CUDA FP32 |400 /70 | .247631 |4.31325e-8 |7.96099e-8 |
| Positive mass basis, CUDA FP32 |50 /40 |5.04130e-5 |2.86727e-6 |3.08986e-6 |
| Tracked-position basis, CUDA FP32 |50 /60 |.00485614 |2.89645e-6 |4.63224e-7 |

Gamma starts at1.95 and recovers1.66659093 in the 400-step task (truth5/3).
The mass/position tasks use16 fixed smooth basis coefficients, with truth
[.3,-.2,.1,.15,0,...]. Positive masses are renormalized to the same total mass;
initial displacements are bounded by.15dx without crossings. Coefficient error
falls from.40648 to.04084 for mass and.01118 for tracked position. These are
separate identifiable tests, not joint unconstrained per-particle recovery.
Velocity/density-only position observations did not identify the initial
positions reliably; that failed attempt is retained, not counted as success.
The successful position task explicitly includes terminal particle tracking.

At exact rest, compression-only viscosity has a kink. Its selected derivative
is the declared compression-side slope, twice the symmetric difference. A
focused native force regression proves this without pressure subtraction.
Smooth ordinary-regime FP64 trajectory checks converge independently (N1600,
H16 CPU relative errors1.26e-6 positions/1.38e-7 masses/1.92e-7 gamma).
No viscosity convention or tolerance was changed to match a central kink average.

## Necessary implementation repairs

Core2054c77 accepts forward dual geometry at native radius/Verlet boundaries,
then strips tangents locally for discrete membership/control snapshots.
`no_grad()` alone does not disable forward AD. Live continuous input geometry
still reaches the SPH operators. A maintained regression covers build, reuse,
filtering, alias identity and downstream density tangents in FP32/FP64.

Rigid-body transforms now stack live tensor scalars instead of constructing a
new `torch.tensor` from their values. Prescribed pose integration assigns new
tensors rather than mutating saved history or leaf inputs. Independent world
coordinate equations, weighted products and differences pass for scalar and
one-element orientation in both precisions on CPU/CUDA. Each old implementation
fails its isolated regression control. Ten-step primal transform sequences are
bitwise identical to the old code for both shapes/precisions. The body object
still receives its updated fields; saved tensor fields retain their old values.

The trajectory/contact regression and Core Verlet suite pass distinct source
import-free and launch-free gates on CPU/CUDA FP32/FP64 (2+6 tests per selection).
Pose regressions add4 tests per device under each source gate. Fresh normal
installation without Warp passes12 tests per device/precision selection. All
970 frontend and526 Core tracked package files match installed bytes. The new
repairs are Python-only: verified existing native libraries were reused; no
new compiled arithmetic or fresh C++ build is claimed. Failed install attempts
missing build-tool overlays/ninja are retained beside the successful r4 install.

## Practical cost

Warmed medians of two timed repeats after one warmup, one Torch/BLAS CPU thread,
FP32, identical CPU-rounded initial tensors. Wall times exclude media and viewer
registration. These are actual search + trajectory + products; fixed step counts
at different N cover different physical durations, not resolution convergence.

| Device | N | Steps | Primal (s) | Grad forward (s) | Backward (s) | JVP (s) |
|---|---:|---:|---:|---:|---:|---:|
| CPU |1600 |64 |.323 |.368 |3.113 |2.064 |
| CPU |6400 |64 |1.032 |1.106 |12.339 |7.280 |
| CUDA |1600 |64 |.165 |.215 |.234 |.496 |
| CUDA |6400 |64 |.168 |.218 |.242 |.502 |
| CUDA |12800 |64 |.166 |.222 |.254 |.505 |

The 16-step ladder has the same trend. Peak additional Torch allocation for the
12800/64 VJP is428106240 bytes; CPU process peak RSS is a separate cumulative
metric, not an equivalent allocation measurement. No checkpointing is used.
FP32 weighted-product relative differences stay below2.4e-5 across this ladder;
independent FP64 checks carry the derivative accuracy claim. No tolerances were
widened. A peer CUDA process (~5GB, low observed utilization) remained present;
these are occupied-device measurements, not an idle-device hardware certificate.
CUDA time stays flat over this range, indicating substantial launch overhead.
This result does not generalize to IISPH or to every boundary owner.

## Dam-break checkpoint

The actual deltaSPH/mDBC path now supports a live sampled rigid obstacle pose
without resampling. The study holds the fluid IC fixed and translates a sampled
radius.12 circle resting on the floor; it uses the public integrator and default
wall/pressure/diffusion models. At400 fluid particles and200 steps, the placement
VJP matches a fine FP64 central difference to1.36e-8 relative error; the weighted
placement/motion VJP/JVP dot check agrees to1.34e-15. Coarser perturbations crossed
branches; their failed comparisons and branch traces are retained.

The 900-fluid-particle,800-step recorded control reaches t=.269237 with no mass
loss or obstacle penetration in that run. Its mechanical/viscous/density-diffusion
energy budget does not close: defect -.057413 against initial energy.613125.
This is materially larger than the viscous production.009286. Timestep,
resolution, no-obstacle controls and a bounded optimization of the declared
viscous functional are active. This checkpoint does not qualify a physical
maximum-dissipation obstacle or a moving-body actuator-work objective.

Progress, current sources and exact pending actions are in the paired plan and
fresh-session handoff. Retained research/evidence receipt will be added at the
next closeout; no merge or push.
