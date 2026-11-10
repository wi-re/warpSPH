# Native inverse validation — fresh-session handoff

Latest bounded closeout: 10 November 2026, I7 obstacle task. Read PLANS.md,
NATIVE_INVERSE_VALIDATION_PLAN.md and docs/native_obstacle_ad_2026_11_10.md.
This supersedes older pending I7 entries. Preserve the user's Focus (ACSPH).

## Workspaces and source closure

Frontend: /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH
Core: /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore
Both codex/native-meshless-solve-ad. Core 2054c77 and frontend package b7664d42
remain unchanged in I6/I7; later frontend commits are documentation only.
Research: /home/lu26029/dev/warpSPHDevelopment/core/research/native-backend,
codex/native-inverse-validation-20261110, closure ac4504343a1f4f057559bf475972528b08e30d6d.
Integrators 33df9b94, boundaries 5ac7bf1, Remote 531547ed unchanged/clean. No boundaries
worktree needed. No merge/push. Preserve unrelated original checkouts/commits.

## I7 qualified scope and limitations

Actual public delta-SPH/mDBC+package symplecticEuler, two fresh RHS, fixed dt,
sampled free-slip circle radius .12 on floor. One horizontal nominal center pose;
fixed rest/ghost stencil, continuous geometry live, selected discrete branches.
No continuum shape, implicit-root, continuous-contact or physical dissipation claim.

FP64 400 fluid/H200: both BFGS modes recover -.32 from -.33 after 11 derivative
evaluations/10 accepted updates, loss~8.45e-21, held-out H300~1.06e-19. Curves agree
to rounding. JVP/reverse loop 238.14 / 597.16 s.
FP32 900/H80: both reach observation goal at 48.49 um pose error, 14 evaluations;
held-out H800 loss .001668, so long prediction is not established.
FP32 900/H800: both stall after 6 evaluations at-.3331902623, loss .003615.
FP32 8100/H1200, t=.1346: warm start from coarse early estimate, both BFGS
modes stall after 5 evaluations at-.3196128011, loss .0005771; pose error worsens.
JVP/reverse loops 496.37 / 924.37 s. JVP GN accepts 1 update then hits representable
pose resolution after worse neighbours; 2 evaluations, 138.72 s, loss .00118477,
strict 1e-12 target NOT met. The 100-iteration cap not reached. Do not claim recovery.
FP32 target is rounded -.3199999928474426; use it for pose/ULP errors.

CPU/CUDA 32 / 64 weighted products and 17-field checkpoint parity pass in selected
cases. Direct replay preserves all continuous fields, body poses and immutable
Verlet metadata; independent clones prevent alias recompute errors. Native JVP
streams under no_grad without reverse history. CUDA graph support here is absent;
unchanged owner changed-pose/operator graph evidence remains separate.
Independent smaller FP64 differences pass. 900/H800 scalar loss differences pass,
but full-column best 9.45e-6 (two-point)/1.065e-5 (fourth-order) miss the 5e-6 criterion.
2025/H1200 full FP64 column grows~1e10; tested differences do not resolve it.
Three full-trajectory control criteria remain failed, checker exits nonzero.
Do not widen criteria, add xfails or call the whole matrix passed.
Saved fresh-search local actions at steps 740 / 920 / 1060 pass independent normalized
differences 7.03e-11 / 3.07e-10 / 2.61e-10; this does not validate the entire column.

## Practical scale and concrete blockers

Repeated CUDA 32 900/H800 medians 27.879 s JVP/84.449 s checkpoint 20 reverse;
extra Torch .084 / 2.786 GB. Direct CUDA 64 400/H200 medians 18.118 / 46.581 s,
extra .085 / 12.580 GB, so checkpoint overhead is not the sole difference.
8100 fluid/24228 total, H1200 shorter-window capacity 43.18 / 128.79 s,
extra .342 / 13.637 GB, product 1.03e-6. Memory is incremental Torch, not total GPU.
Timing includes validation host syncs; setup/media excluded. Peer activity sampled;
no exclusive-GPU certificate. All own GPU jobs sequential under shared lock.

Native 3600/H1600 target fails rho guard at 1230, t=.2069756654, rho=.4858349.
Native 900/H1200 target fails at 1141, t=.3839987549, rho=.4959541. Long 8100/H2400
and 900/H1600 extensions were NOT run. Full Warp 3600/H1600 completes guards,
but has rho_min .6747/max speed 15.38 and no physical validity/energy certificate.
Fourteen initial Tensor fields/dt are exact native/Warp. Tiny early differences
amplify: first common max velocity difference>1e-3 at 558, t=.0938963; position
jump by 576. Both show fast/ejected front particles. Do not treat late Warp as oracle
or assert a specific native defect without common-input equations.
Mixed native-search/Warp-operator control raises int64/int32 StateBundle error;
unqualified interface configuration, not repaired. Full Warp uses its own supported
search/int32 route and fresh retained cache. Failed logs preserved.

Next required work: resolve/restrict mixed-search adapter; common-input native/Warp
and independent FP64 analysis around preceding step 552→558, with matched topology,
pressure/continuity/mDBC/fallback/surface/contact selections and work terms.
Then qualify forward robustness and energy closure under dt/resolution controls
before physical maximum-dissipation placement or motion. Do not modify production
models merely to make AD pass. Existing I4/I5 energy blocker persists.

## Reproduction and evidence

Canonical experiments/native_obstacle_ad_20261110/native-obstacle-run-r2.py owns GPU
lock, logs, argv/source/occupancy and external output guard; driver r11 forces native
backend and reports rounded target. Explicit native library flags/archive fallback
permit replay without disposable caches. Exact old numbers use recorded argv/SHA
and frozen versions. Use --theta=<value> for negative scientific notation.
Analysis r5/qualification r3/mediaQA r3/primalQA r2/provenance r2 are final tools.
Launcher and backend-variable-absent CPU smokes pass. No new native C++ build or
reinstall claimed. Distinct launch/import/installed-no-Warp owner gates are inherited
unchanged-source evidence; all native study profiles observe Warp not imported.

Raw root: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-obstacle-ad-20261110
New read-only receipt: qualification-r1 there; 677 payload files, 1,479,337,855 bytes,
manifest SHA256 8f31cec8f189799cbbb0e75d6ea9716fc571e4ce1225e5363c8c44287113bb67.
Independent rehash checks every payload/no extras. All 43 summary checks, three failed
controls, six exact input pairs, local audits, 17 videos/4153 frames, viewer IDs, raw states,
source/cache/runtime provenance, plots and startup failures retained. Final figures
under runs/analysis-final-r2. All own queues, solvers and monitor joined; no jobs pending.
Do NOT modify receipt or rerun writer r2/verifier r1. Originals retained.

## Earlier completed increments, preserved

I0–I3/I6 remain qualified in docs/native_inverse_validation_2026_11_10.md and
docs/native_gamma_jvp_comparison_2026_11_10.md. Gamma 1600 fluid/H400 matched 200
Adam updates agree; scalar GN64 recovers in 5 updates; FP32 hits local rounding plateau.
No implicit/continuous adjoint claim. I4 exact-state checkpoint/pose AD and I5
constant-translation work feasibility qualified; full physical dissipation/motion
optimization remains blocked. Full ACSPH/dynGPUSPH wrapper ports remain outside.

Older receipts stay read-only:
native-gamma-jvp-comparison-20261110/qualification-r1, 256 files/145959176 bytes,
SHA 245467058c4b23d7cbff75b55e264bb195448f1fcb5dd11a11de86452dfbdb7f.
native-inverse-validation-20261110/qualification-r1, 7447 files/682926175 bytes,
SHA daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee.
Original native AD receipt remains frontend-native-meshless-solve-ad-20261109/
qualification-r1. Never rerun their finalizers or alter their source/evidence.
