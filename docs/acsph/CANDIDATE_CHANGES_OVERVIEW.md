# ACSPH candidate provenance and retention

Updated 11 November 2026. Current numerical outcomes and work order are owned by
[ACSPH_PLAN.md](../../ACSPH_PLAN.md); implementation/performance is owned by
[ACSPH_REFACTOR_PLAN.md](../../ACSPH_REFACTOR_PLAN.md).

## Current interpretation

The restored **source shift/remap counts and source BDF history** complete the
original Lobovsky run and all seven native FP32 fluid endpoints. The earlier
single-count/relabel combination failed the closing wave. This supersedes any
older recommendation below to treat single counting/consistent relabeling as
already preferable. TGV pressure error, wedge residual motion, paired warnings,
startup caps and trimmed exits remain explicit. No blanket default or fresh
combined FP64 qualification follows from those endpoints.

The 44-choice matrix below preserves the **7 November provenance/retention
assessment**, not a current pass/fail table. Paper support, source compatibility,
mathematical motivation and observed utility are separate claims. Check current
results before scheduling or accepting a candidate. The immediate next phase is
analytic-boundary integration/AD, retaining the restored particle-wall control.

## Reference basis

External dynGPUSPH is `FSI_devel@2dbc27a`, not warpSPH's native backend. Sources:
De Courcy et al., [CMAME 420 (2024), 116700](https://doi.org/10.1016/j.cma.2023.116700),
Eqs. 22–25, 33–48, 55–62; Michel et al.,
[JCP 459 (2022), 110999](https://doi.org/10.1016/j.jcp.2022.110999).
Frozen source: `.tmp/acsph-newmark/native-bridge-2026-11-06/source/` in the frontend.
Use [DYNGPUSPH_DEVIATIONS.md](DYNGPUSPH_DEVIATIONS.md) for inherited bugs and
agreed departures, including actual maximum post-remap speed for timestepping.

## Candidate matrix (7 November assessment)

### Field transport and particle shifting

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **S1. Velocity Taylor remap: full tensor** | Eq. 58 applies a directional Taylor derivative to each field component. | Componentwise product of shift and diagonal velocity gradient; cross derivatives omitted. | **Strong keep candidate:** full `grad(v) * dx` follows the written formula and has analytic cross-component tests. It need not conserve momentum/energy; Section 4.3 explicitly notes conservation effects from Eq. 58. The earlier evolving ablation also changed neighbor multiplicity, so it does not isolate cross terms. |
| **S2. Remap pair counting / gradient normalization** | A physical neighbor contributes once to the SPH sum. No factor-three prescription. | This 2D build's extended z stencil revisits the populated plane three times, multiplying raw remap gradients; gradients are not moment-renormalized. | **Use single counting as the intended operator; retain triple counting only for compatibility.** Test multiplicity separately from full-tensor transport. Gradient renormalization is another distinct candidate, not automatically implied by Eq. 58 or by full-tensor remapping. |
| **S3. Pressure Taylor remap and post-remap pressure overrides** | Eq. 58 supports pressure remapping, not the following overrides. | Raw difference gradient, then replace an interior pressure more than 200 times its local mean; zero pressure for a raw-surface row with lambda < 0.1; isolated-row special cases. | **Keep Taylor remapping; keep the overrides as separately named robustness experiments.** Removing all safeguards at once conflates transport with pressure repair. No blanket nonnegative-pressure projection is justified by this rule. |
| **S4. External-shift BDF correction** | Eq. 59 corrects the position derivative for artificial displacement; the paper tests it but finds little difference in its square-patch example. | Literally `BDF(deltaCurrent, deltaPrevious, deltaPrevious)`, despite an older-shift buffer existing. It is not a general consistent discretization of Eq. 59. | **Strong keep candidate:** history bookkeeping that removes artificial displacement from the Lagrangian BDF derivative. Qualify constant shift, variable dt and zero physical drift; mathematical consistency does not establish long-run improvement. |
| **S5. Main Michel displacement strength / limiter / velocity scale** | Eqs. 55–57 adopt the Mach-independent Michel law, including its 0.5 prefactor, support-dependent beta and limiter. | Prefactor 0.2; limiter tests interior beta even when surface-adjusted beta differs; source-specific caps; Ushift samples fluid neighbors while the generic Warp route can include walls. | **Keep a paper-oriented Michel branch.** Compare coefficient, limiter and velocity-scale inputs separately before comparing the entire shift block. Prior 200-step full-displacement replacement changed peak speed by up to about 1.1%, not proof of a root cause. |
| **S6. Surface projection and lambda scaling of the shift** | Eq. 57 specifies low-support cutoff, surface-band projection and lambda-squared weighting. Michel's free-surface extension supplies the rationale. | Extra direction check: project only outward motion; source-specific surface-distance rule and lambda-squared application. | **Keep the literal paper projection as a candidate.** Inward/outward handling and surface-band definition are actual numerical choices, not precision fixes. Check normal displacement and surface convergence. |
| **S7. Lambda-restoring / cohesion displacement** | Not specified in Eqs. 55–59. | Adds a wide-support lambda-gradient displacement, scaled by 5h, capped at 0.01h; low-lambda and angular vetoes; no dt prefactor. | **Keep only as an explicitly empirical source stabilizer.** It has a plausible particle-distribution purpose, but needs dt/resolution, volume and energy checks. Do not call it the published Michel law. |
| **S8. Wall collision displacement** | The paper's boundary treatment does not prescribe this extra shift. | Wall repulsion below 0.9dx is added independently of the main Michel shift. A 0.5dx fluid-collision sum is computed but its final addition is commented out in the audited kernel. | **Keep wall repulsion as an optional boundary regularization.** Measure penetration and wall pressure. Do not describe fluid-fluid collision shifting as active in this reference build. |

Evidence: `HashFunctions_cuda.cuh:1740–1990`, `sph.cuh:331–435`, and Warp
`modules/artificialCompressible/dyngpusphShifting.py`;
`modules/shifting/transport.py:taylorShiftFields` and `michel.py`.
The factor-three/full-tensor confounding and measured cross contributions are in
the retained November 6 wrapper velocity-remap ablation, not inferred from its
global peak-speed curve.

### Residual stabilization, support and wall physics

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **R1. Momentum JST dissipation** | Not in the final published momentum discretization, Eq. 25. Paper pressure JST is a different operator. | Active second/fourth velocity dissipation, using a frozen sensor and wall blending, even when pressure smoothing is AC-2L. | **Keep as a high-priority explicit stabilization option.** Omission is paper-oriented, not automatically better. At the late shared checkpoint, omission raises peak speed 31.74% after 56 steps and makes minimum pressure more negative; it has a demonstrated effect. |
| **R2. Acoustic/divergence damper** | Related damping is discussed via earlier literature, but this added momentum term is absent from the final Eq. 25. It is not the paper's disabled k3 pressure term. | Adds beta*h*grad(div(v)). | **Keep as a separately controlled stabilization option.** It should become small as discrete divergence vanishes; finite-convergence behavior, energy loss and pressure response still need measurement. |
| **R3. Lambda taper on pressure diffusion** | Not specified for AC-2L in Eq. 33. | C2 ramp: off at lambda <= 0.1, full at >= 0.4. | **Keep as a support-aware empirical option.** Plausible near fragments; it changes the equation on those rows and can leave under-supported pressure undiffused. Older controls did not establish it as necessary. |
| **R4. Negative wall-pressure attenuation near a free edge** | Eq. 61 is the unattenuated Adami extrapolation. | Negative-only, wall-only attenuation using neighboring lambda, activated by an actual raw-edge neighbor. | **Keep as a targeted wall/free-surface option.** Narrower than clamping all pressures. Compare with unmodified Eq. 61 using wall loads, hydrostatic balance and wetting/dewetting behavior. |
| **R5. Wall viscosity velocity rule and close-pair treatment** | Eq. 62 describes mirrored no-penetration/free-slip fields. | Continuity uses a free-slip mirror; viscosity uses pair-dependent `DAMPING_SLIP` (prescribed normal, query-fluid tangential velocity). Very close pairs are skipped rather than denominator-regularized. | **Keep the paper-mirror alternative, with force/viscous-dissipation tests.** A single wall velocity cannot represent both source pair rules. Standard regularized viscosity is independently defensible; do not bundle its denominator change with the boundary rule. |
| **R6. AC-2L wall gradient closure** | Eq. 33 has the corrected gradient at both ends; the wall-gradient prescription is not explicit there. | Wall pairs use twice the fluid-side gradient; wall gradient is zero. | **Keep both named closures for testing.** Generic reconstructed wall gradients are not automatically more accurate on truncated support. Hydrostatic linear pressure and wall-flux consistency are the discriminators. |
| **R7. Support-quality lambda versus safe matrix inversion** | Moment matrix/eigenvalue and surface-support rationale: Eqs. 34, 57 and cited detection method. | Signed minimum eigenvalue; det threshold 1e-6; failed inverse gives lambda 0 / raw gradient. | **Keep robust inversion, but separate it from physical support quality.** The generic identity fallback can make an isolated row report lambda 1. That is a support-diagnostic defect to correct, not a useful lambda=1 model option. The exact det cutoff is numerical regularization, not a paper constant. |
| **R8. Surface algorithm and stage timing** | Marrone/Sun-style detection is cited; exact refresh/lag schedule is not prescribed. | Recompute moments/raw detection at RK0 of each pseudo-iteration; close walls first using prior flags; accumulate vicinity across stages. | **Keep consistent fresh detection as a candidate; preserve source timing for compatibility.** Frozen-per-step or alternative detectors need explicit tests. Newer data does not by itself prove a better coupled iteration. |
| **R9. Wall field inputs to remapping** | Eq. 58 must use a coherent field at the unshifted state; Eq. 61 supplies wall pressure. | Retains last-stage closed wall pressure and physical wall velocity for external remapping. | **Correct inconsistent inputs rather than keeping the old accident.** The old zero-wall-pressure/mirrored-remap input changed remapped p/v on identical fluid states. A deliberately different extension could be tested, but is not the same operator. |

Evidence: `HashFunctions_cuda.cuh:2135–2155,2420–2630,3630–3900`,
`sph.cuh:getContrib2`, `kernel.cuh:DAMPING_SLIP`;
Warp `dyngpusphOperators.py`, `wallClosure.py`, `parameters.py` and
`pressureSmoothing.py`. In the static, surface-tension-off build, the extra
accVST input in source wall extrapolation is zero; it is not a missing active
fluid-acceleration term.

### Bounce and temporal/convergence choices

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **T1. Position-only bounce versus no bounce** | The paper supplies wall no-penetration fields, not this fluid-row reflection rule. | Hard reflection below 0.25dx in the position residual; physical velocity is not overwritten. | **Keep bounce as an empirical boundary device.** Historical dam-break controls show its utility. Fixing the source's `vel[i] - veli` no-op to assign velocity changes the model; older tests of that change failed. |
| **T2. Soft bounce** | No direct formula in the ACSPH paper; numerical regularization of a discontinuous activation. | Hard on/off switch. | **Keep as a well-motivated engineering candidate, not a paper correction.** Historical same-case runs cut wall-bounce iteration cycling and runtime (333s -> 175s), with larger penetration (0.28 -> 0.41dx). Recent 200-step late ramp screen was inactive/identical, so it neither confirms nor rejects impact benefits. |
| **T3. Bounce normals, tie handling and activation lag** | Paper does not prescribe this bounce implementation. | Particle-gradient normals and switch from the preceding residual. | **Separate from smoothing.** Warp ghost-derived normals, summed nearest ties and fresh stage geometry are plausible boundary variants; corner normals and lag need their own comparison. Hard/fresh Warp is not hard/lagged dynGPUSPH. Active-source trace confirms fresh RK velocity with cached normals; refreshing those normals changes2/30sampled stages (max .06579m/s in position residual). |
| **T4. Point-implicit RK factors** | Eqs. 41–45 motivate the BDF-based factor; the paper also finds alphaPI=1 usable. | Destination-row/final-b factors and literal C++ `(3/2)==1`. | **Keep the paper factor or alphaPI=1; source expression only for compatibility.** Do not elevate integer division to a physical model. Correcting only 1 -> 1.5 still does not reproduce the variable-dt BDF factor or the paper placement. |
| **T5. First-two-iteration warmup** | Not prescribed; beta/dtau coupling itself follows Eq. 24. | Halve dtau for the first two iterations of every real step, with corresponding beta/k1/k2/damper changes. | **Keep as an explicit iterative-solver stabilization option.** It changes more than two extra cheap iterations. Test cost and converged fields against a common stopping policy. |
| **T6. BDF startup** | Variable-step BDF2 in Eqs. 41–42; these do not establish the duplicated-history/minDt initializer. | Duplicate previous states, dtPrev=minDt, use BDF2 immediately. | **Keep a consistent BDF1 startup as an alternative.** Needs temporal convergence/startup-impulse tests; source startup stays in the compatibility baseline. |
| **T7. RK scheme, CFLtau and dt/dtau** | Paper tests RK2/3/4, lists CFLtau 0.5/1/1.5; dam-break uses RK3, CFLt 0.4 and dt/dtau 2. | SSPRK3, CFLtau 0.75 in this source build; supplied case sets real/pseudo controls. | **Keep these as documented solver parameters.** 0.75 is a conservative code choice rather than the printed RK3 value. Do not conflate a parameter sweep with a port fix. |
| **T8. Velocity residual and sample state** | Eq. 47 uses norm/(N*Uepsilon), not RMS; exact last-stage versus accepted-combination sampling is not explicit. | Last RK-stage position residual with source shift handling. | **Experimental variant implemented; held after fresh wedge screening.** Same-input40→8, but fresh FP32 creates a step8cap (200versus11); earlier exits change the later input. Compare full equations, not iteration count alone. The 30-step startup matrix already showed the controller changes counts much more than update-map substitution. Preserve full residual diagnostics either way. |
| **T9. Pressure gate** | Paper presents one convergence metric, Eq. 47. | Also requires normalized pressure residual below velocity target+1. | **Keep as an additional convergence check.** It has a residual-based reason, but the normalization/gap use source conventions; demonstrate benefit using pressure/divergence errors and cost. |
| **T10. Trimmed convergence and pressure-plateau exit** | Not prescribed in the paper. | Can discard worst 5% of residual rows, or stop on pressure plateau while the velocity target passes. | **Retain only as explicitly labeled approximate stopping.** Useful to diagnose cost/floating plateaus; it hides the worst contact-line rows and is not equivalent to solving all equations. Always report full norms, trimmed norms and exit reason. Fixed-input hydrostatic review: source112 versus local FP64 pressure-sum59iterations comes from plateau-trigger timing111→58, while full norm remains11–12% above target; no convergence repair. |
| **T11. Tolerance and Uepsilon cap** | Eq. 48 caps/floors velocity normalization; paper investigates tolerance tradeoffs. Its impact examples use tighter targets than the general -6 recommendation. | Uchar=0.1*c0ref; target -8 in the qualified reference. | **Keep precision-aware targets and explicit Uchar.** -5.5 is an accuracy/cost choice, not an equivalent -8 solve. In 200 promoted-FP64 steps, tightening the velocity target and pressure gate together raises mean counts 7.915 -> 50.625, with 16 caps and 184 pressure-plateau exits. This does not isolate the velocity target alone. |
| **T12. Physical timestep constraints and speed reduction** | Eq. 46 uses max speed, viscosity and reference-speed limits, with growth/shrink bounds; no acceleration constraint. | Force constraint computed but disabled; speed reduction uses componentwise positive maxima, not max particle norm. | **Default selected by user, 2026-11-07:** actual maximum fluid norm after remapping, retaining the matched length/constraint/BDF clamp conventions. Future trajectories may drift from dynGPUSPH; compare at matched physical time. Source signed-component reduction and pre-remap sampling are tracked as DG-01/DG-02. Explicit replay is only a historical/performance control; acceleration remains a separate choice. |
| **T13. Cap policy** | A fixed 200-iteration cap is an implementation/execution policy, not a convergence proof. | May accept a capped step and continue. | **Keep policy explicit.** Established runs record caps and stop on physical guard/runtime failure. Fail-fast and approximate continuation have different purposes; never label a capped solve converged. |

Evidence: `particles.cu:Get_PT_derivs2_bounce_back`,
`gpusph3d.cu:1105–1111,1179,1354,1407–1473`, `cfl.cu:150–200`,
`HashFunctions.cu:1056–1110`; Warp `dualTime.py`, `wallClosure.py`,
`dyngpusphReference.py`. Historical bounce evidence is in the companion source
audit, October 13 section; the recent hard/fresh screen tested only its selected
late interval. The normalized residual is not simply bounded by machine epsilon;
precision-aware tolerances require measured residual/field behavior.

### Numerical implementation: fixes versus compatibility quirks

| Choice | Basis / reference behavior | Merit verdict |
|---|---|---|
| **N1. Correct ACSPH length convention** | Paper and reference use h=R/2 for Wendland C2. Generic packing length R/xi is different. | **Fix the parameter mapping, not a competing physical model.** It changes beta, k2 and viscosity. A packing-length convention can remain in the core if ACSPH converts explicitly. |
| **N2. Accurate coordinates and incremental BDF** | Source stores positions/p/rho/m as double; SINGLEP changes selected intermediates, not every field. Absolute-coordinate BDF can cancel in FP32. | **Keep compensated/incremental arithmetic and mixed precision as implementation candidates.** They preserve the intended equations algebraically, not bitwise. All four late suffixes finish, but final energy errors remain +7.5–15.3%; promoted FP64 is not a clean FP64 rerun. Fresh-IC compensated FP32 hydrostatic now completes4s with zero post-startup caps at unchanged tolerances; rest accuracy and cross-case/restart checks remain open. |
| **N3. Stage FMA/grouping and reduction arithmetic** | Source scalar-typed arithmetic order differs from generic frontend expressions; tiny changes can flip discrete surface decisions. | **Match for the oracle, optimize only with qualification.** Different rounding is not a new physical model. Quiet hydrostatic precision isolation now finds periodic pair-distance recentering loses separation bits: explicit stable minimum-image FP32 takes11/full versus112/trimmed source on identical input. Fresh4s raw-off max112→11and6→0trimmed exits; enabled circulation remains. Cross-case/restart/shifting qualification remains separate. The corrected temporal/cone/trim overlays are necessary to qualify the reference path. |
| **N4. Frozen cell membership versus complete live neighbors** | Source hashes at physical-step entry but queries evolving positions using those old cell buckets. | **Keep literal cells only for compatibility.** A mathematically complete live-neighbor operator is a separate implementation improvement. The repaired port preserves source cell semantics while widening candidate storage as needed; it does not enlarge physical support or silently substitute live source cells. |
| **N5. Source angle/cone discontinuities** | Unclamped acos can ignore nearly antiparallel normals; hard unweighted wide-cutoff veto gives a finite cohesion jump; cone excludes exactly collinear forward neighbors via abs(cos)<1. | **Do not preserve these as preferred physics.** Normalize/clamp or use valid dot tests; include the collinear direction in an intended cone. A continuous weighted veto is a new model candidate, not a mere clamp fix. Compare separately with the literal compatibility branch. |
| **N6. Pressure-trim boundary mask indexing** | Source mixes sorted boundary flags with an unsorted pressure residual in the trimmed path. | **Compatibility-only defect.** Stable physical-ID fluid selection is the intended norm. The private port reproduces the bug to match the reference, not because it is defensible stopping physics. |
| **N7. Accepted field handoff / static geometry** | A delta handoff can lose a tiny target through subtract/divide/multiply/add; generic body reconstruction can round stationary walls. | **Fix implementation fidelity.** Direct accepted-field handoff and exact static geometry preserve solver intent; do not keep rounding accidents as named model options. |
| **N8. Shift surface-projection clamp arguments** | Source calls `clamp(0, 1, 1-d/dx)` while its helper takes `(value, low, high)`. The result is exactly 1 in the active branch, not the apparent smooth ramp. | **Compatibility-only defect.** A correctly ordered ramp is a valid candidate; the paper's sigma distance law is a separate, explicitly defined option. Do not assume repairing the arguments alone reproduces Eq. 57. |

### Nondefault or inactive choices

These must not be blamed for the current AC-2L/static-wall experiment.

| Choice | Published/source status | Merit verdict |
|---|---|---|
| **I1. Pressure AC-JST versus AC-2L** | Both appear in the paper. Source JST sensor, freeze schedule, kappa4=0.1 and surface treatment differ from the paper-oriented kappa4=1/32 branch. Printed Eq. 37 uses min where the stabilizing standard/source implementation uses max. | **Keep separately named pressure operators, with the printed-sign branch only as a diagnostic.** Pressure JST is inactive here; momentum JST is active. |
| **I2. Standalone AC-4** | Paper Eq. 35 uses h^2. Generic code uses R^2; source pmethod3 also has an extra 0.1 and a different boundary outer sum. At matched outer k2 and otherwise equal operators this is a factor-40 local/source strength difference. | **Correct scaling before judging the method.** An unqualified coefficient mismatch is not a justified alternative. Inactive here. |
| **I3. Pressure-force alternatives, broad cavitation clamps, isolated-pressure projection** | Paper Eq. 25/source Lobovsky LINEARPG use the basic symmetric pressure form. PGTIC/PGTIC_2 source branches and Warp alternatives are distinct models; broad clamps are not equivalent to negative wall-edge attenuation. | **Keep only for independently justified experiments.** They are off in the matched case. Negative pressure is not by itself an error. |
| **I4. Pseudo-time advection, k3, internal shifting** | The paper discusses them but chooses to omit advection/k3 and prefers external shifting; the qualified source also disables them. | **Low-priority research controls, not missing active terms.** Adding every formally available term is not automatically more correct. |
| **I5. Newmark instead of BDF2** | Not the paper/reference real-time discretization. | **Research integrator only.** Requires its own stability/order/history tests after the reference model is qualified. |
| **I6. Moving walls/FSI, adaptive support, other shifting laws or surface tension** | Outside the static 2D qualified path; the source supports configurations not covered by this port. | **Separate capability audits.** Do not infer correctness from the static dam break, or turn an unsupported feature into a silent model choice. |


## How to use this inventory

Change one declared factor at a time, separating transport tensor from neighbour
multiplicity, bounce ramp from normals/lag, and history correction from shift
generation. Counts/history effects are nonadditive. Apply the current plan's
individual/combined FP32 and category FP64 gates; keep first flags and failed
controls. Spheral supplies no second ACSPH dual-time/shifting-history oracle.

[Original chronology, recommendations and October matrix](../../../warpSPHDevelopment/core/archives/plan-consolidation-20261111/frontend/docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md)
are preserved verbatim, also in frontend Git at `f3bbca40`.
