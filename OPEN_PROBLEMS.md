# Open problems — known, hard, not part of routine closeout work

> **Progress marker:** this plan's row in [PLANS.md](PLANS.md). Update its *Last worked* date and *Where it stands* whenever you work on this plan.

This file is a deliberate dumping ground for exactly one kind of item: something
that has been traced to a real, understood mechanism, investigated seriously
(often across multiple sessions), and is **not fixed and not a quick fix**. It
exists so these items don't get silently re-absorbed into `BOUNDARY_DENSITY_PLAN.md`/
`DELTASPH_VALIDATION_PLAN.md`'s ever-growing history and re-discovered from
scratch every few sessions, and so a routine closeout pass (like
`WCSPH_DEFAULT_CLOSEOUT_PLAN.md`) has a clear place to point instead of
re-opening the investigation.

**If you're picking one of these up:** read the cross-referenced memory entry
and plan section first — each has a specific next-step already identified, not
just a description of the symptom.

**Lifecycle.** Short, self-contained problems without a plan of their own live
here too (a few lines each). When one is resolved, move its text to
[../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/RESOLVED_PROBLEMS.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/RESOLVED_PROBLEMS.md)
and leave a one-line stub under the same number, so references stay valid.
Progress on this file is tracked by its single row in [PLANS.md](PLANS.md).

## 1. Corner-flyer / free-surface-pinning instability (the "flyers" and
"ceiling-sticking" phenomena)

> **2026-09-29:** the δ⁺-SPH ceiling-sticking half is now worked in
> [WALL_CONTACT_PLAN.md](WALL_CONTACT_PLAN.md) (archived: [CEILING_STICKING_PLAN.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/CEILING_STICKING_PLAN.md)) (Marrone 3.1, checkpoint forensics).

**What it is:** isolated fluid fragments near a solid corner or free-surface
edge — a few particles nearly disconnected from the bulk — undergo a
self-sustained, non-physical pressure oscillation ("numerical surface
tension" ringing from a truncated symmetric SPH pressure-pair sum at severely
under-supported kernel stencils), then collide with another fragment or the
bulk once geometry brings them back into mutual kernel support, producing a
sharp, violent kick. Manifests differently depending on where/how it's
triggered:

- **Marrone 3.4 (sharp-edged obstacle)**: scattered roof debris at re-impact,
  a bright floor-hugging band approaching the fillet, a sharp overturning-jet
  tip as the wave breaks, a persistent standing crest as the first jet crosses
  the obstacle apex. `DELTASPH_VALIDATION_PLAN.md` §8.18 + its roof-crest
  follow-up, and the "Next up" section right after it.
- **sloshingTank**: a particle pinned at the free surface near the ceiling/
  corner, held there by an under-conditioned mDBC fallback pressure, that
  eventually collides with a second isolated fragment and gets violently
  ejected. `BOUNDARY_DENSITY_PLAN.md` §10 traces this particle-by-particle.

**Root cause, confirmed independently from two directions:**
[[sph-symmetric-pressure-truncation-artifact]] (the truncated-kernel pressure
ringing itself) and [[marrone31-truncation-artifact-vs-pst]] (the Antuono
pressure-switch mask chattering continuously near this same population —
checked against Barecasco 2013's own §5, which admits this exact instability
is open and unsolved in the source paper, not a porting bug). Lives entirely
in `computePressureForceSurfaceAware` (the Antuono/TIC switch), upstream of
and orthogonal to mDBC density scheme, DDT term, integrator, and PST choice —
confirmed by `BOUNDARY_DENSITY_PLAN.md` §11 item 1: the completeness gate
tried against the exact reproduced sloshingTank kick had **zero effect**
(`DELTASPH_VALIDATION_PLAN.md` §5.38 — mechanistically guaranteed to do
nothing, since the gate deliberately never touches free-surface-flagged
particles, which is exactly where this population lives). Cross-implementation
confirmation: diffSPH's own independent reference (no PST, different mDBC
entirely) shows the same pinning pattern on its own SPHERIC TC10 reproduction.

**Why it's hard, not just unaddressed:** the switch is load-bearing (forcing
either branch unconditionally, or removing it, makes Marrone 3.1 measurably
worse — `DELTASPH_VALIDATION_PLAN.md` §5.31), so any fix has to work *around*
or *alongside* it, not remove it. `letouze2025` (a free-surface-methods
review) independently confirms this switch "alone... drastically reduces
robustness" without a PST alongside it — the same conclusion this codebase
reached via its own instrumentation.

**Concrete next steps, not yet attempted (cheapest first):**
1. Freeze the Antuono switch's bulk/surface classification across RK
   sub-stages (same pattern already used for `sun2017DeltaSPH`'s frozen
   diffusion) — addresses only the intra-step half of the chatter.
2. A continuous coverage-fraction blend instead of the switch's current hard
   boolean classification (the "scan circle" idea Barecasco's own paper left
   unfinished).
3. Implement Barecasco et al.'s own Eq. (8) faithfully — a real, missing
   piece of the paper that may specifically help the degenerate near-corner
   population, even though it doesn't touch the general bulk/surface chatter.
4. A force-magnitude plausibility clamp keyed to a continuous conditioning
   signal already computed every step (`currentState.surfaceLambdas`, the
   renormalization tensor's minimum eigenvalue) — applied *inside* the
   free-surface population specifically, a genuinely different lever from
   "renormalize or don't." `DELTASPH_VALIDATION_PLAN.md` §10.4 item 2.

The Antuono-mask flip-rate diagnostic (`DELTASPH_VALIDATION_PLAN.md`
§5.18/§5.35) is the right tool to quantify whether any of the above actually
helps, rather than eyeballing more frame grids. **It is no longer in the
code** (checked 2026-09-28: nothing in `src/` or `scripts/`) — it has to be
rebuilt before step 1 can be judged.

**Step 1 measured, 2026-09-28 — moot under the current defaults.** Rebuilt
as `schemeConfig.surfaceMaskDiagnostics` (+ `freezeSurfaceMaskAcrossStages`
for step 1 itself; `probe_deltaSPHMarrone.py --surfaceMaskDiagnostics /
--freezeSurfaceMask`). Marrone 3.1 δ⁺ nx67, seed 1, to t* 7.7: the mask
**does not change between symplectic Euler's two stages** (0.2 % of steps,
max 3 rows, all before t* 1), but changes **step to step** in 45 % of steps
(up to 38 rows, growing through the run). So freezing across stages cannot
help — it was an RK4-era idea — and the chatter to attack is step to step:
**step 2 (a continuous coverage blend) is the next lever.** The frozen-mask
option stays available for RK integrators. Diagnostics do not perturb the
physics (bitwise the graphed run).

## 2. `omniIncompressible`'s `'mls'` wall-pressure mode — genuine numerical
instability, not a sign bug

`modules/incompressible/wallPressure.py`'s `'mls'` mode catastrophically
blows up under the `omniIncompressible` scheme's own Jacobi iteration on
`randomFlowIncompressible --bounded` (kinetic energy 0.32 -> 4.3e34 by step
40; confirmed still present after the `ghostOffsets` sign fix,
`WCSPH_DEFAULT_CLOSEOUT_PLAN.md` item G / `DFSPH_IMPROVEMENT_PLAN.md`'s
"Known-open" section). The mechanism is understood and documented in
`omniIncompressible.py`'s own code comment: the mode's linear term assumes a
locally-linear near-wall pressure (exact for a quiescent hydrostatic column,
wrong for a sheared flow), amplifying real near-wall pressure structure and
pumping energy into the iterative solver — an amplification/stability
problem in the Jacobi iteration, not a wrong-sign value. `'shepard'` (the
current default) sidesteps it by having no linear term to amplify. Not
attempted: a damped/relaxed version of the linear term, or a completeness-
style gate that falls back to `'shepard'` specifically where the local flow
is sheared rather than quiescent.

## 3. `'band'` mDBC scheme — the Shepard-precision-hole fix is real but the
architectural depth/lever-arm problem remains

After porting `english2025.py`'s symmetric-epsilon fix
(`WCSPH_DEFAULT_CLOSEOUT_PLAN.md` item A/C), `densityBand.py` no longer
diverges catastrophically on either Marrone 3.1 (adversarial) or Marrone 3.4
(full protocol, nx=256/t*=15.66) — a real, substantial improvement. But it
remains clearly the worst of the three mDBC schemes on every metric (Marrone
3.1: maxVel peak 63.2 vs `english2025`'s 4.1; Marrone 3.4: velocity check
fails at 17.7x U_max vs `english2025`'s 6.4x). This is consistent with
`BOUNDARY_DENSITY_PLAN.md` §3.1's separate, unaddressed finding: a Taylor-
shifted fitted gradient's error grows with the boundary layer's depth/lever
arm, independent of conditioning — `english2025`'s whole design point is
replacing that fitted gradient with a known, noise-free analytic term, which
`'band'` does not do and structurally cannot without becoming a different
scheme. Not a bug to fix; `'band'` stays a research/comparison tool.

## 4. §7.2 — lid-driven cavity density ramp / standing-wave amplification

A slow density ramp / amplifying standing pressure wave in the fully enclosed
LDC box, first reported under the shipped `rungeKutta2` integrator
(`DELTASPH_VALIDATION_PLAN.md` §7.2). Distinct from the (already-fixed)
`symplecticEuler` boundary-position-drift bug (§9.2) — this one is slower,
present regardless of integrator, and reads as "not enough dissipation for a
resonant acoustic mode in a domain with no free-surface energy sink." First-
pass instrumentation ruled out the no-penetration-shift mechanism as the
primary driver (`nopenshiftNActive` stays flat/negligible while the ramp
keeps growing). Next lever, not yet tried: whether the DDT/artificial-
viscosity coefficients are strong enough to damp an acoustic mode with no
free-surface sink at all — LDC may simply need more dissipation than a
free-surface case does, independent of any mDBC/mesh choice.
`WCSPH_DEFAULT_CLOSEOUT_PLAN.md` item F re-ran LDC to its full 30s duration
under the new default combo (`symplecticEuler`+`english2025`+`fourtakas2019`)
specifically to check this: `densityMedian` still creeps (1.0 -> 1.007 by
t=30), so the ramp is present and **not resolved** by the flip, but the run
completes cleanly with no divergence or acceleration into a blowup. A
qualitative comparison against the shipped pre-session reference video
(`examples/weaklyCompressible/outputs/09-lidDrivenCavity.mp4`, old defaults)
showed the OLD combo actually had visibly *worse* creep and a less-developed
vortex -- so the flip did not worsen this item either, on the evidence
available. (An exact numeric same-duration old-vs-new comparison run was
attempted but lost to a session restart before completing; not re-run given
the qualitative video comparison already available.)

**Status: noted, not active.** A slowly-growing standing acoustic mode in a
fully enclosed WCSPH box with no free-surface sink is expected behavior for
this class of scheme, not a mystery to keep chasing — logged here so it
isn't re-discovered as a surprise, but there is nothing queued to fix it.

## 8. mDBC wall suction at wall/free-surface contact lines — both schemes

**What it is:** a thinly-supported *free-surface* particle next to a solid
wall (a run-up jet 1-2 particles thick, a corner, a particle on the ceiling)
acquires negative pressure from the wall closure, the symmetric `(p_i + p_j)`
pressure force pulls it into the wall, it loses fluid support, and the suction
deepens — geometric growth (x1.2-2.5 per step on one ACSPH particle, p from
-20 to -1.8e6 over ~20 steps) ending in a wall crossing and a velocity kick
that collapses dt. Same event, two schemes:

- **ACSPH** (`FREESLIP_DAMBREAK_FINDINGS.md` §9.5): Eq. (61) Shepard wall
  pressure. After `fcaa998` (dual-time wall-row fix, paper viscosity, Michel
  shifting) the nx=24 dam break survives to t* 8.1, but **nx=70 still fails at
  the first far-wall run-up (t* 2.8)**; a ceiling-riding particle (constant
  speed against gravity, ~1 s) appears in every nx=24 run.
- **delta-SPH**: the ceiling hover of item 1 (sloshingTank UID 4104, "pinned by
  an under-conditioned mDBC fallback pressure"), and the english2025 low-alpha
  leak the neighbour-count ramp fixed (`FREESLIP_DAMBREAK_FINDINGS.md` §8) —
  the same under-supported-extrapolation-at-a-wall family.

Item 1 attributes its population to the truncated-kernel pressure-pair
artifact and the Antuono switch; this entry is the wall half of it: the
*wall closure* supplies the negative pressure, not just the fluid-fluid sum.

**Ruled out (ACSPH):** Antuono pressure switch (no change); clamping
surface-particle pressure to >= 0 (worse — the runaway moves one layer in);
solver non-convergence (the pseudo-time loop converges every step; its
velocity-only metric just does not see pressure).

**Isolation:** the no-free-surface control (`FREESLIP_DAMBREAK_FINDINGS.md`
§9.7 — periodic TGV, bounded random flow, moving obstacle) is clean in both
schemes, so walls alone are fine; the free-surface contact is required.

**Plan:** `MDBC_CONTACT_LINE_PLAN.md`.

**Status 2026-09-23 — mechanism identified, fix implemented (opt-in).
2026-09-24: NOT validated -- the videos show the ACSPH fix (and the delta-SPH
unilateral wall) spraying isolated high-speed fliers through the domain;
the metrics used did not measure this (plan §9)** (`MDBC_CONTACT_LINE_PLAN.md` §7). The wall is *bilateral*:
Eq. (61)'s hydrostatic term is negative at any ceiling / above any waterline,
and ACSPH's converged `div v = 0` with the mirrored wall velocity is itself a
no-separation constraint -- clamping the wall pressure alone (the literature's
EDAC/PySPH/DualSPHysics fix) moves the tension onto the fluid row's own
pressure and does not release the contact. Fix: Batty et al. 2007's
complementarity `0 <= p ⊥ separation`, applied only where air can reach -- the
surface *vicinity* (raw surface set dilated by one support, fluid AND wall
rows, plus fully isolated rows): `acParams.cavitationProjection = 'vicinity'`
(projected pseudo-time iteration). No threshold. **ACSPH only** -- three
delta-SPH variants failed on sloshingTank (p-only clamp: stored density
deficits released as kicks, diverges t 2.9; density floor: acoustic
rectification ratchet, +3 % bulk density, KE / 85), so the delta-SPH option
was removed; see the plan's §7.5.
Marrone 3.1 ACSPH: nx=24 ceiling riders gone; **nx=70 passes the t* 2.8
run-up and reaches t* 9.91** (one run, 7505 steps) (was: fails at 2.8). Default still 'off'.

**2026-09-24/25 -- every fix tried so far fails** (plan §8-§9, flier metric
in `scripts/probe_contactLine.py`, time-aligned videos via
`scripts/align_run_videos.py`). Both scheme defaults produce **zero** free
fliers (delta-SPH sloshingTank, delta-SPH and ACSPH Marrone 3.1); the
contact is the only defect. ACSPH `vicinity` (p >= 0 on vicinity fluid+wall
rows): ~100 free fliers at nx=70, each droplet-surface contact elastic
(restitution ~1), so spray only accumulates. delta-SPH unilateral freeSlip
velocity + one-sided hydrostatics: fliers launched off every wall, removed
from the code. ACSPH `'wall'` (Batty on the fluid-solid pairs only, force
alone): clean ceiling release on the toy, but a separating row's pressure
runs away (the divergence stayed bilateral), Marrone nx=24 blows up t 0.48.
Adding the kinematic half (wall-pair divergence kept only while
compressive): the clamp rectifies discretisation noise at every wall (the
SPH wall-pair divergence is not the normal relative velocity), the fluid
body is pushed off the floor and floats, blowup t 0.34; sealed box NaN at
t 0.13 (pure-Neumann compatibility violated). **Next idea, not tried:** a
per-contact *normal relative velocity* criterion (Batty's `(u - v_s).n`)
instead of the kernel-weighted wall-pair divergence; a sealed container
stays incompatible with any unilateral wall unless a gap can open.

**Still open here:** (0) delta-SPH (plan §7.5): the complementarity has to
live in the continuity equation, acoustically neutral; (a) rows next to a wall with a badly deficient support
(lambda < 0.5) that Marrone's raw detection does not flag -- the vicinity set
is only as good as the raw set (nx=70, t* 4.5-4.9, wall p to -23); (b) the
entrapped-cavity / flyer population is §1's (fluid-fluid, positive-pressure
ejections), not a wall contact. Side observation: a *sealed* box (no free
surface) under gravity drifts to vmax ~ 1 with an all-negative ACSPH pressure
field -- the `(p_i+p_j)` tensile instability under uniform tension,
independent of this fix. Detection bug found on the way (all schemes): an
isolated particle reads `lambda = 1` and is classified as bulk;
`detectIsolated` is the exact fix, used by ACSPH's set only -- changing the
shared detector would touch shifting / the Antuono switch everywhere.
**2026-09-28:** checked per detector on an isolated row: the default every
case runs (Barecasco + lambda-gradient normals), ColorField and
ColorFieldGrad miss it; Marrone's detection flags it (its lambda reads 1.0,
but another criterion catches it). Fixed in the shared detector on branch
`isolated-surface` (`SurfaceDetectionConfig.flagIsolated`, default on),
merged into `dev` after the baseline re-runs. **Before/after (2026-09-28):**
δ-SPH is **bitwise unchanged** — Marrone 3.1 δ⁺ nx67, three jittered
realisations each with the flag on and off ([archived launcher and evidence](../warpSPHDevelopment/core/experiments/frontend-script-retirements/2026-12-18/README.md#isolated-surface-flag)),
and sloshingTank to t = 7 — as expected, since an isolated row has no pair
interactions. englishWedge / squarePatch / impact identical too; only DFSPH's
staticBlob moved (surface min density 0.472 -> 0.454). So this is a
classification fix (diagnostics, row-local consumers), not a dynamics one.
(The same batch's sloshingTank Sensor 1 peak, 78 kPa vs 25 kPa in the
2026-09-26 run, is therefore not the flag: code changes since then — the
multi-lane kernels change summation order — plus a chaotic flow; seed 2 of
the Marrone A/B shows the spread, P2 peak 91 and late |v|max 19.)
**Decision (user, 2026-09-28):** worth fixing in the shared detector
eventually, but low priority -- it is *not* why free surfaces blow up: that
was investigated before and traced mainly to the density-diffusion choice
(`fourtakas2019` DDT is what helped), not to surface detection.

See also: [[sph-symmetric-pressure-truncation-artifact]],
[[antuono-pressure-switch-bug]], [[english2025-alpha-neighbour-ramp]].

## 9. ACSPH: a positive pressure level in a closed box grows exponentially

**What it is:** in a fully sealed box (`probe_contactLine.py --toy sealed`,
fillRatio 1, gravity up, nx=32, `--paperAC`), unmodified ACSPH (`off`)
started from a uniform p = +10 grows the level exponentially -- 25 -> 75 ->
201 -> 513 -> 1290 over t 0.06-0.38 (doubling ~ every 0.05 s) -- then
collapses into disorder at t ~ 0.44 (`--p0 10`, 2026-09-24). Started from
p = 0 the same box drifts the other way, to an all-negative field saturating
near -16 with vmax ~ 1 (MDBC_CONTACT_LINE_PLAN.md §7.2). A closed box's
pressure is defined only up to a constant (pure-Neumann null space); nothing
in the dual-time solve anchors the level, and a positive level is unstable
under the Eq. (61) wall closure + `(p_i + p_j)` force.

**Why it matters:** any treatment that shifts a closed region's level
(any unilateral wall does, by removing legitimate tension) triggers it;
enclosed air-free regions are not exotic (a filled tank, a trapped pocket).

**2026-10-13 periodic-box test (WALL_CONTACT_PLAN W3, `scripts/probe_periodicLevel.py`, nx 32, graph on):** a uniform +10 level in a wall-free box does not grow: it decays 10 -> 5.8 over t = 0.5 (|v| 0.01 -> 0.066); p0 = 0 stays ~0. So the exponential growth is a wall-closure effect, not the dual-time solve (n = 1; the sealed box re-run on the current defaults is queued).

**Next step:** a gauge fix (pin the mean or one row's pressure in a closed
fluid region) vs. whether the growth is the truncation artefact of the
symmetric sum near walls ([[sph-symmetric-pressure-truncation-artifact]])
acting on a uniform level -- test with a uniform level in a periodic box (no
walls): growth there would point at the solve, none at the wall closure.

## 13. `hydrostaticColumn` under `iisph` blows up in its default free-slip configuration

**Historical implementation (2026-10-27):** the legacy projection runtime described
below is retired. Its failures are retained as evidence, not a current native
solver qualification. Current native issues and migration are tracked in
[SCHEME_CLEANUP_PLAN.md](SCHEME_CLEANUP_PLAN.md) and
[the native migration guide](docs/incompressible/MIGRATION.md).

**What it is (2026-09-28, found by the §7 Morris A/B):** `iisph`, nx=128,
`semiImplicitEuler`, `wallBC=freeSlip`, `nu=0` — the configuration
`../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/DFSPH_FINDINGS.md` §1.14's post-Part-41 table graded as
stable over 1200 steps (|v|max 1.94, embMin 0.94) — now runs away: |v|max 24
by t = 0.147 (step 238), velocity alarm at step 433 (particle near the bottom
wall), 1.25e6 by step 1200. Blocks the §7 A/B, whose other arms are judged
against this one. Next: same arm on `main` (is it today's work?), then bisect
back to 2026-09-04.

**Narrowed the same day:** also on clean `main` (not today's work), and
**`iisph` only** — the case default `divergenceFree` holds the same column
(|v|max 0.3-0.7, embMin 0.95-0.98 over 1200 steps / 8 s). A single-run bisect
is unreliable: before 2026-09-02 the case jittered its lattice with an
unseeded RNG, so the same commit gave |v|max 1.5-4.2 over 300 steps; `71a8ae7`
("tmp commit", 2026-09-02) commented that jitter out (still out today), which
made runs deterministic. Re-enabling it on today's code helps (|v|max 6.6-21
vs 39) but does not restore the old behaviour, so more than one change since
2026-09-01 is involved (dt also halved: t = 0.31 vs 0.69 after 300 steps).
**Parked** (`iisph` is the retired DFSPH track's reference variant); the §7 A/B
runs on `divergenceFree` instead. To resume: bisect with ~3 jittered runs per
commit; decide whether the `71a8ae7` jitter removal was meant to stay.

**Re-checked 2026-10-01 (dev `991e4fa`): still broken, identical to the 09-28
record.** Same arm (`iisph`, nx 128, `semiImplicitEuler`, `freeSlip`, `nu = 0`,
1200 steps): velocity alarm at **step 433** (t = 0.160, |v|max 239, particle
636 at x = [0.54, -0.69], i.e. the bottom wall), dt collapses to 1e-8, t stalls
at 0.1616, |v|max 1.25e6 at step 1200, embedded density 0.17. Deterministic
(same step as before). The `divergenceFree` control on the same arm is fine
(|v|max 2.06, embMin 0.89, t = 7.96, no alarm). Nothing merged since 09-28
touches the incompressible schemes (the 09-29 `timeCentredContinuity` /
noPen-`impulse` defaults are weakly-compressible-only), so no change was
expected. One untested lead from the ceiling-sticking work: the blow-up starts
on a wall-contact particle under an explicit/semi-implicit integrator, the same
signature as the explicit-midpoint wall-contact mode `CEILING_STICKING_PLAN.md`
§3-§6 found for WCSPH; whether IISPH's pressure solve has an analogous
integrator-side issue is not known. Videos/script:
`scratchpad/hydroRecheck/`, `probe_hydroRecheck.py` (session scratchpad).

## 14. DFSPH + physical viscosity + free-slip walls: the column's velocity alternates sign every step

**Historical implementation (2026-10-27):** the legacy projection runtime described
below is retired. Its failures are retained as evidence, not a current native
solver qualification. Current native issues and migration are tracked in
[SCHEME_CLEANUP_PLAN.md](SCHEME_CLEANUP_PLAN.md) and
[the native migration guide](docs/incompressible/MIGRATION.md).

**What it is (2026-09-28, found by §7's A/B):** `hydrostaticColumn`,
`divergenceFree`, `wallBC=freeSlip`, `nu=0.01`: the mean vertical velocity of
the whole column flips sign every step (±0.015-0.019), with either viscosity
term (projected or Morris); late on a near-wall horizontal band does the same.
Not the viscous timestep limit — halving dt only shrinks it (±0.005-0.01).
Absent with `nu = 0` (free slip) and with no-slip walls. Suspects: the
free-slip boundary-velocity mirror (`computeBoundaryVelocities`) feeding the
viscous term, against the divergence-free solve. Not investigated further.

**Re-checked 2026-10-01 (dev `991e4fa`): half still there, half not.**
`divergenceFree`, nx 128, 1200 steps, `freeSlip`, `nu = 0.01`:
- projected term (`monaghanGingold`): mean vertical velocity flips sign **every
  step** (flip fraction 1.0), amplitude 0.022 — reproduced. The column is
  otherwise very quiet (|v|max 0.07, embMin 0.99).
- **Morris 1997 term: amplitude 4e-4, ~50x smaller** (|v|max 0.17, embMin 0.98),
  the same as the no-slip Morris control (4e-4). So "with either viscosity
  term" no longer holds: the alternation is tied to the *projected* viscous
  term (a bulk Laplacian, §7), not to the free-slip mirror feeding any viscous
  term. That narrows the suspect list away from `computeBoundaryVelocities`.
- Caveat: the `nu = 0` control (|mean vy| up to 0.05, flip fraction 0.77) is not
  "absent" by this crude metric — its real slosh swamps it, so the original
  "absent with `nu = 0`" needs a detrended alternation measure (e.g.
  |v_k - (v_{k-1} + v_{k+1})/2| of the mean) to confirm; not yet done.
Impact is small while Morris is the opt-in alternative and the column stays
bounded. Videos in `scratchpad/hydroRecheck/` (session scratchpad).

## 15. CRKSPH on a lattice shock — blow-up RESOLVED 2026-09-30; residual and follow-ups open

The blow-up (a CRK artificial-viscosity regulariser `1e-7 h^2` added to a dimensionless `eta.eta`, unbounded `mu` on a
near-coincident approaching pair) is fixed and moved to [RESOLVED_PROBLEMS.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/RESOLVED_PROBLEMS.md)
with its mechanism, A/B and reproduction. What stays open:

**Residual (not a blow-up).** With a sharp same-lattice mass step the first light column is kicked forward within
four steps (0.56 m/s), the light columns then settle into an irregular spacing, and one pair of columns per
interface merges (coincident from t ~ 0.18 and stays, 20 pairs per interface, min spacing 0.0004 dx); equal-mass
sampling never does this (min spacing 0.6 dx). It does not hurt accuracy by the L1 measure (Sod 2D same-lattice
1.4e-2 vs equal-mass 1.9e-2 at t = 0.25, exact Riemann). The paper's Sod / triple point are equal-mass (Sod 3D:
"to maintain mass matching"), so this is an initial-condition property of our extra same-lattice preset.

**Follow-ups for the AV / limiter work.** (1) [2026-09-30: `C_l` = 2 tried on Gresho / Sod, worse on Gresho (+8 % -> +11.5 % KE at nx 64, +12.6 % -> +21.9 % at nx 96), 70 % less Sod ringing; kept at 1, to be revisited with the limiter, CRKSPH_LIMITER_PLAN note (b)] `C_l, C_q`: Frontiere Table D.1 makes them kernel-dependent
(mu scales with h): 7th-order B-spline, our default, `C_l = 2.0, C_q = 1.0`, Wendland `0.5 / 0.25`; our
`buildDefaultDiffusionParamsCRKSPH` uses 1 / 1 for every kernel (unverified whether `smooth = H/xi` equals the
paper's h for B7, CRKSPH_LIMITER_PLAN O2 is the same units question for the limiter). (2) The compressible dt is
acoustic only (`cfl h_min / (xi c_s)`), no approach/viscous term, so it cannot see a column closing (a smaller cfl
only hid the pile-up). (3) [2026-10-01: Gresho spin-up traced to an intrinsic, slowly converging pressure pump; the limiter default is now (1/n_h, 0.2/n_h); CRKSPH_LIMITER_PLAN notes (c)-(g)].


## 18. Video runs leak GPU memory in proportion to the per-pair state (CRKSPH 3D Sedov OOMs at nx 40)

**Mitigated 2026-10-07 (mechanism found; one follow-up open).** Not a leak and not the render-thread snapshots: a
3D run plots through matplotlib on the main thread, with no snapshots at all. Step / stage states (with CRK's
pair-sized `ap_ij` / `av_ij`) end up in **reference cycles**, which only Python's cycle collector frees. Without
plotting it frees them in time. With plotting, matplotlib's mathtext parser leaves ~10^5 cyclic objects per frame
(pyparsing exceptions holding traceback frames), the full collections get rarer, and the stranded states pile up.
Measured (CRK 3D Sedov nx 16, `scratchpad/memprobe.py` pattern): video 620 -> 2920 MB allocated in 60 steps
(sawtooth); no video flat 255 MB; video + `gc.collect()` per frame flat 255 MB; `gc.DEBUG_SAVEALL` showed 630 CUDA
tensors / 1.77 GB (`CompSPHState.ap_ij` / `av_ij`) in cyclic garbage after 14 frames. **Fix:**
`runner.collectFrameGarbage`, after every plotted frame: a collection only once allocated memory exceeds 1.5x
its post-collection baseline (+256 MB minimum); the allocator counter is host-side, so it costs nothing otherwise.
The same run then stays at 255-620 MB over 120 frames (a collection every ~20-30 frames). **Open (low priority):**
*which* reference closes the cycle around a stage state (a `DEBUG_SAVEALL` back-trace came up empty once; the
membership is timing-dependent). Breaking that cycle would make the guard unnecessary. **Confirmed at full scale
2026-10-08:** the AV sweep's `crkNone` / `crkCullenDehnen2010` 3D Sedov at nx 40 with video ran all 883 steps (before: OOM
near step 110). The text below is the original report.

Found 2026-10-01 re-taking the CRK AV baseline (`scripts/av_report.py --config crk --profile full`): `crkNone / sedov` (3D, nx 40, video on, velocity alarm drawing every step) went 8.5 -> 21.5 GB
allocated over 110 steps and hit CUDA OOM (the GPU is shared with other processes; ~28 GB free). Not the solver: the same run **without video** holds a flat 3.2 GB (nx 40; 1.4 GB at nx 30) over 160 steps. With
`plot=True, video=True, velocityAlarmPlotInterval=1` at nx 30 allocated memory grows ~56 MB per step (1.4 -> 6.7 GB in 120 steps), i.e. about one 15M-entry float array per drawn frame.
Suspect: `_RenderThread.submitFrame` (`runner/runner.py`) snapshots the state with `utils/cudaGraph._cloneState`, which clones **every** tensor attribute -- including the pair-sized `ap_ij` / `av_ij` / `f_ij` a CRK state carries (tens of
millions of entries in 3D) -- and something keeps the snapshots alive after the frame is drawn (the queue is capped at 2 pending, so a retained reference, not the queue, is the leak). Two independent fixes: clone only particle-sized tensors that
the plot hook reads, and find what retains the snapshot. Workaround: `--noVideo` for large 3D CRK runs (scalar metrics are unaffected). Not investigated beyond the measurement above (`scratchpad/sedmem.py` pattern: diagnostics hook printing
`torch.cuda.memory_allocated()`).

## 19. Compressible walls: a lattice wall gives way under strong compression at a curved wall's stagnation point

Found 2026-10-06 (COMPRESSIBLE_WALLS_PLAN.md, log of that date). `shockCylinder` (Mach 2 shock driven by a piston,
cylinder R = 15 dx, Monaghan): right through the first impact and the relaxation (stagnation pressure 0.80 p3, then
1.17x the steady value by t = 0.37) and the arrival of the second shock (the bow shock reflected off the piston, p* =
2.4 p3 at t = 0.40, which is the exact reflected value). Then the stagnation region compresses without bound (22 p3 by
t = 0.445) and fluid drives 9 spacings into the cylinder. `scripts/probe_cylinderFront.py`: at ~10x compression the
fluid spacing is ~0.3 of the wall lattice's, and fluid rows sit just *inside* the surface ((r - R) ~ -0.1 dx) exactly
half-way between wall rows, in coincident pairs -- the lattice wall's pressure field is bumpy at its own spacing and
the compressed fluid falls into the valleys. Ruled out: the exact mirror symmetry (an off-axis cylinder fails the
same), the wall rows' own kernel (`wallLatticeSupport on` fails the same; the fluid's own small kernel still sees the
valleys), the wall state (geometric normals, correct p*). Flat 2D walls hold under the same loading (channel without
the cylinder: max penetration 0.017 dx to t = 1); the 1D walls hold to 6x compression (shockReflection plateau 0.01%).
`bowShock` (Mach 3) likely shows the same mechanism, slower: standoff reaches Billig's by t ~ 0.3 then drifts to 1.15x
with ~18 rows inside the cylinder. CRKSPH on `shockCylinder` diverged at t = 0.16 (a run that predates the builder's
initial-h fix; not re-checked).

Principled routes (none tried): wall rows whose spacing follows the fluid's -- mirror ghosts rebuilt each step
(Spheral's reflecting nodes; planar exact, curved via the local tangent plane), or a mirror-point state (each wall row
takes the fluid state interpolated at its image `x - 2 d n`; fixes the deep-row states but not the gaps); or a
boundary-integral wall (semi-analytic, Ferrand et al. 2013), which has no gaps by construction. Cheaper and in the
same spirit: let a fluid-wall pair see the wall only through the wall's own (lattice) smoothing scale -- the wall is
discretised at its lattice spacing, so its pressure field should be smooth at that scale, not at the compressed
fluid's; that is a per-pair kernel choice inside the warp pair kernels (today one global `SupportScheme`). A finer
wall lattice only moves the threshold.

Tried 2026-10-06 (reverted): the per-pair route for Monaghan's pressure force only (fluid-fluid kernel-mean, fluid<-wall
`Scatter` with the lattice-floored wall h). Fewer rows end up inside the cylinder (32 vs 235 at t = 0.47) but the
stagnation pressure runs away at the same time (271 p3): the gap-filling is a symptom, not the whole cause. CompSPH and
CRKSPH get the first impact right (peak 1.04 / 0.95 p3, Monaghan 0.80) and then **fail in the same window** (CompSPH
runs away from t ~ 0.45, NaN at 0.497; CRKSPH NaN at 0.433). Monaghan at **twice the resolution** (nx 400) has the
same onset (19 p3 at t = 0.439 vs 22 p3 at 0.446 at nx 200), NaN at 0.483. So: scheme-independent and
resolution-independent, triggered by the second shock's arrival at the stagnation point -- the lattice-gap picture
alone does not explain a resolution-independent onset; the wall state at a compressed, curved stagnation point (the
Riemann p* on a gathered state that already contains the wall-compressed fluid) looked like the next suspect, but
with `wallRiemannState` off (plain Shepard wall state) the onset is the same (11 p3 at t = 0.444, penetration 9.5 dx
at t = 0.5, milder pressure peak). So neither the wall state, the wall kernel scale, the scheme nor the resolution
sets it; what is left is the stagnation-point flow itself against a lattice wall (particles jamming where the flow
should divide), which a per-row wall state cannot relieve -- pointing at the mirror-ghost / boundary-integral routes
above. Not done: a flat wall facing the same second shock (a channel end wall instead of the cylinder).


## 20. (resolved 2026-10-06 -- the support clamp is now wall-only; see RESOLVED_PROBLEMS.md)

## 21. (resolved 2026-10-06 -- Owen table fixed; support solver plan closed; see RESOLVED_PROBLEMS.md)

## 22. (resolved 2026-10-07 -- corrected velocity gradient: volume-weighted M, correction on the gradient index; see RESOLVED_PROBLEMS.md)

## 23. CompSPH + Rosswog (2020) switch: Sedov blows up at t = 0.056 (found 2026-10-09)

AV bake-off CompSPH cross-check (`results/av_bakeoff_2026-10-09/compSPH.log`, config `compRosswog`, case `sedov`):
|v|max 3.6e5 x the initial sound speed at step 122 (t = 0.056; the alarming particle sits at x = (8e-10, 8e-9, 5.55)), non-finite
velocities at step 123, `thermalEnergy` already negative (-1.2e10) at step 123, alphaMean 0.45. The same case with
`compNone`, `compCD` and `compWadsley` completes (shock radius error -4.9 % / -4.1 % / -3.7 %); the Monaghan
`rosswog2020` rows (fixed beta 2, limited, coupled) complete (-1.3 .. -1.5 %). Not yet known whether it is the switch's
cold-gas branch (a zero-sound-speed ambient medium in the trigger; compare the Sphenix 0/0 guard in AV_PLAN's Phase 5B build notes), CompSPH's own
viscosity form, or the point-source initial condition. Not investigated; the bake-off needs no fix for it (a
cross-check row). Evidence: `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/av/bakeoff_2026-10-09/report.md` (CompSPH section, `compRosswog` sedov `nan`).

## 24. Shifting curvature gate (`_curvatureGate`) takes the minimum over the raw Verlet list (found 2026-10-09)

Sun et al. 2019 Eq. (21) gates a surface particle by the minimum of `n_i . n_j` over its neighbours *within the support*. `modules/shifting/wrapper.py::_curvatureGate` reduces over
`adjacency.i / .j`, the raw Verlet list (pairs up to `verletScale` x support), so it gates more than the equation says. Measured in the analytic-boundary comparison (curvature gate on:
a few free-surface particles differ from a reference that gates inside the support; the difference is bounded by the largest shift of the gated particles). Fix: restrict the pairs to
`r <= support` before the reduction (a distance mask on `i, j`). Not changed: it alters the default shifting of every case.

## 25. `computeDeltaShiftWarp`: the tensile reference value is W(dx / kernelScale), not W(dx) (found 2026-10-09)

`modules/shifting/delta.py` evaluates `W_0` at `q = dx_ / hij` with `dx_ = (m / rho0)^(1/dim) / kernelScale`: the kernel at dx / kernelScale rather than at the particle spacing dx of Sun's law
(`[1 + R (W_ij / W(dx))^n]`). For Wendland C2 at h = 4 dx this is 3.7 % of the tensile term (the factor enters as `W_0^-4`). The analytic-wall shifting follows warpSPH's convention so the fluid and wall parts of the sum
are consistent. Decide whether this is intended.

## 26. Implicit shifting with boundary particles diverges: `computeImplicitShift` sums the mDBC ghost nodes into grad C (found 2026-10-09)

Dam break, `shiftScheme='implicit'`, boundary particles: the fastest particle reaches ~900 at 0.3 s; the same case with analytic walls is stable (it follows the analytic δ⁺ run to 1.1 %). The Michel and δ⁺ sums exclude the
ghost nodes (kind 2) through the operation mode; the implicit solve's grad C sum is the suspect (traced during the analytic-boundary work, mechanism not re-verified when this entry was written). Next step: run the
particle-wall implicit case with the ghost kind excluded from the grad C sum and compare.

## 27. Particle rigid bodies are not CUDA-graph capturable (found 2026-10-09)

`getTransformationMatrix` builds tensors from device scalars (`torch.tensor([[tensor, ...]])`) and `updateBodyParticlesWCSPH` indexes with boolean masks: both read the host, so a whole-step graph with particle
rigid bodies (moving walls, obstacles) cannot be captured. Analytic bodies are graphable (static ones; see ANALYTIC_BOUNDARIES_PLAN). Fix: device-side transformation matrix, index_select instead of boolean masks.

## 28. A failed CUDA-graph capture of the implicit shifting poisons the CUDA context (found 2026-10-09)

The implicit shifting solves with host-synchronising Krylov solvers; a capture of the step fails and leaves the context in an error state ("operation not supported on global/shared address space"); the eager fallback then
crashes. `_rhsIsGraphable` now refuses implicit / dynamic shifting up front (analytic-boundary change set), but any other host-synchronising module reached under capture has the same failure mode. A
capture-failure path that resets or avoids the poisoned context is open.

## 29. The graph's validation / re-capture executes the step more than once on a cloned state, but rigid-body tensors are shared (found 2026-10-09)

A moving rigid body is advanced extra times by the graph's validation and re-capture runs (the state is cloned, the body tensors are not). Only static bodies are graphed for that reason
(`schemes/weaklyCompressible/deltaSPH.py::_rhsIsGraphable`). Fix: clone the rigid-body tensors with the state during validation.

## 30. `test_threeWayShiftComparison_allRelaxTowardUniformDensity` fails inside a full-suite run, passes alone (found earlier, filed 2026-10-09)

`tests/test_implicitShiftingComparison.py`: the automatic and hand-built implicit shifting land at relative density-std 0.0145 vs 0.0083 after the outer loop (limit `0.1 x` the initial 0.0257, i.e. 0.0026 apart allowed, 0.0063 observed). Passes alone, on the working tree and on the tree before the 2026-10-09 wall-module changes (2 runs each); fails in full-suite order (seen 2026-10-09 with the wall-module slice; the upstreaming notes record one earlier failure of the same kind). User: it was flaky before, never investigated. Suspects, not checked: state shared across tests (module-level caches, the global torch precision / seed, a CUDA-graph or Verlet-list cache keyed on tensor addresses), or float32 atomics in the implicit solve (the same test family differs 1e-5 between identical runs, see `tests/test_analyticGraph.py`).

## 31. `omniIncompressible` with analytic walls: working on the dam break once the particle mass is omniSPH's; density-solve instability at free surfaces (found 2026-10-09)

What exists (EXPERIMENTAL, a `UserWarning` at run time, `runner.EXPERIMENTAL_ANALYTIC_WALL_SCHEMES`): `computeDensities(wall=)` (`+ wm int W dA`), `computeAlpha(wall=)` (`G` added to the vector sum), `omniIncompressible._divergence(wall=, bodyVelocity=)` and `_pressureAccel(wall=)` (mirrored `p_i^+` + clamped hydrostatic wall term = the delta+ `wallPressureAcceleration` with the switch fixed at +1), `calibrateAnalyticWallMass` (opt-in `calibrateWallMass=True`, from `calibrateRestDensity`: least-squares wall mass 0.941 at `sloshingTank` nx = 100 so the first rows measure `rho0`; **off by default, see below**), `sloshingTank --scheme omni --wallRepresentation analytic`. Verified (`tests/test_analyticOmni.py`, wall mass 1): the diagonal of the discrete operator equals `alpha` to 1.3 % on the first rows and 0.1 % in the bulk at nx = 100 (9 % on the first row at nx = 60: the true diagonal has `(A + 2G).(A + G)` where `alpha` has `|A + G|^2`, `A` the fluid's gradient sum; trying the true diagonal did not help). **The wall mass must stay 1:** fluid + wall are a partition of unity there (`sum_j V_j grad W_ij + G` = (0, 0.09) on the first row, |G| = 37) and not at 0.941 (2.2), where the diagonal is 12 % off, so the calibration of the wall *mass* is the wrong lever for the density offset; the position of the wall (a calibrated lattice) is the right one.

What fails (hydrostatic tank at rest, zero roll, nx = 100, `--nSteps 60`, particle walls vs analytic): particle walls max |v| 0.097; analytic max |v| 0.94 and growing, 17 particles through the floor (`y < 0`) by t = 0.12. First step with the wall mass at 1: initial first-row density 1.021, pressure 59 instead of 0.9. With the calibrated mass 0.941 (the run behind the numbers above) the first-step kick is 0.19 (particle walls 0.009) and the Jacobi iterates of the density solve oscillate on the first row (0.95 -> 0 -> 0.03 -> 0 ...) while the second row carries p = 2 against 0.8. Not the cause (each tried alone): the wall in the divergence solve, the hydrostatic term `A`, the wall term in `alpha`, the density-error part of the source (removed: still unstable), the diagonal's `G.(A + G)` term. The second row still measures 1.0088 with the calibrated wall mass: a continuum wall at `dx / 2` does not reproduce a lattice half-space to better than ~1 % on the rows 1-2 with one parameter.

**Calibrated lattice by the wall position (2026-10-09, `analyticTankBody(offset=)`, `sloshingTank` param `analyticWallOffset` in dx, default 0).** The wall continuum overweights the first rows against a lattice half-space by the midpoint-rule error of four cells per support: with the wall at the box, wall mass 1, nx = 100, rows 0..4 measure 1.0216, 1.0151, 1.0047, 1.0012, 1.0012 (bulk 1.0012); moving the wall outward by 0.06 / 0.08 / 0.10 dx gives row 0 = 1.0015 / 0.9949 / 0.9884 and row 1 = 1.0062 / 1.0034 / 1.0006, with `A + G` staying 0.3 - 1.3 (|G| 37). Hydrostatic tank, 60 steps: the first-step kick falls from 0.19 (offset 0) to 0.105 / 0.051 / 0.023 (0.06 / 0.08 / 0.10), but the run still grows afterwards (max |v| 0.61 / 1.17 / 0.90 at t = 0.12 s) and particles still go through the floor (14 / 10 / 17): the lattice calibration is necessary and not sufficient. Reference level: `DFSPH2D` itself (omni variant, calibrated lattice, `scripts/studies/dfsph_freesurface.py column --dx 0.009 --time 0.3`) is not quiet either: max |v| 0.215, KE peak 6.6e-4, pressure error 11 % of rho g H after 0.3 s.

**Dam break, root cause found (2026-10-09, `scripts/probe_omniAnalyticDambreak.py`, `scripts/probe_omniOracleTerms.py`, evidence `docs/analytic_boundaries/omni_dambreak_2026-10-09/`).** The earlier "stable and close to omniSPH" was wrong (frames: a hollow arch, owner's review) and is retracted. Term by term against `DFSPH2D` on the identical lattice every term of the analytic omni equals the oracle to <= 1e-5 (after the wall pressure acceleration was changed to omniSPH's own form, `wallPressureAccelerationOmni`: the delta+ form differed by density factors on the under-dense wall rows). The remaining difference was the **particle mass**: omniSPH's `V = pi r^2` is 0.9715 of the lattice cell (rest lattice rho 0.983, density solve inactive in the bulk); warpSPH's rho0 dx^2 (rest lattice 1.001) engages the density solve, whose relaxed Jacobi iteration is unstable on free-surface particles in both codes (p 57 after 61 iterations in `DFSPH2D`, 252 after 79 in warpSPH, same particle; the stopping criterion `mean(max(res, -1e-3))` fires at an arbitrary point of the growth). With mass 0.9715: dam break to t = 0.6 within a few percent of the compiled omniSPH (front 0.083 / 0.298 / 0.587 / 0.929 / 1.287 vs 0.081 / 0.303 / 0.587 / 0.918 / 1.289; mean height within 7 %), frames physical; the same mass fixes the boundary-particle `omniIncompressible` (front 5x too fast -> within 10-20 %); the hydrostatic tank no longer explodes (max |v| bounded 0.6, particle walls 0.15-0.38, `DFSPH2D` 0.2). Open: (1) the density-solve instability itself (a property of the omni iteration at rho >= rho0 free surfaces, both codes); (2) the mass convention (`calibrateRestDensity` normalises the bulk to 1, omniSPH does not) for the incompressible cases; (3) the analytic hydrostatic tank is noisier than particle walls (0.6 vs 0.15-0.38).

**Noise and wall penetration against the compiled omniSPH (owner's review of the videos, 2026-10-09; `scripts/probe_omniOmniSPHLattice.py`, both codes on omniSPH's exact lattice, t = 0.6).** The analytic omni is measurably rougher than the compiled omniSPH and lets particles into the wall: nearest-neighbour spacing irregularity (std / mean) 0.206 omniSPH, 0.229 `DFSPH2D`, 0.243 warpSPH; 5th percentile of the nearest-neighbour distance 0.00383 / 0.00337 / 0.00315 m; closest particle to a wall plane +0.29 / +0.16 / -0.04 dx and particles within 0.35 dx of a wall 6 / 41 / 39 (on the probe lattice at t = 0.55 the closest is 0.31 dx *through* the plane: the particle pushed into the left wall and carried up it at 0.6 m/s by the wall's hydrostatic term, `A_y` = -3.6 at 0.24 dx). `DFSPH2D` (same exact-integral wall, hydrostatic closure) shows the same wall behaviour, so it is the closure and not the port: omniSPH's walls are thick triangle slabs with a pressure extrapolated per triangle from the fluid neighbours (MLS), the analytic closure is hydrostatic (`p_b = p_i + a1 . y`) and mirrors `p_i^+`, which does not repel a particle with p = 0 (spray, free surface). Did not help: XSPH 1e-4 and boundary friction 5e-3 in `DFSPH2D` (irregularity 0.229 vs 0.227 without), 4 divergence iterations instead of 3 in warpSPH (0.235, wall minimum +0.06 dx). Candidates, not tried: the `linear` (MLS) wall pressure of `DFSPH2D` (its notes: 3 % worse front at t = 0.1 and it diverges in a long dam break), the no-penetration impulse of the delta+ analytic walls (`analyticNoPenShift`) in the omni step.

**Matched to the original analytic result (2026-10-09, `scripts/probe_omniMatchOriginal.py`; table and frames in `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/analytic_boundaries/omni_dambreak_2026-10-09/README.md`).** What the noise / wall-penetration above came from: the probe's setup, not the wall terms. With the boundaries repo's calibrated lattice (particle mass V', wall mass mu, wall plane 0.55 dx out, `lattice_calibration`), omniSPH's lattice, h = sqrt(20) r, and the **wall left out of the divergence solve** (omniSPH's convention; `schemeConfig.analyticWallInDivergence`, default False), warpSPH's analytic omni follows the boundaries repo's analytic result per particle to 0.03 dx at t = 0.05, 0.06 at 0.1, 0.45 at 0.2, 1.4 at 0.3 (chaos growth after that, the boundaries repo's own run drifts from the compiled omniSPH just as fast), and its noise / wall metrics equal theirs (spacing cv 0.217 vs 0.221, 26 particles within 0.35 dx of a wall vs 53, none isolated). Not yet in the library: the calibrated lattice itself (`lattice_calibration` is in the boundaries repo; warpSPH's dam break samples its own lattice, mass rho0 dx^2, wall at dx / 2), so every case still needs the particle mass / wall mass / wall plane set by hand; XSPH and boundary friction (omniSPH has them) are not in `omniIncompressible`. Next: port `lattice_calibration` (a small solve for V', mu and the wall distance of the rest lattice) so the analytic omni needs no hand-set numbers, then sloshing.

**Calibrated lattice ported, hydrostatic tank and English wedge (2026-10-09; `docs/analytic_boundaries/omni_calibrated_lattice_2026-10-09/`).** `latticeCalibration` (equal to the boundaries repo's to 6 digits) and `boundary/calibration.py` (particle mass, wall mass, wall planes of the tank; `calibratedLattice='auto'` in `dambreak` and `sloshingTank`) replace every hand-set number and the earlier `calibrateAnalyticWallMass` hack (removed). Dam break automatic: front within 1-13 % of the compiled omniSPH at t = 0.1 ... 0.5. Hydrostatic tank at n_h 2.57: max |v| 0.22 -> 0.088 (decaying), p / hydrostatic 1.017 (bulk), 1.024 (bottom rows). English wedge (analytic tank + analytic wedge): KE 1.4e-2 -> 1.9e-3, p / hydrostatic within 5.6 % rms at t = 4 s down to the wedge (0.989 within 3 dx); the boundary-particle omni on the same case does not settle (KE 2e-2, bulk p 0.46). **Still open: n_h = 4 (the sloshing default) is unstable (max |v| 2.0 by t = 0.5 s in the hydrostatic tank): the omni Jacobi iteration at the larger support.**

**n_h = 4 hydrostatic tank: cause found and fixed (2026-10-09).** The divergence solve left the wall out of the operator, the source and the pressure acceleration (omniSPH's convention) but `computeAlpha(wall=None)` *resolved* the wall (`None` = "take the scheme's wall"), so the diagonal carried `|A + G|^2` where the operator had `|A|^2`: a first-row alpha ~3x too small, a Jacobi step ~3x too large on the wall rows, an unstable iteration (divergence-solve pressures -6, -12, -56 within 6 steps, bottom-row particles driven into the floor at 0.76 m/s); worse with more iterations (4 iterations: 6.8 m/s), absent with 1. Found by setting omega separately per solve (divergence 0.2 stable, 0.3 not; the density solve was fine at 0.3). Fix: `resolveWall(..., wall=False)` is an explicit "no wall", the omni divergence solve passes it to `computeAlpha` (`tests/test_analyticOmni.py`: `test_explicit_no_wall_is_not_resolved`, `test_hydrostatic_tank_stays_quiet_at_either_support`). After the fix the tank at n_h = 4 holds: max |v| 0.16-0.21 over 300 steps (before: 1.96), p / hydrostatic 1.05 (bulk) / 1.08 (bottom rows); at n_h = 2.57 max |v| 0.15-0.25, p / hydrostatic 1.18 / 1.17 (the boundaries repo's DFSPH2D on a still column: max |v| 0.215, 11 % pressure error: the same level). The dam break match against the boundaries repo's analytic run is unchanged (0.03 / 0.06 / 0.44 / 1.4 dx at t = 0.05 / 0.1 / 0.2 / 0.3). What remains is the genuine Jacobi stability limit of the omni iteration, which tightens with the support: omega 0.5 is stable at n_h 2.57 (omniSPH's own value) but diverges at n_h 4, 0.4 grows slowly, 0.3 (the port's default) is fine. The sloshing results of the same day at n_h 2.57 were run before this fix (re-run below).

**Sloshing 7 s with the corrected omni (2026-10-09, `docs/analytic_boundaries/omni_sloshing_fixed_2026-10-09/`).** Analytic walls, nx 200, smoothed peaks against the measurement smoothed the same way (1.80 / 2.32 / 1.17 kPa): n_h 2.57: 1.90 / 2.22 / 3.08 kPa (+5 %, -4 %, +163 %), 10-52 ms early; n_h 4: 2.88 / 4.07 / 4.57 (n_h 4 is stable now); delta+ analytic: 4.55 / 5.04 / 4.84. All finish, frames physical. The peak scales with the support (n_h 4 = 1.5-1.8x n_h 2.57), the third impact overshoots in every run, all runs are early. The earlier statements of the day compared against the raw measured peaks (corrected in the READMEs).

Next (not done): the boundaries repo's `DFSPH2D` is the oracle (`~/dev/curvatureBoundaries/src/warpSPHBoundaries/sim/dfsph2d.py`): same lattice in both, compare `alpha`, the source, the wall acceleration and the iterates term by term; it works on this tank with its *calibrated lattice* (`lattice_calibration`: wall mass and the wall distance chosen together so rows 0 and 1 measure `rho0`, `box_lattice` places the fluid at that distance), which this port does not have: the fluid sits at `dx / 2` from the wall and only the wall mass is fitted.

## 32. Analytic boundaries: what the close-out left open (filed 2026-10-11, from ANALYTIC_BOUNDARIES_PLAN)

The plan ([../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/ANALYTIC_BOUNDARIES_PLAN.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/ANALYTIC_BOUNDARIES_PLAN.md)) is closed; these are its leftovers, none blocking. Evidence: `docs/analytic_boundaries/`.

* **`divergenceFree` Stokes disk oscillates** (balance / K std ~0.1 around a mean within ~4 % of the reference, at the oracle's n_h = 2.505), where the faithful `omniIncompressible` port is smooth (std 0.001). An inherent `divergenceFree` artifact: not the no-pen shift, not XSPH (`stage3_followup_2026-10-11/disk_ab_divfree.clean.txt`).
* **`iisph` / `dfsphReference` unreliable on a free surface** with or without analytic walls (still-tank peak velocity several times boundary particles'; `dfsphReference` NaN at n_h = 4); they keep the EXPERIMENTAL warning. `iisph` refuses moving bodies.
* **Sloshing** third-impact overshoot, early arrival and the n_h scaling of the peaks, and the omni Jacobi relaxation limit: accepted known DFSPH-style limitations (owner), see §31.
* **Closed cut-lattice Jacobi density solve** (closed Taylor-Couette outer torque ~0.89 on the cut lattice, shared with the oracle): a lattice/closure artifact.
* **Not ported:** ACSPH on analytic walls, the corner rig (oracle K/K_ref 0.968) and plain Couette between plates (never run), `cornerWedgeTables`, the alpha-weight tables, `exactHessian` with walls, 3D, body-fitted packing (`settle` / `pack`).
* **Undecided:** whether Morris viscosity + `complementMoments` becomes the default pairing for analytic walls (opt-in today).
* **Boundaries repo:** version 0.1.5 is on its `main`, no PyPI release made; its `dist/` is stale; empty `sim/`-type directories with `__pycache__` remain locally.

## 33. Performance leftovers (filed 2026-10-11, from SMALL_PROBLEM_PERFORMANCE)

The plan ([../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/SMALL_PROBLEM_PERFORMANCE.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/SMALL_PROBLEM_PERFORMANCE.md)) is retired: Marrone 3.1 nx 67 went 702 s -> 108.7 s (6.5x, bitwise) and performance is now checked on every run (CLAUDE.md). None of these blocks anything; they are measured candidates, in the plan's order (§5, §9, §10-§12):

- **GPU utilisation only ~40 % on average at these scales** (user, 2026-10-09, nvitop during the sloshing A/B). First measurement: `sloshingTank --scheme dfsph` nx 200, `divergenceFree`, 12.5 ms/step, `nvidia-smi` 22-29 %, one host core pegged: host-bound (launch overhead and host syncs, e.g. the solver's per-iteration convergence reads), not kernel-bound. Not profiled further. Reference: δ⁺ with particle walls, nx 200, ~50k particles, 70 001 steps in 1 200 s = 17 ms/step; the analytic-wall run is slower per step (its 2590 s wall time was inflated by a parallel GPU job, so the two are not comparable). Profile one full step before changing anything.
- **`finalize` (δ shifting + noPen shift), ~2.5-3 ms/step, eager.** Next: carry `dt` as a device scalar, hoist the Verlet check out of the shift loop, then graph it like the RHS.
- **ACSPH still ~187 ms/step** (was 2065), ~60x δ-SPH per step: the pseudo-time loop's convergence reads. It limits how fast the contact-line work (WALL_CONTACT_PLAN) can move. **2026-10-13 (user: ~25 % GPU alone, so launch-bound; dug into the same day):** two causes, both found. (1) `CaseSpec.cudaGraph` defaults to False and no probe set it, so every ACSPH run replayed nothing: ~260 launches per pseudo-iteration, eager. With it on (`probe_contactLine.py` now defaults `--cudaGraph`; direct `run()` calls must pass `cudaGraph=True`) the pseudo-iteration replays from a graph: Marrone 3.1 nx 70 to t = 2.45 with video + forensics, **1475 s -> 333 s, bitwise identical diagnostics**; early steps 111 -> 38 ms (GPU 23 -> 47 %). (2) After the first ceiling impact (t ~ 0.8-1.6) **the dual-time loop hits the 200-iteration cap almost every step** (eps_v stuck at -4.7 vs target -5; 175-192 mean iterations/step in t 1.0-1.4 vs 13-17 before): the rows holding eps_v up are a handful of ceiling riders that sit at the D5 bounce threshold (0.25 dx) -- the hard switch flips them between bounced and not from one pseudo-iteration to the next (`tilde v` 0.1-0.3 at |v| 0.2-1.4; top 10 rows carry 100 % of sum|tilde v|^2). Same resumed state: D5 hard 200 iterations, D5 off 12-16, D5 smooth ramp 13-16. `acParams.wallBounceRamp` (default 0 = the authors' hard switch in the config, but **0.5 and `cudaGraph` are the `dambreak` case's defaults since 2026-10-13, user**; 0.5 and 1.0 both reach t\* 9.9, 0 fliers, 0 penetrating, max penetration 0.41-0.46 dx vs 0.28) takes the full run to **175 s** (43.7 ms/step mean). Remaining per-step host cost with graphs: one eager pseudo-iteration + one re-capture every real step (~7 ms each; the graph is rebuilt per step because dtau, BDF coefficients, xPrev, adjacency and masks are baked in), the 17.6 replays/step at ~1 ms GPU each, `computeBoundaryVelocities` / detection / shifting / forensics, and ~60 s of video + export outside the loop. Capturing at iteration 0 instead of eager (saves ~7 ms) gave a **wrong** step 2 onwards (max |v| 0.126 vs 0.022): something in the eager first iteration is load-bearing for the capture; not pursued. A cross-step graph (per-step constants as device tensors) is the next lever, a bigger refactor.
- **Compiled glue** (`WARPSPHCORE_COMPILE_GLUE=1`, opt-in, not bitwise, 108.7 -> 101.4 s) needs a jittered batch before it can be default-on.
- **Verlet rebuild** (~15 ms every ~17 steps, eager with syncs), the **Sphenix / pressure-probe** transfers (one stacked device-to-host copy per step), the **video frame** cost (~3 ms/step at `plotInterval=20`; render once per frame, or pipe raw frames to ffmpeg).
- **Compressible schemes** (CRKSPH 12.6 ms/step at gresho nx 128, no whole-step graph; MFM / MFV would not be graph-capturable with the current closure solve): COMPRESSIBLE_SPH_PLAN X5 / E4.

## 34. Viscosity switch cost: Wadsley's 16 syncs per step, latency-bound detector kernels, torch-op relaxations (found 2026-10-14, micro-benchmark)

`scripts/microbench_switches.py` (skill `module-microbench`, evidence `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/microbench/switches_sod2d_CompSPH_2026-10-14.txt`): per-call and per-step (2 RK
stages) ops / warp launches / host syncs / host, wall and GPU time of every switch's terms, update and step hook, on `sod2d` CompSPH at N = 2.5k-10k.
Counts do not depend on N; times are for that GPU. What stands out (a switch is off by default for CompSPH, so none of this touches the default step):

* **Wadsley2017 terms: 8 host syncs per call = 16 per step -- FIXED 2026-10-14.** Sites were `Wadsley2017.py` `torch.bincount` + two `torch.segment_reduce(lengths=)` (the R neighbour average, Eq. 29) and
  `torch.linalg.pinv(M)` in `computeVelocityJacobian(corrected=True)`. Now `modules/shockCapturing/Wadsley2017/kernels.py`: a symmetric 1-3D pseudo-inverse (Jacobi on the zero-padded 3x3, torch's `dim * eps` rtol; the core's
  `pinv2x2` is a different policy -- identity below 4 neighbours, rcond 1e-6 -- and its 3x3 is unfinished, so it was not reused), a fused `V @ pinv(M)` launch, a per-particle kernel for n / D / |T| / D/|T| and a per-CSR-row kernel for R
  (deterministic, no atomics). Terms per call 127 ops / 8 syncs / 1.98 ms host -> 51 ops / 0 syncs / 0.96 ms; per step 283 ops, 16 syncs, 4.1 ms -> 131 ops, 0 syncs, 2.0 ms. The detector under `torch.cuda.set_sync_debug_mode('error')`
  passes; against the torch reference (`wadsleyDetectorReference`) a 60-step Wadsley run agrees to 1.7e-5 relative or better (float32). `computeVelocityJacobian` (gsph, Inutsuka, Wadsley) no longer syncs either; the torch path is kept
  for inputs that require grad. Tests: `tests/test_wadsleyKernels.py`; evidence `docs/microbench/wadsley_*`.
* **What is left in the Wadsley detector (2026-10-14, after the port; `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/microbench/wadsley_detector_before_after_2026-10-14.txt`): 22 ops, 6 launches, 0 syncs, 0.69 ms host per call.** Two findings on the way:
  (a) `warpSPHCore` `operations.py` and `coreOperations/wp_gradient.py` (also `crk/crk_wrapper.py`, `pinv/wp_pinv1x1.py`, unused there) imported `torch.profiler.record_function` AFTER the gated one, so every `warpOperation` /
  gradient call ran torch's C++ RecordFunction enter/exit (8 pairs = 16 ops per detector call, and a real host cost) although the gating (`WARPSPHCORE_PROFILING`) exists to avoid exactly that, and the call audit counted them as
  ops: every earlier ops/call figure of a section that calls `warpOperation` was inflated by 4 per call. Fixed in the core (4 import lines, uncommitted there). (b) Three per-call conversion copies (int32 row arrays to int64,
  bool periodic to int32) removed by taking the list's own dtypes in the kernel. What is left is the operator framework, not torch ops: a cProfile of 200 calls puts ~70 % of the host time in `launchOperator` (3 launches: two
  gradient operations and `computeM`) = autograd `Function.apply` + `stateAwareWarpFunction.forward` + `launch_kernel`, ~58 warp-array view lookups per call (`getCachedWarpArray` / `acquireView` / `from_torch`, 15 %), and
  `kernel.add_overload` / `get_signature` re-run on every launch of a generic (`Any`-typed) kernel (6 %); the new kernels are ~19 %. Candidate core items: a no-tape fast path in `launchOperator` that skips `Function.apply`
  when no input requires grad, an overload cache for generic kernels, and views cached per tensor. Left: the remaining ops are output allocations (5 `empty`, 3 `zeros`), 8 `view`s, 4 `detach`, and computeM's `neg`.
* **Host bound, not GPU bound, for every per-stage switch**: wall = host enqueue (sync-free, so the queue just fills). CullenHopkins costs 3.4 ms of host per step (282 ops: its *update* is 73 torch ops + 3 launches per stage),
  CullenDehnen 1.9 ms, ReadHayfield 2.5 ms, against ~6 ms for the whole eager sod2d step. Colagrossi / MorrisMonaghan / Rosswog2000 are 1 launch + ~25-48 ops. Rosswog2020 and Sphenix2022 are the cheap design
  (terms 0 ops, the step hook ~33 ops, 0 launches, 0 syncs).
* **Detector kernels whose GPU time does not scale with N** (Balsara terms 487 -> 522 us for 4x the particles, ReadHayfield 1.1 ms flat, CullenDehnen 392 -> 479 us) while Colagrossi / MM / Rosswog2000 scale (57 -> 118 us):
  these look latency bound (a long serial per-thread loop / low occupancy), the signature the multi-lane CompSPH kernels fixed (README docs/compsph_step 2.8). Not checked: whether they use the tiled `laneSum` path.
* Open: fold the Hopkins update's relaxation into one warp kernel; look at the Balsara / ReadHayfield / CullenDehnen kernels' lanes. Only the counts at N = 2.5k-10k were taken; re-take at 100k before judging the kernels.

## 35. The delta-SPH CUDA-graph right-hand side replayed a stale gravity direction in sloshingTank (found and FIXED 2026-10-14, delta-SPH sweep)

`sloshingTank` (`cudaGraph=True`) rolls gravity in the tank frame from a `postStep` hook that REPLACED `gravityConfig.direction` with a new tensor every step. The graphed right-hand side
(`graphRoute.graphedRHS`) captured the tensor it saw and kept replaying that address: graph vs eager runs of the same tank differed by 24-98 % in velocity (positions ~1e-5) from step 3 on, and
which way they differed depended on the allocator layout (removing one unused `.clone()` during the delta-SPH refactor changed the result of a graph run; eager was bitwise unaffected). It was
already there at `f1b5cc6` (start of the day); the existing graph tests (Marrone 3.1) never vary a config tensor. Found by taking bitwise baselines of every weakly compressible case before refactoring
`deltaSPH.py`, then bisecting (eager old == eager new; graph old != eager; direct graph-vs-eager comparison of the right-hand side; the Field view cache, warp allocations during capture and the stream
restore were ruled out). Fixes: the case updates the direction IN PLACE (`sloshingTank._applyRollGravity`), and the graph key now includes the direction tensor's address (`graphRoute.liveConfigKey`),
so a case that replaces it recaptures instead of replaying stale data. Test: `tests/test_deltaGraphSloshing.py` (fails with both fixes disabled). Open: any other config tensor read by address inside a graphed
step (none found: `dambreak` and the other graph cases set theirs once); a general guard (key the capture on every tensor attribute of the scheme config) is not done.

## 36. ACSPH Lobovsky local/native convergence gap (2026-10-27)

**Native viewer verified (2026-10-30):**26 CPU/seven GPU gates pass, including
daemon-on/off bitwise parity. Restarted baseline is registered, existing viewer
attached and numerical frames delivered. Long-run daemon default and pause-aware
watchdogs implemented; following transport/BDF rows register as they start.

**Viewer restart (2026-10-30, user):** previous Michel prefix through~0.147s
preserved; intentional restart with native daemon publication, not numerical
failure.26 CPU checks pass; daemon-on/off bitwise GPU gate precedes original-IC
long rows. New root .tmp/acsph-michel-live-2026-10-30/. Default long-run policy
is in CLAUDE.md; pause-aware external watchdogs retain normal viewer controls.


**Post-merge gates passed; Michel baseline running (2026-10-30):**22 CPU
checks and all6 serial3-step GPU preflights pass. Integrated oracle snapshot
matches retained accepted-fields endpoint bitwise; physical ICs identical;
actual graph capture/replay required; full-remap and BDF graph/eager snapshots
bitwise. GPU preflights total155.02s including output, not a throughput
benchmark. Full original-IC00-michel-baseline is now running;01 full p/v
transport and02 BDF correction follow serially to7641/1.530014s. Fresh runtime
pins969 frontend/Core/Integrators/Plotting files, checks all imports stay in
snapshot, and records integrated revisions. Old failed/held root untouched.
Live`.tmp/acsph-michel-transport-integrated-2026-10-30/status.json`.
No long-run result or default promotion yet.

**Post-integration resume (2026-10-30, user):** frontend8b58008/Core04e126e
integrated. Fresh969-file frontend/Core/Integrators/Plotting runtime pinned
under`.tmp/acsph-michel-transport-integrated-2026-10-30/`; old failed held root
preserved.22 CPU checks pass; GPU qualification underway before the three
Michel baseline/full p-v transport/BDF trajectories. Same physical controls,
original ICs and1.530014s target; no model promotion or guard relaxation.


**Integration checkpoint/hold (2026-10-30):** source ablation is terminal:
8 completed intermediate rows and1 motion-guard stop. Row09 P1 RMS4.991kPa,
P4 RMS4.390kPa,110 caps; full plateau/trim14.092/12.566kPa,48 caps. Michel
queue failed before timestepping on config-receipt enum serialization; the
working driver now uses the supported config schema with a regression test.
Failed frozen runtime preserved and explicitly held for user-requested clean
dev/MFM/core integration. No automatic restart; re-freeze/requalify afterwards.


**Michel controls implemented and queued (2026-10-30):** three frozen
original-IC rows to7641/1.530014s: static/direct/warmup Michel with BDF off;
+full pressure/velocity Taylor remap with BDF off; +existing generic BDF
correction. Shared difference-gradient operators preserve constants and full
velocity cross terms; no delta-SPH behavior/default change.21 focused CPU
checks pass, including existing compensated/BDF tests. Serial GPU preflights
(plumbing oracle, exact ICs, actual captured/replayed graphs, eager parity)
precede long rows, all after the current compatibility queue. Same physical
setup/native clocks/FP32/nu/closure/solve thresholds; video/watchdogs/checkpoints
and per-row pressure/KE/convergence/cost analysis. Results pending; explicit
candidate, not default promotion. [Trial](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/MICHEL_TRANSPORT_TRIAL_2026-10-30.md),
root`.tmp/acsph-michel-transport-2026-10-30/`.




**Intermediate ablation results (2026-10-30):** seven of nine new rows completed
7641 steps/1.530014s. Static geometry and direct accepted-field handoff leave
P1 late RMS near1.22kPa. First screening flag is source shift/history: RMS
1.219→2.325kPa, swing14.883→43.411kPa, caps6→20 (cap criterion).
Pressure remap→3.159kPa, velocity remap→5.540, warmup→2.772,
coordinated spatial operators→5.300. Row08 last-stage metric stopped after
7224/1.472653s: attempt7225 iteration9 motion2.256215mm exceeds existing
2.250000mm certificate; saved guard exception precedes process signal11.
No full-window score for this failed row. Row09 pressure-gate run still
advancing; plateau/trim attribution remains pending. Retained full endpoint
RMS14.092kPa. Completed new rows58.6–81.7min; solve362ms baseline→546ms
spatial block→660ms retained full endpoint over7641 steps. Coupled shift
needs subdivision/confirmation, not single-term blame or default promotion.
[Intermediate report](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/ABLATION_RESULTS_2026-10-30.md).

**Cumulative ablation active (2026-10-29, user):**11-stage ladder qualified,
9 serial original-IC intermediate runs launched to1.530014s. Prior consistent
solver/current reference endpoints reused after bitwise qualification;11CPU
checks and14 three-step GPU controls pass. Arithmetic/transport/warmup/metric/
pressure/plateau changes are separate; source shift/history and spatial
operator contracts are declared coupled blocks. Per-row adjacent pressure/
convergence/cost analysis flags the first notable jump. Frozen source, video,
watchdogs, late complete checkpoints; no boundary/default change or guard
waiver. The separate1.6375s cone stop remains unresolved. [Design](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/ABLATION_LADDER_2026-10-29.md).



**Historical comparison (2026-10-29, user):** prior full consistent-closure run
is a valid matched physical-IC/clock baseline. New reference port raises late
P1 swing23.0→232.3kPa and ringing RMS1.22→14.09kPa, common caps28→84,
recorded solve380→713ms. All older runs completed1.91842s; new guarded stop
remains distinct from demonstrated physical blow-up. Bulk lateKE tracks
native better (+0.11% versus+3.79%). Reference ringing is not a stability
qualification; keep old baseline/current explicit compatibility separately.
[Full comparison](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/HISTORICAL_COMPARISON_2026-10-29.md).



**Second guarded stop (2026-10-29):** repaired continuation accepted8395 total
steps to1.637500808s, then attempted8396 exceeded the surface-cone motion
certificate by0.437micrometers at iteration12. This does not establish actual
missing interactions; no guard waiver.356 steps remain, complete checkpoint
8300 retained, no physical run active. Partial comparison is being recovered;
full late amplitude claim remains unavailable. ACSPH_PLAN records details.



**Motion-stop cause established (2026-10-29):** step6489 is a false fixed0.5R
rejection: actual candidates include extra Verlet margin. Exact original-IC
failure replay, all-stage geometry checks and2/3/4R controls establish finite,
converged, fully covered trial. Repaired guard uses pair/cone/cached-bounce
budgets; bitwise old-failure and repaired-trial restart gates pass,18 tests,
no measured fixed-case cost regression. Qualified restart6488→8751 running;
dense dynGPUSPH completed. Late ringing/caps remain open (seen in early suffix).
Details: [motion report](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/MOTION_GUARD_2026-10-29.md), ACSPH_PLAN.


**Late-run guard blocker (2026-10-29):** warpSPH stopped after6488 accepted
steps/1.351960141s (3757s) when attempted step6489 exceeded the reference
solver's half-support candidate-motion contract. Last accepted state finite,
graphs active; failing trial state not captured. Needs reproduction/motion
diagnostics and safe candidate-list handling, not a removed check. dynGPUSPH
dense reference continues independently; late amplitude comparison incomplete.

**Late replays launched (2026-10-29, user):** source-pinned repaired warpSPH
FP32 then observed dynGPUSPH FP64, original ICs through1.70015s/8751steps,
serial GPU. Persistent queue `.tmp/acsph-late-ringing-2026-10-29/status.json`
includes video/watchdogs and automatic raw/amplitude-envelope/dynamics plots.
Late1.25–1.65s discrepancy remains unresolved until those results exist.
No new model/default or extra FP64 warpSPH branch; bounce/trim/precision
differences remain explicit. Initial replay/graph and analysis checks pass.

**Dense reference follow-up complete (2026-10-29, user):**2113 native steps
through0.46005s, every accepted post-shift probe, identical clocks and bitwise
saved-field reproduction. Native FP64 P1 peak36.53kPa/rebound−3.92kPa match
the timing of warpSPH FP32's35.92/−4.55kPa. The reference also spikes/rings;
old10ms curve missed the pulse. Dense-reference repair P1 RMSE2.620→0.522kPa;
all four improve. First peak has only2probe contributors. Bounce, precision
and trim differences remain explicit; no causal isolation/default promotion.
1821.95s /862.26msstep; physical invariants/video/probe gates pass. No queued
run. [Report](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/DYNGPUSPH_DENSE_PRESSURE_2026-10-29.md).

**Reference repair / first-pulse replay complete (2026-10-29):** corrected
static-wall path reaches2113 steps /0.460049714s,1194.08s /565.11msstep.
All graphs active;17 startup caps,2086 full-residual exits and10 trimmed exits.
934 frozen hashes verify;47 finite frames, fixed wall coordinates/zero wall
velocity, no wall crossing, constant membership/mass,213 decoded video frames.
Final FP64 fixed-operator/map gates and complete graph tensors pass. At the
matched endpoint KE error improves+0.277%→+0.0136%, mean-pressure error
−3.66%→−0.141%, pressure-field RMS52.9→32.3Pa. P1 spike persists/worsens
32.37→35.92kPa, rebound−1.32→−4.55kPa; shared-frame P1 RMSE187.5→504.7Pa
while P2–P4 improve. Static-wall reconstruction accounts for <0.5% of the
repaired P1 peak, so it is not the primary cause. Smooth bounce/source-angle
quirks remain explicit. Matched solve cost+44%, iterations+14.8%; performance
follow-up remains. Keep named reference mode; no generic-default promotion,
full-duration claim, or queued run. Source/evidence and remaining precision/
dense-reference-probe discriminator: docs/acsph/DYNGPUSPH_COMPARISON.md.

**Static-wall invariant follow-up (2026-10-29):** the first repaired replay
was stopped after2399 accepted steps (~0.497s): routine rigid-body finalization
reconstructs stationary walls and shifts18436rows by up to2.98e-8m in FP32.
Its first pulse still spikes (P1 36.09kPa, rebound-4.59kPa); preserve this
as a stopped control, not a completed qualification. The reference-only
finalizer now keeps wall geometry fixed and rejects moving bodies. New unit
regression passes; three-step graph/eager fields and static wall coordinates
are bitwise exact. A fresh IC replay is bounded at2113 native steps,
t=0.460049714s, sufficient for the first pulse and immediate ringing. Source
root `.tmp/acsph-parity-repair-static-2026-10-29`; shared boundaries unchanged.

**2026-10-29 repair checkpoint:** explicit static-2D compiled-reference path
now implements the audited active closures, support/moment policy, momentum
JST, warmup clock, stage timing and pressure/position stop metrics. Fixed FP64
operators and a complete first pseudo-map agree to roundoff; full FP32
three-step graph/eager snapshots agree bitwise. A bounded original-IC FP32
first-ring replay is running under `.tmp/acsph-parity-repair-2026-10-29`.
Ringing outcome remains pending. Smooth bounce0.5 and stable-ID trimmed norms
are explicit controls; source cohesion/angle discontinuities remain. No shared
boundary edits or full run. Details in ACSPH_PLAN and the source audit.

**2026-10-29 detailed audit:** the new named shift kernel passes identical-input
FP64 qualification, but its integrated caller supplies zero wall pressure and
mirrored wall velocity rather than closed pressure and physical wall velocity.
On fixed impact fields this changes remapped p by up to 403 Pa and a velocity
component by 0.0081 m/s. Remaining active gaps include the viscosity wall rule,
missing momentum JST, first-two pseudo-iteration warmup, pressure stopping gate,
support-quality lambda, and surface/closure timing. Fixed controls also expose
a finite 15 micrometre cutoff/cohesion jump in both precisions and invalid
antiparallel angle inputs. These do not establish the cause of trajectory
ringing. Earlier bounded replay remains partial alignment, not complete model
parity; correct functional gaps before a precision attribution. Production
AC-4 scaling and two configuration/timestep defects are recorded separately
in the [source audit](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/DYNGPUSPH_COMPARISON.md#2026-10-29--end-to-end-parity-and-precision-sensitivity-audit).
No numerical/default/shared-boundary edit or new physical run in this audit.

**2026-10-29 user stop:** comparison precision campaign cancelled while the
known model gap remains. Use explicit names: dynGPUSPH remaps pressure and
velocity after particle shifting; current warpSPH Lobovsky with volume ghosts,
ramp0.5 and consistent source-style wall velocity does not, and omits the
dynGPUSPH collision shift. Consistent wall velocity fixes the earlier~1s pulse
but late ringing remains unqualified. Supervisor/prefix stopped, pending
FP32/FP64 windows cancelled, qualification/partial data retained. No late FP64
comparison outcome and no automatic restart. Work/stop receipts in ACSPH_PLAN.

User stopped the optimized FP32 local replay after persistent 200-iteration
cap hits around t=0.84 s (reported epsilon_v around -5 versus -8 target),
while the native FP64 dynGPUSPH trajectory at the same ICs/timesteps mostly
converges. Treat this as a numerical/implementation gap, not ordinary runtime
cost. Native reference, partial local snapshots/diagnostics and frozen sources:
`.tmp/acsph-lobovsky-long-2026-10-27/`. Both replay and continuation supervisor
were stopped; no automatic full rerun is authorized by the stop.

**First cause isolated:** the comparison harness supplied a bare SDF vector
where ghost construction expects `(values, normals)`. Its `sdf(x)[0]` read the
first corner value and broadcast it, producing diagonal normals on flat walls.
At step56 one particle carried99.998% of the residual; graph/eager agree
bitwise. Same-input bounce off/smooth converged13 iterations; fixing the
harness tuple restores hard-bounce convergence13 vs200 at that step. Flat-wall
normal audit/regression tests added. Full stopped local trajectory is invalid
for solver ranking; later convergence and native corner/bounce parity remain
unqualified. No shared boundary or production numerical code changed.

**Corrected full comparison (2026-10-28):** user-authorized rerun completes
10,000 matched dt values through1.918419918 s. Bulk KE phase means agree within
0.2% early; endpoint local KE16.9% higher, later pressure structures differ.
Local2,748 caps versus142 native; first later cap468/t0.163517 is before opposite
wall impact and takes200 versus15 iterations. Capped steps consume80.46% of
local solve wall time; allsteps graphed. This establishes a remaining convergence
gap after the SDF repair without identifying its cause. Pressure extrema require
cadence/stage qualification:10 ms common frames miss narrow pulses in both runs;
raw native probes use an earlier RK state. No new physical runs or model changes
for this analysis. See docs/acsph/LOBOVSKY_RESULTS_2026-10-28.md.

**Step468 cause established (2026-10-28):** exact corrected prefix and fresh
FP32 replay are bitwise; two flat-bottom contact rows carry99.95065% of squared
position residual. The leading row cycles across0.25 dx. Hard bounce caps200
in both FP32 and promoted FP64; graph/eager bitwise in both, correct normals,
populated neighborhoods. Off/existing smooth ramp0.5 reach tolerance13; fluid
pressure changes66.1 Pa RMS while KE is nearly equal. Native stall-trigger
replay on this local sequence does not activate. No default/tolerance change.
See docs/acsph/STEP468_CONVERGENCE_2026-10-28.md. Broad later-cap attribution,
wall/pressure qualification and native-entry differences remain open. Additional
samples475/510/606 reproduce unchanged physical inputs and show hard200 versus
off/smooth13, graph/eager parity and one wall row dominating99.94–99.98%.
510/606 cross the threshold in period5/3 endpoint cycles;475 plateaus near it
without a demonstrated endpoint cycle. See docs/acsph/SPORADIC_CAPS_2026-10-28.md.
This connects isolated spikes to the known Marrone D5 problem but does not
classify the sustained late-impact blocks.

**Ramp trajectory qualification (2026-10-28):** full ramp0.5 has214 caps,
2.84x faster than hard, same early bulkKE (<0.5% native through1.35 s).
Late meanKE gap remains~6.8% in both local paths. Both local variants penetrate
~2.1dx before impact versus native0.134dx; native active collision shift is
missing locally (its BRPF acceleration is disabled). A short collision-only
control and exact smooth cap entries1707/1727 are in progress, sequential GPU.
Pressure remains unqualified: narrow first P1 peak36.8→51.2kPa despite broad
impulse−0.58%. See docs/acsph/RAMP_QUALIFICATION_2026-10-28.md.

**Shared initializer unit bug isolated (2026-10-28):** at rho1000 the ghost
constructor derives dx from physical mass, yielding31.62x the physical spacing
in2D. False corner normals extend centimetres across flat walls. Exact remaining
smooth caps1707/1727 converge200→13 when only their bounce normals are recomputed
with correct dx; original graph/eager/fresh reload allfive tensors bitwise.
Native collision-only200-step control also partially improves containment
(1.098→0.454dx at0.08024s, native0.134dx), with essentially unchanged KE.
All diagnostic GPU jobs finished. Shared boundary implementation remains
untouched; next fix volume-based initialization spacing with density-rescaling
geometry regression, then qualify impact/containment/pressure on corrected ICs.
This does not attribute all later caps or the late KE gap to a single cause.
See docs/acsph/RAMP_QUALIFICATION_2026-10-28.md.

Work lives in ACSPH_PLAN.md. Smooth-trajectory qualification is complete; next correct
the initializer spacing, then isolate the remaining native shifting/field-transport
differences. Earlier next-step wording retained below for context: next qualify
an explicitly named smooth-ramp trajectory and classify later cap rows using
per-particle position/momentum/pressure residuals, bounce activation and neighbour
support. Separate FP32/FP64, graph/eager, the hard position bounce (see §33),
and native stopping/truncated-residual semantics before changing a numerical
choice. Saved physical snapshots do not include full BDF/low-part history and
must not be described as exact restart checkpoints. The first cap cause is established; later-time behaviour remains unqualified.

## Resolved (details in [RESOLVED_PROBLEMS.md](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/RESOLVED_PROBLEMS.md); numbers kept so references stay valid)

- **§5** englishWedge concave-corner residual -- sign bug in the `fourtakas2019` hydrostatic correction, fixed `68a9a6d`; 2026-09-29 re-validation: keep the default combo.
- **§6** lattice-density kernel calibration -- `onResidual='raise'` path now tested (`tests/test_restDensityCalibration.py`); wiring the normalisation into every operator is deliberately not done (not worth it), documented on `SimulationConfig.calibrateNormalization`.
- **§7** missing shear-carrying laminar viscosity -- Morris (1997) term implemented, opt-in (`viscousTerm = morris1997`). Whether to make it the default for viscous no-slip cases is the user's call.
- **§10** runner divergence detection -- velocity alarm + probe stall defaults.
- **§11** `probe_contactLine` delta-SPH toys' pinned dt -- adaptive dt capped at the pinned acoustic Courant 0.3.
- **§12** render thread + grid-interpolated plots crashing CRKSPH cases -- plot hooks that run warp kernels stay on the loop thread.
- **§16** Monaghan viscous heating lacked the 1/2 -- fixed, `tests/test_monaghanEnergy.py`.
- **§17** Read-Hayfield entropy dissipation did not conserve energy -- Eq. (33) transcription error, fixed; pair loops moved to warp kernels (`wp_readHayfield.py`).
- **§18** Monaghan Sedov energy drift 5e-4 -- RK2 time-integration error, expected behaviour, converges at second order in dt.
- **§21** Owen adaptive support (frozen / over-grown h, 2D offset) -- the 2D/3D offset was a psi_H table bug (fixed, default); over-growth on the dense side of density jumps is accepted as a property of neighbour-count h; the wall-only clamp stays (../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/SUPPORT_SOLVER_PLAN.md).
- **§20** R&H Sod test failing since the support clamp 013a22f -- the clamp degrades smooth pure-fluid flow; now `supportVolumeClamp='walls'` by default (user, 2026-10-06): pure-fluid runs bit-identical to before 013a22f, walls keep the fix. Root cause open as §21.

See also: [[boundary-density-plan]], [[wcsph-deltasph-scheme-concerns]],
[[sph-symmetric-pressure-truncation-artifact]],
[[marrone31-truncation-artifact-vs-pst]], [[antuono-pressure-switch-bug]],
[[incompressible-plan-sequencing]].

**Extras and `divergenceFree` (2026-10-09, later; `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/analytic_boundaries/divfree_analytic_2026-10-09/README.md`).** MLS wall pressure (`analyticWallPressure='mls'`), `modules/xsph` (XSPH, boundary friction) ported against `DFSPH2D` term by term; the MLS closure is the noisier one (also in `DFSPH2D`: 4x the KE of the hydrostatic closure on a still column), so hydrostatic stays default. `divergenceFree` runs on analytic walls (still tank, dam break to omniSPH within 2 %, wedge, 7 s sloshing: peaks 2251 / 2660 / 3287 Pa at n_h 2.57, the third +181 %, 15-40 ms early; no spike train as with particle walls). Owner's note: the Jacobi relaxation limit is a known limitation of DFSPH-style Jacobi solvers and the early arrival improves with resolution; the third-impact overshoot and the n_h scaling of the peaks stay open here.

**Closed periodic cell around a cut-lattice cylinder (2026-10-09, stage 3 `stokesArray`).** A fluid that fills a periodic cell around an analytic disk (the lattice cut at the wall, no free surface) breaks the relaxed-Jacobi density solve of both incompressible loops: `omniIncompressible` runs away in the first step (256 iterations without converging, pressures 400+, |v| 3 m/s then inf), and `divergenceFree` (whose VD+PS shift of `finalize` runs the same solve) diverges at t = 3.5 s. The compatibility projection of the source (`closedDomain`) does not help (inf at once). What works is the oracle's closed-domain recipe: the compact CG projection with no density solve and the fixed shift (`closedPreset`: omni K / K_SA = 1.0035 at n = 48, load / force 0.9992) or the compact projection with `densitySolve=False`; the periodic channel, which is also closed, runs on Jacobi because its lattice is calibrated to the plates (uniform density to 4e-4). A cause for the cut lattice was not isolated (initial summation density 1.00 - 1.014, uniform 1.0026 in the far field; the lattice positions near the disk are displaced by up to 0.3 dx from the cell-centre lattice by the sampler). Open: whether the Jacobi density solve is only unstable for an incompatible (non-zero mean) closed source, and why `closedDomain` makes it worse.
