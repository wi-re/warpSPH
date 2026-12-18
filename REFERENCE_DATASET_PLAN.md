# Reference dataset for solver verification and model training

Index in [PLANS.md](PLANS.md) · Opened 3 December 2026

Build a compact solver verification suite and a collection of independently
usable training datasets. A reference is qualified for a specific physical
problem, solver preset, observable and time window. A runnable case, a finished
trajectory and an accurate reference are separate milestones.

## Project decisions

- **3 December 2026, user direction.** Cover cases that verify solver
  capability and provide diverse learning data. Partition training by physics
  and numerical approach. Use the promising teaser runs to inform the plan.
  Keep the initial project overview local and Git-ignored.
- **3 December 2026, sequencing.** Start with cross-scheme consistency for
  compressible flow without solid walls or driven boundary bands. Use 1D
  analytic controls and expand the reproducible 2D suite before transferring
  selected cases to 3D. Continue periodic driven turbulence as a qualification
  track. Add free surfaces and compressible wall cases through their own gates.

## Deliverables

| Product | Contents |
|---|---|
| Solver verification suite | Exact benchmark identities, normalized references, predeclared metrics and thresholds, reproducible fixtures, and a case × preset evidence matrix. Compare eligible presets on the shared core. Retain one accepted reference trajectory per benchmark initially, with comparisons and failed rows attached. |
| Training collections | Separate manifests and loaders per task family, with whole-trajectory train, validation and held-out test partitions. Regime parameters and numerical realization are explicit. |
| Run evidence | Immutable native-precision source states and manifests, minimal restart checkpoints, diagnostics, costs, previews, and retained failures. A versioned training export points back to each parent run. |

## First candidate collections

| Collection | Verification anchors | Training variation and holdouts |
|---|---|---|
| Compressible SPH shocks and contacts | Linear wave, Sod and Sedov for acoustic accuracy, shock speed/profile and radial symmetry. Two-gas Sod for pressure-equilibrium contact and EOS. | CRKSPH triple point and smooth KH. Vary strength, density ratio, interface thickness and perturbation. Hold out a full regime band or geometry alongside independent in-range realizations. Treat GSPH, PESPH and other dissipation presets as explicit variants. |
| Meshless compressible fluxes | MFM and MFV Sod, Gresho, periodic pressure-equilibrium contact and seeded KH on the shared core. FP64 Noh and planar Kidder remain separate boundary-protocol controls. | Start periodic shock and contact sweeps after verifying conserved-state export and mass semantics. Maintain distinct MFM and MFV cohorts. |
| Weakly compressible free surface | Sampled-wall hydrostatic column, Marrone dam break and SPHERIC sloshing. Score wet-front/interface motion, pressure where validated, density and penetration. | Vary fill, obstacle position/shape and forcing. Hold out whole geometry families and forcing bands. Record sound speed/Mach, wall closure and shifting. |
| Low-Mach vortical flow and projection | Taylor–Green and shear decay with analytic velocity fields. Pressure/residual validation per solver and independent gauge-aware metrics. | Seeded periodic random-flow decay and, later, qualified bounded flow. Export δ-SPH, ACSPH and native projection as separate solver cohorts. A bounded-flow extension needs wall and load checks. |
| Driven compressible turbulence | Matched forcing, thermal and energy budgets, spectra and stationarity checks. | Develop a bounded 2D qualification study. Admit transient windows as a distinct task if they qualify. Stationary production requires ensemble and resolution evidence. [Turbulence plan](DRIVEN_TURBULENCE_PLAN.md) |

The exact verification fixtures can be reserved entirely for solver tests. Model
test examples come from held-out trajectories and parameter or geometry groups
within each collection. Include both unseen realizations drawn from the training
range and a separately scored extrapolation split. Group reruns, restarts,
refinements and cross-scheme versions of the same underlying setup before
splitting, then fit normalization on training data only.

## Wall-free compressible benchmark sequence

Use the existing [compressible matrix](docs/compressible_matrix/README.md) to
inventory Monaghan, CompSPH, CRKSPH, PESPH, GSPH, InutsukaGSPH, MFM and MFV.
Start with established presets for the eligible cases. Record explicit
unsupported and failed cells. Match the continuum initial state, EOS, domain,
resolution ladder, comparison times and metrics. Record any scheme-specific
sampling, pressure-balanced energy initialization, kernel/support, dissipation
and timestep policy. Compare errors to independent references and measure how
they change under refinement. Report noise and numerical dissipation alongside
conservation and cost.

| Order | Cases | Measurements |
|---|---|---|
| Analytic controls | 1D linear acoustic wave and Sod before seam interaction | Acoustic phase and amplitude error, shock/contact positions, density and pressure profiles, positivity and conservation. |
| 2D smooth and material controls | Periodic Gresho and static then advected pressure-equilibrium contact | Tangential velocity error and kinetic energy drift, contact pressure error, spurious acceleration and advection sensitivity. Use a common EOS for the first contact comparison, then add two-gas variants for applicable presets. |
| 2D shear and shock interactions | One precisely seeded McNally/Hopkins KH case and an uncontaminated 2D Sedov window. Add triple point as an extension. | KH seeded-mode growth and mixing over declared windows, Sedov shock radius, symmetry, profile and energy. Track shock/contact geometry and material transport for triple point. |
| 3D transfer | Small 3D Sedov and seeded shear pilots once their 2D diagnostics and storage contracts work | Check new sampling, mode content, resolved scales, memory and throughput before extending the campaign. |

[Hopkins §4.2.3 and §4.4.1](https://arxiv.org/pdf/1409.7395) supply the
Gresho and seeded 2D KH comparisons. The local matrix's smooth-density toggle
uses a Frontiere variant. Verify the published IC before calling it a McNally
reproduction. If the methods can match explicit transport, use
[Lecoanet et al.](https://arxiv.org/abs/1509.03630) for an independent nonlinear
KH reference with smooth initial profiles and converged tracer fields. The
Hopkins Rayleigh–Taylor reproduction belongs to a later stage because its
vertical ends are reflecting with fixed particle bands.

## Driven turbulence and bow shock

- **Turbulence.** Reanalyze the retained 2D cohorts before buying more runtime.
  Use a single declared subsonic preset for the first follow-up. Pair identical
  forcing realizations across resolutions and use independent seeds to estimate
  variability. Track box-mode energy, spectra and fluxes, Mach and density
  statistics, forcing/cooling power and window uncertainty. Compare physical
  windows with enough decorrelated samples and record cost per unit of simulated
  time. Hopkins §4.4.4 reported an inverse cascade under small-scale 2D
  driving. Test scale separation and keep any explicit large-scale sink as a
  separately budgeted physical variant. Use the paper's 3D isothermal subsonic
  setup to define a later inexpensive bridge. The current finite-time cooling
  setup remains a distinct model. [Hopkins §4.4.4](https://arxiv.org/pdf/1409.7395)
- **Bow shock.** The current moving-cylinder case uses sampled walls and a
  finite closed box in the gas frame. First qualify the curved-wall closure
  and window against stand-off distance, stagnation pressure, penetration and
  prescribed-body work. Sustained flow past a stationary cylinder also needs
  qualified inflow/outflow and tests for wake and reflection contamination.
  [Bow-shock case](src/warpSPH/cases/compressibleWalls/bowShock.py) ·
  [Compressible walls](COMPRESSIBLE_WALLS_PLAN.md)

## Qualification and delivery

1. **Inventory and select.** Freeze frontend and dependency revisions. Reconcile
   registered cases, case-declared presets and actual runtime routes. Record
   dimensions, wall/periodicity, initialization, EOS, backend/precision and
   evidence level for each proposed row. Reuse the compressible and classic-fluid
   matrices and the Cases paper studies. Record an explicit reason for each
   deferred, failed or unsupported row.
2. **Specify the verification contract.** For each pilot choose the exact
   analytic, experimental or independent resolved reference, its comparison
   interval, observables and thresholds before choosing a production setting.
   Compare a spatial refinement ladder and a tighter timestep at fixed
   resolution. Check positivity/EOS, conservation or source-adjusted budgets,
   accuracy and dissipation/entropy as applicable. Use observable-specific
   acceptance, including wall penetration, pressure/load error and projection
   residuals/caps where relevant. Approve a finite window and field list for
   each accepted use. Verify numerical model changes against the paper and
   applicable reference code under the repository's numerical rules.
3. **Deliver a small end-to-end pilot.** Reuse the runner, HDF5 and existing
   read/continuation paths. Store the initial condition and actual accepted
   physical times with stable IDs, units and field-role metadata. Keep
   high-fidelity reference trajectories and measured metrics beside separate
   optional model views. Measure bytes/frame, cost per accepted trajectory and
   loader throughput at realistic cadence. Verify a round trip, restart from a
   full checkpoint, manifest checksums and zero group overlap across splits.
   Check decoded videos alongside scalar diagnostics.
4. **Scale per collection.** Set ranges, sample counts and cost from pilot
   acceptance yield, regime coverage and learning curves. Run sequential GPU
   jobs per device using repository progress/guard/video and Remote registration
   rules. Keep source/config hashes, failed and interrupted attempts and
   wall/step timings. Each release ships a split manifest, field/schema version,
   diagnostic report and reproducible loader. Storage and compute budgets,
   final thresholds and public release remain open.

## Next step

The [Reference Flow Lab](datagen/reference1d/README.md) demonstrates the two
1D controls through reproducible generation, live accepted-frame viewing,
explicit initial state and analytic evaluation for uploaded trajectories. The
CPU Float64 examples reach t=1 for CRKSPH acoustics and t=0.15 for CompSPH Sod.
They demonstrate the data workflow and establish two recorded sample scores.

On 18 December 2026, both packaged samples passed evaluation, with final
scores of 0.00716645 for acoustics and 0.00905467 for Sod. All three
trajectory tests passed. Before regenerating the examples, review the
[generator](datagen/reference1d/generate.py) against the repository run rules.
It currently disables video and progress in its runner configuration.

Use the lab's setups to build the core comparison manifest across eligible
schemes and refinement levels. Add Gresho, pressure-equilibrium contact, seeded
2D KH and 2D Sedov after selecting their exact setups and comparison windows.
The private overview lives under `reports/reference-dataset/index.md` in the
primary checkout.
