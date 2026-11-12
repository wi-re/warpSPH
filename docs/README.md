# warpSPH documentation

## Configure and run

- [Simulation configuration](CONFIGURATION.md) and [case catalogue](configuration/README.md)
- [Execution and compute settings](compute/README.md), [neighbour search](compute-neighbor-search.md)
- [Native installation](native_installation.md), [operator selection](native_frontend_operators.md), [acceptance workflow](native_backend_acceptance.md)
- [Fluid comparison tools](fluid_matrix/README.md) and [compressible comparison tools](compressible_matrix/README.md)

## Methods and contracts

- [Analytic walls and precision](analytic-boundaries.md)
- [IISPH](incompressible/IISPH.md), [DFSPH](incompressible/DFSPH.md), [migration](incompressible/MIGRATION.md), [sampling recovery](incompressible/SAMPLING_RECOVERY.md), [experimental pressure boundaries](incompressible/PRESSURE_BOUNDARIES.md)
- [ACSPH paper equations](acsph/PAPER_EQUATIONS.md), [source comparison](acsph/DYNGPUSPH_COMPARISON.md), [reference presets](acsph/REFERENCE_PRESETS.md)
- [Meshless initialization and boundaries](meshless.md), [pressure-based SPH](pesph.md), [driven turbulence](driven_turbulence.md)
- [Thermal transport](thermal_transport_scaffolding.md), [MHD scaffolding](mhd_scaffolding.md)
- [Chunked distributed support](chunked_distributed_support.md), [Morton stepping](particle_layout/morton-stepper.md), [continuation](particle_layout/continuation.md), [restart inputs](particle_layout/restart-inputs.md), [persistence](particle_layout/persistence.md), [distributed ownership](particle_layout/distributed.md), [native layouts](particle_layout/native-solvers.md), [stage preparation](particle_layout/stage-preparation.md)
- [Linear solvers](linalg/SOLVER_INVENTORY.md), [implicit shifting operators](regression/implicit_shifting_operator_choice.md), [implementation lessons](LESSONS_LEARNED.md)

## Contributing

Use [focused native checks](native_test_selection.md). [Development artifacts](development-artifacts.md) defines where research and run output belong. Current priorities and decisions live in [PLANS.md](../PLANS.md).
