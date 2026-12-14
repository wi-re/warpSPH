# Reference Flow Lab

A local workspace for two 1D compressible benchmarks. The same viewer opens
the bundled runs, plots accepted frames from a new simulation, and evaluates
an exported trajectory. Use a compatible installed warpSPH stack. The
generator records the actual frontend, Core and Integrators versions selected
by Python, along with the effective simulation and solver configurations.

## Open the lab

From the repository root in the warpSPH Python environment:

```bash
python datagen/reference1d/app.py serve
```

Open [Reference Flow Lab](http://127.0.0.1:8769/). Choose a benchmark, use **Play**
or scrub through the accepted times, switch between density, velocity and
pressure, and toggle the analytic overlay. The Sod plot shows the physical
waves on the right half of the mirrored box. The acoustics plots subtract the
ambient density and pressure so that the small perturbations are visible.

With **Launch simulation**, choose a scheme, resolution, duration, device and
precision. The local server runs one job at a time, streams the accepted
frames into the viewer and keeps the output and log in
`export/reference1d/<job-id>/`. Use **View run** to return to its latest frame
after inspecting a sample. Use **Download trajectory JSON** to save the source
data. **Open trajectory** scores a compatible JSON file locally using the same
evaluator as the command line. The server listens on loopback.

## Generate and score a trajectory

```bash
python datagen/reference1d/generate.py acoustics --scheme CRKSPH --output acoustics.json
python datagen/reference1d/generate.py sod --scheme CompSPH --output sod.json
python datagen/reference1d/app.py evaluate acoustics.json
python datagen/reference1d/app.py evaluate sod.json
```

Both commands default to CPU and Float64. The generator also accepts
`--nx`, `--duration`, `--frames`, `--device cuda:0` and `--precision float32`.
Use a `.json.gz` output for compressed storage and CLI evaluation. Downloaded
JSON can be opened directly in the browser. Launch options select numerical
presets for comparison. Qualify each scheme and configuration before using it
as a reference.

## Benchmark data and scores

| Case | Physical setup | Primary score |
|---|---|---|
| Linear acoustics | Periodic length 1, right-going linear ideal-gas mode, γ=5/3, ρ₀=1, cₛ=1, wavelength 1 and pressure amplitude 0.001. Use the existing analytic-mass initialization with EOS-consistent particle energies. | Volume-weighted velocity L1 divided by the prescribed velocity amplitude, A/(ρ₀cₛ). |
| Sod shock tube | Mirrored periodic box x∈[−1, 1), ideal-gas γ=1.4, diaphragm x=0.5 on the scored half, states (ρ, p, v) of (1, 1, 0) and (0.125, 0.1, 0). | Volume-weighted density L1 on x∈[0, 1] before the exact waves meet their periodic or mirrored partners, t≈0.2854 for this setup. |

The evaluator computes the analytic solution from the declared initial
conditions, including a fresh Sod Riemann solve. It samples at the actual
particle positions and weights by m/ρ. It reports per-frame density, velocity
and pressure L1, mass and energy drift and absolute momentum change. The JSON
summary reports the last scored **non-initial** frame. Later Sod frames may
remain visualizable, with their analytic metrics absent. The acoustics reference
is the linearized solution, valid at small amplitude. One numerical sample per
case illustrates the workflow. Refinement and cross-scheme acceptance are
separate studies.

The versioned `warpsph-reference-1d/v1` format carries:

- **Identity and conditions** in `metadata`, including the case, scheme,
  nondimensional domain and periodicity, EOS, physical initial parameters,
  seed, requested and resolved solver configuration, runtime provenance, and
  completion status for generated runs.
- **Sampled initial state** in `frames[0]` at t=0 and step 0, plus material and
  kind arrays and available scheme-specific initialization fields in
  `metadata.initialSolverFields`. Each row follows the same unique
  `particleIds` roster throughout.
- **Accepted observations** in `frames`, including time, step, unwrapped x,
  velocity, density, pressure, mass, support and specific internal energy. The
  reader wraps positions for plotting and scoring. The generator samples on
  the first accepted step at or beyond each output target and keeps the exact
  initial and final states.

These are evaluation trajectories. The normal runner's state checkpoints
remain the format for integrator restart.

## Bundled examples

The bundled samples contain 37 frames each, including the true initial state.

| Sample | Solver | Particles | Steps | End time | Final score |
|---|---|---:|---:|---:|---:|
| Acoustics | CRKSPH, Float64 | 128 | 512 | 1 | 0.007166 |
| Sod | CompSPH, Float64 | 288 | 159 | 0.15 | 0.009055 |
