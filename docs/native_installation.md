# Native installation

Warp is an optional reference dependency. The default runtime remains Warp;
install the `warp` extra when using that runtime or its plotting integration.
For the declared native matrix, install current matching stack versions and
select native execution before importing them:

```bash
pip install 'warpSPH[native,boundaries]' 'warpSPHBoundaries[native]'
export WARPSPHCORE_BACKEND=native
export WARPSPHCORE_OPERATORS=native
export WARPSPH_FRONTEND_OPERATORS=native
export WARPSPHBOUNDARIES_BACKEND=native
```

Source/native-JIT wheels include C++/CUDA sources. Their first native operation
requires a compatible compiler, Ninja and Torch >=2.10; CUDA also requires its
matching toolkit. `WARPSPHCORE_NATIVE_BUILD=cpu` selects a CPU-only build;
`gpu` selects CUDA/ROCm for core/frontend. Boundary builds use
`WARPSPHBOUNDARIES_NATIVE_BUILD=cpu` or `cuda`. Set
`TORCH_CUDA_ARCH_LIST` explicitly for reproducible CUDA builds. These settings
select execution and compilation, without changing numerical defaults.

The maintained validation path creates an isolated venv, builds and normally
installs four stack wheels, resolves an allowlisted offline dependency graph,
runs `pip check`, verifies installed imports and the absence of Warp, then runs
complete simulations and lifecycle fixtures with a fresh extension cache:

```bash
python scripts/validation/native_install_no_warp.py \
  --core /path/to/warpSPHCore --integrators /path/to/warpSPHIntegrators \
  --boundaries /path/to/curvatureBoundaries \
  --output /tmp/native-stack-cpu --device cpu
# Run separately for CUDA, coordinating with other GPU jobs:
TORCH_CUDA_ARCH_LIST=12.0 python scripts/validation/native_install_no_warp.py \
  --core /path/to/warpSPHCore --integrators /path/to/warpSPHIntegrators \
  --boundaries /path/to/curvatureBoundaries \
  --output /tmp/native-stack-cuda --device cuda:0 \
  --gpu-lock /tmp/warpsph-gpu-coordination/gpu.lock
```

The dependency packages must already be installed in the invoking interpreter.
The isolated environment shares only their explicitly resolved distribution files;
it admits no system site-packages, editable installs or source PYTHONPATH.
Stack packages themselves are installed from freshly built wheels. CPU and CUDA
receipts, wheel/library hashes and actual dispatch remain separate evidence.

Source import rejection, complete-run kernel-launch rejection and installation
without Warp are independent gates. See [the source lifecycle matrix](native_runtime_grid_lifecycle_2026_11_09.md)
for supported routes and the inherited CUDA FP32 Monaghan standard-checkpoint
history limitation. ACSPH/dynGPUSPH, legacy full-channel tables, meshless AD and
solve-level adjoints remain outside this matrix. Optional visualization and all
legacy case combinations are not implied by a headless run.

## Qualification — 9 November 2026

CPU installation without Warp is qualified in FP32/FP64: 49 passes and two
expected skips each, including complete 2D/3D periodic, sampled/modern analytic
walls, fixed-support grid, managed and standard checkpoints, body-pose restore,
final H5 and real installed CLI help. Both source/native-JIT wheels and their
native libraries are built fresh under isolated installed paths. The ordinary
offline pip resolver and pip check pass with 102 explicitly resolved shared
dependencies, no system site-packages/editables/source PYTHONPATH and no Warp
package. Import origins resolve inside the venv; actual C++ dispatch is observed.
CUDA installation is still compiling separately; this CPU gate does not certify it.

Initial harness failure and repaired complete-run receipts are retained in
frontend-native-installed-cpu-20261109-r1. Four wheel product payloads are checked
byte-for-byte against the installed files. No import blocker substitutes for
physical Warp absence in this installation gate.
