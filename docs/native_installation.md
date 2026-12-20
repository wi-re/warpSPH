# Native installation

The default runtime is Warp. For a native source-stack check, use matching
Core, Integrators and frontend release checkouts as in the
[source installation guide](../README.md#install). The stack requires Python
3.11 or newer and PyTorch 2.10 or newer.
Use the validation command below to build and verify the wheel combination
before depending on it as a native installation.

From the parent of the matching checkouts, the native editable installation
and selectors are:

```bash
python -m pip install -e "./warpSPHCore[native]" -e ./warpSPHIntegrators \
    -e "./warpSPH[native]"
export WARPSPHCORE_BACKEND=native
export WARPSPHCORE_OPERATORS=native
export WARPSPH_FRONTEND_OPERATORS=native
```

Set the selectors before importing the packages. In the Stage 1 source checks
with Python 3.13.14, the public import probe passed in FP32 and FP64 with
Warp imports blocked. The native CPU `sod` and `tgv-wc` configuration checks
also passed with Warp and curvatureBoundaries imports blocked. Use the
separate wheel validation below to qualify kernel builds and trajectories.

When sampling the Sod initial state without Warp, set
`simulation.neighborBackend` to `native` or pass `--neighborBackend native`
on the CLI. The value `auto` follows the Core operator backend and also
selects native search with the selectors above. Leaving the value unset or
`null` selects Warp search even with native operators.

Source/native-JIT wheels include C++/CUDA sources. Their first native operation
requires a compatible compiler, Ninja and Torch >=2.10; CUDA also requires its
matching toolkit. `WARPSPHCORE_NATIVE_BUILD=cpu` selects a CPU-only build;
`gpu` selects CUDA/ROCm for core/frontend. Set
`TORCH_CUDA_ARCH_LIST` explicitly for reproducible CUDA builds. These settings
select execution and compilation, without changing numerical defaults.

The maintained validation path creates an isolated venv, builds and normally
installs three stack wheels, resolves an allowlisted offline dependency graph,
runs `pip check`, verifies installed imports and the absence of Warp, then runs
complete simulations and lifecycle fixtures with a fresh extension cache:

```bash
python scripts/validation/native_install_no_warp.py \
  --core /path/to/warpSPHCore --integrators /path/to/warpSPHIntegrators \
  --output /tmp/native-stack-cpu --device cpu
# Run separately for CUDA, coordinating with other GPU jobs:
TORCH_CUDA_ARCH_LIST=12.0 python scripts/validation/native_install_no_warp.py \
  --core /path/to/warpSPHCore --integrators /path/to/warpSPHIntegrators \
  --output /tmp/native-stack-cuda --device cuda:0 \
  --gpu-lock /tmp/warpsph-gpu-coordination/gpu.lock
```

The dependency packages must already be installed in the invoking interpreter.
The isolated environment shares only their explicitly resolved distribution files;
it admits no system site-packages, editable installs or source PYTHONPATH.
Stack packages themselves are installed from freshly built wheels. CPU and CUDA
receipts, wheel/library hashes and actual dispatch remain separate evidence.

Source import rejection, complete-run kernel-launch rejection and installation
without Warp are independent gates. See [the operator guide](native_frontend_operators.md) for supported contracts
and [the current port plan](../NATIVE_FRONTEND_PORT_PLAN.md) for remaining
runtime and scheme limitations. Legacy full-channel tables and full ACSPH
spatial AD retain separate restrictions. Optional visualization and all
legacy case combinations are not implied by a headless run.
