# Scalar C++/CUDA regressions

These framework-independent checks exercise the production acoustic star helper,
including primal, forward and reverse products against closed-form derivatives
at identical stored inputs. Equal and unequal states span FP32 intermediate
underflow/overflow; ordinary physical consumer contracts remain in the Python
Godunov, Inutsuka and dissipation suites. No Warp or Torch runtime is required.

Configure against the paired Core headers, with all build output outside this
checkout:

```sh
cmake -S tests/native -B /tmp/warpsph-scalar-checks \
  -DWARPSPHCORE_INCLUDE_DIR=/path/to/warpSPHCore/src/warpSPHCore/native/csrc
cmake --build /tmp/warpsph-scalar-checks
ctest --test-dir /tmp/warpsph-scalar-checks --output-on-failure
```

For CUDA add `-DWARPSPH_SCALAR_TEST_BACKEND=cuda` and an explicit
`-DCMAKE_CUDA_ARCHITECTURES=<target>` (120 on the qualification workstation).
The GPU test executes both precisions on a separate stream; absence of a GPU
returns CTest skip code 77. GPU validation must use the shared coordination lock.
This small scalar gate does not certify an entire solver at extreme scales.
