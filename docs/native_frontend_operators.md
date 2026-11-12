# Native frontend operators

Select frontend operators independently from Core operators and neighbour search:

```bash
export WARPSPHCORE_BACKEND=native
export WARPSPHCORE_OPERATORS=native
export WARPSPH_FRONTEND_OPERATORS=native
export WARPSPHBOUNDARIES_BACKEND=native
```

Set `neighborBackend='native'` in the resolved simulation configuration for
native search. An operator selector alone does not qualify a complete scheme,
external boundary provider or execution mode. See [installation](native_installation.md)
and [analytic walls](analytic-boundaries.md).

## Dispatch and packaging

Module-owned `native/sources.json` manifests feed Core's native source discovery
and stable-ABI extension builder. Source wheels include the declared C++/CUDA
headers and translation units. CPU operations use Torch's parallel scheduler;
GPU operations use Torch's current stream. Prepared dispatch must preserve tensor
ownership and reject unsupported argument layouts rather than falling through to
a different numerical method.

The native families cover compressible force/work and dissipation, delta-SPH,
reconstruction, surface detection, shifting, EOS and incompressible projection
maps. Each operator retains its own support, dimension, precision, storage and
AD guards. A completed primal port does not imply unrestricted derivatives.

## Derivative contracts

Keep primal, reverse/VJP and forward/JVP behavior consistent for each changed
operator. Check independent directional differences and transpose products, then
its real consumer, changed-input replay, rebuild and complete restart. Selection
of neighbours, topology, rank and iteration stopping can remain discrete within
an explicitly supported regime; continuous query positions, supports and body
controls must stay attached.

Fixed-CSR full-rank meshless derivatives support the declared closure/order/kernel
combinations. Projected or deficient-rank meshless, chunked/distributed AD, general
higher-order and functional/vmap use retain explicit restrictions. Solve AD needs
separate primal and transpose convergence certification, with gauge/nullspace
handling; reaching a clamp or iteration cap is not convergence. Full ACSPH spatial
AD remains an extension. See the [meshless/solve contract and current plan](../NATIVE_MESHLESS_SOLVE_AD_PLAN.md).

Kernel-launch freedom, import freedom and installation without Warp are separate
checks. Run the [focused checks](native_test_selection.md) for the changed owner
and consumer. The [current port plan](../NATIVE_FRONTEND_PORT_PLAN.md) tracks
remaining scheme integration. Detailed historical qualification is external
[research and evidence](development-artifacts.md).
