# Ordinary FP32 fixed topology for native box polygons

12 November 2026. Follow-up to [ordinary body loads](native_ordinary_loads_2026_11_12.md).

The native fixed-topology kernel now supports FP32 and FP64. Automatic FP32
selection is limited to native nonperiodic all-box scenes using polygon mode
and FP32 frames, including direct adjacency callers. Explicit surfaces, mixed
representations, periodic/table routes and FP64 frames retain their default FP64
topology. Raw-FP32 disk/box-table restrictions and Core precision fixes remain.

The FP32 kernel uses ordinary arithmetic for segment projection/distance, cell
lookup and winding/on-edge indicators, with float math functions. There is no
paired arithmetic or FP64 fallback in this kernel. The existing FP64 formulas
and strict cross-product schedule are retained in their typed specialization.
Static arrays and readiness events are cached separately by precision; geometry
changes invalidate both. Slots and indicators are discrete selected-branch
values. Continuous edge/contraction evaluation still receives the original live
query positions, support, body pose/bounds/vertices and fields. No derivative
through a change of topology or an on-edge branch is claimed.

Independent rectangle geometry checks cover strict support membership, inside/
outside solids, side/corner indicators, invalid/empty rows, cache separation,
geometry rebuild and changed-query/support/validity CUDA replay. The existing
FP64 native-versus-Warp topology checks also pass. The selected 719-case gates
pass **693/716 CUDA** and **672/695 installed CPU** checks in FP32/FP64, with
26/3 and 47/24 declared skips. These include independent directional differences,
VJP/JVP transposes, live dynamic-body/contact trajectories, selected graph replay,
rebuild and complete input/Morton restart. No normal tolerance or guard was relaxed.
Installation without Warp, import freedom and native execution are separate gates.

Four 1000-step VisPy/viewer controls use the same frozen rounded inputs: a tank
with 512 particles and prescribed moving square with 960, plus matched all-FP64
and frozen half-timestep references. Fields and loads reproduce the preceding
runs exactly; this is reproduction evidence, not a requirement to match FP64
bits. Existing density, speed, penetration and zero mass-drift guards pass. The
tank's existing FP32 residual-flow/pressure floor remains. Dynamic coupling is
covered by the short AD/restart fixtures; these long controls are prescribed.

| Common two-step fixture | Previous | Current |
|---|---:|---:|
| Double arithmetic thread instructions | 1,555,376 | 314,880 |
| Topology double arithmetic | 1,240,496 | 0 |
| Search double arithmetic | 314,880 | 314,880 |
| Leaf CUDA kernels | 2,222 | 2,158 |
| FP32→FP64 tensor calls / components | 32 / 46,080 | 0 / 0 |
| FP64→FP32 tensor calls / components | 120 / 30,992 | 88 / 272 |
| Total FP64 tensor casts / components | 152 / 77,072 | 88 / 272 |

Hardware counts are predicated-on DADD/DMUL/DFMA thread instructions, FMA counted
as one; they exclude conversions, comparisons and transcendentals. Tensor casts
are actual Torch tensors, excluding Python scalar metadata and native machine
conversions. FP64-output Torch arithmetic and actual bool→FP64 casts remain zero.
Static CUDA disassembly also contains no double arithmetic instruction in the
FP32 kernel, including its on-edge branch.

The remaining casts are body bounds **32 calls / 64 components**, edge vertices
**16 / 128**, and distance bounds **40 / 80**. Cold static geometry/index
construction still uses wider storage/arithmetic; broader routes and live-geometry
setup remain separate qualification work. This hot-fixture census does not mean
the overall FP32 target has been completed.

At 960 rows, isolated topology calls improve about **18% CPU / 20% CUDA**; at
65,536 rows about **10% / 30%**. These calls include allocations, casts and launch
work. Full-step ABBA differences remain small/noisy and do not establish a broad
solver speedup. The small fixed owner rebuilt in observed **4.51 s CPU / 11.69 s
CUDA**, with concurrent host builds; this is not a full cold-build comparison.
Other native owners remain unchanged. Normal installed CPU JIT rebuild and
subsequent cache hits pass.

Next qualify search-coordinate arithmetic and the remaining small geometry
casts, preserving Core precision fixes and all documented geometry restrictions.
Detailed settings, timings, physical metrics, failed harness/cache controls,
sources, binaries, videos and sealed receipts are in the
[evidence report](/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-topology/2026-11-12-r1/REPORT.md).
