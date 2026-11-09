# Native meshless and solve AD — fresh-session handoff

Index: [PLANS.md](PLANS.md). Plan: [NATIVE_MESHLESS_SOLVE_AD_PLAN.md](NATIVE_MESHLESS_SOLVE_AD_PLAN.md).

9 November 2026: new post-port follow-up, not an extension of incomplete N0–N3.
Frontend worktree: /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH
Core worktree: /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore
Both branches: codex/native-meshless-solve-ad. Baselines 23de8c7c / c2b8aaf.
Boundaries baseline 5ac7bf1; no boundaries worktree or changes needed yet.
Original frontend is dirty with an unresolved unrelated conflict; leave it intact.

NEXT A1: reproduce exact four CPU FP32 Inutsuka linear-volume solver 1/4 order 1/2
reference-position VJP failures; isolate native and Warp errors using independent
identical-rounded-input equations. Then implement and qualify meshless and solve AD.
Do not widen tolerances, xfail, modify sealed receipts/finalizers, reopen unchanged
CompSPH owners, merge/push, or launch performance research. Keep Focus unchanged.
Record exact commands, failures, supported scope, provenance and next action here
after each qualified increment. Use GPU lock and inspect occupancy.


## A1 in progress — current work

Read the A1 working checkpoint in the plan. Implementation is present but not yet
committed/closed. CPU32 final focused owner library passes 575/27 skip with one
precision-subprocess exclusion; final FP64/runtime/CUDA/overhead gates remain.
Native library hash b09013a575a9a8128b172543f87fe7d3c607f36e0d0dcb0879a74521ac594917.
Core remains source-clean and unchanged. Broad baseline found 19 volume-profile
failures plus TRRS negative-width and HLLC negative-pressure failures; all remain
recorded in /tmp/native-ad-a1-* logs. Independent regressions detect both old
local pullbacks. Exact checked branch certificates preserve literal decisions;
do not restore the rejected margin guard. HLLC floor offset/velocity-frame fix
changes formerly invalid floor primals only; ordinary bitwise control pending.

Drivers /tmp/native-ad-entry.py and identical /tmp/native_ad_entry.py explicitly
select paired source paths, native library paths/hashes and Warp CPU device.
NATIVE_AD_SOURCE switches to /tmp/native-ad-baseline-snapshot/src (exact git
archive 23de8c7c), NATIVE_AD_FRONT_CACHE switches focused/full caches.
Fresh focused build: /tmp/native-ad-a1-build.py. Full build rejects Warp imports:
/tmp/native-ad-full-build.py; full cache needs final dependency rebuild.
Never test while a dependent library is still being rebuilt: match logged hash.
Native Core library /tmp/native-fp32-range-cache-cpu-r1 has qualified unchanged
source provenance; log hash 147d4576d330d6771f70bdc8f74166c804eaeeefb913449dc00d5edd13351e5d.

GPU queue /tmp/native-ad-gpu-queue.py is already waiting on the shared lock and
will build /tmp/native-ad-a1-cache-gpu-r1 then run both precisions sequentially.
Its log /tmp/native-ad-gpu-queue.log must be checked before any other GPU work.
No peer processes/messages. Rejected process-pattern interruption was avoided by
interrupting only our own test session handle; r3 owner log is an interrupted
preflight, not qualification. Current source device is explicitly CPU for CPU
runs, including implicit-device legacy Riemann tests.

Git's nbstripout clean filter reports five baseline notebooks as dirty despite
byte identity to HEAD. Use git -c filter.nbstripout.clean=cat for accurate status;
do not stage or rewrite those notebooks. The ordinary primal old-cpu32.pt capture
was invalid (old driver module ignored source selector); use old-cpu32-r2.pt.
New-cpu32.pt has the repaired-source capture. /tmp/native-ad-primal.py captures
576 tensors per precision (144 profiles × two backends × two outputs).
