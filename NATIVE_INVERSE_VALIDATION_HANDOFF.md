# Native inverse validation — fresh-session handoff

10 November 2026. See NATIVE_INVERSE_VALIDATION_PLAN.md and PLANS.md.
Active paired isolated codex/native-meshless-solve-ad worktrees:
frontend /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH;
Core /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore.
Core2054c77 qualified discrete search forward-dual fix; frontend new maintained
trajectory/contact regression. Baselines front36b524dd/Core0ad1b0b, boundaries
5ac7bf1 clean. Do not touch unrelated main changes, sealed receipts or Focus.
No merge/push. Fixed obstacle placement first, then motion (user decision).

I0/I1 qualified bounded actual public CompSPH trajectory; I2 numerical recovery
qualified, representative replay/media closeout active. I3 scaling pending actual
ladder; I4 audited but not yet run; I5 waits for fixed placement.

Evidence is temporarily /tmp/native-inverse-*; retain in independent research
Git and external experiment tree before closeout. Scripts include actual public
CompSPH/RK2 native CSR lifecycle, prescribed dt=.12*(2/N)/2, NoScheme supports.
Native force compPairStorage expanded in all differentiated/control evaluations.
Fresh evaluation caches, fixed initial specific energies when gamma varies.
No per-evaluation video in repeated short optimization loops; representative
initial/target/final H100 trajectories have Vispy videos and viewer registration.

Numerical results and derivative semantics are in the plan. Controls:
- Smooth FP64 /tmp/native-inverse-comp-smooth-check-cpu64-n1600-h16-r5;
  CUDA64 n256h8r1 and n1600h16r1, latter needs finer epsilon ladder if expanded.
- /tmp/native-inverse-comp-no-av-check-r4.py, moving-check-r4.py and independent
  /tmp/native-inverse-monaghan-contact-r1.json isolate exact-rest compression kink.
  Expanded/recomputed and entropy tie hypotheses rejected. Do not change AV.
- Gamma /tmp/native-inverse-gamma-cpu32-n1600-h50-r1.
- Mass /tmp/native-inverse-masses-cuda32-n1600-h50-r1.
- Position failed velocity-only /tmp/native-inverse-positions-cuda32-n1600-h50-r1;
  successful tracked /tmp/native-inverse-positions-tracked-cuda32-n1600-h50-r2.
- Source gates /tmp/native-inverse-gate-{imports,launches}-{cpu,cuda}-float{32,64}-r1:
  front2+Core6 pass each. Installed imports same four8-test selections pass,
  prefix /tmp/native-inverse-installed-r1/environment, python-I, pipcheck/noWarp.
  Reused verified native .so caches (Python-only changes); source/library hashes
  in summaries. No claim of new extension build. CPU source gate logs and GPU
  qualification coordinators record settings/occupancy. GPU peer979363~5GB active;
  use flock /tmp/warpsph-gpu-coordination/gpu.lock, never stop/message peers.
- Gamma recording r2 videos inspected equal-size panels, 101frames/H100.
  Mass/position recording r3 queue active /tmp/native-inverse-record-queue-r3.log.
  These exact target/initial/optimized coefficients use recorded optimizer best,
  not the superseded final Adam iterate. Validate frames/decode before closeout.

Next: practical actual trajectory VJP/JVP timing/peak-memory ladder; then necessary
pose AD fix in frontend rigidBody/transformation.py (torch.tensor(Tensor scalars)
currently detaches center/orientation). Preserve primal via tensor stacking, test
before actual sampled-particle dam-break/mDBC run. No boundaries worktree needed
yet. Keep fluid IC identical, translate fixed sampled obstacle without resampling.
Do not use terminal KE alone as dissipation: stationary mechanical/compressibility
energy accounting first, moving-body actuator work later. Actual native deltaSPH
path may expose additional unsupported AD owners; identify exact first failure,
record preflight, implement/qualify or state concrete blocker. Full projection/
ACSPH production solver changes remain outside this campaign.


Second checkpoint (current): I2/I3 bounded scope qualified; new public report
in docs/native_inverse_validation_2026_11_10.md. Pose fixes and regression ready
for commit: transformation stack live scalars, integrate assigned tensor fields.
CPU/CUDA4-case pose source import/launch gates pass. Fresh installer r4 complete,
no-Warp installed combined12-case selections pass all4 device/precision rows;
970frontend+526Core package files byte-identical. Old in-place and isolated old
transform each fail4 tests; ten-step primal sequences bitwise all4 rows.
CPU existing analytic-body regression pending /tmp/native-inverse-pose-existing-cpu-r1.log.
Long gamma CUDA32N1600H400 optimization /tmp/native-inverse-gamma-cuda32-n1600-h400-r2,
recovers1.666590929; long records /tmp/native-inverse-gamma-long-record-*-r3,
801framesH800, optimized final visually inspected. CPU64 longer independent
checks running /tmp/native-inverse-cpu-context-queue-r1.log.

Dam research scripts: r3 fixed missing scheme-body assignment in research harness
(read actual initialized ctx.config.rigidBodies; no production init change).
/tmp/native-inverse-dam-r4.py actual sampled circle/mDBC+deltaSPH midpoint viscous
production functional, energy components and recorded callback. r2 failed absent
bodies is retained. CPU64nx40H8 placementFD converges; speed0 sits at contact kink.
CUDA64nx40H200 /tmp/native-inverse-dam-cuda64-nx40-h200-r4: weighted dot1.34e-15,
coarse positionFD failed; fine ladder /tmp/native-inverse-dam-cuda64-nx40-h200-fine-r5
matches1.36e-8 at epsilon1e-6, trace archive includes surface/pressure sign branches.
CUDA32nx60H800 recorded /tmp/native-inverse-dam-cuda32-nx60-h800-r4:900fluid, no
mass loss, t=.269237, min obstacle gap.001027. Energy closure defect-.057413
vs E0.613125; viscous.009286 and density diffusion.053800. Do not call net loss
physical dissipation yet. r6 queue /tmp/native-inverse-dam-opt-queue-r6.log runs
halfdt, finer, no-obstacle recorded controls then8-iteration bounded placement
optimization of modeled viscous production,5-point independent grid, replay.
Halfdt defect-.055309; finer nx90 defect-.035290 and tiny obstacle penetration
.000368. This is a concrete physical-qualification issue, not an AD mismatch.
Motion optimization waits for fixed physical scope and actuator work budget.
No boundaries change/worktree has been needed. Sources/results still /tmp;
retain research and evidence with source/library hashes before final closeout.
