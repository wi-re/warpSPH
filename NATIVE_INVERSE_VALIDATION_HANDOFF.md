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
