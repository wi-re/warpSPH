# Delta-SPH obstacle inverse pose: forward and reverse differentiation

10 November 2026. I7 follows the completed gamma comparison under the native inverse-validation plan. Work is isolated on the paired `codex/native-meshless-solve-ad` branches; no merge/push. This report is an active checkpoint.

## Task and derivative contract

The actual public delta-SPH/mDBC scheme and package symplecticEuler timestep advance a dam break in a two-unit-wide tank. A stationary sampled circle of radius .12 rests on the floor. Its nominal horizontal sampling coordinate is shifted by a live scalar pose; particle/ghost stencils remain those sampled at x=-.32. The optimizer starts at x=-.33 and recovers a known x=-.32 from fluid observations. Wall positions and pose labels are excluded from the loss. This is sampled rigid-pose sensitivity, not continuum shape differentiation.

The residual concatenates mass-weighted fluid positions, velocities divided by sqrt(9.81), and densities divided by rest density. Position units use the unit tank height; weights sqrt(m_i/total fluid mass) are fixed. Loss is half the squared residual norm. Parameter theta=(x+.32)/.02 is bounded so x stays in [-.36,-.315]. Target and trial share identical fluid initial fields.

Reverse mode is the discrete adjoint/backpropagation of the finite timestep trajectory. Forward mode streams a native JVP column with a unit theta tangent, under no_grad; its scalar gradient is r dot J. It does not use a reverse tape or an implicit converged-root adjoint. Both modes use the same bounded scalar inverse-BFGS direction, maximum .25 theta step and Armijo line search. Loss stopping criteria are declared by precision; iteration caps and line-search stalls are reported distinctly. Invalid candidates are rejected by every-step density/velocity guards; no production guards/defaults change.

Neighbor membership, search rebuilds, limiter/fallback/surface/contact selections follow selected discrete branches; continuous positions, boundary volumes, normals and geometry remain live. Each evaluation starts a fresh search. Timesteps are fixed, not differentiated. Guard and optimizer accept/reject decisions are controls, not differentiated. Unsupported: arbitrary shape resampling, topology derivatives at transitions, obstacle motion/actuation and production CUDA graph capture of this guarded research loop. Existing changed-pose owner graph tests remain qualified separately.

Checkpointed reverse carries all 17 accepted Tensor fields, body poses and immutable discrete Verlet metadata. Reentrant chunks of20 clone output tensors independently. It uses backward(), as required by reentrant PyTorch checkpointing. The first harness used autograd.grad() and failed; those runs/logs are retained, and r2 corrects the harness API without a library change.

## First qualification checkpoint

CUDA FP64,400 fluid/3664 total particles,200 steps,dt=.0005048186698836606,t=.10096373397673249: all17 checkpoint fields are bitwise identical to direct accepted fields; forward/reverse residuals are exact. Loss-gradient relative error2.683e-15; independent cosine-weighted VJP/JVP error2.275e-15. Independent central differences of the full residual column converge to3.24e-7 and8.05e-8 relative norm at pose offsets2e-7 and2e-8. Loss differences agree to1.72e-7 and2.50e-8 relative. Offsets2e-5/2e-6 cross branches and fail; retained as controls.

Single first measurements (not repeated timing estimates): reverse forward3.266s + backward51.000s, extra Torch allocation1,437,584,896bytes; JVP19.005s,84,683,776bytes; primal3.004s,47,563,264bytes. Case/target setup excluded. CPU and practical CUDA FP32 checks, optimization and larger capacity ladder are in progress.

## Scaling and physical limits

Increase nx60/90/120/180 with800/1200/1600/2400 steps to hold physical time near.26924 as fluid particles grow900/2025/3600/8100. A separate nx60H400 case tests horizon growth at fixed resolution. Capacity measurements and accurate runtime comparisons are separate claims; preserve occupancy and repetitions. JVP cost scales with the number of independent design directions; the one-pose case favors streaming. Reverse checkpointing trades recomputation for memory and still retains chunk boundary/search state.

Physical maximum-dissipation placement/motion remains blocked by the prior energy-closure/stability controls. This inverse task verifies derivatives and recovery of known simulation parameters; it does not fix that model defect or certify a physical dissipation optimum. Mechanical energy, positivity, mass and geometric gaps are retained. Prior work-accounted fixed/moving controls remain read-only.

## Reproduction and evidence

Research repository: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend`, folder `experiments/native_obstacle_ad_20261110`; scientific driver r2, capacity action added in r3. Raw outputs use a new `core/experiments/native-obstacle-ad-20261110` root. Qualified first check is `check-cuda64-n40-h200-r2/summary.json`; failed r1 outputs remain separate. Source/argv/runtime/library provenance is retained per run.

The driver accepts --nx, --steps, --precision, --device, --checkpoint, --action check/scale/optimize/benchmark/record, --method jvp/reverse/primal and a new --output directory. GPU queues use `/tmp/warpsph-gpu-coordination/gpu.lock`, inspect occupancy and execute sequentially. Repeated short optimization/difference evaluations omit individual videos; representative trajectories use Vispy/native viewer and receive media QA. All development evidence stays outside maintained checkouts.

No maintained package source, compiled arithmetic, defaults or tolerances changed. The pinned qualified CPU/CUDA frontend/Core libraries are reused with explicit hashes; no fresh C++ build is claimed. Separate source import-free, launch-free and installed-without-Warp owner gates remain inherited unchanged-source evidence. Original port, AD and gamma receipts/finalizers are not modified or rerun.

## Second checkpoint

CPU FP64 nx40H40 passes: loss/weighted gradient errors1.12e-16/2.48e-16, exact accepted fields, independent full-field difference best5.15e-9 and loss difference1.86e-9 relative. CPU FP32 same selection gives1.20e-7/3.32e-7 product errors and exact fields. CUDA FP32 nx60H800 (900fluid/5782total,t=.2692366379797) gives8.14e-6 loss-gradient and1.81e-7 weighted error, exact residuals/all17 fields. First single-sample reverse/JVP totals88.826/29.245s, extra Torch allocations2,819,097,088/83,582,464bytes.

CUDA FP64 JVP recovery completes11 derivative evaluations/10accepted updates in238.14s excluding case/target setup; best x=-.32000000001761125,loss8.44966772348e-21,declared1e-16 target met. Matched reverse, long FP32 conditioning, early-time control and larger capacity runs remain active.

## Matched FP64 recovery

Both CUDA FP64 optimizers reach the declared1e-16 loss target after11 derivative evaluations and10accepted updates. JVP best x=-.32000000001761125,loss8.44966772348e-21; reverse x=-.3200000000176118,loss8.45089255716e-21. Maximum paired pose difference6.66e-16m and loss difference4.57e-19; all initial and target Tensor arrays match exactly. JVP/reverse optimization loops take238.14/597.16s, including identical line-search procedure, excluding initial case/target generation and final best verification. These are sequential observed timings; repeated matched-state benchmarks remain pending.

## Developed FP32 endpoint objective: retained failed recovery

At900fluid/800steps, both modes take6derivative evaluations/5accepted updates and stop with line_search_stall at the same rounded x=-.33319026231765747 and loss.0036149676889181137. Initial x=-.32999998331069946,loss.008414240553975105. Loss drops57.04%, while pose error increases from~1cm to1.319cm. This is not successful recovery or a stationary/global optimum. Last JVP gradient remains.04654358 in theta units; nearby representable poses have worse losses and smaller theta steps repeatedly round to the same pose/loss. Selected branch derivatives and objective-level optimizer behavior are distinct. JVP/reverse loop times331.18/673.22s include line-search trials. Early-time recovery and held-out longer prediction are queued as an independent conditioning control.

Research guards read density/velocity every accepted step and introduce host synchronizations. Reported timings include these validation costs; recording is timed separately. Small direct reverse and repeated same-state benchmarks distinguish checkpoint recomputation and timing noise from derivative-mode costs. All study solvers remain sequential under the shared lock; transient other GPU work has been observed, so no idle-device certificate is claimed.

## Early recovery and scaling checkpoint

Both FP32 nx60H80 modes meet their declared1e-12 observation loss target in14derivative evaluations, at identical rounded x=-.3200484812259674 (48.48um error),loss5.8641145325e-13. JVP/reverse optimization-loop times60.731/125.147s. This is an early-window fit; longer held-out prediction remains required. Full-window800step recovery failed in both modes as recorded above.

Three repeated nx60H800 samples give JVP median27.879s(range27.868–28.618),checkpoint reverse84.449s(84.211–84.511). Extra peak Torch allocations~.084/2.786GB. nx60H400 uses14.325/41.991s and.08356/2.37560GB,product error1.19e-6. These include validation guards and exclude recording/setup.

At2025fluid/9475total,H1200 (same end time), JVP/reverse products agree1.31e-6 and capacity costs42.049/124.335s,.13390/5.22099GB. However the theta loss gradient is~-667100, so useful optimization/independent derivative qualification is unresolved. Tangent growth and independent FP64 differences are queued.

At3600fluid/13778total,H1600, the target fails before AD:rho_min=.4858349264 at step1230,t=.20697566545;vmax7.29216. The unchanged density guard stops the long ladder;8100/H2400 was not executed. Shorter fine-resolution capacity and native/Warp recorded primal controls are queued. Do not attribute this to a particular backend, model term or derivative kernel before those controls. No tolerance/guard/model adjustment is authorized by this observation.

## Shorter fine-resolution capacity and independent controls

At t~.1346,3600fluid/13778total,H800 fits.190GB JVP/6.440GB reverse with28.197/83.108s evaluations and2.39e-6 product error.8100fluid/24228total,H1200 fits.342/13.637GB with43.177/128.791s and1.03e-6 product error. These establish capacity/product consistency; fine optimization and independent conditioning qualification are separate. Fine refinement from the48um coarse estimate is queued after local action gates.

Direct reverse small FP64 repeats give46.581s median(range46.522–46.630),12.580GB extra memory; JVP18.118s(18.100–18.197),~.085GB. Both use same physical case/objective, no checkpoint. This distinguishes derivative cost from checkpoint overhead without claiming a precise checkpoint speed ratio from unmatched samples.

The fixed900fluid longer target fails its density guard at step1141,t=.38399875492,rho=.4959540963.1600steps were not attempted. Videos of this and the finer guard failure are queued. Long900/H800 F64 loss differences reach1.66e-6 relative, but full-column two-point differences reach only9.45e-6 against declared5e-6 criterion. A fourth-order stencil is pending, with threshold unchanged and failed controls retained. At2025/H1200, growing sensitivities reach column norms~2.20e7 FP32/~1.01e10 FP64; tested full64 differences do not converge. Local normalized timestep actions at saved growth states are being checked before attributing the problem to conditioning or a derivative implementation.
