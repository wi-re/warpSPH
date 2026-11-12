# Focused native checks

Use `scripts/testing/native_checks.py` to select checks for a changed operator
owner and its dependencies. This does not change repository-wide pytest defaults.
Run from the repository root with the supported Python environment:

```bash
export WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float32
python scripts/testing/native_checks.py --owner sum --tier routine -q
python scripts/testing/native_checks.py --owner sum --tier owner -q
python scripts/testing/native_checks.py --owner sum --tier owner --collect-only -q --manifest /tmp/sum-owner.txt
# Explicit full kernel/support/dimension cross-product:
python scripts/testing/native_checks.py --owner sum --tier exhaustive -q
```

Run CPU and FP64 controls in separate processes with the matching device and
precision settings. Use `--help` for current owner choices. Keep collected IDs,
run logs and result counts outside the checkout; hard-coded historical collection
counts are not a contract.

## Selection and escalation

Routine selections cover declared axis levels; owner closeout uses a deterministic
covering selection of valid pairs of levels. Small directly relevant regressions
remain included. Exhaustive selection is explicit when a change affects the full
kernel/support/dimension product. Owner/dependency mappings live with the selector.

For a numerical change, verify primal, VJP and JVP contracts with independent
directional differences and transpose products. Include affected public consumers
and stage/restart/replay contracts rather than tests that merely mirror the code.
Do not relax numerical guards or tolerances to obtain a pass. Broaden checks for
shared dependency changes or unresolved failures; avoid repeating unrelated suites
when their owners and dependencies are unchanged.

Actual native execution, Warp-free imports and an isolated installed package
without Warp are separate gates. Use [the acceptance workflow](native_backend_acceptance.md)
and [installation guide](native_installation.md). Physical trajectories follow
[CLAUDE.md](../CLAUDE.md)'s progress, watchdog, video, viewer and serial-GPU rules;
performance measurements run separately from instrumentation.
