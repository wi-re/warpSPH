# Native backend acceptance and triage

The Warp reference and historical trajectories are comparison tools, not exact
solutions. Backend acceptance does not require bitwise trajectories or a global
maximum particle-field difference below a fixed threshold. Retained field
comparisons remain diagnostics; their old pass/fail labels are not release
verdicts. Keep original evidence and existing focused test tolerances.

| Priority | Finding | Action |
| --- | --- | --- |
| First | A supported method cannot initialize/complete, corrupts storage, violates an invariant, or dispatches incorrectly | Fix the implementation and add a focused regression; qualify completed calls. |
| Second | Material changes in case-level results, including changes around 5% or more | Isolate operators on identical inputs; check equations, masks, ordering, boundaries and independent oracles. Determine whether an implementation bug exists. |
| Deferred | Small derived-metric changes, such as 0.0x%, with sound execution and physics checks | Record the difference; investigate detailed numerical stability on the separate track. |

These are triage categories, not universal numerical tolerances. State what a
percentage divides: a 5% change in a small reference-error metric is different
from a 5% change in density or energy. Small-amplitude wave errors particularly
need both relative and absolute scales.

A merge-readiness assessment combines supported execution, actual dispatch,
independent operator checks, analytical/case-level accuracy, conservation,
material/boundary behavior, stage ordering and restart contracts. Native results
can legitimately improve on Warp. Large unexplained changes and known execution
failures stay explicit until resolved; unsupported AD/device/solver combinations
remain declared. Detailed formulation/stability work remains separate.

Present the actionable results in the chat itself using compact tables and
plots. Detailed reports support that summary rather than replace it.
