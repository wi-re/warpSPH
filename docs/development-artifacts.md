# Documentation and development artifacts

`docs/` contains maintained explanations of APIs, equations, configuration,
installation and supported contracts. Update the relevant guide in place when
behavior changes. Plans and handoffs belong at the repository root and are
indexed by [PLANS.md](../PLANS.md).

Worklogs, dated qualification reports, benchmark measurements, raw logs, generated
run figures and campaign-specific scripts belong outside maintained checkouts.
Use `/tmp` for disposable probes or ignored `reports/` for local scratch reports.
Do not make library code, tests or documentation builds depend on those files.

Retained research lives in
`/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend`.
Evidence lives in
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/<study>/<run>/`.
Pin sources, settings and environment; retain frozen oracles and failed controls.
Keep performance measurements separate from instrumented numerical runs. Never
overwrite sealed evidence to update a report or a link.

The pre-cleanup frontend documents, campaign files and root plans are preserved
in the [external archive](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/README.md).
Its manifest records original paths, sizes and SHA-256 values at frontend
`c031b2d4a5179c861049c4d0ebd405457f486679`. Git at that revision also retains
all formerly tracked files. Archived instructions are historical records; current
owner plans define active work.
