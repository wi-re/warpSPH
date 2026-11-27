# Frontend cleanup and maintenance

Open work from the 18 November 2026 survey of `de1ad655`. Run commands from this checkout in the documented Warp environment. The ordinary solver and the optional analytic-wall installation have different prerequisites and can be checked independently.

- [ ] **Make the installation instructions reproducible.** Compare `requires-python` and classifiers in [pyproject.toml](pyproject.toml) with the required Integrators 0.7.1 floor of Python 3.11. Align the advertised floor with a tested interpreter. Give the install instructions a table of tested frontend, Core and Integrators revisions or wheel hashes. The 0.7.1 Git tags and the older PyPI distributions are separate installation choices. Verify the chosen source or wheel instructions in a clean environment, outside the checkout, and print the imported paths and versions.
- [ ] **Resolve the optional analytic-wall installation from the frontend side.** At survey time the `boundaries` extra requested `9a144db54f3cad35faefa5bfb20731d167517a3d`. GitHub rejected a fresh fetch. The locally preserved source at that revision passed four construction checks, while the current sibling API failed collection. Record how to reproduce the working local combination and label its availability in the [port handoff](NATIVE_FRONTEND_PORT_HANDOFF.md). Change the advertised install target only when a fresh environment can obtain it and run `python -m pytest tests/test_fluxbridgeBoundary.py -k explicit_backend_and_box_policy`. Use a short analytic-wall run with restart before claiming solver-level compatibility. This item belongs to the frontend packaging, documentation and tests.
- [ ] **Keep a boundary-independent runner check.** Run the normal CLI on the supported baseline using the small Sod case below. Open the resulting HDF5 and verify increasing frame times, 80 particles per frame, finite positions and densities, and a final recorded time matching the runner. The survey run wrote three frames. Keep this quick check next to the release smoke instructions.
- [ ] **Reconcile worktrees and stale status notes.** Compare `git worktree list`, per-worktree status and `git log main..HEAD`. The survey found unpublished work in the analytic-compressible-boundaries, native-frontend-operators and PESPH worktrees. For each, identify the owning plan, intended continuation and any unique patches or diagnostics. Update stale “running” or “next” statements in the relevant handoffs against the latest evidence. Close this item when a maintainer can find the active branch and last reproducible result for each thread. Preserve worktrees containing unique work.

```sh
out=$(mktemp -d)
python -m warpSPHRun sod --device cpu --nx 64 --nSteps 3 --no-show --no-plot --no-video \
  --store --storeMode trajectory --exportRoot "$out"
```

Update the [plan index](PLANS.md) as items close. The [release checkpoint](RELEASE_0_7_1_PLAN.md) owns historical 0.7.1 evidence and the [ACSPH plan](ACSPH_PLAN.md) owns numerical follow-up.
