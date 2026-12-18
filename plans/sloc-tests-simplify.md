# tests/ SLOC simplification (goal-sloc)

Branch: `sloc/tests-simplify` (from `sloc/src-simplify` at `e68e84e`). Metric:
`cloc tests/` code lines (comment and blank reported separately). Baseline:
15,919 code / 5,291 comment / 2,365 blank.

Target: structural cuts only, no number. No comment-only pass.

## Decisions (user, 2026-12-18)
- Fold every redundant test into the test that subsumes it, moving any
  unique assertion across first.
- Remove every diagnostic that asserts nothing and that no script parses,
  including the CartesianTaylor `worst_*` trackers (risk R8 instrument of
  tasks/cartesian-taylor-basis.md) and the LaplaceSolve `dump_*` helpers.
- Raise both sloc gate scripts to a 30m limit.

## Gate

`scripts/tuolumne/run_ctest_sloc_{serial,hip}.flux`, with `STEMS` widened to every
stem whose file a step touches: SERIAL np 1-6, HIP np 1-4, plus the non-MPI
stems (`CartesianTaylor`, `Helpers`, `LaplaceKernel`) on each backend.
`SingleSolve` np 4 is a known failure (Known_issues.md) and is excluded.
Compile check (`make` of the touched targets) after every edit.

## Keep (not candidates)

- `MultiSolve` commented-out `FP32_smokeTest` and `run_fmm_and_compare`'s
  `Scalar` parameter (Known_issues.md).
- `LaplaceSolve` regenerate path (`run_laplace_solve_regenerate.flux`).
- MultiSolve env knobs and probe output; print lines tagged `[a1-balance]`,
  `[two-scale]`, `[two-scale-refusals]`, `[downward-caching]` (parsed by
  `scripts/tuolumne/*.flux` and `compare_tagged_lines.py`).
- `tstFarFieldContract` `CANOPY_TEST_EXPECT_COMPILE_FAILURE` block (manual
  negative-compile check).
- `TreePartitioner.testCoalescedMigrateIntegrity` assertions.

## Steps and checkpoints

1. Dead code: `tstRebalanceDiag.hpp` (unregistered, no assertions; its task doc
   says delete), unused declarations/members/parameters.
2. Shared header `tests/CanopyTest_Common.hpp`: `get_test_mac_theta`, the
   clustered and uniform-charged particle generators (random streams
   preserved), gather-to-root helper. Replace the library-duplicating
   slice-copy workarounds with `Canopy::create_mirror_view_and_copy`.
   **Checkpoint commit** after compile of all test targets + gate.
3. In-file fixtures, file by file: DownwardSweep / UpwardSweep / P2P pipeline
   fixtures, CommunicationPlan plan fixture, LaplaceKernel P2M/M2L/L2P helpers,
   TreePartitioner / TreeBuilder setup helpers, MultiSolve gather / config /
   particle helpers, LaplaceSolve and CartesianTaylorSolve gather + deviation
   helpers. **Checkpoint commit** per group of files after its stems pass.
4. Redundant tests (per user decision): fold subsumed tests into their
   supersets. **Checkpoint commit.**
5. Fix the aliasing defects that make two idempotence checks unable to fail on
   host (`DownwardSweep.testIdempotentExecution`, Known_issues.md;
   `P2P.testP2PIdempotentExecution`, found here). **Checkpoint commit.**
6. Full SERIAL + HIP gate.

Rollback: `git reset --hard` to the previous checkpoint commit.

## Milestone log

| Commit | Step | tests/ code | tests/ comment | Kind |
|---|---|---|---|---|
| `e68e84e` | baseline | 15,919 | 5,291 | — |
