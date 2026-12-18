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
| `4d0e518` | 1-2: dead RebalanceDiag, shared header, gate scripts | 15,538 | 5,234 | structural |
| (this commit) | 2-5: helpers/fixtures, folds, diagnostics, idempotence fixes | 11,871 | 4,988 | structural |

Self-audit: no comment-only pass and no line packing. Characters per code line
and statements per code line are flat or lower in every file, and comment lines
fell only 303 against 4,048 code lines. The code reduction comes from shared
helpers and fixtures replacing duplicated setup, gathers and draws; folding
subsumed tests; and removing diagnostics that asserted nothing and that no
script parses (prints that `scripts/tuolumne/compare_tagged_lines.py` or a flux
script reads were kept).

Steps 2-5 ran as six parallel file groups (disjoint files), then one combined
build and one gate. Two independent read-only reviews accounted for every
removed EXPECT/ASSERT: each lives in a helper or a subsuming test, or only
accompanied a kept check. No random draw of a remaining test changed.

Defects fixed: `DownwardSweep.testIdempotentExecution` (Known_issues.md) and
`P2P.testP2PIdempotentExecution` compared a host mirror with the view it
aliases on SERIAL; both snapshot into a distinct buffer now.

Gate result for the step 2-5 commit: SERIAL np 1-6 + non-MPI 63/63 and
SingleSolve np 1-3,5,6 5/5 (flux f3rjE23amotB, 13 min); HIP np 1-4 + non-MPI
43/43 and SingleSolve np 1-3 3/3 (flux f3rjE2BjhrnB, 6 min), 2026-12-18.
