# src/ SLOC simplification (goal-sloc)

Branch: `sloc/src-simplify`. Metric: `cloc src/` code lines (comment and blank
reported separately). Baseline: 10,883 code / 5,487 comment / 1,644 blank.

Target: structural cuts only, no number. Comment pass is a separate, separately
reported milestone.

## Decisions (user, 2026-12-18)
- Remove the three superseded "cost only" paths and their switches:
  `indexed_comm_plan` (hash-driven comm-plan build), `dense_key_classify`
  (per-thread unordered_map classify), `device_op_table_assembly` (host-mirror
  op-table upload). Old-vs-new equivalence tests go; property tests of the
  surviving path remain the spec.
- Full comment-succinctness pass over src/ per CLAUDE.md.

## Steps and checkpoints
1. Remove the hash-driven comm-plan build (`CommunicationPlan`), the
   `indexed_comm_plan` FmmConfig field, `set_indexed_build`/`indexed_build`,
   and their tests (`tstCommunicationPlan`, `tstP2P`, `tstDownwardSweep`),
   the example's branch, README row.
   **Checkpoint commit** after CommunicationPlan, P2P, DownwardSweep,
   MultiSolve SERIAL np 1-6 pass.
2. Remove `dense_key_classify` off path and `device_op_table_assembly` off
   path in `DownwardSweep`, FmmConfig fields, setters, tests, README.
   **Checkpoint commit** after DownwardSweep, MultiSolve, LaplaceSolve SERIAL
   np 1-6 pass.
3. Remove unreferenced accessors (dead-code scan).
   **Checkpoint commit** (compile + step-2 test set).
4. Comment-succinctness pass, file by file. Compile-only gate per file; full
   test set once at the end. **Checkpoint commit.**
5. HIP sweep of the touched stems at np 1-4 before merge.

Rollback: `git reset --hard` to the previous checkpoint commit.
