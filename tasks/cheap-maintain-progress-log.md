# Cheap maintenance for slowly moving particles — progress log

Session record for cheap-maintain. Companion to `cheap-maintain.md`, which holds
the design, the task sequence and the risks; this file holds what actually
happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `cheap-maintain.md` can cite it
by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`**: the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion: each job's ID, script,
output path, and the direction it showed. A review can then verify the task
from that output instead of queueing another run.

Reviews of a task are recorded here too, as `## <ID> review` sections written
by `review-task`, and a feature-wide sweep as `## Sweep`. They follow the same
rules, end with the same `**Affects:**` line, and are how a later session
learns what a review required.

**End each section with `**Affects:**`**: the later task IDs whose stated plan
this entry changes, one clause each on how, or `none`. A finding that
invalidates a later task is worthless if the session starting that task has to
read the whole log to notice it; this line is the index that makes it findable.

Worth recording, because none of it is recoverable from the code afterwards:
semantic decisions and what forced them, signature changes and why they could
not stay as they were, bugs that only running revealed, measured numbers, and
approaches tried that did not work. Record too where the implementation
departed from the task's stated **Do** steps, and why. A task marked `**DONE**`
that was done differently than it was written is the quietest way for a design
to stop describing the code.

## Measurements

The measurements the design's Problem section rests on, taken before T1.

**Commits:** none (no Canopy code changed).

**Jobs:**

- `f3pbnoq4x6Vm`: a downstream application's binary linked against Canopy
  `9cb0682` (`+profiling profiling_level=2`, reporting on), 1 node pdebug,
  np 4. It ran 12 application steps (3 evaluations each) from level 2001,
  printing every `[Canopy diag] auto_maintain` line, and wrote positions at
  every level.
  - Log: `/p/lustre5/stewartj/beatnik/sp/kchg/run/kchg.launch.log`, rc 0,
    wall 58.5 s.
  - Output: the 13 position levels now in
    `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense/`.

**Canopy's own decisions** (35 lines; the first evaluation is `setup`):

- every line is `action=Rebalance`;
- `N_total` 23,627–23,661;
- `k_changed` per evaluation, grouped by application step:
  `92 57 57 | 93 43 43 | 121 57 57 | 73 21 21 | 98 37 37 | 67 30 30 | 75 55 55 | 93 47 47 | 98 39 39 | 84 53 53 | 66 40 40 | 75 37`.

The second and third value of every group are equal. The tree at an
application step's third intermediate position differs from the second's by y
keys, and the next step's first position returns to the second's tree. The
first value of each group (the tree at the step's second intermediate position
against the previous step's end) equals the replica's level-to-level
`k_changed` below exactly. So the tree at the second intermediate position is
the tree at the step's end.

**Replica.** `tree_replica.py` (beside the data; it cites the TreeBuilder lines
it replicates) on `dense/`:

- level-to-level `k_changed` 92, 93, 121, 73, 98, 67, 75, 93, 98, 84, 66, 75:
  equal to Canopy's at all 12;
- cell counts equal Canopy's `N_total` wherever the new tree is the larger
  (`N_total` is the larger of the two counts);
- root half-width 0.5 at every level;
- root centre drift 1.85e-5 per level in z, 0.019 of the finest (depth-10)
  cell width.

**Classification of the changes**, per level pair:

```
level  k_changed  split(+children)  merge(-children)  octant_appear  octant_vanish  changed keys at depth 5..10
2002    92   10 (+39)    5 (-25)   14   14  [0, 16, 24, 52, 0, 0]
2003    93    8 (+40)    7 (-33)   11    9  [0,  6, 25, 62, 0, 0]
2004   121    9 (+48)   11 (-55)    9    9  [1,  3, 46, 71, 0, 0]
2005    73    6 (+30)    4 (-20)    8   15  [0, 17, 28, 28, 0, 0]
2006    98    9 (+49)    6 (-23)    8   18  [0, 11, 47, 40, 0, 0]
2007    67    3 (+14)    7 (-35)   11    7  [0,  8, 30, 28, 0, 0]
2008    75    6 (+31)    6 (-26)   12    6  [2,  8, 18, 47, 0, 0]
2009    93    8 (+30)    6 (-30)   14   19  [3, 12, 35, 43, 0, 0]
2010    98    6 (+28)    9 (-43)   10   17  [2,  8, 41, 47, 0, 0]
2011    84   10 (+49)    2 (-10)   15   10  [3,  8, 40, 33, 0, 0]
2012    66    4 (+24)    7 (-30)    6    6  [0, 10, 26, 30, 0, 0]
2013    75    2  (+9)    9 (-41)   14   11  [3,  5, 25, 42, 0, 0]
```

**Root centre frozen** at level 2001 (replica section B): `k_changed` per level
pair 205, 152, 107, 120, 166, 139, 139, 126, 159, 121, 122, 129. That is
higher than with the drifting centre, so the drift is not the cause of the key
changes.

**Topology frozen** at level 2001, particles descended into it (section C), on
`dense/` and on `sparse/` (the same run's levels 2001–2051 every 10):

```
level  pruned-octant particles  max leaf  p99  leaves>64  leaves>128  sum(n^2) frozen/fresh
2002     16                      69       62    21         0           1.002
2010    212                      73       62    78         0           1.002
2013    286                      79       63    94         0           1.004
2020    464                      77       63   101         0           1.003
2030    740                      80       63   111         0           1.007
2040   1080                      88       64   163         0           1.010
2051   1513                      93       64   167         0           1.010
```

Complete octants on level 2001: 18,889 occupied leaves → 33,069 leaves
(+14,180 empty, 1.75×), 4,724 internal cells. No particle leaves the
tolerance-expanded root box through level 2051: the minimum distance to its
faces goes from 0.0456 to 0.0445.

**Per-evaluation cost** (the table in the design's Problem section): medians
over 199 steady application steps × 3 evaluations at np 1, 4, 16, 32 and 64,
from the application's profiled 200-step runs with the same Canopy build.

**Affects:**

- T1: its `keys_changed` sequence on `dense/` is the replica's sequence above.
- T2: about 14,200 empty leaves on level 2001 is the expected count.
- T6: the frozen-tree numbers are the replay prediction it checks against.

## T1

**Commits:** `88a6b00` (code, example, job script, README); this section and
the design doc's T1 status in the commit that follows it.

**Jobs:**

- `f3pkMh4P8Dm1`: `scripts/tuolumne/run_maintain_replay.flux`, 1 node pdebug,
  binary built from `88a6b00` (provenance at the top of the flux output). Job
  rc 0, each launch rc 0, about 2 min wall. It shows the baseline: Rebalance
  at every evaluation, `reason=KeysChanged`, at np 1 and np 4.
  - Flux output: `build-tuolumne/maintain_replay/canopy-maintain-replay.f3pkMh4P8Dm1.log`
  - `dense/` np 1: `build-tuolumne/maintain_replay/replay_dense_np01.f3pkMh4P8Dm1.log`
  - `dense/` np 4: `build-tuolumne/maintain_replay/replay_dense_np04.f3pkMh4P8Dm1.log`
  - `sparse/` np 4: `build-tuolumne/maintain_replay/replay_sparse_np04.f3pkMh4P8Dm1.log`

**Decisions made before this session** (from the T1 prompt):

- The driver takes flags only for `FmmConfig` fields that exist: `--ncrit`,
  `--max-depth`, `--mac-theta`, `--bbox-tol` (all six tolerances),
  `--quantize-root`, `--replication-depth`, `--imbalance-tolerance`,
  `--softening`, `--near-softening-factor`, `--m2l-op-count-cap`, plus
  `--label`. T2 adds `--complete-octants`; T5 adds `--maintain-policy`,
  `--max-leaf-occupancy-factor` and `--rebalance-imbalance-tolerance`.
- No `--order` flag. The order is the `Solver`'s `P_ORDER`, `constexpr int
  P_ORDER = 3` in the driver, printed as `P=3` in `REPLAY_CONFIG`.

**Decisions made in this session:**

- `MaintenanceReport` is nested in `Solver`, beside `MaintenanceAction`, since
  it holds one. Callers name it `Solver_t::MaintenanceReport`.
- `_fill_report` runs at the end of every path. Paths and what they report:
  `setup()` and `rebuild()` → `Rebuild`/`None`/`keys_changed -1`;
  `auto_maintain` escape → `Rebuild`/`Escaped`/-1; `auto_maintain` key change
  → `Rebalance`/`KeysChanged`/k; `auto_maintain` stable → `Migrate`/`None`/0;
  `rebalance()` → `Rebalance`/`None`/-1; `migrate()` → `Migrate`/`None`/0, or
  `Rebalance`/`KeysChanged`/k when it falls back to the topology-change path.
- The key-set symmetric difference is a private helper,
  `_count_key_changes`, used by `auto_maintain` (inside `TIMER_MAINT_KEY_DIFF`,
  as before) and by `migrate()`. `migrate()`'s early-exit loop is replaced by
  the full count so its report can carry `keys_changed`; same big-O, one hash
  lookup per cell. Its decision (`k > 0` ⇔ some new key is missing or the sizes
  differ) is unchanged. The `[Canopy diag]` lines print the same values.
- `rank_imbalance` is computed: one `MPI_Allreduce(MPI_MAX)` of `_num_local`
  per report; the global count is the sum of the replicated leaves'
  `global_count`. Every path that fills the report is already a collective
  entered by every rank, so the added collective cannot desynchronize them.

**Report fields after T1:** `action`; `reason` ∈ {`None`, `KeysChanged`,
`Escaped`} (`Strays`, `LeafOccupancy`, `RankImbalance` exist but are never
reported); `keys_changed` as above; `strays` always −1; `max_leaf_count` the
largest leaf `global_count` of the final tree; `rank_imbalance` max local ÷
mean − 1 after the call; `num_cells`, `num_leaves` from the final cell list;
`num_empty_leaves` counted (leaves with `global_count == 0`), always 0 today.

**Rows for later levels:** every rank reads the whole level file (11.6 MB)
and sets each local particle's position from the `Row` (`int`) AoSoA member,
through a host mirror of the AoSoA. The first level is read as rank r's slice
`[r·N/np, (r+1)·N/np)` only. Charges are drawn by streaming
`mt19937(1234)`, U[−1, 1], three per row in row order up to the rank's last
row.

**Build:** `cmake .` was re-run in `build-tuolumne/` (with its existing
cache) because the new subdirectory was not picked up, then
`make -j 8 maintain_replay`. The project sets no warning flags and has no
`.clang-tidy` or `compile_commands.json`. A one-off compile of
`maintain_replay.cpp` with the build's flags plus `-Wall -Wextra` (output to
`/tmp`) gives 8 warnings, all in files T1 did not touch
(`Canopy_CommunicationPlan.hpp:1429`, `Canopy_DownwardSweep.hpp:3390`,
`Canopy_TreeBuilder.hpp:239,452`), none in `Canopy_Solver.hpp` or the
example. No test target was built.

**`REPLAY` sequences** (identical at np 1 and np 4 except `imbalance`):

```
dense/   level  2002 2003 2004 2005 2006 2007 2008 2009 2010 2011 2012 2013
         keys     92   93  121   73   98   67   75   93   98   84   66   75
         cells 23627 23636 23629 23632 23648 23631 23642 23637 23615 23659 23653 23624
         all action=Rebalance reason=KeysChanged; max_leaf 64; ilist_builds 2..13
         setup (2001): 23613 cells, 18889 leaves
         imbalance np 4: 0.019-0.029 (0.0265 at setup)
sparse/  level  2010 2020 2030 2040 2050 2051
         keys    640  563  638  621  650  101
         all action=Rebalance reason=KeysChanged; ilist_builds 2..7
```

The `dense/` sequence equals the replica's and Canopy's `[Canopy diag]`
first-of-group values in `## Measurements` at all 12 levels, so the driver's
configuration matches the replica's (R6).

**Baseline medians**, ms per evaluation, median over the 12 `dense/`
evaluations of the mean across ranks (max across ranks in parentheses where
it differs by more than 5 %). Whole maintain and whole solve are the driver's
fenced `drv_call_wall`.

```
                               np 1     np 4
auto_maintain (whole call)    679.8    296.4
  comm_plan_build             491.6    192.3
    commplan_dtt_traversal     97.5     30.9
    commplan_finalize_m2l     297.8    135.7
    commplan_finalize_p2p      92.2     22.1
  maint_sweep_setup           129.0     38.1
  repartition                  13.3     26.4
  maint_compare_build          21.1     14.8
  builder_build                18.9     12.8
  sort_by_leaf                  2.7      1.4
  maint_key_snapshot            1.1      1.9
  maint_key_diff                0.2      0.2
  maint_rebuild_check           0.1      0.1
solve (whole call)            857.1    401.6 (581.1)
  dn_build_ilist              382.4    165.4
    ilist_s3_classify_pairs   257.3    126.1
  m2l_kernel                   91.6     26.4
  p2p_total                   370.7    181.3 (361.0)
evaluation (maintain + solve) 1536.9   698.0
```

`sparse/` np 4 is within 3 % of `dense/` np 4 on every key above.

Against the application's table in the design's Problem section, maintenance
is close (680 vs 653 ms at np 1, 296 vs 248 at np 4), but the solve differs:
`dn_build_ilist` 382 vs 283, `p2p_total` 371 vs 239 (`p2p_inter_kernel`),
`m2l_kernel` 92 vs 142 at np 1. The application's charges, solve options and
evaluation points are not the driver's, so the solve split is not expected to
match; T6 compares against this table, not that one.

At np 4, `p2p_total` max over ranks is twice its mean (361 vs 181 ms), while
the particle imbalance is 2–3 %. P2P work is unbalanced across ranks under
the ParMETIS partition already in the baseline: R4's concern holds before any
topology is kept.

np 1 binding: mpibind gives the single rank all four GPUs (`gpus 0,1,2,3`), as
in the reference `scaling_ctq_shared_np01.flux`; Kokkos uses one device. np 4
binds one GPU per rank.

**Affects:**

- T2: the driver lacks `--complete-octants`; add it in `maintain_replay.cpp`'s
  option table and in the README paragraph's usage block. Compare its overhead
  against the np 1 and np 4 medians above. `num_empty_leaves` is already
  counted by `_fill_report`, so the `empty_leaves=` field will show T2's leaves
  without further change.
- T5: fill `strays`, `Strays`, `LeafOccupancy`, `RankImbalance` in
  `_fill_report`'s callers; `rank_imbalance` is already computed after every
  path and can be reused for the admissibility check only if it is taken after
  `redistribute` (it is computed at the end of the path). Add the three flags
  to the option table and README usage block.
- T6: the baseline is the table above (evaluation 1,537 ms at np 1, 698 ms at
  np 4), not the application's table; `p2p_total` max/mean is already 2.0 at
  np 4, so judge R4 drift against that ratio, not against 1.

## T1 review

**Verdict:** Passed
**Reviewed:** `88a6b00^..88a6b00`
**Evidence:** implementing session's job `f3pkMh4P8Dm1`, output read —
`scripts/tuolumne/run_maintain_replay.flux`, flux output
`build-tuolumne/maintain_replay/canopy-maintain-replay.f3pkMh4P8Dm1.log` and
the three per-launch logs beside it. Flux reports COMPLETED, rc 0, queue wait
under 1 s, run time 1.5 min. The provenance block echoes git HEAD `88a6b00`
with a clean `src`/`examples` tree; the only later commit (`b1634ef`) touches
`tasks/` only. Each launch ends with `REPLAY_DONE` and rc 0. On `dense/` at
np 1 and np 4, all 12 `REPLAY` lines are `action=Rebalance
reason=KeysChanged` with `keys_changed` 92, 93, 121, 73, 98, 67, 75, 93, 98,
84, 66, 75 (the replica's sequence), setup 23,613 cells / 18,889 leaves, and
`ilist_builds` 1 at setup then 2..13, one per evaluation. On `sparse/` np 4
all 6 lines are Rebalance. The criterion is a baseline measurement and has no
failure direction to show; the replica match is the check that the
configuration is right (R6). The medians are recorded in `## T1`.

Mechanical pass (`review_checks.py`): the K4 and M3 candidates are all in
`maintain_replay.cpp` — host-mirror position updates between levels, outside
the measured calls, and MPI collectives on `std::vector` host buffers — and
were dismissed. Every touched file is in **Fill in**; no history-narrating
comments, TODOs or `#if 0` in the added lines; no `KOKKOS_LAMBDA` added; the
new files carry the SPDX header; `tasks/cheap-maintain_T1.md` is gone.
`_fill_report`'s `MPI_Allreduce` is reached by every rank on every path, since
each branch it sits in is decided from replicated or all-reduced values.
**Removes** is nothing, and the only code the diff stopped using (the inline
key-diff loops in `migrate()` and `auto_maintain`) is replaced by
`_count_key_changes`, which both call.

**Affects:** none

## T2

**Commits:** `694c1d2` (TreeBuilder, Solver, tests, replay driver, README,
job scripts); `fadb48c` (`AutoMaintain_CompleteOctants` prints, rather than
requires, empty leaves); this section and the design doc's T2 status in the
commit that follows.

**Jobs:**

- `f3pkakwe7ueF`: `scripts/tuolumne/run_ctest_cheap_t2_serial.flux`, HEAD
  `fadb48c`, clean `src`/`examples`/`tests`. Output
  `build-tuolumne/canopy-ctest-cheap-t2-serial.f3pkakwe7ueF.log`. rc 0,
  12/12 passed: the SERIAL half of the test criterion.
- `f3pkamPE9WjR`: `scripts/tuolumne/run_ctest_cheap_t2_hip.flux`, HEAD
  `fadb48c`. Output `build-tuolumne/canopy-ctest-cheap-t2-hip.f3pkamPE9WjR.log`.
  rc 0, 8/8 passed: the HIP half. The full ctest log, with the passing tests'
  stdout (`[t2-tile]`, `[t2-off]`, `[t2-multisolve]`, `[multisolve-dev]`), is
  kept as `build-tuolumne/ctest-cheap-t2-hip.f3pkamPE9WjR.LastTest.log`.
- `f3pkXxBS33ps`: `scripts/tuolumne/run_maintain_replay.flux -- --complete-octants 1`,
  HEAD `694c1d2`. Output
  `build-tuolumne/maintain_replay/canopy-maintain-replay.f3pkXxBS33ps.log`
  and `replay_{dense_np01,dense_np04,sparse_np04}.f3pkXxBS33ps.log`. rc 0,
  every launch rc 0, about 3.5 min: the `empty_leaves` criterion and the "on"
  column of the overhead table.
- `f3pkbrYyng2b`: the same script and binary with `-- --complete-octants 0`.
  Same output layout, with `f3pkbrYyng2b` in place of the job ID. rc 0:
  the "off" column. T1's driver printed no pair counts, so this run supplies
  the baseline pair counts, and it re-checks the off direction on the replay.
- Superseded: `f3pkWfi65UjZ` (SERIAL) and `f3pkWfydTx5D` (HIP), at `694c1d2`.
  Each failed one entry, `MultiSolve` np 2, on an assertion of mine. See "Bugs
  only running revealed".

**Decisions made before this session** (from the T2 prompt):

- `complete_octants` is the last `TreeBuilder` constructor parameter, after
  `tree_balance_max_level_delta`, of type `bool` with default `false`. The
  three callers that pass `tree_balance_max_level_delta` positionally
  (`src/Canopy_Solver.hpp`, `tests/tstDownwardSweep.hpp:1901-1903`,
  `tests/tstTreeBuilder.hpp` balance-knob test) are unchanged, and the
  `bad = 0/-1` refusal still throws (`balanceKnobRejectsBelowOne` passed).
- Off direction: two builds of the same particles, one with
  `complete_octants = false` and one with `true`. The complete tree's occupied
  cells equal the incomplete tree's cells key for key, with identical fields.
  Every other cell is an empty leaf whose parent is internal in the incomplete
  tree. A builder with the parameter omitted gives a list identical (key,
  order, every field) to one with explicit `false`.
- Replay flag `--complete-octants 0|1` (default 0), run through the
  unchanged `run_maintain_replay.flux`.
- Pair counts appended to `REPLAY_SETUP`/`REPLAY` as `m2l_pairs=` and
  `p2p_pairs=`.
- `TEST( MultiSolve, AutoMaintain_CompleteOctants )` uses `AutoMaintain`'s
  arguments and bounds (`pos_tol 4.5e-4`, `vel_tol 1.3e-3`), through a
  trailing defaulted `complete_octants` parameter of `testMultiStepGravity`.

**Decisions made in this session:**

- The root is never emitted as an empty leaf: the empty-cell branch in
  `build()` requires `depth > 0`. With no particles at all, the cell list
  stays empty, as it is today.
- `TreeBuilder::complete_octants()` getter, used by the tests.
- Pair counts are directed (target, source) entries: the sum over ranks of
  `m2l_plan().interaction_lists[t].size()` and of
  `p2p_plan().neighbor_lists[t].size()`, self pairs included. Each directed
  pair is counted once, on the rank that computes it. `print_report` is a
  collective now (one `MPI_Reduce`), and every rank calls it.
- Tests use two draws: the clustered uniform draw (2000 per rank, ncrit 32)
  and T1's two-scale draw (1200 in total, ncrit 8). Both run at max_depth 10
  with tolerance 0.1. The leaf-volume sum is checked exactly in units of the
  deepest cube, and in doubles to 1e-12 relative. The 10⁴ descent points come
  from `mt19937(2024 + draw)`, are the same on every rank, and are drawn
  uniformly in the root cube (which contains `root_box()`). Each descent uses
  `which_octant` and must reach a leaf that contains the point. The tests also
  check that particle keys are identical between the off and on builds.
- The extra same-binary replay with the flag off (`f3pkbrYyng2b`), at T1's job
  size, so that pair counts and timings compare one binary with itself.

**Per-consumer audit** (Approach, "Complete octants"):

- `UpwardSweep` P2M: safe as is. `run_p2m_at_depth` is a per-particle kernel
  (`src/Canopy_UpwardSweep.hpp:449-457`), so an empty leaf gets no
  contribution and keeps its zero-initialised multipole row (`:300`). M2M
  translates every existing child (`:518-540`); an empty child adds zero.
- `sort_particles_by_leaf`: safe as is. The counting sort spans all cells
  (`src/Canopy_TreePartitioner.hpp:1319-1349`), so an empty leaf has
  `off(c) == off(c+1)`, as every leaf owned by another rank already has.
  `sort_fill_cell_idx` runs an empty loop for it (`:1415-1420`).
- ParMETIS vertex weights: safe as is. `vwgt[l*ncon] = c.is_leaf ?
  c.global_count : 0` (`:554`) already gives 0 to every internal vertex. An
  empty leaf keeps its band weight (`:555-557`) and its edges, and the
  particle constraint's total stays the particle count. Empty leaves are
  vertices (`:395`) and get a ParMETIS owner. MultiSolve at np 2-6 and the
  replay at np 4 ran ParMETIS on trees with empty leaves, with no error.
- Majority vote: safe as is. Internal cells are exactly the split cells, each
  with `global_count > ncrit`, so each has a descendant with a positive vote.
  An empty leaf adds a 0 vote (`:745-751`), which never beats a positive one
  (`cnt > best_count`, `:767`). Non-shared internal cells are themselves
  ParMETIS vertices, so `derive_internal_ownership` takes their partitioned
  owner first (`:808-811`).
- `refresh_ownership_for_current_tree`: safe as is. `partition_cells`
  assigns every leaf, empty ones included, so after `repartition` all are in
  `_cached_cell_owners` (`:1141`). The post-migration `build()` gives the same
  tree, since its counts are global. An uncached empty leaf would get all-zero
  counts and go to rank 0 on every rank (`:1178-1190`).
- Communication plan DTT and its send, receive and ghost sets: safe as is.
  The traversal and `emit_m2l_pair`/`emit_p2p_pair`
  (`src/Canopy_CommunicationPlan.hpp:517-581`, `:611-719`) decide from keys,
  geometry and owners, never from counts. An empty leaf is an ordinary M2L
  source and target and P2P neighbour. `build_vertical_plans` iterates the
  existing children (`:771-776`).
- P2P neighbour lists and ghost exchange: safe as is. An empty ghost leaf is
  sent as a count of 0 (`src/Canopy_P2P.hpp:520`). A peer whose total is 0
  posts no data `MPI_Irecv` (`:683-702`) and no `MPI_Isend` (`:740-742`). Both
  sides derive the total from the same per-leaf counts, so the decision is
  symmetric. The kernels are per particle (`:840-848`, `:947-1018`), so an
  empty source range is an empty loop, and `_particle_to_league` maps no
  particle to an empty target leaf (`:306-313`).
- M2L classify pass: safe as is. Stage 3 works from keys alone
  (`src/Canopy_DownwardSweep.hpp:1792-1801`). Empty leaves add pairs and can
  add distinct operator keys. The cap and the range-guard fallback apply as
  before. On the replay `ilist_s5_fallback_table` rises from 14.1 to 47.4 ms
  (np 1), which points to more fallback pairs (the count is not printed).
- L2P: safe as is. It is a per-particle kernel
  (`src/Canopy_DownwardSweep.hpp:3571-3578`).
- Also read: `Solver::_fill_report` already counts empty leaves
  (`src/Canopy_Solver.hpp:686`). `reassign_all_particle_keys`'s path that
  creates a missing child (`src/Canopy_TreeBuilder.hpp`, the "Child was
  pruned" branch) cannot fire on a complete tree.
- `balance()` with `complete_octants`: not safe, and not fixed here (the
  prompt's constraint). `refine_leaves_occupied` emits only occupied
  children. A balanced occupied leaf then has fewer than 8 children, and a
  marked empty leaf becomes an internal cell with no children. This is
  recorded in README Known Issues ("Tree balancing does not keep complete
  octants"). It was found by reading; no test combines the two knobs.

**Signatures changed:** `TreeBuilder(...)` gains a trailing `const bool
complete_octants = false`. New `TreeBuilder::complete_octants() const`, new
`FmmConfig::complete_octants` (default `false`, passed to the builder by the
`Solver` constructor). `testMultiStepGravity` gains a trailing `bool
complete_octants = false`. No existing call site changed.

**Bugs only running revealed:**

- My first `AutoMaintain_CompleteOctants` asserted that `setup()` reports at
  least one empty leaf. At np 2 the 400-particle tree has every octant of
  every split cell occupied (73 cells, 64 leaves, 0 empty), which is a valid
  complete tree. The trajectory bounds passed. `fadb48c` replaced the
  assertion with a `[t2-multisolve]` line. On HIP setup has 3, 0, 2 and 9
  empty leaves at np 1-4.
- Two ctest jobs that run at once in `build-tuolumne/` share
  `Testing/Temporary/LastTest.log`. The SERIAL job's passing stdout was
  overwritten by the HIP job's, so only the HIP copy is kept. The SERIAL
  pass/fail is in its flux output.

**Results.** On HIP, `AutoMaintain_CompleteOctants` gives the same
`max_pos_rel`/`max_vel_rel` as `AutoMaintain` to about 1e-14 relative at np
1-4 (4.5e-4 bound; worst 1.80e-4 at np 4). Empty leaves carry zero multipoles,
so only round-off differs. The `[t2-tile]` lines on HIP give, on the two-scale
draw, 189-242 empty leaves out of 701-778. The replay's `keys_changed` with the
flag on is 120, 120, 160, 80, 128, 80, 96, 112, 120, 96, 88, 88 on `dense/`:
always a multiple of 8, since a split or merge adds or removes all 8 children.
Every evaluation is still `Rebalance`. At np 1 and np 4 the lines are identical
apart from `imbalance`.

**Overhead** (Do step 3). Medians, ms per evaluation, over the 12 `dense/`
evaluations, as the mean across ranks (max in parentheses where it differs by
more than 5 %). "T1" is T1's table; "off" and "on" are this binary with
`--complete-octants 0` and `1`. Cells, leaves and pairs are level 2001
(`REPLAY_SETUP`). The pairs barely move across levels: on `dense/`, M2L
24.83-24.91 M with the flag on and 8.01-8.03 M off; P2P 21.67-21.73 M on and
4.39-4.40 M off.

```
                         np 1                         np 4
                   T1      off      on         T1      off      on
cells            23613    23613    37793      23613    23613    37793
leaves           18889    18889    33069      18889    18889    33069
empty leaves         0        0    14180          0        0    14180
M2L pairs            -  8025660 24867632          -  8025660 24867632  (3.10x)
P2P pairs            -  4401415 21690419          -  4401415 21690419  (4.93x)
m2l_kernel        91.6     94.1    863.0       26.4     26.2    218.0 (334.6)
p2p_total        370.7    370.1    474.7      181.3    181.6    244.2
                                            (361.0)  (362.1)  (472.7)
comm_plan_build  491.6    540.1   1630.4      192.3    189.6    520.6 (570.5)
dn_build_ilist   382.4    379.5    842.2      165.4    169.2    296.6
maint_sweep_setup 129.0   132.3    750.4       38.1     37.7    143.1 (170.7)
repartition       13.3     14.1     19.9       26.4     27.0     37.7
auto_maintain    679.8    733.9   2454.0      296.4    296.6    812.3
solve            857.1    857.1   2206.5      401.6    401.9    930.1
                                            (581.1)  (580.5)  (1157.0)
evaluation      1536.9   1591.0   4660.5      698.0    698.5   1742.4
```

The four step-3 keys grow, against T1, by +771 (`m2l_kernel`), +104
(`p2p_total`), +1139 (`comm_plan_build`) and +460 (`dn_build_ilist`). That is
2,474 ms at np 1, against T1's `comm_plan_build + dn_build_ilist + repartition`
of 887 ms (2.8x). At np 4 the growth is +192, +63, +328 and +131, or 714 ms,
against 384 ms (1.9x). R3 holds. Only `m2l_kernel` and `p2p_total` stay once
T3/T5 keep the topology. Those two alone add 875 ms at np 1 (255 ms at np 4) to
every kept evaluation. `m2l_kernel` grows 9.2x for 3.1x the pairs, which fits
more pairs going to the per-pair fallback. P2P particle work is unchanged
(empty leaves hold no particles), so `p2p_total`'s +28 % is per-neighbour loop
overhead over 4.9x the leaf pairs.

**Build:** `make -k -j 16` of the five named targets in `build-tuolumne/`
(`Canopy_Test_{TreeBuilder,MultiSolve}_MPI_{SERIAL,HIP}`, `maintain_replay`),
then the two `MultiSolve` targets again after `fadb48c`. I compiled
`tstTreeBuilder_SERIAL.cpp` once with the build's flags plus `-Wall -Wextra`
into `/tmp`. Its five warnings all predate T2: T1's
`Canopy_CommunicationPlan.hpp:1429`, `Canopy_DownwardSweep.hpp:3390` and
`Canopy_TreeBuilder.hpp` `-Wreorder-ctor`/unused `inf` (now `:245`, `:464`),
plus `tests/tstTreeBuilder.hpp:479` (an unused lambda capture from `c553b97`).
The first build failed on my unqualified `AoSoA_t` in the new test namespace,
and I fixed it before the commit.

**Affects:**

- T4: with `complete_octants` every internal cell has all 8 children, keys
  `8k .. 8k+7`. `build()` emits cells in ascending key order (breadth-first,
  octant order), and empty leaves sit among occupied cells in that order.
  `UpwardSweep::_d_cell_children(i, slot)` packs the children that exist in
  octant order, so on a complete tree slot == octant. That holds only on a
  complete tree with balance off. `rebin`'s descent can index a child by
  octant only under that condition.
- T5: the Solver must refuse `AdmissibleTopology` together with
  `tree_balance_max_level_delta`, or Known Issues must be fixed first, because
  balancing breaks completeness.
- T5/T6: R3 holds. The empty-leaf overhead (2,474 ms at np 1, 714 ms at np 4)
  exceeds T1's `comm_plan_build + dn_build_ilist + repartition` (887 and
  384 ms). Even with every topology-dependent rebuild skipped (those three plus
  T1's `maint_sweep_setup`), a kept evaluation still pays +875/+255 ms of
  `m2l_kernel` + `p2p_total`. The upper bound on the saving per evaluation
  against T1 is therefore about 887 + 129 − 875 = 141 ms of 1,537 at np 1 (9 %)
  and 384 + 38 − 255 = 167 ms of 698 at np 4 (24 %). That is before `rebin`,
  `redistribute` and the sort, and before the kept-list sweep setup grows with
  the leaves. The design's case for the policy rests on R3's mitigations
  (filter empty sources from the device CSR, or complete only octants adjacent
  to an occupied leaf). Those are new tasks, and the decision to add them
  belongs before T5/T6.

## T2 review

**Verdict:** Passed
**Reviewed:** `694c1d2^..fadb48c`
**Evidence:** implementing session's jobs, output read.

- `f3pkakwe7ueF` (`scripts/tuolumne/run_ctest_cheap_t2_serial.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t2-serial.f3pkakwe7ueF.log`): COMPLETED,
  rc 0, queue wait under 1 s, run time 2.3 min. Echoes HEAD `fadb48c` with a
  clean `src`/`examples`/`tests` tree; 12/12
  `^Canopy_Test_(TreeBuilder|MultiSolve)_MPI_SERIAL_np_[1-6]$` passed.
- `f3pkamPE9WjR` (`run_ctest_cheap_t2_hip.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t2-hip.f3pkamPE9WjR.log`, kept
  `ctest-cheap-t2-hip.f3pkamPE9WjR.LastTest.log`): COMPLETED, rc 0, queue wait
  under 1 s, run time 1.5 min, HEAD `fadb48c`; 8/8 HIP np 1–4 passed. The
  kept log shows `completeOctantsTile`, `completeOctantsOffDirection` and
  `AutoMaintain_CompleteOctants` run and OK at every rank count, with
  `[t2-tile]` 14–242 empty leaves per tree and `[t2-multisolve]` 3, 0, 2, 9
  empty leaves at setup for np 1–4.
- `f3pkXxBS33ps` (`run_maintain_replay.flux -- --complete-octants 1`): COMPLETED,
  rc 0, queue wait under 1 s, run time 2.5 min, HEAD `694c1d2` (the later
  `fadb48c` touches only `tests/tstMultiSolve.hpp`, so the replay binary is
  the task's). All three launches end `REPLAY_DONE`, rc 0. `REPLAY_SETUP`
  level 2001: 37,793 cells, 33,069 leaves, `empty_leaves=14180` (the
  replica's count) at np 1 and np 4.
- `f3pkbrYyng2b` (same script and binary, `--complete-octants 0`): COMPLETED,
  rc 0, run time 1.4 min. 23,613 cells, 18,889 leaves, 0 empty, and
  `keys_changed` 92, 93, 121, … as in T1: the off direction on the replay,
  against the code before T2.

Both directions: the on-direction tiling and descent checks pass; the off
direction holds by the cell-list identity test (omitted vs explicit `false`,
the comparison the T2 prompt settled), by `MultiSolve`'s unchanged cases, and
by the off replay reproducing T1's cell counts and key sequence. The Met.
paragraph agrees with every output.

Mechanical pass (`review_checks.py`): four K4 candidates, all host mirrors in
the new `tstTreeBuilder.hpp` checks, dismissed. The `build()` change adds no
kernel, collective or device allocation; the empty-leaf branch runs on host
from the already all-reduced `global_counts`, so every rank emits the same
cells. `print_report`'s new `MPI_Reduce` is reached by every rank at both
call sites. **Removes** is nothing and the diff deleted no call site. The
prompt file `tasks/cheap-maintain_T2.md` is gone. The two ctest job scripts in
`scripts/tuolumne/` are outside **Fill in** but are the criterion's run
scripts, as T1's was; the README Known Issues entry follows CLAUDE.md's
known-issue rule.

1. [nit] `src/Canopy_Solver.hpp:164` ("keeps today's tree bit for bit") and
   `tests/tstTreeBuilder.hpp` `testCompleteOctantsOffDirection` header ("the
   cell list is today's") describe the code relative to an earlier version
   (Conventions, "Comments describe the code as it is"). Say "keeps the tree
   without empty leaves" / "the cell list has no empty cell". Accepted; fold
   into a later task's edit of those lines if one occurs.
2. [follow-up] R3 holds (`## T2`, Overhead): `m2l_kernel` + `p2p_total` alone
   add 875 ms at np 1 and 255 ms at np 4 to every kept evaluation, leaving an
   upper bound on the saving of about 9 % and 24 %. Whether to add an R3
   mitigation task (filter empty sources from the device CSR, or complete only
   octants adjacent to an occupied leaf) before T5/T6 is the user's decision,
   not a defect of T2.
3. [follow-up] `tree_balance_max_level_delta` with `complete_octants` breaks
   completeness (README Known Issues). T5 must refuse `AdmissibleTopology`
   with balancing on, or the issue be fixed first, as `## T2` Affects says.

**Affects:**

- T4: none beyond `## T2`'s Affects (slot == octant only on a complete,
  unbalanced tree).
- T5: refuse `AdmissibleTopology` together with `tree_balance_max_level_delta`
  (finding 3); whether R3 mitigation precedes T5 is open for the user
  (finding 2).

## T3

**Commits:** `beaf426` (DownwardSweep and Solver, test callers, new cases, job
scripts, design-doc line corrections); `5bd8c7e` (the `MultiSolve` case
expects a rebuild after a `migrate()` fallback); this section and the design
doc's T3 status in the commit that follows.

**Jobs:**

- `f3pkyTarG96w`: `scripts/tuolumne/run_ctest_cheap_t3_serial.flux`, HEAD
  `5bd8c7e`, clean `src`/`examples`/`tests`. Output
  `build-tuolumne/canopy-ctest-cheap-t3-serial.f3pkyTarG96w.log`, kept
  `build-tuolumne/ctest-cheap-t3-serial.f3pkyTarG96w.LastTest.log`. rc 0,
  18/18 passed in 7.1 min. This is the SERIAL half of the test criterion: the
  build count stays flat across stable migrates, the twin matches bit for
  bit, and the count rises by one after a fallback and after `rebalance()`
  (the failure direction).
- `f3pm6AagWTm9`: `scripts/tuolumne/run_ctest_cheap_t3_hip.flux`, HEAD
  `5bd8c7e`, clean tree. Output
  `build-tuolumne/canopy-ctest-cheap-t3-hip.f3pm6AagWTm9.log`, kept
  `build-tuolumne/ctest-cheap-t3-hip.f3pm6AagWTm9.LastTest.log`. rc 0, 12/12
  passed in 2.7 min. This is the HIP half, with the same directions, within
  `StableTree_Migrate`'s bounds.
- Superseded: `f3pksECSx2xX` (SERIAL, HEAD `beaf426`; output
  `build-tuolumne/canopy-ctest-cheap-t3-serial.f3pksECSx2xX.log`, kept
  `ctest-cheap-t3-serial.f3pksECSx2xX.LastTest.log`). 17/18 passed:
  `MultiSolve` np 5 failed on an assertion of mine. See "Bugs only running
  revealed".

The two ctest jobs ran one after the other, never at the same time (see
`## T2`).

**Decisions made before this session** (from the T3 prompt):

- Every edited caller in `tests/tstFarFieldContract.hpp` and
  `tests/tstSingleSolve.hpp` passes `TopologyChange::Changed`. Their four
  targets were built to show that they compile, and were not run. The
  `tstDownwardSweep.hpp` callers also pass `Changed`; `DownwardSweep` is in
  the gate.
- The twin forces its list dirty after each `migrate()` with a `const_cast`
  on `solver.downward()`, followed by `invalidate_interaction_list()`.
  `Solver`'s public interface is unchanged.

**Decisions made in this session:**

- `enum class TopologyChange { None, Changed }` is at namespace scope in
  `src/Canopy_DownwardSweep.hpp`, before the class, so that `Solver` and the
  tests name it `TopologyChange::None`. `setup()` refreshes the per-depth cell
  lists, `_particle_cell_idx` and `_locals` under both tags. Under `None` it
  returns before the block that drops the views and sets the dirty flag.
- The new `DownwardSweep` case,
  `DownwardSweepCaching.setupTopologyNoneKeepsList`, runs on the caching
  fixture. It does a first solve (1 build), then `setup(None)` + solve (still
  1 build), then `setup(Changed)` + solve (2 builds), then
  `invalidate_interaction_list()` + `setup(None)` + solve (3 builds; `None`
  keeps a dirty flag that is already set). The potentials are compared bit for
  bit on `Kokkos::Serial` and to 1e-12 relative elsewhere, which is the
  caching tests' tolerance.
- The `MultiSolve` case `StableTree_Migrate_KeepsInteractionList` runs its two
  solvers in lockstep in one process. It uses `StableTree_Migrate`'s
  arguments and draw, with no brute-force shadow. After 5 steps it does one
  more solve, then compares positions, velocities and gradients by
  GlobalId on rank 0. The rank-0-only comparison uses no `ASSERT`, because the
  `rebalance()` that follows is collective.
- The count check is per path, not "every migrate is stable":
  - after a stable `migrate()` (`Migrate`, `keys_changed == 0`), the count is
    unchanged;
  - after a fallback (`Rebalance`, `keys_changed > 0`), it is +1;
  - at least one stable `migrate()` is required;
  - kept and twin must take the same path at every step.

  This keeps the prompt's requirement that every counted migrate actually took
  the stable path. It also checks the constraint that `migrate()`'s fallback
  still rebuilds the list.
- Cosmetic design-doc corrections: Solver line numbers (now `:795`, `:843`,
  `:875`; the stable call moved one line because of a comment edit), the
  explicit invalidates (`:789`, `:835`), and `StableTree_Migrate` at `:1054`.
  The test-caller count is 13, not 11: the prompt's list missed
  `host_path.setup` and `hash_path.setup` (`tstDownwardSweep.hpp:1435,
  1596`, before the edit), which `grep 'downward[a-z_]*\.setup\('` does not
  match.

**Signature changed:** `DownwardSweep::setup( upward_sweep,
num_local_particles )` → `setup( upward_sweep, num_local_particles,
TopologyChange topology )`, with no default. The two-argument form is gone:
`grep -rnE '\.setup\( *_?upward[a-z_]*, *[a-z_.]*num_local *\)' src tests examples`
prints nothing. The comments on `setup`, `invalidate_interaction_list` and
`_interaction_list_dirty` now state what each tag does.

**Bugs only running revealed:**

- `StableTree_Migrate`'s configuration is not topology-stable at np 5. At step
  1 a `migrate()` sees `keys_changed` 5 and falls back to
  `_finish_topology_change`. The existing `StableTree_Migrate` passes
  regardless, because it only checks the trajectory. My first case asserted
  that every migrate is stable, and it failed at np 5 in `f3pksECSx2xX`. The
  twin comparison was bit for bit there too, and the count rose by exactly one
  after the fallback. `5bd8c7e` made the check per path, as described above.
  This predates T3 and is not a defect.

**Results** (`[t3-twin]` lines):

```
           stable fallback kept_builds twin_builds  max_pos_rel  max_vel_rel  max_grad_rel
SERIAL np1-4,6  5      0         1           6          0            0            0
SERIAL np5      4      1         2           6          0            0            0
HIP np1         5      0         1           6       6.0e-17      1.3e-15      6.3e-15
HIP np2         5      0         1           6       3.1e-17      2.9e-16      6.0e-16
HIP np3         5      0         1           6          0         4.4e-16      9.0e-16
HIP np4         5      0         1           6          0         8.5e-16      8.7e-16
```

On HIP the kept and twin runs differ at round-off only, about 10⁸ below
`pos_tol` 6.8e-9 and 10¹⁰ below `vel_tol` 1.9e-5. With identical cell lists
and CSR, the remaining nondeterminism is the device summation order. R2's
cell-order check was not needed. `rebalance()` raised the count by exactly
one at every rank count on both backends.

**Build:** `make -k -j 16` of the ten named targets in `build-tuolumne/`
(the gate's six plus `Canopy_Test_{FarFieldContract,SingleSolve}_MPI_{SERIAL,HIP}`
to show they compile), then the two `MultiSolve` targets again after
`5bd8c7e`. `spack env activate` is blocked in the loop, so `make` ran
without it, with the build's cached compiler paths, as in T2. I compiled
`tstMultiSolve_SERIAL.cpp` (at `beaf426`) once with the build's flags plus
`-Wall -Wextra` into `/tmp`. Its four warnings all predate T3:
`Canopy_CommunicationPlan.hpp:1429`, `Canopy_DownwardSweep.hpp:3411`
(formerly `:3390`; T3's added lines shifted it) and
`Canopy_TreeBuilder.hpp:245,464`. None of them is in the tests or in the lines
T3 changed.

**Affects:**

- T5: the admissible branch calls `_finish_topology_stable` or its
  equivalent, which passes `TopologyChange::None`, so the list is kept with
  no further change. `None` is correct only while the cell list (keys and
  order), the owners and the communication plan are those the list was built
  against. Under `rebin` that holds by construction. A branch that changes
  ownership or rebuilds the communication plan must pass `Changed`, or call
  `invalidate_interaction_list()`.
- T5/T6: `MultiSolve` cases that assume a stable tree should not assume it at
  np 5 for `StableTree_Migrate`'s configuration.

## T3 review

**Verdict:** Passed
**Reviewed:** `beaf426^..5bd8c7e`
**Evidence:** implementing session's jobs, output read.

- `f3pkyTarG96w` (`scripts/tuolumne/run_ctest_cheap_t3_serial.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t3-serial.f3pkyTarG96w.log`, kept
  `ctest-cheap-t3-serial.f3pkyTarG96w.LastTest.log`): COMPLETED, rc 0, queue
  wait 6.3 min, run time 7.5 min. Echoes HEAD `5bd8c7e`; the only later commit
  (`b160ce8`) touches `tasks/` only. The three test binaries are newer than
  every source they include (`src/Canopy_DownwardSweep.hpp`,
  `src/Canopy_Solver.hpp`, `tests/tstDownwardSweep.hpp`, `tests/tstMultiSolve.hpp`),
  so they were built from the committed code. 18/18
  `^Canopy_Test_(DownwardSweep|MultiSolve|CartesianTaylorSolve)_MPI_SERIAL_np_[1-6]$`
  passed. `[t3-twin]` at np 1–4 and 6: 5 stable migrates, `kept_builds 1`,
  `twin_builds 6`, `bitwise 1`, every max difference 0. At np 5: 4 stable and
  1 fallback, `kept_builds 2`, bit for bit.
- `f3pm6AagWTm9` (`run_ctest_cheap_t3_hip.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t3-hip.f3pm6AagWTm9.log`, kept
  `ctest-cheap-t3-hip.f3pm6AagWTm9.LastTest.log`): COMPLETED, rc 0, queue
  wait under 1 s, run time 2.7 min, HEAD `5bd8c7e`; 12/12 HIP np 1–4 passed.
  `[t3-twin]` at np 1–4: `kept_builds 1`, `twin_builds 6`, worst differences
  6.0e-17 (position), 1.3e-15 (velocity), 6.3e-15 (gradient), within
  `pos_tol` 6.8e-9 and `vel_tol` 1.9e-5.
- `DownwardSweepCaching.setupTopologyNoneKeepsList` is OK at every rank count
  on both backends.

Both directions: the count stays flat across every stable `migrate()` and the
kept run matches the twin. The count rises by one after the np 5 fallback and
after the closing `rebalance()`, which the test asserts at every rank count.
In the unit case, `setup(Changed)` rebuilds the list and `setup(None)` keeps a
flag that is already dirty. The Met. paragraph agrees with every output.

Reading: under `None`, `setup()` returns after refreshing the per-depth lists,
`_particle_cell_idx` and `_locals`, and before the block that drops the CSR
views and sets the dirty flag. `build_interaction_list_device` reads only the
communication plan's lists, cell indices, depths and `owner_rank`; it reads no
particle counts or positions. `_finish_topology_stable` does not call
`refresh_ownership_for_current_tree`, and it reuses `_comm_plan`, so `None` is
correct there. `_push_root_half_width` runs before `setup` and still marks the
list dirty on a half-width change. Every `DownwardSweep::setup` caller passes
a tag. The two-argument form is gone from `src`, `tests` and `examples`, and
`examples/` has no caller. No README text names the signature. **Removes** is
nothing, and the diff deleted no call site.

Mechanical pass (`review_checks.py`): K4 (8) and M3 (3) are host mirrors and
`MPI_Gather(v)` on `std::vector` host buffers in the new tests' comparison
code, after `Kokkos::fence()` in `integrate`; dismissed. S2 (2) are prose
comments that name `setup( ..., TopologyChange::Changed )`; dismissed. The
added lines have no history-narrating comment, TODO or `#if 0`. The one new
kernel (`MultiSolve::kept_ilist_integrate`) uses `KOKKOS_LAMBDA` and captures
locals. The prompt file `tasks/cheap-maintain_T3.md` is gone. The two job
scripts in `scripts/tuolumne/` are the criterion's run scripts, as in T1 and
T2. The `tasks/cheap-maintain.md` line corrections in `beaf426` are logged in
`## T3`.

1. [nit] `src/Canopy_DownwardSweep.hpp:992-996`: the `_interaction_list_dirty`
   comment breaks mid-sentence ("set it\n// to true; the\n// builder clears
   it"). Reflow those lines when a later task edits them. Accepted.

**Affects:** none

## T4

**Commits:** `98d1603` (`TreeBuilder::rebin`, `RebinResult`, the device
mirrors, `TIMER_MAINT_REBIN`, the three `TreeBuilder` cases, job scripts);
this section and the design doc's T4 status in the commit that follows.

**Jobs:**

- `f3pmD44CnQ7H`: `scripts/tuolumne/run_ctest_cheap_t4_serial.flux`, HEAD
  `98d1603`, clean `src`/`examples`/`tests`. Output
  `build-tuolumne/canopy-ctest-cheap-t4-serial.f3pmD44CnQ7H.log`, kept
  `build-tuolumne/ctest-cheap-t4-serial.f3pmD44CnQ7H.LastTest.log`. rc 0,
  6/6 passed, 1.2 min. This is the SERIAL half, with both directions: the
  unmoved and displaced cases (`strays 0`) and the strays case
  (`strays == np`).
- `f3pmDhjW1mfd`: `scripts/tuolumne/run_ctest_cheap_t4_hip.flux`, HEAD
  `98d1603`, clean tree. Output
  `build-tuolumne/canopy-ctest-cheap-t4-hip.f3pmDhjW1mfd.log`, kept
  `build-tuolumne/ctest-cheap-t4-hip.f3pmDhjW1mfd.LastTest.log`. rc 0, 4/4
  passed, 50 s. This is the HIP half, with the same directions.

The two jobs ran one after the other. Both binaries were built from clean
objects at `98d1603` (the md5s and mtimes are echoed in each output).

**Decisions made before this session** (from the T4 prompt):

- `struct RebinResult { long long strays; int max_leaf_count; }` sits at
  namespace scope beside `CellInfo`, so `Solver` can name it without the
  builder's template arguments.
- The child table is filled by key lookup (`child_key(k, oct)` in
  `_cell_lookup`), indexed by octant, with −1 where the child does not exist.
  It does not reuse `UpwardSweep::_d_cell_children`, whose slots equal octants
  only on a complete, unbalanced tree. Built this way, the table is right for
  any tree.
- The device mirrors (centre, half-width, `is_leaf`, child table, per-cell
  count) are labelled member Views, rebuilt at the very end of `build()`,
  after `balance()`. `rebin` throws `std::logic_error` if no `build()` has
  run, or if `update()` has changed the cell list since the last `build()`.
  `Solver` never calls `update()`.
- A particle outside the closed root cube is a stray, checked before the
  descent. A particle that reaches an internal cell with no child in its
  octant is a stray. A stray's key is `ROOT_KEY`, and it counts in no cell.
- Per-cell local counts use `Kokkos::atomic_add` on the device, then a fence,
  a host mirror and one `MPI_Allreduce` over the dense array indexed by the
  replicated cell list. Each internal cell's `global_count` is the sum of its
  children's, from one reverse host pass over the cells (O(cells)). `strays`
  is a second `MPI_Allreduce` (`MPI_LONG_LONG`). `max_leaf_count` is computed
  on the host from the reduced counts.
- `_particle_keys` is resized to `num_local_particles` when its extent
  differs.
- `rebin` does not time itself. T5 wraps the call in `Solver` with
  `TIMER_MAINT_REBIN`.

**Decisions made in this session:**

- The descent builds each particle's key as it goes (`key = child_key(key,
  oct)`), so no device copy of the cell keys is needed. The mirrors are the
  five the prompt names: `_d_cell_center`, `_d_cell_half_width`,
  `_d_cell_is_leaf` (`int`), `_d_cell_children` (`int*[8]`) and
  `_d_cell_count`, labelled `TreeBuilder::rebin_cell_*`. A private
  `build_rebin_mirrors()` fills them, and is called after `_tree_valid = true`
  at the end of `build()`. Nothing else in `build()` changed.
- The flag is `_rebin_mirrors_valid` (default `false`). `build_rebin_mirrors()`
  sets it. `update()` clears it at step 4, just before
  `reassign_all_particle_keys`, which is the first point where `update()` can
  change the cell list. An `update()` that returns earlier (no particle left
  its leaf), or that calls `build()`, leaves the mirrors valid, and they are
  then correct.
- The root's index comes from `_cell_lookup`. An empty tree (no particles
  anywhere) has no root, and every particle there would be a stray.
- The internal-cell pass sets every cell to its reduced count (0 for internal
  cells), then walks the cells in reverse and adds each non-root cell into its
  parent (`_cell_lookup.at(parent_key)`). This relies on `_cells` being in
  ascending key order, which `build()` and `balance()` both guarantee.
- Tests, all at `max_depth` 10 with `draw_tol` and balance off, on both
  `CompleteOctantsTest` draws:
  - `TreeBuilder.rebinUnmoved`: with and without complete octants. Keys are
    compared element for element against a host copy of `build()`'s keys (a
    `deep_copy` into a separate View, because `rebin` reuses the key View
    when the extent matches, and on SERIAL `create_mirror_view_and_copy`
    would alias it). Also checked: every cell's key and `global_count`,
    `strays == 0`, and `max_leaf_count` against both `build()`'s largest leaf
    and the brute force.
  - `TreeBuilder.rebinDisplaced`: complete octants. Each particle moves
    0.1 × (2 × the smallest leaf half-width) along a unit vector from
    `mt19937(4242 + 7919·rank + draw)`. Asserts `strays == 0` (from both
    `rebin` and the brute force), every key and every leaf count equal to the
    brute force, `max_leaf_count` equal to the brute-force maximum, and the
    root's `global_count` equal to the global particle count.
  - `TreeBuilder.rebinStrays`: no complete octants. It takes the first
    internal cell in list order with a missing child and moves local particle
    0 on every rank to that child's centre (`child_center`). Asserts
    `strays == nprocs`, the moved particle's key is `ROOT_KEY`, and the other
    keys, the leaf counts and the maximum match the brute force.
  - The brute force (`RebinTest::brute_force`) is a host descent over its own
    key→index map with `which_octant` and the same closed-cube test. It
    all-reduces its counts, so it is independent of `rebin`'s device tables.
- `tests/tstTreeBuilder.hpp`: the header of `testCompleteOctantsOffDirection`
  now reads "the cell list has no empty cell" (`## T2 review` nit 1).
  `src/Canopy_Solver.hpp:164` is left for T5.

**Signatures added:** `struct RebinResult { long long strays; int
max_leaf_count; }` (namespace `Canopy`);
`template <class PositionType> RebinResult TreeBuilder::rebin( PositionType
positions, int num_local_particles )` (public, collective); private
`TreeBuilder::build_rebin_mirrors()`; private members `_d_cell_center`,
`_d_cell_half_width`, `_d_cell_is_leaf`, `_d_cell_children`, `_d_cell_count`
and `_rebin_mirrors_valid`; `Canopy::Profiling::TIMER_MAINT_REBIN =
"maint_rebin"`. No existing signature changed.

**Removes:** nothing. `update()` keeps its callers
(`examples/01_development/development.cpp:235`, `tests/tstTreeBuilder.hpp:230`),
and `reassign_all_particle_keys` is still called by `update()`.

**Bugs only running revealed:** none. Both jobs passed on the first
submission.

**Results** (`[t4-rebin]`, identical on SERIAL and HIP at np 1–4):

```
                          np1   np2   np3   np4   np5   np6
unmoved  max (draw 0)      31    32    32    32    32    32   = build max = brute max, both flags
unmoved  max (draw 1)       8     8     8     8     8     8
displaced changed_leaf d0  48   141   241   339   422   265
displaced changed_leaf d1 134   156   114   123   119   150
displaced max d0 / d1    31/8  34/9  33/9  33/9  33/9  33/9   = brute max; strays 0
strays (no complete)        1     2     3     4     5     6   = np, both draws
```

The displacement was 9.37e-4 on draw 0 (4.69e-4 at np 6, where the tree is
one level deeper) and 2.26–2.34e-4 on draw 1. After displacement a leaf can
hold more than `ncrit` (34 > 32 at np 2). That is the occupancy that T5's
`max_leaf_occupancy_factor` bounds.

**Doc corrections** (cosmetic, in `tasks/cheap-maintain.md`):
`src/Canopy_TreeBuilder.hpp` citations moved by T4's additions, and some had
already drifted. `which_octant` is now `:466-478` (T4 Reference). The
`update()` call is at `tests/tstTreeBuilder.hpp:230` (T4 Removes). The
refinement loop is `:938-1018`, with the drop at `:956` (Problem and Current
state). The root centre is `:818-820`, `update()` `:1492`, `needs_rebuild`
`:1457`, and `reassign_all_particle_keys` `:585-681` (Conventions). The
pruned-child branch is `:647-667` (Current state). T2's own Reference
(`:750-1000`) is left as written for T2's DONE entry.

**Build:** `make -j 16 Canopy_Test_TreeBuilder_MPI_SERIAL
Canopy_Test_TreeBuilder_MPI_HIP` in `build-tuolumne/`, without `spack env
activate` (blocked in the loop), as in T2 and T3. Both object files were then
deleted and the two targets rebuilt before the jobs. I compiled
`tstTreeBuilder_SERIAL.cpp` once with the build's flags plus `-Wall -Wextra`
into `/tmp`. Its five warnings all predate T4:
`Canopy_CommunicationPlan.hpp:1429`, `Canopy_DownwardSweep.hpp:3411`,
`Canopy_TreeBuilder.hpp:269` (`-Wreorder-ctor`, formerly `:245`) and `:499`
(unused `inf`, formerly `:464`), and `tests/tstTreeBuilder.hpp:479`.

**Affects:**

- T5: call `rebin( positions, num_local )` on every rank, including ranks with
  0 local particles. It makes two `MPI_Allreduce`s. Both `RebinResult` fields
  are global, so a branch on them is rank-uniform. `rebin` overwrites every
  cell's `global_count` and `particle_keys()`, so a branch that rejects the
  kept tree must run a fresh `build()` before anything reads them. `rebin`
  throws if `update()` has run since the last `build()`. Wrap the call in
  `TIMER_MAINT_REBIN`. After `redistribute` changes the local count, call
  `rebin` again; it resizes `particle_keys()`. The child table follows
  `_cell_lookup`, so `rebin` is correct on a balanced tree too. The
  balance-with-complete-octants refusal (`## T2 review` finding 3) is still
  T5's.

## T4 review

**Verdict:** Passed
**Reviewed:** `98d1603^..98d1603`
**Evidence:** implementing session's jobs, output read.

- `f3pmD44CnQ7H` (`scripts/tuolumne/run_ctest_cheap_t4_serial.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t4-serial.f3pmD44CnQ7H.log`, kept
  `ctest-cheap-t4-serial.f3pmD44CnQ7H.LastTest.log`): COMPLETED, rc 0, queue
  wait 1 s, run time 1.2 min. Echoes HEAD `98d1603`; the binary's mtime
  (11:08:12) follows the commit (11:07:28), and the only later commit
  (`b42a10b`) touches `tasks/` only. 6/6
  `^Canopy_Test_TreeBuilder_MPI_SERIAL_np_[1-6]$` passed, with
  `rebinUnmoved`, `rebinDisplaced` and `rebinStrays` OK at every rank count.
- `f3pmDhjW1mfd` (`run_ctest_cheap_t4_hip.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t4-hip.f3pmDhjW1mfd.log`, kept
  `ctest-cheap-t4-hip.f3pmDhjW1mfd.LastTest.log`): COMPLETED, rc 0, queue wait
  under 1 s, run time 50 s, HEAD `98d1603`; 4/4 HIP np 1–4 passed, the same
  three cases OK.

Both directions, from the `[t4-rebin]` lines: unmoved, on both draws with and
without complete octants, `key_differ 0`, `cell_differ 0`, `strays 0`, and
`max_leaf_count` equal to `build()`'s largest leaf and the brute force.
Displaced by 0.1 of the finest leaf width with complete octants, `strays 0`
while 48–422 particles change leaf, and `max_leaf_count` equals the
brute-force maximum. Without complete octants, a particle moved into a pruned
child strays on every rank: `strays` equals np at 1–6 SERIAL and 1–4 HIP, and
its key is `ROOT_KEY`. The HIP lines equal the SERIAL lines. The Met. paragraph
agrees with every output.

Reading: the descent is one `KOKKOS_LAMBDA` `parallel_reduce` that captures
local View copies and the `int root`; `which_octant` is a static
`KOKKOS_INLINE_FUNCTION` and `child_key` a free one, so no `this` is captured,
and the `>=` tie rule is `build()`'s. The only host transfer in `rebin` is the
per-cell count mirror (`create_mirror_view_and_copy`, which fences, after an
explicit `Kokkos::fence()`), handed to one `MPI_Allreduce` over the dense
array indexed by the replicated cell list, then the strays `MPI_Allreduce`.
The only early exit (`std::logic_error` when the mirrors are invalid) depends
on replicated state, so every rank makes both collectives in the same order.
The mirrors are labelled members allocated in `build()` and reused. The
reverse pass that sums children into parents relies on ascending key order,
which the log records. Every touched file is in **Fill in** or is a criterion
run script, as in T1–T3. **Removes** is nothing; the diff deleted no call
site, and `update()` and `reassign_all_particle_keys` keep their callers. The
prompt file `tasks/cheap-maintain_T4.md` is gone.

Mechanical pass (`review_checks.py`): K4 (21) are the mirror fill in
`build_rebin_mirrors()` (once per `build()`, by design), the count reset and
mirror in `rebin`, and host copies in the new tests; dismissed. M3 (2) are the
fenced host count mirror and the brute force's `std::vector` buffers;
dismissed.

1. [nit] `src/Canopy_Profiling.hpp:186`: the comment on `TIMER_MAINT_REBIN`
   names `MaintainPolicy::AdmissibleTopology`, which T5 has not yet added.
   T5 makes it true; if T5 changes the name, update the comment there.
   Accepted.

**Affects:** none

## T5

**Commits:** `da5bcdb` (Solver policy, refusals, admissible branch,
`_sort_and_setup_kept`, balance with complete octants, tests, replay flags,
README, job scripts); `13768da` (the `AutoAdmissible` comment states the
measured probe bound); this section and the design doc's T5 status in the
commit that follows.

**Jobs:**

- `f3pmoonVEMSX`: `scripts/tuolumne/run_ctest_cheap_t5_serial.flux`, HEAD
  `13768da`, clean `src`/`examples`/`tests`, binaries rebuilt from clean
  objects. Output `build-tuolumne/canopy-ctest-cheap-t5-serial.f3pmoonVEMSX.log`,
  kept `build-tuolumne/ctest-cheap-t5-serial.f3pmoonVEMSX.LastTest.log`.
  COMPLETED, rc 0, 18/18 in 3.4 min. This is the SERIAL half, with both
  directions: Migrate kept the list, and the 1.0001 arm hit LeafOccupancy.
- `f3pmrHHvvD6P`: `scripts/tuolumne/run_ctest_cheap_t5_hip.flux`, HEAD
  `13768da`, clean tree, clean-object binaries. Output
  `build-tuolumne/canopy-ctest-cheap-t5-hip.f3pmrHHvvD6P.log`, kept
  `build-tuolumne/ctest-cheap-t5-hip.f3pmrHHvvD6P.LastTest.log`. COMPLETED,
  rc 0, 12/12 in 2.3 min. This is the HIP half, with the same directions.
- Measurement passes, superseded only because `13768da` edits a comment
  afterwards: `f3pmhesuzNsH` (SERIAL, HEAD `da5bcdb`, 18/18, output
  `build-tuolumne/canopy-ctest-cheap-t5-serial.f3pmhesuzNsH.log`, kept
  `ctest-cheap-t5-serial.f3pmhesuzNsH.LastTest.log`) and `f3pmjeWA1f8b` (HIP,
  HEAD `da5bcdb`, 12/12, output
  `build-tuolumne/canopy-ctest-cheap-t5-hip.f3pmjeWA1f8b.log`, kept
  `ctest-cheap-t5-hip.f3pmjeWA1f8b.LastTest.log`). Their `[t5-admissible]`
  lines and probe maxima are identical to the final runs'.

All four jobs ran one after another, never two at once.

**Decisions made before this session** (from the T5 prompt):

- Balancing with complete octants is fixed in T5, not refused. With
  `complete_octants` set, `refine_leaves_occupied` emits all eight children
  of every leaf it refines, an empty one as a leaf with `global_count = 0`
  (`if ( g == 0 && !_complete_octants ) continue;`). Without it, it emits
  only occupied children, as before. The README Known Issue "Tree balancing
  does not keep complete octants" is deleted, and `AdmissibleTopology`
  together with balancing is a supported combination with no refusal. This
  closes `## T2 review` finding 3.
- R3 is not mitigated. Nothing filters empty sources and nothing narrows the
  completion.
- The admissible branch never calls `build()` on the kept path. The Migrate
  path is: `rebin` → `redistribute` → `rebin` → imbalance → the shared tail.
  The shared tail is `_sort_and_setup_kept`, factored out of
  `_finish_topology_stable`: `sort_particles_by_leaf`, then the sweep setups
  with `TopologyChange::None`, then the comm-plan timer print.
  `_finish_topology_stable` is `build()` followed by that tail, unchanged in
  behaviour for `migrate()` and `ExactTopology`.
- A rejected kept tree (strays, occupancy or imbalance) is replaced by a fresh
  `build()` (timed as `builder_build`), followed by `_finish_topology_change`.

**Decisions made in this session:**

- The admissible branch is a private `_auto_maintain_admissible`, entered from
  `auto_maintain` after the shared escape check. `auto_maintain`'s
  `ExactTopology` code is unchanged.
- `_rebin<PositionIdx>(particles)` wraps each `rebin` call in
  `TIMER_MAINT_REBIN`. `TIMER_MAINT_ADMISSIBILITY` (`"maint_admissibility"`)
  spans the first `rebin`, the occupancy test, `redistribute` (still also
  timed as `redistribute`), the second `rebin`, and the imbalance.
- The imbalance is a new collective helper, `_rank_imbalance()`: one
  `MPI_Allreduce(MPI_MAX)` of `_num_local`, divided by the sum of the leaves'
  `global_count` over nprocs. `_fill_report` now calls it too, so the
  report's `rank_imbalance` is computed the same way as before. The check
  runs after `redistribute` and the second `rebin`, per `## T1` Affects.
- Occupancy test: `max_leaf_count > max_leaf_occupancy_factor * ncrit`, in
  doubles. The Solver stores `ncrit`.
- `_fill_report` gains a trailing `long long strays = -1`. Under
  `AdmissibleTopology`, a Migrate or Rebalance reports `keys_changed` −1 and
  `strays` from the first `rebin`. That count is the kept tree's, also on a
  Rebalance, where the other fields describe the fresh tree. An escape
  Rebuild reports `Escaped`, −1, −1 under both policies.
- The refusal checks use `!(x > 1.0)` and `!(x >= 0.0)`, so a NaN is refused
  too. The messages name `FmmConfig::<field>`.
- `[Canopy diag] auto_maintain policy=Admissible strays=… max_leaf=…
  imbalance=… action=…` goes to stderr in profiling builds, as the
  `ExactTopology` lines do.
- Tests:
  - `testMultiStepGravity` gains trailing `maintain_policy`,
    `max_leaf_occupancy_factor` and `MaintainTrace* trace`, all defaulted, so
    every existing call is unchanged. With a trace it records each step's
    action, reason, strays, max leaf, imbalance and the build count after
    each solve. It does one extra solve after the loop, so that the last
    maintenance call has a count to compare against.
  - The `TreeBuilder` off direction compares the balanced list with
    `complete_octants` omitted against explicit `false`, key for key with
    every field, plus the particle keys and "no empty cell". It also requires
    the off balance to add cells on draw 1. This is T2's settled form of the
    comparison. The binary contains no build of the code before T5.
  - The on direction uses both `CompleteOctantsTest` draws: draw 0 at
    `max_depth` 10, and draw 1 at `max_depth` 8, the fixture
    `balancePassBoundAndDepthReport` is known to balance. It requires
    `cells_added > 0` on draw 1 only.
- Cosmetic: the `Canopy_Solver.hpp` comments at the `m2l_op_count_cap`,
  `tree_balance_max_level_delta` and `complete_octants` fields are rewritten
  in the present tense (`## T2 review` nit 1). So are the `Reason` comment
  and `auto_maintain`'s header, which now describes both policies. The
  `TIMER_MAINT_REBIN` comment now matches the code (`## T4 review` nit 1).
  `TreeBalanceStats::cells_added` reads "cells the pass created". In the
  README, the `reason` and `strays` rows are rewritten. The
  `num_empty_leaves` row no longer says it is always 0 (stale since T2). The
  `indexed_comm_plan` row's "auto_maintain chooses" is qualified with
  `ExactTopology`. The `maintain_replay` `REPLAY_CONFIG` line prints the
  three new settings.

**Signatures added or changed:** `enum class Canopy::MaintainPolicy {
ExactTopology, AdmissibleTopology }`. `FmmConfig::maintain_policy`,
`::max_leaf_occupancy_factor` (2.0) and `::rebalance_imbalance_tolerance`
(0.10). Private `Solver::_auto_maintain_admissible`, `_rebin`,
`_rank_imbalance` and `_sort_and_setup_kept`. `_fill_report( action, reason,
keys_changed, strays = -1 )`. Members `_ncrit`, `_maintain_policy`,
`_max_leaf_occupancy_factor` and `_rebalance_imbalance_tolerance`.
`Canopy::Profiling::TIMER_MAINT_ADMISSIBILITY`. Test helpers:
`MaintainTrace`, `testAutoAdmissibleArm`, `expectSolverRefuses`,
`admissibleConfig`, and the three new trailing parameters of
`testMultiStepGravity`. No public signature changed. Replay flags:
`--maintain-policy exact|admissible`, `--max-leaf-occupancy-factor F` and
`--rebalance-imbalance-tolerance X`. `maintain_replay` was built, not run.

**`AutoAdmissible` counts** (`[t5-admissible]`: Migrate / Rebalance /
Rebuild; identical on SERIAL and HIP at np 1–4, and the SERIAL measurement
pass equals the final one):

```
             factor 2.0             factor 1.0001
np 1         4 / 0 / 4              3 / 1 (LeafOccupancy) / 4
np 2-5       1 / 5 (LeafOcc.) / 2   1 / 5 (LeafOcc.) / 2
np 6         1 / 5 (LeafOcc.) / 2   0 / 6 (LeafOcc.) / 2
```

Every Migrate has `reason` None, and every Rebalance in either arm has
`LeafOccupancy`. No `Strays` or `RankImbalance` occurred, and `strays` was 0
on every non-Rebuild step. The build count was flat across each Migrate and
+1 across each Rebalance and Rebuild. In the factor-2.0 arm at np 1 the
sequence is M M M R(Escaped) R R M R: the kept tree survives three
evaluations, and the final M follows a rebuilt tree. At np 2–6 only step 0
keeps the tree.

**Probe deviation:** the worst per-step `field_err` over both arms is
9.5091e-7 at np 3, at step 0 on the setup tree, on both backends. The other
maxima: 4.97e-8 at np 1, 7.34e-7 at np 2, 7.25e-7 at np 4, 7.54e-7 at np 5,
7.04e-7 at np 6. Doubled, that is 1.9018e-6, which rounds to 1.9e-6, the same
derivation as `AutoRebalance`'s (its own 9.509e-7 × 2). The bound is
therefore 1.9e-6, no looser than `AutoRebalance`'s. The step-0 tree differs
from `AutoRebalance`'s only by its empty leaves, and the field agrees with
it to about 1e-15.

**Bugs only running revealed:** none in the code. The first build failed on
my unqualified `P_ORDER` in two new test functions (fixed by `using
namespace MultiSolveTest`, before the commit). One finding about the fixture
explains the counts above and matters for T6:

- `AutoRebalance`'s configuration runs unsoftened. At np ≥ 2 a close
  encounter flings a particle out at step 1 or 2. `AutoRebalance` itself
  shows `prev_action Rebuild` with `root_hw` growing from 0.64 to 115 over the
  run. After that every rebuilt tree is a few cells, with leaves at
  `max_depth` 6 holding 140–1051 particles, far above `2 × ncrit = 32`. Under
  `AdmissibleTopology`, a tree whose depth-limited leaves already exceed the
  occupancy limit is rejected for `LeafOccupancy` at every evaluation, even
  freshly built. That is why np 2–6 keep the tree only at step 0. The test
  asserts what the prompt asks (Migrate > 0, the count flat across each
  Migrate). It does not, and cannot on this fixture, show a long kept run.

**Build:** `make -j 16` of the six gate targets plus `maintain_replay` in
`build-tuolumne/`, without `spack env activate` (blocked in the loop), as in
T2–T4. Before the final jobs, the six targets' object files were deleted and
the targets rebuilt. `tstMultiSolve_SERIAL.cpp` and
`tstTreeBuilder_SERIAL.cpp` were compiled once with the build's flags plus
`-Wall -Wextra` into `/tmp`. Their warnings all predate T5:
`Canopy_CommunicationPlan.hpp:1429` and `Canopy_DownwardSweep.hpp:3411`
(unused parameters), `Canopy_TreeBuilder.hpp:269` (`-Wreorder-ctor`) and
`:501` (unused `inf`, formerly `:499`, moved by T5's comment lines), and
`tests/tstTreeBuilder.hpp:479`. None is in a line T5 changed.
`grep -n 'does not keep complete octants\|see Known Issues' README.md` prints
nothing.

**Affects:**

- T6: the kept path's cost inputs are `maint_rebin` (two calls per kept
  evaluation), `maint_admissibility` (which contains both rebins and
  `redistribute`), `redistribute`, `sort_by_leaf` and `maint_sweep_setup`.
  No `builder_build`, `comm_plan_build`, `repartition` or `dn_build_ilist`
  runs on that path. Against those savings, the empty leaves' `m2l_kernel` +
  `p2p_total` overhead remains: +875 ms at np 1, +255 ms at np 4 (`## T2`).
  Run the replay with `--maintain-policy admissible --complete-octants 1`.
  The `REPLAY` line's `strays=` now carries the kept tree's count.
- T6/R3: the R3 decision is still open, and belongs before T6, from these
  measured costs. T5 implements no mitigation.
- T6: a tree whose depth-limited leaves exceed `max_leaf_occupancy_factor ×
  ncrit` right after a fresh build is rejected at every evaluation (see
  above). The replay's largest leaf is 64 at `ncrit` 64, so this should not
  bind there, but a `dense/` Rebalance with `reason=LeafOccupancy` right
  after a Rebalance would point to it.

## T5 review

**Verdict:** Passed
**Reviewed:** `da5bcdb^..13768da`
**Evidence:** implementing session's jobs, output read.

- `f3pmoonVEMSX` (`scripts/tuolumne/run_ctest_cheap_t5_serial.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t5-serial.f3pmoonVEMSX.log`, kept
  `ctest-cheap-t5-serial.f3pmoonVEMSX.LastTest.log`): COMPLETED, rc 0, queue
  wait 10 s, run time 3.4 min. Echoes HEAD `13768da`; 18/18
  `^Canopy_Test_(MultiSolve|TreeBuilder|DownwardSweep)_MPI_SERIAL_np_[1-6]$`
  passed. The `MultiSolve_SERIAL` binary predates the `13768da` commit time,
  but that commit changes only a comment in `tests/tstMultiSolve.hpp`, and
  the only later commit (`bcff44c`) touches `tasks/` only.
- `f3pmrHHvvD6P` (`run_ctest_cheap_t5_hip.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t5-hip.f3pmrHHvvD6P.log`, kept
  `ctest-cheap-t5-hip.f3pmrHHvvD6P.LastTest.log`): COMPLETED, rc 0, queue wait
  12 s, run time 2.3 min, HEAD `13768da`; 12/12 HIP np 1–4 passed.

Both directions, from the `[t5-admissible]` and `[t5-balance]` lines, equal on
the two backends: in the factor-2.0 arm every Migrate has reason None and
`ilist_builds` flat across it (4 at np 1, 1 at np 2–6), and every Rebalance
and Rebuild raises it by one. The 1.0001 arm has Rebalance with
`LeafOccupancy` at every rank count. The three refusal cases and
`completeOctantsBalance` are OK at every rank count; draw 1 balances with
744–840 cells added on, 27–68 off. The Met. paragraph agrees with every
output.

Reading: the admissible branch branches only on `RebinResult` (global) and
`_rank_imbalance()` (all-reduced), so every rank makes the same collectives.
The kept path changes neither the cell list, nor ownership (`redistribute` is
`migrate_particles` only; no `refresh_ownership_for_current_tree`), nor the
communication plan, which reads keys, geometry and owners and never
`global_count` (`## T2` audit), so `TopologyChange::None` is valid there. A
rejected tree is replaced by `build()` before `_finish_topology_change`, as
`## T4 review` Affects requires. `refine_leaves_occupied` appends children
after their parents, so `rebin`'s reverse pass still holds on a balanced tree,
and `build_rebin_mirrors()` runs after `balance()`. No new kernel in
`Canopy_Solver.hpp`. Every touched file is in **Fill in** or is a criterion
run script, as in T1–T4. **Removes**: the Known Issue text is gone from
README, `src`, `tests` and `examples`. The diff made nothing dead:
`_finish_topology_stable` keeps its `migrate()` and `ExactTopology` callers,
and `_fill_report`'s imbalance moved into `_rank_imbalance()`, which both
callers use. The prompt file `tasks/cheap-maintain_T5.md` is gone.

Mechanical pass (`review_checks.py`): K4 (3) are host mirrors in the new
`tstTreeBuilder.hpp` checks; S2 (5) are prose comments in `auto_maintain`'s
header and the `Reason` comment; both dismissed. M1 (1) is finding 1.

1. [nit] `src/Canopy_Solver.hpp:864`: the new `[Canopy diag]` line takes its
   rank from `MPI_COMM_WORLD`, not `_comm`, as the existing diagnostic lines
   do; under a sub-communicator the line is printed by the wrong rank or not
   at all. Profiling-only output. Accepted; fold into any later edit that
   touches the diagnostic lines.
2. [follow-up] `AutoAdmissible`'s fixture (`## T5`, "Bugs only running
   revealed") keeps the tree for only one evaluation at np 2–6, and there the
   1.0001 arm's Rebalances fall on post-Rebuild trees that both arms reject,
   so the failure direction is distinct from the on direction only at np 1
   and np 6. The criterion as written is met. A long kept run is first
   exercised by T6's replay.
3. [follow-up] No test reaches `Reason::Strays` or `Reason::RankImbalance`
   through `auto_maintain`. Both are reachable only by fixtures the design
   did not ask for (strays need a non-complete tree, which the constructor
   refuses; imbalance needs a tolerance tighter than the redistributed
   counts). A `MultiSolve` arm with `rebalance_imbalance_tolerance` 0 at
   np ≥ 2 would cover the latter, if wanted.

**Affects:** none

## R3 decision

**Commits:** the design-doc commit that adds T5b.

R3 is mitigated before T6, by a new task, T5b: a live set inside the
complete-octant tree (design, Approach "Live cells"). The communication plan's
traversal skips every pair that names an empty leaf touching no occupied
leaf. The tree stays complete, so `rebin` still never strays.

Alternatives considered and rejected:

- **Filter empty sources out of the device CSR at build time.** The pairs are
  still traversed and classified first, so any that fall back still cost the
  fallback table. Worse, a leaf flipping between empty and occupied changes
  the filtered list, so `dn_build_ilist` (about 380 ms at np 1, `## T1`) would
  run again at nearly every evaluation: the replica counts 6–15 first
  particles and 6–19 last particles per level pair (`## Measurements`).
- **Complete only the octants adjacent to an occupied leaf.** A particle that
  moves past the completed ring reaches a missing child, strays, and forces a
  Rebalance. The flip comes back as Rebalances. The live set keeps the
  missing octants in the tree as pruned leaves, so the same motion is a
  cheaper `OutsideLiveSet` check rather than a stray.
- **Prune a leaf once it has been empty for K consecutive evaluations.**
  Pruning takes effect only when the plan and the interaction list are
  rebuilt, and those rebuilds are what the kept path avoids, so the counter
  would schedule extra rebuilds as the sheet leaves cells empty behind it. It
  also says nothing about whether a pruned cell can be re-entered: that
  depends on distance from the particles, not on time empty. The flicker on
  the replay is a particle crossing into a touching cell, which the one-cell
  halo already keeps live. Occupancy history stays useful for choosing what
  is live at a rebuild that happens anyway (design R8).

Two facts behind the design, from reading the code, not from a run:

- With balancing off, complete octants add only empty leaf children to cells
  the build already splits. The traversal's decisions read each cell's
  `is_leaf`, centre and half-width, which are unchanged for occupied cells. So
  the plan's pairs between occupied cells should equal the tree without
  empty leaves' pairs, key for key. T5b's `liveSetKeepsOccupiedPairs` tests
  this.
- `## T2` attributes `m2l_kernel`'s 9.2× growth to the per-pair fallback
  from `ilist_s5_fallback_table` (14.1 → 47.4 ms) alone; the count was not
  printed. T5b's first step prints the breakdown, by range guard and by
  count cap.

**Affects:**

- T5b: new, depends on T5.
- T6: depends on T5b instead of T5. Its replay adds `--empty-leaf-pairs
  near-occupied`, it counts `OutsideLiveSet` Rebalances, and the default
  decision covers `empty_leaf_pairs`.

## T5b

**Commits:**
- `8605f47` (step 1): `EmptyLeafPairs`, stored only; `FmmConfig::empty_leaf_pairs`; the replay's `--empty-leaf-pairs` flag and fallback fields; `for_each_touching_leaf` factored out of `balance()`; `run_maintain_replay_live.flux`.
- `ca3efdd`: the live set, the traversal masks, the accessors, the `OutsideLiveSet` checks, the report fields, `TIMER_COMMPLAN_LIVE_SET`, the tests, README and the ctest scripts.
- `719ebc5`: `OutsideLiveSet_Rebalances` draws σ 0.01.
- `e81b828`: that test asserts the 1e-12 first-solve comparison (decision B below).

This section and the design doc's T5b status are in the commit that follows.

**Jobs:**

- `f3pn76nmNrjq`: `scripts/tuolumne/run_maintain_replay_live.flux -- 1 2`, step 1, at
  HEAD `8605f47`. The binary was built at 13:02 from `8605f47`'s content (md5
  `0ab95469…`). The porcelain lines in the provenance are edits I was making
  to `src/` after submission, and they are not in the binary. Output
  `build-tuolumne/maintain_replay/canopy-maintain-replay-live.f3pn76nmNrjq.log`
  and `replay_live_L{1,2}_np01.f3pn76nmNrjq.log`. rc 0, every launch rc 0.
  This is the step-1 fallback breakdown, measured before the live set existed.
- `f3pnNapk2jU3`: `run_maintain_replay_live.flux` with all five launches, HEAD
  `ca3efdd`, clean `src`/`examples`/`tests`. The binary was rebuilt from clean
  objects (md5 `4d63c606…`). Output
  `build-tuolumne/maintain_replay/canopy-maintain-replay-live.f3pnNapk2jU3.log`
  and `replay_live_L{1,2,3}_np01.f3pnNapk2jU3.log`,
  `replay_live_L{4,5}_np04.f3pnNapk2jU3.log`. rc 0, every launch rc 0,
  4.0 min. This is the replay half of the criterion. The commits after
  `ca3efdd` touch only `tests/tstMultiSolve.hpp`, so this binary is current.
- `f3pnVPqfPwmZ`: `scripts/tuolumne/run_ctest_cheap_t5b_serial.flux`, HEAD
  `e81b828`, clean `src`/`examples`/`tests`, and every binary built from
  clean objects. Output
  `build-tuolumne/canopy-ctest-cheap-t5b-serial.f3pnVPqfPwmZ.log`, kept
  `build-tuolumne/ctest-cheap-t5b-serial.f3pnVPqfPwmZ.LastTest.log`.
  COMPLETED, rc 0, 18/18 in 3.9 min. This is the SERIAL half of the test
  criterion, in both directions: under NearOccupied no pair names a pruned
  cell and moving a particle into a pruned leaf gives `OutsideLiveSet`;
  under `All` pruned cells keep their pairs and the same move does not give
  `OutsideLiveSet`.
- `f3pnXSy1iqGs`: `run_ctest_cheap_t5b_hip.flux`, HEAD `e81b828`, clean tree,
  clean-object binaries. Output
  `build-tuolumne/canopy-ctest-cheap-t5b-hip.f3pnXSy1iqGs.log`, kept
  `build-tuolumne/ctest-cheap-t5b-hip.f3pnXSy1iqGs.LastTest.log`. COMPLETED,
  rc 0, 12/12 in 2.5 min. This is the HIP half, in the same directions.
- Superseded:
  - `f3pnLWQjC1oV` (SERIAL, HEAD `ca3efdd`, output
    `build-tuolumne/canopy-ctest-cheap-t5b-serial.f3pnLWQjC1oV.log`): 17/18.
    At np 1 the σ 0.03 fixture of `OutsideLiveSet_Rebalances` had no pruned
    leaf; see "Bugs only running revealed".
  - `f3pnQJ7Fj8AB` (SERIAL, HEAD `719ebc5`, 18/18, output
    `canopy-ctest-cheap-t5b-serial.f3pnQJ7Fj8AB.log`, kept
    `ctest-cheap-t5b-serial.f3pnQJ7Fj8AB.LastTest.log`) and `f3pnSFq9brrs`
    (HIP, HEAD `719ebc5`, 12/12, output
    `canopy-ctest-cheap-t5b-hip.f3pnSFq9brrs.log`, kept
    `ctest-cheap-t5b-hip.f3pnSFq9brrs.LastTest.log`). Both passed before
    decision B. Their `[t5b-*]` lines show `setup_pruned_leaves 0`, which led
    to the question.

The ctest jobs ran one after another, never two at once. The replay jobs ran
alone or beside a ctest job, which is allowed, since they share no
`Testing/` directory.

**Decisions made before this session** (from the T5b prompt):

- `CommunicationPlan::live_cells()` returns `const std::vector<char>&`,
  indexed like the `cells` passed to `build()`. Every entry is 1 under `All`.
  It is the only accessor added beyond those **Fill in** names.
- `run_maintain_replay_live.flux` takes launch numbers as arguments and runs
  all five when it gets none. Step 1 landed the enum, the field, the setter
  and getter (stored only), the flag and the fallback fields before any
  traversal or live-set code. Only launches 1 and 2 ran at step 1.
- The live set is computed on every rank from the replicated cell list and
  the global counts, with no collective. Each touching pair marks from both
  sides, and the marking is idempotent.
- In the hash-driven traversal, a cell's index into `_live` is
  `ptr - _cells_base`.

**Decision from the user** (question result, after the first passing gate):
`AutoAdmissible_NearOccupied`'s fixture is testAutoAdmissibleArm's uniform
draw. It has `setup_pruned_leaves` 0 at every rank count on both backends, so
its 1e-12 comparison prunes nothing. The answer was B: keep the case as
written, and also assert the 1e-12 first-solve comparison on
`OutsideLiveSet_Rebalances`' two-blob draw, which prunes at every rank count
(`e81b828`).

**Decisions made in this session:**

- `enum class EmptyLeafPairs { All, NearOccupied }` is at namespace scope in
  `src/Canopy_CommunicationPlan.hpp`, before the class.
- `for_each_touching_leaf( leaf, lookup, f )` sits right after `CellInfo` in
  `src/Canopy_TreeBuilder.hpp`, not at `key_to_lattice`, because it needs the
  type. It is `balance()`'s walk unchanged and calls `f` only for leaves.
  `balance()` passes a lambda that marks when `ci.depth - nb.depth >
  delta`, which is the walk's `ci.depth - d`.
- `compute_live_set` is a private member. It runs in `build()` right after
  the cell-map fill, inside `TIMER_COMMPLAN_LIVE_SET` (level 2, with the row
  "Live set" in the comm-plan table). Its key lookup is `_key_to_idx` or
  `_cell_map`, whichever the build mode filled. Both map a key to its last
  occurrence. Internal cells are marked by one deepest-first pass. Under
  `All` it fills ones and returns.
- The mask is applied at push time in both traversals: in the self-pair
  children loop and in both split loops. The initial (root, root) pair is
  pushed as before. Under `All` the plan is unchanged, which
  `testIndexedMatchesLegacy` and the other `CommunicationPlan` cases confirm.
  The replay's launch 1 and 2 pair counts also match `## T2` exactly.
- `occupied_leaves_outside_live` is inline in the class. It throws
  `std::logic_error` naming both sizes.
- Report fields:
  - `occupied_outside_live` is the check's value whenever the call ran it,
    including on the Rebalance the check itself causes, so the criterion's
    `== 1` can be read there. It is −1 when the call ran no check: a
    `KeysChanged`, `Strays` or `LeafOccupancy` Rebalance, every Rebuild,
    setup, and `rebalance()`.
  - `num_pruned_leaves` is the plan's count after the call.
  - `_fill_report` gains a trailing `occupied_outside_live = -1`.
- `migrate()` and `auto_maintain`'s ExactTopology path check only when
  `k_changed == 0`. A failure goes to `_finish_topology_change` and reports
  Rebalance / `OutsideLiveSet` / `keys_changed` 0. A Migrate reports the
  check's 0.
- `_auto_maintain_admissible` checks after the occupancy test and before
  `redistribute`. Its `[Canopy diag]` line gains `outside_live=` and takes the
  rank from `_comm` (`## T5 review` nit 1).
- The plan-reuse grep in Conventions lists the `_sort_and_setup_kept` call
  inside `_finish_topology_stable`. That function's callers, `migrate()` and
  the ExactTopology stable path, carry the check, and its comment now says
  so. The admissible call site comes after the check in the same function.
  So no call site is missing the check.
- Replay: `m2l_fallback`, `fb_range` and `fb_cap` are summed over ranks, and
  each is −1 if any rank reports −1 (one `MPI_Reduce` with `MPI_MIN`).
  `outside_live` and `pruned_leaves` come from the report.
- `CommunicationPlan` tests use their own two-blob draw. Centres are (0.25)³
  and (0.75)³, σ 0.03, clamped, from `mt19937(4242 + 7919·rank)`, with 2000
  per rank, ncrit 32, max_depth 10, tolerance 0.1 and replication depth 2.
  The draw prunes 1–6 leaves at np 1–6.
  - `liveSetHalo` checks touching by brute force: closed cubes on the
    lattice of the deepest depth.
  - `liveSetKeepsOccupiedPairs` compares unions over ranks, gathered with
    `MPI_Allgatherv`.
  - The plan comparison in `testIndexedMatchesLegacy` was factored into
    `expectSamePlan`, with the same checks, and `liveSetIndexedMatchesLegacy`
    reuses it.
  - `occupiedOutsideLive` also checks `All` after the move, and the
    `logic_error` on a shorter list.
- `MultiSolve` tests:
  - `testMultiStepGravity` gains a trailing `empty_leaf_pairs = All`.
    `MaintainTrace` gains `setup_pruned_leaves` and `first_grad` (rank 0, by
    GlobalId).
  - `AutoAdmissible`'s print lambda and factor-2.0 checks became
    `printAdmissibleTrace` and `expectKeptArm`, with the same output and
    checks. The trace-length `ASSERT` now returns from the helper, not from
    the test.
  - `AutoAdmissible_NearOccupied` runs the arm under `All` and then under
    `NearOccupied`. It applies `expectKeptArm` and compares the first-solve
    gradients by GlobalId.
  - `RefuseNearOccupiedWithoutCompleteOctants` uses `ExactTopology`, so that
    only the new refusal can fire.
- `OutsideLiveSet_Rebalances` fixture:
  - testAutoAdmissibleArm's uniform draw has no pruned leaf. Every split cell
    is filled, so each empty child touches an occupied sibling, and the
    `[t5b-near]` lines measured 0 at every rank count. The test therefore
    uses its own two-blob draw: σ 0.01, 400 per rank, ncrit 16, max_depth 8,
    tolerance 0.1, replication depth 2, softening 0. Each blob lies inside
    one depth-2 cell, whose sibling toward the root centre touches no
    occupied leaf.
  - The leaf is the first pruned leaf in cell-list order whose centre is
    inside `root_box()`. The `All` arm moves the particle to the same point.
  - It solves once before the move and asserts the per-particle 1e-12
    comparison (decision B).
- README: the `empty_leaf_pairs` row, the two report rows, `OutsideLiveSet`
  in the `reason` row and in both policy bullets, the `complete_octants`
  row's pointer, and the replay's flag, line fields and script. The README
  row landed in `ca3efdd`, not in `8605f47`, which added the field stored
  only. The two commits are one checkpoint apart.
- Design doc, cosmetic: the line numbers the prompt lists. The `live_cells()`
  accessor is added to **Fill in**. The Current state bullets are rewritten.
  The exit criterion records decision B.

**Signatures added:**
- `enum class Canopy::EmptyLeafPairs { All, NearOccupied }`.
- `template <class Lookup, class F> void Canopy::for_each_touching_leaf(
  const CellInfo&, Lookup&&, F&& )`.
- `CommunicationPlan::set_empty_leaf_pairs( EmptyLeafPairs )` and
  `empty_leaf_pairs()`, `live_cells()`, `num_pruned_leaves()` and `long long
  occupied_leaves_outside_live( const std::vector<CellInfo>& ) const`.
- Private `compute_live_set`, `_live` and `_num_pruned_leaves`.
- `FmmConfig::empty_leaf_pairs` (`All`).
- `MaintenanceReport::Reason::OutsideLiveSet`, and
  `MaintenanceReport::occupied_outside_live` (−1) and `::num_pruned_leaves`.
- `_fill_report(…, strays = -1, occupied_outside_live = -1)`.
- `Canopy::Profiling::TIMER_COMMPLAN_LIVE_SET = "commplan_live_set"`.
- Test helpers: `expectSamePlan`, the `LiveSetTest` namespace,
  `printAdmissibleTrace` and `expectKeptArm`.

No existing public signature changed.

**Removes:** nothing. The diff made nothing dead. The removed `describe` and
`compare` lambdas became the helpers above, and both have callers.

**Bugs only running revealed:**

- `OutsideLiveSet_Rebalances` first drew σ 0.03 blobs, and at np 1 its tree
  had no pruned leaf whose centre was inside `root_box()` (`f3pnLWQjC1oV`).
  `719ebc5` tightened the draw to σ 0.01, which gives 43–80 pruned leaves at
  every rank count.
- My first `maintain_replay` build caught `Canopy_TreeBuilder.hpp` halfway
  through an edit (the declaration came before `CellInfo`). I rebuilt it,
  and this did not reach a commit.

**Step 1: the fallback breakdown at level 2001** (`f3pn76nmNrjq`). Launch 1
(`--complete-octants 0`) has 90,338 fallback pairs, all of them range guard,
with count cap 0. Launch 2 (`--complete-octants 1 --empty-leaf-pairs all`)
has 1,128,546, also all range guard, with count cap 0. That is 12.5× the
fallback pairs for 3.1× the M2L pairs. The range guard carries all of the
complete-octant growth, and the count cap (262,144) never binds. Across
levels 2002–2013 the count is 89.4k–90.4k off and 1.128M–1.131M on. Step-1
medians, launch 1 then launch 2:

| key | launch 1 | launch 2 |
| --- | ---: | ---: |
| `m2l_kernel` | 92.1 ms | 846.6 ms |
| `p2p_total` | 370.8 ms | 477.9 ms |
| `comm_plan_build` | 517.4 ms | 1686.5 ms |
| `dn_build_ilist` | 364.0 ms | 844.6 ms |
| `ilist_s5_fallback_table` | 14.1 ms | 47.9 ms |

**Results: the replay** (`f3pnNapk2jU3`). Values are per-evaluation medians
in ms over the 12 `dense/` evaluations: the mean across ranks, with the max
in parentheses where it differs by more than 5 %. Pairs, fallbacks and pruned
leaves are level 2001 (`REPLAY_SETUP`). "T2 off" and "T2 on" are `## T2`'s
columns.

```
np 1                T2 off    T2 on   L1 off   L2 all  L3 near
M2L pairs          8025660 24867632  8025660 24867632 24247900
P2P pairs          4401415 21690419  4401415 21690419 20280660
m2l_fallback             -        -    90338  1128546   930200   (all range guard)
pruned_leaves            -        -        0        0      163   (of 14180 empty)
m2l_kernel            94.1    863.0     92.4    847.8    707.3
p2p_total            370.1    474.7    371.3    477.1    476.9
comm_plan_build      540.1   1630.4    534.7   1818.3   1770.5
dn_build_ilist       379.5    842.2    386.8    872.0    845.4
commplan_live_set        -        -      0.0      0.0     29.4

np 4                T2 off    T2 on   L4 near          L5 near+admissible
M2L / P2P pairs    as np 1  as np 1  24247900/20280660 24247900/20280660
m2l_fallback             -        -   930200           930200
pruned_leaves            -        -      163              163
m2l_kernel            26.2    218.0 (334.6) 182.3 (259.3)  182.9 (262.0)
p2p_total     181.6 (362.1) 244.2 (472.7) 242.8 (466.1)  243.0 (470.6)
comm_plan_build      189.6    520.6 (570.5) 533.1 (559.7)  not run
dn_build_ilist       169.2    296.6   296.6 (307.7)    0 (list kept)
commplan_live_set        -        -    29.4             not run
maintain (drv_call_wall)  -        -   790.8            148.0
solve (drv_call_wall)     -        -   850.0 (1072.2)   542.5 (772.3)
```

The level-2001 pair counts of launches 1 and 2 equal `## T2`'s exactly
(8,025,660 / 4,401,415 and 24,867,632 / 21,690,419). With the live set,
pruned leaves stay at 154–167 at every level.

Launch 5's action and reason sequence over levels 2002–2013 is 12 ×
`Migrate`/`None`:
- `strays` 0 and `outside_live` 0 at every level, so there were 0
  `OutsideLiveSet` Rebalances;
- `max_leaf` rises from 69 to 79;
- `ilist_builds` stays 1 throughout;
- `maint_admissibility` takes 5.6 ms and `maint_rebin` 2.9 ms (3.1).

Its median evaluation (maintain + solve) is 148.0 + 542.5 = 690.5 ms, against
T1's 698.0 ms at np 4.

**R3's residual still holds.** The live set prunes only 163 of the 14,180
empty leaves. Almost every empty leaf of a complete octant touches an occupied
sibling, because all eight children of a cell meet at its centre and the split
cells lie on the sheet. So M2L pairs fall only 2.5 % and P2P pairs 6.5 %. The
halo leaves' `m2l_kernel` + `p2p_total` against launch 1:
- at np 1: (707.3 − 92.4) + (476.9 − 371.3) = 720 ms, against `## T2`'s
  875 ms;
- at np 4 (launch 4 against T2 off): (182.3 − 26.2) + (242.8 − 181.6) =
  217 ms, against 255 ms.

So T5b removes about 18 % of R3's overhead at np 1, and 15 % at np 4.

**Results: the tests**, with lines identical on SERIAL and HIP except where
noted:
- `[t5b-live] halo`: 1, 3, 2, 6, 4 and 3 pruned leaves at np 1–6. Every live
  empty leaf touches an occupied leaf and every pruned leaf touches none,
  checked by brute force.
- `[t5b-live] pairs`: NearOccupied's occupied-pair sets equal the incomplete
  tree's exactly, for M2L and for P2P, at every rank count (np 1: 3,348
  M2L and 16,658 P2P). No NearOccupied pair names a pruned cell. The `All`
  plan on the complete tree names pruned cells in 99–1,532 pairs, which is
  the off direction.
- `[t5b-near]`: `setup_pruned_leaves` is 0 at every rank count. The
  first-solve difference is 0 on SERIAL and at most 1.6e-15 on HIP. The
  `All` and `NearOccupied` arms have identical sequences (Migrate 4 at np 1
  and 1 at np 2–6, every Migrate reason None, build count flat), and the
  probe stays within 1.9e-6.
- `[t5b-outside]`: the two-blob draw has 69, 80, 63, 52, 43 and 50 pruned
  leaves at np 1–6. The asserted first-solve NearOccupied-against-`All`
  difference is 0 on SERIAL and at most 1.3e-15 on HIP (bound 1e-12). After
  the move, the NearOccupied arm gives Rebalance / `OutsideLiveSet` /
  `occupied_outside_live` 1. The `All` arm gives Migrate / None /
  `occupied_outside_live` 0 on the same tree (equal cell counts).
- `RefuseNearOccupiedWithoutCompleteOctants` is OK at every rank count.

**Build:** `make -k -j 16` of the seven named targets in `build-tuolumne/`,
without `spack env activate`, which is blocked in the loop, as in T2–T5.
- After `ca3efdd`, the seven targets' object files were deleted and the
  targets rebuilt. After `719ebc5` and again after `e81b828`, the two
  `MultiSolve` targets' object files were deleted and those targets rebuilt.
- `tstCommunicationPlan_SERIAL.cpp` and `tstMultiSolve_SERIAL.cpp` were
  compiled once with the build's flags plus `-Wall -Wextra` into `/tmp`.
  Their warnings all predate T5b:
  - `Canopy_CommunicationPlan.hpp:1568` (unused `ownership`; formerly
    `:1429`, moved by T5b's additions);
  - `Canopy_DownwardSweep.hpp:3411`;
  - `Canopy_TreeBuilder.hpp:312` (`-Wreorder-ctor`) and `:544` (unused
    `inf`).

  None is in a line T5b changed.
- `git diff --stat 3f46da4.. -- tests/CMakeLists.txt` is empty.

**Affects:**

- T6: `NearOccupied` does not remove R3's overhead on the replay. A kept
  evaluation still pays +720 ms at np 1 and +217 ms at np 4 of `m2l_kernel`
  + `p2p_total` over the tree without complete octants.
  - Even so, launch 5 (admissible + near-occupied) at np 4 evaluates in
    690.5 ms, against T1's 698.0 ms. That is break-even, because the kept
    path skips `comm_plan_build`, `repartition` and `dn_build_ilist`.
  - At np 1 the same arithmetic is unlikely to win: `## T2` puts the upper
    bound on the saving at np 1 near 141 ms before T5b, and T5b gives back
    only about 155 ms of the 875.
  - The next mitigation is skipping empty live cells in the kernels (R3,
    Out of scope).
- T6: on `dense/`, launch 5 saw no `OutsideLiveSet` and no Rebalance in 12
  evaluations, so R8's lag did not show over this window.

## T5b review

**Verdict:** Passed
**Reviewed:** `8605f47^..e81b828`
**Evidence:** implementing session's jobs, output read.

- `f3pnVPqfPwmZ` (`scripts/tuolumne/run_ctest_cheap_t5b_serial.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t5b-serial.f3pnVPqfPwmZ.log`, kept
  `ctest-cheap-t5b-serial.f3pnVPqfPwmZ.LastTest.log`): COMPLETED, rc 0, queue
  wait under 1 s, run time 3.9 min. Echoes HEAD `e81b828`; the three binaries
  are newer than every source file they compile. 18/18
  `^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_SERIAL_np_[1-6]$`
  passed. Each of `liveSetHalo`, `liveSetKeepsOccupiedPairs`,
  `liveSetIndexedMatchesLegacy`, `occupiedOutsideLive`,
  `AutoAdmissible_NearOccupied`, `OutsideLiveSet_Rebalances` and
  `RefuseNearOccupiedWithoutCompleteOctants` is OK on all 21 rank instances,
  with no FAILED line in the log.
- `f3pnXSy1iqGs` (`run_ctest_cheap_t5b_hip.flux`, output
  `build-tuolumne/canopy-ctest-cheap-t5b-hip.f3pnXSy1iqGs.log`, kept
  `ctest-cheap-t5b-hip.f3pnXSy1iqGs.LastTest.log`): COMPLETED, rc 0, queue
  wait under 1 s, run time 2.5 min, HEAD `e81b828`; 12/12 HIP np 1–4 passed,
  each new case OK on all 10 rank instances.
- `f3pnNapk2jU3` (`run_maintain_replay_live.flux`, all five launches, output
  `build-tuolumne/maintain_replay/canopy-maintain-replay-live.f3pnNapk2jU3.log`
  and the five per-launch logs): COMPLETED, rc 0, queue wait 1 s, run time
  4.0 min, HEAD `ca3efdd`. The two later code commits touch only
  `tests/tstMultiSolve.hpp`, so the binary is current. Every launch is rc 0.
  Launches 1 and 2 give level-2001 pairs 8,025,660 / 4,401,415 and
  24,867,632 / 21,690,419, equal to `## T2`. Launch 3 gives 24,247,900 /
  20,280,660 with `pruned_leaves=163`. Launch 5 is 12 × Migrate / None, with
  `strays` 0, `outside_live` 0 and `ilist_builds` 1 throughout.

Both directions, from the `[t5b-*]` lines, which are identical on the two
backends except for HIP's round-off in the gradient comparisons. On the
pruning side, `liveSetHalo` matches the brute force with 1, 3, 2, 6, 4 and 3
pruned leaves. NearOccupied's occupied-pair sets equal the incomplete tree's
(M2L and P2P, every rank count), and no NearOccupied pair names a pruned cell.
After the move, `OutsideLiveSet_Rebalances` gives action 1 / reason 6
(Rebalance / `OutsideLiveSet`) with `occupied_outside_live` 1. On the off side,
the `All` plan names pruned cells in 99–1,532 pairs, and the same move under
`All` gives Migrate / None / 0 on a tree of equal cell count. The first-solve
NearOccupied-against-`All` difference is 0 on SERIAL and at most 1.6e-15 on
HIP (bound 1e-12). The two-blob draw prunes 43–80 leaves. The Met. paragraph
agrees with every output.

Reading:
- `compute_live_set` runs inside `build()` after the cell-map fill, from the
  replicated cell list and global counts, with no collective. It marks each
  touching (occupied, empty) pair from whichever side `for_each_touching_leaf`
  starts, which covers every touching pair from its deeper side, then marks
  parents deepest first.
- Both traversals apply the mask at the same three push sites (the self-pair
  children loop and both split loops). Removing a non-live cell removes only
  pairs naming it or an all-empty subtree below it, so occupied-pair decisions
  are untouched. `liveSetKeepsOccupiedPairs` confirms this.
- `for_each_touching_leaf` is `balance()`'s walk unchanged. `nb.depth` equals
  the walk's `d`, so `balance()`'s marked set is the same.
- All three plan-reuse paths check before reusing: `migrate()`
  (`src/Canopy_Solver.hpp:513-517`), the `ExactTopology` stable path
  (`:694-697`) and `_auto_maintain_admissible` (`:875-877`, before
  `redistribute` at `:881`). Each check reads only replicated cells and global
  counts, so every rank takes the same branch, and `_fill_report`'s collective
  is reached on every path.
- Every touched file is in **Fill in** or is a criterion run script, as in
  T1–T5. `tests/CMakeLists.txt` is untouched. The README rows and the replay
  flag agree with the code. No history-narrating comment was added.
- **Removes** is nothing. The diff made nothing dead: `balance()`'s inline walk
  became `for_each_touching_leaf`, which both callers use. `AutoAdmissible`'s
  and `testIndexedMatchesLegacy`'s lambdas became `printAdmissibleTrace`,
  `expectKeptArm` and `expectSamePlan`, each with callers. The prompt file
  `tasks/cheap-maintain_T5b.md` is gone.

Mechanical pass (`review_checks.py`):
- K4 (10) and M3 (6) are host mirrors and MPI collectives on `std::vector`
  host buffers in the new test code. Dismissed.
- S2 (2) are prose lines of `auto_maintain`'s header comment. Dismissed.
- `-Wall -Wextra` syntax-only compiles of `tstCommunicationPlan_SERIAL.cpp`
  and `tstMultiSolve_SERIAL.cpp` (host pass) give four warnings, at
  `Canopy_CommunicationPlan.hpp:1568`, `Canopy_DownwardSweep.hpp:3411` and
  `Canopy_TreeBuilder.hpp:312` and `:544`. None is on a line T5b changed.

1. [nit] `scripts/tuolumne/run_maintain_replay_live.flux`,
   `run_ctest_cheap_t5b_serial.flux`, `run_ctest_cheap_t5b_hip.flux`: no
   `SPDX-License-Identifier` line. The Conventions row on new-file headers
   applies, but every earlier cheap-maintain job script lacks one too, and the
   T1–T5 reviews accepted them. Accepted. The sweep can settle whether job
   scripts fall under that row.
2. [follow-up] No test checks the field after a kept Migrate while leaves are
   pruned. `AutoAdmissible_NearOccupied`'s fixture prunes nothing (decision B
   accepted that), and `OutsideLiveSet_Rebalances` compares only the first
   solve. R7's wrong-field-after-Migrate case is therefore not tested with
   pruning present. T6 step 3 compares a solve under the kept
   AdmissibleTopology / NearOccupied path (163 pruned leaves on `dense/`)
   against `ExactTopology`, which covers it at replay scale.

**Affects:** none

## T6

**Commits:**
- `db219c0`: the driver's `--gradient-out-level`, `--gradient-out` and `--gradient-ref` flags, `REPLAY_FIELD`, the usage text, the README usage block, and the two job scripts.
- `d0adbb0`: README states the defaults and the measured reason, lists the T6 job scripts, and adds `maintain_replay` to the multi-node exit-segfault known issue.

This section and the design doc's T6 status are in the commit that follows.

**Jobs:**

- `f3po4pck1zF1`: `scripts/tuolumne/run_maintain_replay_t6.flux`, 1 node, pdebug.
  - HEAD `db219c0`, with `git status --porcelain -- src examples tests` empty. The binary was rebuilt from clean objects (15:05:31, md5 `d6f9fb8d…`).
  - COMPLETED, rc 0, queue wait 1 s, run time 2.7 min. All six launches end in `REPLAY_DONE` with rc 0.
  - Flux output: `build-tuolumne/maintain_replay/canopy-maintain-replay-t6.f3po4pck1zF1.log`.
  - Per-launch logs, `build-tuolumne/maintain_replay/replay_t6_L<n>_<data>_np<NN>.f3po4pck1zF1.log`:
    - L1, `dense` np 1, exact, writes the gradient;
    - L2, `dense` np 1, admissible, compares;
    - L3, `dense` np 4, exact, writes;
    - L4, `dense` np 4, admissible, compares;
    - L5, `sparse` np 1, admissible;
    - L6, `sparse` np 4, admissible.
  - Gradient files: `build-tuolumne/maintain_replay/gradient_exact_np0{1,4}_L2013.f3po4pck1zF1.f64`, 34,781,328 bytes each (483,074 × 9 × 8).
  - It shows the whole criterion: the same-job baseline, the action sequences in both directions, `REPLAY_FIELD`, and the decision.
- `f3po4qi1KLiT`: `scripts/tuolumne/run_maintain_replay_t6_np16.flux`, 4 nodes, pdebug.
  - Same HEAD and binary as above. Queue wait 69 s, run time 48 s.
  - Flux output: `build-tuolumne/maintain_replay/canopy-maintain-replay-t6-np16.f3po4qi1KLiT.log`.
  - Launch log: `build-tuolumne/maintain_replay/replay_t6_L7_dense_np16.f3po4qi1KLiT.log`.
  - Status FAILED, rc 139. The launch prints `REPLAY_DONE`, all 12 evaluations and the medians, then flux reports `task(s) Segmentation fault`. This is README Known Issues "Multi-node HIP runs of `scaling_breakdown` segfault at exit", a teardown crash after all output, which predates this work. I did not rerun it: the data is complete, and np 16 does not enter the decision.
  - mpibind, on each of the 4 nodes: tasks 0–3 get `gpus 0`, `1`, `2` and `3` respectively, with 8 threads on 24 cores each. That is one APU per rank and four ranks per node, as intended.

**Decisions made before this session** (from the T6 prompt):
- The field comes from two new driver flags, `--gradient-out-level L --gradient-out FILE` and `--gradient-ref FILE`, which prints `REPLAY_FIELD`. Each `ExactTopology` launch writes the file, and the admissible launch at the same np reads it. The comparison is at level 2013 on `dense/`, at np 1 and at np 4.
- The default decision compares against the same job's `ExactTopology` launch at the same np, on the same binary. T1's table is shown for information only.
- If the defaults changed, the six-stem gate would run with `tests/tstLaplaceSolve.hpp` pinned. They did not change, so neither happened.
- File layout: N_total rows in `Row` order, each row the particle's gradient entries as f64 in the view's `(comp, dim)` index order. The view is `(num_particles, NComps, 3)` (`src/Canopy_DownwardSweep.hpp:191`).
  - The rows are gathered with `MPI_Gatherv` to rank 0, which every rank enters.
  - `field_scale` is the largest per-particle 2-norm of the reference, and `max_abs_diff` the largest per-particle 2-norm of the difference.
- The dump and the comparison run outside `measure()`. Rank 0 writes and reads the files, in `build-tuolumne/maintain_replay/` with the job ID in the name.
- np 16 runs only the admissible configuration on `dense/`.

**Decisions made in this session:**
- `gradient()` index i is the particle at AoSoA index i after `solve`. `solve` passes the AoSoA's position slice to the downward sweep and to P2P, and both index `positions` and `gradient_out` with the same particle index (`src/Canopy_P2P.hpp:867-909`). `gather_gradient` takes each row's `Row` from the same AoSoA index.
- `gather_gradient` checks that the gradient's extent equals `num_local_particles()`, that the gathered row count equals N, and that every row arrives exactly once. Any failure calls `fail`.
- One level serves both files. `--gradient-out-level` without a file, or a file without the level, is a usage error. Both files may be given at once. A level that is not in the directory is a `fail` before setup. The level may be the setup level, since the hook runs after every solve, including the first.
- A `REPLAY_GRADIENT_OUT level= rows= file=` line records each write, so a log shows which file a later `--gradient-ref` read. It is documented in the file header and README.
- The exact launches pass no policy flags, which is the default configuration. The admissible launches pass `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied`.
- README Known Issues: the multi-node exit-segfault paragraph names `maintain_replay` at np 16 (CLAUDE.md "Record known issues").
- Design doc, cosmetic: the Current state bullet now reflects the state after T6.

**Signatures added:** none public. These are file-static in the example: `gather_gradient( MPI_Comm, const Solver_t&, const AoSoA_t&, long long )` and `GRAD_PER_ROW`.

**Removes:** nothing. The diff leaves nothing dead: `gather_gradient` and `GRAD_PER_ROW` are used by the `gradient_io` lambda, which runs after every solve.

**Build:** `make -j 16 maintain_replay` in `build-tuolumne/`, without `spack env activate`.
- I deleted the object and the binary and rebuilt from clean objects before submitting.
- One compile of `maintain_replay.cpp` with the build's flags plus `-Wall -Wextra` (host pass, into `/tmp`) gives four warnings, all predating T6: `Canopy_CommunicationPlan.hpp:1568`, `Canopy_DownwardSweep.hpp:3411`, and `Canopy_TreeBuilder.hpp:312` and `:544`.
- No test target was built.

**Action sequences** (levels 2002–2013 on `dense/`, 2010–2051 on `sparse/`):
- L1 and L3, `dense/` exact, np 1 and np 4: 12 × Rebalance/`KeysChanged`.
  - `keys_changed` is 92 93 121 73 98 67 75 93 98 84 66 75, equal to `## T1`.
  - `ilist_builds` runs 2..13.
  - This is the failure direction: the two paths differ.
- L2 and L4, `dense/` admissible, np 1 and np 4: 12 × Migrate/None, so 0 Rebalances and 0 `OutsideLiveSet`.
  - The evaluations between Rebalances: all 12, since there are none.
  - `strays=0` and `outside_live=0` on every line, with `pruned_leaves=163` throughout.
  - `max_leaf` is 69, 72, 72, 72, 73, 73, 73, 73, 73, 74, 79, 79, at most 79 ≤ 128, as the replica predicts.
  - `empty_leaves` runs 14,167–14,189 and `ilist_builds` stays 1. Imbalance is 0.0309–0.0310 at np 4.
  - No `LeafOccupancy` Rebalance occurred.
- L5 and L6, `sparse/` admissible, np 1 and np 4: 6 × Migrate/None, with `strays=0` and `outside_live=0`. `max_leaf` 73, 77, 80, 88, 93, 93, so the larger strides grow the largest leaf faster, but it stays under 128.
- L7, `dense/` admissible, np 16: 12 × Migrate/None, `outside_live=0`, imbalance 0.0597–0.0619, with the same `max_leaf` sequence as np 1 and np 4.

**`REPLAY_FIELD`** at level 2013 on `dense/`, admissible against the same-np exact file:

```
np 1  REPLAY_FIELD level=2013 max_abs_diff=3.060679e+02 field_scale=5.088135e+04 rel=6.015325e-03
np 4  REPLAY_FIELD level=2013 max_abs_diff=3.060679e+02 field_scale=5.088135e+04 rel=6.015325e-03
```

`rel` is within θ^(p+1) = 0.3⁴ ≈ 8.1e-3, with `outside_live=0` on every line, so R7 does not show at replay scale with 163 pruned leaves. This covers `## T5b review` follow-up 2.

The two exact files differ bitwise from the first byte (round-off between rank counts), yet both comparisons agree to 7 digits. The largest difference is the tree's truncation error, not the rank count's round-off.

**Per-run table.** Per-evaluation medians in ms over the 12 `dense/` evaluations: the mean across ranks, with the max in parentheses where it differs by more than 5 %. "T1" is `## T1`'s table, for information. L1–L4 are this job. Maintain, solve and evaluation are the driver's fenced `drv_call_wall`. Evaluation is the median of the per-evaluation sums, with the sum of the two medians in brackets.

```
                              np 1                       np 4
                        T1    L1 exact  L2 adm     T1        L3 exact      L4 adm
auto_maintain (whole)  679.8    724.8   545.0     296.4      303.0         152.9
  comm_plan_build      491.6    531.4     -       192.3      189.1 (198.6)   -
    dtt_traversal       97.5     99.0     -        30.9       31.0           -
    finalize_m2l       297.8    327.4     -       135.7      132.1 (140.8)   -
    finalize_p2p        92.2    100.7     -        22.1       22.2 (23.4)    -
  maint_sweep_setup    129.0    129.6   536.8      38.1       38.2 (40.4)  125.8 (145.7)
  repartition           13.3     12.5     -        26.4       26.2           -
  maint_compare_build   21.1     23.6     -        14.8       17.5           -
  builder_build         18.9     21.3     -        12.8       15.4           -
  sort_by_leaf           2.7      2.8     3.1       1.4        1.4           1.5
  maint_key_snapshot     1.1      1.7     -         1.9        2.1 (2.5)     -
  maint_key_diff         0.2      0.2     -         0.2        0.2           -
  maint_rebuild_check    0.1      0.1     0.1       0.1        0.1           0.1
  maint_admissibility     -        -      5.0        -          -            5.4
    maint_rebin           -        -      1.8        -          -            2.7 (3.0)
    redistribute          -        -      3.0        -          -            2.4
solve (whole)          857.1    856.5  1194.4     401.6      401.4         532.5
                                                 (581.1)    (582.9)       (765.1)
  dn_build_ilist       382.4    381.7     0.0     165.4      165.0           0.0
    ilist_s3_classify  257.3    252.4     -       126.1      122.3 (132.1)   -
  m2l_kernel            91.6     92.4   704.4      26.4       26.3         178.8 (247.1)
  p2p_total            370.7    370.7   474.8     181.3      182.1         244.1
                                                 (361.0)    (361.0)       (476.1)
evaluation            1536.9   1578.1  1735.0     698.0      706.1         689.3
                              [1581.2] [1739.4]              [704.4]       [685.4]
```

`commplan_live_set` is 0.0 in L1 and L3, and does not run on L2's or L4's kept path.

Other runs, all admissible:

```
                       L5 sparse np1  L6 sparse np4   L7 dense np16
auto_maintain (whole)      601.4          155.2            69.8
  maint_sweep_setup        591.0          128.3 (148.2)    37.6 (64.3)
  maint_admissibility        5.6            5.2             4.3
    maint_rebin              1.9            2.5             2.7 (3.2)
    redistribute             3.5            2.5             1.1 (1.4)
solve (whole)             1188.7          543.2 (768.5)   315.5 (687.2)
  m2l_kernel               697.8          178.3 (246.8)    54.3 (135.3)
  p2p_total                476.8          247.4 (478.8)   128.8 (498.1)
evaluation                1792.6          700.6           385.4
```

L5 and L6 have 6 evaluations each. `sparse/` has no exact launch in this job; `## T1` puts `sparse/` exact np 4 within 3 % of `dense/` np 4.

**Decision arithmetic** (Do step 4), median whole-evaluation time on `dense/` against the same job's exact launch:
- np 1: admissible 1735.0 against exact 1578.1 ms, 157 ms (9.9 %) slower. The sum of medians gives 1739.4 against 1581.2.
  - The kept path skips `comm_plan_build` (531.4), `dn_build_ilist` (381.7), `repartition`, `maint_compare_build` and `builder_build` (57.4): about 970 ms.
  - It pays, on the complete-octant tree, `maint_sweep_setup` +407.2 (536.8 against 129.6), `m2l_kernel` +612.0 and `p2p_total` +104.1: about 1,123 ms.
- np 4: admissible 689.3 against exact 706.1 ms, 16.8 ms (2.4 %) faster. The sum of medians gives 685.4 against 704.4. Maintain falls by 150.1 (303.0 to 152.9), and solve rises by 131.1 in the mean (401.4 to 532.5).

Admissible is not lower at np 1, so the condition "lower at np 1 **and** at np 4" fails. The defaults stay `ExactTopology`, `complete_octants = false` and `EmptyLeafPairs::All`. So `src/Canopy_Solver.hpp` and `tests/tstLaplaceSolve.hpp` are unchanged, no gate ran, and R5 does not arise.

The np 4 result matches T5b's launch 5 (690.5 against T1's 698.0). Same-job exact is 706.1, 8 ms slower than T1's 698.0. T1's own np 1 (1536.9) is 41 ms faster than L1. The comparison is between launches of one job on one binary, so this run-to-run spread of 1–3 % does not affect it. At np 1 the margin is 9.9 %, far outside it.

**R4** (`p2p_total` max/mean per evaluation, judged against `## T1`'s 2.0):
- np 4 exact (L3): 1.94–2.02, flat. np 4 admissible (L4): 1.91 at setup, then 1.94–1.96 over the 12 kept evaluations. There is no drift while the partition is kept, and the ratio stays at T1's 2.0.
- np 16 admissible (L7): 3.71 at setup, 3.82–3.91 over the kept run, with particle imbalance 0.0597–0.0619. The rise is 5 % over 12 evaluations, not a trend that grows.
  - The P2P imbalance is already in the partition. The slowest rank's `p2p_total` is about 500 ms at np 16, against 476 at np 4, so P2P does not scale past np 4 on this partition.
  - `rebalance_imbalance_tolerance` bounds particle counts and cannot see this, as R4 says.

**Found only by running:**
- On the kept path `maint_sweep_setup` is the largest maintenance cost: 537 ms at np 1 and 126 ms at np 4, against 130 and 38 under exact on the tree without empty leaves. The sweep setups of the complete tree run at every kept evaluation, and with `m2l_kernel` they decide np 1 against admissible. They are not in R3's `m2l_kernel` + `p2p_total` accounting. `## T2` measured 750 ms under exact with complete octants and all pairs.
- np 16 exits with rc 139 after `REPLAY_DONE` (see Jobs), the known multi-node teardown segfault. README Known Issues now names `maintain_replay` too.

**Affects:**
- The sweep: the two new job scripts lack an `SPDX-License-Identifier` line, as the earlier cheap-maintain job scripts do (`## T5b review` nit 1, deferred to the sweep).
- The sweep: the README Known Issues paragraph "Multi-node HIP runs … segfault at exit" was extended (this section).

## T6 review

**Verdict:** Passed
**Reviewed:** `db219c0^..d0adbb0`
**Evidence:** implementing session's jobs, output read.

- `f3po4pck1zF1` (`scripts/tuolumne/run_maintain_replay_t6.flux`, flux output
  `build-tuolumne/maintain_replay/canopy-maintain-replay-t6.f3po4pck1zF1.log`
  and the six `replay_t6_L<n>_*.f3po4pck1zF1.log`): COMPLETED, rc 0, queue
  wait 1 s, run time 2.7 min. Echoes HEAD `db219c0` with an empty
  `git status --porcelain -- src examples tests`. The one later code-side
  commit, `d0adbb0`, touches only `README.md`, so the binary is current. All
  six launches print `REPLAY_DONE` and rc 0, with no error line in any
  per-launch log.
- `f3po4qi1KLiT` (`run_maintain_replay_t6_np16.flux`, output
  `canopy-maintain-replay-t6-np16.f3po4qi1KLiT.log`, launch log
  `replay_t6_L7_dense_np16.f3po4qi1KLiT.log`): FAILED rc 139, queue wait
  69 s, run time 48 s. All 12 `REPLAY` lines and `REPLAY_DONE` precede flux's
  `Segmentation fault`, the README Known Issue. np 16 is information only and
  enters no criterion.

Both directions, from the `REPLAY` lines. The failure direction: L1 and L3
(`dense/`, `ExactTopology`, np 1 and np 4) give 12 × Rebalance/`KeysChanged`
with `keys_changed` 92 93 121 73 98 67 75 93 98 84 66 75 and `ilist_builds`
2..13. The new path: L2 and L4 (admissible + complete octants +
`NearOccupied`) give 12 × Migrate/None, `strays=0` and `outside_live=0` on
every line, `pruned_leaves=163`, `ilist_builds` 1 throughout, and `max_leaf`
69–79. L5 and L6 (`sparse/`) give 6 × Migrate/None, `max_leaf` up to 93. At
level 2013, `REPLAY_FIELD` gives `rel=6.015325e-03` at np 1 and at np 4,
within 8.1e-3. The two gradient files are 483,074 × 9 × 8 bytes. The
decision medians were recomputed from the `REPLAY_MEDIAN` and per-level
`drv_call_wall` lines: the median per-evaluation sum is 1578.05 (L1) against
1735.0 (L2) ms, and the `m2l_kernel` and `maint_sweep_setup` medians match
the log's table. The defaults therefore stay, as the Met. paragraph says.

Reading:
- `gather_gradient` and `gradient_io` are entered by every rank after every
  solve. The level test reads only replicated values, so the `MPI_Gather` /
  `MPI_Gatherv` calls are reached on every rank. Each rank-local check before
  them calls `fail`, which is `MPI_Abort`. The buffers handed to MPI are host
  `std::vector`s filled from mirrors taken after `Kokkos::fence()`. The dump
  and the comparison run outside `measure()`, so they add nothing to the
  timed calls.
- The row mapping is right: rank 0 rejects a gathered row that is out of
  range or repeated, and np 1 and np 4 agree on `max_abs_diff` to 7 digits.
  A wrong mapping would give an O(1) difference.
- Every touched file is in **Fill in**. `src/Canopy_Solver.hpp` and
  `tests/tstLaplaceSolve.hpp` are untouched, as the unchanged defaults
  require. The README rows give the defaults, and the "Between timesteps"
  paragraph gives the measured reason. The Known Issues addition follows
  CLAUDE.md "Record known issues".
- **Removes** is nothing. The diff made nothing dead. No history-narrating
  comment, TODO or `#if 0` was added. No `tasks/cheap-maintain_*.md` prompt
  file remains.

Mechanical pass (`review_checks.py`):
- K4 (2) are the one-shot host mirrors in `gather_gradient`, which runs at
  one level only. Dismissed.
- M3 (3) are host `std::vector` buffers, after the fence above. Dismissed.
- A `-Wall -Wextra` syntax-only host compile of `maintain_replay.cpp` with the
  build's flags gives the four warnings `## T6` lists
  (`Canopy_CommunicationPlan.hpp:1568`, `Canopy_DownwardSweep.hpp:3411`, and
  `Canopy_TreeBuilder.hpp:312` and `:544`). None is in the example.

1. [nit] `README.md:406`: the usage block
   `[--gradient-out-level L [--gradient-out FILE] [--gradient-ref FILE]]`
   reads as if the level may be given alone. The driver makes that a usage
   error (`examples/06_maintain_replay/maintain_replay.cpp:560`), and the
   log's `## T6` decisions say so. The rule is CLAUDE.md's "Keep README.md in
   sync". The prose below the block says what each flag does, so the gap is
   small. Accepted; fold into any later edit of that block.
2. [nit] The two new job scripts have no `SPDX-License-Identifier` line. This
   is the same as `## T5b review` nit 1, which defers the question to the
   sweep.
3. [follow-up] On the kept path, `maint_sweep_setup` over the complete tree
   (537 ms at np 1 against 130 ms on the tree without empty leaves) is, with
   `m2l_kernel`, what makes admissible slower at np 1. Making the sweep setups
   cheaper is listed under Out of scope. So is skipping empty live cells in
   the kernels (R3). Either would be a new task if the user wants
   `AdmissibleTopology` to pay off at np 1.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `88a6b00^..d0adbb0` (T1's first commit to T6's last; every
later commit touches `tasks/` only)
**Evidence:** verification job `f3poCCe65nnj`,
`scripts/tuolumne/run_ctest_cheap_sweep.flux` (committed with this section's
commit pair), output
`build-tuolumne/canopy-ctest-cheap-sweep.f3poCCe65nnj.log`, kept
`ctest-cheap-sweep-{serial,hip}.f3poCCe65nnj.LastTest.log`. COMPLETED, rc 0,
queue wait under 1 s, run time 13.1 min. It echoes HEAD `fbf3a72` with an
empty `git status --porcelain -- src examples tests`. The `CartesianTaylorSolve`
and `TreeBuilder` binaries were rebuilt for it (their last runs were at T3 and
T5, before later source changes); the other eight were already newer than
`e81b828`, the last code commit they compile.

The full tier is the union of every task's gate stems:
`^Canopy_Test_(CartesianTaylorSolve|CommunicationPlan|DownwardSweep|MultiSolve|TreeBuilder)_MPI_SERIAL_np_[1-6]$`
passed 30/30 and `..._MPI_HIP_np_[1-4]$` passed 20/20, with no `FAILED` line
in either kept log. Each of the feature's 20 new cases
(`completeOctantsTile`, `completeOctantsOffDirection`,
`completeOctantsBalance`, `rebinUnmoved`, `rebinDisplaced`, `rebinStrays`,
`liveSetHalo`, `liveSetKeepsOccupiedPairs`, `liveSetIndexedMatchesLegacy`,
`occupiedOutsideLive`, `setupTopologyNoneKeepsList`,
`AutoMaintain_CompleteOctants`, `StableTree_Migrate_KeepsInteractionList`,
`AutoAdmissible`, `AutoAdmissible_NearOccupied`, `OutsideLiveSet_Rebalances`
and the four refusals) is OK on all 21 SERIAL and all 10 HIP rank instances.
Both directions, from the case lines: `[t3-twin]` keeps 1 build against the
twin's 6 with HIP differences at most 6.3e-15; `[t4-rebin]` unmoved gives
`key_differ 0` and `strays 0`; `[t5b-outside]` gives Rebalance /
`OutsideLiveSet` / `outside_live 1` under NearOccupied and Migrate / None / 0
under `All` on the same tree. The replay halves of the criteria were verified
per task (`## T1`–`## T6` reviews); no replay code changed after T6's run.

Mechanical pass (`review_checks.py` over the whole range): K4 (51), M3 (19)
and S2 (8) are the same host mirrors in tests, the example and
`build_rebin_mirrors()`, host `std::vector` MPI buffers, and prose comments
that the per-task reviews read and dismissed. No `KOKKOS_CLASS_LAMBDA` or
`this` capture was added. No added comment narrates history.

Cross-task staleness: every function, type, member, timer and option the
feature added (`MaintenanceReport`, `_fill_report`, `_count_key_changes`,
`TopologyChange`, `RebinResult`, `build_rebin_mirrors`, `MaintainPolicy`,
`_auto_maintain_admissible`, `_rebin`, `_rank_imbalance`,
`_sort_and_setup_kept`, `EmptyLeafPairs` and its accessors,
`compute_live_set`, `for_each_touching_leaf`, the three timers, the five
`FmmConfig` fields) has a caller outside its definition. T5's **Removes**
("Tree balancing does not keep complete octants") is still gone. The
two-argument `DownwardSweep::setup` is gone from `src`, `tests` and
`examples`. No `tasks/cheap-maintain_*.md` prompt file remains.
`tests/CMakeLists.txt` is untouched across the range.

Consistency: each Conventions row is applied the same way across tasks. All
five `FmmConfig` fields have a default, a range comment and a README row. Every
tag is an `enum class`. Each refusal throws `std::invalid_argument` naming
`FmmConfig::<field>` and has a test. Every plan-reuse site (`migrate()`
`src/Canopy_Solver.hpp:516`, the `ExactTopology` stable path `:697`,
`_auto_maintain_admissible` `:875`) checks `occupied_leaves_outside_live`
before reuse. Every new timer is a `TIMER_*` constant in
`src/Canopy_Profiling.hpp`.

Doc: Current state matched the code before this sweep; the sweep updates its
status line. Known risks: R1 closed by T2's audit and tests; R2 closed by T3's
twin comparison; R3 open (T5b prunes 163 of 14,180 empty leaves on the
replay; the remaining cost is why T6 kept the defaults); R4 not observed (T6:
`p2p_total` max/mean flat over the kept run at np 4); R5 did not arise
(defaults unchanged); R6 closed by T1's replica match; R7 covered by T5b's
tests and T6's `REPLAY_FIELD`; R8 not observed in 12 evaluations on `dense/`
or 6 on `sparse/`.

1. [nit] 14 cheap-maintain job scripts in `scripts/tuolumne/` carry no
   `SPDX-License-Identifier` line (`## T5b review` nit 1, `## T6 review`
   nit 2, deferred here). Only 5 of the repository's 111 job scripts carry
   one, and the Conventions row cites a CMake source header, so the row is
   read as covering source files, not job scripts. Accepted; the sweep's own
   job script carries the line.
2. [nit] `src/Canopy_DownwardSweep.hpp:993-996`: the `_interaction_list_dirty`
   comment still breaks mid-sentence (`## T3 review` nit 1). Accepted.
3. [nit] `README.md:406`: the usage block lets `--gradient-out-level` read as
   optional-alone (`## T6 review` nit 1). Accepted.
4. [follow-up] `build_rebin_mirrors()` runs at the end of every `build()`
   under every policy: five device View allocations and a host child lookup
   over all cells, twice per `ExactTopology` evaluation (the comparison
   build and the rebuild), though only `AdmissibleTopology` calls `rebin`.
   Building the mirrors lazily on the first `rebin` after a `build()` would
   remove that from the default path. A candidate for README "Future
   Optimizations" if the user wants it tracked.
5. [follow-up] `## T6 review` follow-up 3 stands: `maint_sweep_setup` over
   the complete tree and the empty live cells in `m2l_kernel` keep
   `AdmissibleTopology` slower at np 1 (R3, Out of scope). A new design if
   wanted.

**Affects:** none
