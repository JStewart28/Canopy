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
