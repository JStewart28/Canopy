# Cheaper `ExactTopology` maintenance: re-key by `rebin`, presorted comm-plan finalize, hash-free partition graph

**Status:** NOT STARTED

## Problem

`Solver::auto_maintain()` under the default `MaintainPolicy::ExactTopology`
(`src/Canopy_Solver.hpp:625-755`) is the maintenance call of every
production time step. On the recorded deforming-sheet trajectory
(`examples/06_maintain_replay`, `deforming_sheet_483k/dense`: 483,074
particles, about 23,600 cells, 8.0M M2L and 4.4M P2P pairs at np 1) every
evaluation is a `Rebalance` with about 92 cell keys changed, and the call's
median wall time (`drv_call_wall`) is 725 ms at np 1 and 303 ms at np 4.
Its terms, median of the slowest rank per evaluation (flux job
`f3po4pck1zF1`, `build-tuolumne/maintain_replay/replay_t6_L1_dense_np01.f3po4pck1zF1.log`
and `replay_t6_L3_dense_np04.f3po4pck1zF1.log`):

| Key | np 1 (ms) | np 4 (ms) | What it times |
|---|---|---|---|
| `comm_plan_build` | 531 | 199 | `CommunicationPlan::build` |
| — `commplan_finalize_m2l` | 327 | 141 | grouping, map fill, per-list radix sort |
| — `commplan_dtt_traversal` | 99 | 32 | dual-tree traversal |
| — `commplan_finalize_p2p` | 101 | 23 | grouping, map fill, per-list `std::sort` |
| `maint_sweep_setup` | 130 | 40 | upward/downward/P2P setups |
| `maint_compare_build` | 24 | 18 | the comparison `TreeBuilder::build` |
| `builder_build` | 21 | 16 | the second `TreeBuilder::build`, after migration |
| `repartition` | 12.5 | 26.6 | `TreePartitioner::repartition` + ownership refresh |

This design makes three of those terms cheaper, each as an independent,
separately revertable optimization judged by the optimization profiling suite
(`scripts/tuolumne/opt_profile/README.md`):

- **O1** — the second tree build of a maintenance call becomes
  `TreeBuilder::rebin` into the cells the comparison build just made.
- **O2** — the indexed communication-plan finalizers emit each per-target list
  already in source-key order and fill the lists in parallel, with no per-list
  sort.
- **O3** — `TreePartitioner::partition_cells` assembles its ParMETIS graph
  without a per-edge hash lookup and sorts its vertex list on precomputed keys.

The end state: the three target metrics below are measured against the fixed
baseline, each optimization is kept or reverted by this design's acceptance
rule (V1 step 6: kept on any improvement of its target metric), and `README.md`'s Future Optimizations entries for these items are settled by
the verdict (V1 step 6): a kept O1's entry is deleted; a kept O2's or O3's
entry is rewritten to the candidates this design leaves out of scope, with the
measured result; a rejected optimization's entry gets the measured result.

| Opt | Target metric (`opt_profile.py` form) |
|---|---|
| O1 | `rep_exact_*:maintain:builder_build` |
| O2 | `rep_exact_*:maintain:comm_plan_build` |
| O3 | `rep_exact_*:maintain:repartition` |

**Out of scope:**

- An incremental communication plan (update only the cells whose keys
  changed), a device-side plan build, and a change of the public `M2LPlan` /
  `P2PPlan` types to flat arrays. See Approach for why.
- The dual-tree traversal itself and `mac_satisfied` (opt-solve-modes changes
  `mac_satisfied`).
- A serial-METIS path for small trees in `partition_cells`: it changes the
  partition, and with it the committed np 2 references of
  `LaplaceSolve.bitForBitArtifacts`.
- The `AdmissibleTopology` kept path (`_auto_maintain_admissible`,
  `_sort_and_setup_kept`): opt-admissible-maintain owns it.
- `_full_setup` (`setup()`, `rebuild()`, the escape path): its two builds stay.

## Approach

### O1 — re-key migrated particles with `rebin`

Every caller of `_finish_topology_change` (`Solver.hpp:1027-1064`) and
`_finish_topology_stable` (`Solver.hpp:1073-1081`) has just run
`_builder.build()` on the current positions: `migrate()` (`:503-507`),
`rebalance()` (`:563-565`), `auto_maintain` (`:679-682`, `maint_compare_build`)
and `_auto_maintain_admissible`'s rebalance branch (`:900-902`). Between that
build and the second one (`:1033-1035`, `:1076-1078`) only `repartition` or
`redistribute` runs, which moves particles between ranks without changing
positions. `TreeBuilder::build` (`TreeBuilder.hpp:842-1119`) is a function of
the global particle set alone: an `MPI_MIN`/`MPI_MAX` bounding box and
`MPI_SUM` integer counts per level. So the second build reproduces the cell
list it replaces, and exists only to recompute the leaf key of each local
particle.

`TreeBuilder::rebin` (`TreeBuilder.hpp:1164-1265`) does that in one device
pass and one `MPI_Allreduce` of per-cell counts, using the device mirrors that
`build()` already made (`build_rebin_mirrors`, `:1121-1162`). It descends by the
same `which_octant` rule as `build()`, and `TreeBuilder.rebinUnmoved`
(`tests/tstTreeBuilder.hpp:1178-1248`) checks it reproduces `build()`'s keys
and counts element for element.

One difference: `rebin` first tests each particle against the closed root
cube $[c - h, c + h]$ in floating point, while `build()` places every particle
without a bounds test. In bare double, $c = \frac{1}{2}(lo + hi)$ and
$h = \frac{1}{2}(hi - lo)$ give $c - h > lo$ or $c + h < hi$ in about a quarter
of random boxes (e.g. $lo$ = `0.49543508709194095`,
$hi$ = `0.9449261518806791` gives $c - h > lo$). `build()` does not see that
box: `compute_global_bounding_box` (`TreeBuilder.hpp:606-614`) pads each face
by $10^{-10}$ of the width before any `FmmConfig` tolerance, about $10^6$ ulps,
so even with zero tolerances (the `FmmConfig` default, `Solver.hpp:78-83`) no
particle sits on a root-cube face, and `rebin` of the positions `build()` saw
returns no strays. O1 re-keys with `rebin`; if it ever reports strays it runs
the `build()` it replaces. The stray count is all-reduced, so every rank takes
the same branch.

`rebin` also re-derives every cell's `global_count` from the re-keyed
particles. Their sum over leaves plus the strays must equal the leaf total
before the migration; a mismatch means the migration lost or duplicated a
particle, and throws.

**The lazy-mirror entry is subsumed, and gets no task.** README's "Build the
rebin mirrors only when `rebin` needs them" rests on `ExactTopology` never
calling `rebin`. After O1 every `ExactTopology` maintenance call that reaches
`_finish_topology_*` reads the mirrors its comparison build made, so on the
`auto_maintain` path there is nothing left to defer. The one unread set left
is the first build of `_full_setup` (`Solver.hpp:940-944`), once per
`setup()`, `rebuild()` or escape. Task V1 rewrites that entry to that residual
if O1 is kept, and leaves it as it is if O1 is reverted.

### O2 — presorted, parallel finalize of the indexed plan

The indexed build (`set_indexed_build`, on by default through
`FmmConfig::indexed_comm_plan`) emits `(target, source)` cell-index pairs into
`_m2l_emits` / `_p2p_emits` during the traversal
(`CommunicationPlan.hpp:1303-1366`). `finalize_m2l_plan_indexed`
(`:1499-1526`) groups them by target with a stable counting sort
(`impl::for_each_target_group`, `:1466-1489`), pushes each group into
`interaction_lists[cells[t].key]` serially, then sorts every list by source
key (`sort_interaction_lists`, `:1052-1108`: radix-256 over 8 passes for lists
of 64 or more). `finalize_p2p_plan_indexed` (`:1528-1561`) does the same with a
serial `std::sort` per list. Both sorts exist only to put each list in source
key order.

O2 puts the emissions in that order before grouping: a key rank per cell
(position in ascending `(key, index)` order) is computed once in
`build_index_tables`, and the grouping becomes two stable counting sorts, by
the source's key rank and then by target. Each target's sources then come out
ascending by key, which is exactly the order the radix sort and `std::sort`
produce, because a target never lists one source key twice (each key is
reached only through its linked occurrence, `build_index_tables`,
`:1165-1193`). The map entries are created serially in ascending target order,
as now, and the lists are then resized and filled in a host
`Kokkos::parallel_for`, as `sort_interaction_lists` already parallelizes.

The public types `M2LPlan::interaction_lists` and `P2PPlan::neighbor_lists`
(`unordered_map` of `vector`) do not change, so no consumer changes:
`DownwardSweep::build_interaction_list_device` (`DownwardSweep.hpp:1663+`),
`P2P::build_neighbor_lists_device` (`P2P.hpp:372+`), `maintain_replay.cpp:683-687`
and the tests. A flat-array public type would cut more, but its main consumer
is the interaction-list build that opt-ilist-build rewrites concurrently, and
`P2P::build_neighbor_lists_device` takes its target order from the map's
iteration order. An incremental plan is rejected because every `Rebalance` also
repartitions, and `ParMETIS_V3_AdaptiveRepart` can move ownership of cells
anywhere in the tree, which changes send and receive sets far from the changed
keys.

The hash-driven build (`set_indexed_build(false)`) keeps its own finalizers and
`sort_interaction_lists`; it is the reference that
`CommunicationPlan.testIndexedMatchesLegacy{Deep,Basic}` and
`liveSetIndexedMatchesLegacy` compare the indexed plan against, list by list
(`tests/tstCommunicationPlan.hpp:96-150`, `:657-700`).

### O3 — partition graph without per-edge hashing

`partition_cells` (`TreePartitioner.hpp:400-769`) sorted the vertex list with
a comparator that shifted both keys on every comparison, and looked up every
parent, child and 26 neighbours of each local vertex in a
`std::unordered_map<MortonKey, int> m_of_key`. O3 precomputes each vertex's
shifted key once and sorts on it (`:432-441`), and replaces `m_of_key` with a
vector of `(key, m)` sorted by key (`:531-534`) and searched with
`std::lower_bound` by `impl::find_sorted_key` (`:384-398`). The edges are pushed in the same order with the same
weights, so `xadj`, `adjncy`, `adjwgt` and `vwgt` are identical, ParMETIS
(fixed seed, `options[2] = 15`) returns the same partition, and every
ownership hash stays the same.

Before the change, O3 adds two level-2 timers, `partition_graph` (vertex list,
sort, bands, suppliers, graph) and `partition_parmetis` (the communicator
split, ParMETIS, the failure `MPI_Allreduce` and the `MPI_Allgatherv`), in a
commit of their own that is kept whatever the verdict, so the suite shows
where `repartition` goes. `repartition` also contains the particle migration
and the ownership refresh, which O3 does not touch, so O3's improvement on that
metric is small (risk R5).

### Ordering and measurement

O1, O2 and O3 touch different files (`Canopy_Solver.hpp` plus tests;
`Canopy_CommunicationPlan.hpp`; `Canopy_TreePartitioner.hpp` and
`Canopy_Profiling.hpp`) and depend on nothing but O0. One suite run (V1j)
measures all three together; each metric isolates its own optimization because
no other optimization changes the code under that key. V1 applies the
acceptance rule per optimization and reverts any rejected one alone.

### Overlapping work in sibling clones

- **opt-admissible-maintain** edits `Canopy_Solver.hpp` maintenance code
  (`_auto_maintain_admissible`, `_sort_and_setup_kept`, `maint_sweep_setup`).
  O1 edits only `_finish_topology_change`, `_finish_topology_stable`, the flow
  comments of `migrate()`/`rebalance()`, and adds one private helper.
- **opt-solve-modes** edits `CommunicationPlan::mac_satisfied`. O2 edits only
  `build_index_tables`, the two indexed finalizers, `impl::` helpers and
  members.
- **opt-ilist-build** rewrites `DownwardSweep::build_interaction_list_device`,
  which reads `M2LPlan::interaction_lists`. O2 keeps that type and its content
  bit for bit.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Each optimization lands in its own commits, message prefixed `[O1]`, `[O2]` or `[O3]`; O3's timer commit is prefixed `[O3-timers]`. No commit mixes two. | V1 reverts a rejected optimization with `git revert` alone. | `git log --oneline 5c0363b..HEAD` |
| Baseline timer keys keep their names and scopes: `builder_build` times the re-key step (rebin, or its fallback build) inside `_finish_topology_*`; `comm_plan_build`, `commplan_*`, `repartition` unchanged. New keys are only added. | `opt_profile.py compare` errors on a metric key missing from either run. | `git diff 5c0363b -- src/Canopy_Profiling.hpp` shows only added lines; `grep -n TIMER_BUILDER_BUILD src/Canopy_Solver.hpp` |
| No public signature or type changes: `M2LPlan`, `P2PPlan`, `TreeBuilder`, `TreePartitioner`, `Solver` public members are as at `5c0363b`. | Consumers and sibling designs read them. | `git diff 5c0363b -- src` shows no change to a public declaration (by reading) |
| Plans are bit for bit as before: indexed plan equals hash-driven plan, list by list and in list order. | O2 is a cost change only. | `CommunicationPlan.testIndexedMatchesLegacy*`, `liveSetIndexedMatchesLegacy` |
| Results are bit for bit as before on SERIAL: the `[multisolve-dev]` and `[Canopy diag] (partition\|refresh_ownership\|auto_maintain)` lines of a SERIAL gate run match O0's as multisets. | All three optimizations change cost, not output. | the `diff` in each task's exit criterion |
| Fail loudly: O1 throws `std::logic_error` when the re-keyed leaf total plus strays differs from the pre-migration total; O2 throws `std::logic_error` when two emitting cells share a key. | A lost particle or an aliased list would otherwise give a plausible wrong field. | by reading |
| Every branch that guards a collective is decided by an all-reduced value (O1: `RebinResult::strays`, the leaf totals). | A rank-dependent branch around `build()`'s per-level `MPI_Allreduce` deadlocks. | by reading |
| Host-only loops use `Kokkos::parallel_for` with `Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>` and may capture by reference; each iteration writes only its own list. No device kernel changes. | Matches `sort_interaction_lists` (`CommunicationPlan.hpp:1061-1068`); a shared write would race only with more than one OpenMP thread, which ctest never uses (`OMP_NUM_THREADS=1`). | by reading; O2's 8-thread run |
| No `#ifdef KOKKOS_ENABLE_*` and no `MPI_COMM_WORLD` in `src/` changes; collectives use `_comm`. | One source for every backend; library code takes a communicator. | `git diff 5c0363b -- src \| grep -nE 'KOKKOS_ENABLE_\|MPI_COMM_WORLD'` empty |
| Scratch vectors of the plan and partition builds are members or locals reused per build; no `Kokkos::View` is allocated by O2 or O3. | Matches the existing emission buffers (`CommunicationPlan.hpp:344-360`). | by reading |
| Changed headers compile warning-free: compile the gate stem's SERIAL test source once with the build's flags plus `-Wall -Wextra` into `/tmp` and compare warnings with the same compile at `5c0363b`. | No new warnings. | the two warning lists |
| Comments say what the code does now: no "previously", "used to", "no longer", "old". Units and ownership stated on new members. | `CLAUDE.md`. | `git diff 5c0363b \| grep -niE 'previously\|used to\|no longer\|the old'` empty |
| Build only named targets: `Canopy_Test_<Stem>_MPI_{SERIAL,HIP}` for the task's stems; V1j builds `scaling_breakdown scaling_breakdown_ct maintain_replay`. | `CLAUDE.md`, Builds. | the `make` lines in the log |
| ctest selection uses anchored regexes, SERIAL np 1-6 and HIP np 1-4, through `scripts/tuolumne/run_ctest_opt_exact_maintain.flux`. | `CLAUDE.md`, Tests; flux refuses HIP np 5-6. | the script's provenance block |
| `README.md` is edited only by V1, only in the four Future Optimizations entries V1's **Fill in** names. | Siblings edit the same file. | `git diff 5c0363b -- README.md` |

### Deliberate deviations

- **O1 falls back to `build()` when `rebin` reports strays.** The fallback is
  defensive: the $10^{-10}$ bounding-box pad keeps every particle off the root
  cube's faces, so it is not expected to fire, and a `[Canopy diag] rekey`
  line counts it if it does. Strays conserve the total, so they are not
  treated as a defect; the conservation check, which does indicate one,
  throws.
- **O1 times `rebin` under `builder_build`, not `maint_rebin`.** The key names
  the builder's re-key step of `_finish_topology_*`; renaming it would make the
  baseline comparison impossible. `Solver::_rebin` (which times `maint_rebin`)
  is not used here.
- **O2 keeps the hash-driven finalizers and `sort_interaction_lists`.** They
  are the reference the equality tests compare against, not dead code.
- **O2 creates map entries in ascending target order with no `reserve`**, as
  `finalize_*_indexed` does now, so the maps' bucket history and iteration
  order stay as they are: `P2P::build_neighbor_lists_device` takes its target
  order from that iteration.

## Current state

- `_finish_topology_change` and `_finish_topology_stable` each call
  `_rekey_migrated` under `TIMER_BUILDER_BUILD` after the migration; it runs
  `_builder.rebin`, checks the leaf total, and runs `_builder.build()` only if
  `rebin` reports strays. The flow comments of `migrate()` and `rebalance()`
  list `rebin` after the migration; those of `setup()` and `rebuild()` list
  `_full_setup`'s second `build`.
- `TreeBuilder::build()` always ends with `build_rebin_mirrors()`
  (`TreeBuilder.hpp:1118`); `rebin` throws `std::logic_error` without valid
  mirrors (`:1170-1174`); `update()` invalidates them (`:1660`).
- `rebin` sets every cell's `global_count` and the particle keys, reallocating
  `_particle_keys` only when its extent differs (`:1180-1181`). A stray's key
  is `ROOT_KEY`; strays count in no cell.
- The indexed plan build is the default (`FmmConfig::indexed_comm_plan = true`).
  Its finalizers group emissions by target with `impl::for_each_target_group`
  (`CommunicationPlan.hpp:1470`); the M2L finalizer then calls
  `sort_interaction_lists`, and the P2P finalizer sorts each list as it fills
  it. O2's presorted, parallel finalize is not applied (V1 REJECT, revert
  `ee647b8`).
- `partition_cells` times its vertex list, sort, bands, suppliers and graph
  under the level-2 key `partition_graph` (`TreePartitioner.hpp:417`), and the
  communicator split, ParMETIS, failure `MPI_Allreduce` and `MPI_Allgatherv`
  under `partition_parmetis` (`:599`), each in its own brace block
  (`[O3-timers]` `b378eb4`). It sorts the vertices on keys shifted once per
  vertex, and `add_edge` finds a key's Morton position with
  `impl::find_sorted_key` (`:389`, called at `:550`) in a key-sorted
  `(key, m)` vector (O3, kept by V1: `56b53aa`, reverted as `8cc17df` and
  restored as `ecf6a35`). It returns early at `_comm_size == 1` after the
  vertex sort, inside the `partition_graph` block (`:474`), so at np 1 only the
  sort is on O3's path.
  Its profiling block (`:680`, rank 0, `reporting_enabled()` only) is off
  in the suite: `maintain_replay` calls `set_reporting(false)`
  (`maintain_replay.cpp:627`).
- The baseline for all metrics is `/p/lustre5/stewartj/Canopy/opt_baseline/runs`
  from commit `5c0363b`. It is complete: it has `rep_exact_np01.log` and
  `rep_exact_np04.log`, `opt_baseline/JOBID` is `f3pyUehLtCaK`, and that job's
  log ends `### suite status=0`. The table in Problem is from an earlier run and
  only indicative.
- `scripts/tuolumne/opt_profile/` exists in the clone (`opt_profile.py`,
  `README.md`, `run_opt_profile.flux`, `stage_opt_profile.sh`); V1j uses the
  clone's copy.
- The work happens in the clone
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain`,
  branch `opt/exact-maintain`, build directory `build-tuolumne/` inside it.
  O0 added the gate script `scripts/tuolumne/run_ctest_opt_exact_maintain.flux`
  and configured `build-tuolumne/` with `run_cmake_tuolumne.sh`.

Known pre-existing defects in the gate stems' neighbourhood (README Known
Issues): HIP results are not bit-reproducible run to run, so the bitwise line
comparisons are SERIAL only; `LaplaceSolve.bitForBitArtifacts` checks bits at
np 1-2 SERIAL only; `SolveFusedM2L.FP32_smokeTest` is commented out. O0 records
whatever else fails at `5c0363b`.

## Progress log

Session record: [`opt-exact-maintain-progress-log.md`](opt-exact-maintain-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled; its `**Affects:**` lines index which
entries change a later task's plan.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

Shared definitions used by the exit criteria:

- **Gate script**: `scripts/tuolumne/run_ctest_opt_exact_maintain.flux`
  (made by O0), submitted from the clone as
  `flux batch scripts/tuolumne/run_ctest_opt_exact_maintain.flux <tag> '<StemA|StemB>'`.
  It runs `ctest --output-on-failure -R '^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$'`,
  then, with the HIP environment of `systems/tuolumne/claude.md` §4,
  `ctest --output-on-failure -R '^Canopy_Test_(<stems>)_MPI_HIP_np_[1-4]$'`,
  and copies each `Testing/Temporary/LastTest.log` to
  `build-tuolumne/ctest-oem-<tag>-{serial,hip}.<jobid>.LastTest.log`.
- **Tagged lines** of a SERIAL `LastTest.log`:
  `sed -E 's/^[0-9]+: //' <log> | grep -E '^\[(multisolve-dev|Canopy diag\] (partition|refresh_ownership|auto_maintain))' | sort`.
  "Tagged lines match O0" means `diff` of this output for the task's log and
  O0's SERIAL log is empty, after removing lines of tests the task added.

### O0 — Configure the clone, add the gate script, record the gate at `5c0363b` — **DONE**
**Depends on:** none
**Fill in:** `scripts/tuolumne/run_ctest_opt_exact_maintain.flux` (new).
**Removes:** nothing
**Reference:** `scripts/tuolumne/run_ctest_cheap_sweep.flux` (structure,
provenance block, SERIAL-then-HIP order, environment); `run_cmake_tuolumne.sh`;
`systems/tuolumne/claude.md` §1-5.
**Do:**
1. In the clone, activate the spack environment (`systems/tuolumne/claude.md`
   §1). If `build-tuolumne/` is absent: `mkdir build-tuolumne && cd
   build-tuolumne && ../run_cmake_tuolumne.sh`.
2. Write the gate script: one node, `--exclusive`, `--time-limit=30m`,
   `-q pdebug`, `--bank=unm`, output `build-tuolumne/{{name}}.{{jobid}}.log`
   in the clone; arguments `<tag>` and `<stems>`; `CANOPY_SRC` the clone;
   provenance (job ID, HEAD, `git status --porcelain -- src examples tests`,
   md5 of each test binary); exit 1 if either ctest fails. Commit it as
   `[O0] gate script`.
3. Build the union of all tasks' stems, SERIAL and HIP:
   `make -j 32` with `Canopy_Test_<S>_MPI_SERIAL Canopy_Test_<S>_MPI_HIP` for
   `S` in TreeBuilder, TreePartitioner, CommunicationPlan, DownwardSweep,
   FarFieldContract, LaplaceSolve, CartesianTaylorSolve, MultiSolve.
4. Submit the gate with tag `o0` and all eight stems; wait (a five-stem run of
   the same kind took 3.4 + 2.3 min, `tasks/cheap-maintain-progress-log.md`
   T5). Record per-entry pass/fail and the tagged-line count in the log.
**Exit criterion:** the gate job's log shows provenance HEAD = the `[O0]`
commit and both ctest runs completed (not killed by the time limit); the
progress log lists every failing entry by name, or states that none failed,
and gives the path of `ctest-oem-o0-serial.<jobid>.LastTest.log` with a
non-zero tagged-line count. A failure here is recorded, not fixed: later tasks
must not add failures beyond this list.

**Met.** Gate job `fBeDtas9H` (tag `o0`, all eight stems) logged provenance
HEAD `38df2dc` (`[O0] gate script`, source identical to `5c0363b`), a clean
`git status` for `src examples tests`, and both `ctest ... rc=0` lines: SERIAL
48/48 passed (656 s), HIP 32/32 passed (270 s). No entry failed.
`build-tuolumne/ctest-oem-o0-serial.fBeDtas9H.LastTest.log` has 2083 tagged
lines.

### O1 — Re-key migrated particles with `rebin` instead of a second build — **DONE**
**Depends on:** O0
**Fill in:** `src/Canopy_Solver.hpp` — new private helper
`template <int PositionIdx, class AoSoA> void _rekey_migrated( AoSoA& particles )`,
its calls in `_finish_topology_change` and `_finish_topology_stable`, and the
flow comments at `:418`, `:481`, `:549`, `:578`, `:1075`;
`src/Canopy_TreePartitioner.hpp` — `sort_particles_by_leaf` throws
`std::logic_error` when `particle_keys()` and the AoSoA differ in size (its
classify kernel reads `particle_keys()` at every AoSoA index);
`tests/tstTreeBuilder.hpp` — test `TreeBuilder.rebinRootRounding`;
`tests/tstMultiSolve.hpp` — test `MultiSolve.MigrateRekeyMatchesBuild`.
**Removes:** the `_builder.build( positions, _num_local )` calls at
`Solver.hpp:1033-1035` and `:1076-1078` (replaced by `_rekey_migrated`), and
the comment "Rebuild particle_keys for the (now migrated) particles"
(`:1075`). The flow comments of `migrate()` and `rebalance()` list `rebin` in
place of the post-migration `build`; those of `setup()` and `rebuild()` keep
`_full_setup`'s post-migration `build` and lose the trailing `→ build` after
`sort_by_leaf`, which no code runs.
**Reference:** `TreeBuilder::rebin` (`TreeBuilder.hpp:1164-1265`);
`TreeBuilder.rebinUnmoved` (`tests/tstTreeBuilder.hpp:1178-1248`) for the
key/count comparison pattern; `Solver::_rank_imbalance` (`Solver.hpp:799-813`)
for the leaf-total loop; the `[Canopy diag]` print pattern at `:910-925`.
**Do:**
1. `_rekey_migrated`, collective, called where the second build was, inside
   the same `CANOPY_SCOPED_TIMER( TIMER_BUILDER_BUILD )` scope:
   - `before` = sum of `global_count` over leaves of `_builder.cells()`
     (`long long`), read before calling `rebin`;
   - `r = _builder.rebin( positions, _num_local )` (not `_rebin`, which times
     `maint_rebin`);
   - `after` = the same leaf sum; if `after + r.strays != before`, throw
     `std::logic_error` naming both totals and the strays;
   - if `r.strays > 0`, call `_builder.build( positions, _num_local )`, and
     under `CANOPY_ENABLE_PROFILING` print on rank 0 of `_comm` when
     `Profiling::reporting_enabled()`:
     `[Canopy diag] rekey fallback strays=<n>`.
   Comment on the helper: precondition (the cell list was built from the same
   global particle set; only rank ownership changed since), and why strays can
   occur without a defect (one sentence).
2. Commit `[O1] ...`, with the tests of steps 3-4 in the same or an adjacent
   `[O1]` commit.
3. `TreeBuilder.rebinRootRounding`: on rank 0 only, particles spanning
   $x \in$ [`0.49543508709194095`, `0.9449261518806791`] with both
   extremes present and smaller y/z extents; zero tolerances; `build()` then
   `rebin()` on the same positions: assert the pair gives `c - h > lo` in bare
   double, `strays == 0` over all ranks, and neither extreme's key is
   `ROOT_KEY` (the bounding-box pad holds both).
4. `MultiSolve.MigrateRekeyMatchesBuild`: a `Solver` with zero tolerances on a
   cloud including the step-3 extremes, `setup`, a small displacement that
   keeps every particle inside the root box, `auto_maintain`, then `migrate`.
   After each, build an independent `TreeBuilder` (same `FmmConfig` fields)
   on the solver's particles and `num_local_particles()`, and assert cell keys,
   `is_leaf`, `global_count`, and every local particle key equal
   `solver.builder()`'s.
5. Gate tag `o1`, stems `TreeBuilder|MultiSolve|LaplaceSolve|CartesianTaylorSolve`.
6. Failure direction, not committed: with the re-key skipped (no `rebin` in
   `_rekey_migrated`), run `MultiSolve.MigrateRekeyMatchesBuild` from
   `Canopy_Test_MultiSolve_MPI_SERIAL` at np 1-4 and record the failure. At
   np 1-2 no particle changes rank in this cloud, so the stale keys are still
   correct and the test passes; at np 3-4 `sort_particles_by_leaf` throws its
   size `std::logic_error`. Restore and rebuild.
**Exit criterion:** gate `o1` passes every entry that passed in O0, including
both new tests at every rank count; tagged lines match O0; the progress log
records step 6's failure text, the count of
`[Canopy diag] rekey fallback` lines in `ctest-oem-o1-serial.*.LastTest.log`,
and the `-Wall -Wextra` comparison for `tstMultiSolve` SERIAL.

**Met.** Gate `fKyyveeb1` (tag `o1`, HEAD `7122ffc`, clean `git status` for
`src examples tests`): SERIAL 24/24 and HIP 16/16 passed. `MigrateRekeyMatchesBuild`
and `rebinRootRounding` report `OK` on every rank of SERIAL np 1-6 and HIP np 1-4.
O0's 1686 tagged lines for the four stems all appear in the O1 SERIAL log with
the same multiplicity, and the only extra lines are the 25 printed by
`MigrateRekeyMatchesBuild`. `ctest-oem-o1-serial.fKyyveeb1.LastTest.log` has 0
`[Canopy diag] rekey fallback` lines. Step 6, with the re-key skipped: the test
passes at np 1-2, where no particle changes rank, and at np 3-4 it fails with
`sort_particles_by_leaf`'s `std::logic_error` ("builder has 201 particle keys
for 185 particles; …"); without that check it segfaulted. `-Wall -Wextra`
for `tstMultiSolve` SERIAL gives the same 8 warnings before and after, none in a
changed file. No post-migration `build` is left in `_finish_topology_*`
outside `_rekey_migrated`'s fallback, and the "Rebuild particle_keys" comment
is gone.

### O2 — Presorted, parallel finalize of the indexed communication plan — **DONE**
**Depends on:** O0
**Fill in:** `src/Canopy_CommunicationPlan.hpp` — `build_index_tables`
(adds `_key_rank`), `finalize_m2l_plan_indexed`, `finalize_p2p_plan_indexed`,
new `impl::group_by_target_ranked`, new private members for its scratch, and
the comments at `:1162-1163` and `:484-485`.
**Removes:** `impl::for_each_target_group` (`:1466-1489`); the
`sort_interaction_lists()` call in `finalize_m2l_plan_indexed` (`:1516`); the
per-list `std::sort` in `finalize_p2p_plan_indexed` (`:1545`); the words "both
builds" in the comments of `sort_interaction_lists` (`:484-485`) and above
`build_index_tables` (`:1162-1163`), which then describe the hash-driven build
only.
**Reference:** `finalize_*_indexed` and `for_each_target_group` as they are;
`sort_interaction_lists` (`:1052-1108`) for the host `parallel_for` pattern;
`testIndexedMatchesLegacy` (`tests/tstCommunicationPlan.hpp:657-700`) and the
plan comparison at `:96-150`.
**Do:**
1. `_key_rank` (`std::vector<int>`, one per cell of the last `build()`):
   position of cell `i` in ascending `(cells[i].key, i)` order. Computed in
   `build_index_tables` by sorting an index vector.
2. `impl::group_by_target_ranked( pairs, source_rank, n_cells, offsets,
   sources, scratch )`: counting sort of `pairs` by `source_rank[p.second]`
   into `scratch`, then stable counting sort of `scratch` by `p.first`, writing
   sources; `offsets` has `n_cells + 1` entries. Contract on the declaration:
   targets ascending; within a target, sources ascending by rank; inputs
   unchanged.
3. Each indexed finalizer: group; then, serially in ascending `t` with a
   non-empty group, `try_emplace( cells[t].key )` into the plan's map (no
   `reserve`), throw `std::logic_error` if the key was already present, and
   record a pointer to the list; then one host
   `Kokkos::parallel_for( RangePolicy<DefaultHostExecutionSpace> )` over the
   recorded lists that resizes each and fills `{ cells[s].key, s }` (M2L) or
   `cells[s].key` (P2P). The receive/send/ghost handling (`sort_unique`) is
   unchanged.
4. Commit `[O2] ...`.
5. Gate tag `o2`, stems
   `CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|MultiSolve`.
6. Threads: inside a one-node allocation (or a batch script saved under
   `scripts/tuolumne/`), run the HIP binary directly with
   `OMP_NUM_THREADS=8` and the HIP environment,
   `flux run --ntasks=<N> --nodes=1 --exclusive --gpus-per-task=1 --cores-per-task=8 build-tuolumne/tests/Canopy_Test_CommunicationPlan_MPI_HIP --gtest_filter='*IndexedMatchesLegacy*'`
   at N = 1 and 4 (ctest pins `OMP_NUM_THREADS=1`, so it never runs the
   parallel fill with more than one thread).
7. Failure direction, not committed: fill each M2L list in descending order,
   run `Canopy_Test_CommunicationPlan_MPI_SERIAL` at np 2, and record that
   `testIndexedMatchesLegacyBasic` fails at "m2l list of". Restore.
**Exit criterion:** gate `o2` passes every entry that passed in O0; tagged lines
match O0; step 6 passes at N = 1 and 4; the log records step 7's failure text
and the `-Wall -Wextra` comparison for `tstCommunicationPlan` SERIAL.

**Met.** Gate `f3q9qEnWxQ9m` (tag `o2`, HEAD `66edec0`, clean `git status` for
`src examples tests`): SERIAL 30/30 and HIP 20/20 passed, as in O0. Tagged
lines of the five stems: all 1700 of O0's appear in the O2 SERIAL log with the
same multiplicity; the 25 extra lines are exactly those O1's
`MigrateRekeyMatchesBuild` adds (O2's multiset equals O1's on the shared
stems `MultiSolve|LaplaceSolve`). Step 6 (`f3q9hzr1jUWs`, HIP binary,
`OMP_NUM_THREADS=8`, one APU per rank): `*IndexedMatchesLegacy*` passes, 3
tests on every rank, at N = 1 and 4. Step 7 (`f3q9cu1SmdzP`, M2L lists filled
in descending order): `testIndexedMatchesLegacyBasic` fails on both ranks at
`tstCommunicationPlan.hpp:135` with "m2l list of <key>" (1476 such failures, no
"p2p list of"). `-Wall -Wextra` for `tstCommunicationPlan` SERIAL gives the
same 6 warnings before (`2cd4167`, source equal to `5c0363b`) and after
(`66edec0`), including the 2 unused-`ownership` ones in
`CommunicationPlan.hpp`; the build of the ten targets shows no warning from
that header. `impl::for_each_target_group`, the `sort_interaction_lists()` call
and the per-list `std::sort` in the indexed finalizers, and "both builds" are
gone.

### O3 — Partition graph without per-edge hashing — **DONE**
**Depends on:** O0
**Fill in:** `src/Canopy_Profiling.hpp` — `TIMER_PARTITION_GRAPH = "partition_graph"`
and `TIMER_PARTITION_PARMETIS = "partition_parmetis"` beside `TIMER_PARTITION`
(`:98`); `src/Canopy_TreePartitioner.hpp` — `partition_cells`, and a new
`impl` (or file-local) sorted-key lookup helper.
**Removes:** `m_of_key` and its `find` in `add_edge`; the shifting comparator
of the vertex sort.
**Reference:** `partition_cells` as it is; `CANOPY_SCOPED_TIMER_DETAILED`
(`Canopy_Profiling.hpp:594-597`) as used in `CommunicationPlan::build`.
**Do:**
1. Timers, commit `[O3-timers]`, kept whatever V1 decides: `partition_graph`
   from the start of `partition_cells` through the `vwgt` loop (at
   `_comm_size == 1` it ends at the early return), `partition_parmetis` from
   `MPI_Comm_split` through the `MPI_Allgatherv`. Nothing else changes.
2. Optimization, commit `[O3] ...`: a `std::vector<MortonKey>` of each
   vertex's shifted key computed once; sort the vertex indices by
   `(shifted key, depth)`; a `std::vector<std::pair<MortonKey, int>>` of
   `(cells[vtx[m]].key, m)` sorted by key; `add_edge` finds `k` by
   `std::lower_bound` and pushes nothing when absent. Edge push order and
   weights unchanged.
3. Gate tag `o3`, stems `TreePartitioner|MultiSolve|LaplaceSolve`.
4. Failure direction, not committed: change the neighbour edge weight from 1
   to 2, rerun `Canopy_Test_MultiSolve_MPI_SERIAL` at np 3 with its output
   captured, and record that a `[Canopy diag] partition ... hash=` line
   differs from O0's. Restore.
**Exit criterion:** gate `o3` passes every entry that passed in O0, including
`LaplaceSolve.bitForBitArtifacts` at np 2; tagged lines match O0 (so every
`partition` and `refresh_ownership` hash is unchanged); the log records step
4's differing line and the `-Wall -Wextra` comparison for `tstTreePartitioner`
SERIAL.

**Met.** Gate `o3` (`f3qAWUDdyRJ7`, HEAD `db36861`, clean `src`): SERIAL 18/18
and HIP 12/12, `LaplaceSolve.bitForBitArtifacts` OK on both np 2 ranks. Tagged
lines: O0 vs O3 on `TreePartitioner` 97 = 97, equal; O1 vs O3 on
`MultiSolve|LaplaceSolve` 1425 = 1425, equal; the 25 lines O3 adds to O0 on the
three stems are exactly O1's `MigrateRekeyMatchesBuild` lines. Step 4
(`f3qAPJbtX2By`, neighbour weight 2): 47 of O0's 77 np 3 MultiSolve
`partition` lines change hash. `-Wall -Wextra` on `tstTreePartitioner` SERIAL:
the same 4 `TreeBuilder.hpp` warnings at `2cd4167` and `56b53aa`. `grep -n
m_of_key src/` is empty; `git diff 5c0363b -- src/Canopy_Profiling.hpp` adds
two lines only.

### V1j — Build, stage and submit the optimization profiling suite — **DONE**
**Depends on:** O1, O2, O3
**Fill in:** nothing in the repository.
**Submits:** `run_opt_profile.flux` (the clone's
`scripts/tuolumne/opt_profile/`);
4 nodes × 60 min, `pdebug`, bank `unm` (the script's own directives);
expected run time about 20 min (baseline job `f3pyUehLtCaK`, same twelve
launches, ran 17.5 min; `scripts/tuolumne/opt_profile/README.md`);
staged directory `/p/lustre5/stewartj/Canopy/opt_exact-maintain/stage_<sha>`;
output `/p/lustre5/stewartj/Canopy/opt_exact-maintain/runs_<sha>`, job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.<jobid>.log`.
**Removes:** nothing
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Running it on a
branch"; `stage_opt_profile.sh`.
**Do:**
1. `git status --porcelain -- src examples` is empty and HEAD is the last
   reviewed commit of O1-O3.
2. Spack environment active; `build-tuolumne/` configured (O0).
   `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`.
3. `S=<opt_profile dir>; D=/p/lustre5/stewartj/Canopy/opt_exact-maintain;
   SHA=$(git rev-parse --short HEAD)`;
   `$S/stage_opt_profile.sh build-tuolumne $D/stage_$SHA`;
   `flux batch $S/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA` with no
   extra arguments.
4. Log `**Jobs:**` with the job ID, `$SHA`, both paths.
**Exit criterion:** the three drivers built with no warning from a changed
file; `$D/stage_$SHA/COMMIT` equals `git rev-parse HEAD` and
`$D/stage_$SHA/DIRTY` is empty; `flux batch` printed a job ID, which is on the
log's `**Jobs:**` line.
**Met.** At HEAD `b7a915f` (O3 `56b53aa` plus `tasks/`/`scripts/` commits only;
`git status --porcelain -- src examples` empty), `scaling_breakdown`,
`scaling_breakdown_ct` and `maintain_replay` built in `build-tuolumne/` with
`BUILD_RC=0` (log `build-tuolumne/v1j_make.log`); the log has no warning naming
`Canopy_Solver.hpp`, `Canopy_CommunicationPlan.hpp`,
`Canopy_TreePartitioner.hpp` or `Canopy_Profiling.hpp`, and no warning other
than Kokkos HIP occupancy ones. `stage_b7a915f/COMMIT` is
`b7a915f3b9860b93a6553b0cb957d0c1a99db9a3`, equal to `git rev-parse HEAD`, and
`DIRTY` is empty. The wrapper printed job `f3qAcudUXfZ9`, which was running
(`R`, `tuolumne[1018-1021]`) at the confirming query.

### V1 — Judge each optimization against the baseline and settle README — **DONE**
**Depends on:** V1j
**Fill in:** `README.md` Future Optimizations entries "Replace the second tree
build of a maintenance call with `rebin`", "Rebuild the communication plan
incrementally, or into flat arrays", "Partition cost on small trees", "Build
the rebin mirrors only when `rebin` needs them"; `git revert` of rejected
optimizations.
**Removes:** per verdict: a kept O1's README entry; from a kept O2's or O3's
entry, the candidate that optimization implemented; a rejected optimization's
code commits (by `git revert`, never history rewriting).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule".
**Do:**
1. The job log ends `### suite status=0`; its provenance commit equals the
   staged `COMMIT`. A launch without its done marker is a defect: find the
   cause, fix it, resubmit as V1j did, and end the session. `rc=139` on the
   multi-node `lap_*16`/`ct_*16` launches is the exit segfault of README Known
   Issues ("Multi-node HIP runs of `scaling_breakdown` segfault at exit"),
   present in the baseline job too, not a failed launch.
2. The baseline has `rep_exact_np01.log`, `rep_exact_np04.log` and `JOBID`.
3. Compare:
   ```bash
   P=<opt_profile dir>/opt_profile.py
   B=/p/lustre5/stewartj/Canopy/opt_baseline/runs
   python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv \
       --metric 'rep_exact_*:maintain:builder_build' \
       --metric 'rep_exact_*:maintain:comm_plan_build' \
       --metric 'rep_exact_*:maintain:repartition'
   ```
4. `repartition` holds the particle migration and ParMETIS, so it is
   communication-heavy: if O3's improvement is in $(-10, 10)$ %, submit a second
   suite run from the same stage to `$D/runs_${SHA}_r2`, log its job, and end
   the session; the next V1 session judges O3 on the mean improvement of the two
   runs. O1 and O2 are host or device compute and take one run.
5. `drv_call_wall`: list every row of `compare_$SHA.csv` with key
   `drv_call_wall` and improvement at or below $-5$ %. For each, state in the
   log whether the regressed config and state run code a kept optimization
   changed; such a regression rejects that optimization.
6. Per optimization:
   An optimization is kept on **any** improvement of its target metric
   (> 0 %), as `scripts/tuolumne/opt_profile/README.md`, "The acceptance
   rule", states; the 5 % `drv_call_wall` regression rule of step 5 is
   unchanged. `opt_profile.py compare` (threshold default 0) marks it so. The
   `compare` output of the V1 session that ran before this rule (5 %
   threshold) is re-read with it. O3 is judged on the mean of its two runs.
   - **KEEP** (> 0 %, no attributable regression). The measured sentence
     below is: the metric, base and new seconds, improvement, and the flux job
     ID(s).
     - O1: delete "Replace the second tree build of a maintenance call with
       `rebin`", and rewrite "Build the rebin mirrors only when `rebin` needs
       them" to the residual: the first build of `Solver::_full_setup` builds
       mirrors that no `rebin` reads under `ExactTopology`, once per
       `setup()`, `rebuild()` or escape; not measured.
     - O2: rewrite "Rebuild the communication plan incrementally, or into flat
       arrays" to what remains: flat index arrays in place of the key-hashed
       lists and a device-side build, both deferred because their main
       consumer, `DownwardSweep::build_interaction_list_device`, is rewritten
       by opt-ilist-build; an incremental plan, rejected because every
       `Rebalance` repartitions and `ParMETIS_V3_AdaptiveRepart` can move cell
       ownership anywhere in the tree. Its figures and the claim that the
       finalizer sorts every list describe the code before O2: replace them
       with one sentence saying the indexed finalizers group presorted and
       fill in parallel, plus the measured sentence.
     - O3: rewrite "Partition cost on small trees" to the serial-METIS
       candidate alone (one rank partitions serially below a size threshold;
       the vertex list is already replicated), noting that it changes the
       partition and with it the committed np 2 references of
       `LaplaceSolve.bitForBitArtifacts`; drop the sorted-key-lookup candidate
       and the `unordered_map` description; add one sentence saying the graph
       uses a sorted-key lookup, plus the measured sentence. O3's code is
       reverted at `HEAD` (`8cc17df`, made under the 5 % threshold): restore
       it with `git revert 8cc17df`, commit prefixed `[O3]`.
   - **REJECT** (≤ 0 %, or an attributable regression): `git revert` its
     code commits, newest first, one revert commit each — O1: `7122ffc`, `f316097`; O2: `66edec0`; O3: `56b53aa`.
     Never `[O0]`, `[O3-timers]` (`b378eb4`), or the `[O<k>]` commits that
     touch only `tasks/` or `scripts/`. Append to its README entry the
     measured sentence.
7. If anything was reverted or restored: rebuild the eight O0 stems' targets and run the
   gate with tag `v`, all eight stems.
8. Commit the README edits as `[V1] ...`. Record every metric line, the
   `drv_call_wall` rows, the `partition_graph`/`partition_parmetis` medians
   from the new run, and the `[Canopy diag] rekey fallback` count if O1 ran, in
   the log.
**Exit criterion:** `compare` was run with exactly the three metrics above
against `opt_baseline/runs` and its output is in the log; for each of O1, O2,
O3 the log states KEEP or REJECT with the number, and `git log` and
`README.md` agree with it (kept O1: commits present, its entry absent, the rebin-mirrors
entry rewritten to the residual; kept O2 or O3: commits present, entry holds
only the out-of-scope candidates of step 6 and the measured sentence;
rejected: revert commits present, entry ends with the measured sentence and
job ID); no
kept optimization has an attributable `drv_call_wall` regression of 5 % or
more; if step 7 ran, gate `v` passes every entry that passed in O0.

**Met.** Both suite runs (`f3qAcudUXfZ9`, `f3qAsWEVeaeK`, stage
`stage_b7a915f`) end `### suite status=0` with provenance commit equal to
`stage_b7a915f/COMMIT`; only the four 16-rank launches exit `rc=139` (Known
Issues). `compare` with exactly the three metrics against `opt_baseline/runs`
(threshold 0 %): `builder_build` +96.3 % / +96.1 %, `comm_plan_build` +8.2 % /
+8.7 %, `repartition` +5.0 % / +2.2 % (mean +3.6 %); output in the log. O1
KEEP: `f316097`, `7122ffc` present, its README entry deleted, rebin-mirrors
entry rewritten to the residual. O2 REJECT on its attributable
`rep_exact_np04 maintain` `drv_call_wall` regression (−10.2 % / −11.5 %, from
`commplan_finalize_p2p`): reverted `ee647b8`, entry ends with the measured
sentence and job ID. O3 KEEP: `56b53aa` present (revert `8cc17df` undone by
`ecf6a35`), entry holds the serial-METIS candidate, the sorted-lookup sentence
and the measured sentence. The other `drv_call_wall` rows at or below −5 %
(`lap_w16` warmA, `lap_np01` warmB, `lap_np04` cold, each in one run only) are
solves that run no changed code. The 16-target rebuild (`v1_make.log`,
`BUILD_RC=0`) has no warning naming the three changed headers. Gate `v`
`f3qBJZHwmsKd` at `e1353c8`: SERIAL 48/48, HIP 32/32, both `rc=0`.
`git diff 5c0363b -- README.md` touches only the four entries plus the
`:425` pointer from the earlier commit `5902fb6`.

## Known risks

**R1 — O1's fallback fires.** Presents as `[Canopy diag] rekey fallback`
lines and, there, a `builder_build` larger than before (rebin plus build). The
$10^{-10}$ bounding-box pad should keep every run, tests and suite, at none.
If one shows fallbacks, a particle sits on a root-cube face or reaches a
missing child despite the pad: print the stray's coordinates against
$c \pm h$ before changing anything.

**R2 — O1's conservation check throws.** Means `repartition` or
`redistribute` lost or duplicated a particle, a defect that the second build
would have hidden by building a tree from the wrong particle set. Distinguish
from R1: R1 conserves the total (`after + strays == before`). Do not relax the
check; find the migration defect (`TreePartitioner.testCoalescedMigrateIntegrity*`
is the nearest test).

**R3 — O2 changes a list's order.** Presents as `testIndexedMatchesLegacy*`
failing at "m2l list of" or "p2p list of", or as tagged lines differing.
Most likely cause: `_key_rank` not a strict order (ties by key not broken by
index), or a list holding one source key twice through duplicate cells.
Print the offending list from both builds before changing the grouping.

**R4 — O2's parallel fill races.** Only possible with more than one OpenMP
thread, which ctest never uses; presents as step 6 failing intermittently, or
as a suite-run crash in `commplan_finalize_*`. The duplicate-key throw in the
serial pass is what rules out two iterations writing one list.

**R5 — O3's improvement is small.** `repartition` at np 1 is mostly migration
and ownership refresh (the graph is not built there), and at np 4 ParMETIS and
the migration dominate. The `partition_graph` and `partition_parmetis` keys in
the suite run show the split; a small improvement with a small
`partition_graph` is the expected outcome, not a defect. The second-run rule
(V1 step 4) covers noise.

**R6 — Run-to-run noise on the metrics.** `comm_plan_build` is host compute
on one rank's lists and steady to a few percent; `builder_build` after O1 is
small, so its relative noise is larger, but its expected improvement (one
device pass and one `MPI_Allreduce` against a per-level build with host
assembly) is far above 5 %.

**R7 — Merge conflicts with siblings.** opt-admissible-maintain in
`Canopy_Solver.hpp`, opt-solve-modes in `Canopy_CommunicationPlan.hpp`. The
edits are in different functions (see Approach); a conflict in a flow comment
is resolved by keeping both changes.

**R8 — The baseline is incomplete when V1 starts.** V1 step 2 stops the
session; it resumes once `opt_baseline/runs` has the replay logs and `JOBID`.
