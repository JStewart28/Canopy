# Optimizations round 1: interaction-list build and admissible-topology maintenance

**Status:** IN PROGRESS

## Problem

`Optimizations.md` lists seven performance refinements left by the
opt-ilist-build and opt-admissible-maintain designs. None is a correctness
issue. This design implements six of them as separately revertable
optimizations, judges each against a new profiling baseline taken at the
start of the work, and settles `Optimizations.md` by the verdicts. The
seventh ("Drop the unused device View on the hash-map branch") is subsumed
by O6, below.

| ID | Optimization | Target metric (`opt_profile.py` form) |
|---|---|---|
| O1 | Cache `sort_particles_by_leaf`'s sorted cell-key table while the cell keys are unchanged | `rep_adm_*:maintain:sort_by_leaf` |
| O2 | One occupancy vector and one device View per solve, shared by `DownwardSweep` and `P2P` | `rep_adm_*:solve:solve_cell_occupancy` |
| O3 | Read `compact_m2l_lists`'s per-depth boundaries with one copy per position View | `rep_adm_*:solve:dn_compact_m2l` |
| O4 | Fold the `"ilist_s3_remap_slots"` kernel into the compaction scan | `lap_*,ct_*:warmB:ilist_s3_remap_kernels` (with O5) |
| O5 | Fuse the three profiling breakdown reductions into one | `lap_*,ct_*:warmB:ilist_s3_remap_kernels` (with O4) |
| O6 | Stages 1, 2 and 5 of the interaction-list build in `execution_space` | `lap_*,ct_*:warmB:dn_build_ilist` |

End state: every optimization has landed in its own commits, one profiling
suite run (V1) has judged each against the baseline (T1), rejected ones are
reverted, and `Optimizations.md` has a kept optimization's entry deleted and
a rejected one's entry extended with its measured result.

**Out of scope:**
- The other per-call allocations of `sort_particles_by_leaf` (`cell_of`,
  `cell_counts`, `sort_perm`, `sort_running`, `sort_scratch`).
- Stage 4 (the operator table) and the M2L/P2P kernels.
- Changing `M2LPlan::interaction_lists` or any default (`indexed_comm_plan`,
  `dense_key_classify`, `complete_octants`).
- Folding `"ilist_s3_reset_slots"`: every thread of the remap reads the slot
  table, so the table cannot be cleared inside the remap, and no kernel after
  the remap reads it.

## Approach

### Measurement

The suite is `scripts/tuolumne/opt_profile/` (`README.md`, `run_opt_profile.flux`,
`stage_opt_profile.sh`, `opt_profile.py`): twelve launches, run time
14.6–17.5 min (jobs `f3q9okMa8qDZ`, `f3pyUehLtCaK`). The shared baseline
`/p/lustre5/stewartj/Canopy/opt_baseline/` is from `5c0363b`, before three
optimization designs merged, so this design takes its own baseline at
`develop` `436c8d1` plus T1's timer commit, under
`/p/lustre5/stewartj/Canopy/opt_optimizations1/baseline/`. Nothing is written
under `opt_baseline/`.

Three metrics need keys the code does not have, so T1 adds three level-2
timer scopes (`CANOPY_SCOPED_TIMER_DETAILED`, constants in
`src/Canopy_Profiling.hpp` beside their parents) before the baseline runs:

| Key | Constant | Scope |
|---|---|---|
| `solve_cell_occupancy` | `TIMER_SOLVE_CELL_OCCUPANCY` | The `if ( _builder.complete_octants() )` block of `Solver::solve` (`src/Canopy_Solver.hpp:463-470`) |
| `dn_compact_m2l` | `TIMER_DN_COMPACT_M2L` | The `compact_m2l_lists()` call inside the `dn_build_ilist` scope (`src/Canopy_DownwardSweep.hpp:4209-4217`) |
| `ilist_s3_remap_kernels` | `TIMER_ILIST_S3_REMAP_KERNELS` | Inside `ilist_s3_remap` on the dense branch: from the first remap kernel (`"ilist_s3_remap_slots"` at the baseline, `"ilist_s3_remap_pairs"` after O4) through `"ilist_s3_reset_slots"` (`:3008-3067`), ending with `execution_space().fence()`, before the baseline's `pair_op_idx` copy down |

The new drivers print every key in `timer_totals()`
(`examples/06_maintain_replay/maintain_replay.cpp:225-300`), so no driver
change is needed. These scopes make each metric see only its own
optimization, so **one suite run (V1) judges all six**:

- `ilist_s3_remap_kernels` excludes the `pair_op_idx` copy down that O6
  removes from `ilist_s3_remap`.
- `dn_compact_m2l` is nested in `dn_build_ilist`; the scaling configs run
  without `complete_octants` (`FmmConfig::complete_octants = false`,
  `src/Canopy_Solver.hpp:188`), so the compaction returns at once there and
  O3 does not move O6's metric.
- O4 and O5 together change `dn_build_ilist` by microseconds against O6's
  hundreds of milliseconds; V1 records the remap delta beside O6's number.

**Acceptance rule** (`scripts/tuolumne/opt_profile/README.md`): an
optimization is kept on any improvement (> 0 %) of its target metric, and
rejected (its commits reverted with `git revert`) otherwise. No kept
optimization may make `drv_call_wall` of any config and state worse by 5 % or
more unless the regression is outside the code it changed. O4 and O5 share
one metric and are kept or reverted together.

### Build budget

Waiting on builds dominated the previous optimization designs, so builds here
are kept to the minimum that verifies each task. Canopy is header-only: every
test or driver target recompiles the whole library, so each extra target costs
a full compile.

| Task | Targets built | Count |
|---|---|---|
| T1 | `scaling_breakdown scaling_breakdown_ct maintain_replay` | 3 |
| T2 | `Canopy_Test_{DownwardSweep,MultiSolve}_MPI_{SERIAL,HIP}` | 4 |
| T3 | `Canopy_Test_DownwardSweep_MPI_SERIAL` once early (to validate the new test against the host stage 5), then `Canopy_Test_{DownwardSweep,LaplaceSolve}_MPI_{SERIAL,HIP}` | 1 + 4 |
| T4 | none (reading only) | 0 |
| T5 | `Canopy_Test_{DownwardSweep,LaplaceSolve}_MPI_{SERIAL,HIP}` | 4 |
| V1 | the three drivers; after a revert, only the stems of T2, T3 or T5 whose code it reverted | 3 (+4 per affected task) |

Rules (Conventions repeats them as checkable rows):
- One `make -j 32 <targets>` per build, naming all of the task's targets, so
  SERIAL and HIP compile concurrently.
- The small items are grouped so one build verifies several: T2 carries O1–O3,
  T3 carries O4, O5 and the stage-5 half of O6.
- A rebuild after a fix names only the targets the fix affects; the final gate
  of a task runs on binaries built from its last code commit.
- No task builds a target to find out whether a failure predates it. It reads
  `Known_issues.md` and the sweep sections of
  `tasks/opt-ilist-build-progress-log.md` and
  `tasks/opt-admissible-maintain-progress-log.md` (both stems' gates passed
  there), records the failure, and stops for the user if that does not settle
  it.
- No baseline gate run: `LaplaceSolve.bitForBitArtifacts` checks committed
  reference hashes, and the comparison tests below compare two paths in one
  binary.
- The profiling suite runs twice in the whole design: T1 and V1.

### O1 — cache the sorted cell-key table

`TreePartitioner::sort_particles_by_leaf`
(`src/Canopy_TreePartitioner.hpp:1281`) allocates two device Views
(`"sorted_cell_keys"`, `"sorted_cell_idx"`), builds a host vector of
`(cells[i].key, i)`, sorts it, and copies it up (`:1305-1329`) on every call.
On `_auto_maintain_admissible`'s Migrate branch
(`_sort_and_refresh_kept`, `src/Canopy_Solver.hpp:1168-1182`) the cell list
is the one the last call saw.

The two Views become members (`_sorted_cell_keys`, `_sorted_cell_idx`,
labels unchanged), with a host member `_sorted_cell_keys_source`
(`std::vector<MortonKey>`, `cells[i].key` in cell order) recording the cell
keys they were built from. A call rebuilds them only when
`cells.size() != _sorted_cell_keys_source.size()` or some
`cells[i].key != _sorted_cell_keys_source[i]`; otherwise it reuses them. The
comparison is $O(\text{cells})$ and replaces an $O(\text{cells} \log
\text{cells})$ sort, two allocations and two uploads. The key comparison,
not a builder counter, decides validity: `TreeBuilder` writes `_cells` from
`build`, `update`, `refine_leaf`, `balance` and `refine_leaves_occupied`
(`src/Canopy_TreeBuilder.hpp:708`, `:785`, `:836`, `:885-1041`, `:1443`),
and a counter would have to be bumped on every one of them. `rebin` writes
only `global_count`, which the table does not read. A public diagnostic
`int sorted_key_table_builds() const` counts rebuilds, for the test.

On the `ExactTopology` path every `Rebalance` changes the cells, so O1 costs
it one $O(\text{cells})$ comparison per call; V1's `drv_call_wall` check
covers that.

### O2 — one occupancy per solve

On the baseline (`436c8d1`), `Solver::solve` calls
`DownwardSweep::set_cell_occupancy( _builder.cells() )` and
`P2P::set_cell_occupancy( _builder.cells() )`.
Each builds an $O(\text{cells})$ `std::vector<char>`, compares it with its
stored copy, and on a change copies it into a `std::vector<int>`, uploads it
to its own `"cell_occupied"` View and counts empties.

O2 adds, in `src/Canopy_TreeBuilder.hpp` beside `CellInfo` (`:118`), which
both components already include:

```cpp
// Which cells hold particles (global_count > 0). occupied(i) is 1 or 0;
// generation is unique per content across all instances (process-wide
// counter), so a consumer holding (generation) knows the content is unchanged.
template <class MemorySpace>
struct CellOccupancy
{
    Kokkos::View<const int*, MemorySpace> occupied;
    int num_empty = 0;
    std::uint64_t generation = 0;
    // Recompute from cells; uploads and takes a new generation only when
    // the occupancy differs from the stored one. Returns whether it did.
    bool update( const std::vector<CellInfo>& cells );
  private:
    std::vector<char> _host;
    Kokkos::View<int*, MemorySpace> _device;
};
```

`update` writes in place into `_device` when the extent is unchanged and
reallocates (label `"cell_occupied"`) otherwise. `Solver` owns one
`CellOccupancy<memory_space> _occupancy`; `solve` calls
`_occupancy.update( _builder.cells() )` once and hands `_occupancy` to both
components through a new overload
`set_cell_occupancy( const CellOccupancy<memory_space>& occ )`, which
compares `occ.generation` with the stored one (O(1)), checks the extent
against the cell count (the existing `std::invalid_argument`), stores the
handle, the count and the generation, and marks the active lists stale on a
change. The existing `set_cell_occupancy( const std::vector<CellInfo>& )`
overloads stay (the tests call them, `tests/tstDownwardSweep.hpp:1560-1616`,
`tests/tstMultiSolve.hpp:2479-2577`) and forward through a private
`CellOccupancy` member of the component, so their contract ("a call with the
stored occupancy changes nothing") holds. Each component's
`_cell_occupancy_host`, `_d_cell_occupied` and `_num_empty_cells` members are
replaced by the stored `CellOccupancy` fields; `num_empty_cells()` reads the
stored count.

Because the generation is process-wide, a component switched from its own
occupancy to the solver's (or back) always sees a new generation. In-place
update is safe because `solve` hands the updated occupancy to both components
before either kernel runs.

### O3 — one copy per position View

On the baseline, `compact_m2l_lists` (`src/Canopy_DownwardSweep.hpp`) reads its
boundaries with `detail::read_view_entry`, one `deep_copy` of
one `int` each: two reads of the non-shared positions, `max_depth + 2` plus
two of `_m2l_active_sh_row_pos` / `_m2l_active_sh_entry_pos`, and
`max_depth + 2` of `_m2l_active_fb_pos`. O3 gives each of the five position
Views a host mirror member (`create_mirror_view`, allocated with the output
buffers, only when the build count changes) and copies each
whole View down once after its scan, then reads the boundaries from the
mirror. `detail::read_view_entry` is deleted if no caller remains. On a host
backend the mirror is the View and no copy happens.

### O4 — fold the remap's slot kernel into the compaction scan

On the dense branch the compaction scan `"ilist_s3_compact"` (`:2945-2960`)
selects the first-occurrence pairs ($p$ with `table( pair_slot( p ) ) == p`)
and writes their slots to `distinct` in increasing $p$. Then
`"ilist_s3_remap_slots"` overwrites `table( distinct( i ) )` with the column
`i < op_cap ? i : -1`, and `"ilist_s3_remap_pairs"` sets each pair's
`d_pair_op_idx( p )` from the table.

O4: the scan's final pass also writes, for each first-occurrence pair,
`d_pair_op_idx( p ) = update < op_cap ? update : -1`. The remap kernel over
pairs becomes: `s = pair_slot( p )`; if `s < 0`, −1; else `p0 = table( s )`,
and if `p0 != p`, `d_pair_op_idx( p ) = d_pair_op_idx( p0 )`. No thread of
that kernel writes an entry another thread reads (first-occurrence entries
are written only by the scan), and the scan writes only `distinct` and
`d_pair_op_idx`, which it never reads, so the result does not depend on how
many passes `parallel_scan` makes. `effective_op_cap` is computed before
stage 3 (`:2303`). The slot table holds first-occurrence pair indices until
`"ilist_s3_reset_slots"`; the comment at the table member says so.
`"ilist_s3_remap_slots"` is deleted.

### O5 — one breakdown reduction

Under `CANOPY_ENABLE_PROFILING` the dense remap runs three
`"ilist_s3_remap_breakdown"` `parallel_reduce`s over targets, one per reason
(`:3029-3058` after O5). O5 runs one `RangePolicy` `parallel_reduce` over targets
whose value type is a struct of three `long long` (dropped, range guard,
count cap) with `KOKKOS_INLINE_FUNCTION` `operator+=` and a zero default,
passed as the single result argument. It is not a `TeamPolicy` reduction with
combined reducers: that form under-counted on HIP
(`tasks/opt-ilist-build-progress-log.md`, `## T4`). Each target counts each
of its fallback pairs under exactly one reason, as the three loops do.

### O6 — stages 1, 2 and 5 in `execution_space`

After opt-ilist-build B the host parts of `build_interaction_list_device`
are stage 1 (`ilist_s1_collect_entries`, 40 % of the warmB build), stage 5's
CSR assembly (`ilist_s5_csr_build`, 28 %) and the fallback table
(`ilist_s5_fallback_table`, 11 %) (`tasks/opt-ilist-build-progress-log.md`,
`## T6`). O6 moves all three, and stage 2's sort, to the sweep's
`execution_space`. Both stage-3 branches then hand stage 5 device data, so
the hash-map branch uploads its host `pair_op_idx` and the dense branch keeps
it on the device; the `_s3_pair_op_idx` device View is used on every branch
and `Optimizations.md`'s "Drop the unused device View on the hash-map branch"
is resolved with O6.

**Pair order is load-bearing.** Targets are ordered by (depth,
`target_idx`); each target's sources in plan order, which is ascending source
key (`CommunicationPlan::sort_interaction_lists`,
`src/Canopy_CommunicationPlan.hpp:1071-1126`); shared targets are kept on
rank 0 only (the plan emits their pairs there, and stage 1 throws
`std::logic_error` on one reaching another rank). Operator columns are
admitted in first-occurrence pair order and capped in that order, so the CSR,
every `op_idx`, the fallback table and `LaplaceSolve.bitForBitArtifacts`'s
hashes depend on it. O6 reproduces it exactly.

**Stage 5 (T3).** Inputs, all in `memory_space`: the per-target
`entry_target_idx`, `entry_depth`, `entry_shared`, `entry_offset`, and the
per-pair `pair_source` and `pair_op_idx`. Records are already in (depth,
`target_idx`) order, so partitioning into non-shared and shared preserves
that order and the host stage 5's `std::sort` is not needed. The
device stage 5 computes, by scans over targets, each target's row in its CSR
and its first entry, writes `targets` and `offsets`, gathers `sources` and
`op_idx` per target with `TeamThreadRange`, computes
`_m2l_sh_csr_depth_offsets` from the shared rows' depths, and builds the
fallback table: the pairs with `op_idx < 0` whose target depth is in
$[0, \text{max\_depth}]$, targets in entry order and each target's pairs in
order (which is already ascending depth), with per-depth offsets. Only
`_m2l_sh_csr_depth_offsets`, `_m2l_fallback_offsets_host` and
`_m2l_fallback_count_per_active_depth` ($O(\text{max\_depth})$ ints) come to
the host. Output Views are allocated fresh per rebuild, as the host stage 5's
`upload_int` did: `compact_m2l_lists`'s alias check (R2 of
opt-admissible-maintain) relies on that. Stage 1 writes the per-target
inputs and `pair_source` on the device (T5), so the dense branch uploads
none of them, and the hash-map branch uploads only its `pair_op_idx`, after
its remap, in an `ilist_s5_device_upload` scope (`:2751-2758`). Per build
stage 5 on the device removes the eight CSR uploads (8 B/pair) and the
`pair_op_idx` copy down (4 B/pair).

**Stages 1–2 (T5).** Stage 1 reads `M2LPlan::interaction_lists`, a host
`std::unordered_map` of per-target vectors (`src/Canopy_CommunicationPlan.hpp:88-98`).
The indexed plan build (`FmmConfig::indexed_comm_plan`, default `true`,
`src/Canopy_Solver.hpp:161`) emits every M2L pair as `(target, source)`
indices into `cells` into `_m2l_emits` during its traversal
(`src/Canopy_CommunicationPlan.hpp:1322-1338`), on the compute rank only
(rank 0 for a shared target), and keeps the vector until the next build
clears it (`:1395`). O6 exposes it read-only as
`const std::vector<std::pair<int, int>>& m2l_emissions() const`, valid only
after an indexed build (throws `std::logic_error` otherwise). Stage 1 uploads
it (8 B/pair) and orders it on the device by (target depth, `target_idx`,
source key); a plan built without the index arrays is flattened on the host
into the same pair list first, so one device path serves both. Stage 2's
timer then covers the device ordering. The emissions are in the index
space of `_key_to_cell_idx`, hold each `(t, s)` once and only pairs the
sweep keeps (`optimizations1-progress-log.md`, `## T4`); the sort and key
packing are in T5's **Do**.

### Ordering, commits and revert units

T1 → T2 → T3 → T4 → T5 → V1. T2 and T3 do not depend on each other's code and
may run in either order; both depend on T1 only. Commit subjects carry
`[T1-timers]`, `[O1]` … `[O6]`, or `[docs]` (design doc, progress log, job
scripts). No commit mixes two prefixes. A rejected optimization is reverted
by `git revert` of exactly its prefixed commits, newest first. O4 and O5 are
reverted together. O6's commits are `b8b84aa`, `bf76997` and `ae9f413`; each
unit's revert chain applies cleanly alone onto the final T5 tree except O1's,
which conflicts in `tests/tstMultiSolve.hpp` (O2's `sharedOccupancy` test sits
next to `sortKeyTableCache`).

### Conventions

| Convention | Why | Check |
|---|---|---|
| Commit prefixes as in "Ordering"; one optimization per commit; docs and scripts only in `[docs]` commits. | V1 reverts by prefix. | `git log --oneline 436c8d1..HEAD` |
| Baseline timer keys keep their names and scopes; only T1 adds keys, and later tasks add none. A key whose work moves (O6: `ilist_s1_collect_entries`, `ilist_s2_sort_by_depth`, `ilist_s5_*`) keeps a scope around the work that replaces it. | `opt_profile.py compare` reports a metric key missing from either run as `ERROR`. | `git diff <T1 commit> -- src/Canopy_Profiling.hpp` is empty |
| Results are unchanged: the interaction list is bitwise the one before O6 (CSR, per-pair `op_idx`, op table, fallback table); potentials and gradients are `==` on SERIAL. | Every optimization here changes cost only. | `LaplaceSolve.bitForBitArtifacts`; `DownwardSweepCaching.{denseKeyClassify*,csrMatchesPlan}`; T2's tests |
| Builds: one `make -j 32` per build naming exactly the task's targets from the Build budget table; never a bare `make`. | Build time dominates; `CLAUDE.md`. | the `make` lines in the task's log section |
| No build to test whether a failure predates the task. | Build time; the prior sweeps record these stems passing. | the log section |
| Tests through `scripts/tuolumne/run_ctest_optimizations1.flux <tag> '<StemA\|StemB>'`: anchored regexes, SERIAL np 1–6 then HIP np 1–4. | `CLAUDE.md`, Tests; flux refuses HIP np 5–6. | the script's provenance block |
| Kernels are `KOKKOS_LAMBDA` capturing local copies; no `this`, `[=]` or `KOKKOS_CLASS_LAMBDA`; kernels in members that CUDA forbids (private) live in public members or `detail::` free functions. | A captured `this` is a host pointer on the GPU. | `git diff 436c8d1 -- src \| grep -nE 'KOKKOS_CLASS_LAMBDA\|\[=\]\|this->'` empty |
| Functions called in kernels are `KOKKOS_INLINE_FUNCTION`; kernel math uses `Kokkos::` functions. | HIP refuses host functions in device code. | HIP build |
| Every View an interface takes or stores names its memory space; host reads of device output follow a fence or a `deep_copy` to host; each stage timer scope ends with a fence or a host copy. | Timers do not fence (`src/Canopy_Profiling.hpp:545-547`). | by reading each scope's last statement |
| No `View` construction per call outside a capacity check, except O6's CSR and fallback outputs, which are fresh per rebuild as today. Every View is labelled. | No allocation in hot paths; the compaction alias check. | by reading; `grep -n 'View<' ` in the diff |
| Shared writes are single-writer or atomic; O4's remap reads only entries no thread of the same kernel writes. | No unsynchronized write. | by reading |
| Fail loudly: `m2l_emissions()` throws `std::logic_error` on a plan not built indexed; O6 throws `std::logic_error` if the device pair count differs from the sum of the plan's list sizes; the existing `std::logic_error`/`std::invalid_argument` texts of `set_cell_occupancy` and `compact_m2l_lists` stay. | A lenient path gives a plausible wrong field. | by reading |
| No `#ifdef KOKKOS_ENABLE_*`, no `MPI_COMM_WORLD`, no new MPI call in `src/`. | One source per backend; nothing here communicates. | `git diff 436c8d1 -- src \| grep -nE 'KOKKOS_ENABLE_\|MPI_'` empty |
| Profiling-only code stays under `#ifdef CANOPY_ENABLE_PROFILING` and feeds nothing into the solve. | Profiling builds must not change results. | by reading |
| New code is warning-free: the task's build log has no warning naming a changed file other than the HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, ownership and memory space on new members; math in markdown as `$...$`; no clang-format. | `CLAUDE.md`. | `git diff 436c8d1 \| grep -niE 'previously\|used to\|no longer\|the old\|\\\\f\$'` empty |
| `Optimizations.md` is edited only by V1; `README.md` only by T5 (the `indexed_comm_plan` row, `README.md:63`). | Verdicts settle `Optimizations.md`; `CLAUDE.md` keeps README in sync. | `git diff 436c8d1 -- Optimizations.md README.md` |

### Deliberate deviations

- **O1 validates the cache by comparing keys, not by a `TreeBuilder`
  generation counter.** Five `TreeBuilder` functions write the cell list; a
  missed bump would hand the sort a stale table.
- **O2 keeps the `std::vector<CellInfo>` overloads.** They are the tests'
  entry point and forward through the same `CellOccupancy` code.
- **O4 folds one of the two slot kernels.** The reset cannot be folded
  (Out of scope).
- **O6 runs the hash-map branch's stage 5 on the device too,** uploading its
  `pair_op_idx`. One stage-5 implementation serves both branches;
  `DownwardSweepCaching.csrMatchesPlan` checks it independently of either
  classify.
- **O6's stage 1 flattens a non-indexed plan on the host** into the same pair
  list instead of keeping the host stage 1: one device path for both plan
  builds; the non-indexed plan is the reference, not the production path.

## Current state

- `develop` is at `436c8d1`. The work happens in the clone
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-optimizations1`, branch
  `opt/optimizations1` off `develop`, build directory `build-tuolumne/`
  configured by `run_cmake_tuolumne.sh` (RelWithDebInfo, HIP, profiling level
  2). T1 creates all three. Suite output root:
  `/p/lustre5/stewartj/Canopy/opt_optimizations1/` (T1 creates it).
- (T2) `sort_particles_by_leaf` rebuilds its sorted key table
  (`_sorted_cell_keys`, `_sorted_cell_idx`) only when the cell keys differ
  from `_sorted_cell_keys_source`; `sorted_key_table_builds()` counts
  rebuilds.
- (T2) `Solver::solve` updates one `CellOccupancy<memory_space> _occupancy`
  (`src/Canopy_TreeBuilder.hpp`) inside `solve_cell_occupancy` and hands it
  to `DownwardSweep` and `P2P` through `set_cell_occupancy( const
  CellOccupancy& )`; each component stores its public fields in
  `_cell_occupancy`, and the `std::vector<CellInfo>` overloads forward
  through a private `_own_cell_occupancy`.
- (T2) `compact_m2l_lists` runs inside the `dn_compact_m2l` scope and reads
  its boundaries from host mirrors of the five position Views, one copy each;
  `detail::read_view_entry` is deleted.
- (T3) Stage 3's dense branch writes each first occurrence's column in the
  `"ilist_s3_compact"` scan and runs three kernels in `ilist_s3_remap`
  (`"ilist_s3_remap_pairs"`, one `"ilist_s3_remap_breakdown"` reduction under
  profiling, `"ilist_s3_reset_slots"`); `pair_op_idx` stays on the device.
  The hash-map branch fills the mirror `_s3_pair_op_idx_h` and uploads it
  after its remap (T5: the only upload left in that branch).
- (T3) Stage 5 runs in `execution_space` (`:3321-3577`) from the device
  Views `_s3_entry_{target_idx,depth,shared,offset}`, `_s3_pair_source` and
  `_s3_pair_op_idx`, with `_s5_*` scratch; only the per-depth tables come to
  the host.
- (T5) Stages 1 and 2 run in `execution_space` (`:2054-2251`): stage 1
  uploads the plan's pairs (`m2l_emissions()`, or a host flatten of a
  hash-driven plan's lists into `_s1_flat_pairs`) into `_s1_pairs`; stage 2
  ranks the cells by (depth, index) and by key and sorts the packed pair
  keys `_s2_pair_keys` with `Kokkos::sort`; stage 1 then decodes them into
  the `_s3_entry_*` and `_s3_pair_*` Views. The dense branch uploads
  nothing; the hash-map branch copies `entry_key`, `entry_depth`,
  `entry_offset` and `pair_source_key` down to their mirrors first.
- (T5) `CommunicationPlan::m2l_emissions()` returns `_m2l_emits`
  (`src/Canopy_CommunicationPlan.hpp:259`) and throws `std::logic_error`
  unless the private flag `_m2l_emits_valid`, set by `build()` for the build
  it finished, says that build was indexed.
- Gate stems DownwardSweep, MultiSolve and LaplaceSolve passed SERIAL np 1–6
  and HIP np 1–4 at the end of opt-ilist-build and opt-admissible-maintain
  (their `## Sweep` sections). Known pre-existing issues: `Known_issues.md`
  (16-rank scaling launches exit `rc=139` after their done marker; HIP is not
  bit-reproducible run to run, so bitwise checks are SERIAL only).

## Progress log

Session record: [`optimizations1-progress-log.md`](optimizations1-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled; its `**Affects:**` lines index which
entries change a later task's plan.

> Tasks are not reviewed one by one. A task is ready to build on when it is
> marked **DONE**. Once every task is **DONE**, one `review-task` sweep of the
> whole feature reviews them all, and the document's status becomes COMPLETE
> only when that sweep passes.

## Task sequence

Shared definitions:

- **Gate**: from the clone,
  `flux batch scripts/tuolumne/run_ctest_optimizations1.flux <tag> '<StemA|StemB>'`.
  It runs `ctest --output-on-failure -R '^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$'`,
  then, with the HIP environment of `systems/tuolumne/claude.md` §4,
  `ctest --output-on-failure -R '^Canopy_Test_(<stems>)_MPI_HIP_np_[1-4]$'`,
  echoes HEAD, `git status --porcelain -- src tests` and each binary's
  timestamp, and copies each `Testing/Temporary/LastTest.log` to
  `build-tuolumne/ctest-opt1-<tag>-{serial,hip}.<jobid>.LastTest.log`. Job log
  `build-tuolumne/canopy-ctest-opt1.<jobid>.log`. "Gate passes" means both
  `rc` are 0.
- **`D`** = `/p/lustre5/stewartj/Canopy/opt_optimizations1`;
  **`S`** = the clone's `scripts/tuolumne/opt_profile`.

### T1 — Clone, add three timer scopes, run the baseline — **DONE**
**Depends on:** none
**Fill in:** the clone and branch; `src/Canopy_Profiling.hpp` (three
constants, and rows in `ilist_phase_entries()` for the two ilist keys);
`src/Canopy_Solver.hpp` (`solve`); `src/Canopy_DownwardSweep.hpp`
(`execute`'s `dn_build_ilist` scope, the dense remap);
`scripts/tuolumne/run_ctest_optimizations1.flux` (new, the Gate; modelled on
`scripts/tuolumne/run_ctest_ilist_T6.flux` with the stems and tag as
arguments; not run in T1).
**Removes:** nothing
**Reference:** Approach, Measurement; `scripts/tuolumne/opt_profile/README.md`,
"Running it on a branch".
**Do:**
1. `git clone` the repository to the clone path, `git switch -c
   opt/optimizations1 origin/develop`; HEAD is `436c8d1`. Spack environment
   per `systems/tuolumne/claude.md`; configure `build-tuolumne/` with
   `run_cmake_tuolumne.sh`.
2. Add the three scopes of the Measurement table. The
   `ilist_s3_remap_kernels` scope ends with `execution_space().fence()`;
   nothing else changes. Commit `[T1-timers]`. Commit the Gate script
   `[docs]`.
3. `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`.
4. `mkdir -p $D/baseline`; `$S/stage_opt_profile.sh build-tuolumne
   $D/baseline/stage`; `flux batch $S/run_opt_profile.flux $D/baseline/stage
   $D/baseline/runs` with no extra arguments. The run takes 15–18 min; wait
   for it.
5. `cp $D/baseline/stage/COMMIT $D/baseline/COMMIT`; job ID into
   `$D/baseline/JOBID`; `python3 $S/opt_profile.py summary $D/baseline/runs
   --csv $D/baseline/summary.csv`.
6. Record in the log: the job, the baseline medians of the six target
   metrics, and of `ilist_s1_collect_entries`, `ilist_s2_sort_by_depth`,
   `ilist_s5_*` and `ilist_s3_remap` at `lap_*,ct_*` warmB (T4 reads them).
**Exit criterion:** `$D/baseline/runs/` has twelve `<config>.log`; the job
log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.<jobid>.log` ends
`### suite status=0` with provenance commit equal to `$D/baseline/COMMIT`,
the `[T1-timers]` commit, and `stage/DIRTY` empty; `summary.csv` has rows
for `solve_cell_occupancy` and `dn_compact_m2l` in `rep_adm_np01` and
`rep_adm_np04` (state `solve`) and for `ilist_s3_remap_kernels` in every
`lap_*`/`ct_*` config at `warmB`; and, the other direction, no
`solve_cell_occupancy` row in `rep_exact_*` (no complete octants there), which
shows the scope sits inside the `complete_octants()` branch.
**Met.** Suite job `f3qBjg4irqwm` (`run_opt_profile.flux`, no extra
arguments) on the stage of `c760c8b`, whose diff from the `[T1-timers]`
commit `733de98` touches no `src/` or `examples/` file; `stage/DIRTY` empty;
the provenance commit equals `$D/baseline/COMMIT`. The job log ends
`### suite status=0` with twelve done markers (the four 16-rank launches
`rc=139` after theirs, the known exit segfault), and `$D/baseline/runs/` has
twelve `<config>.log`. `summary.csv` has `solve_cell_occupancy` and
`dn_compact_m2l` at `solve` in `rep_adm_np01` and `rep_adm_np04`,
`ilist_s3_remap_kernels` at `warmB` in all eight `lap_*`/`ct_*` configs, and
no `solve_cell_occupancy` row in either `rep_exact_*` config. The driver build
log has no warning other than the HIP `-Wpass-failed` occupancy notes.
Baseline medians: `optimizations1-progress-log.md`, `## T1`.

### T2 — O1, O2, O3: sort-key cache, shared occupancy, one-copy boundaries — **DONE**
**Depends on:** T1
**Fill in:** `src/Canopy_TreePartitioner.hpp` (`sort_particles_by_leaf`,
members, `sorted_key_table_builds()`); `src/Canopy_TreeBuilder.hpp`
(`CellOccupancy`); `src/Canopy_Solver.hpp` (`_occupancy`, `solve`);
`src/Canopy_DownwardSweep.hpp` (`set_cell_occupancy` overloads, occupancy
members, `compact_m2l_lists`, its buffer allocation, `detail::read_view_entry`);
`src/Canopy_P2P.hpp` (`set_cell_occupancy` overloads, occupancy members,
`compact_neighbor_lists` reads of the stored occupancy);
`tests/tstMultiSolve.hpp` (new `MultiSolve.sortKeyTableCache`,
new `MultiSolve.sharedOccupancy`).
**Removes:** the local `sorted_keys_d`/`sorted_cell_idx_d` allocations in
`sort_particles_by_leaf`; the members `_cell_occupancy_host`,
`_d_cell_occupied`, `_num_empty_cells`, `_has_cell_occupancy` of both
`DownwardSweep` and `P2P` (replaced by the stored `CellOccupancy` fields);
`detail::read_view_entry` if `compact_m2l_lists` was its last caller (`git
grep read_view_entry`).
**Reference:** Approach O1, O2, O3.
**Do:**
1. O1, commit `[O1]`. `MultiSolve.sortKeyTableCache` (SERIAL and HIP, every
   rank count): one `TreePartitioner` sorts the same particles twice on an
   unchanged tree, then once after a `TreeBuilder::build` on moved particles
   that changes at least one cell key (assert it did, all-reduced). After each
   call, `particle_leaf_cell_idx()` and `leaf_particle_offsets()` equal those
   of a fresh `TreePartitioner` on the same input (exact), and
   `sorted_key_table_builds()` is 1, 1, then 2.
2. O2, commit `[O2]`. `MultiSolve.sharedOccupancy`: on the complete-octant
   problem of `P2POccupancyCompaction`, two `solve`s with unchanged particles
   leave both components' stored generation equal to the solver's and
   unchanged; a third after an `auto_maintain` on moved particles that
   empties or fills a cell (assert it did, all-reduced) changes it. On SERIAL
   only, potentials and gradients are `==` those of a solver handed the
   occupancy through the `CellInfo` overloads; HIP solves are not
   bit-reproducible run to run (`Known_issues.md`), so on HIP the test asserts
   the generation behaviour and compares no fields.
3. O3, commit `[O3]`. Covered by `DownwardSweepCaching.occupancyCompaction`,
   which compares the compacted run with the full run and a deliberately bad
   occupancy (`tests/tstDownwardSweep.hpp:1430-1640`).
4. `make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL
   Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_MultiSolve_MPI_SERIAL
   Canopy_Test_MultiSolve_MPI_HIP`; Gate with tag `t2` and stems
   `DownwardSweep|MultiSolve`.
**Exit criterion:** Gate `t2` passes (SERIAL 12/12, HIP 8/8), with
`sortKeyTableCache` showing the counter at 1 after the unchanged second call
and 2 after the key change (both directions of O1's validity rule),
`sharedOccupancy` showing an unchanged generation for unchanged occupancy and
a new one after the flip (both backends) with fields `==` on SERIAL, and `occupancyCompaction`'s bad-occupancy check
still failing as designed (`p2_rel > 1e-6`); the build log has no new
warning.
**Met.** Gate job `f3qKuAsRYWzj` (`run_ctest_optimizations1.flux t2
'DownwardSweep|MultiSolve'`) ended `rc_serial=0 rc_hip=0`: SERIAL 12/12, HIP
8/8; provenance HEAD `a47f260` (the last code commit before `9fe78fa`, a
same-line comment rewording), `git status
--porcelain -- src tests` empty, binaries built after their last source
change. `sortKeyTableCache` printed builds `1 1 2` with `keys_changed 1` and
0 mismatches against a fresh partitioner at every rank count on both
backends. `sharedOccupancy` printed generations unchanged across the two
unchanged solves and new after the flip (e.g. np 1 `43 43 46`, np 6
`51 51 54`), `components_on_other 0 0 0` and `flipped 1` at every rank count
on both backends, and `field_mismatch 0 0 0` on SERIAL np 1–6.
`occupancyCompaction`'s bad occupancy gave `p2_rel` from 6.1e-01 to 1.0 on
every rank, so its `> 1e-6` check still fails the bad run as designed. The
build logs have no warning other than the HIP `-Wpass-failed` occupancy
notes. Details: `optimizations1-progress-log.md`, `## T2`.

### T3 — O6 stage 5 on the device; O4 fold the slot kernel; O5 fuse the breakdown — **DONE**
**Depends on:** T1
**Fill in:** `src/Canopy_DownwardSweep.hpp`: stage 3's upload (add
`pair_source`), the hash-map branch (upload `pair_op_idx`), the dense
branch's scan, remap and breakdown, stage 5 (`:3321-3577` after T5), new members for
the device `pair_source` and the per-target `entry_target_idx` and
`entry_shared` Views (labels `"ilist_s3_<name>"`, grown by `grow`);
`tests/tstDownwardSweep.hpp` (new `DownwardSweepCaching.csrMatchesPlan`).
**Removes:** the host `CsrTarget` vectors, `build_csr`, the stage-5
`std::sort`, the eight host CSR vectors and `upload_int`, the host fallback
loops and `fb_targets_h`/`fb_sources_h`; the dense branch's `pair_op_idx`
copy down; the `"ilist_s3_remap_slots"` kernel (O4); the loop of three
`"ilist_s3_remap_breakdown"` reductions and its `fb_counts` array (O5);
`_s3_pair_op_idx_h` and `_s3_entry_target_idx`/`_s3_entry_shared` host
vectors if no reader remains (`git grep`).
**Reference:** Approach O4, O5, O6 (stage 5).
**Do:**
1. Write `csrMatchesPlan` first and commit it `[O6]`: for the Laplace and
   CartesianTaylor bases, on the `CachingFixture` tree, rebuild on the host
   from `comm_plan.m2l_plan().interaction_lists`, the cells and
   `m2l_realized_keys()` the expected non-shared and shared CSRs (targets in
   (depth, index) order, rank-0-only shared targets, sources in plan order,
   `op_idx` the column of the pair's canonical key or −1), the shared depth
   offsets and the per-depth fallback table, and compare them with
   `m2l_interaction_list()` element for element, for both
   `set_dense_key_classify` settings and under the count cap the
   `denseKeyClassify` tests use. Also assert that the comparator rejects a
   copy with two sources of one row swapped. Build only
   `Canopy_Test_DownwardSweep_MPI_SERIAL` and run it at np 1–2 inside an
   allocation against the host stage 5; it must pass before stage 5 changes.
2. Stage 5 on the device per Approach O6, commit `[O6]`.
3. O4, commit `[O4]`; O5, commit `[O5]`.
4. `make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL
   Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL
   Canopy_Test_LaplaceSolve_MPI_HIP`; Gate with tag `t3` and stems
   `DownwardSweep|LaplaceSolve`.
**Exit criterion:** step 1's run passed at the host stage 5 (recorded in the
log); Gate `t3` passes, including `csrMatchesPlan` and its swapped-copy
rejection on SERIAL and HIP, `denseKeyClassify{Laplace,CartesianTaylor}`
(which compare the two classify branches' op tables, per-pair keys and
per-reason breakdown counts on HIP, the comparison that failed live in
opt-ilist-build job `f3q8tptvheK9` when a breakdown under-counted),
`LaplaceSolve.m2lFallbackReasonBreakdown` and
`LaplaceSolve.bitForBitArtifacts`; `git grep -n
'"ilist_s3_remap_slots"\|upload_int\|CsrTarget' src/Canopy_DownwardSweep.hpp`
is empty (`src/Canopy_P2P.hpp` has its own `upload_int`, outside this
design); the build log has no new warning.
**Met.** Step 1: job `f3qL23fZDY5V` (`run_ctest_opt1_t3_step1.flux`) ran
`Canopy_Test_DownwardSweep_MPI_SERIAL` np 1–2, built from `b8b84aa` with the
host stage 5, `rc_serial=0`; `csrMatchesPlan` matched for both bases, both
classify branches and both caps, and rejected the swapped copy
(`swapped_diffs=2`) every time. Gate job `f3qL9cNJKHP5`
(`run_ctest_optimizations1.flux t3 'DownwardSweep|LaplaceSolve'`) ended
`rc_serial=0 rc_hip=0`, SERIAL 12/12, HIP 8/8; provenance HEAD `5345b61`
(the last code commit), `git status --porcelain -- src tests` empty, the
four binaries built after it. `csrMatchesPlan` OK on all 21 SERIAL and 10 HIP
rank processes, every swapped copy rejected, with shared targets at np ≥ 2
and fallback pairs under the cap; `denseKeyClassify{Laplace,CartesianTaylor}`
and `LaplaceSolve.m2lFallbackReasonBreakdown` OK on both backends;
`LaplaceSolve.bitForBitArtifacts` OK at SERIAL np 1–2 and skipped elsewhere
as written. The grep over `src/Canopy_DownwardSweep.hpp` is empty. The build
logs have no warning other than the HIP `-Wpass-failed` occupancy notes.
Details: `optimizations1-progress-log.md`, `## T3`.

### T4 — Settle the device stage 1: index spaces, emission order, device sort — **DONE**
**Depends on:** T1
**Fill in:** nothing in `src`; this design's T5 **Do** (through
`design-doc-writer`) and the log.
**Removes:** nothing
**Reference:** Approach O6 (stages 1–2); `src/Canopy_CommunicationPlan.hpp`
(`emit_m2l_pair_indexed` `:1304-1320`, `build_all_interaction_lists_indexed`
`:1372`, `finalize_m2l_plan_indexed` `:1500-1526`, `sort_interaction_lists`
`:1053-1108`, `CommunicationPlan::build` `:1563-1650`);
`src/Canopy_UpwardSweep.hpp:341-344` (`key_to_cell_idx`);
`src/Canopy_DownwardSweep.hpp:2015-2150`; the Kokkos installation of the
spack environment.
**Do:** answer, by reading only (no build, no job), each with file:line or a
number from T1's baseline:
1. Is a plan emission's index the same index `_key_to_cell_idx` gives (both
   from `builder.cells()`)? Can an emitted target be absent from
   `_key_to_cell_idx` (stage 1's `continue` at `:2050`)?
2. Is each `(t, s)` emitted once, and does `_m2l_emits` after `build()` hold
   exactly the pairs of `interaction_lists` (no later step, such as the live
   set, edits the lists or the vector)?
3. Which Kokkos 4 facility (version from `spack find kokkos` in the
   environment) gives the exact order deterministically: a device sort of
   packed 64-bit keys (depth, `target_idx`, source key rank) with
   `Kokkos::sort` or `Kokkos::Experimental::sort_by_key`, or a counting sort
   by target plus a per-team sort of each target's source ranks? Note the
   BinSort fault on MI300A at $4 \cdot 10^8$ (`src/Canopy_TreePartitioner.hpp:1302-1306`)
   and the largest pair count in the suite. No new third-party dependency.
4. Where the source key rank comes from (a per-build device sort of the cell
   keys, or O1's sorted table) and what it costs.
5. Which host copies the hash-map branch then needs (`pair_source_key` and
   the per-target arrays come down for it only).
6. From T1's numbers: stage 1 and stage 2 per config at warmB, and the upload
   the emissions add (8 B/pair) against stage 1's present cost.
Write the answers in the log, then update T5's **Do** with the chosen sort
and ordering through `design-doc-writer`. If an answer makes the device stage
1 impossible or more costly than stage 1 now (question 6), say so in the log
and stop for the user.
**Exit criterion:** the log's `## T4` section answers questions 1–6, each
with a citation or a number, and T5's **Do** names the sort, the key packing
(bits per field and the bound that makes it fit), and the hash-map branch's
downloads; or the log states why the device stage 1 is not viable and the
user has been asked.

**Met.** The log's `## T4` section answers questions 1–6 by reading
alone, with no build and no job. The emissions index the same `cells` as
`_key_to_cell_idx`, and stage 1's `continue` cannot fire. Each `(t, s)` is
emitted once, and `_m2l_emits.size()` equals the sum of the list sizes. No
emitted pair is one the sweep skips: sharedness comes from the same owner
map on both sides. The hash-driven build leaves `_m2l_emits` stale, so
`m2l_emissions()` needs a build-time flag. Sort: `Kokkos::sort` of packed
`uint64_t` keys. In Kokkos 4.7.01 with `KOKKOS_ENABLE_ROCTHRUST` it runs
`thrust::sort` on HIP and `std::sort` on Serial/OpenMP, never BinSort. The
packing puts a 31-bit (depth, index) target rank above a 31-bit source-key
rank; both are bounded by `int` cell indices. The source-key rank comes
from a per-build `sort_by_key` of the cell keys, not from O1's table, which
`DownwardSweep` cannot reach. Cost estimate: stages 1–2 about 200–250 ms
summed over the eight warmB configs, against 522.9 ms now, and lower in
every config.

### T5 — O6 stages 1–2 on the device from the plan's emissions — **DONE**
**Depends on:** T3, T4
**Fill in:** `src/Canopy_CommunicationPlan.hpp` (`m2l_emissions()`);
`src/Canopy_DownwardSweep.hpp` (stages 1–2, stage 3's uploads, the
hash-map branch's host inputs); `tests/tstDownwardSweep.hpp` (new arm of
`csrMatchesPlan`); `README.md:63` (the `indexed_comm_plan` row: the
interaction-list build also reads the plan's emissions directly when it is
on).
**Removes:** `TargetRecord`, `PlanSources`, `records`, the host
`"ilist_s1_fill_pairs"` loop, the host stage-2 `std::sort`, the
`pair_source_key` and `pair_source` uploads of stage 3, and the
`h_dc_for_filter` mirror if no reader remains.
**Reference:** Approach O6 (stages 1–2); T4's answers.
**Do:** (reasoning and citations: `optimizations1-progress-log.md`,
`## T4`)
1. `CommunicationPlan`: a private flag that `build()` sets to whether the
   build it finished was indexed. `const std::vector<std::pair<int, int>>&
   m2l_emissions() const` returns `_m2l_emits` and throws
   `std::logic_error` when the flag is false. The hash-driven build does
   not clear `_m2l_emits`, so testing `indexed_build()` (the current
   setting) is not enough.
2. Stage 1, first `ilist_s1_collect_entries` scope. If
   `comm_plan.indexed_build()`, take `m2l_emissions()`. Otherwise flatten
   `interaction_lists` on the host into a member
   `std::vector<std::pair<int, int>>` (capacity kept across builds). Each
   target comes from `_key_to_cell_idx`, and a missing target throws
   `std::logic_error`. Each source is the list's `int`. There is no rank or
   shared filter. Throw `std::logic_error` if the pair count differs from
   the sum of the lists' sizes. Grow a device View of `P` pairs and upload
   them (8 B/pair).
3. `ilist_s2_sort_by_depth` scope, all in `execution_space` over
   `num_cells = _device_cells.extent( 0 )`:
   - **Target order.** Set `(uint64_t( depth ) << 32) | c` per cell and
     `Kokkos::sort` it. Depth ≤ 21 (64-bit `MortonKey`,
     `src/Canopy_TreeBuilder.hpp:43-51`) and `c` < $2^{31}$. Then scatter
     `tgt_rank( low32( order( r ) ) ) = r`.
   - **Key order.** Run `Kokkos::Experimental::sort_by_key` on keys
     `_device_cells(c).key` with values `c`. Then scatter
     `src_rank( key_idx( r ) ) = r`.
   - **Pair keys.** Pack each pair as
     `(uint64_t( tgt_rank( t ) ) << 31) | src_rank( s )` and `Kokkos::sort`
     the `P` keys. Each rank is in $[0, \text{num\_cells})$ and `num_cells`
     ≤ `INT_MAX`, so each field fits 31 bits and bits 62–63 are 0. The keys
     are distinct, which makes the order total and identical on every
     backend. It is plan order: (depth, `target_idx`), then ascending
     source key.
   - Kokkos 4.7.01 runs `thrust::sort` on HIP (`KOKKOS_ENABLE_ROCTHRUST`)
     and `std::sort` on Serial/OpenMP. Do not use BinSort or a team sort.
     `Kokkos_Sort.hpp` is already included in `src`.
   - End the scope with a fence.
4. Second `ilist_s1_collect_entries` scope:
   - **Decode.** For the key at `p`, `t = low32( order( key >> 31 ) )` and
     `s = key_idx( key & 0x7FFFFFFF )`.
   - **Entries.** A pair is a head when its `key >> 31` differs from the
     previous pair's. A `parallel_scan` of the head flags numbers the
     entries and brings `n_entries` to the host.
   - **Fill.** Grow the `_s3_entry_*` and `_s3_pair_*` Views. Write
     `_s3_entry_{key,depth,target_idx,shared,offset}` in device memory from
     `_device_cells( t )`; `offset( n_entries ) = P`. Write
     `_s3_pair_source( p ) = s` and
     `_s3_pair_source_key( p ) = _device_cells( s ).key`.
   - **Shared check.** A reduction over entries counts shared targets when
     `_rank != 0`. A nonzero count throws `std::logic_error`.
   - End the scope with a fence or the host copy of the count.
   - `P == 0` gives zero entries.
5. Stage 3. The dense branch drops its uploads from
   `ilist_s3_classify_shard`. The hash-map branch opens with an
   `ilist_s3_classify_shard` scope that copies down `entry_key`,
   `entry_depth`, `entry_offset` (`n_entries + 1`) and `pair_source_key`
   into the existing mirrors, plus `entry_target_idx` and `pair_source`
   under `CANOPY_ENABLE_DEBUG` only. The scope comes before `entry_begin`,
   which reads the offsets. Its `ilist_s5_device_upload` keeps only the
   `pair_op_idx` upload. `h_dc_for_filter` moves under
   `CANOPY_ENABLE_DEBUG`, where its only readers are.
6. Add to `csrMatchesPlan` an arm that builds the plan with
   `indexed_comm_plan` off and one with it on, and requires both sweeps'
   `m2l_interaction_list()` to be equal element for element. Commits `[O6]`.
`make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL
Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL
Canopy_Test_LaplaceSolve_MPI_HIP`; Gate with tag `t5` and stems
`DownwardSweep|LaplaceSolve`.
**Exit criterion:** Gate `t5` passes, including `csrMatchesPlan` (with its
swapped-copy rejection and the new indexed-versus-hash-driven arm) on SERIAL
and HIP and `LaplaceSolve.bitForBitArtifacts`; `m2l_emissions()` on a plan
built with `indexed_comm_plan` off throws `std::logic_error` (asserted in
`csrMatchesPlan`); `git grep -n 'TargetRecord\|ilist_s1_fill_pairs' src` is
empty; the build log has no new warning.

**Met.** Gate job `f3qLSajBueY7`
(`run_ctest_optimizations1.flux t5 'DownwardSweep|LaplaceSolve'`) ended
`rc_serial=0 rc_hip=0`, SERIAL 12/12, HIP 8/8; flux COMPLETED, run 3.6 min;
provenance HEAD `ae9f413` (the only code commit), `git status --porcelain --
src tests` empty, the four binaries built 09:29–09:36 after it (09:27).
`csrMatchesPlan` OK on all 21 SERIAL and 10 HIP rank processes. Its existing
arms still match the host reference and reject the swapped copy (168 SERIAL
and 80 HIP `[csr-matches-plan]` lines, none `swapped_diffs=0`). The new arm's
84 SERIAL and 40 HIP `[csr-indexed-vs-hash]` lines (both bases, both
classify settings, every rank process) all read `diffs=0` (the indexed and
hash-driven sweeps equal element for element), `swapped_diffs=1` (the
swapped copy is rejected) and `emissions_throw=1` (`m2l_emissions()` threw
`std::logic_error` on the hash-driven plan), with `emissions` equal to
`list_pairs` on every line (1416–25060 pairs, shared pairs on rank 0 at
np ≥ 2). `LaplaceSolve.bitForBitArtifacts` OK at SERIAL np 1–2 and skipped
elsewhere as written. The `git grep` is empty; `build-T5.log` has only the
HIP `-Wpass-failed` notes on `UpwardSweep::run_m2m_at_depth` and
`DownwardSweep::run_m2l_fallback_at_depth`. Details:
`optimizations1-progress-log.md`, `## T5`.

### V1 — Run the suite, judge O1–O6, settle `Optimizations.md` — **DONE**
**Depends on:** T2, T3, T5
**Fill in:** `Optimizations.md`; `git revert` of rejected optimizations.
**Removes:** per verdict: a kept optimization's `Optimizations.md` entry
(O6 kept also removes "Drop the unused device View on the hash-map branch");
a rejected one's code commits (by `git revert`).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule".
**Do:**
1. `git status --porcelain -- src examples` empty; HEAD is the last commit of
   T2, T3, T5. `make -j 32 scaling_breakdown scaling_breakdown_ct
   maintain_replay`.
2. `SHA=$(git rev-parse --short HEAD)`; `$S/stage_opt_profile.sh
   build-tuolumne $D/stage_$SHA`; `flux batch $S/run_opt_profile.flux
   $D/stage_$SHA $D/runs_$SHA`, no extra arguments; wait (15–18 min). The job
   log ends `### suite status=0` and its provenance commit equals the staged
   `COMMIT`. A launch without its done marker is a defect: find the cause, fix
   it, rerun. `rc=139` on the 16-rank launches after the done marker is the
   known exit segfault.
3. ```bash
   python3 $S/opt_profile.py compare $D/baseline/runs $D/runs_$SHA \
       --csv $D/compare_$SHA.csv \
       --metric 'rep_adm_*:maintain:sort_by_leaf' \
       --metric 'rep_adm_*:solve:solve_cell_occupancy' \
       --metric 'rep_adm_*:solve:dn_compact_m2l' \
       --metric 'lap_*,ct_*:warmB:ilist_s3_remap_kernels' \
       --metric 'lap_*,ct_*:warmB:dn_build_ilist'
   ```
4. List every `drv_call_wall` row of the CSV at or below −5 %. For each, state
   whether the config and state run code a kept optimization changed (O1 runs
   in every `sort_by_leaf`, including `rep_exact_*` maintain); such a
   regression rejects that optimization.
5. Per optimization (O4 and O5 together): **KEEP** (> 0 %, no attributable
   regression) deletes its `Optimizations.md` entry; **REJECT** reverts its
   prefixed commits newest first, one revert commit each, and appends to its
   entry one sentence with the metric, base and new seconds, the improvement
   and the job ID. O6 KEEP also deletes "Drop the unused device View on the
   hash-map branch"; O6 REJECT leaves that entry as it is.
6. If anything was reverted: rebuild only the stems of the tasks whose code
   it reverted (T2: `DownwardSweep|MultiSolve`; T3 or T5:
   `DownwardSweep|LaplaceSolve`), both backends, one `make`, and run the Gate
   with tag `v1` on those stems.
7. Commit `Optimizations.md` as `[docs]`. Record the compare output, the
   `drv_call_wall` rows, O6's per-stage table (`ilist_s1_*`, `ilist_s2_*`,
   `ilist_s3_*`, `ilist_s5_*`, base and new) and the remap delta inside O6's
   metric.
**Exit criterion:** `compare` ran with exactly the five metrics against
`$D/baseline/runs`, with no `ERROR`, and its output is in the log; each of
O1, O2, O3, O4+O5, O6 has KEEP or REJECT with its number, and `git log` and
`Optimizations.md` agree (kept: commits present and entry absent; rejected:
revert commits present and entry ending with the measured sentence and job
ID); no kept optimization has an attributable `drv_call_wall` regression of
5 % or more; if step 6 ran, Gate `v1` passes.

**Met.** Suite job `f3qLZq5fkxWT` on HEAD `0b6d8a3` (staged
`$D/stage_0b6d8a3`, `DIRTY` empty, provenance commit equal to `COMMIT`):
`### suite status=0`, twelve done markers, the four 16-rank launches
`rc=139` after their marker. `compare` against `$D/baseline/runs` with
exactly the five metrics, no `ERROR`, all KEEP: O1 `sort_by_leaf` +15.9 %
(4.159e-03 → 3.498e-03 s), O2 `solve_cell_occupancy` +40.7 % (3.344e-04 →
1.983e-04 s), O3 `dn_compact_m2l` +7.2 % (1.505e-02 → 1.396e-02 s), O4+O5
`ilist_s3_remap_kernels` +41.5 % (1.054e-02 → 6.163e-03 s), O6
`dn_build_ilist` +55.5 % (1.271 → 0.565 s). Eleven `drv_call_wall` rows are
at or below −5 % (`setup`, `maintain`, `warmA` of the 16-rank scaling configs
and `rep_exact_np01` `maintain`); each is carried by keys whose code no
optimization changed (`commplan_finalize_m2l`, `repartition`, `l2l_comm`,
`m2l_allreduce`, `dn_post_m2l`), and the one kept-code key in them,
`sort_by_leaf` (O1, R2), adds at most 0.15 % of its row's `drv_call_wall`. No
revert, so step 6 did not run. `Optimizations.md` has none of the six units'
entries nor "Drop the unused device View on the hash-map branch", and holds
the opportunities T2, T3, T5 and V1 deferred. Details:
`optimizations1-progress-log.md`, `## V1`.

## Known risks

**R1 — O3's metric is dominated by no-op calls.** `compact_m2l_lists`
recomputes only when the build count or the occupancy changes, and
`maintain_replay` reports the median over evaluations, so
`dn_compact_m2l` may be a few microseconds in both runs. Presents as a
change of a microsecond or less in either direction. Distinguish by the
per-call values in `rep_adm_np0*.log` (`CANOPY_TIMER` lines): if the calls
that recompact improved and the median did not move, say so in the log; the
rule still decides on the median.

**R2 — O1 slows the `ExactTopology` path.** Every `Rebalance` changes the
cells, so the cache always misses there and adds an $O(\text{cells})$
comparison. Presents as `rep_exact_*:maintain:sort_by_leaf` worse in V1's
CSV. Under 5 % of `drv_call_wall` it does not reject O1; record it.

**R3 — device ordering differs from plan order.** A device sort that is not
a total order on (depth, `target_idx`, source key), or a source key rank that
ties, presents as `csrMatchesPlan` or `bitForBitArtifacts` failing with the
same pair set in a different order (row lengths equal, entries permuted).
Distinguish from a lost pair by comparing row lengths first: equal lengths
mean an ordering defect, different lengths a membership one (T4 question 2).

**R4 — the emission upload costs more than stage 1 saves.** Stage 1 adds
8 B/pair up (64 MB at 8 M pairs); if the plan's emission vector or the device
sort dominates, `ilist_s1_collect_entries + ilist_s2_sort_by_depth` grows.
T4 question 6 estimates it before code is written; V1's per-stage table
shows it after.

**R5 — reverting O4+O5 conflicts with O6.** O6's stage-5 commits edit the
remap scope's end (the copy down) next to O4's and O5's hunks. At the final
T5 tree an O4+O5 revert and an O6 revert each apply cleanly alone. A
combination that conflicts is resolved by keeping O4 and O5's kernels and
restoring the copy down, then running step 6 of V1.

**R6 — O2's in-place update races a kernel.** `CellOccupancy::update` writes
`_device` in place while a previous solve's M2L or P2P kernel could still read
it, if `solve` returned without a fence. Presents as a nondeterministic HIP
mismatch in `sharedOccupancy` or `occupancyCompaction`. `update` fences the
execution space before the in-place `deep_copy` (a `deep_copy` from host into
a device View already fences on the default instance; state which in the
code).

**R7 — the suite's noise.** Each metric here is host or device compute, not
communication, so one run decides (`scripts/tuolumne/opt_profile/README.md`
asks for a second run only for comm-dominated metrics within 5 points of the
threshold). If O2's or O3's metric is below 10 µs in both runs, the verdict
is within timer resolution; the log says so beside the number.
