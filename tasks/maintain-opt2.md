# Maintenance round 2: emission-only M2L plan, indexed P2P neighbour lists, cheaper sweep setups

**Status:** COMPLETE

## Problem

Under the default `MaintainPolicy::ExactTopology`, every maintenance call on a
deforming surface is a `Rebalance`: the comparison build changes some cell
keys, so `_finish_topology_change` (`src/Canopy_Solver.hpp:1047-1083`)
repartitions, rebuilds the communication plan in full and reruns the three
sweep setups. In Beatnik's HIP runs this maintenance (`ff_maintain`) is
38.5–49.6 % of the time step (icosphere levels 4–5, np 1 and 4;
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling.md`, "### O11").

The replay configs of the optimization profiling suite measure the same call
on the 483,074-particle deforming sheet. At `opt/optimizations1` `0b6d8a3`
(job `f3qLZq5fkxWT`, `/p/lustre5/stewartj/Canopy/opt_optimizations1/runs_0b6d8a3`,
`opt_profile.py summary`, `maintain` state, median of the slowest rank):

| Key | `rep_exact_np01` (ms) | share | `rep_exact_np04` (ms) | share |
|---|---|---|---|---|
| `drv_call_wall` | 708.4 | 100 % | 283.5 | 100 % |
| `comm_plan_build` | 537.4 | 75.9 % | 197.8 | 69.8 % |
| — `commplan_finalize_m2l` | 338.7 | 47.8 % | 141.2 | 49.8 % |
| — `commplan_finalize_p2p` | 100.7 | 14.2 % | 23.2 | 8.2 % |
| — `commplan_dtt_traversal` | 98.4 | 13.9 % | 32.0 | 11.3 % |
| `maint_sweep_setup` | 129.5 | 18.3 % | 39.4 | 13.9 % |
| `maint_compare_build` | 22.3 | 3.1 % | 15.8 | 5.6 % |
| `repartition` | 12.6 | 1.8 % | 26.9 | 9.5 % |
| `builder_build` (the `rebin` re-key) | 0.5 | 0.1 % | 0.8 | 0.3 % |

The second tree build of a maintenance call is already a `TreeBuilder::rebin`
(`builder_build`, opt-exact-maintain O1). The comparison build
(`maint_compare_build`) is a full `TreeBuilder::build` and is the only source
of the new cell keys. A presorted, parallel finalize of the indexed plan was
tried (opt-exact-maintain O2) and reverted: `commplan_finalize_p2p` at np 4 rose
from 23.1 to 100.0 ms and that call's `drv_call_wall` by 10.2 %.

This design removes three costs, each a separately revertable optimization
judged by the suite:

| ID | Optimization | Target metric (`opt_profile.py` form) |
|---|---|---|
| O1 | The indexed plan built for a `Solver` stops materializing the per-target M2L interaction lists: nothing in the solve reads them | `rep_exact_*:maintain:commplan_finalize_m2l` |
| O2 | `P2P::setup` builds its device neighbour lists from the indexed plan's per-target index lists instead of two hash lookups per near-field pair | `rep_exact_*:maintain:maint_p2p_setup` |
| O3 | The remaining host work of `UpwardSweep::setup` and `DownwardSweep::setup` on the `Rebalance` path, chosen from T1's split | `rep_exact_*:maintain:maint_up_setup+maint_dn_setup` |

O1 is designed in full. O2 and O3 each have an entry condition that T1's
measurement decides; a task whose condition fails is marked **NOT TAKEN** with
the numbers.

End state: each taken optimization has landed in its own commits; one suite run
(V1) has judged each against this design's own baseline (T1); rejected ones are
reverted; Canopy's `README.md` Future Optimizations and Canopy's
`Optimizations.md` are settled by the verdicts; and
`tasks/handover_maintain-opt2.md` states the Beatnik `Optimizations.md` and
progress-log changes the verdicts call for, for a session working in Beatnik
to apply. This design writes nothing in the Beatnik repository.

**Out of scope:**
- **Multi-node maintenance growth** (`repartition` rising at np 64, cold
  communication setup at 16–64 ranks). The sibling design
  `tasks/multinode-comm-scaling.md` owns it.
- **The comparison build** (3.1 % / 5.6 % of the call). It produces the new
  cell keys that decide the action; avoiding it is a policy change, and
  `MaintainPolicy::AdmissibleTopology` (off by default) already is one.
- **The dual-tree traversal** (`commplan_dtt_traversal`, 13.9 % / 11.3 %) and an
  incremental plan. README "Rebuild the communication plan incrementally, or
  into flat arrays" records why an incremental plan is rejected: every
  `Rebalance` repartitions, and `ParMETIS_V3_AdaptiveRepart` can move cell
  ownership anywhere in the tree.
- **The P2P finalizer's map** (`P2PPlan::neighbor_lists`). Beatnik reads it
  (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp:1492`, `p2pPairCountLocal`), as do
  `tests/tstMultiSolve.hpp:2530` and `maintain_replay.cpp:686`, so it stays
  filled; O2 adds an index form beside it.
- **The `Migrate` path's setups.** `_finish_topology_stable`
  (`Solver.hpp:1092-1098`) already refreshes only particle-dependent state
  through `_sort_and_setup_kept` (opt-admissible-maintain O1).
- **The hash-driven plan build** (`set_indexed_build(false)`). It stays the
  reference that the indexed plan is compared against, and keeps materializing
  its lists.

## Approach

### Measurement

The instrument is the optimization profiling suite,
`scripts/tuolumne/opt_profile/` (`README.md`, `run_opt_profile.flux`,
`stage_opt_profile.sh`, `opt_profile.py`): twelve launches, 14.6–17.5 min of run
time (jobs `f3q9okMa8qDZ`, `f3pyUehLtCaK`), so each suite run is waited on
inside its task. The shared baseline `/p/lustre5/stewartj/Canopy/opt_baseline/`
is from `5c0363b`, several optimization designs ago, so T1 takes this design's
own baseline at the branch point from `develop` plus T1's timer commit, under
`/p/lustre5/stewartj/Canopy/opt_maintain-opt2/baseline/`. Nothing is written
under `opt_baseline/`.

T1 adds level-2 timer scopes (`CANOPY_SCOPED_TIMER_DETAILED`, constants in
`src/Canopy_Profiling.hpp` beside their parents) so each metric sees only its
own optimization:

| Key | Constant | Scope |
|---|---|---|
| `commplan_m2l_group` | `TIMER_COMMPLAN_M2L_GROUP` | In `finalize_m2l_plan_indexed` (`src/Canopy_CommunicationPlan.hpp:1517-1544`): the `impl::for_each_target_group` call and its map fill |
| `commplan_m2l_sort` | `TIMER_COMMPLAN_M2L_SORT` | The `sort_interaction_lists()` call in that function |
| `commplan_m2l_xfer` | `TIMER_COMMPLAN_M2L_XFER` | The two `sort_unique` calls and the `receives`/`sends` copies |
| `commplan_p2p_lists` | `TIMER_COMMPLAN_P2P_LISTS` | In `finalize_p2p_plan_indexed`: the grouping, map fill and per-list sort |
| `commplan_p2p_xfer` | `TIMER_COMMPLAN_P2P_XFER` | The ghost and send `sort_unique` calls and copies |
| `maint_up_setup` | `TIMER_MAINT_UP_SETUP` | In `_finish_topology_change` (`Solver.hpp:1072-1081`), inside the `maint_sweep_setup` scope: `_upward.setup` and `_push_root_half_width()` |
| `maint_dn_setup` | `TIMER_MAINT_DN_SETUP` | Same scope: `_downward.setup` |
| `maint_p2p_setup` | `TIMER_MAINT_P2P_SETUP` | Same scope: `_p2p.setup` |
| `p2p_setup_nbr_lists` | `TIMER_P2P_SETUP_NBR_LISTS` | In `P2P::setup` (`src/Canopy_P2P.hpp`): the `build_neighbor_lists_device` call |

The `maint_*_setup` scopes sit in `_finish_topology_change` only, so they count
`Rebalance` setups and not `_full_setup`'s. `p2p_setup_nbr_lists` sits in
`P2P::setup` and so counts every setup. `maintain_replay` prints every key of
`timer_totals()` (`examples/06_maintain_replay/maintain_replay.cpp:225-300`),
so no driver change is needed for them to reach the suite.

**Acceptance rule** (`scripts/tuolumne/opt_profile/README.md`): an
optimization is kept on any improvement (> 0 %) of its target metric, and
rejected (its commits reverted with `git revert`) otherwise. No kept
optimization may make `drv_call_wall` of any config and state worse by 5 % or
more unless the regression is outside the code it changed. The finalizer keys
varied 8–18 % between runs of unchanged code (`tasks/optimizations1-progress-log.md`,
`## V1`), so a metric whose improvement is within ±10 % takes a second suite
run before its verdict is final.

### O1 — no materialized M2L lists in the `Solver`'s plan

On the indexed build (the default, `FmmConfig::indexed_comm_plan = true`,
`Solver.hpp:161`, applied at `:390`), the traversal records every M2L pair as a
`(target, source)` cell-index pair in `_m2l_emits` (`CommunicationPlan.hpp:1332`).
`finalize_m2l_plan_indexed` then groups the pairs by target, pushes each group
into `M2LPlan::interaction_lists`, an
`std::unordered_map<MortonKey, std::vector<std::pair<MortonKey, int>>>`
(`:88-106`), and sorts every list by source key (`sort_interaction_lists`,
`:1071-1130`). That is 47.8 % / 49.8 % of the maintenance call.

The only consumer in the solve is `DownwardSweep::build_interaction_list_device`
(`src/Canopy_DownwardSweep.hpp:2022`). On an indexed plan it uploads
`comm_plan.m2l_emissions()` as they are (`:2081-2084`) and orders the pairs on
the device by (target depth, target index, source key) in stage 2; it reads
the lists only to sum their sizes (`:2070-2071`) for a consistency check
against the emission count (`:2100-2103`). The lists' order and content
reach nothing else in a solve.

So O1 adds a storage choice to the plan:

```cpp
// Whether build() materializes the per-target M2L interaction lists.
// EmissionsOnly keeps only m2l_emissions(); valid with the indexed build only.
enum class M2LListStorage { Materialized, EmissionsOnly };
void set_m2l_list_storage( M2LListStorage s );
```

- The default is `Materialized`, so a standalone plan (every test fixture)
  behaves as now. `Solver`'s constructor sets `EmissionsOnly` when
  `cfg.indexed_comm_plan` is on (beside `set_indexed_build`, `Solver.hpp:390`),
  and `Materialized` otherwise. No `FmmConfig` field: the revert unit is the
  commit, as in the previous optimization designs.
- Under `EmissionsOnly`, `finalize_m2l_plan_indexed` skips the grouping, the map
  fill and `sort_interaction_lists`; it still sort-uniques the receive and send
  buffers and fills `M2LPlan::receives` and `M2LPlan::sends`.
- **The lists move out of `M2LPlan`** into a private member `_m2l_lists`, read
  through `const auto& m2l_interaction_lists() const`, which throws
  `std::logic_error` when the last `build()` used `EmissionsOnly`. An empty map
  that silently reads as "no interactions" is the failure this prevents; the
  accessor mirrors `m2l_emissions()` (`:254-266`), which throws the other way.
- `build()` throws `std::logic_error` if `EmissionsOnly` is set on a plan whose
  indexed build is off: the hash-driven traversal fills the lists as it goes
  (`:692`) and has no emissions to keep.
- `DownwardSweep` stage 1 takes `n_list_pairs` from `m2l_emissions().size()`
  on an indexed plan and from the lists on a hash-driven one; the consistency
  check (`:2100-2103`) runs only when the plan has both, which is a
  `Materialized` indexed plan. Canopy `Optimizations.md`'s "Drop the host sum
  of list sizes in stage 1" is then done for the `Solver` path.
- `maintain_replay`'s pair-count report (`maintain_replay.cpp:683-685`) counts
  `m2l_emissions().size()` when the plan is indexed.

Callers of `M2LPlan::interaction_lists`, all moved to
`m2l_interaction_lists()` by T2 (found with
`grep -rn interaction_lists src tests examples`; Beatnik has none):
- `src/Canopy_CommunicationPlan.hpp:692`, `:767`, `:1079-1080`, `:1393`, `:1532`
  (internal; they write the member);
- `src/Canopy_DownwardSweep.hpp:2027`;
- `examples/06_maintain_replay/maintain_replay.cpp:684`;
- `tests/tstCommunicationPlan.hpp:128-129`, `:364`, `:695`, `:823`, `:1067`;
- `tests/tstDownwardSweep.hpp:847`, `:2071`, `:2249`;
- `tests/tstFarFieldContract.hpp:455`; comments at `:51`, `:106`, `:124`, `:437`;
- the comment at `tests/CanopyTest_MonopoleBasis.hpp:753`, and the comments at
  `tests/tstDownwardSweep.hpp:793` and `CommunicationPlan.hpp:257`, `:489`,
  `:682`, `:1011`.

### O2 — P2P neighbour lists from cell indices

`P2P::setup` builds an `std::unordered_map<MortonKey, int>` over every cell
(`P2P.hpp`), then `build_neighbor_lists_device` walks
`P2PPlan::neighbor_lists` and, for every neighbour of every owned leaf, looks
the key up in `_ghost_leaf_key_to_idx` and then in that map: about 4.4M P2P
pairs at np 1 on the replay, two hash lookups each.

The indexed finalizer already holds the same lists as cell indices: its
`for_each_target_group` produces a CSR by target index whose groups the
`finalize_p2p_plan_indexed` callback converts to keys and sorts. O2 keeps that CSR,
with each group sorted by the source's key, as a plan member read through
`p2p_neighbor_csr()` (offsets of length `cells.size() + 1` and source cell
indices; throws `std::logic_error` unless the last build was indexed), and
fills `neighbor_lists` from it in the same pass, unchanged. On an indexed plan
`build_neighbor_lists_device` walks the CSR in ascending target index and
classifies each source through a per-cell array (cell index → ghost-buffer
index, or −1 for a local leaf) built once per setup from `_ghost_leaf_keys`.
On a hash-driven plan it keeps the map walk.

Two facts T3 must establish by reading before it writes code:
- **Target order.** The map walk visits targets in the map's iteration order;
  the CSR walk visits them in ascending cell index. Each target's neighbours
  keep their key order. Whether any P2P output depends on target order (a
  write shared between targets) decides whether the result stays bitwise; the
  equality test of T3 settles it either way.
- **Which targets.** The map walk skips a target key that is not in the cell
  map. T3 states which plan targets that skips, if any, and the
  CSR walk skips the same ones.

No parallel fill of `std::vector`s: the opt-exact-maintain O2 regression came
from a finalize that resized per-target vectors inside a host
`Kokkos::parallel_for` under `OMP_NUM_THREADS=8`.

**Entry condition:** T3 is taken if T1's baseline shows `p2p_setup_nbr_lists`
at 5 % or more of `drv_call_wall` in `rep_exact_np01` or `rep_exact_np04`
`maintain`. Otherwise it is NOT TAKEN.

### O3 — the remaining sweep setup

`UpwardSweep::setup` (`src/Canopy_UpwardSweep.hpp:322-446`) and
`DownwardSweep::setup` (`src/Canopy_DownwardSweep.hpp:1866-2016`) are host
loops over all cells with per-depth `Kokkos::View` allocations and
`deep_copy`s: `UpwardSweep::setup` fills `_device_cells` through a host mirror
and allocates `leaves_at_depth` and internals Views per depth; `DownwardSweep::setup`
mirrors `_device_cells` back to the host and allocates its per-depth Views. On a
`Rebalance` the topology has changed, so their content must be recomputed;
what can be cut is how (host-side hash lookups, per-call allocations, a
device→host round trip of data the host just wrote). T4 chooses from T1's
split and from reading those two functions.

**Entry condition:** T4 is taken if T1's baseline shows
`maint_up_setup + maint_dn_setup` at 5 % or more of `drv_call_wall` in either
`rep_exact` config. Otherwise it is NOT TAKEN.

### Build budget

Waiting on builds is the bottleneck of this work. Canopy is header-only: every
test or driver target recompiles the whole library, so each target costs a
full compile. Builds are kept to the minimum that confirms each task.

| Task | Targets built | Count |
|---|---|---|
| T1 | `scaling_breakdown scaling_breakdown_ct maintain_replay` (timer scopes only; the suite run exercises them) | 3 |
| T2 | `Canopy_Test_{CommunicationPlan,DownwardSweep,FarFieldContract,LaplaceSolve}_MPI_SERIAL`, `Canopy_Test_{DownwardSweep,LaplaceSolve}_MPI_HIP`, `maintain_replay` | 7 |
| T3 | `Canopy_Test_{CommunicationPlan,P2P,LaplaceSolve}_MPI_SERIAL`, `Canopy_Test_{P2P,LaplaceSolve}_MPI_HIP` | 5 |
| T4 | `Canopy_Test_{UpwardSweep,DownwardSweep,LaplaceSolve}_MPI_SERIAL`, `Canopy_Test_{DownwardSweep,LaplaceSolve}_MPI_HIP` | 5 |
| V1 | the three drivers; after a revert, only the stems of the reverted task | 3 (+ that task's) |

Why these: `CommunicationPlan` holds the plan-equality tests; `DownwardSweep`
and `P2P` the component tests of the consumer each task changes;
`FarFieldContract` reads the renamed accessor and must compile;
`LaplaceSolve` drives the `Solver` path (where `EmissionsOnly` is set) and
holds `bitForBitArtifacts`. HIP is built only for stems whose code runs device
work on the changed path; `CommunicationPlan` and `FarFieldContract` exercise
host code that the SERIAL build covers. `MultiSolve` is not built: it runs the
same `Solver` path as `LaplaceSolve` with no bitwise check.

Rules (Conventions repeats them as checkable rows):
- One `make -j 32 <targets>` per build, naming all of the task's targets, so
  SERIAL and HIP compile concurrently.
- A rebuild after a fix names only the targets the fix affects; the final test
  run of a task uses binaries built from its last code commit.
- No task builds a target to find out whether a failure predates it. It reads
  `Known_issues.md` and the `## Sweep` sections of
  `tasks/optimizations1-progress-log.md` and
  `tasks/opt-exact-maintain-progress-log.md`, records the failure, and stops
  for the user if that does not settle it.
- The suite runs twice in the whole design: T1 and V1 (plus V1's second run
  where the ±10 % rule asks for it).
- **A review does not recompile.** A reviewing session runs
  `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`
  in the clone. If it is empty, the review reuses the implementing session's
  binaries and job outputs, named on the task's `**Commits:**` and `**Jobs:**`
  lines, and builds nothing. It rebuilds, naming only the task's targets, only
  when that diff is non-empty.

### Ordering, commits and revert units

T1 → T2 → T3 → T4 → V1. T2, T3 and T4 depend only on T1 and touch different
code (`CommunicationPlan` M2L finalize and `DownwardSweep` stage 1; the P2P
finalize and `P2P::setup`; the upward and downward setups), so they may run in
any order. Commit subjects carry `[T1-timers]`, `[O1]`, `[O2]`, `[O3]` or
`[docs]` (design doc, progress log, job scripts). No commit mixes two prefixes.
A rejected optimization is reverted by `git revert` of exactly its prefixed
commits, newest first. `[T1-timers]` is kept whatever the verdicts.

### Overlapping sibling designs

- `tasks/multinode-comm-scaling.md` (multi-node maintenance and cold
  communication setup) may touch `TreePartitioner` and the communication plan's
  send/receive marks. O1 changes only the M2L finalize's list materialization
  and keeps `receives`/`sends` bit for bit; O2 adds a member and leaves the
  marks alone.
- Any design that rewrites `DownwardSweep::build_interaction_list_device`
  stage 1 conflicts with O1's edit of `:2027-2103`. Rebase onto whichever
  lands first; the rule is that stage 1 never reads the lists on an indexed
  plan.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Commit prefixes as in "Ordering"; one optimization per commit; docs and scripts only in `[docs]` commits. | V1 reverts by prefix. | `git log --oneline origin/develop..HEAD` |
| Only T1 adds timer keys, and no key is renamed or removed. A key whose work an optimization removes keeps its scope (O1's `commplan_m2l_group` and `commplan_m2l_sort` then time nothing measurable). | `opt_profile.py compare` reports a key missing from either run as `ERROR`. | `git diff <T1 commit> -- src/Canopy_Profiling.hpp` is empty |
| Results unchanged: `receives`, `sends`, ghosts and P2P lists equal the hash-driven plan's; the device interaction list equals the `Materialized` plan's; potentials and gradients `==` on SERIAL. | Every optimization here changes cost only. | `CommunicationPlan.testIndexedMatchesLegacy*`, `liveSetIndexedMatchesLegacy`; `LaplaceSolve.bitForBitArtifacts`; each task's new equality test |
| Fail loudly: `m2l_interaction_lists()` throws `std::logic_error` after an `EmissionsOnly` build; `build()` throws `std::logic_error` on `EmissionsOnly` without the indexed build; `p2p_neighbor_csr()` throws `std::logic_error` unless the last build was indexed. | An empty list reads as "no interactions" and gives a plausible wrong field. | by reading; T2's and T3's failure-direction tests |
| A storage choice is an `enum class`, not a `bool`. | Readable call sites; no illegal state. | by reading |
| Builds: one `make -j 32` per build naming exactly the task's targets from the Build budget table; never a bare `make`. | Build time dominates; `CLAUDE.md`, Builds. | the `make` lines in the task's log section |
| **A reviewing session does not recompile when the code is untouched.** It runs `git diff <impl commits>..HEAD -- src tests examples CMakeLists.txt cmake` in the clone; if empty, it reuses the binaries and job outputs on the log's `**Commits:**`/`**Jobs:**` lines and builds nothing; it rebuilds only the task's targets, and only when that diff is non-empty. | Compiles are the bottleneck; an unchanged tree gives the same binaries. | the review's log section quotes the `git diff` command and its (empty) output |
| No build to test whether a failure predates the task. | Build time; prior sweeps record these stems passing. | the log section |
| Tests through `scripts/tuolumne/run_ctest_maintain_opt2.flux <tag> '<StemA\|StemB>' [serial\|both]`: anchored regexes, SERIAL np 1–6, then HIP np 1–4 for the stems the Build budget lists under HIP. | `CLAUDE.md`, Tests; flux refuses HIP np 5–6. | the script's provenance block |
| Host loops stay serial or write disjoint preallocated slots; no `std::vector` resize inside a `Kokkos::parallel_for`. | The opt-exact-maintain O2 regression. | by reading |
| Kernels are `KOKKOS_LAMBDA` capturing local copies; no `this`, `[=]` or `KOKKOS_CLASS_LAMBDA`. Functions called in kernels are `KOKKOS_INLINE_FUNCTION`. | A captured `this` is a host pointer on the GPU. | `git diff origin/develop...HEAD -- src \| grep -nE 'KOKKOS_CLASS_LAMBDA\|\[=\]\|this->'` empty |
| Every View an interface takes or stores names its memory space; a host read of device output follows a fence or a `deep_copy` to host; every new View is labelled; no View is allocated per call outside a capacity check. | Kokkos memory and hot-path rules. | by reading; `grep -n 'View<'` in the diff |
| Collectives: no new MPI call. Every branch that guards an existing collective is decided by replicated or all-reduced data (the cell list is replicated). | A rank-dependent branch around a collective deadlocks. | `git diff origin/develop...HEAD -- src \| grep -n 'MPI_'` empty |
| No `#ifdef KOKKOS_ENABLE_*`, no `MPI_COMM_WORLD` in `src/` changes. | One source per backend; library code takes a communicator. | `git diff origin/develop...HEAD -- src \| grep -nE 'KOKKOS_ENABLE_\|MPI_COMM_WORLD'` empty |
| Profiling-only code stays under `CANOPY_SCOPED_TIMER_DETAILED` and feeds nothing into the solve. | Profiling builds must not change results. | by reading |
| New code is warning-free: the task's build log has no warning naming a changed file other than the HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, ownership and memory space on new members; no clang-format. | `CLAUDE.md`. | `git diff origin/develop...HEAD \| grep -niE 'previously\|used to\|no longer\|the old'` empty |
| `README.md` and Canopy `Optimizations.md` are edited only by V1, except the `README.md` `indexed_comm_plan` row, which T2 updates in the same change. | Verdicts settle them; `CLAUDE.md` keeps README in sync with the API. | `git diff origin/develop...HEAD -- README.md Optimizations.md` |
| Nothing is written in the Beatnik repository (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`) and nothing is built, installed or run in a Beatnik spack environment; Beatnik files are read only. V1 writes the Beatnik changes into `tasks/handover_maintain-opt2.md`. | A session working in Beatnik owns its repository and applies the note. | `git status --porcelain` and `git log -1 --format=%H` in the Beatnik repository are the same before and after the task |

### Deliberate deviations

- **O1 adds no `FmmConfig` knob.** Previous Beatnik-driven tasks put each
  change behind a default-on knob; the Canopy optimization designs use the
  commit as the revert unit, and the plan's storage enum already lets a test
  build both forms.
- **O1 keeps `Materialized` as the plan's default.** Every test fixture builds
  a standalone plan and reads its lists; only the `Solver` opts into
  `EmissionsOnly`.
- **O2 keeps `P2PPlan::neighbor_lists` filled.** Beatnik and two Canopy
  readers use it, so O2 adds the CSR beside it rather than replacing it, and
  `commplan_finalize_p2p` is not O2's target.
- **The `maint_*_setup` timers are placed in the `Solver`, not inside the
  setup functions,** so they count the `Rebalance` setups only.
  `p2p_setup_nbr_lists` sits in `P2P::setup` because that is the only place
  that isolates the neighbour-list build.

## Current state

- The work is on branch `opt/maintain-opt2` of the clone
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2`. Its
  build directory is `build-tuolumne/` (`run_cmake_tuolumne.sh`:
  RelWithDebInfo, HIP, profiling level 2), and the suite output root is
  `/p/lustre5/stewartj/Canopy/opt_maintain-opt2/` (`baseline/`,
  `stage_d4b9ae6/`, `runs_d4b9ae6/`, `compare_d4b9ae6.csv`).
- The nine timer keys of Measurement exist (`[T1-timers]` `0abe343`).
  `commplan_m2l_group` and `commplan_m2l_sort` time only the `Materialized`
  branch, so under the `Solver` they read ≈ 0.
- **O1 is kept** (`6dd04c3`). `CommunicationPlan` has
  `M2LListStorage { Materialized, EmissionsOnly }`, `set_m2l_list_storage`,
  `m2l_list_storage()` and `built_m2l_list_storage()`. The lists live in the
  private `_m2l_lists`, read through `m2l_interaction_lists()`, which throws
  `std::logic_error` after an `EmissionsOnly` build. `build()` throws on
  `EmissionsOnly` without the indexed build. The `Solver` sets
  `EmissionsOnly` whenever `indexed_comm_plan` is on.
  `DownwardSweep::build_interaction_list_device` stage 1 reads
  `m2l_emissions()` on an indexed plan. It reads the lists only on a
  hash-driven plan, or for the consistency check of a `Materialized` indexed
  one.
- **O2 is kept** (`a918351`). The indexed P2P finalizer keeps a key-sorted
  CSR (`P2PNeighborCSR`, `p2p_neighbor_csr()`, `has_p2p_neighbor_csr()`)
  beside the unchanged `P2PPlan::neighbor_lists`. `P2P::setup` walks the CSR
  when the plan has one, and the map otherwise.
- O3 (T4) is NOT TAKEN; the upward and downward setups are unchanged.
- Verdicts, figures and the Beatnik edits are in `## V1` of the log and in
  `tasks/handover_maintain-opt2.md`.

## Progress log

Session record: [`maintain-opt2-progress-log.md`](maintain-opt2-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled; its `**Affects:**` lines index which
entries change a later task's plan.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**A review does not recompile when the code is untouched.** The reviewing
session runs
`git diff <implementing commits>..HEAD -- src tests examples CMakeLists.txt cmake`
in the clone. If it is empty, it reuses the implementing session's binaries
and job outputs, named on the task's `**Commits:**` and `**Jobs:**` lines, and
builds and submits nothing to re-verify them. It rebuilds, naming only the
task's targets, only when that diff is non-empty.

## Task sequence

Shared definitions:

- **Clone**: `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2`.
- **Gate**: from the clone,
  `flux batch scripts/tuolumne/run_ctest_maintain_opt2.flux <tag> '<StemA|StemB>' <serial|both>`.
  It runs `ctest --output-on-failure -R '^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$'`;
  with `both` it then runs, under the HIP environment of
  `systems/tuolumne/claude.md` §4, `ctest --output-on-failure -R '^Canopy_Test_(<hipstems>)_MPI_HIP_np_[1-4]$'`
  for the stems whose HIP binary exists. It echoes HEAD,
  `git status --porcelain -- src tests examples` and each binary's timestamp
  and md5, and copies each `Testing/Temporary/LastTest.log` to
  `build-tuolumne/ctest-mo2-<tag>-{serial,hip}.<jobid>.LastTest.log`. Job log
  `build-tuolumne/canopy-ctest-mo2.<jobid>.log`. "Gate passes" means every `rc`
  is 0. Expected run time under 20 minutes (the optimizations1 gate on three
  stems ran 8.2 min, `tasks/opt-exact-maintain-progress-log.md`, `## O2`), so
  it is waited on in the task.
- **`D`** = `/p/lustre5/stewartj/Canopy/opt_maintain-opt2`;
  **`S`** = the clone's `scripts/tuolumne/opt_profile`.

### T1 — Gate script, split timers, baseline — **DONE**
**Met.** Suite job `f3qwQR98PP7m`
(`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qwQR98PP7m.log`)
ends `### suite status=0` with every launch `done`, and its `commit:` line
`0abe343c48e8233cd73b0d110f3d4baed690d3b1` equals `$D/baseline/stage/COMMIT`,
the `[T1-timers]` commit (`stage/DIRTY` empty). The exit criterion's grep of
`$D/baseline/summary.csv` gives 18 lines, all `median_max_s` > 0. Coverage
(sub-key sum ÷ parent), from `median_max_s` at np01 and from `median_mean_s` at
np04: sweep setups 99.8 % / 99.7 %, M2L finalize 100.0 % / 100.0 %, P2P
finalize 100.0 % / 100.0 %. At np04 the `median_max_s` sums exceed their
parents (sweep 102.2 %) because each key's slowest rank differs; every
per-call `mean_s` sum is 99.9 % (log, `## T1`).
**Depends on:** none
**Fill in:** `build-tuolumne/`; `scripts/tuolumne/run_ctest_maintain_opt2.flux`
(new, from `scripts/tuolumne/run_ctest_optimizations1.flux`: clone path, tag
prefix `mo2`, the third `serial|both` argument);
`src/Canopy_Profiling.hpp` (nine constants of the table in Measurement, beside
their parents `TIMER_COMMPLAN_FINALIZE_M2L` `:141`, `TIMER_COMMPLAN_FINALIZE_P2P`
`:142`, `TIMER_MAINT_SWEEP_SETUP` `:197`); the scopes in
`src/Canopy_CommunicationPlan.hpp`, `src/Canopy_Solver.hpp`, `src/Canopy_P2P.hpp`.
**Removes:** nothing.
**Reference:** `tasks/optimizations1.md` T1 (clone, timer commit, baseline
staging); `scripts/tuolumne/opt_profile/README.md`, "Running it on a branch".
**Do:**
1. In the clone (already on `opt/maintain-opt2`), configure `build-tuolumne/`
   with `run_cmake_tuolumne.sh`.
2. Add the constants and scopes, commit as `[T1-timers]`. Add the gate script
   as `[docs]`.
3. `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`.
4. Stage and run the suite into `$D/baseline/`
   (`stage_opt_profile.sh build-tuolumne $D/baseline/stage`, then
   `flux batch $S/run_opt_profile.flux $D/baseline/stage $D/baseline/runs`),
   wait for it, and write `$D/baseline/JOBID`.
5. `python3 $S/opt_profile.py summary $D/baseline/runs > $D/baseline/summary.csv`.
   Record in the log, for `rep_exact_np01` and `rep_exact_np04` `maintain`:
   every key of the table in Problem and of the table in Measurement, as ms and
   as a share of `drv_call_wall`.
6. Apply the entry conditions of O2 and O3 and record each verdict (taken or
   NOT TAKEN, with the number) in the log. Mark a NOT TAKEN task so in this
   document, through design-doc-writer.
**Exit criterion:** the job log in `/p/lustre5/stewartj/Canopy/opt_logs/` ends
`### suite status=0` and its provenance commit equals `$D/baseline/stage/COMMIT`,
which is the `[T1-timers]` commit; `summary.csv` has a row for each of the nine
new keys in `rep_exact_np01` and `rep_exact_np04` `maintain` with
`median_max_s` > 0 (`grep -E '^rep_exact_np0[14],maintain,(commplan_m2l_|commplan_p2p_|maint_up_setup|maint_dn_setup|maint_p2p_setup|p2p_setup_nbr_lists)' $D/baseline/summary.csv`
gives 18 lines); and `maint_up_setup + maint_dn_setup + maint_p2p_setup` is
within 2 % of `maint_sweep_setup`, and the five finalizer sub-keys within 2 %
of their parents, in both configs, which shows the scopes cover their parents
and nothing else. A scope placed outside its parent fails the last check.

### T2 — O1: the `Solver`'s indexed plan keeps emissions only — **DONE**
**Met.** Gate job `f3qxKKuphx1M` (tag `o1`, `both`; HEAD `6dd04c3`, clean
`src tests examples`) exits `COMPLETED` rc 0 with `rc_serial=0 rc_hip=0`:
SERIAL np 1–6 of `CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve`
24/24 passed, HIP np 1–4 of `DownwardSweep|LaplaceSolve` 8/8 passed.
`emissionsOnlyKeepsTransfers` is `OK` at every SERIAL rank count,
`emissionsOnlyListMatches` at every SERIAL and HIP rank count, and
`LaplaceSolve.bitForBitArtifacts` at SERIAL np 1–2 (it skips elsewhere, as
before). The `.interaction_lists` grep over `src tests examples` is empty.
`maintain_replay` builds (`make-t2.log`, rc 0). Step 5 job `f3qxVVVKCYwH`
(throw removed, uncommitted) fails only at `tstCommunicationPlan.hpp:801`,
the `EXPECT_THROW`, on both ranks; the source was restored and the rebuilt
binary's md5 equals the gate's (log, `## T2`).
**Depends on:** T1
**Fill in:** `src/Canopy_CommunicationPlan.hpp`: `enum class M2LListStorage`,
`set_m2l_list_storage`, the private `_m2l_lists` and `_m2l_list_storage` and
the storage of the last build, `m2l_interaction_lists()`, `M2LPlan` (field
removed), `finalize_m2l_plan_indexed`, `build()` (the `EmissionsOnly` check),
and every internal writer listed in Approach O1;
`src/Canopy_Solver.hpp` (`:390`); `src/Canopy_DownwardSweep.hpp` stage 1
(`:2022-2110`); `examples/06_maintain_replay/maintain_replay.cpp:683-685`; the
tests listed in Approach O1; `README.md:63` (`indexed_comm_plan` row: the
`Solver`'s plan keeps only the emissions); a new test in
`tests/tstCommunicationPlan.hpp` and one in `tests/tstDownwardSweep.hpp`.
**Removes:** the public field `M2LPlan::interaction_lists` and every
`m2l_plan().interaction_lists` expression in `src`, `tests` and `examples`;
the unconditional size-sum loop of stage 1 (`DownwardSweep.hpp:2069-2071`).
**Reference:** `m2l_emissions()` (`CommunicationPlan.hpp:254-266`) for the
throwing-accessor pattern; `tests/tstDownwardSweep.hpp:2232` (a test that
builds a second, hash-driven plan on the same tree) for the comparison setup.
**Do:**
1. Make the plan change and the caller edits; commit `[O1]`.
2. New `CommunicationPlan` test `emissionsOnlyKeepsTransfers`: on the Basic
   fixture build one `Materialized` and one `EmissionsOnly` indexed plan of the
   same tree; assert `m2l_emissions()`, `receives` and `sends` are equal
   element for element, the `Materialized` plan's lists hold exactly the
   emissions grouped by target, and `m2l_interaction_lists()` on the
   `EmissionsOnly` plan throws `std::logic_error`; assert `build()` throws
   `std::logic_error` for `EmissionsOnly` with `set_indexed_build(false)`.
3. New `DownwardSweepCaching` test `emissionsOnlyListMatches`: build the device
   interaction list from a `Materialized` and an `EmissionsOnly` plan of the
   same tree and assert the CSR, every `op_idx` and the fallback table are
   equal, as `csrMatchesPlan` compares them.
4. Build the seven targets of the Build budget; run the gate with tag `o1`,
   `'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve'`, `both`
   (HIP runs `DownwardSweep|LaplaceSolve`).
5. Failure direction, once by hand and not committed: make
   `m2l_interaction_lists()` return the empty member instead of throwing;
   rebuild `Canopy_Test_CommunicationPlan_MPI_SERIAL` only; run
   `emissionsOnlyKeepsTransfers` at np 2 through a one-off batch script and
   record that it fails at the `EXPECT_THROW`. Restore, rebuild that one target.
**Exit criterion:** the gate with tag `o1` passes (SERIAL np 1–6 of the four
stems, HIP np 1–4 of `DownwardSweep` and `LaplaceSolve`), including both new
tests and `LaplaceSolve.bitForBitArtifacts`;
`grep -rn 'm2l_plan()\.interaction_lists\|\.interaction_lists' src tests examples`
is empty; `maintain_replay` builds; and the step 5 run fails at the
`EXPECT_THROW` of `emissionsOnlyKeepsTransfers`, not elsewhere.

### T3 — O2: P2P device neighbour lists from the indexed plan's CSR — **DONE**
**Met.** Gate job `f3qxmeF6GVG3` (tag `o2`, `both`; HEAD `a918351`, clean
`src tests examples`) exits rc 0 with `rc_serial=0 rc_hip=0`: SERIAL np 1–6 of
`CommunicationPlan|P2P|LaplaceSolve` 18/18 passed, HIP np 1–4 of
`P2P|LaplaceSolve` 8/8 passed, no `FAILED` line in either copied ctest log.
`CommunicationPlan.p2pCsrMatchesNeighborLists` is `OK` on every rank at every
SERIAL rank count (21 lines); `P2P.indexedPlanMatchesHashPlan` on every rank at
every SERIAL (21) and HIP (10) rank count; `LaplaceSolve.bitForBitArtifacts`
at SERIAL np 1–2. Step 6 job `f3qxpQYpeNHM` (last source of every CSR group
dropped, uncommitted) fails only in `indexedPlanMatchesHashPlan`, at the
per-particle field comparison `tstP2P.hpp:916` and the mismatch count `:925`
(973 and 1022 particles on the two ranks at np 2); the source was restored and
the rebuilt binary's md5 equals the gate's. The P2P stem compiles because T3
also fixed the pre-existing `tstP2P.hpp:449` constructor drift (log, `## T3`).
**Depends on:** T1 (and its entry-condition verdict: taken)
**Fill in:** `src/Canopy_CommunicationPlan.hpp`: `finalize_p2p_plan_indexed`
(keep the key-sorted CSR), the CSR members and `p2p_neighbor_csr()`;
`src/Canopy_P2P.hpp`: `setup` and `build_neighbor_lists_device` (the indexed
branch and the per-cell ghost-index array); a new test in
`tests/tstCommunicationPlan.hpp` and one in `tests/tstP2P.hpp`.
**Removes:** on an indexed plan, the `key_to_idx` and `_ghost_leaf_key_to_idx`
lookups of `build_neighbor_lists_device`. The map walk stays for the
hash-driven plan; `key_to_idx` stays if `build_exchange_plan` still
needs it, and is deleted otherwise.
**Reference:** `build_neighbor_lists_device` (`P2P.hpp`);
`for_each_target_group` (`CommunicationPlan.hpp`); the reverted
opt-exact-maintain O2 (`66edec0`, reverted by `ee647b8`) for a key-rank sort
of grouped sources and for the parallel-fill structure to avoid.
**Additional information needed:** the two facts of Approach O2 (target order,
skipped targets), established by reading `P2P::execute` and the plan's target
set before coding; record both in the log.
**Do:**
1. Settle the two facts. If any P2P write is shared between targets, the
   CSR walk must visit targets in the map walk's order, or the equality test
   must compare with the tolerance of floating-point reassociation; record
   which, and why.
2. Implement; commit `[O2]`.
3. New `CommunicationPlan` test `p2pCsrMatchesNeighborLists`: on the Basic
   fixture, every CSR group, mapped to keys, equals `neighbor_lists` of its
   target in order, and the targets are the map's keys.
4. New `P2P` test `indexedPlanMatchesHashPlan`: run P2P on one tree with an
   indexed and a hash-driven plan; assert potentials and gradients `==` on
   SERIAL (or within the tolerance step 1 settles).
5. Build the five targets; run the gate with tag `o2`,
   `'CommunicationPlan|P2P|LaplaceSolve'`, `both` (HIP runs `P2P|LaplaceSolve`).
6. Failure direction, once by hand and not committed: drop the last source of
   every CSR group in the P2P indexed branch; rebuild
   `Canopy_Test_P2P_MPI_SERIAL` only; `indexedPlanMatchesHashPlan` fails at
   np 2. Restore, rebuild.
**Exit criterion:** the gate with tag `o2` passes, including both new tests;
and the step 6 run fails in `indexedPlanMatchesHashPlan` on its field
comparison.

### T4 — O3: cut the host work of the upward and downward setups — **NOT TAKEN**
**Not taken.** T1's baseline (job `f3qwQR98PP7m`, `$D/baseline/summary.csv`,
median of the slowest rank) puts `maint_up_setup + maint_dn_setup` at
10.95 ms, 1.5 % of `drv_call_wall`, in `rep_exact_np01` and at 10.77 ms, 3.8 %,
in `rep_exact_np04`: below the 5 % entry condition in both configs. Nothing
below is implemented.
**Depends on:** T1 (and its entry-condition verdict: taken)
**Fill in:** `src/Canopy_UpwardSweep.hpp` `setup` (`:322-446`),
`src/Canopy_DownwardSweep.hpp` `setup` (`:1866-2016`), as chosen in step 1.
**Removes:** whatever per-call allocation, hash lookup or round trip step 1
replaces; named in the log before coding.
**Reference:** T1's `maint_up_setup` / `maint_dn_setup` numbers; the
grow-only scratch pattern of stage 1 (`DownwardSweep.hpp:2029-2045`).
**Additional information needed:** where inside each setup the time goes.
Answer it by reading both functions against T1's numbers and, if reading does
not settle it, with temporary scopes in an uncommitted build of
`maintain_replay` run once on `rep_exact_np01` through a one-off batch script
(one target, one launch, under 20 minutes). Record the split in the log and
choose the change from it; candidates from reading: host hash lookups per cell
(`owner_map`), per-depth View allocations that could be capacity-grown members,
and `DownwardSweep::setup`'s device→host mirror of `_device_cells`
(`:1908`) that the upward setup has just filled from the host.
**Do:**
1. Settle the split and the change; record both, with the expected saving.
2. Implement; commit `[O3]`. Content of every setup output is unchanged.
3. Build the five targets; run the gate with tag `o3`,
   `'UpwardSweep|DownwardSweep|LaplaceSolve'`, `both` (HIP runs
   `DownwardSweep|LaplaceSolve`).
4. Failure direction, once by hand and not committed: perturb one per-depth
   list the change produces (drop its last entry); rebuild
   `Canopy_Test_DownwardSweep_MPI_SERIAL` only; a `DownwardSweep` test fails.
   Restore, rebuild.
**Exit criterion:** the gate with tag `o3` passes, including
`LaplaceSolve.bitForBitArtifacts`; and the step 4 run fails a `DownwardSweep`
test on a field or list comparison.

### V1 — Run the suite, judge each optimization, settle the lists — **DONE**
**Met.** Suite job `f3qy3VEYuYVV` (stage `$D/stage_d4b9ae6`, runs
`$D/runs_d4b9ae6`) ends `### suite status=0` with every launch `done`; its
`commit:` line `d4b9ae6998cb0b749205235fdb802241e73749f2` equals the staged
`COMMIT` (`DIRTY` empty). `compare` against `$D/baseline/runs`, with exactly
the two taken metrics, gives `commplan_finalize_m2l` 496.8 → 0.51 ms
(+99.9 %, O1 **KEEP**) and `maint_p2p_setup` 149.2 → 22.5 ms (+84.9 %, O2
**KEEP**). Both are outside ±10 %, so no second run was needed. No
`drv_call_wall` row is at or below −5 % (worst −3.6 %, `lap_np04` `warmB`).
Nothing was reverted, so gate `v` did not run. README "Rebuild the
communication plan incrementally, or into flat arrays" carries the measured
sentence, and `Optimizations.md` drops "Drop the host sum of list sizes in
stage 1" and gains a maintain-opt2 section. `tasks/handover_maintain-opt2.md`
gives "delete the entry" for the Beatnik `canopy_profiling O11` entry. This
session changed nothing in the Beatnik repository; another session committed
there during the task (log, `## V1`).
**Depends on:** T2, and T3 and T4 each DONE or NOT TAKEN
**Fill in:** `$D/stage_<sha>`, `$D/runs_<sha>`; Canopy `README.md` Future
Optimizations "Rebuild the communication plan incrementally, or into flat
arrays"; Canopy `Optimizations.md` "Drop the host sum of list sizes in stage
1"; `tasks/handover_maintain-opt2.md` (new); `git revert` of rejected
optimizations.
**Removes:** per verdict: a kept O1's Canopy `Optimizations.md` entry "Drop the
host sum of list sizes in stage 1"; a rejected optimization's code commits (by
`git revert`, never history rewriting).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule"; read only: `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md` (Far-field section, entry
"Maintenance left after the indexed comm plan (canopy_profiling O11, not
started)") and `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling-progress-log.md`.
**Do:**
1. `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`; stage
   to `$D/stage_$SHA`; run the suite into `$D/runs_$SHA` and wait. The job log
   ends `### suite status=0`, its provenance commit equals the staged
   `COMMIT`.
2. Compare against `$D/baseline/runs` with exactly the metrics of the taken
   optimizations:
   ```bash
   python3 $S/opt_profile.py compare $D/baseline/runs $D/runs_$SHA \
       --csv $D/compare_$SHA.csv \
       --metric 'rep_exact_*:maintain:commplan_finalize_m2l' \
       --metric 'rep_exact_*:maintain:maint_p2p_setup'
   ```
   O3 (T4) is NOT TAKEN, so `maint_up_setup+maint_dn_setup` is not a metric.
3. A metric whose improvement is within ±10 %: submit a second run from the
   same stage into `$D/runs_${SHA}_r2`, wait, and judge on the mean of the two.
4. List every `drv_call_wall` row at or below −5 %; for each, state whether
   the config and state run code a kept optimization changed. Such a
   regression rejects that optimization.
5. Per optimization: KEEP or REJECT by the acceptance rule. Revert each
   rejected one's prefixed commits, newest first. If anything was reverted,
   rebuild only the reverted task's targets and rerun its gate with tag `v`.
6. Settle the lists:
   - Canopy README "Rebuild the communication plan incrementally, or into flat
     arrays": with O1 kept, replace its figures and its description of the M2L
     finalizer with the measured sentence (metric, base and new ms,
     improvement, job IDs) and keep the remaining candidates (the traversal,
     the P2P finalizer's map, an incremental plan and why it is rejected);
     with O1 rejected, append the measured sentence.
   - Canopy `Optimizations.md`: delete "Drop the host sum of list sizes in
     stage 1" if O1 is kept.
7. Write `tasks/handover_maintain-opt2.md`, a note a session working in
   Beatnik applies without reading this design. Its sections, in order:
   - **Header:** that the note lists Beatnik edits following from Canopy's
     maintain-opt2 verdicts, to be applied in Beatnik; the Canopy branch
     `opt/maintain-opt2` and the full SHAs of its kept commits (and revert
     commits, if any); and that Beatnik picks the code change up at its next
     Canopy pull and `spack install` once that branch is on Canopy `develop`.
   - **`Optimizations.md`:** target `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`, Far-field section,
     entry "Maintenance left after the indexed comm plan (canopy_profiling
     O11, not started)". If every taken optimization is kept, the edit is
     "delete the entry" with the entry's first line quoted; otherwise the
     full replacement text of the entry, stating what remains with this
     design's numbers, that `maint_compare_build` is the comparison build and
     that the second build is a `rebin`. Evidence: per optimization its
     verdict, metric, base and new ms, improvement, job IDs and Canopy
     commits.
   - **Progress log:** target
     `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling-progress-log.md`; the full text of a
     `## O11 — Canopy maintain-opt2` section to append at its end: verdicts,
     metric lines, the Canopy commit range, that Beatnik picks the change up
     at its next Canopy pull and `spack install`, and R5's note that
     Beatnik's own `ff_maintain` re-measurement belongs to its canopy_profiling
     tasks.
8. Commit Canopy edits, the hand-over note included, as `[V1]`.
**Exit criterion:** `compare` ran with exactly the taken optimizations' metrics
against `$D/baseline/runs` and its output is in the log; for each taken
optimization the log states KEEP or REJECT with the number, and `git log`,
Canopy `README.md`, Canopy `Optimizations.md` and
`tasks/handover_maintain-opt2.md` agree with it
(`grep -n 'canopy_profiling O11' tasks/handover_maintain-opt2.md` finds the
entry named, and its edit is "delete" exactly when every taken optimization
is kept); no kept optimization
has an attributable `drv_call_wall` regression of 5 % or more; if step 5
reverted anything, gate `v` passes; the Beatnik repository is unchanged
(Conventions).

## Known risks

1. **R1 — Noise hides or fakes a gain.** The finalizer keys moved 8–18 % between
   runs of unchanged code. Presents as a KEEP or REJECT within a few percent.
   V1 step 3 takes a second run within ±10 %. O1 is expected to remove most of
   `commplan_m2l_group + commplan_m2l_sort` (T1 measures them), far outside the
   noise; a small O1 improvement means the remaining `commplan_m2l_xfer`
   dominates, which T1's split shows directly. **Outcome:** both metrics
   improved by 85–100 %, far outside the noise; no second run was needed
   (`## V1`).
2. **R2 — A hidden reader of the M2L lists on the `Solver`'s plan.** Presents
   as `std::logic_error` from `m2l_interaction_lists()` in a `Solver`-driven
   test or in Beatnik. That is the intended loud failure: find the reader, and
   either read `m2l_emissions()` there or make the reader's path set
   `Materialized`. Beatnik has no reader (checked by grep of
   `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src` and `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tests`).
   **Outcome:** no `Solver`-driven test threw (`## T2`).
3. **R3 — P2P target order changes the result.** Presents as
   `indexedPlanMatchesHashPlan` failing by a few ulps on SERIAL. If T3 step 1
   found a write shared between targets, this is reassociation and the test's
   tolerance is the fix; if it found none, a mismatch is a missed or extra
   neighbour, which also changes `matchesDirectSum`-level error. Distinguish
   by comparing the per-target neighbour counts of the two device lists.
   **Outcome:** no P2P write is shared between targets, and
   `indexedPlanMatchesHashPlan` holds with `==` on SERIAL and HIP (`## T3`).
4. **R4 — Host threading differs between ctest and the suite.** ctest runs
   with the gate script's `OMP_NUM_THREADS=8`, the suite too
   (`run_opt_profile.flux:42`); any host `parallel_for` whose iterations
   allocate can still scale badly, as opt-exact-maintain O2 did at np 4.
   Presents as a sub-key improving at np 1 and regressing at np 4. Keep host
   loops allocation-free inside parallel regions. **Outcome:** no such
   pattern; the new host loops are serial. `commplan_finalize_p2p` rose
   46 % / 60 % at np 1 / np 4 from O2's sort of source indices by
   `cells[s].key`, an indirection on every comparison, not from threading;
   it is listed in `Optimizations.md` (`## V1`).
5. **R5 — Beatnik does not see the gain.** The replay is 483k particles on a
   sheet; Beatnik's icosphere levels 4–5 are 2.5k–10k vertices, where the
   per-call constant costs weigh more. Presents as a kept optimization with a
   small Beatnik `ff_maintain` change. Beatnik's re-measurement belongs to its
   own canopy_profiling tasks; V1 says so in the hand-over note's
   progress-log text. **Outcome:** stated in
   `tasks/handover_maintain-opt2.md`; open on the Beatnik side.
