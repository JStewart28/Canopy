# Cheaper kept-tree maintenance and empty-cell skipping under `AdmissibleTopology`

**Status:** COMPLETE

## Problem

`MaintainPolicy::AdmissibleTopology` with `complete_octants` and
`EmptyLeafPairs::NearOccupied` keeps the tree, the communication plan and the
device interaction list across evaluations on the recorded deforming-sheet
trajectory (`examples/06_maintain_replay`, `deforming_sheet_483k/dense`). It
skips the communication-plan build and the interaction-list build, and yet it
is 9.9 % slower per evaluation than `ExactTopology` at np 1 (1735.0 against
1578.1 ms) and only 2.4 % faster at np 4 (`cheap-maintain-progress-log.md`,
`## T6`). Two costs of the complete-octant tree decide that:

1. **Sweep setups on the kept path.** `maint_sweep_setup` is 536.8 ms at np 1
   and 125.8 ms at np 4, against 129.6 and 38.2 ms under `ExactTopology` on the
   tree without empty leaves. The kept path reruns the full `UpwardSweep`,
   `DownwardSweep` and `P2P` setups (`src/Canopy_Solver.hpp:1091-1110`), which
   rebuild host hash maps, per-depth cell lists, child tables, neighbour lists
   and a particle→cell index by a host hash lookup per particle, all from a
   cell list, ownership and plan that did not change.
2. **Empty cells in the M2L and P2P work.** About 14,180 of the 37,793 cells
   are empty leaves; `NearOccupied` prunes the pairs of only 163 of them. The
   rest stay in the M2L lists as targets and sources and in the P2P neighbour
   lists, adding exact zeros: `m2l_kernel` is 704.4 ms against 92.4 ms on the
   tree without empty leaves at np 1 (178.8 against 26.3 ms at np 4), and
   `p2p_total` 474.8 against 370.7 ms.

End state: two optimizations, each in its own revertable commits, each judged
by one metric of the optimization profiling suite
(`scripts/tuolumne/opt_profile/README.md`) against the fixed baseline in
`/p/lustre5/stewartj/Canopy/opt_baseline/`:

| ID | Optimization | Metric (`opt_profile.py` form) | README Future Optimizations entry |
|---|---|---|---|
| O1 | Refresh only the particle-dependent sweep state on the kept path | `rep_adm_*:maintain:maint_sweep_setup` | "Cheaper sweep setups on a kept complete-octant tree" (deleted in T6, kept) |
| O2 | Compact the kept M2L lists and P2P neighbour lists to occupied cells | `rep_adm_*:solve:m2l_kernel+dn_build_ilist+p2p_total` | "Skip empty live cells in the M2L and P2P kernels" (deleted in T6, kept) |

An optimization is kept only if its metric improves by at least 5 % and no
`drv_call_wall` of any config and state regresses by 5 % or more; otherwise
its commits are reverted (T6). Potentials and gradients do not change: equal
under `==` on `Kokkos::Serial`, and within HIP's run-to-run round-off on HIP.

Out of scope:
- The `ExactTopology` paths, including `_finish_topology_stable`
  (`src/Canopy_Solver.hpp:1074-1083`), which runs `build()` and so may move
  cell centres; O1 applies only where no `build()` ran.
- Changing defaults (`maintain_policy`, `complete_octants`, `empty_leaf_pairs`).
- The P2P ghost exchange plan: empty ghost leaves are still exchanged (a zero
  count each). Dropping them needs both sides of every exchange to agree and
  is a separate change.
- The interaction-list build, the communication-plan build, `TreeBuilder`
  and the M2L and P2P kernel bodies.

## Approach

### O1: particle refresh on the kept path

On `_auto_maintain_admissible`'s Migrate branch nothing rebuilds the cell list
(`rebin` only rewrites `global_count` and `particle_keys()`), ownership is
unchanged (`redistribute` moves particles to existing owners), the
communication plan and the device interaction list are kept, and the root box
is unchanged (the escape check passed). So of everything the three setups
produce, only these depend on the particles:

| Component | Particle-dependent state | Source on the kept path |
|---|---|---|
| `UpwardSweep` | `_particle_cell_idx`, `_num_local_particles` | `TreePartitioner::particle_leaf_cell_idx()`, built on the device by `sort_particles_by_leaf` (`src/Canopy_TreePartitioner.hpp:1402-1420`) |
| `DownwardSweep` | `_particle_cell_idx`, `_num_local_particles` | borrowed from the `UpwardSweep`, as `setup` does (`src/Canopy_DownwardSweep.hpp:1850`) |
| `P2P` | `_leaf_particle_offsets`, `_particle_to_league` | `TreePartitioner::leaf_particle_offsets()`, and a device fill from it over `_local_leaf_cells` |

Everything else is a function of the cell list, ownership, the plan or the
kernel parameters and is kept as is. `_multipoles` and `_locals` are kept
too: `UpwardSweep::execute` and `DownwardSweep::execute` zero them on entry
(`src/Canopy_UpwardSweep.hpp:734`, `src/Canopy_DownwardSweep.hpp:4090`).

`particle_leaf_cell_idx()` equals what `UpwardSweep::build_particle_cell_idx`
computes (`src/Canopy_UpwardSweep.hpp:448-468`) whenever every particle key
names a cell: both are the index in `builder.cells()` of the particle's leaf,
in sorted particle order. They differ only for a key not in the cell list
(the sort maps it to cell 0, `src/Canopy_TreePartitioner.hpp:1314-1315`; the
sweep to −1). Any stray sets `Reason::Strays` and so takes the Rebalance
branch (`src/Canopy_Solver.hpp:872-873`), so on the Migrate branch every key
names a leaf.

### O2: compact the kept lists to occupied cells

A cell with `global_count == 0` has a zero multipole, and its local
expansion reaches no particle (no particle sits in it or below it). So an M2L
pair whose source or target is empty, and a P2P neighbour entry whose leaf is
empty, contribute nothing to any particle's potential or gradient.

The kept lists cannot be filtered when they are built: on the kept path a
halo leaf that is empty at the build gains particles later without a rebuild,
and its pairs must then be there. So the built lists stay as they are, and
before the kernels run each solve the sweep and P2P derive **active** lists:
the built lists with every entry that names an empty cell removed. The
active lists are recomputed only when the built lists change (a rebuild or a
`P2P::setup`) or when some cell's occupancy flips between zero and non-zero,
which on the replay is rare; a count change that keeps a cell occupied
changes nothing.

Why compaction rather than an occupancy mask tested in the kernels:
- It leaves the kernel bodies untouched: `run_m2l_fused`, the per-pair
  fallback `run_m2l_fallback_at_depth` and the P2P kernels. Sibling designs
  edit exactly those (below).
- It removes the work outright: a target row with no occupied source is not
  launched, and an empty target's `m2l_post_cell` and every fallback team
  naming an empty cell disappear. A mask still launches a team per row and
  per fallback pair and reads the mask per pair.
- Its cost is paid at an occupancy flip, not at every solve.

The compaction writes into the members the kernels already read
(`_m2l_ns_csr_*`, `_m2l_sh_csr_*`, `_m2l_fallback_*`, the P2P
`_local_nbr_*` and `_ghost_nbr_*`), as subviews of output buffers the
compaction owns, and keeps a handle copy of the built lists beside them. So
neither the build code nor any kernel or launch site changes.

Occupancy comes from `builder.cells()[i].global_count`, which is the global
count of cell `i`'s subtree after every `build()` and every `rebin()`
(`src/Canopy_TreeBuilder.hpp:1246-1262`) and is identical on every rank, so
every rank drops the same shared-target rows and no collective changes.
`Solver::solve` hands it to both components when the tree has complete
octants, the only configuration with empty cells. Without complete octants
nothing calls the new code, and the lists the kernels run are the built lists
exactly as today.

### Order and independence

O1 (T2) and O2 (T3, T4) touch disjoint functions, so each can be reverted
alone. Two shared pieces belong to neither: the diagnostic accessors
`Solver::upward()` and `Solver::p2p()` (T1), used by both optimizations'
tests, and the job scripts. T5 checks the combined result on the replay
before the suite runs.

### Overlapping sibling designs

These run concurrently in their own clones. Keep edits inside the functions
named in each task's **Fill in**:
- `opt-ilist-build` — `DownwardSweep::build_interaction_list_device`,
  including the CSR build and upload that T3 reads after the build.
- `opt-m2l-kernel` — `run_m2l_fused`, `run_m2l_fallback_at_depth`,
  `run_m2l_all`, `run_m2l_at_depth`; T3 changes none of them.
- `opt-sweep-comm` — `snapshot_shared_locals_at_depth`,
  `allreduce_shared_locals_at_depth`, possibly `DownwardSweep::setup`; T2's
  `refresh_particles` keeps whatever topology-derived state `setup` builds.
- `opt-exact-maintain` — `Solver` maintenance paths
  (`_finish_topology_change`, `_finish_topology_stable`), `TreeBuilder`
  rebin mirrors, `CommunicationPlan`; T2 edits only
  `_auto_maintain_admissible`'s Migrate branch.
- `opt-solve-modes` — `Solver::solve` and the P2P kernels; T3/T4 add the
  occupancy hand-off at the top of `Solver::solve` and one call at the top of
  `P2P::execute`.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Each optimization lands in its own commits, subject prefixed `opt(O1)` or `opt(O2)`; T1's commit and the job scripts carry neither prefix; no commit mixes two | T6 reverts an optimization with `git revert` of its commits alone | `git log --format=%s develop..` shows each code commit with exactly one prefix |
| New code runs only on the complete-octant path: O1 only on `_auto_maintain_admissible`'s Migrate branch, O2 only after `Solver::solve` hands over occupancy (guarded by `_builder.complete_octants()`) | The default path and its pinned artifacts stay bit for bit | `LaplaceSolve` passes (its `bitForBitArtifacts` compares hashes of internal artifacts); by reading the guards |
| Results unchanged: Serial potentials and gradients equal under `==`; HIP within $10^{-12}$ relative per particle, the bound the caching tests use | Both optimizations drop only exact zeros or re-derive identical indices | T2–T4 tests; T5 replay check |
| Refresh and compaction run on the execution space: no host loop over particles or pairs; host work is O(cells) or O(depth) | A host loop per evaluation would eat the saving | `grep -n 'create_mirror\|HostSpace'` in the new functions shows only the occupancy upload and the per-depth boundary reads |
| No View allocated per evaluation on the kept path: compaction output buffers are allocated when the built lists change, sized to them, and the members are subviews; `_particle_to_league` is reallocated only when the local count changes | No allocation in hot paths | by reading |
| Every new View is labelled (`"m2l_active_*"`, `"p2p_active_*"`, `"cell_occupied"`, `"p2p_ghost_leaf_cell"`) | Profiling attribution | `grep -n 'View<' ` in the diff: each has a string label |
| Kernels use `KOKKOS_LAMBDA` and capture locals copied from members, never `this`; helpers that launch kernels are public (CUDA forbids extended lambdas in private member functions, as `run_m2l_fused`'s comment says) | Implicit `this` faults on HIP | `grep -n 'KOKKOS_CLASS_LAMBDA\|\[=\]\|this->' ` in the diff finds nothing new; HIP gate |
| Fence (or `deep_copy`) before any host read of a compaction result (the per-depth boundaries) | MI300A unified memory still needs it | by reading |
| No new MPI call; occupancy is read from the replicated cell list | Every rank takes the same branch with no new collective | `git diff | grep -n 'MPI_'` shows no added call |
| Preconditions fail loudly: `refresh_particles` and `set_cell_occupancy` throw `std::invalid_argument` on a size mismatch and `std::logic_error` on a missing setup, naming the function | A silently stale index or mask gives a plausible wrong field | the tests' refusal cases |
| Signatures take the narrowest input: a `const` View and a count, or `const std::vector<CellInfo>&` where only `global_count` is read | Take what is needed | by reading the declarations |
| No new timer key: compaction runs inside existing scopes (`dn_build_ilist`, `p2p_total`); the refresh inside `maint_sweep_setup` | `opt_profile.py compare` needs every metric key in the baseline | `git diff src/Canopy_Profiling.hpp` is empty |
| Tests go in existing stems (`tests/tstMultiSolve.hpp`, `tests/tstDownwardSweep.hpp`); `tests/CMakeLists.txt` untouched | The stems are registered at np 1–6 SERIAL and 1–4 HIP | `git diff --stat tests/CMakeLists.txt` empty |
| Builds in the clone's `build-tuolumne/` (`run_cmake_tuolumne.sh` there if absent), naming only the targets a task lists; ctest regexes anchored | CLAUDE.md "Builds" and "Tests" | the log's commands |
| `README.md` changes only in T6, and only the two entries in the table above | The other Future Optimizations entries belong to sibling designs; T1–T5 change no API the README documents (component methods and diagnostic accessors are not in it) | `git diff develop.. -- README.md` touches only those two entries |
| Comments describe the code as it is; no history; no clang-format | CLAUDE.md | `grep -niE 'previously|used to|no longer'` on added comment lines; no reflow of untouched lines |
| New job scripts carry `SPDX-License-Identifier: BSD-3-Clause` | Matches `scripts/tuolumne/run_ctest_cheap_sweep.flux` | `grep -L SPDX` on new scripts prints nothing |

### Deliberate deviations

- **`locals()` of an empty cell is not its far field** on a complete-octant
  tree once occupancy is set: O2 skips M2L into empty targets, so their local
  coefficients hold only what L2L brings, or zero. No particle reads them.
  `DownwardSweep` tests that compare `locals()` set no occupancy and are
  unaffected.
- **The lists the kernels run are not the lists the build made** when
  occupancy is set. `m2l_interaction_list()` and `total_m2l_pair_count()`
  keep describing the build (they read the built copy); the new
  `active_m2l_pair_count()` and `P2P::active_neighbor_entry_count()` describe
  what runs.
- **O1 uses the partitioner's particle→leaf index** in place of the sweep's
  own hash lookup only on the kept path. `setup` keeps its host lookup, since
  on other paths a key outside the cell list must map to −1, not to cell 0.

## Current state

- `_auto_maintain_admissible` (`src/Canopy_Solver.hpp:864-936`) ends its
  Migrate branch with `_sort_and_refresh_kept` (`:916`; T2), which sorts by
  leaf and calls the three `refresh_particles` under `TIMER_MAINT_SWEEP_SETUP`
  (`:1120-1141`). `_sort_and_setup_kept` (`:1093-1117`) sorts by leaf and runs
  `_upward.setup`, `_push_root_half_width`,
  `_downward.setup( …, TopologyChange::None )` and `_p2p.setup` under
  `TIMER_MAINT_SWEEP_SETUP`; `_finish_topology_stable` (`:1076-1090`) is its
  caller.
- `UpwardSweep::setup` (`src/Canopy_UpwardSweep.hpp:321-446`) reallocates
  `_multipoles`, rebuilds the aux tables, `_key_to_cell_idx`, `_device_cells`,
  the per-depth lists and `_d_cell_children`, then `build_particle_cell_idx`
  (`:448-468`) mirrors the keys to the host and looks each up in the hash map.
  P2M skips a particle whose index is −1 (`:486-487`).
- `DownwardSweep::setup` (`src/Canopy_DownwardSweep.hpp:1749-1900`) borrows
  the upward sweep's cells, reallocates `_locals`, rebuilds three per-depth
  list families on the host and borrows `particle_cell_idx()`; with
  `TopologyChange::None` it returns before dropping the interaction list
  (`:1855-1856`); with `Changed` it also drops `compact_m2l_lists`'s built copy
  and output buffers.
- `P2P::setup` (`src/Canopy_P2P.hpp:431-537`) builds a host key map, the
  exchange plan (`build_exchange_plan`, `:644-674`), the neighbour lists
  (`build_neighbor_lists_device`, `:688-764`, one hash lookup per neighbour
  entry) and `_particle_to_league` by a host loop over particles. It then
  keeps handle copies of the four built neighbour-list Views in `_built_*`
  and marks the active lists stale; on a complete-octant tree it also
  resolves each ghost leaf to its cell index (`_d_ghost_leaf_cell`) and
  allocates the `"p2p_active_*"` output buffers sized to the built lists.
- The M2L lists are members `_m2l_ns_csr_*`, `_m2l_sh_csr_*` with the host
  `_m2l_sh_csr_depth_offsets`, and `_m2l_fallback_targets/_sources` with the
  host `_m2l_fallback_offsets_host` (`src/Canopy_DownwardSweep.hpp:969-1008`).
  `run_m2l_all` (`:3636-3650`), `run_m2l_at_depth` (`:3658-3675`) and
  `run_m2l_fallback_at_depth` (`:3685-3725`) read them. `execute`
  (`:4074-4157`) calls `build_interaction_list_device` and then
  `compact_m2l_lists` (T3, `:3276-3460`) inside the `TIMER_DN_BUILD_ILIST`
  scope (`:4109-4114`); the build early-returns when clean and increments
  `_interaction_list_build_count` (`:1040`) when it rebuilds. With no
  `set_cell_occupancy` (`:1350`) the compaction returns at once and the
  members are the built lists. Once occupancy is set, it keeps a handle copy
  of the built lists in `_m2l_built` and points the members at compacted
  subviews of its `"m2l_active_*"` buffers, redoing this only when the build
  count or the occupancy changes. `m2l_interaction_list()` (`:1324-1336`) and
  `total_m2l_pair_count()` (`:1255-1260`) return the built copy when it is
  current for this build and the members otherwise; `active_m2l_pair_count()`
  (`:1264-1269`) counts the members. Tests call
  `build_interaction_list_device` directly and then read
  `m2l_interaction_list()` (`expectSameInteractionList`,
  `tests/tstDownwardSweep.hpp:1805-1870`).
- The P2P kernels (`src/Canopy_P2P.hpp:1107-1378`) are particle-centric:
  each particle loops over its leaf's local and ghost neighbour entries in
  order, reading two offsets per entry. `execute` first calls
  `compact_neighbor_lists` (T4, `:539-598`) inside the `TIMER_P2P_TOTAL`
  scope (`:1114`). With no `set_cell_occupancy` (`:153`) it returns at once
  and the members are the built lists. Once occupancy is set, it points
  `_local_nbr_*` and `_ghost_nbr_*` at subviews of the output buffers holding,
  per league, only the entries whose leaf is occupied, in order (the kernel
  helper is `detail::compact_nbr_list_by_occupancy`, `:366-425`), redoing
  this only after `setup` or an occupancy change. Leagues and
  `_particle_to_league` are unchanged. `active_neighbor_entry_count()`
  (`:207`) counts the members.
- `Solver` exposes `upward()`, `downward()`, `p2p()`, `builder()`,
  `partitioner()` and `comm_plan()` as diagnostic accessors
  (`src/Canopy_Solver.hpp:777-786`). `solve` hands `_builder.cells()` to
  `_downward.set_cell_occupancy` and `_p2p.set_cell_occupancy` when
  `_builder.complete_octants()` (`:461-465`). `TreeBuilder::complete_octants()`
  exists (`src/Canopy_TreeBuilder.hpp:353`).
- Measurements on the replay without O1 and O2 (cheap-maintain's T6 job
  `f3po4pck1zF1`; the suite's results with both kept are in the progress log's
  `## T6`), median per evaluation of the mean over ranks (`build-tuolumne/maintain_replay/replay_t6_L2_dense_np01.f3po4pck1zF1.log`,
  `replay_t6_L4_dense_np04.f3po4pck1zF1.log` in the main checkout):

  | key | np 1 | np 4 |
  |---|---|---|
  | maintain `maint_sweep_setup` | 536.8 ms | 125.8 ms |
  | solve `m2l_kernel` | 704.4 ms | 178.8 ms |
  | solve `p2p_total` | 474.8 ms | 244.1 ms |
  | solve `p2p_inter_kernel` | 474.4 ms | 237.7 ms |
  | solve `p2p_ghost_comm` | 0.2 ms | 6.6 ms |
  | solve `dn_build_ilist` | 0.0 ms | 0.0 ms |

  The cells are 37,793, leaves 33,069, empty leaves 14,167–14,189, and the
  build sends 930,200 pairs to the fallback. The suite's baseline
  (`opt_baseline/runs/rep_adm_np0{1,4}.log`) is the comparison T6 uses; these
  figures are for orientation.
- Paths: the clone is
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-admissible-maintain`
  (branch `opt/admissible-maintain`), called `$CLONE` below. The profiling
  suite scripts are read from the main checkout,
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/`
  (`$OP`). Outputs go under `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/`
  (`$D`). Replay data: `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.

## Progress log

Consult [opt-admissible-maintain-progress-log.md](opt-admissible-maintain-progress-log.md)
before implementing a task, changing a signature, or reopening a question this
design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

The gate used by T2–T4 is `scripts/tuolumne/run_ctest_opt_admissible.flux`
(created in T2), run from `$CLONE` with `flux batch`. It runs, in its build
`$CLONE/build-tuolumne/`:

```bash
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve|MultiSolve|UpwardSweep)_MPI_SERIAL_np_[1-6]$'
# then, with the HIP environment of systems/tuolumne/claude.md §4:
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve|MultiSolve|UpwardSweep)_MPI_HIP_np_[1-4]$'
```

It needs the eight targets `Canopy_Test_{DownwardSweep,LaplaceSolve,MultiSolve,UpwardSweep}_MPI_{SERIAL,HIP}`
built. The cheap-maintain sweep ran five stems this way in 13.1 min, so the
gate is waited on in the session.

### T1 — Configure the clone's build and add `Solver::upward()` and `Solver::p2p()` — **DONE**
**Depends on:** none
**Fill in:** `src/Canopy_Solver.hpp` (beside `downward()`, `:773`).
**Removes:** nothing.
**Reference:** `Solver::downward()` and its comment (`src/Canopy_Solver.hpp:770-777`).
**Do:**
1. In `$CLONE`, if `build-tuolumne/` is absent: `mkdir build-tuolumne && cd build-tuolumne && ../run_cmake_tuolumne.sh` after the spack activation of `systems/tuolumne/claude.md` §1.
2. Add `const upward_type& upward() const` and `const p2p_type& p2p() const` under the existing "Read-only access to internal sweep stages" comment, which covers them.
3. One commit, no `opt(...)` prefix.
**Exit criterion:** `make -j 16 Canopy_Test_MultiSolve_MPI_SERIAL` in `$CLONE/build-tuolumne` succeeds with no new warning in `Canopy_Solver.hpp`, and `grep -n 'upward() const\|p2p() const' src/Canopy_Solver.hpp` shows both accessors. No test runs: nothing calls them yet (T2 and T4 do).

**Met.** `build-tuolumne/` was created and configured with `../run_cmake_tuolumne.sh` under `spack env activate ${HOME}/spack_envs/tuolumne_trilinos`. `make -j 16 Canopy_Test_MultiSolve_MPI_SERIAL` exited 0 (`[100%] Built target Canopy_Test_MultiSolve_MPI_SERIAL`); the build output contains no warning at all, so none in `Canopy_Solver.hpp`. The grep prints `773:    const upward_type& upward() const { return _upward; }` and `775:    const p2p_type& p2p() const { return _p2p; }`. No `.clang-tidy` in the repository, so clang-tidy was not run.

### T2 — O1: refresh only the particle-dependent sweep state on the kept path — **DONE**
**Depends on:** T1
**Fill in:**
- `src/Canopy_UpwardSweep.hpp`: new public `void refresh_particles( const Kokkos::View<int*, memory_space>& particle_leaf_cell_idx, int num_local_particles );` — borrows the view as `_particle_cell_idx` and sets `_num_local_particles`. Throws `std::invalid_argument` if the view's extent is not `num_local_particles`, and `std::logic_error` if `setup` never ran (`_device_cells` empty). Comment: the view is the index into the `cells` of the last `setup` of each particle's leaf, in the AoSoA's current order; every entry must name a leaf (no −1 entries arrive this way).
- `src/Canopy_DownwardSweep.hpp`: new public `void refresh_particles( const UpwardSweep<…>& upward_sweep, int num_local_particles );` — sets `_num_local_particles` and borrows `upward_sweep.particle_cell_idx()`. Throws `std::logic_error` unless `_device_cells.data() == upward_sweep.device_cells().data()` (the last `setup` was against this sweep's current cells). Declare it beside `setup` (`:249-251`).
- `src/Canopy_P2P.hpp`: new public `void refresh_particles( const TreePartitioner<…>& partitioner );` — takes `leaf_particle_offsets()`, throws `std::logic_error` if its extent differs from the current `_leaf_particle_offsets` extent (the cell count changed, so `setup` is needed), and rebuilds `_particle_to_league` on the device: fill −1 over `partitioner.num_local_particles()` entries, then a `parallel_for` over the target leagues writing `g` into `[off(c), off(c+1))` for `c = _local_leaf_cells(g)`. Reallocate (`WithoutInitializing`, label `"p2p_particle_to_league"`) only when the count changed.
- `src/Canopy_Solver.hpp`: new private `_sort_and_refresh_kept<PositionIdx>( particles )` beside `_sort_and_setup_kept`: the same sort under `TIMER_SORT_BY_LEAF`, then under `TIMER_MAINT_SWEEP_SETUP` a fence and `_upward.refresh_particles( _partitioner.particle_leaf_cell_idx(), _num_local )`, `_downward.refresh_particles( _upward, _num_local )`, `_p2p.refresh_particles( _partitioner )`, then `CANOPY_PRINT_COMMPLAN_TIMERS( _comm )` as `_sort_and_setup_kept` does. Its comment states the precondition: no `build()` since the last full setup, so cells, centres, ownership, the plan and the root are those the setups saw, and the keys came from a `rebin` with no stray. `_auto_maintain_admissible`'s Migrate branch (`:909`) calls it in place of `_sort_and_setup_kept`.
- `tests/tstMultiSolve.hpp`: new `TEST( MultiSolve, AdmissibleKeptRefresh )`.
- `scripts/tuolumne/run_ctest_opt_admissible.flux`: the gate script, modelled on `scripts/tuolumne/run_ctest_cheap_sweep.flux` with `CANOPY_SRC=$CLONE`, the stems above, kept logs named `ctest-opt-admissible-{serial,hip}.<jobid>.LastTest.log`, `# flux: --time-limit=40m`, `-q pdebug`, `--bank=unm`, 1 node. Committed without a prefix, before the `opt(O1)` commits.

**Removes:** nothing. `_sort_and_setup_kept` keeps its caller `_finish_topology_stable`.
**Reference:** the table in Approach, O1; `UpwardSweep::build_particle_cell_idx` (`src/Canopy_UpwardSweep.hpp:448-468`) and `P2P::setup`'s `_particle_to_league` loop (`src/Canopy_P2P.hpp:301-331`) are what the refresh must reproduce; the test layout follows `OutsideLiveSet_Rebalances` (`tests/tstMultiSolve.hpp:1869-2057`).
**Do:**
1. The test: `npp = 400` particles per rank drawn from `mt19937(4242 + 7919 * rank)` uniform in $[0.2, 0.8]^3$, unit charge, id = `rank * npp + i`; `FmmConfig` with `ncrit 16`, `max_depth 8`, all six bbox tolerances 0.1, `replication_depth 2`, `softening 0.0`, `complete_octants`, `AdmissibleTopology`, `max_leaf_occupancy_factor 8.0`, `rebalance_imbalance_tolerance 1.0` (so the tree is kept at every rank count). `setup`, `solve` with gradient.
2. Copy `solver.upward().particle_cell_idx()` to the host, keyed by particle id (`idx_before`).
3. Displace every particle by a uniform draw in $[-0.02, 0.02]^3$ (same seed scheme, offset), clamped to $[0.15, 0.85]$. `auto_maintain`; `ASSERT` action Migrate, reason None.
4. Check A: on every rank, `upward().particle_cell_idx()` equals, entry for entry, the host lookup of `builder().particle_keys()` in a map built from `builder().cells()` (what `build_particle_cell_idx` computes), with no −1.
5. Check B (teeth): the refreshed index, keyed by id, differs from `idx_before` for at least one particle on some rank (`MPI_Allreduce` of a flag): a refresh that kept the stale index would be caught. `ASSERT` it, so a run in which nothing moved fails rather than proving nothing.
6. `solve` → gradient G1, gathered to rank 0 by id. Then rerun the full setups on the same state through the diagnostic accessors (`const_cast`, as `tests/tstMultiSolve.hpp:1322` does): `upward.setup( builder.cells(), partitioner.cell_owner_map(), builder.particle_keys(), n )`, `downward.setup( upward, n, TopologyChange::None )`, `p2p.setup( builder, partitioner, comm_plan )`; `solve` → G2. On `Kokkos::Serial` G1 `==` G2 for every entry; elsewhere per-particle relative difference ≤ $10^{-12}$.
7. Refusals: `DownwardSweep::refresh_particles` against a second, separately set-up `UpwardSweep` throws `std::logic_error`; `UpwardSweep::refresh_particles` with a view one entry short throws `std::invalid_argument`. Use the `CachingFixture` objects of `tests/tstDownwardSweep.hpp:1185` for these if simpler; then add the case to that file instead.
8. Commit the source and test as `opt(O1): …` commits (one or several, nothing else in them).

**Exit criterion:** `make -j 16` of the eight gate targets succeeds with no new warning in the touched headers, and the gate job passes: SERIAL np 1–6 and HIP np 1–4 all pass, with `AdmissibleKeptRefresh` OK at every rank count, its printed line showing Migrate, Check A with 0 mismatches and Check B with a positive count of changed entries, and the two refusal cases throwing the named exception types. The failure direction is Check B (a stale index is detected) and the refusals.

**Met.** `make -j 16` of the eight gate targets at `b443276` exited 0; its only warnings are HIP `-Wpass-failed` occupancy notes on `run_m2m_at_depth` and `run_m2l_fallback_at_depth`, kernels T2 does not touch, so none in the touched headers. Gate job `f3pzNmRh6Lsy` (`scripts/tuolumne/run_ctest_opt_admissible.flux`, HEAD `b443276`, clean `src examples tests`) passed SERIAL 24/24 (np 1–6) and HIP 16/16 (np 1–4). `AdmissibleKeptRefresh` is OK at every rank count and prints action Migrate, reason None, Check A 0 mismatches and Check B changed counts of 57/136/234/370/529/610 (SERIAL np 1–6) and 54/131/245/364 (HIP np 1–4); G1 `==` G2 on SERIAL, and HIP max relative difference ≤ 2.4e-16. Both refusal `EXPECT_THROW`s (`std::logic_error`, `std::invalid_argument`) pass within the OK test. `_sort_and_setup_kept` still exists, called by `_finish_topology_stable` (`src/Canopy_Solver.hpp:1082`). No `.clang-tidy`, so clang-tidy was skipped.

### T3 — O2, M2L: compact the kept interaction list to occupied cells — **DONE**
**Depends on:** T1
**Fill in:**
- `src/Canopy_DownwardSweep.hpp`:
  - new public `void set_cell_occupancy( const std::vector<CellInfo>& cells );` — reads only `global_count`. Throws `std::invalid_argument` if `cells.size()` differs from `_device_cells.extent( 0 )`. Builds a host `std::vector<char>` of `global_count > 0`; if it equals the stored one, returns; otherwise stores it, uploads it to `_d_cell_occupied` (`View<int*, memory_space>`, label `"cell_occupied"`, reallocated only when the size changes), records the number of empty cells, and marks the active lists stale.
  - new public `void compact_m2l_lists();` (public for the CUDA lambda rule) and the members it needs: `_has_cell_occupancy`, the stored host occupancy, `_num_empty_cells`, `_m2l_built` of the existing type `m2l_interaction_list_type`, `_m2l_compacted_build_count` (−1 initially), and the output buffers.
  - `execute`: call `compact_m2l_lists()` right after `build_interaction_list_device( comm_plan )`, inside the same `TIMER_DN_BUILD_ILIST` scope (`:4109-4114`).
  - `m2l_interaction_list()` and `total_m2l_pair_count()`: return the built lists — `_m2l_built` when `_m2l_compacted_build_count == _interaction_list_build_count`, the members otherwise (a test that calls the build directly and sets no occupancy still reads the members). `total_m2l_pair_count()` is computed from `m2l_interaction_list()`.
  - new `long long active_m2l_pair_count() const`: the members' `ns_sources` + `sh_sources` extents.
- `src/Canopy_Solver.hpp`, `solve` (`:439-479`): before `_upward.execute`, `if ( _builder.complete_octants() ) _downward.set_cell_occupancy( _builder.cells() );`.
- `tests/tstDownwardSweep.hpp`: new `TEST( DownwardSweepCaching, occupancyCompaction )`.

**Removes:** nothing.
**Reference:** the CSR layout comment (`src/Canopy_DownwardSweep.hpp:969-1008`); how the build forms `_m2l_sh_csr_depth_offsets` (`:3141-3151`) and `_m2l_fallback_offsets_host` (`:3154-3238`); `testSetupTopologyNoneKeepsList` (`tests/tstDownwardSweep.hpp:1371-1435`) for the test's solve-and-compare shape.
**Do:**
1. `compact_m2l_lists()`:
   1. No occupancy set → return. Nothing else changes, so the default path runs the built lists as today.
   2. If `_interaction_list_build_count != _m2l_compacted_build_count`: `_m2l_built` = handle copies of the current members and host vectors; allocate fresh output buffers sized to the built extents (`"m2l_active_*"`); record the count; mark stale. Throw `std::logic_error` if any built `data()` equals an output buffer's `data()` (a build that wrote into the compaction's buffers).
   3. If not stale → return.
   4. If `_num_empty_cells == 0`: members = `_m2l_built`'s views and vectors; done.
   5. Otherwise, for each of the nonshared and shared CSRs: per target row `k`, keep row iff its target is occupied, and within a kept row keep entry `s` iff its source is occupied (`op_idx` −1 entries follow the same rule); count per row (`parallel_for` over rows), exclusive `parallel_scan` to new row offsets, drop rows whose count is 0, scatter targets, sources and `op_idx` preserving entry order. For the shared CSR, the new `_m2l_sh_csr_depth_offsets[d]` is the number of kept rows before the old `[d]` boundary: read those `max_depth + 2` scan values to the host after a fence. For the fallback table, keep pair iff target and source are occupied; the new `_m2l_fallback_offsets_host` is computed the same way from the old per-depth boundaries. Members become subviews of the output buffers of the new lengths.
   6. Leave `_m2l_fallback_count_per_active_depth` and the profiling fallback counters alone: they describe the build, and `REPLAY` reads them.
2. Entry order within a row is preserved, so the fused kernel sums the remaining sources in the same order.
3. The test: a `CachingFixture`-shaped setup built with `complete_octants = true` (TreeBuilder constructor's last argument, `src/Canopy_TreeBuilder.hpp:305-311`), its particles in a corner so the tree has empty leaves; `ASSERT` the cell list has at least one `global_count == 0` cell. Execute with no occupancy → potential P0. `set_cell_occupancy( builder.cells() )`, execute → P1: Serial `==`, else $10^{-12}$ relative; `interaction_list_build_count()` unchanged; `active_m2l_pair_count() < total_m2l_pair_count()`; `m2l_interaction_list()` extents equal those before. Failure direction: every rank picks, from rank 0's `m2l_interaction_list()` broadcast, the first occupied nonshared source cell, and executes with a copy of the cells in which that cell's `global_count` is 0 → P2 differs from P0 by more than $10^{-6}$ relative at some particle on some rank (`MPI_Allreduce` of the flag). Restore the true occupancy and execute → equals P1 (recompaction from the built list, not from the last active list). Mismatched size → `std::invalid_argument`.
4. Commit as `opt(O2): …`.

**Exit criterion:** the eight gate targets build with no new warning, and the gate job passes on SERIAL np 1–6 and HIP np 1–4, with `occupancyCompaction` OK at every rank count and its printed line showing a positive number of empty cells, `active < total` pairs, and the wrong-occupancy solve differing. `LaplaceSolve` passing shows the default path's artifacts unchanged.

**Met.** `make -j 16` of the eight gate targets at `c69b3a4` exited 0; its only warnings are the HIP `-Wpass-failed` occupancy notes on `run_m2m_at_depth` and `run_m2l_fallback_at_depth` that predate T3. Gate job `f3pziQiZwc8o` (`scripts/tuolumne/run_ctest_opt_admissible.flux`, HEAD `c69b3a4`, clean `src examples tests`) passed SERIAL 24/24 (np 1–6) and HIP 16/16 (np 1–4), including `LaplaceSolve` (its `bitForBitArtifacts`). `occupancyCompaction` is OK on every rank at every rank count (21 SERIAL and 10 HIP rank-level OK lines). Its printed line shows 49/91/110/141/155/169 empty cells (np 1–6), global active pairs below total at every count (1494 < 4542 at np 1, 110226 < 167312 at np 6), P1 and P3 equal to P0 and P1 with `p1_rel` = `p3_rel` = 0 on both backends, and the wrong-occupancy solve differing by `p2_rel` 0.61–1.0. The size-mismatch `EXPECT_THROW( std::invalid_argument )` passes inside the OK test. No `.clang-tidy`, so clang-tidy was skipped.

### T4 — O2, P2P: compact the neighbour lists to occupied leaves — **DONE**
**Depends on:** T3
**Fill in:**
- `src/Canopy_P2P.hpp`:
  - new public `void set_cell_occupancy( const std::vector<CellInfo>& cells );`, with the same contract as T3's (throws `std::invalid_argument` if `cells.size() + 1` differs from `_leaf_particle_offsets.extent( 0 )`).
  - `setup`: after `build_exchange_plan`, resolve each `_ghost_leaf_keys[g]` to its cell index through `key_to_idx` into a device View `_d_ghost_leaf_cell` (label `"p2p_ghost_leaf_cell"`); a key not in the cell list throws `std::logic_error`. At the end of `setup`, store handle copies of `_local_nbr_offsets`, `_local_nbr_cell_idx`, `_ghost_nbr_offsets`, `_ghost_nbr_leaf_idx` as the built lists, allocate output buffers sized to them (`"p2p_active_*"`), and mark the active lists stale.
  - new public `void compact_neighbor_lists();`: no occupancy → return; not stale and occupancy unchanged → return; no empty cell → members = built; otherwise per target league keep local entry `n` iff `occ( local_nbr_cell_idx( n ) )`, ghost entry iff `occ( ghost_leaf_cell( ghost_nbr_leaf_idx( n ) ) )`, count, scan, scatter preserving order; members become subviews. Leagues, `_local_leaf_cells` and `_particle_to_league` are unchanged.
  - `execute`: call `compact_neighbor_lists()` first thing inside the `TIMER_P2P_TOTAL` scope (`:848`).
  - new `long long active_neighbor_entry_count() const`: local + ghost member extents.
- `src/Canopy_Solver.hpp`, `solve`: add `_p2p.set_cell_occupancy( _builder.cells() );` inside T3's `complete_octants()` block (`src/Canopy_Solver.hpp:461-462`).
- `tests/tstMultiSolve.hpp`: new `TEST( MultiSolve, P2POccupancyCompaction )`.

**Removes:** nothing.
**Reference:** `build_neighbor_lists_device` (`src/Canopy_P2P.hpp:423-497`); the kernels' reads of the lists (`:980-1111`).
**Do:**
1. The test: T2's particle draw but confined to $[0.2, 0.45]^3$ so a complete-octant tree has many empty leaves; `complete_octants`, `ExactTopology` defaults otherwise; `setup`, `solve`. Through `const_cast` on `solver.p2p()`, allocate potential and gradient views of the solver's types and call `p2p.execute( positions, charges, pot, grad, true )` directly: (a) after `set_cell_occupancy` with a copy of `builder().cells()` whose every `global_count` is 1 → F_all and entry count E_all; (b) with the true cells → F_occ and E_occ; (c) with a copy in which one occupied leaf that appears as a neighbour of another local leaf is set to 0 → F_bad. Require F_occ `==` F_all for every entry on every backend (each particle's sum loses only empty loops, in the same order), `E_occ < E_all` on at least one rank (`MPI_Allreduce`), and F_bad ≠ F_all at some particle on some rank (`MPI_Allreduce` of the flag; the leaf is chosen on rank 0 and broadcast by cell index). Size mismatch → `std::invalid_argument`.
2. Commit as `opt(O2): …`.

**Exit criterion:** the eight gate targets build with no new warning, and the gate job passes on SERIAL np 1–6 and HIP np 1–4, with `P2POccupancyCompaction` OK at every rank count and its line printing E_all, E_occ and the F_bad difference; `occupancyCompaction` and `AdmissibleKeptRefresh` still OK.

**Met.** `make -j 16` of the eight gate targets with the T4 code exited 0; its only warnings are the 8 HIP `-Wpass-failed` occupancy notes on `run_m2m_at_depth` (3) and `run_m2l_fallback_at_depth` (5) that predate this work. Gate job `alloc:f3q8tnQ29qkK:fBpfP7YbZ` (`scripts/tuolumne/run_ctest_opt_admissible.flux`, echoed HEAD `6374a3f`, clean `src examples tests`) passed SERIAL 24/24 (np 1–6, both ctest `rc=0`) and HIP 16/16 (np 1–4), including `LaplaceSolve` (its `bitForBitArtifacts`). `P2POccupancyCompaction`, `occupancyCompaction` and `AdmissibleKeptRefresh` are OK on every rank at every count (21 SERIAL and 10 HIP rank-level OK lines each). The `P2POccupancyCompaction` line shows global E_occ < E_all at every count (3728 < 3806 at np 1, 49849 < 52768 at np 6), `f_occ_mismatch 0` (F_occ `==` F_all on both backends), and the wrong-occupancy run differing by `f_bad_max_rel` 0.19–2.0. Both refusals (`std::invalid_argument` on a short cell list, `std::logic_error` before `setup`) pass inside the OK test. No `.clang-tidy`, so clang-tidy was skipped.

### T5 — Replay check: the gradient is unchanged on the recorded trajectory — **DONE**
**Depends on:** T2, T4
**Fill in:** new `scripts/tuolumne/run_opt_admissible_replay_check.flux` (1 node, `--time-limit=20m`, `-q pdebug`, `--bank=unm`, SPDX line, output `$D/logs/{{name}}.{{jobid}}.log`).
**Removes:** nothing.
**Reference:** `scripts/tuolumne/run_maintain_replay_t6.flux` (the same gradient flags at level 2013); `$OP/run_opt_profile.flux` for the environment and the admissible flags `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied`; README Profiling, `maintain_replay`.
**Do:**
1. `make -j 16 maintain_replay` in `$CLONE/build-tuolumne`; copy the binary to `$D/check_<sha>/bin/` with `git rev-parse HEAD` in `$D/check_<sha>/COMMIT` (the job reads only this copy and the baseline's `/p/lustre5/stewartj/Canopy/opt_baseline/stage/bin/maintain_replay`).
2. The script, at np 1 and then np 4, each launch with `--gradient-out-level 2013`:
   - a. baseline, admissible flags, `--gradient-out ref_adm_npNN.f64`;
   - b. baseline, admissible flags, `--gradient-ref ref_adm_npNN.f64` (HIP noise floor);
   - c. baseline, no flags, `--gradient-out ref_exact_npNN.f64`;
   - d. branch, admissible flags, `--gradient-ref ref_adm_npNN.f64`;
   - e. branch, no flags, `--gradient-ref ref_exact_npNN.f64`;
   - f. branch, admissible flags, `--gradient-ref ref_exact_npNN.f64` (failure direction).
   Each launch writes `$D/check_<sha>/<letter>_npNN.log` and is judged by its `REPLAY_DONE` line. The script echoes `COMMIT` and both binaries' md5.
3. Submit; it is expected to run about 6 minutes (T6 of cheap-maintain ran six replay launches in 2.7 min), so wait for it.

**Exit criterion:** every launch prints `REPLAY_DONE`; launches d and e give `REPLAY_FIELD rel` ≤ $10^{-10}$ and ≤ 10 × launch b's `rel` when b's exceeds $10^{-11}$; launch f gives `rel` ≥ $10^{-4}$ (T6 measured 6.015e-3), showing the comparison detects a real difference; and the admissible branch launch d's `REPLAY` lines show 12 × Migrate/None with `ilist_builds=1`, as the baseline's launch a. The log records the six `rel` values per np and the job ID.

**Met.** `make -j 16 maintain_replay` exited 0 with no warning at all. Job `alloc:f3q8tnQ29qkK:fJxDzRfCT` (`scripts/tuolumne/run_opt_admissible_replay_check.flux`, committed as `9c38f95`, whose code is `6374a3f`'s; check dir `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/check_9c38f95/`) exited 0, and all twelve launches printed `REPLAY_DONE` with rc 0. `REPLAY_FIELD rel` at np 1 / np 4: b 1.888e-15 / 1.880e-15; d 1.883e-15 / 2.301e-15; e 2.187e-15 / 1.900e-15; f 6.015e-3 / 6.015e-3. b is below $10^{-11}$, so d and e are judged against $10^{-10}$ alone, and pass by five orders of magnitude. f is ≥ $10^{-4}$, so the comparison detects the admissible-vs-exact difference. Launches a and d both show `REPLAY_SETUP` at 2001, then 12 `REPLAY` lines all `action=Migrate reason=None strays=0 ilist_builds=1`, at both np.

### T6j — Submit the profiling suite on the branch — **DONE**
**Depends on:** T5
**Fill in:** nothing in the repository; the stage and output directories under `$D`.
**Submits:** `$OP/run_opt_profile.flux`; 4 nodes × 60 min, `pdebug`, bank `unm` (the script's own directives); expected run time about 18–25 min (the baseline job `f3pyUehLtCaK` took 17.5 min, `$OP/README.md`); staged directory `$D/stage_<sha>` (binaries, `COMMIT`, `DIRTY`, `build_config.txt`); output `$D/runs_<sha>/<config>.log`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.<jobid>.log`.
**Removes:** nothing.
**Reference:** `$OP/README.md`, "Running it on a branch".
**Do:**
1. In `$CLONE`, with a clean `git status --porcelain -- src examples`: configure `build-tuolumne/` with `../run_cmake_tuolumne.sh` if absent, then `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` there and nothing else.
2. `SHA=$(git rev-parse --short HEAD)`; `$OP/stage_opt_profile.sh build-tuolumne $D/stage_$SHA`; confirm `$D/stage_$SHA/DIRTY` is empty and `build_config.txt` shows profiling level 2 and `RelWithDebInfo`.
3. `flux batch $OP/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA` with no extra arguments (the metrics are on the default replay configurations of the suite).
4. Record the job ID, `SHA` and paths on the log's `**Jobs:**` line.

**Exit criterion:** the three drivers build with no new warning, `$D/stage_$SHA/COMMIT` names HEAD and `DIRTY` is empty, and `flux batch` returned a job ID that `flux jobs` lists as pending or running.

**Met.** `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` in `build-tuolumne` exited 0; its only warnings are the two usual `amdgpu-waves-per-eu` occupancy warnings (`-Wpass-failed`, `UpwardSweep::run_m2m_at_depth` and `DownwardSweep::run_m2l_fallback_at_depth` via `Kokkos_HIP_KernelLaunch.hpp`), none new. Staged into `$D/stage_1509ab0`: `COMMIT` is `1509ab0b9577375cdb703dda603c7af16ad34590`, equal to `git rev-parse HEAD`; `DIRTY` is empty (0 bytes); `build_config.txt` shows `CMAKE_BUILD_TYPE:STRING=RelWithDebInfo`, `Canopy_ENABLE_PROFILING:BOOL=ON`, `Canopy_PROFILING_LEVEL:STRING=2`. Submitted through the loop wrapper (after the user approved the 4-node size) as system-queue job `f3q9JSYriP6o`; `flux jobs` listed it in state `S` (pending) on `pdebug`, 4 nodes, 1 h limit.

### T6 — Judge each optimization against the baseline and apply the acceptance rule — **DONE**
**Depends on:** T6j
**Fill in:** `README.md` (the two Future Optimizations entries only); `git revert` commits where the rule rejects; the progress log.
**Removes:** for a kept optimization, its README Future Optimizations entry. For a rejected one, its `opt(O…)` commits (by `git revert`); if both are rejected, also T1's commit and the gate and replay-check scripts' commits, which would then be unused.
**Reference:** `$OP/README.md`, "Comparing" and "The acceptance rule".
**Do:**
1. Confirm the job log's last line is `### suite status=0` and `$D/runs_$SHA` has all twelve `<config>.log`; confirm `/p/lustre5/stewartj/Canopy/opt_baseline/runs` has its twelve logs. A launch without its done marker means rerunning T6j (as `T6jr`) once before judging.
2. Compare:
   ```bash
   python3 $OP/opt_profile.py compare /p/lustre5/stewartj/Canopy/opt_baseline/runs $D/runs_$SHA \
       --csv $D/compare_$SHA.csv \
       --metric 'rep_adm_*:maintain:maint_sweep_setup' \
       --metric 'rep_adm_*:solve:m2l_kernel+dn_build_ilist+p2p_total'
   awk -F, '$3=="drv_call_wall" && $6+0 <= -5' $D/compare_$SHA.csv
   ```
   The first metric is O1's, the second O2's. Neither is mostly communication (`p2p_ghost_comm` is under 3 % of `p2p_total` at np 4 in cheap-maintain's T6), so one run decides.
3. For each optimization: KEEP (≥ 5 %) and no `drv_call_wall` row from the `awk` at ≥ 5 % regression attributable to it → delete its README entry. REJECT, or a regression in code it changed → `git revert --no-edit` its `opt(O…)` commits, newest first, and add to its README entry one sentence: the measured improvement of its metric and the suite job ID. A regression row in a config the optimization does not run (O1 and O2 run only under complete octants, that is `rep_adm_*`) is explained in the log and does not reject it.
4. If anything was reverted: rebuild the eight gate targets and `maintain_replay`, rerun the gate script and the T5 check script on the new HEAD, and require both to pass as in T2–T5.
5. Record in the log: both metric lines, the per-config values of every key in both metrics, `drv_call_wall` per config and state, each decision, the reverted SHAs, and the follow-up jobs.

**Exit criterion:** the log holds the `compare` output for both metrics with job ID; each optimization is either kept with its README entry deleted, or reverted with its entry carrying one sentence of measured result and job ID; `git log` shows exactly the reverts the rule requires; the `awk` regression check's output is recorded (empty, or each row explained); and, if a revert happened, the rerun gate and replay check passed. The failure direction is built into the rule: a REJECT line leads to a revert, and the log shows which.

**Met.** Suite job `f3q9JSYriP6o` ended INACTIVE with exit code 0; its log ends `### suite status=0` with all twelve `### <config> done` lines, `$D/runs_1509ab0` and the baseline's `runs` each hold twelve config logs, and `$D/stage_1509ab0/COMMIT` is `1509ab0b9577375cdb703dda603c7af16ad34590` (`git diff --stat 1509ab0 4d00222 -- src tests examples` is empty). The four 16-rank launches' `rc=139` is the known multi-node segfault at exit; each has its done marker. `compare` printed `KEEP rep_adm_*:maintain:maint_sweep_setup` at +100.0 % (830.5 → 0.13 ms) and `KEEP rep_adm_*:solve:m2l_kernel+dn_build_ilist+p2p_total` at +51.7 % (1922.5 → 929.4 ms). The `awk` regression check printed 15 `drv_call_wall` rows, all in `lap_*` and `ct_*` configs, whose `scaling_breakdown` drivers never enable `complete_octants`, so O1's kept path and O2's compaction (both early-return without cell occupancy) do not run there; no `rep_adm_*` or `rep_exact_*` row regressed, and `rep_adm_*` `drv_call_wall` fell 99.0/95.5 % (maintain) and 57.3/38.2 % (solve) at np 1/4, the R6 cross-check. Both optimizations are kept: both README entries are deleted and nothing is reverted, so no gate or replay check was rerun.

## Known risks

**R1 — A kept-path precondition stops holding.** If a later change runs
`build()` or lets a stray through on `_auto_maintain_admissible`'s Migrate
branch, T2's refresh keeps centres or an index from before. A changed centre
shows as an accuracy failure in `AutoAdmissible`'s per-step probe; a key
outside the cell list maps to cell 0 (`src/Canopy_TreePartitioner.hpp:1315`)
and puts a stray's charge in the root's multipole, a large field error. A
`std::logic_error` from `DownwardSweep::refresh_particles` means the upward
sweep's cells were rebuilt without a downward `setup`. To tell the two
accuracy failures apart, print `last_maintenance().strays` and whether
`interaction_list_build_count()` rose on the failing step.

**R2 — A sibling build reuses the members' allocations in place.** If
`opt-ilist-build` makes the interaction-list build write into existing Views
when extents match, it would write into T3's output buffers. T3's
`data()`-equality check throws `std::logic_error` naming
`compact_m2l_lists`; fix it by allocating the outputs after the snapshot, never
reusing a buffer the built lists reference. The same applies to T4 and
`build_neighbor_lists_device`.

**R3 — Device memory.** The output buffers double the M2L and P2P list
storage on complete-octant trees (the built lists stay alive). At replay scale
that is tens to a few hundred MB per rank; at much larger N it can exhaust
device memory, showing as a Kokkos allocation failure labelled `m2l_active_*`.
Record the built extents in bytes in the log at T3; if it becomes a problem,
compact the built lists into a smaller allocation at build time instead.

**R4 — HIP noise mistaken for a defect.** HIP solves are not bit-reproducible
(README Known Issues). In T5, launch b measures the floor on the same
particles; a `rel` in d or e within 10 × b's is noise, one far above it with b
small is a defect. In the unit tests, a HIP difference above $10^{-12}$ in T2
step 6 or T3 with zero difference on Serial at the same rank count points at a
race, not at the refresh or the compaction.

**R5 — Revert conflicts.** T3 and T4 both edit `Solver::solve`'s
`complete_octants()` block and are reverted together; O1's and O2's edits are
in different functions, but an adjacent hunk can still make `git revert`
conflict. Resolve by keeping the other optimization's lines, then step 4 of T6
(gate and replay check) proves the result.

**R6 — O2's saving lands in a key outside the metric.** Compaction runs inside
`dn_build_ilist` and `p2p_total`, both in the metric. If a sibling moves the
interaction-list build out of `dn_build_ilist`'s scope, the compaction call
must stay inside that scope, or its cost leaves the metric and the
improvement is overstated; `drv_call_wall` of `rep_adm_*` solve is the
cross-check.
