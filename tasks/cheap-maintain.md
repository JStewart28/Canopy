# Cheap maintenance for slowly moving particles

**Status:** IN PROGRESS

## Problem

`Solver::auto_maintain` (`src/Canopy_Solver.hpp:474`) takes one of three paths
before each solve:

- **Rebuild**: a particle left the root bounding box.
- **Rebalance**: a fresh `TreeBuilder::build()` from current positions gives a
  cell-key set that differs from the previous one **in any key**
  (`:511-550`). The path is `_finish_topology_change`: ParMETIS repartition,
  tree build, sort, a full `CommunicationPlan::build` and every sweep setup
  (`:712-750`).
- **Migrate**: the key set is identical. The path is `redistribute`, then
  `_finish_topology_stable`: a second tree build, sort and every sweep setup,
  reusing the communication plan (`:757-780`).

`build()` has no memory of the previous tree. It refines from the root while a
cell's **global** count exceeds `ncrit`, and drops empty octants
(`src/Canopy_TreeBuilder.hpp:938-1018`, the drop at `:956`). So the key set
changes whenever any one of these happens anywhere in the tree:

- a leaf crosses `ncrit`;
- a sibling group's total falls to `ncrit`;
- a particle enters an empty octant;
- the last particle leaves an occupied leaf.

On a large, smoothly deforming particle set, one of these happens at
**every** evaluation. Every maintenance is then a Rebalance, and the cheap path
is never taken.

### Measured on a recorded deforming-sheet trajectory

The trajectory is 483,074 particles on a closed surface that rises and rolls
up. It is recorded under `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/`
(format in its `README.txt`). The configuration below is the **replay
configuration** that T1 makes the default of the replay driver:

- `CartesianTaylorBasis`, order 3, three charge components;
- `mac_theta` 0.3, `ncrit` 64, `max_depth` 10;
- all six bounding-box tolerances 0.1, `quantize_root_half_width` true;
- `replication_depth` 3, `imbalance_tolerance` 0.10;
- `softening` 0.04, `near_softening_factor` 0, `m2l_op_count_cap` 262,144.

This configuration builds a tree of about 23,600 cells (18,900 leaves),
deepest occupied depth 9.

The application that produced the trajectory ran the solver at np 1–64
(Tuolumne, MI300A, Canopy `9cb0682`, profiling level 2), with three
evaluations per recorded level. Every one of 995 × 3 profiled evaluations took
`action=Rebalance`, at every rank count. Medians over those evaluations, in ms
per evaluation, mean across ranks:

```
                                     np 1    np 4   np 16   np 32   np 64
auto_maintain (whole call)          653.3   247.9   115.6    91.0   137.2
  comm_plan_build                   483.4   150.3    41.8    23.8    13.8
    commplan_dtt_traversal          126.2    37.9    12.6     7.5     4.3
    commplan_finalize_m2l           256.3    80.6    19.0     9.6     4.5
    commplan_finalize_p2p            97.4    28.0     6.5     3.3     1.7
  maint_sweep_setup                  96.8    38.7    16.6    11.5     9.7
  repartition                        16.9    28.7    29.0    26.6    85.6
  maint_compare_build                21.9    13.3    13.2    13.5    13.0
  builder_build                      19.5    11.2    10.4    11.5    11.9
solve (whole call)                  675.3   309.1   176.7   137.2   111.0
  dn_build_ilist                    283.4    97.1    36.2    22.7    15.0
    ilist_s3_classify_pairs         183.2    59.3    19.4    11.8     7.3
  m2l_kernel                        142.2    45.9    19.6    14.0    11.0
  p2p_inter_kernel                  238.9   131.6    69.1    50.7    36.1
```

So at np 1, maintenance plus the solve's interaction-list rebuild is about
936 ms. That is 66 % of all FMM time per evaluation, against about 380 ms of
M2L and P2P kernels.

`dn_build_ilist` is the conversion of the communication plan's pair lists into
the device CSR the M2L kernel reads (`build_interaction_list_device`,
`src/Canopy_DownwardSweep.hpp:1642`). It is not a second tree traversal: it
reads `comm_plan.m2l_plan().interaction_lists` (`:1649-1650`). It runs after
every maintenance, because `DownwardSweep::setup()` discards the device lists
and sets `_interaction_list_dirty` (`:1612-1639`), and **every** maintenance
path calls `setup()`, Migrate included (`src/Canopy_Solver.hpp:875`).

### Why the key set changes

A Python replica of `build()` (`tree_replica.py` beside the data, citing the
lines it replicates) reproduces Canopy exactly. Run on `dense/` (one
evaluation per recorded level), its `k_changed` equals Canopy's own
`[Canopy diag] auto_maintain k_changed=` at all 12 level pairs: 92, 93, 121,
73, 98, 67, 75, 93, 98, 84, 66, 75 changed keys out of about 23,600 (0.3–0.5 %).

Changes per level pair (progress log, `## Measurements`):

- 2–10 leaves split and 2–11 sibling groups merge. Their children are 60–75 %
  of the changed keys.
- 6–15 octants gain their first particle, and 6–19 lose their last.
- All changes are at depths 5–8; the occupied leaves sit mostly at depths 7–8.

The changes also flicker. Within one application step the three evaluations
showed `k_changed` of x, y, y. For example 92, 57, 57: the tree at the third
intermediate position differs from the second by y keys, and the tree at the
next step's start returns to the second's. Exact-topology comparison pays a
full Rebalance for changes that reverse within the step.

The root's half-width is fixed by quantization, but its **centre** is the
bounding-box midpoint at every build (`src/Canopy_TreeBuilder.hpp:818-820`)
and drifts 1.85e-5 per level (0.019 of the finest cell width). **This drift is
not the cause.** With the centre frozen at the first level, `k_changed` per
level pair rises to 107–205, because a centre that tracks the particles moves
the cells with them.

### A frozen topology stays usable

The replica's section C keeps the first level's tree and bins every later
level into it:

| levels after freeze | evaluations (×3) | particles in a pruned octant | largest leaf count | leaves over `ncrit` | Σ (leaf count)², frozen / fresh |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 16 | 69 | 21 | 1.002 |
| 12 | 36 | 286 | 79 | 94 | 1.004 |
| 29 | 87 | 740 | 80 | 111 | 1.007 |
| 50 | 150 | 1,513 | 93 | 167 | 1.010 |

No particle leaves the frozen root box within 50 levels: the minimum distance
from the particles to the box edge goes from 0.0456 to 0.0445. The P2P-work
proxy, Σ (leaf count)², grows by 1 % over 50 levels.

The one obstacle is the **pruned octants**. From the first evaluation on, a
few particles fall into octants the frozen tree dropped as empty, and those
particles have no leaf. Canopy's tree has no cell there, so the frozen tree
cannot hold them. If every internal cell kept all eight children, with the
empty ones as empty leaves (**complete octants**), every point inside the root
box would lie in a leaf. That costs 14,180 more leaves on the first level
(18,889 → 33,069, 1.75× the leaves, 1.60× the cells).

### End state

- An opt-in policy, `MaintainPolicy::AdmissibleTopology`. Under it,
  `auto_maintain` keeps the tree, the partition, the communication plan and the
  device interaction list **as long as the existing tree remains admissible**
  for the current positions:
  - every particle is inside the root box;
  - every particle lies in an existing leaf;
  - no leaf's global count exceeds `max_leaf_occupancy_factor × ncrit`;
  - the per-rank particle imbalance stays within
    `rebalance_imbalance_tolerance`.

  Only then does it re-bin the particles into the existing leaves on the
  device, migrate them to their leaves' owners, and re-run the sweep setups.
- Trees built under that policy carry complete octants.
- The migrate path keeps the device interaction list whenever the topology is
  unchanged, under either policy.
- A replay driver measures all of it on the recorded trajectory.
- T6 decides the default policy from the replay measurement.

The cost ceiling: if every evaluation reused the topology and the interaction
list, `comm_plan_build`, `repartition`, `maint_compare_build`, `builder_build`
and `dn_build_ilist` would leave the per-evaluation path. That is about 825 ms
of 1,418 ms at np 1 and 140 ms of 454 ms at np 64. The real saving is that
ceiling minus the extra cost of the empty leaves, which T2 measures.

### Out of scope

- An incremental update of the communication plan or the interaction list
  across a topology change.
- Moving the pair classification (`ilist_s3_*`) to the device (README "Future
  Optimizations", "Host-side pair classification dominates the
  interaction-list build").
- Making the sweep setups (`maint_sweep_setup`) cheaper; they still run after
  every maintenance.
- `TreeBuilder::update()` (`src/Canopy_TreeBuilder.hpp:1492`): splits, merges
  and new leaves all change the topology, so it does not give a stable one. It
  stays unused by `Solver`.
- Tree balancing (`tree_balance_max_level_delta`), the MAC, the expansion
  order, and any accuracy change. A particle inside its leaf's cube gives the
  same error bound however many particles the leaf holds: the well-separation
  test is purely geometric (`src/Canopy_CommunicationPlan.hpp:343-354`).
- The explicit `migrate()`, `rebalance()` and `rebuild()` entry points keep
  their behaviour. Only `auto_maintain` gains the policy, and only `migrate()`
  gains the kept interaction list (T3).

## Approach

**Keep the existing tree while it is admissible; make it always admissible
for bounded motion by giving it complete octants; skip every
topology-dependent rebuild while it is kept.**

### Admissibility, and what each failure triggers

`auto_maintain` under `AdmissibleTopology` checks, in this order:

1. **Escape.** `needs_rebuild` (`src/Canopy_TreeBuilder.hpp:1457`) → Rebuild,
   exactly as today.
2. **Re-bin.** `TreeBuilder::rebin` (T4) descends each particle from the root
   through the existing cells, on the device. It returns the global count of
   **strays** (particles that reach a missing child) and the largest leaf
   global count. Strays > 0, or a largest count above
   `max_leaf_occupancy_factor × ncrit` → Rebalance.
3. **Redistribute** to the leaves' current owners, re-bin the local particles.
   Then the per-rank imbalance, max over ranks of local count ÷ mean − 1, must
   not exceed `rebalance_imbalance_tolerance`, or → Rebalance.
4. Otherwise: sort by leaf, the sweep setups with the interaction list kept
   (T3), and return `MaintenanceAction::Migrate`. No `build()` runs on this
   path: `_finish_topology_stable` begins with one
   (`src/Canopy_Solver.hpp:859-861`), which would replace the kept tree, so
   the admissible branch sorts and sets up from the re-binned keys instead.

Rebalance under this policy is a fresh `build()` (with complete octants)
followed by `_finish_topology_change`, which is what Rebalance is today.

With complete octants, a particle inside the root box never strays, so step 2
triggers only on occupancy. Without them, step 2 strays on about the first
evaluation and the policy degenerates to Rebalance every time. Hence the
Solver constructor refuses `AdmissibleTopology` without `complete_octants`.

### Complete octants

`build()` with `complete_octants = true` emits, for every internal cell, all
eight children. An empty child is a leaf with `global_count = 0`. Nothing
deeper is created below an empty leaf.

Every stage downstream then sees zero-particle leaves, which no stage sees
today. The README row for `tree_balance_max_level_delta` states "every cell
stays occupied" as a property of the tree. T2 audits each consumer:

- `UpwardSweep` P2M over empty leaf ranges;
- `sort_particles_by_leaf`;
- the ParMETIS vertex weights (`vwgt` = leaf `global_count`,
  `src/Canopy_TreePartitioner.hpp:554`, so 0 for an empty leaf);
- the majority-vote ownership of internal cells;
- `refresh_ownership_for_current_tree`;
- the communication plan's DTT and its send, receive and ghost sets;
- P2P neighbour lists and ghost exchange;
- the M2L classify pass;
- L2P.

An empty leaf's multipole is zero, so including it in M2L is correct but
wasted work. T2 measures that work. If it is large, filtering empty sources
out of the device CSR is a follow-up, not part of this design (R3).

### Keeping the device interaction list

The device interaction list depends on:

- the communication plan's pair lists, which carry cell indices;
- each cell's depth, owner and shared flag;
- the operator cache and the root half-width.

It reads no particle data. When the cell list, the ownership and the
communication plan are all unchanged, the list is still exactly right.

- Ownership: `redistribute` only moves particles to existing owners
  (`src/Canopy_TreePartitioner.hpp:1075-1093`).
- Root half-width: a change already re-marks the list dirty
  (`src/Canopy_DownwardSweep.hpp:508-518`).
- Cell list: identical under `AdmissibleTopology`, since nothing rebuilds it.
  On today's migrate path it is identical too: `build()` emits cells in an
  order fixed by the key set, and the communication plan, which the path
  already reuses, depends on the same indices.

So the migrate path keeps the list. `DownwardSweep::setup` gains a
`TopologyChange` tag. With `TopologyChange::None` it refreshes the per-depth
cell lists and the particle→cell map as now, but keeps the device interaction
list and its dirty flag. The two topology-changing paths already call
`invalidate_interaction_list()` explicitly (`src/Canopy_Solver.hpp:789`,
`:835`).

### The report

`Solver::last_maintenance()` returns a `MaintenanceReport`:

- `action`;
- `reason`, an enum: `KeysChanged`, `Escaped`, `Strays`, `LeafOccupancy`,
  `RankImbalance`, or `None` for a Migrate;
- `keys_changed`: the symmetric difference, `ExactTopology` only, else −1;
- `strays`: −1 when not computed;
- `max_leaf_count`;
- `rank_imbalance`;
- `num_cells`, `num_leaves`, `num_empty_leaves`.

Today these numbers exist only in a profiling-build stderr line that reporting
can switch off (`[Canopy diag] auto_maintain`, `src/Canopy_Solver.hpp:499-590`). Tests and the
replay driver read the report instead.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| New `FmmConfig` fields carry a default, a units/range comment, and a README "Constructor" table row in the same commit: `maintain_policy` (default `MaintainPolicy::ExactTopology`), `complete_octants` (default `false`), `max_leaf_occupancy_factor` (default `2.0`, dimensionless, `> 1`), `rebalance_imbalance_tolerance` (default `0.10`, dimensionless, `>= 0`) | CLAUDE.md keep-README-in-sync; a default keeps every existing caller's tree and actions bit for bit | `grep -n 'maintain_policy\|complete_octants\|max_leaf_occupancy_factor\|rebalance_imbalance_tolerance' src/Canopy_Solver.hpp README.md` shows each in both |
| Policy and topology tags are `enum class` (`MaintainPolicy`, `TopologyChange`, `MaintenanceReport::Reason`), never `bool` parameters | Readable call sites; no swapped-bool bugs | by reading the diff's signatures |
| Invalid configuration throws `std::invalid_argument` from the `Solver` or `TreeBuilder` constructor, naming the field: `AdmissibleTopology` without `complete_octants`, `max_leaf_occupancy_factor <= 1`, a negative `rebalance_imbalance_tolerance` | Fail loudly; a policy that silently degrades to Rebalance every evaluation looks like it works | a test per refusal (T2, T5) |
| With every new field at its default, the tree, the actions and the solve are identical to today's | Existing users and the pinned test bounds | T2's and T5's off-direction checks: cell list equal key for key, `MultiSolve` passes unchanged |
| `rebin` runs on the execution space: device descent over device copies of the cell arrays, no per-particle host loop | `reassign_all_particle_keys` is a host walk (`src/Canopy_TreeBuilder.hpp:585-681`); a host O(N · depth) loop per evaluation would eat the saving | `grep -n 'HostSpace\|create_mirror' ` in the `rebin` body shows only the per-leaf count reduction |
| Every rank makes every collective in `auto_maintain` and `rebin` in the same order; each admissibility decision is made from all-reduced values, so every rank takes the same branch | A rank-local branch around a collective deadlocks at rank counts the tests may miss | by reading; tests at np 1–6 |
| Leaf global counts after `rebin` come from one `MPI_Allreduce` over a dense per-leaf array indexed by the replicated cell list | The cell list is identical on every rank (`src/Canopy_TreePartitioner.hpp:386-389`), so a dense index needs no key exchange | by reading |
| Kernels use `KOKKOS_LAMBDA` and capture locals, never `this` | Implicit `this` faults on HIP | `grep -n 'KOKKOS_LAMBDA\|KOKKOS_CLASS_LAMBDA'` in the diff; HIP test run |
| Device Views made by `rebin` are members allocated at build time and reused across calls, labelled | No allocation per evaluation | by reading |
| Fence before any host read of a device result and before handing a device buffer to MPI | MI300A unified memory still needs the fence (`src/Canopy_Solver.hpp:476-481`) | by reading |
| New timers are `Canopy::Profiling::TIMER_*` constants (`maint_rebin`, `maint_admissibility`) in `src/Canopy_Profiling.hpp`, beside `TIMER_MAINT_*` (`:181-185`) | One key registry; the replay driver prints all keys | `grep -n maint_rebin src/Canopy_Profiling.hpp` |
| Tests: TreeBuilder cases in `tests/tstTreeBuilder.hpp`, DownwardSweep cases in `tests/tstDownwardSweep.hpp`, policy cases in `tests/tstMultiSolve.hpp`; no new stem | The existing stems are already registered at the right labels and rank counts (`tests/CMakeLists.txt:47-71`) | `git diff --stat tests/CMakeLists.txt` is empty |
| Build only named targets in `build-tuolumne/`; run ctest with anchored regexes | CLAUDE.md "Builds" and "Tests" | the log's commands |
| Comments describe the code as it is; no history | CLAUDE.md | `grep -niE 'previously|used to|no longer|now ' ` on the diff's comment lines |
| Never run clang-format | CLAUDE.md | the diff shows no reflow of untouched lines |
| New files carry the BSD-3-Clause header with `SPDX-License-Identifier: BSD-3-Clause` | Project header convention (`examples/CMakeLists.txt:1-10`) | `grep -L SPDX-License-Identifier <new files>` prints nothing |

### Deliberate deviations

- **Empty cells exist.** Canopy's tree has had only occupied cells; with
  `complete_octants` it has empty leaves. They are needed: without them a
  frozen tree cannot hold the particles that move into pruned octants, which
  happens from the first evaluation on this trajectory.
- **`Migrate` under `AdmissibleTopology` does not mean "the fresh tree is
  identical".** It means "the existing tree was kept". The report's `reason`
  and `keys_changed` say which test ran.
- **`ncrit` becomes a build-time target, not an invariant.** Under
  `AdmissibleTopology` a kept leaf may hold up to
  `max_leaf_occupancy_factor × ncrit` particles. That changes P2P cost only,
  not accuracy.
- **`ncrit_tol` keeps its value and is still read only by
  `TreeBuilder::update()`.** The README row "Admissibility tolerance on `ncrit`
  during tree adaptation" (`README.md:54`) is rewritten to say so (T5). The
  occupancy limit of a kept tree is `max_leaf_occupancy_factor`, a separate
  knob with a separate meaning.
- **The replay driver is an example, not a test.** It reads data from a lustre
  path that CI does not have.

## Current state

- `auto_maintain` rebalances on any key change. On the recorded trajectory that
  is every evaluation (Problem).
- `build()` drops empty octants (`src/Canopy_TreeBuilder.hpp:956`). Nothing in
  the tree is empty.
- `TreeBuilder::update()` and `reassign_all_particle_keys` exist. They are host
  code, and `update()` creates new leaves for particles in pruned octants
  (`:647-667`). `Solver` uses neither.
- `DownwardSweep::setup` always discards the device interaction list
  (`src/Canopy_DownwardSweep.hpp:1612-1639`). `interaction_list_build_count()`
  (`:559-562`, incremented at `:3012`) counts rebuilds and is read by
  `tests/tstDownwardSweep.hpp:1259-1317` and
  `tests/tstCartesianTaylorSolve.hpp:782-791`.
- `MultiSolve.StableTree_Migrate` (`tests/tstMultiSolve.hpp:1054`) drives
  `migrate()` over a tree whose topology never changes; `AutoRebalance`
  (`:1143`) asserts that `auto_maintain` takes Rebalance at least once.
- No `MaintainPolicy`, `complete_octants`, `rebin`, `TopologyChange` or
  `MaintenanceReport` exists.
- The recorded trajectory and `tree_replica.py` are at
  `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/`.

## Progress log

Consult [cheap-maintain-progress-log.md](cheap-maintain-progress-log.md) before
implementing a task, changing a signature, or reopening a question this design
treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1 — `MaintenanceReport` and the replay driver; baseline — **DONE**

**Depends on:** none.

**Fill in:**

- `src/Canopy_Solver.hpp`:
  - `struct MaintenanceReport` and its `Reason` enum (Approach, "The report");
  - `Solver::last_maintenance()`, filled by `auto_maintain`, `migrate`,
    `rebalance`, `rebuild` and `setup`.
  - Under the existing policy `auto_maintain` fills `keys_changed` from the
    counts it already computes (`:533-544`), with `reason` `KeysChanged`,
    `Escaped` or `None`.
  - The existing `[Canopy diag]` lines stay.
- `examples/06_maintain_replay/` (`maintain_replay.cpp`, `CMakeLists.txt`),
  added to `examples/CMakeLists.txt` by an unconditional `add_subdirectory`,
  with the `if(Canopy_ENABLE_PROFILING)` guard inside the example's own
  `CMakeLists.txt`, as `05_scaling_breakdown` is.
  - Arguments: a directory of `positions_<level>.f64`, plus flags for
    `ncrit`, `max_depth`, `mac_theta` and the replay configuration's other
    `FmmConfig` values. Defaults are the replay configuration (Problem). T2
    and T5 add the flags for the fields they create.
  - The expansion order is a compile-time constant, 3: it is the `Solver`'s
    `P_ORDER` template argument (`src/Canopy_Solver.hpp:188-191`). The driver
    prints it in its configuration line.
  - Rank r reads rows `[r·N/np, (r+1)·N/np)` of the first level.
  - Charges: `CartesianTaylorBasis` order 3, three components, fixed by row
    from `mt19937(1234)`, U[−1, 1].
  - `setup` on the first level. For each later level: set each local
    particle's position from that level's file by its global row (carried as
    a particle field through migration), then `auto_maintain` + `solve`.
  - Per evaluation, print one rank-0 line
    `REPLAY level=<l> action=<a> reason=<r> keys_changed=<k> strays=<s> max_leaf=<m> imbalance=<i> cells=<c> leaves=<n> empty_leaves=<e> ilist_builds=<b>`
    and the timer keys as `05_scaling_breakdown` prints them
    (`CANOPY_TIMER … key=<k> min_s max_s mean_s`), with
    `Profiling::set_reporting(false)` on every rank.
- `scripts/tuolumne/run_maintain_replay.flux`: 1 node, pdebug,
  `# flux: --time-limit=15m`. Runs the HIP build at np 1 and np 4 on `dense/`,
  then np 4 on `sparse/`, into one log per launch.
- `README.md`: the report in "Typical Usage Pattern"; a paragraph for the
  example, with its arguments, beside the `05_scaling_breakdown` paragraph
  under "Profiling".

**Removes:** nothing.

**Reference:**

- `examples/05_scaling_breakdown/scaling_breakdown.cpp` (timer printing,
  fences, set_reporting);
- `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/README.txt`
  (format);
- `tree_replica.py` beside it (expected values).

**Do:** build `maintain_replay` (HIP, profiling level 2) and submit the job.
It runs a few minutes; wait for it in the session.

**Exit criterion:**

- On `dense/` at np 1 **and** np 4: all 12 lines are `action=Rebalance
  reason=KeysChanged`, and `keys_changed` is exactly 92, 93, 121, 73, 98, 67,
  75, 93, 98, 84, 66, 75. The tree is replicated, so it does not depend on np.
  A mismatch means the driver's configuration differs from the replica's, which
  the log must explain before T2.
- `ilist_builds` rises by one per evaluation.
- On `sparse/` every line is a Rebalance too.
- The log's `## T1` records the per-evaluation medians of `maint_*`,
  `comm_plan_build`, `repartition`, `dn_build_ilist`, `m2l_kernel`,
  `p2p_total` and the whole maintain and solve, at np 1 and np 4. That is the
  baseline T6 compares against.

**Met.** Job `f3pkMh4P8Dm1` (commit `88a6b00`, HIP, profiling level 2) exited
0 with all three launches at rc 0. On `dense/` at np 1 and at np 4, all 12
`REPLAY` lines are `action=Rebalance reason=KeysChanged` with `keys_changed`
92, 93, 121, 73, 98, 67, 75, 93, 98, 84, 66, 75, equal to the replica's, and
level 2001 has 18,889 leaves, the replica's count. `ilist_builds` goes 1 (setup
solve) through 13, one per evaluation. On `sparse/` all 6 lines are Rebalance.
The medians at np 1 and np 4 are in the log's `## T1`. Test stems were neither
built nor run (none is named).

### T2 — Complete octants in `TreeBuilder::build()` — **DONE**

**Depends on:** T1.

**Fill in:**

- `src/Canopy_TreeBuilder.hpp`: a `complete_octants` constructor parameter
  (after `quantize_root_half_width`). In `build()`, every child of a split
  cell is emitted, an empty one as a leaf with `global_count = 0`.
- `src/Canopy_Solver.hpp`: `FmmConfig::complete_octants`, passed through.
- Whatever the audit below shows must change for zero-particle leaves.
- `tests/tstTreeBuilder.hpp`: the cases in the exit criterion.
- `tests/tstMultiSolve.hpp`: `TEST( MultiSolve, AutoMaintain_CompleteOctants )`,
  through a trailing defaulted `complete_octants` parameter of
  `testMultiStepGravity`.
- `examples/06_maintain_replay/maintain_replay.cpp`: the `--complete-octants`
  flag, and `m2l_pairs=` / `p2p_pairs=` on the `REPLAY_SETUP` and `REPLAY`
  lines: the communication plan's directed M2L interaction-list and P2P
  neighbour-list entries, summed over ranks (Do step 3).
- `README.md`: the knob row; the flag in the replay example's arguments.
  Correct the `tree_balance_max_level_delta` row's "every cell stays occupied"
  to say that holds unless `complete_octants` is set.

**Removes:** nothing.

**Reference:** `src/Canopy_TreeBuilder.hpp:750-1000` (`build()`); the
consumer list in Approach, "Complete octants".

**Do:**

1. Audit each consumer in that list for a zero-particle leaf, and log per
   consumer: safe as is, or changed and why.
2. Implement.
3. Run the replay with `--complete-octants` (T1's script with the flag; same
   job size) and log, against T1's np 1 and np 4 medians:
   - cells, leaves, empty leaves;
   - M2L pairs and P2P pairs;
   - the `m2l_kernel`, `p2p_total`, `comm_plan_build` and `dn_build_ilist`
     medians.

**Exit criterion:**

- New `TreeBuilder` cases pass at np 1–6 on SERIAL and np 1–4 on HIP:
  - with `complete_octants`, every internal cell has exactly 8 children, and
    the leaves' cubes tile the root cube: their volumes sum to it, and a
    descent from the root reaches a leaf for 10⁴ random points inside the root
    box;
  - without it, the cell list is equal key for key to the list built by the
    unchanged code path on the same particles (the off direction).
- `MultiSolve` passes unchanged (no new field set), and its `AutoMaintain`
  case passes with `complete_octants = true` at its existing bounds:

  ```bash
  ctest --output-on-failure -R '^Canopy_Test_(TreeBuilder|MultiSolve)_MPI_SERIAL_np_[1-6]$'
  ctest --output-on-failure -R '^Canopy_Test_(TreeBuilder|MultiSolve)_MPI_HIP_np_[1-4]$'
  ```

- The replay line reports `empty_leaves` > 0, about 14,200 on level 2001
  (the replica's count).
- The log records the step-3 overhead numbers.

**Met.** At commit `fadb48c`, job `f3pkakwe7ueF` passed every
`^Canopy_Test_(TreeBuilder|MultiSolve)_MPI_SERIAL_np_[1-6]$` entry (12/12), and job
`f3pkamPE9WjR` passed every `^Canopy_Test_(TreeBuilder|MultiSolve)_MPI_HIP_np_[1-4]$`
entry (8/8). The runs include `TreeBuilder.completeOctantsTile` (8 children
per internal cell, an exact leaf-volume sum, 10⁴ root descents on two draws)
and `TreeBuilder.completeOctantsOffDirection`. `MultiSolve.AutoMaintain_CompleteOctants`
passed at `AutoMaintain`'s bounds; on HIP its `max_pos_rel` equals
`AutoMaintain`'s to about 1e-14 relative. Replay job `f3pkXxBS33ps`
(`--complete-octants 1`, commit `694c1d2`) ran with every launch at rc 0:
`REPLAY_SETUP` on level 2001 reports 37,793 cells, 33,069 leaves and
`empty_leaves=14180`, the replica's counts. Same-binary job `f3pkbrYyng2b`
(`--complete-octants 0`) reproduces T1's sequence, cell counts and medians. The
overhead table is in the log's `## T2`. It exceeds T1's
`comm_plan_build + dn_build_ilist + repartition` at np 1 and at np 4 (R3).

### T3 — Keep the device interaction list when the topology is unchanged — **DONE**

**Depends on:** T1.

**Fill in:**

- `src/Canopy_DownwardSweep.hpp`: `enum class TopologyChange { None, Changed }`,
  and `setup( upward_sweep, num_local_particles, TopologyChange )`.
  `Changed` behaves as `setup` does today. `None` refreshes everything `setup`
  sets except the device interaction-list views and the dirty flag, which it
  leaves as they are.
- Callers of `DownwardSweep::setup`, each passing its tag:
  - `src/Canopy_Solver.hpp:795` (`_full_setup`: `Changed`);
  - `:843` (`_finish_topology_change`: `Changed`);
  - `:875` (`_finish_topology_stable`: `None`);
  - the 13 test calls: `tstDownwardSweep.hpp` 10 (`:174, 265, 365, 505,
    673, 1024, 1241, 1963`, and `host_path`/`hash_path` at `:1435, 1596`),
    `tstFarFieldContract.hpp` 2 (`:349, 1028`) and `tstSingleSolve.hpp` 1
    (`:160`). The matches of `grep -rnE 'downward[a-z_]*\.setup\(' tests/`
    in `tstCartesianTaylorSolve.hpp` and `tstLaplaceSolve.hpp` are comments.
  The tag has no default, so the compiler finds any missed caller.
- `tests/tstDownwardSweep.hpp`, `tests/tstMultiSolve.hpp`: the cases below.

**Removes:** nothing. The two-argument `setup` is replaced, not kept beside
the new one.

**Reference:**

- `src/Canopy_DownwardSweep.hpp:1510-1639` (`setup`) and `:1642` (the list
  build);
- the inputs argument in Approach, "Keeping the device interaction list".

**Exit criterion:**

- A `MultiSolve` case runs `StableTree_Migrate`'s configuration and reads
  `solver.downward().interaction_list_build_count()`: the count does not rise
  across any `migrate()` whose cell list is unchanged.
- The final state matches a twin run with the list forced dirty after every
  migrate, bit for bit on SERIAL and within `StableTree_Migrate`'s existing
  bounds on HIP.
- In the same test, a `rebalance()` raises the count by one (the failure
  direction).
- Run with:

  ```bash
  ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|MultiSolve|CartesianTaylorSolve)_MPI_SERIAL_np_[1-6]$'
  ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|MultiSolve|CartesianTaylorSolve)_MPI_HIP_np_[1-4]$'
  ```

**Met.** At commit `5bd8c7e`, job `f3pkyTarG96w` passed every
`^Canopy_Test_(DownwardSweep|MultiSolve|CartesianTaylorSolve)_MPI_SERIAL_np_[1-6]$`
entry (18/18), and job `f3pm6AagWTm9` passed every
`..._MPI_HIP_np_[1-4]$` entry (12/12), including the unchanged caching tests.
`MultiSolve.StableTree_Migrate_KeepsInteractionList` ran at every rank count.
The build count did not rise across any stable `migrate()`: one build in total
at np 1–4 and 6. At np 5 one `migrate()` falls back to the topology-change path
(`keys_changed` 5), and that one raised the count by one. The twin, with its
list forced dirty after every migrate, built 6 times. The final positions, velocities
and last-solve gradients were bit for bit equal on SERIAL at np 1–6. On HIP
the largest relative differences were 6.0e-17 (position), 1.3e-15 (velocity)
and 6.3e-15 (gradient), against bounds of 6.8e-9 and 1.9e-5. The `rebalance()`
that follows raised the count by exactly one at every rank count.
`DownwardSweepCaching.setupTopologyNoneKeepsList` passed on both backends.

### T4 — `TreeBuilder::rebin`: bin particles into the existing tree on the device — **DONE**

**Depends on:** T2.

**Fill in:** `src/Canopy_TreeBuilder.hpp`:

- Device mirrors of the cell list, built at the end of `build()` and reused:
  centre, half-width, `is_leaf`, and a child-index table (`int[8]` per cell,
  −1 for a missing child).
- `template <class PositionType> RebinResult rebin( PositionType positions, int num_local_particles )`:
  - descends every particle on the execution space and writes
    `particle_keys()`;
  - all-reduces a dense per-leaf count array into each leaf's
    `global_count`;
  - returns `{ long long strays, int max_leaf_count }`, both global.
  - A stray keeps `ROOT_KEY` and counts in `strays`. It is never assigned to
    another leaf.
- A `TIMER_MAINT_REBIN` constant in `src/Canopy_Profiling.hpp`.

**Removes:** nothing. `update()` and `reassign_all_particle_keys` keep their
callers (`examples/01_development`, `tests/tstTreeBuilder.hpp:230`).

**Reference:** `which_octant`'s tie rule, `>=` goes to the upper child
(`src/Canopy_TreeBuilder.hpp:466-478`). The descent must use it so that
`rebin` and `build` agree on boundary points.

**Exit criterion:** new `TreeBuilder` cases at np 1–6 SERIAL and np 1–4 HIP:

- on an unmoved particle set, `rebin` reproduces `build()`'s `particle_keys()`
  and leaf counts exactly, with or without complete octants;
- after a displacement of 0.1 of the finest cell width, `strays == 0` with
  complete octants, and `strays > 0` on a fixture that moves particles into a
  pruned octant without them (the failure direction);
- `max_leaf_count` equals the brute-force maximum.

  ```bash
  ctest --output-on-failure -R '^Canopy_Test_TreeBuilder_MPI_SERIAL_np_[1-6]$'
  ctest --output-on-failure -R '^Canopy_Test_TreeBuilder_MPI_HIP_np_[1-4]$'
  ```

**Met.** At commit `98d1603`, job `f3pmD44CnQ7H` passed every
`^Canopy_Test_TreeBuilder_MPI_SERIAL_np_[1-6]$` entry (6/6), and job
`f3pmDhjW1mfd` passed every `^Canopy_Test_TreeBuilder_MPI_HIP_np_[1-4]$` entry
(4/4). Both were built from clean objects, and both trees were clean. The new
cases `rebinUnmoved`, `rebinDisplaced` and `rebinStrays` are OK at every rank
count, and the `[t4-rebin]` lines are identical on the two backends. Unmoved,
on both draws with and without complete octants: `key_differ 0`, `cell_differ 0`,
`strays 0`, and `max_leaf_count` equals both `build()`'s largest leaf and the
brute-force maximum (31/32 on the clustered draw, 8 on the two-scale draw).
Displaced by 0.1 of the finest leaf width (2.3e-4 to 9.4e-4), with complete
octants: `strays 0`, while 48–422 particles changed leaf. `max_leaf_count` is
31–34 on the clustered draw and 8–9 on the two-scale draw, equal to the
brute-force maximum every time, and every leaf count and key matched the host
descent. In the failure direction, without complete octants, `strays` equals
np at every rank count (1–6 SERIAL, 1–4 HIP), and each moved particle's key
is `ROOT_KEY`.

### T5 — `MaintainPolicy::AdmissibleTopology` in `auto_maintain` — **DONE**

**Depends on:** T3, T4.

**Fill in:**

- `src/Canopy_Solver.hpp`:
  - `enum class MaintainPolicy { ExactTopology, AdmissibleTopology }`;
  - the `FmmConfig` fields `maintain_policy`, `max_leaf_occupancy_factor` and
    `rebalance_imbalance_tolerance`, and the constructor refusals (Conventions);
  - the admissible branch of `auto_maintain`, per Approach, "Admissibility",
    using `rebin`, `redistribute`, sort, and the sweep setups with
    `TopologyChange::None`;
  - `MaintenanceReport` filled for both policies;
  - `TIMER_MAINT_ADMISSIBILITY` around steps 2–3, and `TIMER_MAINT_REBIN`
    around each `rebin` call.
- `src/Canopy_TreeBuilder.hpp`: `balance()` keeps complete octants. With
  `complete_octants` set, `refine_leaves_occupied` (`:1334`, called from
  `balance()` at `:1303`) emits all eight children of every refined leaf, an
  empty one as a leaf with `global_count = 0`; without it, only occupied
  children, as now. A refined empty leaf then gets eight empty children
  rather than none.
- `tests/tstTreeBuilder.hpp`: a balance + `complete_octants` case.
- `tests/tstMultiSolve.hpp`: an `AutoAdmissible` case.
- `examples/06_maintain_replay/maintain_replay.cpp`: the `--maintain-policy`,
  `--max-leaf-occupancy-factor` and `--rebalance-imbalance-tolerance` flags.
- `README.md`: the three rows; the three flags in the replay example's
  arguments; the `ncrit_tol` row rewritten to "Coarsening
  hysteresis of `TreeBuilder::update()`; not read by `Solver`"; the
  `auto_maintain` paragraph describing both policies; the
  `tree_balance_max_level_delta` row's sentence on balancing with
  `complete_octants` rewritten to say balancing keeps complete octants.

**Removes:** the README Known Issues entry "Tree balancing does not keep
complete octants" (`README.md:744-755`).

**Reference:**

- `src/Canopy_Solver.hpp:517-636` (`auto_maintain`), `:856-879`
  (`_finish_topology_stable`);
- `src/Canopy_TreeBuilder.hpp:1223-1330` (`balance()`), `:1334`
  (`refine_leaves_occupied`); progress log `## T2`, the audit's `balance()`
  bullet;
- `tests/tstMultiSolve.hpp:1489-1513` (`AutoRebalance`, the model for the new
  case and its probe bound).

**Exit criterion:**

- `MultiSolve.AutoAdmissible` passes at np 1–6 SERIAL and np 1–4 HIP. It runs
  `AutoRebalance`'s configuration with `AdmissibleTopology`,
  `complete_octants` and a factor of 2.0, and its own per-step probe bound:
  measured × 2, and no looser than `AutoRebalance`'s `1.9e-6`.
  - It asserts Migrate > 0 with `reason == None`, and
    `interaction_list_build_count` unchanged across those Migrates.
  - A second arm with `max_leaf_occupancy_factor` just above 1 (1.0001)
    asserts Rebalance > 0 with `reason == LeafOccupancy`, the failure
    direction.
- The constructor refusals throw `std::invalid_argument` naming the field, one
  case each.
- A new `TreeBuilder` case builds with `tree_balance_max_level_delta` 1 and
  `complete_octants` on a draw where the balance refines at least one leaf
  (`balance_stats().cells_added > 0`): every internal cell has exactly 8
  children and the leaves tile the root cube, as in
  `completeOctantsTile`. With `complete_octants` off on the same draw, the
  balanced cell list is equal key for key to the list the unchanged code
  builds, and holds no empty leaf (the off direction).
- `MultiSolve`'s existing cases pass unchanged.

  ```bash
  ctest --output-on-failure -R '^Canopy_Test_(MultiSolve|TreeBuilder|DownwardSweep)_MPI_SERIAL_np_[1-6]$'
  ctest --output-on-failure -R '^Canopy_Test_(MultiSolve|TreeBuilder|DownwardSweep)_MPI_HIP_np_[1-4]$'
  ```

**Met.** At commit `13768da`, with all six gate targets rebuilt from clean
objects, job `f3pmoonVEMSX` passed every
`^Canopy_Test_(MultiSolve|TreeBuilder|DownwardSweep)_MPI_SERIAL_np_[1-6]$`
entry (18/18), and job `f3pmrHHvvD6P` passed every `..._MPI_HIP_np_[1-4]$`
entry (12/12). In `MultiSolve.AutoAdmissible`'s factor-2.0 arm, Migrate occurred
with `reason == None` at every rank count: 4 Migrates at np 1, 1 at np 2–6.
`interaction_list_build_count` did not change across any of them, rose by
exactly one across every Rebalance and Rebuild, and `strays` was 0 on every
non-Rebuild step. The 1.0001 arm gave Rebalance with `reason ==
LeafOccupancy` at every rank count, which is the failure direction. The probe
maximum was 9.509e-7 (np 3, both backends), under the bound of
9.509e-7 × 2 = 1.9e-6. The three refusal cases (`RefuseAdmissibleWithoutCompleteOctants`,
`RefuseOccupancyFactorNotAboveOne`, `RefuseNegativeImbalanceTolerance`) are
OK at every rank count. `TreeBuilder.completeOctantsBalance` is OK at every
rank count. In its on direction, the balance refines on draw 1 (744–840 cells
added), every internal cell has 8 children, the leaves tile the root cube, and
an unmoved `rebin` finds 0 strays. In its off direction, the balanced list
with `complete_octants` omitted equals the one with explicit `false` key for
key, with no empty cell. The existing `MultiSolve` cases pass unchanged, and
the README Known Issue is gone.

### T6 — Measure on the replay and choose the default policy — **NOT STARTED**

**Depends on:** T5.

**Fill in:** `src/Canopy_Solver.hpp` (the defaults, only if they change);
`README.md` (the rows and the measured reason).

**Do:**

1. Run T1's job with `--maintain-policy admissible --complete-octants` at
   np 1 and np 4 on `dense/` and `sparse/`. Add np 16 (4 nodes, pdebug,
   `-t 15m`) on `dense/`.
2. Log per run:
   - the action and reason sequence;
   - the evaluations between Rebalances;
   - the per-evaluation medians of T1's keys, plus `maint_rebin` and
     `maint_admissibility`, against T1's baseline.
3. Check one solve's field against the `ExactTopology` run at the same level.
   Max relative difference of the gradient over all particles, which must be
   within the basis's expected truncation (θ^(p+1) = 0.3⁴ ≈ 8.1e-3 relative to
   field scale) and is logged.
4. Make `AdmissibleTopology` with `complete_octants` the default **iff** the
   median whole-evaluation time (maintain + solve) at np 1 and np 4 is lower
   than T1's. Otherwise leave the defaults and log the arithmetic. Either is a
   successful outcome. If the default changes, re-run T5's gate and record the
   measured deviations of every `MultiSolve` case before and after (R5).

**Exit criterion:**

- The log's `## T6` has the per-run table and the decision with its
  arithmetic.
- On `dense/` under `AdmissibleTopology`, at most one Rebalance occurs in the
  12 evaluations after setup. The frozen-tree replica predicts zero: largest
  leaf 79 ≤ 128, no stray with complete octants.
- `ExactTopology` on the same data still gives 12 Rebalances. That is the
  failure direction, showing the comparison is between two different paths.
- `README.md` states the defaults and the measured reason.

## Known risks

**R1 — A consumer mishandles a zero-particle leaf.** It presents as a crash,
an MPI truncation, or a wrong field, only with `complete_octants`. Likely
places:

- a P2M or P2P range computed from a leaf's particle offsets;
- a ParMETIS graph with zero-weight vertices (`vwgt`,
  `src/Canopy_TreePartitioner.hpp:554`);
- the ownership vote for a cell with no voting descendant.

T2's audit names each. Distinguish it from a defect in `rebin` by running T2's
tests (no `rebin`) first.

**R2 — The interaction list is reused when it should not be.** It presents as
a wrong field after a Migrate that kept the list, with nothing raised. T3's
bit-for-bit twin comparison catches it on SERIAL. If it appears only on HIP,
compare the cell-index order of the two cell lists before suspecting the
kernels.

**R3 — Empty leaves cost more than the reuse saves.** M2L and P2P lists grow
with 1.75× the leaves. It presents as T2's overhead numbers approaching T1's
`comm_plan_build + dn_build_ilist + repartition`. If so:

- filter empty-source pairs out of the device CSR at build time, which needs
  a list rebuild whenever a leaf changes between empty and occupied;
- or complete only the octants adjacent to an occupied leaf.

Either is a new task, not a change folded into T5. R3 holds on the replay
(progress log `## T2`, Overhead). T5 implements the policy without a
mitigation, since neither mitigation changes the policy logic. Whether to add
a mitigation task is decided after T5 and before T6, from the kept path's
measured cost.

**R4 — Load imbalance drifts while the partition is kept.** It presents as
growing `p2p_total` max/mean and solve time across a long kept run, without a
Rebalance. `rebalance_imbalance_tolerance` bounds particle counts, not P2P
work. If the replay shows solve-time imbalance growing while the particle
imbalance stays under tolerance, log it; a work-based trigger is a follow-up.

**R5 — A default change moves pinned test bounds.** A different tree is a
different set of M2L and P2P pairs. If T6 changes the default, every
`MultiSolve` and `CartesianTaylorSolve` bound is a pinned constant that can
absorb a real degradation, so T6 records the measured deviations before and
after.

**R6 — The replay driver's configuration differs from the trajectory's.** It
presents as T1's `keys_changed` sequence not matching the replica's. The
replica's assumptions are in its docstring: balance off, quantized root, all
six tolerances 0.1, `ncrit` 64, `max_depth` 10. Match those before reading any
timing.
