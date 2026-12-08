# Cheap maintenance for slowly moving particles

**Status:** COMPLETE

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
- A communication plan over complete octants can leave out every pair that
  names an empty leaf touching no occupied leaf
  (`EmptyLeafPairs::NearOccupied`, T5b). A plan reused across a maintenance
  call stays valid while every occupied leaf is live in it.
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
- Skipping empty live cells inside the M2L and P2P kernels (an occupancy mask
  over a fixed list). Empty live leaves contribute exact zeros; T5b measures
  what they cost.
- A live set that changes between plan builds. Changing it means rebuilding
  the plan and the interaction list, which the kept path exists to avoid.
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
   `max_leaf_occupancy_factor × ncrit` → Rebalance. Then, under
   `EmptyLeafPairs::NearOccupied`, an occupied leaf outside the plan's live
   set → Rebalance (T5b).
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
wasted work. On the replay it costs more than the reuse saves (progress log
`## T2`, Overhead): 3.1× the M2L pairs and 4.9× the P2P pairs. The live cells
below remove most of it.

### Live cells

A **live** cell is one the communication plan's traversal visits:

- an occupied leaf (`global_count > 0`);
- an empty leaf that touches an occupied leaf, by a face, an edge or a
  corner (closed cubes);
- an internal cell with a live child.

With `EmptyLeafPairs::NearOccupied` the plan computes the live set from the
cell list at `build()`, keeps it, and its traversal pushes no pair that names
a non-live cell. A pruned pair is never classified, never takes an operator
column, never reaches the per-pair M2L fallback and never enters P2P or the
ghost exchange. With `EmptyLeafPairs::All` (the default) every cell is live and
the plan is the plan the traversal builds without the mask.

Why the pairs between occupied cells are unchanged: with balancing off,
complete octants add only empty leaf children to cells the build already
splits. Every occupied cell keeps its `is_leaf`, centre and half-width, and the
traversal's decision for a pair (`mac_satisfied`, the leaf test, the split rule,
`src/Canopy_CommunicationPlan.hpp:1294-1322`) reads only those. So the pairs
between two occupied cells are, key for key, those of the tree without empty
leaves, and the pairs a live set adds are pairs with an empty halo leaf.
Touching cells always fail the MAC, so a halo leaf's pairs with its occupied
neighbours are P2P pairs, between cells of similar depth.

Why a one-cell halo: a particle that leaves an occupied leaf enters a cell
touching it, unless it crosses that whole cell in one evaluation. So a 0→1
flip in a touching cell finds the cell's pairs already in the plan, and a 1→0
flip leaves pairs that add zeros. Neither changes the plan. The touching
search is the lattice walk `balance()` already does
(`src/Canopy_TreeBuilder.hpp:1239-1280`): from each leaf to the first existing
cell up each of its 26 neighbours' ancestry. That finds every touching pair
from its deeper side.

The plan is valid for the current positions while every occupied leaf is live
in the plan's set. Every path that reuses a plan checks it: the admissible
branch after the first `rebin`, and `migrate()` and the `ExactTopology` Migrate
path after their comparison `build()`, which recomputes counts but not the
plan. A failure is a Rebalance with reason `OutsideLiveSet`. The plan keeps
its own copy of the live set because `_finish_topology_stable` rebuilds the
tree's counts before the plan is used again.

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
  `RankImbalance`, `OutsideLiveSet`, or `None` for a Migrate;
- `keys_changed`: the symmetric difference, `ExactTopology` only, else −1;
- `strays`: −1 when not computed;
- `max_leaf_count`;
- `rank_imbalance`;
- `num_cells`, `num_leaves`, `num_empty_leaves`;
- `occupied_outside_live`: occupied leaves outside the reused plan's live set
  (T5b), −1 when no plan was reused;
- `num_pruned_leaves`: leaves outside the current plan's live set (T5b).

Today these numbers exist only in a profiling-build stderr line that reporting
can switch off (`[Canopy diag] auto_maintain`, `src/Canopy_Solver.hpp:499-590`). Tests and the
replay driver read the report instead.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| New `FmmConfig` fields carry a default, a units/range comment, and a README "Constructor" table row in the same commit: `maintain_policy` (default `MaintainPolicy::ExactTopology`), `complete_octants` (default `false`), `max_leaf_occupancy_factor` (default `2.0`, dimensionless, `> 1`), `rebalance_imbalance_tolerance` (default `0.10`, dimensionless, `>= 0`), `empty_leaf_pairs` (default `EmptyLeafPairs::All`) | CLAUDE.md keep-README-in-sync; a default keeps every existing caller's tree and actions bit for bit | `grep -n 'maintain_policy\|complete_octants\|max_leaf_occupancy_factor\|rebalance_imbalance_tolerance\|empty_leaf_pairs' src/Canopy_Solver.hpp README.md` shows each in both |
| Policy and topology tags are `enum class` (`MaintainPolicy`, `TopologyChange`, `MaintenanceReport::Reason`, `EmptyLeafPairs`), never `bool` parameters | Readable call sites; no swapped-bool bugs | by reading the diff's signatures |
| Invalid configuration throws `std::invalid_argument` from the `Solver` or `TreeBuilder` constructor, naming the field: `AdmissibleTopology` without `complete_octants`, `max_leaf_occupancy_factor <= 1`, a negative `rebalance_imbalance_tolerance`, `EmptyLeafPairs::NearOccupied` without `complete_octants` | Fail loudly; a policy that silently degrades to Rebalance every evaluation looks like it works, and a pruning mode with nothing to prune looks like it was measured | a test per refusal (T2, T5, T5b) |
| With every new field at its default, the tree, the actions and the solve are identical to today's | Existing users and the pinned test bounds | T2's and T5's off-direction checks: cell list equal key for key, `MultiSolve` passes unchanged |
| `rebin` runs on the execution space: device descent over device copies of the cell arrays, no per-particle host loop | `reassign_all_particle_keys` is a host walk (`src/Canopy_TreeBuilder.hpp:585-681`); a host O(N · depth) loop per evaluation would eat the saving | `grep -n 'HostSpace\|create_mirror' ` in the `rebin` body shows only the per-leaf count reduction |
| Every rank makes every collective in `auto_maintain` and `rebin` in the same order; each admissibility decision is made from all-reduced values, so every rank takes the same branch | A rank-local branch around a collective deadlocks at rank counts the tests may miss | by reading; tests at np 1–6 |
| Leaf global counts after `rebin` come from one `MPI_Allreduce` over a dense per-leaf array indexed by the replicated cell list | The cell list is identical on every rank (`src/Canopy_TreePartitioner.hpp:386-389`), so a dense index needs no key exchange | by reading |
| Kernels use `KOKKOS_LAMBDA` and capture locals, never `this` | Implicit `this` faults on HIP | `grep -n 'KOKKOS_LAMBDA\|KOKKOS_CLASS_LAMBDA'` in the diff; HIP test run |
| Device Views made by `rebin` are members allocated at build time and reused across calls, labelled | No allocation per evaluation | by reading |
| Fence before any host read of a device result and before handing a device buffer to MPI | MI300A unified memory still needs the fence (`src/Canopy_Solver.hpp:476-481`) | by reading |
| New timers are `Canopy::Profiling::TIMER_*` constants (`maint_rebin`, `maint_admissibility`, `commplan_live_set`) in `src/Canopy_Profiling.hpp`, beside `TIMER_MAINT_*` and `TIMER_COMMPLAN_*` | One key registry; the replay driver prints all keys | `grep -n maint_rebin src/Canopy_Profiling.hpp` |
| Tests: TreeBuilder cases in `tests/tstTreeBuilder.hpp`, CommunicationPlan cases in `tests/tstCommunicationPlan.hpp`, DownwardSweep cases in `tests/tstDownwardSweep.hpp`, policy cases in `tests/tstMultiSolve.hpp`; no new stem | The existing stems are already registered at the right labels and rank counts (`tests/CMakeLists.txt:47-71`) | `git diff --stat tests/CMakeLists.txt` is empty |
| Build only named targets in `build-tuolumne/`; run ctest with anchored regexes | CLAUDE.md "Builds" and "Tests" | the log's commands |
| Comments describe the code as it is; no history | CLAUDE.md | `grep -niE 'previously|used to|no longer|now ' ` on the diff's comment lines |
| Every path that reuses a communication plan across a maintenance call checks `occupied_leaves_outside_live` before reusing it, and the indexed and hash-driven traversals apply the same live mask | A reused plan missing an occupied leaf's pairs gives a wrong field with nothing raised (R7) | `grep -n '_finish_topology_stable\|_sort_and_setup_kept' src/Canopy_Solver.hpp`: each call site is preceded by the check; `testIndexedMatchesLegacy` under `NearOccupied` |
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
- **The communication plan reads `global_count` under
  `EmptyLeafPairs::NearOccupied`.** With `All` it reads keys, geometry and
  owners only. Under `NearOccupied` the plan depends on which leaves were
  occupied at its build, and its reuse is checked against the current counts.
- **The replay driver is an example, not a test.** It reads data from a lustre
  path that CI does not have.

## Current state

- T1–T6 are DONE and reviewed, and the sweep passed (progress log
  `## Sweep`). `MaintenanceReport`,
  `complete_octants` (`build()` and `balance()`), `TopologyChange`,
  `TreeBuilder::rebin`, `MaintainPolicy::AdmissibleTopology`,
  `EmptyLeafPairs` with the communication plan's live set, and
  `Reason::OutsideLiveSet` exist. The defaults stay `ExactTopology`,
  `complete_octants = false` and `EmptyLeafPairs::All`. On the replay,
  admissible + near-occupied is slower at np 1 (1735 vs 1578 ms per
  evaluation) and faster only at np 4 (689 vs 706 ms), so T6's rule kept
  them. README states this (progress log `## T6`).
- The replay driver writes and compares the gradient at one level
  (`--gradient-out-level`, `--gradient-out`, `--gradient-ref`,
  `REPLAY_FIELD`).
- Under `ExactTopology`, `auto_maintain` rebalances on any key change, which
  is every evaluation on the recorded trajectory (Problem).
- Under `EmptyLeafPairs::All` the communication plan's traversal visits
  every cell, including every empty leaf of a complete-octant tree, and reads
  no `global_count`. Under `NearOccupied` it skips cells outside the live set.
  On the replay that prunes only 163 of 14,180 empty leaves, so R3's
  overhead largely remains (progress log `## T5b`).
- The replay driver prints the per-pair M2L fallback count and its split by
  reason (`m2l_fallback=`, `fb_range=`, `fb_cap=`). On `dense/` every fallback
  is a range-guard refusal: 90,338 pairs without complete octants, 1,128,546
  with them (progress log `## T5b`).
- `TreeBuilder::update()` and `reassign_all_particle_keys` exist, host-only,
  and `Solver` uses neither.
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

### T5b — Live cells: prune pairs of empty leaves that touch no occupied leaf — **DONE**

**Depends on:** T5.

**Fill in:**

- `src/Canopy_TreeBuilder.hpp`: the touching-leaf walk in `balance()`
  (`:1239-1280`) factored into a free function template beside
  `key_to_lattice` (`:85-96`) and `lattice_to_key` (`:98-109`), taking a leaf and a key lookup (a callable
  returning a `const CellInfo*` or `nullptr`) and calling `f( const CellInfo&
  neighbour )` for every existing leaf at the same or a shallower depth that
  touches it. `balance()` calls it; its marked set is unchanged.
- `src/Canopy_CommunicationPlan.hpp`:
  - `enum class EmptyLeafPairs { All, NearOccupied }`;
  - `set_empty_leaf_pairs( EmptyLeafPairs )` and its getter, beside
    `set_indexed_build` (`:198-204`);
  - in `build()` (`:1426-1507`), after the index tables, a
    `TIMER_COMMPLAN_LIVE_SET` scope that fills `std::vector<char> _live`,
    indexed like `cells`, per Approach "Live cells" (all 1 under `All`);
  - both traversals skip any pushed pair whose either cell has `_live == 0`,
    in the self-pair children loop and in both split loops (`:655-680`,
    `:699-718` hash-driven; `:1272-1292`, `:1306-1322` indexed);
  - `long long occupied_leaves_outside_live( const std::vector<CellInfo>&
    cells ) const`: leaves with `global_count > 0` and `_live == 0`. Throws
    `std::logic_error` if `cells.size()` differs from `_live.size()`. The cell
    list is replicated and the counts global, so it needs no collective.
  - `int num_pruned_leaves() const`;
  - `const std::vector<char>& live_cells() const`, indexed like the `cells`
    passed to `build()`, every entry 1 under `All` (the tests classify leaves
    and pick a pruned one through it).
- `src/Canopy_Profiling.hpp`: `TIMER_COMMPLAN_LIVE_SET`
  (`"commplan_live_set"`), beside `TIMER_COMMPLAN_DTT_TRAVERSAL` (`:131`), and
  its row in the comm-plan timer table (`:336-345`).
- `src/Canopy_Solver.hpp`:
  - `FmmConfig::empty_leaf_pairs` (default `EmptyLeafPairs::All`), passed to
    `_comm_plan.set_empty_leaf_pairs` beside `set_indexed_build` (`:367`), and
    the refusal of `NearOccupied` without `complete_octants`;
  - `Reason::OutsideLiveSet`, and the report fields `occupied_outside_live`
    and `num_pruned_leaves` (Approach, "The report"), filled by
    `_fill_report`;
  - the check before each plan reuse:
    - `_auto_maintain_admissible` (`:815-860`): after the occupancy test,
      before `redistribute`;
    - `migrate()` (`:469-511`) and the `ExactTopology` stable path (`:688-700`):
      after `_count_key_changes` returns 0. A failure takes the
      `_finish_topology_change` branch with `keys_changed` 0.
- `examples/06_maintain_replay/maintain_replay.cpp`:
  - `--empty-leaf-pairs all|near-occupied`, printed on `REPLAY_CONFIG`;
  - `OutsideLiveSet` in `reason_name` (`:114-125`);
  - on `REPLAY_SETUP` and `REPLAY` (`print_report`, `:524-549`): `outside_live=`,
    `pruned_leaves=`, and `m2l_fallback=`, `fb_range=`, `fb_cap=`, each summed
    over ranks from the `DownwardSweep` accessors after the solve.
- `scripts/tuolumne/run_maintain_replay_live.flux`: 1 node, pdebug,
  `# flux: --time-limit=15m`, the HIP `maintain_replay` on `dense/`, one log
  per launch:
  1. np 1, `--complete-octants 0`;
  2. np 1, `--complete-octants 1 --empty-leaf-pairs all`;
  3. np 1, `--complete-octants 1 --empty-leaf-pairs near-occupied`;
  4. np 4, `--complete-octants 1 --empty-leaf-pairs near-occupied`;
  5. np 4, `--complete-octants 1 --empty-leaf-pairs near-occupied
     --maintain-policy admissible`.
- `tests/tstCommunicationPlan.hpp`, `tests/tstMultiSolve.hpp`: the cases in
  the exit criterion.
- `README.md`: the `empty_leaf_pairs` row; `OutsideLiveSet`,
  `occupied_outside_live` and `num_pruned_leaves` in the report table; the
  flag in the replay example's arguments; the `complete_octants` row's
  sentence on added pairs points to `empty_leaf_pairs`.

**Removes:** nothing.

**Reference:**

- Approach, "Live cells";
- `src/Canopy_CommunicationPlan.hpp:1135-1164`
  (`compute_subtree_relevance_indexed`, the existing per-cell traversal mask
  this one sits beside);
- `tests/tstCommunicationPlan.hpp:597` (`testIndexedMatchesLegacy`);
- `tests/tstMultiSolve.hpp:1578-1670` (`testAutoAdmissibleArm`,
  `AutoAdmissible`), `:1684-1730` (`expectSolverRefuses`, `admissibleConfig`,
  the refusal cases).

**Do:**

1. Add the fallback fields to the replay first, and run launches 1 and 2 of
   the script with them before the live set exists. Log the fallback
   breakdown at level 2001 for both: which reason, range guard or count cap,
   carries the complete-octant growth.
2. Implement, then run the gate and the whole script.

**Exit criterion:**

- New `CommunicationPlan` cases, on a complete-octant tree with balancing off,
  at np 1–6 SERIAL and np 1–4 HIP:
  - `liveSetHalo`: every live empty leaf touches an occupied leaf, every
    pruned leaf touches none (brute force over all leaf pairs on the integer
    lattice), and `num_pruned_leaves() > 0`;
  - `liveSetKeepsOccupiedPairs`: the M2L and P2P (target key, source key)
    pairs of the `NearOccupied` plan whose cells are both occupied equal, as
    sets, the pairs of an `All` plan on the tree built from the same particles
    without complete octants. No `NearOccupied` pair names a pruned cell. The
    `All` plan on the complete tree has pairs naming a pruned cell (the off
    direction: the two plans differ);
  - `liveSetIndexedMatchesLegacy`: under `NearOccupied`, the indexed and the
    hash-driven builds give equal plans;
  - `occupiedOutsideLive`: 0 on the unmoved particles; 1 after rank 0 moves
    one particle to the centre of a pruned leaf and `rebin` runs (the failure
    direction); 0 for the same move under `All`.
- New `MultiSolve` cases at np 1–6 SERIAL and np 1–4 HIP:
  - `AutoAdmissible_NearOccupied`: `testAutoAdmissibleArm`'s factor-2.0
    configuration with `NearOccupied`. Migrate > 0 with `reason == None`,
    `interaction_list_build_count` flat across each Migrate, the probe within
    `AutoAdmissible`'s `1.9e-6`. The first solve's gradient differs from the
    same configuration's under `All` by at most 1e-12 relative, per particle
    (pruned pairs contribute exact zeros). That configuration prunes no leaf
    at setup at any rank count, so by the user's decision (progress log
    `## T5b`) `OutsideLiveSet_Rebalances` asserts the same 1e-12 first-solve
    comparison on its two-blob draw, which prunes at every rank count.
  - `OutsideLiveSet_Rebalances`: after `setup` under `AdmissibleTopology` and
    `NearOccupied`, rank 0 moves one particle to the centre of a pruned leaf
    (from `solver.comm_plan()` and `solver.builder().cells()`), and
    `auto_maintain` returns Rebalance with `reason == OutsideLiveSet` and
    `occupied_outside_live == 1`. The same move under `All` does not give
    `OutsideLiveSet`.
  - `RefuseNearOccupiedWithoutCompleteOctants`.
- The existing `CommunicationPlan`, `MultiSolve` and `DownwardSweep` cases
  pass unchanged:

  ```bash
  ctest --output-on-failure -R '^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_SERIAL_np_[1-6]$'
  ctest --output-on-failure -R '^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_HIP_np_[1-4]$'
  ```

- `run_maintain_replay_live.flux` exits 0 with every launch at rc 0.
  Launches 1 and 2 reproduce `## T2`'s pair counts (8,025,660 / 4,401,415 and
  24,867,632 / 21,690,419). The log's `## T5b` records, for every launch, the
  level-2001 pairs, fallback breakdown, `pruned_leaves`, and the medians of
  `m2l_kernel`, `p2p_total`, `comm_plan_build`, `dn_build_ilist` and
  `commplan_live_set`, against `## T2`, and launch 5's action and reason
  sequence.

**Met.** At commit `e81b828`, with every gate target rebuilt from clean
objects, job `f3pnVPqfPwmZ` passed every
`^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_SERIAL_np_[1-6]$`
entry (18/18). Job `f3pnXSy1iqGs` passed every `..._MPI_HIP_np_[1-4]$` entry
(12/12).
- `liveSetHalo` matched the brute force, with 1–6 pruned leaves at np 1–6.
- `liveSetKeepsOccupiedPairs` found the occupied-pair sets equal exactly, for
  M2L and for P2P, and no NearOccupied pair naming a pruned cell. The `All`
  plan named pruned cells in 99–1,532 pairs.
- `liveSetIndexedMatchesLegacy` and `occupiedOutsideLive` (0, then 1 after
  the move; 0 under `All`) passed.
- `AutoAdmissible_NearOccupied` passed. It kept the tree as `AutoAdmissible`
  does, with the build count flat across each Migrate and the probe under
  1.9e-6, and its first-solve difference was at most 1.6e-15. Its fixture
  prunes no leaf at setup at any rank count.
- `OutsideLiveSet_Rebalances` passed on its two-blob draw (43–80 pruned
  leaves). It asserts the 1e-12 first-solve comparison there (measured at
  most 1.3e-15), and the move gives Rebalance / `OutsideLiveSet` /
  `occupied_outside_live` 1 under NearOccupied and Migrate under `All`.
- `RefuseNearOccupiedWithoutCompleteOctants` passed.

Job `f3pnNapk2jU3` (commit `ca3efdd`; later commits change tests only) ran
`run_maintain_replay_live.flux` with every launch at rc 0. Launches 1 and 2
reproduced `## T2`'s level-2001 pairs exactly. Launch 5 kept the tree for all
12 evaluations (Migrate / None, `outside_live` 0). The log's `## T5b` records
the per-launch table, the fallback breakdown (all range guard), and the
finding that live cells prune only 163 of 14,180 empty leaves on the replay,
so R3's residual holds.

### T6 — Measure on the replay and choose the default policy — **DONE**

**Depends on:** T5b.

**Fill in:**

- `examples/06_maintain_replay/maintain_replay.cpp`: the gradient flags.
  - `--gradient-out-level L --gradient-out FILE`: after the solve at level
    `L`, rank 0 gathers every particle's `solver.gradient()` entries
    (`src/Canopy_Solver.hpp:768`) by its `Row` member and writes them to
    `FILE` as f64, row-major, rows in `Row` order.
  - `--gradient-ref FILE`: after the solve at the same level, reads `FILE`
    and prints one rank-0 line
    `REPLAY_FIELD level=<L> max_abs_diff=<d> field_scale=<s> rel=<d/s>`.
    `field_scale` is the largest per-particle 2-norm of the reference's
    gradient entries, and `max_abs_diff` the largest per-particle 2-norm of
    the difference.
- `scripts/tuolumne/`: the job scripts for Do step 1, a 1-node script and a
  4-node one for np 16.
- `README.md`: the two flags in the replay example's usage block; the default
  rows and the measured reason.
- `src/Canopy_Solver.hpp`: the defaults, only if they change.
- `tests/tstLaplaceSolve.hpp`, only if the defaults change: its `FmmConfig`
  sets `maintain_policy = ExactTopology`, `complete_octants = false` and
  `empty_leaf_pairs = All` explicitly, so its committed reference hashes
  (`tests/CMakeLists.txt:73-77`) still describe its tree.

The defaults in question are `maintain_policy`, `complete_octants` and
`empty_leaf_pairs`.

**Do:**

1. Run, in one 1-node job (pdebug, `--time-limit=15m`):
   - the default configuration (`ExactTopology`) at np 1 and np 4 on
     `dense/`, with `--gradient-out-level 2013`;
   - `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs
     near-occupied` at np 1 and np 4 on `dense/`, each after the
     `ExactTopology` launch at the same np, with `--gradient-ref` pointing at
     that launch's file;
   - the same admissible flags at np 1 and np 4 on `sparse/`.

   Then the admissible flags at np 16 on `dense/` (4 nodes, pdebug,
   `--time-limit=15m`).
2. Log per run:
   - the action and reason sequence, and how many Rebalances are
     `OutsideLiveSet`;
   - the evaluations between Rebalances;
   - the per-evaluation medians of T1's keys, plus `maint_rebin` and
     `maint_admissibility`, against the same job's `ExactTopology` launch at
     the same np, with T1's table beside them.
3. Log the `REPLAY_FIELD` lines at level 2013 on `dense/`, np 1 and np 4.
   `rel` must be within the basis's expected truncation (θ^(p+1) = 0.3⁴ ≈
   8.1e-3).
4. Make `AdmissibleTopology` with `complete_octants` and `NearOccupied` the
   default **iff** the median whole-evaluation time (maintain + solve) on
   `dense/` is lower than the same job's `ExactTopology` launch's at np 1 and
   at np 4. Otherwise leave the defaults and log the arithmetic. Either is a
   successful outcome. If the defaults change:
   - pin `tests/tstLaplaceSolve.hpp`'s configuration (Fill in);
   - before and after the change, record the measured deviations of every
     `MultiSolve` and `CartesianTaylorSolve` case (R5);
   - pass, after the change:

     ```bash
     ctest --output-on-failure -R '^Canopy_Test_(CartesianTaylorSolve|FarFieldContract|LaplaceSolve|MultiSolve|TreeBuilder|DownwardSweep)_MPI_SERIAL_np_[1-6]$'
     ctest --output-on-failure -R '^Canopy_Test_(CartesianTaylorSolve|FarFieldContract|LaplaceSolve|MultiSolve|TreeBuilder|DownwardSweep)_MPI_HIP_np_[1-4]$'
     ```

**Exit criterion:**

- The log's `## T6` has the per-run table, the `REPLAY_FIELD` values, and the
  decision with its arithmetic against the same-job `ExactTopology` medians.
- On `dense/` under `AdmissibleTopology`, at most one Rebalance occurs in the
  12 evaluations after setup. The frozen-tree replica predicts zero: largest
  leaf 79 ≤ 128, no stray with complete octants. More than one
  `OutsideLiveSet` Rebalance is logged with the leaves that left the live set.
- `ExactTopology` on the same data still gives 12 Rebalances. That is the
  failure direction, showing the comparison is between two different paths.
- `README.md` states the defaults and the measured reason.
- If the defaults changed, both `ctest` commands of Do step 4 pass.

**Met.** Flux job `f3po4pck1zF1` (`run_maintain_replay_t6.flux`, HEAD
`db219c0`, clean `src`/`examples`/`tests`, binary rebuilt from clean
objects) completed with rc 0, and all six launches end in `REPLAY_DONE`
with rc 0. On `dense/`, `ExactTopology` gives 12 × Rebalance/`KeysChanged`
at np 1 and np 4, with `keys_changed` equal to `## T1`'s. Admissible +
complete octants + `NearOccupied` gives 12 × Migrate/None at np 1 and np 4:
zero Rebalances, `outside_live=0` and `strays=0` on every line, and
`max_leaf` 69–79. `sparse/` gives 6 × Migrate/None at np 1 and np 4. At
level 2013, `REPLAY_FIELD` gives `max_abs_diff=3.060679e+02
field_scale=5.088135e+04 rel=6.015325e-03` at both np 1 and np 4, within
8.1e-3. Same-job median evaluation (maintain + solve): admissible 1735.0
against exact 1578.1 ms at np 1, and 689.3 against 706.1 ms at np 4. It is
not lower at np 1, so the defaults are unchanged, no gate was run, and
`src/Canopy_Solver.hpp` and `tests/tstLaplaceSolve.hpp` are untouched.
README states the defaults and the measurement. Job `f3po4qi1KLiT` (np 16,
4 nodes, admissible) gives 12 × Migrate/None. It prints `REPLAY_DONE`, then
exits 139 in teardown: README Known Issues, the multi-node exit segfault.

## Known risks

**R1 — A consumer mishandles a zero-particle leaf.** It presents as a crash,
an MPI truncation, or a wrong field, only with `complete_octants`. Likely
places:

- a P2M or P2P range computed from a leaf's particle offsets;
- a ParMETIS graph with zero-weight vertices (`vwgt`,
  `src/Canopy_TreePartitioner.hpp:554`);
- the ownership vote for a cell with no voting descendant.

T2's audit names each. Distinguish it from a defect in `rebin` by running T2's
tests (no `rebin`) first. **Closed:** T2's audit found every consumer safe,
and T2's and T5's tests pass with empty leaves.

**R2 — The interaction list is reused when it should not be.** It presents as
a wrong field after a Migrate that kept the list, with nothing raised. T3's
bit-for-bit twin comparison catches it on SERIAL. If it appears only on HIP,
compare the cell-index order of the two cell lists before suspecting the
kernels. **Closed:** T3's twin is bit for bit on SERIAL and within round-off
on HIP.

**R3 — Empty leaves cost more than the reuse saves.** With every empty leaf
in the plan they do on the replay (progress log `## T2`, Overhead): the
empty-leaf `m2l_kernel` + `p2p_total` alone add 875 ms at np 1 and 255 ms at
np 4 to every kept evaluation. T5b removes the pairs of empty leaves outside
the halo. What remains presents as T5b's `NearOccupied` `m2l_kernel` and
`p2p_total` medians staying well above the `--complete-octants 0` launch's.
Then the halo leaves' pairs are the cost, and the next step is skipping empty
live cells in the kernels (Out of scope; a new task). **Open:** `NearOccupied`
prunes 163 of 14,180 empty leaves on the replay (`## T5b`), and the remaining
`m2l_kernel` and `maint_sweep_setup` cost is why T6 kept the defaults.

**R4 — Load imbalance drifts while the partition is kept.** It presents as
growing `p2p_total` max/mean and solve time across a long kept run, without a
Rebalance. `rebalance_imbalance_tolerance` bounds particle counts, not P2P
work. If the replay shows solve-time imbalance growing while the particle
imbalance stays under tolerance, log it; a work-based trigger is a follow-up.
**Not observed:** in T6, `p2p_total` max/mean stays flat over the kept run at
np 4 (`## T6`, R4).

**R5 — A default change moves pinned test bounds.** A different tree is a
different set of M2L and P2P pairs. If T6 changes the default, every
`MultiSolve` and `CartesianTaylorSolve` bound is a pinned constant that can
absorb a real degradation, so T6 records the measured deviations before and
after. **Did not arise:** T6 left the defaults unchanged.

**R6 — The replay driver's configuration differs from the trajectory's.** It
presents as T1's `keys_changed` sequence not matching the replica's. The
replica's assumptions are in its docstring: balance off, quantized root, all
six tolerances 0.1, `ncrit` 64, `max_depth` 10. Match those before reading any
timing. **Closed:** T1's `keys_changed` sequence equals the replica's.

**R7 — A plan is reused while an occupied leaf is outside its live set.** It
presents as a wrong field under `NearOccupied` only, after a Migrate, with
nothing raised: the occupied leaf has no M2L or P2P pairs. It is a missed
`occupied_leaves_outside_live` check on a reuse path, or a traversal that
applies the mask differently from the one that built the live set. T5b's
`OutsideLiveSet_Rebalances` and `liveSetIndexedMatchesLegacy` catch each.
If a field error appears with `outside_live=0` on every line, compare the
`NearOccupied` plan's occupied pairs with the `All` plan's (as
`liveSetKeepsOccupiedPairs` does) before suspecting the kernels.
**Covered:** by T5b's tests, and by T6's `REPLAY_FIELD` (`rel` 6.0e-3 with 163
pruned leaves and `outside_live=0` throughout).

**R8 — The live set lags the particles.** The halo is fixed at the plan's
build. As the sheet drifts, leaves ahead of it leave the halo and trigger
`OutsideLiveSet`, and empty leaves behind it stay in the plan. It presents in
T6 as `OutsideLiveSet` Rebalances at a steady interval. If they are frequent,
widen what is live at a rebuild that happens anyway, for example the halo plus
empty leaves occupied within the last K evaluations. That needs per-key
occupancy history carried across rebuilds, and is a new task. **Not
observed:** no `OutsideLiveSet` Rebalance in T6's 12 `dense/` and 6 `sparse/`
evaluations.
