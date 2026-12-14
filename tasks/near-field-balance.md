# Near-field balance: weight the partition by P2P pair work

**Status:** NOT STARTED

## Problem

`TreePartitioner::partition_cells` (`src/Canopy_TreePartitioner.hpp:413-689`)
gives ParMETIS one balance constraint for the particle work and one per depth
band for the cell work. Constraint 0 is a leaf's `global_count`
(`:599-601`): every particle costs the same. The near-field (P2P) cost of a
leaf is not proportional to its particle count. It is the number of pairs
the leaf's particles interact with directly,

$$
r_t = n_t \sum_{s \in \mathcal{N}(t)} n_s ,
$$

where $n_t$ is the leaf's `global_count` and $\mathcal{N}(t)$ is its P2P
neighbour list (the dual-tree traversal's non-separated leaf pairs, itself
included; `src/Canopy_CommunicationPlan.hpp:706-731`, `:1355-1386`). The
neighbour count per particle depends on the local geometry, the MAC
(`mac_theta`) and the softening floor (`set_near_softening`), so a partition
that balances particles leaves P2P unbalanced.

Beatnik measured this on its production problem (483,074-vertex rising
bubble, θ = 0.3, ncrit 64, order 3; `../beatnik/reports/steve_profiling/README.md`,
"Beatnik's share of the step outside `ff_solve`"). Owned vertices are balanced
(6,881–8,270 per rank at np 64), but the slowest rank's `p2p_total` is 0.729,
0.702, 0.689 and 0.518 s per step at np 4, 16, 32 and 64 while the across-rank
mean falls from 0.407 to 0.123 s. The other ranks wait for the slowest
(Beatnik's `ff_rev_distribute`, 0.332 → 0.583 s per step), and strong scaling
stops at np 32: steady s/step 4.306, 2.139, 1.445, 1.355, 1.385 at np 1, 4, 16,
32, 64 (jobs `f3octk77hg9M`, `f3octkNNnHPD`, `f3ozRorDGgUo`, `f3ozTXmzX23h`).

**End state.**

- `FmmConfig::partition_weight` selects constraint 0: `PartitionWeight::ParticleCount`
  (the current behaviour, the default) or `PartitionWeight::NearFieldWork`
  ($r_t$, from the communication plan in force, scaled into ParMETIS's 32-bit
  `idx_t`).
- Under `NearFieldWork`, `setup()`/`rebuild()` follow their particle-count
  partition with one adaptive repartition by work, every topology change
  repartitions by work, and `AdmissibleTopology`'s `RankImbalance` check
  measures the work imbalance instead of the particle-count imbalance.
- Beatnik's example 02 selects it with `--br-fmm-partition-weight count|near-field`.
- Twelve 200-step Beatnik profiling runs on the 483k bubble (np 4–64, both
  weights, both maintenance policies) decide the verdict. On KEEP, Beatnik's
  `FmmParams` default becomes `NearFieldWork` and the entry "Balance near-field
  work, not vertex count, across ranks" leaves `../beatnik/Optimizations.md`.
  On REJECT, the mode is removed from both repositories and the entry records
  the measured result.

**Out of scope:**

- Exact work for leaves new to the tree (a second, ownership-free dual-tree
  traversal before partitioning). New leaves take a mean-based estimate
  (Approach, "Leaf work"). R2 says when to reopen this.
- The band constraints, the edge weights (`parent_child_weight = 27`, `:556`)
  and `imbalance_tolerance`.
- Changing Canopy's own default (Deliberate deviations).
- `redistribute()` and the Migrate paths: they move particles to the current
  owners and never repartition.
- A `maintain_replay` or `scaling_breakdown` option for the weight. The
  measurement is Beatnik's (T4j/T4), on the problem that shows the
  imbalance.

## Approach

### Leaf work

`CommunicationPlan::p2p_leaf_work(cells)` returns one `std::int64_t` per cell
of `cells`: $r_t$ for each leaf that has a neighbour list in this rank's last
`build()` (`_p2p_plan.neighbor_lists`, filled by both the hash and the indexed
build: `:720`, `:1559`), and −1 for every other cell. $n$ is read from the
`cells` passed in, not from the build's cells, so it runs on the cell list of
a newer tree. A listed neighbour whose key is not in `cells` contributes 0;
a listed target whose key is not in `cells` is skipped. It looks keys up in a
`(key, index)` table sorted from `cells`, never through the plan's
`_cell_map`, whose pointers name the build's `cells` vector and dangle once
`TreeBuilder::build` replaces it. It throws `std::logic_error` when the plan
is not `valid()`. It is host code over replicated data and calls no MPI.

The plan in force when the Solver repartitions is the previous tree's:
`_finish_topology_change` (`src/Canopy_Solver.hpp:1046-1085`) calls
`repartition` after `_builder.build` and before `_comm_plan.build`. In
adaptive mode the supplier of a vertex is its current owner (`:509-530`),
which is the rank whose plan holds that leaf's neighbour list, so every
surviving leaf gets its exact neighbour list with current counts. Leaves that
are new to the tree (a split, a merge) have no list (−1).

### Weights

`partition_cells` gains an overload taking `const std::vector<std::int64_t>& leaf_work`
(indexed like `cells`). Constraint 0 of a supplied leaf $t$ with $n_t > 0$ is:

1. $r_t$ = `leaf_work[t]` when $\ge 0$, else the fallback $n_t \rho$, with
   $\rho = R_{\text{known}} / N_{\text{known}}$ (the global sums of $r_t$ and
   $n_t$ over supplied occupied leaves with `leaf_work` $\ge 0$; one
   `MPI_Allreduce` of two `long long`, `MPI_SUM`). When $N_{\text{known}} = 0$
   every leaf's constraint 0 is $n_t$, exactly the `ParticleCount` weight.
2. $R$ = the global sum of the $r_t$ of step 1 (a second `MPI_Allreduce`,
   `MPI_SUM`, over `double` sums of `llround`ed values held as `long long`).
3. `vwgt[l * ncon] = max(1, llround(r_t * K / R))` with $K = 2^{26}$.

Leaves with $n_t = 0$ and internal cells keep constraint 0 = 0. The scaling is
required: `idx_t` is 32-bit in the installed METIS (`IDXTYPEWIDTH 32`,
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/metis-5.1.0-nfqdjf6meflfkblzggskkka4y23iezgo/include/metis.h:33`)
and raw pair work on the 483k bubble is of order $10^{9}$–$10^{10}$. With
$K = 2^{26}$ the global constraint-0 sum is at most $K$ plus one per leaf, far
inside `INT32_MAX`, and a leaf with the mean work of a 20k-leaf tree weighs
about 3,000, enough resolution for a 5 % tolerance. The sums are exact
integers, so every rank computes identical $\rho$ and $R$.

The existing two-argument `partition_cells` and the three-argument
`repartition` stay the `ParticleCount` path; both public overloads call one
private `_partition_cells( cells, adaptive, const std::vector<std::int64_t>* )`
(`nullptr` = particle count), so the graph, bands, edges and ParMETIS call are
written once. `repartition` gains the matching four-argument overload.
`partition()` (the initial, non-adaptive partition) has no work overload:
there is no plan for its tree.

A `leaf_work` whose size is not `cells.size()` throws `std::invalid_argument`
on every rank: the local mismatch flag joins the existing vertex-count
`MPI_Allreduce` (`:496-503`), which becomes a three-element `MPI_MAX`, so no
rank throws while another waits in a collective. At np 1 the check is local
(the np 1 path returns before that collective, `:487-492`).

### Solver integration

- `enum class PartitionWeight { ParticleCount, NearFieldWork }` in
  `src/Canopy_TreePartitioner.hpp` beside `PartitionBand`, and
  `FmmConfig::partition_weight = PartitionWeight::ParticleCount` after
  `empty_leaf_pairs` (`src/Canopy_Solver.hpp:204-207`). The Solver stores it
  as `_partition_weight`.
- `_finish_topology_change`: under `NearFieldWork`, `repartition` is called
  with `_comm_plan.p2p_leaf_work( _builder.cells() )`.
- `_full_setup` (`:953-1035`): its partition stays by particle count (on
  `rebuild()` the plan in force belongs to another root box, whose Morton keys
  name other regions). Under `NearFieldWork` at more than one rank, after
  step 6's `_comm_plan.build` and before step 7's sweep setups, it runs one
  work pass: `repartition( …, p2p_leaf_work )`, `_rekey_migrated`,
  `sort_particles_by_leaf`, `refresh_ownership_for_current_tree`,
  `_comm_plan.build`, `_downward.invalidate_interaction_list()`. Timers:
  `TIMER_PARTITION` and `TIMER_COMM_PLAN_BUILD`, which accumulate.
- `_rank_imbalance` (`:817-830`): under `NearFieldWork`, each rank sums the
  non-negative entries of `_comm_plan.p2p_leaf_work( _builder.cells() )`
  (its owned leaves' work, on the plan in force, which describes the kept
  tree) and one `MPI_Allgather` of that `long long` gives max and sum;
  the result is max × nprocs / sum − 1 (0 when the sum is 0). Under
  `ParticleCount` it is unchanged. `MaintenanceReport::rank_imbalance` and
  `rebalance_imbalance_tolerance` are documented against the active weight.
  Without this, a work-balanced partition whose particle counts differ by more
  than `rebalance_imbalance_tolerance` (0.10) would trigger a `RankImbalance`
  Rebalance on every `AdmissibleTopology` step.

### Diagnostics

The profiling-build `[Canopy diag] partition` line (`:691-783`) gains
`weight=count|near_field`, `fallback_leaves=<n>` (supplied occupied leaves
that took $n_t \rho$, global) and reports constraint 0's max/mean from the
weights ParMETIS saw. Rank 0 does not hold the other ranks' weights, so under
`#if defined( CANOPY_ENABLE_PROFILING )` every rank (outside the rank-0 branch)
contributes its local constraint-0 weights to one `MPI_Allgatherv` laid out
like the existing parts gather (`:671-679`). The `H2 SCRATCH` block
(`:757-766`) is removed: it prints a leaf-count granularity bound for a
finished investigation and would misdescribe a work-weighted partition.

### Validation at scale

Beatnik's steve-profiling pipeline is reused unchanged in interface:
`../beatnik/scripts/tuolumne/sp_run.flux <args> <np> <out> <tag> <restart>`,
the profiling env `~/spack_envs/tuolumne_beatnik_profiling` (clones
`canopy/`, `beatnik/`; `spack install`, never cmake), the `split4` restart
`/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`
(md5 in `rb/restart/MD5SUMS`), and `parse_profile.py --ranks`
(`../beatnik/scripts/tuolumne/steve_profiling/`). Beatnik is rebuilt against
the new Canopy by one profiling-env `spack install` (T3); the runs read the
binary staged from that install.

Runs (T4j), 200 steps each, one job each, both arms on the one staged binary:

| Policy (args base) | np | Tags |
| --- | --- | --- |
| exact (`profile_exact.args`) | 4, 16, 32, 64 | `ex_count_np<NN>`, `ex_near_np<NN>` |
| admissible (`profile_admissible.args`) | 16, 64 | `adm_count_np<NN>`, `adm_near_np<NN>` |

Each arm's args file is the base plus one line,
`--br-fmm-partition-weight count` or `--br-fmm-partition-weight near-field`
(committed as `profile_pw_{ex,adm}_{count,near}.args`). Nodes 1, 4, 8, 16 at
4 ranks per node. Limits and queues follow `../beatnik/tasks/steve-profiling2.md`,
"Runs": `pdebug` for np ≤ 16 at `-t 30m`, `pbatch` `-t 45m` for np 32 and 64
(steve-profiling job walls 290.6–455.4 s for np 4–64).

**Verdict rule (T4).** Steady = samples 2–200; a figure is the median over
samples of the across-rank statistic, as `plot_profile.phase_row` computes it.

- *Void* unless every `count` arm at np ≥ 16 shows the imbalance being
  targeted: `p2p_total` max/mean ≥ 1.5. (steve-profiling measured
  0.702/≈0.25, 0.689/≈0.17, 0.518/0.123.) A void verdict stops for the user.
- **KEEP** when, under exact, `near` has a lower steady `step_wall_max_s` than
  `count` at np 32 and at np 64, is no more than 2 % slower at np 4 and 16, and
  its `p2p_total` max/mean is lower at every np ≥ 16; and under admissible its
  fraction of Rebalance evaluations at np 64 is no more than `count`'s plus
  0.05 (R3).
- **REJECT** otherwise.

### Build budget

Compiling is the bottleneck. Canopy is header-only, so every test target
recompiles the whole library; a Beatnik build with `+canopy` takes 10–17 min
of wall (`../beatnik/tasks/steve-profiling2.md`, T1 "Met."). Each task builds
the minimum that verifies it.

| Task | Builds | Runs |
| --- | --- | --- |
| T1 | `Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_TreePartitioner_MPI_SERIAL` (2) | both stems, SERIAL np 1–6 |
| T2 | `Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP` (2) | MultiSolve, SERIAL np 1–6 and HIP np 1–4 |
| T3 | one profiling-env `spack install` (Canopy + Beatnik) | three short smoke jobs |
| T4j | none (stage copy of T3's install) | twelve submitted jobs |
| T4 | none | none (analysis on the login node) |
| T5 KEEP | one dev-env `spack install` | `t4_fmm_vs_direct.flux` at ranks 1–6 |
| T5 REJECT | none | none |

Rules (Conventions repeats them as checkable rows):

- T1 builds SERIAL only. Everything T1 adds (`p2p_leaf_work`, the weights,
  the ParMETIS call) is host code over `std::vector`s, with no Kokkos kernel
  and no View, so the HIP binary would run the same host code. T2 is the first
  task whose code reaches device data (migration, rekey, sort), and it builds
  HIP.
- T2 does not rerun T1's stems. Its diff must not touch
  `Canopy_TreePartitioner.hpp`, `Canopy_CommunicationPlan.hpp` or their test
  files; if it has to, it adds those two SERIAL targets to its build and says
  why in the log.
- One `make -j 32 <targets>` per build, naming all the task's targets. A
  rebuild after a fix names only the targets the fix affects.
- No task builds a target to learn whether a failure predates it: it reads
  `Known_issues.md`, records the failure and stops for the user.
- **Reviews do not recompile when the code has not changed.** A reviewing
  session runs `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`
  in the Canopy clone (and, for T3 and T5, `-- src examples tests CMakeLists.txt`
  in the Beatnik checkout). When both are empty it reuses the implementing
  session's binaries and job outputs, named on the log's `**Commits:**` and
  `**Jobs:**` lines, and recompiles nothing. It rebuilds only when a diff is
  non-empty, and then only that task's targets.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Work in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance`, branch `opt/near-field-balance` off `origin/develop`, build directory `build-tuolumne/` configured by `run_cmake_tuolumne.sh`. `/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy` is the dev env's Canopy clone and is not used for this work. | Switching the dev clone's branch changes every dev Beatnik build. | `git -C <clone> branch --show-current` |
| Builds: one `make -j 32` per build naming exactly the task's Build budget targets; never a bare `make`, never a Beatnik `cmake`/`make` (Beatnik builds only by `spack install`). | Build time; `CLAUDE.md` "Builds"; Beatnik's build mode is `spack`. | the `make`/`spack install` lines in the log section |
| A reviewing session recompiles nothing when `git diff <impl commit>..HEAD -- src tests examples CMakeLists.txt cmake` (Canopy) and `-- src examples tests CMakeLists.txt` (Beatnik) are empty; it reuses the binaries and job outputs on the log's `**Commits:**`/`**Jobs:**` lines. | Compiling is the bottleneck; an unchanged tree rebuilds identical binaries. | the review section quotes both diffs' output |
| Tests through `scripts/tuolumne/run_ctest_near_field_balance.flux <tag> '<StemA\|StemB>' <serial\|both>`: anchored regexes `^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$`, and with `both` also `^Canopy_Test_(<stems>)_MPI_HIP_np_[1-4]$` under the HIP environment of `systems/tuolumne/claude.md` §4. | `CLAUDE.md` "Tests"; flux refuses HIP np 5–6. | the script's provenance block in the job log |
| `ParticleCount` is bit-for-bit the current partition: the two-argument `partition_cells` and three-argument `repartition` produce the same owner map as before (the `owner_map_hash` in the diag line). | Canopy's default and every existing caller must not change. | T1's existing `TreePartitioner` tests pass; `git diff` of the graph/ParMETIS section shows only the `vwgt[l * ncon]` line and the size-check flag |
| One implementation: both `partition_cells` overloads and both `repartition` overloads call private `_partition_cells(cells, adaptive, const std::vector<std::int64_t>*)`. No `…WithWork`/`…Weighted` names. | Overload, do not near-duplicate. | `grep -nE 'partition_cells_?[A-Z]\|WithWork\|Weighted' src/` empty |
| `PartitionWeight` is an `enum class`; no `bool` selects the weight. | Type tags over bare flags. | by reading |
| `leaf_work` is `std::vector<std::int64_t>` indexed like `TreeBuilder::cells()`, `r_t` for listed leaves, −1 otherwise; documented on `p2p_leaf_work` and on the overloads with its unit (particle pairs per evaluation, unscaled). | Units and conventions on declarations. | by reading |
| Constraint-0 weights are scaled to `K = 2^26` with `std::llround`, floor 1 for an occupied leaf; raw sums are `long long`/`std::int64_t`; no raw `r_t` reaches `idx_t`. | `idx_t` is 32-bit. | `grep -n 'idx_t' ` in the diff shows no assignment from an unscaled work value |
| Fail loudly: `p2p_leaf_work` on an invalid plan throws `std::logic_error`; a `leaf_work` of the wrong size throws `std::invalid_argument` on every rank after the shared `MPI_Allreduce`. | A lenient path gives a plausible wrong partition. | T1's failure-direction tests |
| Every rank calls every collective in the same order: the two weight `MPI_Allreduce`s run on every rank whenever `leaf_work` is given at np > 1, before the `MPI_Comm_split`; the diag `MPI_Allgatherv` runs on every rank under the compile-time `CANOPY_ENABLE_PROFILING` guard, outside the `_rank == 0` branch; `_rank_imbalance`'s `MPI_Allgather` runs on every rank. No collective sits behind a rank-dependent branch or a throw only some ranks reach. | Deadlocks appear only at rank counts the tests may not use. | by reading; T1/T2 pass at np 1–6 |
| Library code takes `_comm`; no `MPI_COMM_WORLD` in `src/`. No `#ifdef KOKKOS_ENABLE_*` in `src/`. | Toolchain rules. | `git diff origin/develop -- src \| grep -nE 'MPI_COMM_WORLD\|KOKKOS_ENABLE_'` empty |
| No Kokkos kernel or View is added by T1. T2 adds none either: it reorders existing calls. Any View touched keeps its label and memory space; host reads of device data follow a fence (the existing `Kokkos::fence( "_finish_topology_change: pre-setup" )` pattern). | No allocation in hot paths; fence before the host reads. | `git diff origin/develop -- src \| grep -n 'View<\|parallel_'` empty |
| New tests are added to existing stems (`tests/tstCommunicationPlan.hpp`, `tests/tstMultiSolve.hpp`) and so carry their labels (`unit`, `regression`) and run at every rank in `Canopy_TEST_MPI_RANKS`; no new stem, no CMake change. | Registration at the right ranks and tier; no extra targets. | `git diff origin/develop -- tests/CMakeLists.txt` empty |
| New code is warning-free: the build log has no warning naming a changed file, other than HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, sign and ownership on new declarations; math in markdown files as `$...$`; no clang-format, in either repository. | `CLAUDE.md` (both repositories). | `git diff \| grep -niE 'previously\|used to\|no longer\|the old\|\\\\f\$'` empty |
| `README.md` gains the `partition_weight` row and the rewritten `rebalance_imbalance_tolerance` row in T2; `docs/design.md` "Load Balancing", "The graph", Weights bullet, in T1. Beatnik's `README.md` changes in T3 (option and `FmmParams` rows, `config` grammar) and T5. | README sync rules of both repositories. | `git diff -- README.md docs/design.md` in each task's commits |
| Beatnik files carry the BSD-3-Clause header with `SPDX-License-Identifier: BSD-3-Clause`; new Beatnik args files copy the header of `profile_exact.args`. | Beatnik `CLAUDE.md`. | `grep -L SPDX` over new files empty |
| Jobs run from a staged copy: `/p/lustre5/stewartj/beatnik/nfb/stage/` holds `bin/profile_bubble`, `COMMIT` (both repositories' HEADs, the profiling clones' HEADs, `spack find -lv beatnik canopy`, the prefix, the md5s) and the args files; scripts read only from there. | Hours pass between submission and start. | `md5sum` of the staged binary against `COMMIT` |
| Never `spack install` into the profiling env while any job that reads it (this design's, or steve-profiling2's) is queued or running. | A reinstall under a live job SIGBUS-kills it (Beatnik `CLAUDE.md`). | `flux jobs -a` output quoted in the log before each install |
| Commits: Canopy commits prefixed `[NFB-T<n>]`, Beatnik commits `feat(fmm): … (near-field-balance T<n>)` or `docs(...)`; design-doc and log edits in their own `docs(tasks)` commits. | T5's revert path reverts by prefix. | `git log --oneline origin/develop..HEAD` |

### Deliberate deviations

- **Canopy's default stays `ParticleCount`, even on KEEP.** Flipping it would
  change the ownership, and with it the reduction order and internal-artifact
  hashes, of every Solver-based test at np > 1 (`LaplaceSolve`, `SingleSolve`,
  `CartesianTaylorSolve`, `FarFieldContract`, `DownwardSweep`, `MultiSolve`),
  and so require their full SERIAL and HIP gate. Beatnik is the consumer that
  measured the benefit, so T5 flips Beatnik's `FmmParams` default instead.
- **`_full_setup` repartitions a second time under `NearFieldWork`.** Its
  comment (`src/Canopy_Solver.hpp:1000-1004`) explains why it does not
  re-partition: a second partition can trigger a second large migration. Under
  the opt-in `NearFieldWork` that one extra adaptive repartition and migration
  per `setup()`/`rebuild()` is accepted, because without it a run whose tree
  is kept (`AdmissibleTopology`) would stay particle-balanced until its first
  topology change. T2 rewrites that comment to name the exception.
- **New leaves get an estimate, not their exact work.** Exact work for a new
  leaf needs a dual-tree traversal of the new tree before ownership exists,
  about the cost of the traversal inside `comm_plan_build` (1.45 s of the
  1.96 s np 1 maintain on the bubble). Leaves that survive a topology change
  get exact lists, and `fallback_leaves` in the diag line measures how many do
  not (R2).

## Current state

- `partition_cells` builds the graph with constraint 0 = `global_count` for a
  leaf and 0 for an internal cell (`src/Canopy_TreePartitioner.hpp:599-605`),
  calls `ParMETIS_V3_PartKway` or `ParMETIS_V3_AdaptiveRepart` with `wgtflag 3`
  and `ubvec = 1 + imbalance_tolerance` per constraint (`:625-657`), and
  gathers parts with one `MPI_Allgatherv` (`:671-679`). At np 1 it returns
  before any collective (`:487-492`).
- `partition()` and `repartition()` are its only callers (`:1115-1125`,
  `:1150-1165`). The Solver calls `partition()` in `_full_setup` (`:966-970`)
  and `repartition()` only in `_finish_topology_change` (`:1048-1050`), which
  `rebalance()` (`:565-588`) and both `auto_maintain` policies' Rebalance
  paths reach. `tests/tstTreePartitioner.hpp` calls `partition`, `repartition`
  and `vote_internal_owners` directly.
- The profiling diag block (`:691-783`) contains an `H2 SCRATCH` block
  (`:757-766`) that prints a `[H2SCR]` line to stderr.
- `CommunicationPlan::p2p_plan().neighbor_lists` maps each owned leaf key to
  its P2P neighbour keys, itself included (`src/Canopy_CommunicationPlan.hpp:118-136`).
  Nothing computes per-leaf pair work. `P2P` counts inter-leaf pairs per
  evaluation on the device (`src/Canopy_P2P.hpp:1558-1575`), after the
  partition is fixed.
- `_rank_imbalance` is the particle-count imbalance from one `MPI_Allreduce`
  (`src/Canopy_Solver.hpp:817-830`). It feeds `MaintenanceReport::rank_imbalance`
  (`:299-300`, `:860`) and the `RankImbalance` decision (`:900-909`).
- `FmmConfig` (`src/Canopy_Solver.hpp:73-207`) has no weight selector;
  `docs/design.md:43-49` describes constraint 0 as particle work.
- Beatnik: `FarFieldSolver::buildConfig` (`../beatnik/src/Beatnik_FarFieldInterface.hpp:1160-1201`)
  copies `FmmParams` into `FmmConfig`; Canopy enums are mirrored in
  `../beatnik/src/Beatnik_Types.hpp:195-224`; options are parsed in
  `../beatnik/examples/02_adaptive_mesh_bubble/InputFile.hpp:494-568` with
  help text at `:1178-1186`; `profile_bubble`'s `config` record is at
  `../beatnik/examples/02_adaptive_mesh_bubble/profile_bubble.cpp:316-335`;
  `parse_profile.py` carries config fields named in `CONFIG_FIELDS`
  (`../beatnik/scripts/tuolumne/steve_profiling/parse_profile.py:76-78`).
- The profiling env's clones are at Canopy `d6df8a2` and steve-profiling2's
  Beatnik commit; its staged binaries for steve-profiling2 live in
  `/p/lustre5/stewartj/beatnik/sp2/stage/`, so reinstalling the env does not
  change steve-profiling2's runs.
- Known issues that will show up: multi-node launches can segfault at exit
  after their done marker (`Known_issues.md`); HIP solves are not
  bit-reproducible run to run, so bitwise comparisons are SERIAL only.

## Progress log

Session record: [`near-field-balance-progress-log.md`](near-field-balance-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled; its `**Affects:**` lines index which
entries change a later task's plan.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

> **A review does not recompile when the code is unchanged.** Before building
> anything, the reviewing session runs
> `git diff <last commit on the task's **Commits:** line>..HEAD -- src tests examples CMakeLists.txt cmake`
> in the Canopy clone, and for T3 and T5 also
> `git diff <commit>..HEAD -- src examples tests CMakeLists.txt` in the Beatnik
> checkout. When the diffs are empty it reruns nothing that needs a build: it
> reuses the implementing session's binaries and job outputs, which the log's
> `**Commits:**` and `**Jobs:**` lines name, and judges the exit criterion from
> them (rerunning a test binary that already exists is allowed). It recompiles
> only when a diff is non-empty, and then only the task's Build budget targets.

## Task sequence

Shared definitions:

- **Clone** `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance`;
  **Build** its `build-tuolumne/`.
- **Gate** `flux batch scripts/tuolumne/run_ctest_near_field_balance.flux <tag> '<stems>' <serial|both>`
  from the clone; job log `build-tuolumne/canopy-ctest-nfb.<jobid>.log`, each
  `LastTest.log` copied to `build-tuolumne/ctest-nfb-<tag>-{serial,hip}.<jobid>.LastTest.log`.
  "Gate passes" means every `rc` it prints is 0.
- **`N`** = `/p/lustre5/stewartj/beatnik/nfb`: `stage/` (bin, `COMMIT`, args,
  `jobs/`), `logs/`, `smoke/`, `runs/<tag>/`, `results/<arm>/`.
- **Beatnik** = `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik` (spack
  mode); **profiling env** = `~/spack_envs/tuolumne_beatnik_profiling`, clones
  `canopy/` and `beatnik/` inside it.

### T1 — Per-leaf P2P work and the work-weighted partition — **NOT STARTED**

**Depends on:** none.

**Fill in:**

- Clone and `build-tuolumne/` (first task creates them; spack environment per
  `systems/tuolumne/claude.md` §1).
- `scripts/tuolumne/run_ctest_near_field_balance.flux`: copied from
  `scripts/tuolumne/run_ctest_optimizations1.flux`; `CANOPY_SRC` = the clone,
  `--output` and log names `nfb`; third argument `serial|both` (`serial` skips
  the HIP block, and the script prints `rc_hip=skipped`).
- `src/Canopy_CommunicationPlan.hpp`: `p2p_leaf_work` (public, `const`),
  declared beside `p2p_plan()` (`:251`), defined after
  `build_all_interaction_lists_indexed`.
- `src/Canopy_TreePartitioner.hpp`:
  - `enum class PartitionWeight` after `PartitionBand`;
  - the public `partition_cells(cells, adaptive, leaf_work)` overload and the
    private `_partition_cells` holding today's body (`:413-689`), with the
    weights of Approach, "Weights", replacing `:601`;
  - the size check folded into `n_minmax` (`:496-503`);
  - the four-argument `repartition` overload (beside `:1150-1165`);
  - the diag additions of Approach, "Diagnostics".
- `tests/tstCommunicationPlan.hpp`: tests `p2pLeafWork` and
  `nearFieldWorkBalance` (below), registered as `TEST( CommunicationPlan, … )`
  beside `:1150-1200`.
- `docs/design.md`: the Weights bullet (`:43-49`) states both constraint-0
  weights, the scaling and the fallback.

**Removes:** the `H2 SCRATCH` block (`src/Canopy_TreePartitioner.hpp:757-766`)
and its `[H2SCR]` output.

**Reference:** `src/Canopy_TreePartitioner.hpp:413-783`;
`src/Canopy_CommunicationPlan.hpp:118-136`, `:706-731`, `:1355-1386`,
`:1559`; `tests/tstTreePartitioner.hpp:893-964` (balance-measurement pattern,
fixture guards), `:46-75` (clustered fixture);
`tests/tstCommunicationPlan.hpp:80-95` (build → partition → plan pattern).

**Do:**

1. `git clone` the repository to the clone path; `git switch -c opt/near-field-balance origin/develop`;
   configure `build-tuolumne/` with `run_cmake_tuolumne.sh`. Commit the Gate
   script (`[NFB-T1] docs: ctest runner`).
2. Implement `p2p_leaf_work` and the weights. Commit `[NFB-T1]`.
3. Tests, in `tstCommunicationPlan.hpp`:
   - **`p2pLeafWork`**: build, partition and build a plan on the clustered
     fixture (`generate_test_particles`-style, 30 % Gaussian cluster);
     `p2p_leaf_work( builder.cells() )` equals, entry by entry, a brute
     recomputation from `plan.p2p_plan().neighbor_lists` and the cells' counts,
     and is −1 on every cell without a list. Then rebuild the tree from 60 %
     of the local particles (as `testRefreshKeepsPartition` does,
     `tests/tstTreePartitioner.hpp:1046-1050`) and check the same identity
     against the new cells, with missing neighbours contributing 0. Failure
     direction: a default-constructed plan throws `std::logic_error`.
   - **`nearFieldWorkBalance`**: a fixture where particle balance gives work
     imbalance: a dense cluster and a sparse background, with
     `set_near_softening( eps, 4.0 )` chosen so the cluster's leaves have many
     more P2P neighbours. A fixture guard `ASSERT_GE` checks, at np ≥ 2, that
     the `ParticleCount` partition's work imbalance (max/mean of each rank's
     owned $\sum r_t$, computed in the test from replicated data:
     `cell_owner_map` and a plan built by every rank) is at least 1.20, and
     that each rank has at least 50 leaves. Then `repartition` with
     `p2p_leaf_work` and rebuild the plan. Assert: the work imbalance is at most
     1.10 (`imbalance_tolerance` 0.05) and strictly below the
     `ParticleCount` one; `owner_map_agrees_across_ranks`; every leaf has an
     owner. Failure direction: a `leaf_work` one entry short throws
     `std::invalid_argument` on every rank (each rank catches and
     `EXPECT_TRUE`s, and a following `MPI_Barrier` returns, proving no rank
     hung). At np 1 the test checks only the throw.
     Rank 0 prints `[nfb] np <n> work max/mean count <a> near <b> fallback <f>`.
4. `make -j 32 Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_TreePartitioner_MPI_SERIAL`;
   Gate `t1 'CommunicationPlan|TreePartitioner' serial`.

**Exit criterion:** Gate `t1 'CommunicationPlan|TreePartitioner' serial` passes
(SERIAL np 1–6, both stems, existing `TreePartitioner` tests included), and
its `LastTest.log` shows `p2pLeafWork` and `nearFieldWorkBalance` passing at
every np, the `[nfb]` lines at np 2–6 with `count` ≥ 1.20 and `near` ≤ 1.10,
and the `std::invalid_argument` case passing at np 1–6. The build log has no
warning naming a changed file. `git grep -n 'H2 SCRATCH\|H2SCR' src` is empty.

### T2 — Solver selects the weight; setup work pass; work-based rank imbalance — **NOT STARTED**

**Depends on:** T1.

**Fill in:**

- `src/Canopy_Solver.hpp`:
  - `FmmConfig::partition_weight` after `empty_leaf_pairs` (`:204-207`),
    documented with both values and the setup work pass;
  - member `_partition_weight`, initialized in the constructor (`:330-351`);
  - `_finish_topology_change` (`:1046-1050`): the work overload under
    `NearFieldWork`;
  - `_full_setup` (`:953-1035`): the work pass of Approach, "Solver
    integration", and the rewritten comment at `:1000-1004`;
  - `_rank_imbalance` (`:817-830`) and the `MaintenanceReport::rank_imbalance`
    comment (`:299-300`); the `auto_maintain` comment (`:622-624`) names the
    active weight.
- `tests/tstMultiSolve.hpp`: a trailing `PartitionWeight partition_weight`
  parameter on `testMultiStepGravity` (after `empty_leaf_pairs`, `:295`),
  copied into `cfg` beside `:465-466`; `TEST( MultiSolve, NearFieldWorkPartition )`.
- `README.md`: a `partition_weight` row after `maintain_policy` (`:67`); the
  `rebalance_imbalance_tolerance` row (`:69`) and the "Between timesteps" text
  (`:159`) state the imbalance of the active weight.

**Removes:** the sentence of the `_full_setup` comment that says setup never
re-partitions (`:1000-1004`), replaced by the statement of when it does.

**Reference:** `src/Canopy_Solver.hpp:299-300`, `:817-830`, `:879-948`,
`:953-1085`; `tests/tstMultiSolve.hpp:1500-1520` (`AutoMaintain`),
`:1842-1870` (`AutoAdmissible`, trace pattern), `:840-876` (trace fields).

**Do:**

1. Implement; commit `[NFB-T2]`.
2. `NearFieldWorkPartition`, at every np:
   - **Exact arm**: `testMultiStepGravity( Mode::Auto, "NearFieldWork", … )`
     with `AutoMaintain`'s arguments (`npp 200`, 5 steps, `pos_tol 4.5e-4`,
     `vel_tol 1.3e-3`), `clustered = true` and `NearFieldWork`: the FMM
     trajectory still meets `AutoMaintain`'s brute-force bounds, which do not
     depend on the partition.
   - **Admissible arm**: the `AutoAdmissible` factor-2 arm with
     `NearFieldWork`, recording a `MaintainTrace`. Assert that every
     `trace.imbalance` entry is finite and that the number of
     `Reason::RankImbalance` steps is below the number of steps (the tree is
     kept at least once). At np ≥ 2, also assert that
     `last_maintenance().rank_imbalance` after `setup()` equals the work
     imbalance the test computes from `solver.comm_plan().p2p_leaf_work(solver.builder().cells())`
     and an `MPI_Allgather` (to 1e-12 relative).
   - **Failure direction**: the same admissible arm with
     `rebalance_imbalance_tolerance = 0` at np ≥ 2 has at least one
     `Reason::RankImbalance` step, showing the work metric is live.
3. `make -j 32 Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP`;
   Gate `t2 'MultiSolve' both`.

**Exit criterion:** Gate `t2 'MultiSolve' both` passes (SERIAL np 1–6 and HIP
np 1–4, every existing MultiSolve test included), and its `LastTest.log`s
show `MultiSolve.NearFieldWorkPartition` passing at every np with its
failure-direction assertion passing at np 2–6. `git diff <T1 last commit>..HEAD -- src/Canopy_TreePartitioner.hpp src/Canopy_CommunicationPlan.hpp tests/tstCommunicationPlan.hpp tests/tstTreePartitioner.hpp`
is empty (otherwise T1's Gate is rerun on the two SERIAL targets and the log
says why). No warning names a changed file.

### T3 — Beatnik option, profiling-env build, smoke — **NOT STARTED**

**Depends on:** T2.

**Fill in (Beatnik):**

- `src/Beatnik_Types.hpp`: `enum class FmmPartitionWeight { ParticleCount, NearFieldWork }`
  after `FmmEmptyLeafPairs` (`:212-224`), documented as mirroring
  `Canopy::PartitionWeight`.
- `src/Beatnik_Params.hpp`: `FmmPartitionWeight partition_weight = FmmPartitionWeight::ParticleCount;`
  after `empty_leaf_pairs` (`:490`), its comment naming the `FmmConfig`
  member, the default and the option.
- `src/Beatnik_FarFieldInterface.hpp`: a `switch` in `buildConfig` after the
  `empty_leaf_pairs` one (`:1191-1199`), no `default:` label.
- `examples/02_adaptive_mesh_bubble/InputFile.hpp`: option
  `br-fmm-partition-weight` (`count` → `ParticleCount`, `near-field` →
  `NearFieldWork`, via `parseEnumValue`) after `br-fmm-empty-leaf-pairs`
  (`:558-566`); the help lines after `:1186`; the knob-count comment
  (`:494-504`) rewritten to five options.
- `examples/02_adaptive_mesh_bubble/profile_bubble.cpp`: `partition_weight=<count|near_field>`
  after `empty_leaf_pairs=` in the `config` record (`:316-335`), its grammar
  comment (`:50-53`) and `--help` grammar (`:235`).
- `scripts/tuolumne/steve_profiling/parse_profile.py`: `"partition_weight"` in
  `CONFIG_FIELDS` (`:77-78`).
- `scripts/tuolumne/steve_profiling/profile_pw_{ex,adm}_{count,near}.args`:
  `profile_exact.args` or `profile_admissible.args` plus one
  `--br-fmm-partition-weight` line, with a header comment naming this design.
- `README.md`: a row in the FMM option table (`:468` region), the sentence
  counting the options (`:453`), a `FmmParams` row (`:510` region), and the
  `config` grammar (`:370`).

**Removes:** "the partitioner" from the list of FMM knobs without a CLI option
(`InputFile.hpp:499-500`) only insofar as the weight now has one; the
partitioner tolerances keep no option.

**Reference:** `../beatnik/tasks/steve-profiling2.md`, T1 (the same plumbing
for three Canopy knobs) and T2 (profiling-env install and smoke);
`../beatnik/systems/tuolumne/claude.md` §3 (install procedure);
`../beatnik/scripts/tuolumne/sp_run.flux:19-60` (interface).

**Do:**

1. Write the Beatnik change on the Beatnik checkout's current branch; commit.
2. Check `flux jobs -a` shows no queued or running job that reads the
   profiling env. Point the profiling env's `canopy/` clone at the Clone's
   T2 commit and its `beatnik/` clone at step 1's commit (`git fetch <path> <branch>`,
   `git checkout --detach <sha>`). Install per Beatnik systems doc §3 (clear
   `HIPCC_*_FLAGS_APPEND`, `spack concretize -f`, `spack install`), log in
   `N/logs/install_profiling.T3.log`.
3. Create `N/stage/` per Conventions (binary copied from the prefix's `bin/`,
   never the view) with three smoke args files: `t3_count.args`,
   `t3_near.args` (`profile_pw_ex_{count,near}.args` with `--steps 3`) and
   `t3_bogus.args` (`--br-fmm-partition-weight bogus`). Three `sp_run.flux`
   copies in `N/stage/jobs/` (1 node, `pdebug`, `-t 15m`, `--output N/logs/`),
   np 4, outputs `N/smoke/<tag>/`. Submit and wait (each launch is a few
   minutes: setup 17.1 s at np 4 in steve-profiling, plus 3 steps).

**Exit criterion:**

- The `spack install` exits 0, and
  `zcat <prefix>/.spack/spack-build-out.txt.gz | grep -nE 'profile_bubble.cpp|InputFile.hpp|Beatnik_FarFieldInterface.hpp|Beatnik_Params.hpp|Beatnik_Types.hpp|Canopy_Solver.hpp|Canopy_TreePartitioner.hpp|Canopy_CommunicationPlan.hpp' | grep -i warning`
  prints nothing beyond Kokkos' `Kokkos_HIP_KernelLaunch.hpp:59` occupancy
  warnings, and none with `-Wswitch`.
- `smoke_count` and `smoke_near` end `rc=0 end=done`, with `config` records
  containing `partition_weight=count` and `partition_weight=near_field`.
- `smoke_bogus` ends `end=failure` and its launch log contains the parse error
  naming `br-fmm-partition-weight` and `bogus`, with no `restarted from` line.

### T4j — Stage and submit the twelve profiling runs — **NOT STARTED**

**Depends on:** T3.

**Fill in:** nothing in either tree. The log records the submissions.

**Submits:**

- `sp_run.flux` copies in `N/stage/jobs/` named `sp_run.n<nodes>.<queue>-<t>m.flux`,
  each differing from the committed script only in `--nodes`, `-q`, `-t` and
  `--output N/logs/{{name}}.{{jobid}}.log`; args `N/stage/profile_pw_*.args`;
  restart the `split4` file; tags and np from Approach, "Validation at scale";
  outputs `N/runs/<tag>/`.
- np 4 on 1 node and np 16 on 4 nodes in `pdebug` at `-t 30m`; np 32 on 8 and
  np 64 on 16 nodes in `pbatch` at `-t 45m`.
- Expected run time 5–8 min per job: steve-profiling job walls 455.4 s (np 4),
  318.0 s (np 16), 290.6 s (np 32), 298.9 s (np 64), plus the near-field
  setup work pass (one repartition and plan build, seconds). Twelve jobs, with
  np 32 and 64 queueing in `pbatch` for hours, so this is a submit task.
- Staged directory `N/stage/` (T3's binary and `COMMIT`); job logs `N/logs/`;
  T4 reads `N/runs/<tag>/<tag>.launch.log`.

**Removes:** nothing.

**Do:** before submitting, confirm and quote in the log: the staged binary's
md5 equals `COMMIT`'s and the profiling prefix's; `md5sum -c rb/restart/MD5SUMS`
passes; each staged args file `cmp`-equals its committed copy; `bash -n` passes
on every job copy and `diff` against `sp_run.flux` shows only the four
directive lines; `flux jobs -a` shows no profiling-env install pending. Then
submit all twelve.

**Exit criterion:** `flux jobs` lists twelve accepted jobs, each with its row's
nodes, queue and limit; the log's `**Jobs:**` line carries each ID with its tag.

### T4 — Audit, compare, verdict — **NOT STARTED**

**Depends on:** T4j.

**Fill in (Beatnik):** `scripts/tuolumne/steve_profiling/compare_weight.py`,
which imports `plot_profile` as `compare_profile.py` does
(`compare_profile.py:47-56`) and, for each policy and np, prints and writes
`N/results/compare_weight.csv` with the steady medians of
`step_wall_max_s`, `ff_solve` mean/max, `p2p_total` mean/max and max/mean,
`p2p_inter_kernel` max/mean, `p2p_ghost_comm` max/mean, `ff_rev_distribute`,
`ff_maintain` and `repartition`, and the steady Migrate/Rebalance/Rebuild
fractions, for `count` and `near`. It refuses (exit 1, naming the field)
inputs whose `config` records differ in anything but `partition_weight`.

**Removes:** nothing.

**Reference:** Approach, "Validation at scale" (verdict rule);
`../beatnik/reports/steve_profiling/README.md`, "Run checks" (the audit
items) and "Beatnik's share of the step outside `ff_solve`".

**Do:**

1. Audit each run as steve-profiling's "Run checks" does: `done` marker, staged
   md5 and `COMMIT` echoed, restart md5, 200/200 samples, `fb_count_cap = 0`,
   `partition_weight` in the `config` record matching the tag. A run that
   fails the audit is resubmitted once (same job copy); a second failure of
   the same kind stops the task.
2. `parse_profile.py --ranks --out-dir N/results/<arm>` per arm (`ex_count`,
   `ex_near`, `adm_count`, `adm_near`), then `compare_weight.py`.
3. Apply the verdict rule; record the table, the verdict and the
   `fallback_leaves` figures from the `[Canopy diag] partition` lines if the
   runs printed them.

**Exit criterion:** the log's `## T4` section holds the comparison table and
exactly one of VOID, KEEP or REJECT, each justified against every clause of
the verdict rule: the void check (`count` arms' `p2p_total` max/mean ≥ 1.5 at
np ≥ 16, or the failing value), and for KEEP/REJECT each inequality with both
numbers. `compare_weight.py` exits 1 when given two runs whose `config`
records differ in `theta` (run once on `ex_count_np04` against a copy of
`ex_near_np04`'s results with `theta` edited; output quoted).

### T5 — Settle: Beatnik default on KEEP, removal on REJECT — **NOT STARTED**

**Depends on:** T4.

**Fill in:**

- **KEEP.** Beatnik: `FmmParams::partition_weight` defaults to
  `NearFieldWork` (`src/Beatnik_Params.hpp`, the field added in T3) and its
  comment, help default (`InputFile.hpp`) and README rows say so; the entry
  "Balance near-field work, not vertex count, across ranks" is deleted from
  `../beatnik/Optimizations.md`. Canopy: open the PR of
  `opt/near-field-balance` into `develop` (the user merges), and after merge
  point the dev env's Canopy clone at the merged `develop`.
- **REJECT.** Revert the `[NFB-T1]`, `[NFB-T2]` Canopy commits and the T3/T4
  Beatnik code commits (keep the args files, `compare_weight.py` and the
  logs). Extend the `../beatnik/Optimizations.md` entry with the T4 table's
  np 32 and 64 figures and the verdict, citing this design's T4.
- **VOID** never reaches T5: T4 stops for the user.

**Removes:** KEEP: the `../beatnik/Optimizations.md` entry. REJECT:
`PartitionWeight`, `FmmConfig::partition_weight`, `p2p_leaf_work`, the work
overloads, the work pass, the work branch of `_rank_imbalance`, their tests and
README/design rows, and Beatnik's `FmmPartitionWeight`, `FmmParams::partition_weight`,
the option, the `config` field and their README rows.

**Do (KEEP):** dev `spack install` (Beatnik systems doc §3; dev env's Canopy
clone at the merged commit), then
`flux batch scripts/tuolumne/t4_fmm_vs_direct.flux` (ranks 1–6, default
`FmmParams`, so `NearFieldWork` at np 2–6).

**Exit criterion:**

- KEEP: the dev `spack install` exits 0 with the T3 warning grep clean;
  `t4_fmm_vs_direct.flux`'s log shows `Beatnik_Test_FmmVsDirect` passing at
  each of ranks 1–6; `grep -n 'Balance near-field work' ../beatnik/Optimizations.md`
  is empty.
- REJECT: `git diff <pre-T1 develop>..HEAD -- src tests` in the Clone and
  `git diff <pre-T3 commit>..HEAD -- src examples` in Beatnik are empty
  (nothing to rebuild: both trees equal code that passed before), and the
  Optimizations.md entry carries the T4 figures.

## Known risks

- **R1 — Scaled weights lose the small leaves.** With $K = 2^{26}$ a leaf
  far below the mean rounds to its floor of 1. Presents as a near-field arm
  whose `p2p_total` max/mean improves less than the `[nfb]` work imbalance
  predicts. Check the diag's constraint-0 max/mean against the measured
  `p2p_inter_kernel` max/mean; if they disagree only at high np, raise $K$
  (the bound is `INT32_MAX` minus one per leaf).
- **R2 — Stale or estimated work.** Under `ExactTopology` the Beatnik bubble
  repartitions often (`repartition` 0.080–0.257 s per step), and each time
  new leaves take $n_t \rho$. Presents as a high `fallback_leaves` fraction
  in the diag with a `p2p_total` max/mean that stays well above the
  constraint-0 max/mean. If the fallback fraction exceeds about 20 % of
  occupied leaves, the exact-work traversal (Out of scope) is the next step;
  record it in `Optimizations.md`.
- **R3 — Particle imbalance under a work partition.** P2M, L2P and memory
  scale with particle count, which `NearFieldWork` no longer balances.
  Presents as `upward_total`/`l2p` max rising in the `near` arm, or as more
  `AdmissibleTopology` Rebalances. Distinguish by the T4 table's
  Rebalance fraction and the per-phase max: a work metric that drifts after
  each Migrate (counts move, lists stay) raises `RankImbalance` Rebalances,
  whereas a P2M/L2P shift raises those phases' max without more Rebalances.
- **R4 — The slow rank is slow for another reason.** `p2p_total` includes
  `p2p_ghost_comm`. If the `count` arm's `p2p_total` max/mean is driven by
  ghost communication (`p2p_ghost_comm` max/mean high, `p2p_inter_kernel`
  max/mean near 1), work weights will not help; T4 reports it and the verdict
  is REJECT with that reason recorded in `../beatnik/Optimizations.md`.
- **R5 — ParMETIS cannot meet the tolerance.** With a few very heavy leaves
  (dense surface folds) a 5 % tolerance on constraint 0 is infeasible;
  ParMETIS returns a partition anyway and may trade band balance for it.
  Presents in T1 as `near` above 1.10 at high np with `count` well above 1.20,
  or in the diag as band constraints above `1 + imbalance_tolerance`. Do not
  loosen the assertion: record the measured values and stop for the user.
- **R6 — Shared profiling env.** steve-profiling2 uses the same env.
  Reinstalling while one of its jobs runs SIGBUS-kills it (rc 135). Presents
  as an rc-135 sp2 run. The `flux jobs -a` check before every install
  prevents it.
- **R7 — Setup work pass cost.** One extra repartition, migration and plan
  build per `setup()`/`rebuild()`. Presents as a larger `setup` time in the
  `near` arms (steve-profiling: 12.9–17.1 s at np 4–64). Accept it unless it
  exceeds the setup time again; then record it.
