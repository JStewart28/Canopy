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

Canopy's own replay of the 483,074-vertex deforming-sheet trajectory
(`examples/06_maintain_replay`, `dense/`, CT order 3, θ 0.3, ncrit 64,
quantized root, three charge components) shows it: the slowest rank's
`p2p_total` is 2.0× the across-rank mean at np 4 under `ExactTopology`
(0.363 / 0.182 s, baseline job `f3pyUehLtCaK`) and 3.9× at np 16 under
`AdmissibleTopology` (0.498 / 0.129 s, job `f3po4qi1KLiT`). The same
trajectory comes from Beatnik's production rising-bubble problem, where the
imbalance stops strong scaling at np 32 (slowest-rank `p2p_total` 0.729,
0.702, 0.689, 0.518 s per step at np 4, 16, 32, 64 against a mean falling
from 0.407 to 0.123 s; steady s/step 4.306, 2.139, 1.445, 1.355, 1.385 at np
1, 4, 16, 32, 64; read-only reference
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/reports/steve_profiling/README.md`,
"Beatnik's share of the step outside `ff_solve`").

**End state.**

- `FmmConfig::partition_weight` selects constraint 0: `PartitionWeight::ParticleCount`
  (the current behaviour, the default) or `PartitionWeight::NearFieldWork`
  ($r_t$, from the communication plan in force, scaled into ParMETIS's 32-bit
  `idx_t`).
- Under `NearFieldWork`, `setup()`/`rebuild()` follow their particle-count
  partition with one adaptive repartition by work, every topology change
  repartitions by work, and `AdmissibleTopology`'s `RankImbalance` check
  measures the work imbalance instead of the particle-count imbalance.
- `maintain_replay --partition-weight count|near-field` selects it.
- Replay runs of `dense/` at np 4–64 (both weights, both maintenance
  policies) decide the verdict (T4).
- `tasks/handover_near-field-balance.md` tells a Beatnik session what Beatnik
  changes follow from the verdict, with the code spec and the evidence (T5).

**Out of scope:**

- Any edit, build, `spack install`, job or checkout in a Beatnik repository
  or in Beatnik's spack environments (`~/spack_envs/tuolumne_beatnik`,
  `~/spack_envs/tuolumne_beatnik_profiling`). Beatnik files are cited only as
  read-only references, by absolute path under
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/`; Beatnik's side is
  the hand-over note.
- Exact work for leaves new to the tree (a second, ownership-free dual-tree
  traversal before partitioning). New leaves take a mean-based estimate
  (Approach, "Leaf work"). R2 says when to reopen this.
- The band constraints, the edge weights (`parent_child_weight = 27`, `:556`)
  and `imbalance_tolerance`.
- Changing Canopy's own default (Deliberate deviations).
- `redistribute()` and the Migrate paths: they move particles to the current
  owners and never repartition.
- A `scaling_breakdown` option for the weight, and the `opt_profile` suite:
  the metric is defined on the opt-in mode, on the replay.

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
and raw pair work on the 483k sheet is of order $10^{9}$–$10^{10}$. With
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

Under `NearFieldWork` an adaptive call checks its result. Started from a
particle-count partition far from work balance, `ParMETIS_V3_AdaptiveRepart`
can miss its own `ubvec` on constraint 0 where `ParMETIS_V3_PartKway` meets
it: in T1's fixture at np 6 it returns 1.152 where PartKway returns 1.027
(progress log, T1). So after `AdaptiveRepart` every rank gathers the scaled
constraint-0 weights (one `MPI_Allgatherv` of `n_local` `long long`, outside
the profiling guard) and computes constraint 0's max/mean from the gathered
parts. When that exceeds `1 + imbalance_tolerance`, every rank reruns
`PartKway` on the same graph and communicator, and the result with the lower
constraint-0 max/mean is kept. The data are replicated, so every rank takes
the same branch. `ParticleCount` never takes this path.

A `leaf_work` whose size is not `cells.size()` throws `std::invalid_argument`
on every rank: the local mismatch flag joins the existing vertex-count
`MPI_Allreduce` (`:494-501`), which becomes a three-element `MPI_MAX`, so no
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
- `_rank_imbalance` (`:816-833`): under `NearFieldWork`, each rank sums the
  non-negative entries of `_comm_plan.p2p_leaf_work( _builder.cells() )`
  (its owned leaves' work, on the plan in force, which describes the kept
  tree) and one `MPI_Allgather` of that `long long` gives max and sum;
  the result is max × nprocs / sum − 1 (0 when the sum is 0). Under
  `ParticleCount` it is unchanged. `MaintenanceReport::rank_imbalance` and
  `rebalance_imbalance_tolerance` are documented against the active weight.
  Without this, a work-balanced partition whose particle counts differ by more
  than `rebalance_imbalance_tolerance` (0.10) would trigger a `RankImbalance`
  Rebalance on every `AdmissibleTopology` step. The replay's `REPLAY ...
  imbalance=` field prints this value, so under `near-field` it is the work
  imbalance.

### Diagnostics

The profiling-build `[Canopy diag] partition` line (`:692-779`) gains
`weight=count|near_field`, `fallback_leaves=<n>` (supplied occupied leaves
that took $n_t \rho$, global), `c0_adaptive=` and `c0_kway=` (the
`NearFieldWork` check's constraint-0 max/mean, −1 when not run), `method=AdaptiveRepart->PartKway`
when the rerun is kept, and reports constraint 0's max/mean from the
weights ParMETIS saw. Rank 0 does not hold the other ranks' weights, so under
`#if defined( CANOPY_ENABLE_PROFILING )` every rank (outside the rank-0 branch)
contributes its local constraint-0 weights to one `MPI_Allgatherv` laid out
like the existing parts gather (`:671-679`). The `H2 SCRATCH` block
(`:757-766`) is removed: it prints a leaf-count granularity bound for a
finished investigation and would misdescribe a work-weighted partition.
The line prints only while `Profiling::reporting_enabled()`; `maintain_replay`
switches reporting off (`examples/06_maintain_replay/maintain_replay.cpp:627`),
so replay runs carry no diag lines.

### Validation at scale

The measurement is `maintain_replay` on
`/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense` (13 levels,
2001–2013: `setup()` + `solve()` at 2001, then 12 `auto_maintain()` +
`solve()` evaluations), built in the clone's profiling build
(`build-tuolumne/`, `run_cmake_tuolumne.sh`: profiling level 2) and staged.

**Arms.** Two weights (`--partition-weight count`, `--partition-weight near-field`)
on each of:

| Policy | Replay args | np (nodes) |
| --- | --- | --- |
| `ex` | `--maintain-policy exact` | 4 (1), 16 (4), 32 (8), 64 (16) |
| `adm` | `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied` | 16 (4), 64 (16) |

Every other option is the driver default. Each arm runs twice in its job,
reps `a` and `b`, in the order rep → policy → weight, so drift during a job
hits both weights. Launch tag: `<ex|adm>_<count|near>_np<NN>_<rep>`.

**Jobs.** One per node count, one APU per rank, 4 ranks per node. Every job
script states its nodes, queue, time limit and bank (`unm`) as `# flux:`
directive lines, and is submitted as `flux batch <script> <args>` with no
scheduler option on the command line. T3 commits
`scripts/tuolumne/near_field_balance/run_nfb_replay.flux` (1 node, `pdebug`,
15 min) and writes one copy per row into `N/stage/jobs/`, named
`run_nfb_replay.n<nodes>.<queue>-<t>m.flux`, differing from the committed
script only in the `--nodes`, `-q` and `--time-limit` directive lines:

| Job | Copy | Nodes | Queue | Limit | Launches | Expected run time |
| --- | --- | --- | --- | --- | --- | --- |
| np 4 | `run_nfb_replay.n1.pdebug-15m.flux` | 1 | `pdebug` | 15m | 4 (`ex`) | 4 min |
| np 16 | `run_nfb_replay.n4.pdebug-20m.flux` | 4 | `pdebug` | 20m | 8 (`ex`, `adm`) | 8 min |
| np 32 | `run_nfb_replay.n8.pbatch-20m.flux` | 8 | `pbatch` | 20m | 4 (`ex`) | 6 min |
| np 64 | `run_nfb_replay.n16.pbatch-30m.flux` | 16 | `pbatch` | 30m | 8 (`ex`, `adm`) | 12–16 min |

Run-time evidence: job `f3po4pck1zF1` ran six `dense/`/`sparse/` launches at
np 1 and 4 in 2.7 min, and `f3po4qi1KLiT` one `dense/` launch at np 16 on 4
nodes in 48 s (`tasks/cheap-maintain-progress-log.md`, `## T6`). No replay has
run at np 32 or 64; up to 2 min per launch is assumed (every rank reads each
11.6 MB level whole). Every job is expected to finish within 20 minutes, so
T4 waits on them in-session; queue wait in `pbatch` is not part of the
estimate.

**Output root `N`** = `/p/lustre5/stewartj/Canopy/opt_near-field-balance/`:
`stage/` (`bin/maintain_replay`, `COMMIT`, `DIRTY`, `build_config.txt`,
`MD5`), `logs/` (flux job logs), `runs/<job>/<tag>.log` (one per launch),
`results/` (`compare_weight.csv`, the printed table).

**Figures (per launch).** From the replay's output:

- $E$ = the median over the 12 evaluation levels of
  `max_s(maintain, drv_call_wall)` + `max_s(solve, drv_call_wall)`, from the
  per-level `CANOPY_TIMER` lines: the slowest rank's wall per evaluation.
- $S$ = `max_s(setup, drv_call_wall)` at level 2001: setup, which under
  `near-field` includes the work pass.
- $E^{*} = E + S / 200$: setup amortized over 200 evaluations (a run calls
  `setup()` once and evaluates for thousands of steps, so 200 is conservative).
  Under `ex`, every evaluation repartitions inside `maintain`, so that cost is
  already in $E$.
- $P$ = `median_max_s / median_mean_s` of `REPLAY_MEDIAN ... state=solve key=p2p_total`;
  likewise $P_{\text{inter}}$ (`p2p_inter_kernel`) and $P_{\text{ghost}}$
  (`p2p_ghost_comm`).
- $B$ = the number of `REPLAY` lines with `action=Rebalance`.

An arm's figure is the mean over its reps; its spread $s$ is
$|x_a - x_b| / \bar{x}$ for $E^{*}$ and for $P$.

**Verdict rule (T4).**

- *Void* unless every `count` arm at np ≥ 16 (`ex` 16, 32, 64; `adm` 16, 64)
  has $P \ge 1.5$. A void verdict stops T4 for the user.
- **KEEP** when all hold:
  - `ex`: $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ at np 32 and 64;
    $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ at np 4 and 16;
    $P_{\text{near}} < P_{\text{count}}$ at np 16, 32 and 64.
  - `adm`: $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ and
    $B_{\text{near}} \le B_{\text{count}} + 1$ (of 12) at np 16 and 64 (R3).
- **REJECT** otherwise.

**Noise rule.** Communication-dominated phases vary by up to 15 % between reps
(`scripts/tuolumne/opt_profile/README.md`, "The acceptance rule"), and 12
evaluations give a short median. A clause on $E^{*}$ or $P$ is *close* when
the near/count ratio lies within $\max(0.05, s_{\text{count}}, s_{\text{near}})$
of the clause's threshold (1.00 or 1.02). Before any verdict, every job with a
close clause is submitted once more (reps `c`, `d`), and that np is judged on
the mean of all four reps; that judgement is final. $B$ takes the larger of
the reps' counts and has no noise rule.

**Comparison script.** `scripts/tuolumne/near_field_balance/compare_weight.py`
(T3) computes every figure and clause above. `opt_profile.py compare` does
not fit: it reads only `REPLAY_MEDIAN`, so it cannot form per-evaluation sums,
setup or max/mean ratios. `compare_weight.py` imports its `KV` pattern and
`parse_replay` (`scripts/tuolumne/opt_profile/opt_profile.py:47`, `:69-78`)
through `sys.path` rather than copying them.

### Hand-over note

T5 writes `tasks/handover_near-field-balance.md` in the clone. Its reader is a
session working in Beatnik that has not read this design. Before writing,
T5 re-reads each named Beatnik file (read-only) and records Beatnik's
`git rev-parse HEAD` in the note, so every line number names that commit.
Anchors in this section were read at Beatnik `035c18a`. Required content,
in this order:

1. **Header.** What the note is (the Beatnik changes that follow from Canopy's
   near-field-balance work), the verdict (KEEP, REJECT or VOID), the Canopy
   branch `opt/near-field-balance` in the clone, the SHAs of every `[NFB-T*]`
   commit (the `[NFB-T1]` and `[NFB-T2]` ones carry the API Beatnik uses) and
   of the note's own commit, and the Beatnik HEAD the anchors were read at.
   The user merges the branch into `develop`.
   On KEEP: "Apply only when Beatnik's Canopy dependency contains `<last [NFB-T2] SHA>`
   (`git merge-base --is-ancestor <sha> HEAD` in that Canopy checkout)."
2. **Canopy API.** `enum class Canopy::PartitionWeight { ParticleCount, NearFieldWork }`
   (`src/Canopy_TreePartitioner.hpp`); `FmmConfig::partition_weight`, default
   `ParticleCount`; under `NearFieldWork` setup adds one work repartition and
   `AdmissibleTopology`'s `RankImbalance` uses the work imbalance. Three
   sentences at most.
3. **Evidence.** T4's comparison table ($E^{*}$, $S$, $P$, $B$ per policy, np
   and weight), the verdict with the deciding clauses, the job IDs, the staged
   `COMMIT`, and the path `N/results/compare_weight.csv`.
4. **One section per Beatnik change**, each with: target file (absolute path),
   anchor and line numbers, the exact edit, and the evidence that motivates it
   (a pointer to item 3). Sections B1–B8 apply on KEEP. On REJECT and VOID,
   B1–B7 appear as one line each, "not applied: <reason>", and only B8 has an
   edit.
5. **Verification.** How Beatnik checks the change, by its own rules in
   `CLAUDE.md` and `systems/tuolumne/claude.md` of the Beatnik repository.

Paths below are relative to `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/`;
the note spells them absolute.

| § | File, anchor | Edit (KEEP) |
| --- | --- | --- |
| B1 | `src/Beatnik_Types.hpp`, after `enum class FmmEmptyLeafPairs` (`:212-224`) | `enum class FmmPartitionWeight { ParticleCount, NearFieldWork };`, documented as mirroring `Canopy::PartitionWeight` (`Canopy_TreePartitioner.hpp`) enumerator for enumerator, held by `FmmParams::partition_weight` and set by `--br-fmm-partition-weight`. One `///` line per enumerator: particle count (Canopy's default); P2P pair work of the leaf. |
| B2 | `src/Beatnik_Params.hpp`, after `FmmEmptyLeafPairs empty_leaf_pairs` (`:490`) | `FmmPartitionWeight partition_weight = FmmPartitionWeight::NearFieldWork;` with a comment: reaches `FmmConfig::partition_weight`; default `NearFieldWork`, where Canopy's default is `ParticleCount`, by the verdict in this note; example 02 sets it with `--br-fmm-partition-weight count\|near-field`. |
| B3 | `src/Beatnik_FarFieldInterface.hpp`, `buildConfig`, after the `empty_leaf_pairs` switch (`:1191-1199`) | `switch ( _params.partition_weight )` mapping each enumerator to `Canopy::PartitionWeight`, no `default:` label (so `-Wswitch` catches a new enumerator). |
| B4 | `examples/02_adaptive_mesh_bubble/InputFile.hpp`: option table after `t["br-fmm-empty-leaf-pairs"]` (`:558-566`); help text after the `--br-fmm-empty-leaf-pairs` lines (`:1183-1186`); knob comment (`:494-504`) | Option `br-fmm-partition-weight`, `parseEnumValue<FmmPartitionWeight>` over `{ "count", ParticleCount }, { "near-field", NearFieldWork }`. Help: `  --br-fmm-partition-weight {count,near-field}` / `ParMETIS leaf weight: particle count` / `or near-field pair work (near-field)`, aligned like its neighbours. Knob comment: five FMM-only knobs have an option, naming `partition_weight`; the partitioner tolerances keep none. |
| B5 | `examples/02_adaptive_mesh_bubble/profile_bubble.cpp`: `### BEATNIK_PROFILE config` printf (`:316-335`), grammar comment (`:53`), `--help` grammar (`:236`) | `partition_weight=<count\|near_field>` after `empty_leaf_pairs=` in all three. |
| B6 | `scripts/tuolumne/steve_profiling/parse_profile.py`, `CONFIG_FIELDS` (`:77-78`) | Add `"partition_weight"` (older runs read `unrecorded`). |
| B7 | `README.md`: config grammar (`:370`); FMM-tunables sentence (`:452-456`); option table after the `--br-fmm-empty-leaf-pairs` row (`:470`); "have a CLI option" sentence (`:497`); `FmmParams` table after the `empty_leaf_pairs` row (`:512`) | Grammar gains `partition_weight=<count\|near_field>`. Both sentences name `--br-fmm-partition-weight` / `partition_weight`. Option row: `` \| `--br-fmm-partition-weight` \| `partition_weight` \| `near-field` \| **No Python counterpart.** ParMETIS constraint-0 weight of a leaf: `count` (particle count, `ParticleCount`) or `near-field` (its P2P pair work, `NearFieldWork`). Any other value is rejected at parse time, naming the option. \| ``. `FmmParams` row: `` \| `partition_weight` \| `NearFieldWork` \| `partition_weight` (`ParticleCount`) \| Leaf weight of Canopy's partition; `NearFieldWork` balances P2P pair work across ranks. Example 02 sets it with `--br-fmm-partition-weight count\|near-field`. \| ``. |
| B8 | `Optimizations.md`, entry "Balance near-field work, not vertex count, across ranks" (`:65-78`) | KEEP: delete the entry. REJECT: append two sentences: the replay's np 32 and 64 `ex` $E^{*}$ and $P$ for both weights, the verdict and failing clause, the Canopy job IDs, and the reason when R4 applies. VOID: append one sentence giving the `count` arms' $P$ at np ≥ 16 and that the Canopy mode was not adopted. The note gives the exact sentences. |
| B9 | Beatnik's Canopy dependency (KEEP only) | Move it to a Canopy commit that contains the last `[NFB-T2]` SHA, by Beatnik's own procedure (`systems/tuolumne/claude.md`). |

**Verification section (KEEP).** Build by Beatnik's rules; the build log shows
no `-Wswitch` warning; `scripts/tuolumne/t4_fmm_vs_direct.flux` passes at
ranks 1–6 (default `FmmParams`, so `NearFieldWork` at np 2–6); a short
`profile_bubble` launch with `--br-fmm-partition-weight bogus` fails at parse,
naming the option and the value, and one with `count` prints
`partition_weight=count` in its `config` record. Optional: Beatnik's own
profiling of the 483k bubble with both weights confirms the step-level gain
(`ff_rev_distribute`). REJECT/VOID: B8's text is present.

### Build budget

Compiling is the bottleneck. Canopy is header-only, so every target
recompiles the whole library. Each task builds the minimum that verifies it.

| Task | Builds | Runs |
| --- | --- | --- |
| T1 | `Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_TreePartitioner_MPI_SERIAL` (2) | both stems, SERIAL np 1–6 |
| T2 | `Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP` (2) | MultiSolve, SERIAL np 1–6 and HIP np 1–4 |
| T3 | `maintain_replay` (1) | one smoke job (1 node, three launches at np 4) |
| T4 | none (stages T3's binary) | four replay jobs (Validation at scale), plus repeats under the noise rule |
| T5 | none | none |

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
  in the clone. When it is empty it reuses the implementing session's
  binaries and job outputs, named on the log's `**Commits:**` and `**Jobs:**`
  lines, and recompiles nothing. It rebuilds only when the diff is non-empty,
  and then only that task's targets.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Work in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance`, branch `opt/near-field-balance` off `origin/develop`, build directory `build-tuolumne/` configured by `run_cmake_tuolumne.sh`, spack env `~/spack_envs/tuolumne_trilinos` (`systems/tuolumne/claude.md` §1). | Keeps the main checkout's build untouched. | `git -C <clone> branch --show-current` |
| Nothing touches Beatnik: no edit, commit, checkout, build, `spack install` or job in a Beatnik repository or in `~/spack_envs/tuolumne_beatnik*`. Beatnik files are read only, cited by absolute path; Beatnik's side is the hand-over note. | Beatnik's environments and clones belong to other work. | `grep -n tuolumne_beatnik` over the diff and job scripts finds only read-only citations; T5 quotes the Beatnik checkout's `git status --porcelain` before and after |
| Builds: one `make -j 32` per build naming exactly the task's Build budget targets; never a bare `make`. | Build time; `CLAUDE.md` "Builds". | the `make` lines in the log section |
| A reviewing session recompiles nothing when `git diff <impl commit>..HEAD -- src tests examples CMakeLists.txt cmake` is empty; it reuses the binaries and job outputs on the log's `**Commits:**`/`**Jobs:**` lines. | Compiling is the bottleneck; an unchanged tree rebuilds identical binaries. | the review section quotes the diff's output |
| Tests through `scripts/tuolumne/run_ctest_near_field_balance.flux <tag> '<StemA\|StemB>' <serial\|both>`: anchored regexes `^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$`, and with `both` also `^Canopy_Test_(<stems>)_MPI_HIP_np_[1-4]$` under the HIP environment of `systems/tuolumne/claude.md` §4. | `CLAUDE.md` "Tests"; flux refuses HIP np 5–6. | the script's provenance block in the job log |
| `ParticleCount` is bit-for-bit the current partition: the two-argument `partition_cells` and three-argument `repartition` produce the same owner map as before (the `owner_map_hash` in the diag line). | Canopy's default and every existing caller must not change. | T1's existing `TreePartitioner` tests pass; `git diff` of the graph section shows only the `vwgt[l * ncon]` line and the size-check flag; the ParMETIS section moves the solve into a `solve( use_adaptive )` lambda with the same calls, arguments and collectives in the same order for `ParticleCount`, and adds the `NearFieldWork` check (Approach, "Weights") |
| One implementation: both `partition_cells` overloads and both `repartition` overloads call private `_partition_cells(cells, adaptive, const std::vector<std::int64_t>*)`. No `…WithWork`/`…Weighted` names. | Overload, do not near-duplicate. | `grep -nE 'partition_cells_?[A-Z]\|WithWork\|Weighted' src/` empty |
| `PartitionWeight` is an `enum class`; no `bool` selects the weight. | Type tags over bare flags. | by reading |
| `leaf_work` is `std::vector<std::int64_t>` indexed like `TreeBuilder::cells()`, `r_t` for listed leaves, −1 otherwise; documented on `p2p_leaf_work` and on the overloads with its unit (particle pairs per evaluation, unscaled). | Units and conventions on declarations. | by reading |
| Constraint-0 weights are scaled to `K = 2^26` with `std::llround`, floor 1 for an occupied leaf; raw sums are `long long`/`std::int64_t`; no raw `r_t` reaches `idx_t`. | `idx_t` is 32-bit. | `grep -n 'idx_t' ` in the diff shows no assignment from an unscaled work value |
| Fail loudly: `p2p_leaf_work` on an invalid plan throws `std::logic_error`; a `leaf_work` of the wrong size throws `std::invalid_argument` on every rank after the shared `MPI_Allreduce`; `maintain_replay --partition-weight <other>` prints `maintain_replay: --partition-weight: unknown value '<v>' (count\|near-field)` on rank 0's stderr and exits 1 before `REPLAY_CONFIG`. | A lenient path gives a plausible wrong partition or a mislabelled run. | T1's failure-direction tests; T3's bogus launch |
| Every rank calls every collective in the same order: the two weight `MPI_Allreduce`s run on every rank whenever `leaf_work` is given at np > 1, before the `MPI_Comm_split`; under `NearFieldWork` after `AdaptiveRepart`, the weight `MPI_Allgatherv` and any `PartKway` rerun run on every rank, decided from replicated data; the diag `MPI_Allgatherv` (skipped when the check already gathered the weights, a condition identical on every rank) runs on every rank under the compile-time `CANOPY_ENABLE_PROFILING` guard, outside the `_rank == 0` branch; `_rank_imbalance`'s `MPI_Allgather` runs on every rank. No collective sits behind a rank-dependent branch or a throw only some ranks reach. | Deadlocks appear only at rank counts the tests may not use. | by reading; T1/T2 pass at np 1–6 |
| Library code takes `_comm`; no `MPI_COMM_WORLD` in `src/`. No `#ifdef KOKKOS_ENABLE_*` in `src/`. | Toolchain rules. | `git diff origin/develop -- src \| grep -nE 'MPI_COMM_WORLD\|KOKKOS_ENABLE_'` empty |
| No Kokkos kernel or View is added by T1. T2 adds none either: it reorders existing calls. Any View touched keeps its label and memory space; host reads of device data follow a fence (the existing `Kokkos::fence( "_finish_topology_change: pre-setup" )` pattern). | No allocation in hot paths; fence before the host reads. | `git diff origin/develop -- src \| grep -n 'View<\|parallel_'` empty |
| New tests are added to existing stems (`tests/tstCommunicationPlan.hpp`, `tests/tstMultiSolve.hpp`) and so carry their labels (`unit`, `regression`) and run at every rank in `Canopy_TEST_MPI_RANKS`; no new stem, no CMake change. | Registration at the right ranks and tier; no extra targets. | `git diff origin/develop -- tests/CMakeLists.txt` empty |
| New code is warning-free: the build log has no warning naming a changed file, other than HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, sign and ownership on new declarations; math in markdown files as `$...$`; no clang-format. | `CLAUDE.md`. | `git diff \| grep -niE 'previously\|used to\|no longer\|the old\|\\\\f\$'` empty |
| `README.md` gains the `partition_weight` row and the rewritten `rebalance_imbalance_tolerance` row in T2, and the `--partition-weight` argument and its `REPLAY_CONFIG` field in T3; `docs/design.md` "Load Balancing", "The graph", Weights bullet, in T1. | `CLAUDE.md` README sync rule. | `git diff -- README.md docs/design.md` in each task's commits |
| New scripts under `scripts/tuolumne/near_field_balance/` carry the BSD-3-Clause header with `SPDX-License-Identifier: BSD-3-Clause`, as `opt_profile.py` does. | Repository licensing. | `grep -L SPDX scripts/tuolumne/near_field_balance/*` empty |
| Jobs that T4 measures run from `N/stage/`: `bin/maintain_replay`, `COMMIT` (`git rev-parse HEAD` at staging), `DIRTY` (`git status --porcelain -- src examples`, empty), `build_config.txt`, `MD5`. The job script echoes those files, never `git rev-parse HEAD` at run time. | Builds may change between submission and start. | `md5sum` of the staged binary against `MD5`; the job log's provenance block |
| A launch is judged by its `REPLAY_DONE` line, not its exit code. | Multi-node launches segfault at exit after finishing (`Known_issues.md`). | the script's `### launch ... done=` lines |
| Commits prefixed `[NFB-T<n>]`; design-doc and log edits in their own `docs(tasks)` commits. | T5's revert path reverts by prefix. | `git log --oneline origin/develop..HEAD` |

### Deliberate deviations

- **Canopy's default stays `ParticleCount`, even on KEEP.** Flipping it would
  change the ownership, and with it the reduction order and internal-artifact
  hashes, of every Solver-based test at np > 1 (`LaplaceSolve`, `SingleSolve`,
  `CartesianTaylorSolve`, `FarFieldContract`, `DownwardSweep`, `MultiSolve`),
  and so require their full SERIAL and HIP gate. The hand-over note proposes
  the `NearFieldWork` default for Beatnik's `FmmParams` instead.
- **`_full_setup` repartitions a second time under `NearFieldWork`.** Its
  comment (`src/Canopy_Solver.hpp:1000-1004`) explains why it does not
  re-partition: a second partition can trigger a second large migration. Under
  the opt-in `NearFieldWork` that one extra adaptive repartition and migration
  per `setup()`/`rebuild()` is accepted, because without it a run whose tree
  is kept (`AdmissibleTopology`) would stay particle-balanced until its first
  topology change. T2 rewrites that comment to name the exception.
- **New leaves get an estimate, not their exact work.** Exact work for a new
  leaf needs a dual-tree traversal of the new tree before ownership exists,
  about the cost of the traversal inside `comm_plan_build`. Leaves that survive
  a topology change get exact lists; on the replay under `ex`, 66–121 of
  about 18,900 leaves change key per evaluation (R2).
- **`--partition-weight` names its bad value.** The other enum options of
  `maintain_replay` set `bad` and print only the usage (`:514-535`); this one
  also prints the line in Conventions, so T3's failure direction is
  attributable to the option.

## Current state

- `partition_cells` builds the graph with constraint 0 = `global_count` for a
  leaf and 0 for an internal cell (`src/Canopy_TreePartitioner.hpp:599-605`),
  calls `ParMETIS_V3_PartKway` or `ParMETIS_V3_AdaptiveRepart` with `wgtflag 3`
  and `ubvec = 1 + imbalance_tolerance` per constraint (`:625-657`), and
  gathers parts with one `MPI_Allgatherv` (`:671-679`). At np 1 it returns
  before any collective (`:487-492`).
- `partition()` and `repartition()` are its only callers (`:1115-1125`,
  `:1152-1165`). The Solver calls `partition()` in `_full_setup` (`:966-970`)
  and `repartition()` only in `_finish_topology_change` (`:1048-1050`), which
  `rebalance()` (`:565-588`) and both `auto_maintain` policies' Rebalance
  paths reach. `tests/tstTreePartitioner.hpp` calls `partition`, `repartition`
  and `vote_internal_owners` directly.
- The profiling diag block (`:692-779`) contains an `H2 SCRATCH` block
  (`:757-766`) that prints a `[H2SCR]` line to stderr.
- `CommunicationPlan::p2p_plan().neighbor_lists` maps each owned leaf key to
  its P2P neighbour keys, itself included (`src/Canopy_CommunicationPlan.hpp:118-136`).
  Nothing computes per-leaf pair work. `P2P` counts inter-leaf pairs per
  evaluation on the device (`src/Canopy_P2P.hpp:1558-1575`), after the
  partition is fixed.
- `_rank_imbalance` is the particle-count imbalance from one `MPI_Allreduce`
  (`src/Canopy_Solver.hpp:816-833`). It feeds `MaintenanceReport::rank_imbalance`
  (`:299-300`, `:860`) and the `RankImbalance` decision (`:900-909`).
- `FmmConfig` (`src/Canopy_Solver.hpp:73-207`) has no weight selector;
  `docs/design.md:43-49` describes constraint 0 as particle work.
- `maintain_replay` (`examples/06_maintain_replay/maintain_replay.cpp`, built
  only in a profiling build) parses options with `getopt_long`: the option
  enum (`:449-468`), `long_opts` (`:469-496`), the switch (`:499-562`); an
  unknown enum value sets `bad`, which prints the usage (`:384-419`) and
  returns 1 (`:563-569`). `REPLAY_CONFIG` is printed at `:594-623`. `measure`
  (`:216-266`) prints per call a `CANOPY_TIMER <ctx> key=<k> min_s max_s mean_s`
  line for every timer key plus `drv_call_wall` (fenced wall of the call);
  `<ctx>` is `run=<label> np=<n> state=<setup|solve|maintain> level=<l>`.
  `print_medians` (`:271-297`) prints `REPLAY_MEDIAN ... n=12 median_mean_s median_max_s`
  per state and key at the end, then `REPLAY_DONE`. P2P keys are `p2p_total`,
  `p2p_ghost_comm`, `p2p_intra_kernel`, `p2p_inter_kernel`
  (`src/Canopy_Profiling.hpp:172-175`); maintain keys include `repartition`,
  `rebalance_total`, `comm_plan_build`, `partition` (`:98-187`).
- Replay measurements on `dense/` (`count`-equivalent, today's code):
  - `ex` np 4 (`/p/lustre5/stewartj/Canopy/opt_baseline/runs/rep_exact_np04.log`,
    job `f3pyUehLtCaK`): maintain `drv_call_wall` max 0.303 s, solve 0.586 s,
    setup 0.572 s; `p2p_total` 0.363 / 0.182; 12 × `Rebalance`/`KeysChanged`,
    `keys_changed` 66–121, `leaves` ≈ 18,900, `imbalance` ≈ 0.02.
  - `adm` np 4 (`rep_adm_np04.log`, same job): `p2p_total` 0.475 / 0.245.
  - `adm` np 16 (`build-tuolumne/maintain_replay/replay_t6_L7_dense_np16.f3po4qi1KLiT.log`
    in the main checkout): solve `drv_call_wall` 0.687 max / 0.315 mean,
    maintain 0.070 s, setup 0.748 s; `p2p_total` 0.498 / 0.129; 12 × Migrate.
- `scripts/tuolumne/opt_profile/opt_profile.py` parses `REPLAY_MEDIAN` lines
  only (`parse_replay`, `:69-78`) and sums `median_max_s` per state.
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
> in the clone. When the diff is empty it reruns nothing that needs a build: it
> reuses the implementing session's binaries and job outputs, which the log's
> `**Commits:**` and `**Jobs:**` lines name, and judges the exit criterion from
> them (rerunning a test binary that already exists is allowed). It recompiles
> only when the diff is non-empty, and then only the task's Build budget targets.

## Task sequence

Shared definitions:

- **Clone** `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance`;
  **Build** its `build-tuolumne/`.
- **Gate** `flux batch scripts/tuolumne/run_ctest_near_field_balance.flux <tag> '<stems>' <serial|both>`
  from the clone; job log `build-tuolumne/canopy-ctest-nfb.<jobid>.log`, each
  `LastTest.log` copied to `build-tuolumne/ctest-nfb-<tag>-{serial,hip}.<jobid>.LastTest.log`.
  "Gate passes" means every `rc` it prints is 0.
- **`N`** = `/p/lustre5/stewartj/Canopy/opt_near-field-balance/` (Validation
  at scale).
- **Replay job** `flux batch N/stage/jobs/run_nfb_replay.n<nodes>.<queue>-<t>m.flux <stage> <run_dir> <np> <policies> <weights> <reps>`
  (T3 defines the script and writes the copies; the copy's directives carry
  nodes, queue, limit and bank, and nothing scheduler-related goes on the
  command line).

### T1 — Per-leaf P2P work and the work-weighted partition — **DONE**

**Depends on:** none.

**Fill in:**

- `build-tuolumne/` in the clone (branch `opt/near-field-balance` off
  `develop`), which **Do** step 1 creates and configures (spack environment
  per `systems/tuolumne/claude.md` §1).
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
  - the size check folded into `n_minmax` (`:494-501`);
  - the `NearFieldWork` AdaptiveRepart check and PartKway rerun of
    Approach, "Weights";
  - the four-argument `repartition` overload (beside `:1152-1165`);
  - the diag additions of Approach, "Diagnostics".
- `tests/tstCommunicationPlan.hpp`: tests `p2pLeafWork` and
  `nearFieldWorkBalance` (below), registered as `TEST( CommunicationPlan, … )`
  beside `:1150-1200`.
- `docs/design.md`: the Weights bullet (`:43-49`) states both constraint-0
  weights, the scaling and the fallback.

**Removes:** the `H2 SCRATCH` block (`src/Canopy_TreePartitioner.hpp:757-766`)
and its `[H2SCR]` output.

**Reference:** `src/Canopy_TreePartitioner.hpp:413-782` (diag block `:692-779`);
`src/Canopy_CommunicationPlan.hpp:118-136`, `:706-731`, `:1355-1386`,
`:1559`; `tests/tstTreePartitioner.hpp:893-964` (balance-measurement pattern,
fixture guards), `:46-75` (clustered fixture);
`tests/tstCommunicationPlan.hpp:80-95` (build → partition → plan pattern).

**Do:**

1. In the clone, configure `build-tuolumne/` with `run_cmake_tuolumne.sh`. Commit the Gate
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

**Met.** Gate job `f3qwnVuBHpZ5` at `095e77c` (`rc_serial=0`) ran 12/12
entries, `CommunicationPlan` and `TreePartitioner` at SERIAL np 1–6, and
every entry passed. Its LastTest.log shows `p2pLeafWork` and
`nearFieldWorkBalance` `[ OK ]` on all 21 rank instances. The latter
includes the one-short `leaf_work` throwing `std::invalid_argument` on every
rank, at np 1–6. `[nfb]` count/near: np 2 1.3636/1.0283, np 3
1.7618/1.0498, np 4 1.5717/1.0494, np 5 1.8267/1.0499, np 6
2.1861/1.0300, with fallback 0 everywhere. At np 2 and np 6, `AdaptiveRepart`
missed `ubvec` (1.0689, 1.1521), and the `PartKway` rerun of Approach,
"Weights" was kept. The build logs `build-t1.log`, `build-t1-diag.log` and
`build-t1-kway.log` have no warnings. `git grep 'H2 SCRATCH\|H2SCR' src` is
empty. The `docs/design.md` Weights bullet is updated in `c364a41`.

### T2 — Solver selects the weight; setup work pass; work-based rank imbalance — **DONE**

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
  - `_rank_imbalance` (`:816-833`) and the `MaintenanceReport::rank_imbalance`
    comment (`:299-300`); the `auto_maintain` comment (`:623-625`), the
    `FmmConfig::rebalance_imbalance_tolerance` comment (`:198-201`) and
    `_fill_report`'s collective note (`:835-836`) name the active weight.
- `tests/tstMultiSolve.hpp`: trailing `PartitionWeight partition_weight` and
  `double rebalance_imbalance_tolerance = 0.10` parameters on
  `testMultiStepGravity` (after `empty_leaf_pairs`, `:295`), copied into `cfg`
  beside `:468`, and passed through by `testAutoAdmissibleArm`;
  `MaintainTrace::setup_imbalance` and `setup_work_imbalance` (filled right
  after `setup()`; the latter from `p2p_leaf_work` and one `MPI_Allgather`);
  `TEST( MultiSolve, NearFieldWorkPartition )`.
- `README.md`: a `partition_weight` row after `maintain_policy` (`:67`); the
  `rebalance_imbalance_tolerance` row (`:69`) and the "Between timesteps" text
  (`:159`) state the imbalance of the active weight.

**Removes:** the sentence of the `_full_setup` comment that says setup never
re-partitions (`:1000-1004`), replaced by the statement of when it does.

**Reference:** `src/Canopy_Solver.hpp:299-300`, `:816-833`, `:879-948`,
`:953-1085`; `tests/tstMultiSolve.hpp:1500-1520` (`AutoMaintain`),
`:1842-1870` (`AutoAdmissible`, trace pattern), `:840-876` (trace fields).

**Do:**

1. Implement; commit `[NFB-T2]`.
2. `NearFieldWorkPartition`, at every np:
   - **Exact arm**: `testMultiStepGravity( Mode::Auto, "NearFieldWork", … )`
     with `AutoMaintain`'s arguments (`npp 200`, 5 steps, `pos_tol 4.5e-4`,
     `vel_tol 1.3e-3`), `clustered = false` and `NearFieldWork`: the FMM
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

**Met.** Gate job `f3qxWf5edR1q` at `f3ba289` (`rc_serial=0 rc_hip=0`) ran
SERIAL np 1–6 (6/6) and HIP np 1–4 (4/4), every existing MultiSolve test
included. Both `LastTest.log`s show `MultiSolve.NearFieldWorkPartition` `OK`
on every rank at every np. Its tolerance-0 arm took one `RankImbalance` step
of 8 at np 2–6, and the default-tolerance arm took 0 of 8. At np ≥ 2,
`setup_imbalance` equals `setup_work_imbalance` (0.016–0.048). The exact arm
on `clustered = false` is within `AutoMaintain`'s bounds: worst case
`max_pos_rel` 2.21e-4 and `max_vel_rel` 6.19e-4 at np 5. These match
`AutoMaintain`'s own values to about 1e-12. The four-file `git diff 095e77c..HEAD`
is empty. `build-t2.log` and `build-t2-unclustered.log` hold only the four
existing HIP `-Wpass-failed` occupancy notes, all in Kokkos headers.

### T3 — Replay option, job script, comparison script, smoke — **DONE**

**Depends on:** T2.

**Fill in:**

- `examples/06_maintain_replay/maintain_replay.cpp`: `OPT_PARTITION_WEIGHT`
  after `OPT_EMPTY_PAIRS` in the option enum (`:449-468`); `{ "partition-weight", required_argument, … }`
  after `"empty-leaf-pairs"` (`:482`); its `case`: `count` →
  `PartitionWeight::ParticleCount`, `near-field` → `NearFieldWork`, any other
  value prints the Conventions line on rank 0's stderr and sets `bad`;
  `partition_weight=count|near-field` after `empty_leaf_pairs=` in
  `REPLAY_CONFIG` (`:594-623`); a usage line after `--empty-leaf-pairs`
  (`:401-402`).
- `README.md`: `[--partition-weight count|near-field (count)]` in the
  `maintain_replay` synopsis after `--empty-leaf-pairs` (`:403`), and one
  sentence in the paragraph that begins "`--bbox-tol` sets all six
  bounding-box tolerances" (`:412`) saying what it selects; a sentence naming
  `scripts/tuolumne/near_field_balance/` after the job-script list (`:421-429`);
  the `MaintenanceReport` table's `rank_imbalance` row (`:194`) names the
  active `partition_weight` (T2 review nit 1).
- `scripts/tuolumne/near_field_balance/stage_nfb.sh <build_dir> <stage_dir>`:
  copies `examples/06_maintain_replay/maintain_replay` into `<stage>/bin/`
  and writes `COMMIT`, `DIRTY`, `build_config.txt` and `MD5`, as
  `scripts/tuolumne/opt_profile/stage_opt_profile.sh` does for its three
  drivers.
- `scripts/tuolumne/near_field_balance/run_nfb_replay.flux <stage> <run_dir> <np> <policies> <weights> <reps>`:
  `# flux:` directives `--job-name=canopy-nfb-replay`, `--nodes=1`,
  `--exclusive`, `--time-limit=15m`, `-q pdebug`, `--bank=unm`,
  `--output=/p/lustre5/stewartj/Canopy/opt_near-field-balance/logs/{{name}}.{{jobid}}.log`.
  The `--nodes` it launches on come from `<np>`, so each size runs from a
  copy whose directives match (Approach, "Validation at scale"). Environment and exports as
  `scripts/tuolumne/run_maintain_replay_t6_np16.flux`; provenance echoes the
  stage's `COMMIT`, `DIRTY`, `build_config.txt` and the binary's md5 against
  `MD5`. `<policies>`, `<weights>` and `<reps>` are comma lists (`ex,adm`;
  `count,near-field`; `a,b`). For each rep, policy and weight, in that
  nesting, one launch: `flux run --ntasks=<np> --nodes=<np/4, min 1> --exclusive --gpus-per-task=1 --cores-per-task=8 --setopt=mpibind=verbose:1 <stage>/bin/maintain_replay <policy args> --partition-weight <w> --label <tag> /p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`
  with stdout and stderr to `<run_dir>/<tag>.log` (weight `near-field` tags as `near`; any other
  weight tags as itself). After each, `### launch <tag> rc=<rc> done=<0|1>`
  (`done` = the log has `REPLAY_DONE`); last line `### nfb status=<0|1>`
  (0 when every launch has `done=1`).
- `N/stage/jobs/`: the four copies of `run_nfb_replay.flux` in the Jobs
  table, each differing from the committed script only in the `--nodes`,
  `-q` and `--time-limit` lines (the 1-node `pdebug` 15 min copy is
  identical to it).
- `scripts/tuolumne/near_field_balance/compare_weight.py <run_dir>... [--csv FILE]`:
  reads every `<tag>.log`, computes the figures of Approach, "Validation at
  scale", per launch, groups by (policy, np, weight), and prints per
  (policy, np) both weights' rep means and spreads, $P_{\text{inter}}$,
  $P_{\text{ghost}}$, the maintain `repartition` and `comm_plan_build`
  `median_max_s`, the mean `REPLAY ... imbalance=`, each verdict-rule clause
  that applies to that row as `PASS`, `FAIL` or `CLOSE`, the void check, and a
  final `VERDICT KEEP|REJECT|VOID|NEEDS-REPEAT <np list>`. `--csv` writes
  one row per (policy, np, weight). It exits 1, naming the file and the
  field, when a log lacks `REPLAY_DONE`, or when two logs of one (policy, np)
  have `REPLAY_CONFIG` records differing in any field but `run` and
  `partition_weight`. With one rep per arm it prints the spread as `n/a`
  and marks no clause `CLOSE`. Imports `KV` and `parse_replay` from
  `scripts/tuolumne/opt_profile/opt_profile.py`.

**Removes:** nothing.

**Reference:** `examples/06_maintain_replay/maintain_replay.cpp:445-623`;
`scripts/tuolumne/run_maintain_replay_t6_np16.flux` (environment, launch
line); `scripts/tuolumne/opt_profile/stage_opt_profile.sh`,
`opt_profile.py:47-78`.

**Do:**

1. Implement the option and README; commit `[NFB-T3]`. `make -j 32 maintain_replay`.
2. Write the three scripts; commit `[NFB-T3] scripts`.
3. Write the four copies into `N/stage/jobs/`. For each, `diff` against the
   committed script shows only the `--nodes`, `-q` and `--time-limit` lines,
   and `bash -n` passes; quote both in the log.
4. `stage_nfb.sh build-tuolumne N/stage_t3`; submit
   `flux batch N/stage/jobs/run_nfb_replay.n1.pdebug-15m.flux N/stage_t3 N/runs/t3_smoke 4 ex count,near-field,bogus a`
   and wait (three launches at np 4, about 3 min).
5. Run `compare_weight.py N/runs/t3_smoke` after moving `ex_bogus_np04_a.log`
   aside (to `N/runs/t3_smoke_bogus/`); then copy the smoke directory to
   `N/runs/t3_theta/`, edit `theta=0.3` to `theta=0.4` in the `near` log's
   `REPLAY_CONFIG`, and run it on that copy.

**Exit criterion:**

- `make -j 32 maintain_replay` shows no warning naming `maintain_replay.cpp`
  or a T1/T2 file.
- The smoke job's log has `### launch ex_count_np04_a rc=0 done=1` and
  `### launch ex_near_np04_a ... done=1`, and the two launch logs'
  `REPLAY_CONFIG` lines contain `partition_weight=count` and
  `partition_weight=near-field`.
- `### launch ex_bogus_np04_a rc=1 done=0`; its launch log contains
  `maintain_replay: --partition-weight: unknown value 'bogus' (count|near-field)`
  and no `REPLAY_CONFIG` line.
- `compare_weight.py N/runs/t3_smoke` exits 0 and prints an `ex` np 4 row with
  both weights' $E^{*}$, $S$, $P$ and $B$; on `N/runs/t3_theta` it exits 1
  naming `theta`. Both outputs are quoted in the log.

**Met.** `make -j 32 maintain_replay` recompiled `maintain_replay.cpp`
(`build-tuolumne/build-t3.log`, no warning). Smoke job `f3qxiUwZCkFH`
(`N/stage/jobs/run_nfb_replay.n1.pdebug-15m.flux`, byte-identical to the
committed script; stage `N/stage_t3` at `9ac0492`, md5 `fef663c0…`, matching
`MD5`) printed `### launch ex_count_np04_a rc=0 done=1`,
`### launch ex_near_np04_a rc=0 done=1` and `### launch ex_bogus_np04_a rc=1 done=0`.
The two `REPLAY_CONFIG` lines carry `partition_weight=count` and
`partition_weight=near-field`. The bogus log has the
`unknown value 'bogus' (count|near-field)` line and no `REPLAY_CONFIG`.
`compare_weight.py N/runs/t3_smoke` exits 0 with the `ex` np 4 row
($E^{*}$ 0.7166/0.7766 s, $S$ 0.618/0.801 s, $P$ 1.965/1.996, $B$ 12/12,
count/near) and `VERDICT INCOMPLETE missing …`. On `N/runs/t3_theta` it
exits 1 naming `theta`. The four copies in `N/stage/jobs/` differ from the
committed script only in their directive lines, and `bash -n` passes on each.

### T4 — Replay runs at np 4–64 and the verdict — **DONE**

**Depends on:** T3.

**Fill in:** nothing in the tree. The log records the jobs, the table and the
verdict; `N/results/` holds the outputs.

**Removes:** nothing.

**Reference:** Approach, "Validation at scale" (arms, jobs, figures, verdict
and noise rules).

**Do:**

1. `git diff 9ac0492..HEAD -- src examples` is empty (else rebuild
   `maintain_replay` and say why).
   `bash scripts/tuolumne/near_field_balance/stage_nfb.sh build-tuolumne N/stage`;
   `DIRTY` is empty; `md5sum N/stage/bin/maintain_replay` equals `MD5`.
2. Confirm each copy in `N/stage/jobs/` still `diff`s against the committed
   script in only its three directive lines. Submit the four replay jobs
   (`<reps>` = `a,b`), with `J` = `N/stage/jobs`:
   - `flux batch J/run_nfb_replay.n1.pdebug-15m.flux N/stage N/runs/np04 4 ex count,near-field a,b`
   - `flux batch J/run_nfb_replay.n4.pdebug-20m.flux N/stage N/runs/np16 16 ex,adm count,near-field a,b`
   - `flux batch J/run_nfb_replay.n8.pbatch-20m.flux N/stage N/runs/np32 32 ex count,near-field a,b`
   - `flux batch J/run_nfb_replay.n16.pbatch-30m.flux N/stage N/runs/np64 64 ex,adm count,near-field a,b`

   Record each job ID on the log's `**Jobs:**` line with its queue wait and
   run time, and wait for all four.
3. Audit: each job ends `### nfb status=0`; every launch log's `REPLAY_CONFIG`
   matches its tag (policy, np, `partition_weight`) and every `REPLAY_MEDIAN`
   has `n=12`. A job that fails the audit is resubmitted once unchanged; a
   second failure of the same kind stops the task.
4. `python3 scripts/tuolumne/near_field_balance/compare_weight.py N/runs/np04 N/runs/np16 N/runs/np32 N/runs/np64 --csv N/results/compare_weight.csv | tee N/results/compare_weight.txt`.
   If it prints `NEEDS-REPEAT`, resubmit those np's jobs with `<reps>` = `c,d`
   into the same run directories, then rerun the comparison.
5. Apply the verdict. On VOID, record it and stop for the user.

**Exit criterion:** the log's `## T4` section holds the comparison table and
exactly one of VOID, KEEP or REJECT, matching `compare_weight.py`'s final
`VERDICT` line (no `NEEDS-REPEAT` left), each clause stated with both numbers:
the void check ($P$ of every `count` arm at np ≥ 16, or the failing value), and
for KEEP/REJECT every $E^{*}$, $P$ and $B$ clause with its PASS/FAIL. Every
job's ID, nodes, queue, limit and run time is on the `**Jobs:**` line.

**Met.** The verdict is **REJECT**, matching `compare_weight.py`'s final line
`VERDICT REJECT` (log, `## T4`).
- **Void check:** passes. The `count` $P$ values are `ex` 3.7375/5.0209/6.5353
  at np 16/32/64 and `adm` 3.1542/4.8389 at np 16/64.
- **Deciding clauses** (near/count):
  - `ex` $E^{*}$ fails at np 32 (0.6316/0.5778 = 1.0932) and np 64
    (0.8032/0.7089 = 1.1329), and at np 4 (1.0854 > 1.02).
  - `adm` $E^{*}$ fails at np 16 (1.2772) and np 64 (2.4204), and `adm` $B$
    fails at 2 vs 0 and 8 vs 0.
  - Passing: `ex` np 16 $E^{*}$ (0.9928), and the three `ex` $P$ clauses
    (0.9468, 0.9629, 0.9766).
- **Jobs:** `f3qxmkoZxAxo` (np 4), `f3qxmm5kQLM5` and `f3qxp2BSarsH` (np 16,
  reps a–d), `f3qxmmNctALf` and `f3qxp2TPh8iT` (np 32, reps a–d), and
  `f3qxmmemrLSb` and `f3qy7GocYGZV` (np 64, reps a–d).

### T5 — Settle: hand-over note, revert on REJECT — **DONE**

**Depends on:** T4.

**Fill in:**

- `tasks/handover_near-field-balance.md` (new), per Approach, "Hand-over
  note", for the T4 verdict.
- **KEEP.** Nothing else in the tree. The user merges `opt/near-field-balance`
  into `develop`.
- **REJECT.** `git revert` of every `[NFB-T1]`, `[NFB-T2]` and `[NFB-T3]`
  commit, newest first; an `Optimizations.md` entry "Balance near-field P2P
  work across ranks" stating the T4 np 32 and 64 `ex` figures, the failing
  clause, the job IDs and this design's T4, with R2 or R4 named when the T4
  table points to it. The user merges the branch, which carries the record
  and the note into `develop`.
- **VOID.** The note only. The Canopy code stays on the branch, unmerged, for
  the user's decision.

**Removes:** KEEP: nothing. REJECT: `PartitionWeight`,
`FmmConfig::partition_weight`, `p2p_leaf_work`, the work overloads, the work
pass, the work branch of `_rank_imbalance`, the diag additions, their tests,
`--partition-weight`, `scripts/tuolumne/near_field_balance/`,
`scripts/tuolumne/run_ctest_near_field_balance.flux`, and their README and
`docs/design.md` text (all by the reverts). VOID: nothing.

**Reference:** Approach, "Hand-over note"; the Beatnik files it names, read
only.

**Do:**

1. Read each Beatnik file the note names, read only, and record
   `git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik rev-parse HEAD`.
   Re-anchor every line number to that commit.
2. Write the note; commit `docs(tasks): near-field-balance hand-over note`.
3. Apply the verdict's tree changes and commit them on `opt/near-field-balance`.

**Exit criterion:**

- The note is committed on `opt/near-field-balance` (`git log --oneline origin/develop..HEAD`
  lists its commit), names the verdict, the branch, the Canopy SHAs and the
  Beatnik HEAD, holds T4's table, and has sections B1–B9 each naming an
  absolute Beatnik path and an anchor that `grep -n` finds in that file at
  the recorded HEAD (each `grep` quoted in the log). On KEEP B1–B9 carry
  edits; on REJECT and VOID only B8 does.
- `git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik status --porcelain`
  is identical before and after the session (both quoted in the log).
- KEEP: `git log --oneline origin/develop..HEAD` lists every `[NFB-T1]`,
  `[NFB-T2]` and `[NFB-T3]` commit and the note's, and no revert. REJECT:
  `git log --oneline origin/develop..HEAD` lists a revert of each `[NFB-T*]`
  code commit; `git diff <pre-T1 origin/develop>..HEAD -- src tests examples scripts README.md docs`
  is empty; `grep -n 'Balance near-field P2P work' Optimizations.md` finds
  the entry, committed on the branch.

**Met.** REJECT branch (log `## T5`).
- `git log --oneline origin/develop..HEAD` lists the 12 reverts
  (`7ac4ddb` … `acb069a`), one per `[NFB-T*]` code commit, the
  `Optimizations.md` commit `c4604e3`, the note's commit `c448b49` and its
  follow-up `f38eb6e`.
- `git diff d5fe89d..HEAD -- src tests examples scripts README.md docs` is
  empty (0 bytes); the `git grep` for `PartitionWeight`, `partition_weight`,
  `p2p_leaf_work`, `partition-weight` and `near_field_balance` there finds
  nothing.
- `grep -n 'Balance near-field P2P work' Optimizations.md` finds `:48`.
- `tasks/handover_near-field-balance.md` names REJECT, the branch, every
  Canopy SHA and Beatnik HEAD `b70cfa6`, holds T4's tables and has B1–B9;
  each anchor was found by `grep -nF` in its absolute Beatnik path at that
  HEAD, and only B8 carries an edit.
- Beatnik's `git status --porcelain` is identical before and after.

## Known risks

- **R1 — Scaled weights lose the small leaves.** With $K = 2^{26}$ a leaf
  far below the mean rounds to its floor of 1. Presents as a `near` arm whose
  $P_{\text{inter}}$ stays well above its `REPLAY ... imbalance=` (the work
  imbalance the partition targeted). If they disagree only at high np, raise
  $K$ (the bound is `INT32_MAX` minus one per leaf).
- **R2 — Stale or estimated work.** Under `ex` every evaluation repartitions,
  and new leaves take $n_t \rho$. On `dense/` 66–121 of about 18,900 leaves
  change key per evaluation, so the fallback covers under 1 % of leaves.
  Presents as `ex` `near` with $P$ well above `adm` `near` at the same np
  (under `adm` the tree is kept, so every leaf's work is exact after the setup
  work pass). The replay has no diag lines; the exact-work traversal (Out of
  scope) is the next step if this shows, recorded in `Optimizations.md`.
- **R3 — Particle imbalance under a work partition.** P2M, L2P and memory
  scale with particle count, which `NearFieldWork` does not balance.
  Presents as `upward_total`/`l2p` max rising in the `near` arm, or as more
  `AdmissibleTopology` Rebalances. Distinguish by $B$ and the per-phase max: a
  work metric that drifts after each Migrate (counts move, lists stay) raises
  `RankImbalance` Rebalances, whereas a P2M/L2P shift raises those phases' max
  without more Rebalances.
- **R4 — The slow rank is slow for another reason.** `p2p_total` includes
  `p2p_ghost_comm`. If the `count` arm's $P$ is driven by ghost communication
  ($P_{\text{ghost}}$ high, $P_{\text{inter}}$ near 1), work weights will not
  help; the verdict is REJECT with that reason in `Optimizations.md` and the
  note.
- **R5 — ParMETIS cannot meet the tolerance.** With a few very heavy leaves
  (dense surface folds) a 5 % tolerance on constraint 0 is infeasible;
  ParMETIS returns a partition anyway and may trade band balance for it.
  Presents in T1 as `near` above 1.10 at high np with `count` well above 1.20.
  Do not loosen the assertion: record the measured values and stop for the
  user.
- **R6 — The replay is not Beatnik's step.** The replay measures Canopy's
  evaluation on 12 consecutive levels; Beatnik's step adds its own phases and
  the wait in `ff_rev_distribute`, which the slowest-rank $E$ stands in for.
  A KEEP here is a Canopy verdict; the note's verification section lets
  Beatnik confirm the step-level effect in its own pipeline.
- **R7 — Setup work pass cost.** One extra repartition, migration and plan
  build per `setup()`/`rebuild()`. Presents as a larger $S$ in the `near` arms
  (today 0.57 s at np 4, 0.75 s at np 16). $E^{*}$ carries it at 1/200 per
  evaluation; if $S_{\text{near}}$ exceeds $2 S_{\text{count}}$, record it in
  the log and `Optimizations.md`.
- **R8 — Queue wait in `pbatch`.** The np 32 and 64 jobs (8 and 16 nodes) may
  wait hours, and T4 waits on them in-session because each runs well under 20
  minutes. If a session cannot wait, it records the submitted IDs on
  `**Jobs:**` and stops; the next session on T4 resumes at the audit.
