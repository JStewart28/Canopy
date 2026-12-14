# Multi-node and cold-start scaling: cold communication, the cold operator build, comm-plan marks, repartition

**Status:** NOT STARTED

## Problem

Beatnik's production FMM problem is the 483,074-vertex rising bubble:
Cartesian-Taylor order 3, θ = 0.3, ncrit 64, root half-width quantized, three
charge components. Its strong scaling was profiled at np 1, 4, 16, 32 and 64
on Canopy `9cb0682`, at 4 ranks per node with one MI300A APU per rank
(`../beatnik/reports/steve_profiling/README.md`;
`../beatnik/tasks/steve-profiling-progress-log.md`, `## T5`). Steady s/step is
4.306, 2.139, 1.445, 1.355 and 1.385, so scaling stops at np 32. Four
multi-node costs from that profile are this design's subject. Each is a Canopy
cost recorded in Beatnik's `Optimizations.md`, "Far-field (FMM) evaluation":

1. **Cold-evaluation communication grows with node count.** In the `first`
   sample (one cold evaluation plus two warm ones, averaged; ms per
   evaluation), P2P ghost comm is 6.6 / 81.5 / 157.3 ms at np 16 / 32 / 64.
   L2L comm is 15.0 / 56.7 / 120.1 ms. The M2L shared-locals Allreduce is
   103.8–153.2 ms and the M2M Allreduce 102.1–125.5 ms from np 4 on. The M2M
   Allreduce is 39.1 ms even at np 1. Steady values of the same phases are
   1.7–16.9 ms.
2. **Steady `repartition` rises at np 64.** It is 0.080 s/step at np 32 and
   0.257 s/step at np 64, and it lifts `ff_maintain` from 0.273 to 0.412
   s/step.
3. **The cold operator-table build (S4) does not scale.**
   `ilist_s4_op_table_build` in the `first` sample is 137.7 ms at np 1 and
   still 72.4 ms at np 64. From np 16 on it is the largest part of the cold
   interaction-list build. In steady state it is ≤ 0.05 ms, because the
   operator cache holds every key after the first evaluation.
4. **The indexed comm plan's send marks grow as cells × ranks.**
   `_m2l_send_mark` and `_p2p_send_mark` hold `cells × nprocs` bytes on every
   rank over the replicated global cell list
   (`src/Canopy_CommunicationPlan.hpp:369-378`). Both are re-zeroed on every
   plan build (`:1401-1405`), which under `ExactTopology` means every
   evaluation.

Costs 1 and 3 are paid on the cold path:

- **Once per process:** first use of GPU-aware MPI, lazy connection set-up,
  lazy loading of HIP code objects.
- **Once per `Solver`:** pool reservation, first registration of buffers, an
  empty operator cache.
- **Once per `Solver::setup`:** Beatnik calls `setup` again whenever the source
  set changes shape (`../beatnik/src/Beatnik_FarFieldInterface.hpp:1628-1666`).

Costs 2 and 4 are paid on every evaluation.

**End state.**

- One measurement on Canopy's own drivers at np 16, 32 and 64 has split every
  cold-comm excess into four parts: rank skew, once-per-process,
  once-per-`Solver`, and the remainder.
- The split decides which fixes are taken.
- S4 builds its missing columns with the host threads, bit-identical to the
  serial build.
- The send marks are `O(cells)` per rank.
- Every taken fix has been kept or reverted under the opt_profile acceptance
  rule.
- One Beatnik `profile_bubble` sweep has confirmed the kept fixes on the
  bubble.
- Beatnik's three `Optimizations.md` entries are settled: deleted if their fix
  is kept, extended with the measured result if it is not.

**Out of scope:**

- Steady-state communication that stays flat from np 16 to 64, and the steady
  M2L shared-locals Allreduce growth (11.0 → 16.9 ms). The latter is the
  downward-sweep per-depth loop, Beatnik canopy_profiling O10.
- Near-field load imbalance (`ff_rev_distribute`).
- The replicated dual-tree traversal.
- The Laplace basis's `build_m2l_operators`.
- Beatnik code. No Beatnik source changes. Beatnik is only rebuilt against the
  branch in V1j.

## Approach

**Measure, then fix what the measurement names.** The measurement runs on
Canopy's two profiling drivers, not on Beatnik:

| Driver | What it gives |
|---|---|
| `maintain_replay` (`examples/06_maintain_replay/`) | Beatnik's FMM configuration exactly: CartesianTaylor order 3, three components, ncrit 64, θ 0.3, quantized root, cap 262,144 (`maintain_replay.cpp:98`, `:431-445`). It runs on the 483k deforming-sheet trajectory. One `Solver` per process; the first level is `setup` + the cold solve (`:775-778`). |
| `scaling_breakdown_ct` (`examples/05_scaling_breakdown/`) | A fresh `Solver` per repetition in one process, with rep 0 a warm-up (`scaling_breakdown.cpp:403-462`). Rep 0's cold solve minus rep 1's separates once-per-process costs from once-per-`Solver` costs. |

A Canopy driver build is one target and a Beatnik build is a full install
(10–11 min wall, 90–100 CPU-min), so iterating on Canopy drivers is the
affordable route. Beatnik confirms once, at the end (V1j/V1).

### Hypotheses the measurement separates

The fenced Canopy timers around a blocking call time everything the rank
waits for, not only the transfer. So a cold comm key can be large for reasons
other than communication.

| ID | Hypothesis | Signature | Separated by |
|---|---|---|---|
| H1 | **Rank skew.** The key absorbs a peer's slower preceding cold work: S4, which differs per rank; the cold M2L kernel, 150 ms cold against 11 ms steady at np 64. The M2L shared-locals Allreduce follows `run_m2l_all` directly (`src/Canopy_DownwardSweep.hpp:4441-4466`). | `<key>_wait` carries the excess when the wait split is on | T1's wait split |
| H2 | **Lazy connection set-up** to each new peer in Cray MPICH/OFI. | excess grows with distinct off-node peers; it falls under `MPICH_OFI_STARTUP_CONNECT=1` while launch time rises | env variant in T2 |
| H3 | **First GPU-aware MPI call** in the process (GTL initialization). | present at np 1 (M2M Allreduce 39.1 ms); absent in rep 1 of `scaling_breakdown_ct` | rep 0 − rep 1 |
| H4 | **Lazy HIP code-object loading** on a kernel's first launch. | the cold M2L kernel excess falls under `HIP_ENABLE_DEFERRED_LOADING=0` | env variant in T2 |
| H5 | **Per-`Solver` first use:** the `RegisteredBufferPool` first `reserve` and its NIC registration (`src/Canopy_RegisteredBufferPool.hpp:14-46`); first allocations. | present in rep 1's cold solve, absent in its warmA | rep 1 cold − warmA |
| H6 | **Per-`setup` cost** that recurs whenever Beatnik re-sets-up. | present in T1's `recold` state | `-S` in T1 |

Only H2, H5 and H6 can be reduced inside Canopy or its launch environment.
H1 is fixed where the skew comes from (S4 is T4). H3 and H4 can only be moved
earlier, not removed. They are reported, and T5 takes a fix only where the
total over a run falls.

### The instrument (T1)

- **Wait split.** `Canopy::Profiling::set_comm_wait_split(bool)` /
  `comm_wait_split_enabled()` is a run-time switch, default off, shaped like
  `set_reporting` (`src/Canopy_Profiling.hpp:44-68`). It exists, and does
  nothing, without `CANOPY_ENABLE_PROFILING`. When it is on,
  `Canopy::Profiling::comm_wait( MPI_Comm, const char* key )` times an
  `MPI_Barrier` into `key`. That call is placed immediately **before** each of
  these scopes, outside them, so the existing key keeps only the transfer:

  | Wait key | Placed before | Site |
  |---|---|---|
  | `m2m_allreduce_wait` | the `TIMER_M2M_ALLREDUCE` scope | `src/Canopy_UpwardSweep.hpp:647-653` |
  | `m2l_comm_wait` | `exchange_multipoles_for_m2l`'s first statement | `src/Canopy_DownwardSweep.hpp:3787` |
  | `m2l_allreduce_wait` | the `TIMER_M2L_ALLREDUCE` scope | `src/Canopy_DownwardSweep.hpp:4199-4204` |
  | `l2l_comm_wait` | `exchange_locals_after_l2l_at_depth`'s first statement | `src/Canopy_DownwardSweep.hpp:4232` |
  | `p2p_ghost_comm_wait` | `gather_ghost_particles`' first statement | `src/Canopy_P2P.hpp:791` |
  | `repartition_wait` | each `TIMER_REPARTITION` scope in `_finish_topology_change` | `src/Canopy_Solver.hpp:1049`, `:1063` |

  The new key constants sit in `src/Canopy_Profiling.hpp` beside their parents
  (`:96-157`). A barrier perturbs what follows it: a run with the split on is
  for attribution only, and no metric run turns it on.
- **Re-setup state.** `scaling_breakdown -S` calls `setup` a second time on
  the same `Solver` after warmA, then solves. This records states `resetup`
  and `recold`, the path Beatnik takes when a remesh changes the vertex count.
  `-W` turns the wait split on. `maintain_replay --comm-wait-split` does the
  same for the replay.
- **Cold states in the summary.** `opt_profile.py` (`scripts/tuolumne/opt_profile/`)
  gains two states:
  - the replay's first-level `solve` call, as state `first_solve`;
  - the scaling driver's warm-up rep (rep id ≤ 0), as `<state>_w0`, e.g.
    `cold_w0`.

  `parse_replay` reads only `REPLAY_MEDIAN` lines today (`opt_profile.py:69-79`),
  and `parse_scaling` drops warm-up reps, so neither cold quantity can
  otherwise be named in a metric.
- **The scale suite.** `scripts/tuolumne/opt_profile/run_scale_profile.flux`
  is new, a sibling of `run_opt_profile.flux` with the same arguments, `launch`
  helper and done-marker rule. It runs on 16 nodes, pbatch, `-t 45m`. Its
  configurations:

  | Config | np | Driver and arguments | Env |
  |---|---|---|---|
  | `ct_np{16,32,64}` | 16, 32, 64 | `scaling_breakdown_ct -N 500000 -l strong -q -S -r 3 -w 1` | — |
  | `ct_np{16,32,64}_wt` | same | the same plus `-W` | — |
  | `rep_exact_np{16,32,64}` | same | `maintain_replay --label exact_np<n> <dense>` | — |
  | `rep_exact_np{16,32,64}_wt` | same | the same plus `--comm-wait-split` | — |
  | `ct_np64_sc`, `rep_exact_np64_sc` | 64 | as `ct_np64`, `rep_exact_np64` | `MPICH_OFI_STARTUP_CONNECT=1` |
  | `rep_exact_np64_hl` | 64 | as `rep_exact_np64` | `HIP_ENABLE_DEFERRED_LOADING=0` |

  `<dense>` is `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.
  `-q` matches Beatnik's quantized root. An env variant whose variable T1
  finds undocumented on the system is dropped from the script, and the
  log says so.
- **Staging.** `stage_opt_profile.sh` gains an optional driver list after its
  two arguments, so a stage can hold only `scaling_breakdown_ct` and
  `maintain_replay`. Called with no list, it stages all three, as it does now.

### Fixes

- **T3: send marks over owned cells.** In both emitters a send mark is
  touched only for a cell this rank owns:
  - `emit_m2l_pair_indexed` reaches `_m2l_send_mark` only when
    `os == _rank` (`:1339-1347`);
  - `emit_p2p_pair_indexed` reaches `_p2p_send_mark` only for an owned
    target `t` (`:1358-1384`).

  `OWNER_SHARED` is never `_rank`. So the marks are indexed by a compact
  owned slot (`_owned_slot[i]`, −1 for a cell this rank does not own) times
  `_nprocs`. That makes them `n_owned × nprocs ≈ cells` bytes instead of
  `cells × nprocs`. The emission order, and with it every plan list, is
  unchanged.
- **T4: S4 over host threads.** `CartesianTaylorBasis::build_m2l_operators`
  (`src/Canopy_CartesianTaylorBasis.hpp:1185-1245`) is a serial loop of
  independent columns. Each column is `m2l_operator_block` (`:988-990`,
  `KOKKOS_INLINE_FUNCTION`) of one key, written to its own column.
  - The loop becomes a `Kokkos::parallel_for` over
    `Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>`, in the precedent
    style of `src/Canopy_CommunicationPlan.hpp:1083-1087`.
  - The per-key guards (`max_d` range, `unit_w[max_d] > 0`) move to a serial
    pass before the parallel loop, so an abort happens on the calling thread
    with its message intact.
  - The caller's single call for the whole missing set stays
    (`src/Canopy_DownwardSweep.hpp:3230-3236`).
  - Threads and not the device: the cache is host-resident
    (`_m2l_op_cache`, `m2l_host_operators_type`, `:849`) and is read on the
    host by the assembly.
  - Threads and not ranks: each rank needs most of the key set, and a
    column-set Allgather of `Nt × Ns` doubles per key (`:3155-3156`) would move
    more than the build costs.
- **T5: cold communication.** Coarse here. T2's split names the component and
  the fix.
- **T6: steady repartition.** Coarse here. T2 splits `repartition` into
  `partition_graph`, `partition_parmetis` and the rest (migration and
  ownership refresh). The candidates already recorded in `README.md`, "Future
  Optimizations", are confirmed or discarded by that split:
  - NBX peer discovery replacing the `MPI_Alltoall` of counts in
    `migrate_particles` (`src/Canopy_TreePartitioner.hpp:947`;
    `README.md:523-541`);
  - partition cost on small per-rank trees (`README.md:650-664`).

### Relation to Beatnik's canopy_profiling Phase S

`../beatnik/tasks/canopy_profiling.md`, "## Phase S", plans S0, a Beatnik-probe
campaign at icosphere levels 6 and 7 that depends on that design's V1, then
S1… fixes from it. This design does **not** depend on S0 and does not replace
it. It takes over, as T6's candidates, two of S1's listed candidates (NBX and
partition cost on small trees). It also takes O4 of that design ("Parallelize
the host operator-table build", NOT TAKEN there on steady shares) as T4, on
the cold-path evidence above. V2 records both hand-overs in that file. S0's
level-6/7 campaign and the replicated-DTT candidate stay there.

### Build budget

Canopy is header-only, so every test or driver target recompiles the whole
library. Builds here are the minimum that verifies each task.

| Task | Targets built | Count |
|---|---|---|
| T1 | `scaling_breakdown_ct maintain_replay` | 2 |
| T2 | none (runs T1's stage) | 0 |
| T3 | `Canopy_Test_CommunicationPlan_MPI_SERIAL` | 1 |
| T4 | `Canopy_Test_CartesianTaylor_SERIAL` | 1 |
| T5 | set by T2, at most the stems whose source it changes, SERIAL + HIP | ≤ 6 |
| T6 | set by T2: `Canopy_Test_TreePartitioner_MPI_{SERIAL,HIP}` for NBX | ≤ 2 (+2 if `LaplaceSolve` references move) |
| V0 | `scaling_breakdown_ct maintain_replay Canopy_Test_MultiSolve_MPI_{SERIAL,HIP}` | 4 |
| V1j | one `spack install` of the Beatnik profiling env | 1 install |
| V1, V2 | none | 0 |

Rules (the Conventions table repeats them as checkable rows):

- One `make -j 32 <targets>` per build, naming all of the task's targets.
- A rebuild after a fix names only the targets the fix affects.
- No target is built to find out whether a failure predates the task. Read
  `Known_issues.md` and the prior designs' sweep sections, record the failure,
  and stop for the user if that does not settle it.
- **Reviews do not recompile.** A reviewing session runs
  `git diff <last implementing commit>..HEAD -- src tests examples cmake CMakeLists.txt`.
  When it is empty, the review reuses the implementing session's binaries,
  staged directories and job outputs, named on the log's `**Commits:**` and
  `**Jobs:**` lines. It recompiles only the task's own targets, and only when
  that diff is non-empty. For V1 the same applies to the profiling env: a
  review never runs `spack install`.
- Why these stems are enough:
  - T3 touches only host `std::vector` logic in `CommunicationPlan`. Its
    stem's `testIndexedMatchesLegacy{Deep,Basic}` and
    `liveSetIndexedMatchesLegacy` compare every list of the indexed build with
    the hash-driven build. The backend does not reach this code, so HIP adds
    nothing.
  - T4 changes a host-only function. Its new bitwise case is in the
    non-MPI `CartesianTaylor` stem.
  - V0's `MultiSolve` (the `regression` tier) is the one integration run of
    every change together.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Work in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-multinode-comm-scaling`, branch `opt/multinode-comm-scaling` off `develop` `d6df8a2`. Build directory `build-tuolumne/` configured by `run_cmake_tuolumne.sh` (RelWithDebInfo, HIP, profiling level 2). Output root `D=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/`. | Keeps `tuolumne_beatnik/canopy`, which Beatnik's envs build from, untouched until merge. Prior designs' layout. | `git -C <clone> log --oneline d6df8a2..HEAD` |
| Builds: one `make -j 32` naming exactly the task's targets from the Build budget table; never a bare `make`. | Build time dominates; `CLAUDE.md`, Builds. | the `make` lines in the task's log section |
| **A reviewing session does not recompile** when `git diff <last implementing commit>..HEAD -- src tests examples cmake CMakeLists.txt` is empty. It reuses the binaries, stages and job outputs on the log's `**Commits:**`/`**Jobs:**` lines, and rebuilds only the task's targets when the diff is non-empty. No `spack install` in a review. | Builds are the bottleneck; a rebuild of unchanged code re-verifies nothing. | the review's log section quotes the diff command and its (empty) output |
| No build to test whether a failure predates the task. | Build time. | the log section |
| Tests through `scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']` (T3 creates it, modelled on `run_ctest_optimizations1.flux`), with anchored regexes. SERIAL MPI stems at np 1–6, HIP at np 1–4 with the §4 HIP environment. | `CLAUDE.md`, Tests; flux refuses HIP np 5–6. | the script's provenance block in the job log |
| One fix per commit, prefixed `[T3]`, `[T4]`, `[T5]`, `[T6]`. Instrument and scripts `[T1]`. Docs `[docs]`. | V0 reverts a rejected fix by prefix. | `git log --oneline d6df8a2..HEAD` |
| Existing timer keys keep their names and scopes. Only T1 adds keys (the six `*_wait` keys); T3–T6 add none. | `opt_profile.py compare` marks a key missing from either run `ERROR`. | `git diff <T1 commit> -- src/Canopy_Profiling.hpp` is empty |
| `comm_wait` is placed only where every rank of that component's `_comm` arrives on every call: function entry, or a block every rank enters (the M2M Allreduce block is entered on all ranks because the shared-cell list is replicated). It is never placed inside a branch on rank-local data. | A barrier some rank skips deadlocks the job. | by reading; T1 lists each site's reachability argument in the log |
| The wait switch, like `set_reporting`, must be set identically on every rank. It is a no-op without `CANOPY_ENABLE_PROFILING`, and with it off no barrier is called. | Collective precondition; profiling must not change production. | by reading `comm_wait` |
| Results unchanged. T3's plan lists equal the hash-driven build's. T4's columns are bitwise equal to a serial per-key `m2l_operator_block` loop. T5/T6 either keep results bitwise or are judged by the test T2 names for them. | Every change here is cost-only unless T2 says otherwise. | `testIndexedMatchesLegacy*`; T4's bitwise case |
| Host-parallel loops use `Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>` with a `[&]` lambda; each iteration writes only its own column; no shared scratch outside the lambda. | Precedent (`src/Canopy_CommunicationPlan.hpp:1083-1087`); a hoisted `op[]` buffer is a race. | by reading; T4's bitwise case at 8 threads |
| Device kernels (T5/T6 only): `KOKKOS_LAMBDA` capturing local copies; no `this`, `[=]` or `KOKKOS_CLASS_LAMBDA`; functions called in kernels are `KOKKOS_INLINE_FUNCTION`. | A captured `this` is a host pointer on the GPU. | `git diff d6df8a2 -- src \| grep -nE 'KOKKOS_CLASS_LAMBDA\|\[=\]\|this->'` empty |
| Every View names its memory space and is labelled. Host reads of device data follow a fence or `deep_copy`. Each new timer scope ends with a fence or host copy. No View construction per call outside a capacity check. | Timers do not fence on their own; no hot-path allocation. | by reading |
| MPI: only `_comm` of the owning component, never `MPI_COMM_WORLD` in `src/`. Every request completes (`MPI_Waitall`) before its buffer is reused or freed. GPU-aware sends use buffers that are fenced before the call. | Correct collectives and GPU-aware hand-offs. | `git diff d6df8a2 -- src \| grep -n MPI_COMM_WORLD` empty; by reading |
| Fail loudly. T4's guard messages keep their text and abort on the calling thread. T6 keeps `partition_cells`' `std::runtime_error` cases. | A lenient path gives a plausible wrong field. | by reading |
| New code is warning-free: no warning names a changed file other than the HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, ownership and memory space on new members; no clang-format. | `CLAUDE.md`. | `git diff d6df8a2 \| grep -niE 'previously\|used to\|no longer\|the old'` empty |
| `README.md` changes with the drivers' arguments (T1: `README.md:351-410`) and with a kept T6 (its Future Optimizations entry). `figures/CLAUDE.md` gains the `resetup`/`recold` states (T1). `Optimizations.md` (Canopy) and Beatnik's `Optimizations.md` are edited only by V2. | `CLAUDE.md`: keep README in sync; verdicts settle the lists. | `git diff d6df8a2 -- README.md figures/CLAUDE.md Optimizations.md` |
| Metric runs never pass `-W`/`--comm-wait-split`. KEEP/REJECT follows `scripts/tuolumne/opt_profile/README.md`, "The acceptance rule", against T2's runs, not against `opt_baseline/`. | Barriers perturb; the shared baseline has no np 32/64. | V0's `compare` command line in the log |

### Deliberate deviations

- **The baseline is this design's own T2 run**, not
  `/p/lustre5/stewartj/Canopy/opt_baseline/`. That baseline is single-node
  and stops at np 16, at an older commit.
- **Cold costs are measured on Canopy drivers, and Beatnik only confirms.**
  `maintain_replay` matches Beatnik's FMM parameters but runs a deforming
  sheet, not the bubble. R1 covers the case where it does not reproduce the
  bubble's growth.
- **Marks are indexed over owned cells, not dropped for a sort-and-unique of
  the send buffers.** The compact index keeps the first-emission order, so
  every plan list is bitwise the same. A dedupe pass would reorder sends and
  need the lists re-sorted.
- **S4 is parallelized inside the basis, not in `DownwardSweep`.** The single
  call per missing set exists so a basis can share work across keys
  (`src/Canopy_DownwardSweep.hpp:3230-3233`). How to split the loop is
  therefore the basis's decision.

## Current state

- `develop` is at `d6df8a2`. Neither the clone, the branch nor `D` exists.
- No wait-split switch, no `*_wait` key, no `resetup`/`recold` state, no
  `first_solve`/`*_w0` summary state, and no `run_scale_profile.flux` exist.
  `stage_opt_profile.sh` requires all three drivers.
- `CartesianTaylorBasis::build_m2l_operators` is a serial loop
  (`src/Canopy_CartesianTaylorBasis.hpp:1209-1245`). The caller times it as
  `ilist_s4_op_table_build` (`src/Canopy_DownwardSweep.hpp:3196-3197`) and
  builds only the keys missing from the cache (`:3168-3243`).
- `build_all_interaction_lists_indexed` assigns `_m2l_send_mark` and
  `_p2p_send_mark` at `n * _nprocs` on every build
  (`src/Canopy_CommunicationPlan.hpp:1401-1405`). `n` is the full cell list's
  size.
- Steady maintenance under `ExactTopology` rebalances on every evaluation. It
  calls `_finish_topology_change`, which repartitions, rebuilds the comm plan
  and invalidates the interaction list (`src/Canopy_Solver.hpp:1047-1083`).
  Beatnik's steady samples show `maint_rebalance = evals`. So the comm plan,
  and with it the marks, is rebuilt on every steady evaluation.
- The M2L/L2L and P2P exchanges already use grow-only `RegisteredBufferPool`
  buffers that persist across solves (`src/Canopy_MpiCoalescedExchange.hpp:71-74`,
  `src/Canopy_P2P.hpp:285-288`). The M2M and M2L shared-locals Allreduces use
  fresh device Views per call (`src/Canopy_UpwardSweep.hpp:612-630`).
- `migrate_particles` discovers peers with an `MPI_Alltoall` of counts
  (`src/Canopy_TreePartitioner.hpp:947`). `partition_cells` runs ParMETIS
  (`:611-661`) after building its graph (`:429`).
- Multi-node launches of both drivers exit with rc 139 after their done marker
  (`Known_issues.md`, "Multi-node HIP runs of `scaling_breakdown` segfault at
  exit"). A launch is judged by its marker.
- Beatnik's bubble baseline on Canopy `d6df8a2` is steve-profiling2's
  `exact_np{01,04,16,32,64}` runs (`../beatnik/tasks/steve-profiling2.md`,
  "Runs", "Lustre layout"). They are submitted and their analysis (its T5) is
  not done.

## Progress log

Session record: [`multinode-comm-scaling-progress-log.md`](multinode-comm-scaling-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled. Its `**Affects:**` lines index which
entries change a later task's plan.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**Reviews do not recompile.** A reviewing session runs
`git diff <last implementing commit>..HEAD -- src tests examples cmake CMakeLists.txt`
in the clone. When it is empty, the review re-judges the exit criterion from
the implementing session's binaries, staged directories and job outputs, as
recorded on the log's `**Commits:**` and `**Jobs:**` lines. It recompiles only
the task's own targets, and only when that diff is non-empty. It never runs
`spack install`.

## Task sequence

Shared definitions:

- **`D`** = `/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling`;
  **`S`** = the clone's `scripts/tuolumne/opt_profile`; **`DATA`** =
  `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.
- **Gate** = `flux batch scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']`
  from the clone. It passes when every `rc` it echoes is 0.

### T1 — Instrument: wait split, re-setup state, cold summary states, scale suite — **NOT STARTED**
**Depends on:** none
**Fill in:**
- `src/Canopy_Profiling.hpp`: the switch, `comm_wait`, six key constants.
- the six sites in the instrument table.
- `examples/05_scaling_breakdown/scaling_breakdown.cpp`: `-W` and `-S`, their
  usage lines (`:272-286`) and the getopt string (`:306`).
- `examples/06_maintain_replay/maintain_replay.cpp`: `--comm-wait-split` and
  its usage line (`:385-415`).
- `scripts/tuolumne/opt_profile/opt_profile.py`: the `first_solve` and
  `*_w0` states.
- `scripts/tuolumne/opt_profile/stage_opt_profile.sh`: the optional driver
  list.
- `scripts/tuolumne/opt_profile/run_scale_profile.flux`: new.
- `scripts/tuolumne/opt_profile/README.md`: a "Scale suite" section.
- `README.md:351-410` and `figures/CLAUDE.md:32-36`: the new flags and states.
- `scripts/tuolumne/mncs_t1_smoke.flux`: new, one node, pdebug.
**Removes:** nothing
**Reference:** Approach, "The instrument"; `set_reporting`
(`src/Canopy_Profiling.hpp:44-68`); `run_opt_profile.flux`.
**Do:**
1. Create the clone and branch per Conventions; configure `build-tuolumne/`.
2. Check on tuolumne that `MPICH_OFI_STARTUP_CONNECT` and
   `HIP_ENABLE_DEFERRED_LOADING` are documented (`man intro_mpi`; the ROCm HIP
   environment-variable docs under the loaded ROCm). Drop the variant of any
   that is not, and record which.
3. Implement the switch and sites. Record in the log, per site, why every
   rank reaches it.
4. `make -j 32 scaling_breakdown_ct maintain_replay`. Then
   `$S/stage_opt_profile.sh build-tuolumne $D/stage_T1 scaling_breakdown_ct maintain_replay`.
   This stage is T2's input and is never rebuilt.
5. Submit `mncs_t1_smoke.flux` (np 4, from `$D/stage_T1`). It runs four
   launches:
   - `scaling_breakdown_ct -N 500000 -l strong -q -S -W -r 1 -w 1 -s 1`, and
     the same without `-W`;
   - `maintain_replay --comm-wait-split $DATA`, and the same without the flag.

   It takes about 3 minutes; wait for it.
6. Run `python3 $S/opt_profile.py summary` on the smoke output.
**Exit criterion:**
- The build log names only the two targets and has no new warning.
- In the smoke output, the `-W` and `--comm-wait-split` launches print
  `CANOPY_TIMER` lines for `m2m_allreduce_wait`, `m2l_comm_wait`,
  `m2l_allreduce_wait`, `l2l_comm_wait` and `p2p_ghost_comm_wait`.
- The `-S` launches print `resetup` and `recold` records.
- `repartition_wait` appears wherever a `maintain` call rebalanced.
- The summary CSV has rows in states `first_solve` and `cold_w0`.
- Failure direction: the two launches without the flag print **no**
  `*_wait` key.
- All four launches reach their done markers, so the barriers did not
  deadlock at np 4.

### T2 — Scale measurement at np 16–64 and the attribution — **NOT STARTED**
**Depends on:** T1
**Fill in:** this document's T5 and T6 (through `design-doc-writer`); the log.
**Removes:** nothing
**Reference:** Approach, "Hypotheses the measurement separates"; T1's scale
suite.
**Do:**
1. `flux batch $S/run_scale_profile.flux $D/stage_T1 $D/runs_T2`.
   - 15 launches on 16 nodes.
   - Expected 8–12 min: the suite job `f3qLZq5fkxWT` took 25 s for `ct_np16`
     and 17 s for `rep_exact_np04`; `-S` adds about a third, plus 10–20 s of
     launch overhead each.
   - Wait for it.
   - `python3 $S/opt_profile.py summary $D/runs_T2 --csv $D/runs_T2/summary.csv`.
2. **Reproduction check.** From `rep_exact_np{16,32,64}` at `first_solve`,
   the cold `p2p_ghost_comm` and `l2l_comm` must grow from np 16 to np 64, as
   the bubble's do (6.6 → 157.3 and 15.0 → 120.1 ms per evaluation). If
   neither grows by at least 3×, stop: R1.
3. For each of the five comm keys and each np, using the slowest-rank medians,
   tabulate:
   - **excess** = `first_solve` − the steady `solve` median (replay);
   - **skew** = the `_wt` run's `<key>_wait` at `first_solve`;
   - **process-once** = `cold_w0` − `cold` (`ct`);
   - **per-Solver** = `cold` − `warmA` (`ct`);
   - **per-setup** = `recold` − `warmA` (`ct`);
   - for the `_sc` and `_hl` variants: the cold excess, and the launch's wall
     from the suite log (`### <cfg> done … <s>s`).
4. Record, per np, at state `maintain` of `rep_exact`:
   - `commplan_dtt_traversal` and `comm_plan_build`, and the mark bytes
     `2 × cells × np` from the records' `cells=`;
   - `repartition`, `partition_graph`, `partition_parmetis`, and their
     remainder;
   - `repartition_wait` from the `_wt` run.
5. Settle T5. Name the largest component that H2, H5 or H6 explains, and the
   fix T5 takes for it, chosen from T5's candidate list. Or mark T5 **NOT
   TAKEN**, with the numbers, when no such component exceeds 10 % of the
   np 64 cold solve's `drv_call_wall`.
6. Settle T6 likewise. Name which of `partition_graph`, `partition_parmetis`
   or the remainder carries the np 32 → 64 growth, and the candidate that
   targets it. Or mark T6 **NOT TAKEN** if `repartition` does not grow from
   np 32 to 64 here.
7. Rewrite T5 and T6 into fine-grained tasks (Fill in, Do, Exit criterion,
   targets) through `design-doc-writer`. Each kept fix gets a target metric in
   `opt_profile.py` form against `$D/runs_T2`.
**Exit criterion:**
- The job log ends `### suite status=0`, with 15 done markers and a
  provenance commit equal to `$D/stage_T1/COMMIT`.
- The log carries the step 3 and step 4 tables at np 16, 32 and 64.
- T5 and T6 each are fine-grained tasks with a metric, or are marked
  **NOT TAKEN** with the numbers that decided it.
- Failure direction: the reproduction check of step 2 is recorded with its
  numbers. If it failed, the task stopped there, and T5/T6 are unchanged.

### T3 — Send marks over owned cells — **NOT STARTED**
**Depends on:** T1
**Fill in:**
- `src/Canopy_CommunicationPlan.hpp`:
  - the mark members and their comment (`:369-378`), plus a new
    `std::vector<int> _owned_slot` with an `_n_owned` count;
  - `emit_m2l_pair_indexed` (`:1321-1351`) and `emit_p2p_pair_indexed`
    (`:1353-1385`);
  - the assigns in `build_all_interaction_lists_indexed` (`:1401-1405`).
    `_owned_slot` is filled in the loop that fills `_cell_owner` (`:1195-1200`).
- `scripts/tuolumne/run_ctest_mncs.flux`: new, the Gate.
**Removes:** the `cells × nprocs` indexing of `_m2l_send_mark` and
`_p2p_send_mark`, and the comment sentence "so those marks hold cells x nprocs
bytes".
**Reference:** Approach, "Fixes"; the two emitters' ownership tests
(`:1330`, `:1339`, `:1362-1363`, `:1366`).
**Do:**
1. Index each send mark by `_owned_slot[cell] * _nprocs + rank`.
   `_owned_slot[i]` is the compact index of `i` among cells with
   `_cell_owner[i] == _rank`, and −1 otherwise. Assign both marks at
   `_n_owned * _nprocs`.
2. Throw `std::logic_error` if an emitter reaches a send mark through a −1
   slot, which would mean an ownership test changed.
3. Commit `[T3]`. Commit the Gate script `[docs]`.
4. `make -j 32 Canopy_Test_CommunicationPlan_MPI_SERIAL`. Then Gate
   `t3 '^Canopy_Test_CommunicationPlan_MPI_SERIAL_np_[1-6]$' -`.
**Exit criterion:**
- The Gate passes. The SERIAL np 1–6 runs of `CommunicationPlan` include
  `testIndexedMatchesLegacyDeep`, `testIndexedMatchesLegacyBasic` and
  `liveSetIndexedMatchesLegacy`, which compare every list of the indexed build
  with the hash-driven build.
- The build log has no new warning.
- Failure direction: at np > 1 the legacy comparison asserts a non-empty set
  of sends and receives (`tests/tstCommunicationPlan.hpp:699`, the `nprocs > 1`
  block of `testIndexedMatchesLegacy`). A mis-indexed mark that dropped or
  doubled a send would therefore fail it, not pass vacuously.

### T4 — S4 over host threads — **NOT STARTED**
**Depends on:** T1
**Fill in:**
- `src/Canopy_CartesianTaylorBasis.hpp`: `build_m2l_operators`
  (`:1185-1245`) and its comment block above it (`:1146-1184`).
- `tests/tstCartesianTaylor.hpp`: a new `TEST( cartesian_taylor, m2l_operators_parallel_bitwise )`
  beside `m2l_fused_vs_fallback` (`:2217`).
**Removes:** the serial per-key loop body of `build_m2l_operators`. The
per-key guards move to the serial pre-pass and are not duplicated.
**Reference:** Approach, "Fixes"; the existing key-set construction in
`testM2LFusedVsFallback` (`tests/tstCartesianTaylor.hpp:1905-1940`).
**Do:**
1. Pre-pass the guards serially. Then run
   `Kokkos::parallel_for( "ct_build_m2l_operators", RangePolicy<DefaultHostExecutionSpace>( 0, n_keys ), [&]( int j ) { … } )`.
   Each iteration declares its own `op[m2l_op_entries]` and writes column `j`
   only.
2. The test builds at least 1,000 distinct canonical keys over several depths.
   - It fills one host View through `build_m2l_operators`.
   - It fills a second View by a plain serial loop of `m2l_operator_block`
     per key, with the same `R` and `b` construction.
   - It asserts every entry `==`.
   - It prints `DefaultHostExecutionSpace().concurrency()`.
3. Commit `[T4]`. `make -j 32 Canopy_Test_CartesianTaylor_SERIAL`.
4. Run the Gate:
   `t4 '^Canopy_Test_CartesianTaylor_SERIAL$' - 'OMP_NUM_THREADS=8 ./tests/Canopy_Test_CartesianTaylor_SERIAL --gtest_filter=cartesian_taylor.m2l_operators_parallel_bitwise --kokkos-num-threads=8'`.
   ctest pins `OMP_NUM_THREADS=1` for non-MPI SERIAL tests
   (`cmake/test_harness/test_harness.cmake:176-177`), so only the extra
   command exercises the threads.
**Exit criterion:**
- The Gate passes. The whole `CartesianTaylor` stem passes under ctest.
- The extra command passes and prints concurrency 8.
- The build log has no new warning.
- Failure direction: the bitwise case compares against a reference that does
  not go through `build_m2l_operators`. A race or a shared scratch buffer
  shows as an inequality at concurrency 8, not at 1. So the run at 8 is the
  one that can fail, and it is the one the criterion requires.

### T5 — Cold communication fix — **NOT STARTED (defined by T2)**
**Depends on:** T2
**Fill in:** set by T2.
**Removes:** set by T2.
**Reference:** T2's tables; `src/Canopy_RegisteredBufferPool.hpp`.
**Candidates, by the hypothesis T2 confirms:**
- **H2:** set `MPICH_OFI_STARTUP_CONNECT=1` in Beatnik's runtime environment
  (`../beatnik/scripts/tuolumne/runtime_env.sh`) and in Canopy's job scripts.
  Taken only if, at np 64, the launch wall plus the cold excess falls. This is
  a launch-environment change and builds nothing.
- **H5:** have `Solver` reserve its exchange pools from the plan sizes at the
  end of `setup`, and keep the M2M and M2L shared-locals Allreduce buffers as
  grow-only members instead of fresh Views (`src/Canopy_UpwardSweep.hpp:612-630`).
  Taken only if `recold` − `warmA` (H6) shows the cost recurs per setup, since
  a once-per-`Solver` cost is otherwise only moved.
- **H6:** whatever per-setup work T2's `recold` names beyond the comm plan
  that steady maintenance already rebuilds.

H1 needs no fix here: T4 removes the S4 part, and the rest is the cold
kernel's, which T2 attributes. H3 and H4 have no fix in scope.
**Additional information needed:** which component T2 measures largest, and
whether it recurs per setup. T2 answers both.
**Exit criterion:** set by T2. It names the Gate stems that cover the files
changed and a target metric against `$D/runs_T2`.

### T6 — Steady repartition at np 64 — **NOT STARTED (defined by T2)**
**Depends on:** T2
**Fill in:** set by T2; for NBX, `migrate_particles`
(`src/Canopy_TreePartitioner.hpp:927-960`).
**Removes:** for NBX, the `MPI_Alltoall` of counts and `README.md`'s
"Nonblocking-consensus peer discovery in particle migration" entry
(`:523-541`). For a small-tree serial partition, its `README.md` entry
(`:650-664`).
**Reference:** `README.md:523-541`, `:650-664`.
**Additional information needed:** which sub-phase grows (T2 step 4), and
whether `repartition_wait` shows that the growth is skew. A small-tree serial
METIS partition changes the partition, and with it the committed np 2
references of `LaplaceSolve.bitForBitArtifacts` (`README.md:658-660`).
Regenerating them is a decision for the user, raised in T2 before T6 is
written that way.
**Exit criterion:** set by T2. For NBX it is the `TreePartitioner` stem at
SERIAL np 1–6 and HIP np 1–4, plus the target metric
`rep_exact_np32,rep_exact_np64:maintain:repartition` against `$D/runs_T2`.

### V0 — Re-measure on the branch, judge each fix, integration check — **NOT STARTED**
**Depends on:** T3, T4, T5, T6 (each DONE or NOT TAKEN)
**Fill in:** the log; `git revert` of any rejected fix's commits.
**Removes:** the commits of a rejected fix (by prefix).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule".
**Do:**
1. `make -j 32 scaling_breakdown_ct maintain_replay Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP`.
2. Stage to `$D/stage_V0` and run the scale suite into `$D/runs_V0`
   (8–12 min; wait).
3. Gate
   `v0 '^Canopy_Test_MultiSolve_MPI_SERIAL_np_[1-6]$' '^Canopy_Test_MultiSolve_MPI_HIP_np_[1-4]$'`.
4. Run `python3 $S/opt_profile.py compare $D/runs_T2 $D/runs_V0 --csv $D/compare_V0.csv`
   with:
   - T3: `--metric 'rep_exact_np16,rep_exact_np32,rep_exact_np64:maintain:commplan_dtt_traversal'`;
   - T4: `--metric 'rep_exact_np16,rep_exact_np32,rep_exact_np64:first_solve:ilist_s4_op_table_build'`
     and `--metric 'ct_np16,ct_np32,ct_np64:cold:ilist_s4_op_table_build'`;
   - the T5 and T6 metrics T2 defined.
5. Apply the acceptance rule. A comm-dominated metric within 5 points of 0 %
   gets a second suite run before its verdict. Revert each rejected fix, and
   rerun only the Gate stems of the code it reverted.
**Exit criterion:**
- Every taken fix has a KEEP or REJECT in the log, with `compare`'s line.
- No kept fix makes any config's `drv_call_wall` worse by 5 % or more.
- The `MultiSolve` Gate passes at the final HEAD.
- Failure direction: `compare` exits 1 exactly when some metric is REJECT,
  and every REJECT has its revert commit.

### V1j — Rebuild Beatnik's profiling env on the branch and submit the bubble sweep — **NOT STARTED**
**Depends on:** V0; `../beatnik/tasks/steve-profiling2.md` T5 **DONE** (its
`exact_np*` runs are the baseline, and its env pin must be free to move).
**Fill in:**
- `~/spack_envs/tuolumne_beatnik_profiling/canopy` → the branch HEAD
  (`git fetch <clone> opt/multinode-comm-scaling`).
- the stage `/p/lustre5/stewartj/beatnik/mncs/stage/`: `COMMIT`,
  `bin/profile_bubble` copied from the install prefix's `bin/`, and
  `profile_exact.args` copied from
  `../beatnik/scripts/tuolumne/steve_profiling/`.
- `stage/jobs/sp_run.n<nodes>.<queue>-<t>m.flux`, copies of
  `../beatnik/scripts/tuolumne/sp_run.flux` per steve-profiling2, "Job script".
**Submits:**
- Scripts: five `sp_run` copies, tags `mncs_np{01,04,16,32,64}`, on 1, 1, 4, 8
  and 16 nodes. Queue and `-t` follow steve-profiling2, "Runs": pdebug when
  `-t ≤ 45m` and np ≤ 16, otherwise pbatch at `-t 45m`.
- Expected run time: 904, 455, 318, 291 and 299 s (steve-profiling's job walls,
  `../beatnik/reports/steve_profiling/README.md`, "Run checks"), about 38 min
  in total. One allocation there spent about 460 s before its first record.
- Staged directory: `/p/lustre5/stewartj/beatnik/mncs/stage/`.
- Output: `/p/lustre5/stewartj/beatnik/mncs/runs/mncs_np*/` and job logs in
  `/p/lustre5/stewartj/beatnik/mncs/logs/`.
**Removes:** nothing
**Reference:** `../beatnik/tasks/steve-profiling2.md`, "The profiling env",
"Runs", "Lustre layout", "Job script"; Beatnik's `CLAUDE.md` (never install
while a job of that env is queued or running).
**Do:**
1. Confirm with `flux jobs -a` that no steve-profiling2 or other job using
   the profiling env is queued or running.
2. Move the env's canopy clone. Clear `HIPCC_*_FLAGS_APPEND`, run
   `spack concretize -f`, then `spack install`. The install log goes to
   `mncs/logs/`.
3. Stage. `COMMIT` records the Canopy branch HEAD, the four clones' HEADs,
   `spack find -lv beatnik canopy`, the prefix, and the binary's md5.
4. Submit the five jobs from the Beatnik repository root.
**Exit criterion:**
- The install finished, and `stage/COMMIT` names the branch HEAD that V0
  judged.
- All five jobs are accepted, with their IDs on the log's `**Jobs:**` line.

### V1 — Confirm on the bubble — **NOT STARTED**
**Depends on:** V1j
**Fill in:** `/p/lustre5/stewartj/beatnik/mncs/results/` and the log.
**Removes:** nothing
**Reference:** `../beatnik/scripts/tuolumne/steve_profiling/`
(`parse_profile.py`, `compare_profile.py`, `check_profile.py`).
**Do:**
1. Audit each run as steve-profiling2 does:
   - `### BEATNIK_PROFILE done` is present;
   - the staged md5 is echoed;
   - `fb_count_cap = 0` and `fb_dropped = 0`.
2. Parse into `mncs/results/`. Then run `compare_profile.py` with
   `--run exact=/p/lustre5/stewartj/beatnik/sp2/results/exact --run mncs=/p/lustre5/stewartj/beatnik/mncs/results`.
   Name its output directory `/p/lustre5/stewartj/beatnik/mncs/compare/`.
3. Tabulate per np against `exact`:
   - the `first` bars of the five comm phases and S4;
   - steady `repartition`;
   - steady `drv_step_wall`.
**Exit criterion:**
- All five runs pass the audit.
- The log has the step 3 table.
- Each fix V0 kept is either visible in its phase on the bubble (lower than
  `exact`), or recorded as not visible with the numbers.
- Failure direction: no steady `drv_step_wall` is worse than `exact`'s by
  more than steve-profiling2's measured run-to-run spread. If one is, the log
  names the phase that moved, and V2 does not delete that fix's entry.

### V2 — Settle the lists and hand-overs — **NOT STARTED**
**Depends on:** V1
**Fill in:**
- `../beatnik/Optimizations.md`;
- Canopy `Optimizations.md`;
- `README.md` "Future Optimizations" (a kept T6's entry only);
- `../beatnik/tasks/canopy_profiling.md`: O4's status line, and S1…'s
  candidate list.
**Removes:**
- From Beatnik's `Optimizations.md`, for each fix kept in V0 and confirmed in
  V1, its entry:
  - "Cold-evaluation communication setup grows with node count" (when T5 is
    kept, or when T2 attributes the growth wholly to H1/H3/H4 and T4 is kept);
  - "The cold operator-table build (S4) does not scale" (T4);
  - "The indexed comm plan's mark arrays grow with cells × ranks" (T3).
- From `../beatnik/tasks/canopy_profiling.md` S1…: the NBX and
  partition-cost bullets.
**Reference:** Beatnik and Canopy `CLAUDE.md`, "Track optimization
opportunities".
**Do:**
1. A rejected or unconfirmed fix's entry stays, extended by one sentence with
   its measured result and job ID.
2. Optimizations noticed during the work go into Canopy's `Optimizations.md`,
   citing this design's task.
3. O4 in `canopy_profiling.md` gets a status pointing to this design's T4.
   S1…'s list says NBX and partition cost moved to T6. Each edit goes through
   `design-doc-writer` in that repository.
4. Commit the Beatnik edits in the Beatnik repository and the Canopy edits on
   the branch.
**Exit criterion:**
- `git diff` of both lists shows exactly the deletions and extensions the V0
  and V1 verdicts require.
- `grep -n "mark arrays grow\|S4) does not scale\|Cold-evaluation communication" ../beatnik/Optimizations.md`
  matches only entries whose fix was not kept.
- Failure direction: an entry whose fix was rejected is still present, with
  its added sentence.

## Known risks

**R1 — The replay does not reproduce the bubble's cold growth.** The sheet's
partition, peer count or cell count differs from the bubble's. **Presents
as:** T2's reproduction check fails. The cold `p2p_ghost_comm`/`l2l_comm` stay
flat from np 16 to 64 on `rep_exact` while the bubble's grow 24× and 8×.
**Action:** T2 stops and asks the user. The options are:
- add the wait split and a re-setup to `profile_bubble`, a Beatnik change and
  a profiling-env rebuild per iteration;
- record replay data from the bubble restart.

Do not tune the proxy to match.

**R2 — Communication noise swamps a small gain.** Comm phases vary by up to
15 % between reps (`scripts/tuolumne/opt_profile/README.md`), and the bubble's
steady comm spread reached 687–1083 % at np ≥ 16. A replay cold value is one
sample per process. **Presents as:** a KEEP or REJECT that reverses on re-run.
**Mitigation:** decide from `ct`'s three measured reps where a cold value is
needed. A metric within 5 points gets a second suite run (V0 step 5).

**R3 — A misplaced barrier deadlocks.** **Presents as:** a `_wt` launch with
no done marker, killed at the walltime, whose last record precedes a `solve`.
The launches without the flag complete. **Distinguishing:** a deadlock
reproduces at the same site in T1's np 4 smoke. A rank-local early return
before the barrier is the cause. Move the call to function entry.

**R4 — S4 threads do nothing in production.** Beatnik sets
`OMP_NUM_THREADS=24` (`../beatnik/scripts/tuolumne/runtime_env.sh:46`), and
Canopy's suite sets 8. A job with 1 thread sees no gain. **Presents as:** V0
KEEPs T4 while V1 shows no change in the `first` S4 bar.
**Distinguishing:** the concurrency T4's test prints, and `OMP_NUM_THREADS` in
the V1 job log. Rank-to-core binding under `mpibind` must give each rank its 24
cores.

**R5 — Parallel S4 changes bits.** The lambda body may compile with different
contraction or vectorization than the serial loop. **Presents as:** T4's
bitwise case fails by about 1 ulp on some entries at every concurrency,
including 1. A race fails only at concurrency > 1, and differently from run to
run. **Action for the ulp case:** both paths must call the same out-of-line
host function per key. Do not loosen the comparison.

**R6 — The profiling env is shared.** steve-profiling2 pins it, and a
`spack install` under a live job SIGBUS-kills it (Beatnik `CLAUDE.md`).
**Presents as:** rc 135 in a steve-profiling2 or V1 job. **Mitigation:** V1j
step 1, and V1j depends on steve-profiling2 T5 DONE.

**R7 — Skew moves rather than disappears.** With the wait split on, wait
time is counted at the first barrier after the slow work, so a skew source
upstream of several comm sites is charged once, at the earliest.
**Presents as:** `_wait` large at the M2L shared-locals Allreduce and small
elsewhere, while the unperturbed run shows every site large. **Reading:** sum
the `_wait` keys per evaluation, and attribute each to the cold work between
it and the previous barrier, not to the comm key it precedes.

**R8 — The multi-node exit segfault hides a real failure.** Launches exit
rc 139 after their markers (`Known_issues.md`). **Presents as:** rc 139
everywhere. **Distinguishing:** the done marker. A launch without it failed,
whatever its rc.
