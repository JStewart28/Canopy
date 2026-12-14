# Multi-node and cold-start scaling: cold communication, the cold operator build, comm-plan marks, repartition

**Status:** NOT STARTED

## Problem

Beatnik's production FMM problem is the 483,074-vertex rising bubble:
Cartesian-Taylor order 3, θ = 0.3, ncrit 64, root half-width quantized, three
charge components. Its strong scaling was profiled at np 1, 4, 16, 32 and 64
on Canopy `9cb0682`, at 4 ranks per node with one MI300A APU per rank
(`BEATNIK/reports/steve_profiling/README.md`;
`BEATNIK/tasks/steve-profiling-progress-log.md`, `## T5`). Throughout,
**`BEATNIK`** = `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`, a
Beatnik clone that this design cites read-only.
Steady s/step is 4.306, 2.139, 1.445, 1.355 and 1.385, so scaling stops at
np 32. Four multi-node costs from that profile are this design's subject. Each
is a Canopy cost recorded in `BEATNIK/Optimizations.md`, "Far-field (FMM)
evaluation":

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
  set changes shape (`BEATNIK/src/Beatnik_FarFieldInterface.hpp:1628-1666`).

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
  rule, and V0 has tabulated, per np, the bubble profile's figures on the
  replay: first-solve comm phases and S4, steady `repartition`, steady wall.
- `tasks/handover_multinode-comm-scaling.md` states every Beatnik-side
  consequence of the verdicts, ready for a session working in Beatnik to apply:
  the three `Optimizations.md` entries, the two `canopy_profiling.md` status
  lines, and a recommended re-measure on the bubble.

**Out of scope:**

- Steady-state communication that stays flat from np 16 to 64, and the steady
  M2L shared-locals Allreduce growth (11.0 → 16.9 ms). The latter is the
  downward-sweep per-depth loop, Beatnik canopy_profiling O10.
- Near-field load imbalance (`ff_rev_distribute`).
- The replicated dual-tree traversal.
- The Laplace basis's `build_m2l_operators`.
- Beatnik's code, files and environment. No task edits a file in a Beatnik
  repository, checks out or commits in a Beatnik clone, or builds, installs or
  runs anything in a Beatnik spack env (`~/spack_envs/tuolumne_beatnik`,
  `~/spack_envs/tuolumne_beatnik_profiling`). Beatnik files are cited
  read-only, by absolute path.

## Approach

**Measure, then fix what the measurement names.** The measurement runs on
Canopy's two profiling drivers, not on Beatnik:

| Driver | What it gives |
|---|---|
| `maintain_replay` (`examples/06_maintain_replay/`) | Beatnik's FMM configuration exactly: CartesianTaylor order 3, three components, ncrit 64, θ 0.3, quantized root, cap 262,144 (`maintain_replay.cpp:98`, `:431-445`). It runs on the recorded 483,074-vertex trajectory of the bubble's interface, levels 2001–2013, positions only with fixed per-particle charges (`/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/README.txt`). One `Solver` per process; the first level is `setup` + the cold solve (`:775-778`). |
| `scaling_breakdown_ct` (`examples/05_scaling_breakdown/`) | A fresh `Solver` per repetition in one process, with rep 0 a warm-up (`scaling_breakdown.cpp:403-462`). Rep 0's cold solve minus rep 1's separates once-per-process costs from once-per-`Solver` costs. |

A Canopy driver build is one target, so the measurement, every fix and every
verdict stay on these two drivers. V0's replay tables are the final
measurement. A re-measure on the bubble itself is Beatnik's follow-up, which
V2 specifies in the hand-over note.

### Hypotheses the measurement separates

The fenced Canopy timers around a blocking call time everything the rank
waits for, not only the transfer. So a cold comm key can be large for reasons
other than communication.

| ID | Hypothesis | Signature | Separated by |
|---|---|---|---|
| H1 | **Rank skew.** The key absorbs a peer's slower preceding cold work: S4, which differs per rank; the cold M2L kernel, 150 ms cold against 11 ms steady at np 64. The M2L shared-locals Allreduce follows `run_m2l_all` directly (`src/Canopy_DownwardSweep.hpp:4441-4466`). | `<key>_wait` carries the excess when the wait split is on | T1's wait split |
| H2 | **Lazy connection set-up** to each new peer in Cray MPICH/OFI. | excess grows with distinct off-node peers | np 16→64 growth in T2 (the `MPICH_OFI_STARTUP_CONNECT` variant is dropped, log T1) |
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
  `set_reporting` (`src/Canopy_Profiling.hpp:44-70`). It exists, and does
  nothing, without `CANOPY_ENABLE_PROFILING`. When it is on,
  `Canopy::Profiling::comm_wait( MPI_Comm, const char* key )` times an
  `MPI_Barrier` into `key`. That call is placed immediately **before** each of
  these scopes, outside them, so the existing key keeps only the transfer:

  | Wait key | Placed before | Site |
  |---|---|---|
  | `m2m_allreduce_wait` | the `TIMER_M2M_ALLREDUCE` scope | `src/Canopy_UpwardSweep.hpp:647-656` |
  | `m2l_comm_wait` | `exchange_multipoles_for_m2l`'s first statement | `src/Canopy_DownwardSweep.hpp:3788-3790` |
  | `m2l_allreduce_wait` | the `TIMER_M2L_ALLREDUCE` scope | `src/Canopy_DownwardSweep.hpp:4201-4208` |
  | `l2l_comm_wait` | `exchange_locals_after_l2l_at_depth`'s first statement | `src/Canopy_DownwardSweep.hpp:4236-4238` |
  | `p2p_ghost_comm_wait` | `gather_ghost_particles`' first statement | `src/Canopy_P2P.hpp:791-793` |
  | `repartition_wait` | each `TIMER_REPARTITION` scope in `_finish_topology_change` | `src/Canopy_Solver.hpp:1049-1051`, `:1065-1067` |

  The six wait-key constants and the switch sit together in
  `src/Canopy_Profiling.hpp:73-115`, outside `#ifdef CANOPY_ENABLE_PROFILING`,
  so the unconditional call sites compile in a build without profiling. The
  parent keys are at `:139-237`, and `comm_wait`'s profiling body at `:284`. A barrier perturbs what follows it: a run with the split on is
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

  These are the only names for the two cold quantities in a metric: a
  replay's `solve` state is the median over the later levels, and a scaling
  log's plain states are its measured reps (`opt_profile.py:50-89`).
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
  | `rep_exact_np64_hl` | 64 | as `rep_exact_np64` | `HIP_ENABLE_DEFERRED_LOADING=0` |

  `<dense>` is `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.
  `-q` matches Beatnik's quantized root. An env variant whose variable T1
  finds undocumented on the system is dropped from the script, and the
  log says so. T1 dropped `ct_np64_sc`/`rep_exact_np64_sc`
  (`MPICH_OFI_STARTUP_CONNECT=1`): Cray MPICH 9.0.1's `intro_mpi`, the
  version in use, does not document it (log, T1). H2 is therefore read from
  the growth with off-node peers alone.
- **Staging.** `stage_opt_profile.sh` gains an optional driver list after its
  two arguments, so a stage can hold only `scaling_breakdown_ct` and
  `maintain_replay`. Called with no list, it stages all three, as it does now.

### Fixes

- **T3: send marks over owned cells.** In both emitters a send mark is
  touched only for a cell this rank owns:
  - `emit_m2l_pair_indexed` reaches `_m2l_send_mark` only when
    `os == _rank` (`:1347-1361`);
  - `emit_p2p_pair_indexed` reaches `_p2p_send_mark` only for an owned
    target `t` (`:1370-1402`).

  `OWNER_SHARED` is never `_rank`. So the marks are indexed by a compact
  owned slot (`_owned_slot[i]`, −1 for a cell this rank does not own) times
  `_nprocs`. That makes them `n_owned × nprocs ≈ cells` bytes instead of
  `cells × nprocs`. The emission order, and with it every plan list, is
  unchanged.
- **T4: S4 over host threads.** `CartesianTaylorBasis::build_m2l_operators`
  (`src/Canopy_CartesianTaylorBasis.hpp:1190-1261`) builds independent
  columns. Each column is `m2l_operator_block` (`:988-990`,
  `KOKKOS_INLINE_FUNCTION`) of one key, written to its own column.
  - The loop becomes a `Kokkos::parallel_for` over
    `Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>`, in the precedent
    style of `src/Canopy_CommunicationPlan.hpp:1088-1092`.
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
- **T5: cold communication** is not taken. T2's split puts the cold excess
  in H1 skew and the M2M Allreduce's first call, with nothing from H2, H5 or
  H6 near the threshold. The numbers are in T5.
- **T6: serial METIS partition for small per-rank graphs.** T2 splits
  `repartition` into `partition_graph`, `partition_parmetis` and the rest
  (migration and ownership refresh). At np 64, `partition_parmetis` alone
  grows, from 10.3 to 101.9 ms. Below a vertices-per-rank threshold
  (default 512), rank 0 partitions the replicated graph with
  `METIS_PartGraphKway`, and the parts reach every rank through the existing
  `MPI_Allgatherv`. NBX peer discovery (`README.md:538-556`) targets the
  migration remainder, which stays flat at 9–11 ms, so it is not taken.

### Relation to Beatnik's canopy_profiling Phase S

`BEATNIK/tasks/canopy_profiling.md`, "## Phase S", plans S0, a Beatnik-probe
campaign at icosphere levels 6 and 7, then S1… fixes from it. This design does
**not** depend on S0 and does not replace it. It takes, as T6's candidates, two
of S1…'s listed candidates (NBX and partition cost on small trees). It takes
that design's O4 ("Parallelize the host operator-table build", NOT TAKEN there
on steady shares) as T4, on the cold-path evidence above. O4 and "## Phase S"
each carry a `**Carried by**` line naming this design (`:1004`, `:1726`). V2
writes the status those lines take, and the S1… list edit, into the hand-over
note. S0's level-6/7 campaign and the replicated-DTT candidate stay there.

### Build budget

Canopy is header-only, so every test or driver target recompiles the whole
library. Builds here are the minimum that verifies each task.

| Task | Targets built | Count |
|---|---|---|
| T1 | `scaling_breakdown_ct maintain_replay` | 2 |
| T2 | none (runs T1's stage) | 0 |
| T3 | `Canopy_Test_CommunicationPlan_MPI_SERIAL` | 1 |
| T4a | none (the fix is the Gate's environment) | 0 |
| T4 | `Canopy_Test_CartesianTaylor_SERIAL` | 1 |
| T5 | none (NOT TAKEN) | 0 |
| T6 | `Canopy_Test_TreePartitioner_MPI_{SERIAL,HIP} Canopy_Test_LaplaceSolve_MPI_{SERIAL,HIP}` | 4 |
| V0 | `scaling_breakdown_ct maintain_replay Canopy_Test_MultiSolve_MPI_{SERIAL,HIP}` | 4 |
| V2 | none | 0 |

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
  that diff is non-empty.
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
| Work in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-multinode-comm-scaling`, branch `opt/multinode-comm-scaling` off `develop` (the clone and branch exist). Build directory `build-tuolumne/` configured by `run_cmake_tuolumne.sh` (RelWithDebInfo, HIP, profiling level 2). Output root `D=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/`. | Keeps `develop`'s working tree free for other work until merge. Prior designs' layout. | `git -C <clone> log --oneline origin/develop..HEAD` |
| Builds: one `make -j 32` naming exactly the task's targets from the Build budget table; never a bare `make`. | Build time dominates; `CLAUDE.md`, Builds. | the `make` lines in the task's log section |
| **A reviewing session does not recompile** when `git diff <last implementing commit>..HEAD -- src tests examples cmake CMakeLists.txt` is empty. It reuses the binaries, stages and job outputs on the log's `**Commits:**`/`**Jobs:**` lines, and rebuilds only the task's targets when the diff is non-empty. | Builds are the bottleneck; a rebuild of unchanged code re-verifies nothing. | the review's log section quotes the diff command and its (empty) output |
| No build to test whether a failure predates the task. | Build time. | the log section |
| Tests through `scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']` (T3 creates it, modelled on `run_ctest_optimizations1.flux`), with anchored regexes. SERIAL MPI stems at np 1–6, HIP at np 1–4 with the §4 HIP environment. | `CLAUDE.md`, Tests; flux refuses HIP np 5–6. | the script's provenance block in the job log |
| One fix per commit, prefixed `[T3]`, `[T4]`, `[T5]`, `[T6]`. Instrument and scripts `[T1]`. Docs `[docs]`. | V0 reverts a rejected fix by prefix. | `git log --oneline origin/develop..HEAD` |
| Existing timer keys keep their names and scopes. Only T1 adds keys (the six `*_wait` keys); T3–T6 add none. | `opt_profile.py compare` marks a key missing from either run `ERROR`. | `git diff <T1 commit> -- src/Canopy_Profiling.hpp` is empty |
| `comm_wait` is placed only where every rank of that component's `_comm` arrives on every call: function entry, or a block every rank enters (the M2M Allreduce block is entered on all ranks because the shared-cell list is replicated). It is never placed inside a branch on rank-local data. | A barrier some rank skips deadlocks the job. | by reading; T1 lists each site's reachability argument in the log |
| The wait switch, like `set_reporting`, must be set identically on every rank. It is a no-op without `CANOPY_ENABLE_PROFILING`, and with it off no barrier is called. | Collective precondition; profiling must not change production. | by reading `comm_wait` |
| Results unchanged. T3's plan lists equal the hash-driven build's. T4's columns are bitwise equal to a serial per-key `m2l_operator_block` loop. T6 changes the partition at np ≥ 2 on small graphs: it is judged by `TreePartitioner`, by `LaplaceSolve`'s `crossRankAgreement` and `matchesDirectSum`, and by the regenerated np 2 `bitForBitArtifacts` records. | Every change here is cost-only except T6's partition. | `testIndexedMatchesLegacy*`; T4's bitwise case; T6's Gate |
| Host-parallel loops use `Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>` with a `[&]` lambda; each iteration writes only its own column; no shared scratch outside the lambda. | Precedent (`src/Canopy_CommunicationPlan.hpp:1088-1092`); a hoisted `op[]` buffer is a race. | by reading; T4's bitwise case at 8 threads |
| Device kernels (T5/T6 only): `KOKKOS_LAMBDA` capturing local copies; no `this`, `[=]` or `KOKKOS_CLASS_LAMBDA`; functions called in kernels are `KOKKOS_INLINE_FUNCTION`. | A captured `this` is a host pointer on the GPU. | `git diff origin/develop...HEAD -- src \| grep -nE 'KOKKOS_CLASS_LAMBDA\|\[=\]\|this->'` empty |
| Every View names its memory space and is labelled. Host reads of device data follow a fence or `deep_copy`. Each new timer scope ends with a fence or host copy. No View construction per call outside a capacity check. | Timers do not fence on their own; no hot-path allocation. | by reading |
| MPI: only `_comm` of the owning component, never `MPI_COMM_WORLD` in `src/`. Every request completes (`MPI_Waitall`) before its buffer is reused or freed. GPU-aware sends use buffers that are fenced before the call. | Correct collectives and GPU-aware hand-offs. | `git diff origin/develop...HEAD -- src \| grep -n MPI_COMM_WORLD` empty; by reading |
| Fail loudly. T4's guard messages keep their text and abort on the calling thread. T6 keeps `partition_cells`' `std::runtime_error` cases. | A lenient path gives a plausible wrong field. | by reading |
| New code is warning-free: no warning names a changed file other than the HIP `-Wpass-failed` occupancy notes already present. | Project warning flags. | `grep -n warning` on the build log |
| Comments describe the code as it is; units, ownership and memory space on new members; no clang-format. | `CLAUDE.md`. | `git diff origin/develop...HEAD \| grep -niE 'previously\|used to\|no longer\|the old'` empty |
| `README.md` changes with the drivers' arguments (T1: `README.md:351-410`) and with a kept T6 (its Future Optimizations entry). `figures/CLAUDE.md` gains the `resetup`/`recold` states (T1). Canopy's `Optimizations.md` and `tasks/handover_multinode-comm-scaling.md` are written only by V2. | `CLAUDE.md`: keep README in sync; verdicts settle the lists. | `git diff origin/develop...HEAD -- README.md figures/CLAUDE.md Optimizations.md tasks/handover_multinode-comm-scaling.md` |
| Nothing in a Beatnik repository or spack env is edited, checked out, committed, built, installed or run. Beatnik files are read only, and cited under `BEATNIK` (Problem), an absolute path. Every Beatnik-side change is text in the hand-over note. | This design's measurements and verdicts stand on Canopy's drivers alone; Beatnik applies the hand-over in its own session. | every SHA on the log's `**Commits:**` lines is in the clone, and every script on its `**Jobs:**` lines is under the clone's `scripts/`; `grep -n '\.\./beatnik' tasks/multinode-comm-scaling*.md` empty |
| Metric runs never pass `-W`/`--comm-wait-split`. KEEP/REJECT follows `scripts/tuolumne/opt_profile/README.md`, "The acceptance rule", against T2's runs, not against `opt_baseline/`. | Barriers perturb; the shared baseline has no np 32/64. | V0's `compare` command line in the log |

### Deliberate deviations

- **The baseline is this design's own T2 run**, not
  `/p/lustre5/stewartj/Canopy/opt_baseline/`. That baseline is single-node
  and stops at np 16, at an older commit.
- **Cold costs are measured and judged on Canopy drivers only.**
  `maintain_replay` matches Beatnik's FMM parameters and replays the bubble's
  recorded positions, but with fixed charges, Canopy's own partition and one
  `Solver` per process. R1 covers the case where it does not reproduce the
  bubble's growth.
- **Marks are indexed over owned cells, not dropped for a sort-and-unique of
  the send buffers.** The compact index keeps the first-emission order, so
  every plan list is bitwise the same. A dedupe pass would reorder sends and
  need the lists re-sorted.
- **T6 regenerates committed reference data.** The serial METIS partition
  changes the np 2 partition of `LaplaceSolve`'s 600-particle problem, so the
  two np 2 records of `tests/data/laplace_solve_P6.txt` are regenerated in
  T6. The np 1 record does not change.
- **S4 is parallelized inside the basis, not in `DownwardSweep`.** The single
  call per missing set exists so a basis can share work across keys
  (`src/Canopy_DownwardSweep.hpp:3230-3233`). How to split the loop is
  therefore the basis's decision.

## Current state

- The clone exists on `opt/multinode-comm-scaling`. `D` exists and holds
  `stage_T1/` (T1's staged drivers), `smoke_T1/`, `logs/`, `runs_T2/` (the
  metric baseline every later `compare` names, with `summary.csv`) and
  `runs_T2_retry/` (T2's complete 13-launch run, the source of the `_hl`
  numbers).
- `Canopy::Profiling::set_comm_wait_split` and the six `*_wait` keys exist
  (`src/Canopy_Profiling.hpp:73-115`); `scaling_breakdown -S` records
  `resetup`/`recold`, `-W` and `maintain_replay --comm-wait-split` turn the
  split on. `opt_profile.py summary` names `first_solve` and `<state>_w0`.
  `run_scale_profile.flux` exists and has run twice (T2). `stage_opt_profile.sh`
  takes an optional driver list.
- `CartesianTaylorBasis::build_m2l_operators`
  (`src/Canopy_CartesianTaylorBasis.hpp:1190-1261`) checks the per-key guards
  in a serial pre-pass, then builds one column per key in a `parallel_for`
  over `DefaultHostExecutionSpace` (commit `6bb48e7`, T4). Its bitwise test
  `cartesian_taylor.m2l_operators_parallel_bitwise` passes at host concurrency
  1 and 8, under the Gate (T4).
- The caller of `build_m2l_operators` times it as `ilist_s4_op_table_build`
  (`src/Canopy_DownwardSweep.hpp:3196-3197`) and builds only the keys missing
  from the cache (`:3168-3243`).
- The Gate exports `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=524288`.
  glibc carves the static-TLS surplus from every thread's stack, and at the
  system doc's 2000000 a ROCr `AsyncEventsLoop` thread overflows its stack in
  start-up whenever 8 or more host threads are running. With 524288,
  `Canopy_Test_CartesianTaylor_SERIAL` starts at 8 threads every time (T4a).
  The other `scripts/tuolumne` scripts still use 2000000 (`Known_issues.md`).
- `build_all_interaction_lists_indexed` assigns `_m2l_send_mark` and
  `_p2p_send_mark` at `_n_owned * _nprocs` on every build
  (`src/Canopy_CommunicationPlan.hpp:1420-1424`). They are indexed by
  `_owned_slot[cell] * _nprocs + rank`; `build_index_tables` fills
  `_owned_slot` (−1 for a cell this rank does not own) and `_n_owned` beside
  `_cell_owner`. The receive and ghost marks stay `O(cells)`.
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
  (`src/Canopy_TreePartitioner.hpp`). `partition_cells` builds its graph,
  then partitions it inside the `partition_parmetis` timer scope: with fewer
  than `_serial_partition_vertices_per_rank × comm_size` vertices (default 512
  per rank, set by `set_serial_partition_vertices_per_rank`, 0 disables),
  rank 0 holds the whole graph and calls serial `METIS_PartGraphKway`;
  otherwise ParMETIS (`ParMETIS_V3_PartKway` / `ParMETIS_V3_AdaptiveRepart`).
  Either way the parts reach every rank through one `MPI_Allgatherv` (T6).
- Multi-node launches of both drivers exit with rc 139 after their done marker
  (`Known_issues.md`, "Multi-node HIP runs of `scaling_breakdown` segfault at
  exit"). A launch is judged by its marker.
- No `tasks/handover_multinode-comm-scaling.md` exists.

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
the task's own targets, and only when that diff is non-empty.

## Task sequence

Shared definitions:

- **`D`** = `/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling`;
  **`S`** = the clone's `scripts/tuolumne/opt_profile`; **`DATA`** =
  `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.
- **Gate** = `flux batch scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']`
  from the clone. It passes when every `rc` it echoes is 0.

### T1 — Instrument: wait split, re-setup state, cold summary states, scale suite — **DONE**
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
1. In the clone (already on the branch per Conventions), configure `build-tuolumne/`.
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

**Met.** Commit `627f09f`; the build `make -j 32 scaling_breakdown_ct
maintain_replay` in `build-tuolumne/` named only those targets and printed no
warning. Smoke job `fGEdcbYyu` (`scripts/tuolumne/mncs_t1_smoke.flux`, np 4,
from `$D/stage_T1`, logs in `$D/smoke_T1/`): all four launches reached their
done markers. The `-W` and `--comm-wait-split` launches printed all six
`*_wait` keys, and the two launches without the flag printed none.
`repartition_wait` appears in every `maintain` record, and every one
rebalanced (2 in `ct`, 12 in the replay). Both `ct` launches printed `resetup`
and `recold` records for both reps. `opt_profile.py summary` on `$D/smoke_T1`
has rows in `first_solve` and `cold_w0`. On `opt_baseline/runs` the new parser
reproduces every row of the old one and only adds the new states. The
`figures/CLAUDE.md` states edit is not done (the loop may not edit a
`CLAUDE.md`); its text is in the log, T1.

### T2 — Scale measurement at np 16–64 and the attribution — **DONE**
**Depends on:** T1
**Fill in:** this document's T5 and T6 (through `design-doc-writer`); the log.
**Removes:** nothing
**Reference:** Approach, "Hypotheses the measurement separates"; T1's scale
suite.
**Do:**
1. Submit `$S/run_scale_profile.flux $D/stage_T1 $D/runs_T2` through the loop's
   job wrapper (`"$TASKLOOP_SUBMIT" --purpose … <script> -- <args>`).
   - 13 launches on 16 nodes.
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
   - for the `_hl` variant: the cold excess, and the launch's wall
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
- The job log ends `### suite status=0`, with 13 done markers and a
  provenance commit equal to `$D/stage_T1/COMMIT`.
- The log carries the step 3 and step 4 tables at np 16, 32 and 64.
- T5 and T6 each are fine-grained tasks with a metric, or are marked
  **NOT TAKEN** with the numbers that decided it.
- Failure direction: the reproduction check of step 2 is recorded with its
  numbers. If it failed, the task stopped there, and T5/T6 are unchanged.

**Met.** Job `f3qxAuRVT3VH` (`$D/runs_T2_retry`) ends `### suite status=0`
with 13 done markers. Its provenance commit `627f09f…` equals
`$D/stage_T1/COMMIT`, and the binary md5s match T1. The first job,
`f3qwTC68KD1q` (`$D/runs_T2`), ran 12 of 13 launches to their markers;
`rep_exact_np64_hl` died there with heap corruption in its first `setup`
(log, T2). `$D/runs_T2` is the metric baseline: every metric config in it is
complete, and the retry agrees with it within noise on every metric key. The
reproduction check passes in both runs. Cold `p2p_ghost_comm` on `rep_exact`
`first_solve` grows ×6.5 (34.6 → 223.7 ms) and ×7.5 (27.6 → 206.0 ms) from
np 16 to 64. The log, `## T2`, has the step 3 table (five comm keys × np 16,
32, 64, plus the `_hl` variant) and the step 4 table (`maintain` at np 16, 32,
64). T5 is NOT TAKEN with the numbers that decided it. T6 is a fine-grained
task with the metric `rep_exact_np64:maintain:repartition` against
`$D/runs_T2`.

### T3 — Send marks over owned cells — **DONE**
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

**Met.** Gate job `f3qxV9RYQKXd` (`t3`, HEAD `b4b245e`, binary md5
`ecaeb3d2…`) ends `rc_serial=0`, `### gate status=0`: SERIAL np 1–6 of
`CommunicationPlan` all passed. Its `LastTest.log` has 21 `[ OK ]` lines (one
per rank, 1+…+6) and no `FAILED` for each of `testIndexedMatchesLegacyDeep`,
`testIndexedMatchesLegacyBasic` and `liveSetIndexedMatchesLegacy`, so every
np run ran all three, and the np > 1 non-empty-traffic assertion ran at
np 2–6. `build-tuolumne/build_T3.log` (one `make -j 32
Canopy_Test_CommunicationPlan_MPI_SERIAL`, rc 0) has no warning. No send-mark
index or assign remains over the full cell count.

### T4a — 8-thread start-up segfault of the CartesianTaylor SERIAL binary — **DONE**
**Depends on:** T1
**Fill in:** determined by step 1. Expected in the test harness
(`cmake/test_harness/unit_test_main.cpp`, `cmake/test_harness/test_harness.cmake`),
the Gate script's environment (`scripts/tuolumne/run_ctest_mncs.flux`), or
Kokkos/OpenMP/HIP initialization. A fix outside `src`, `tests`, `examples`
and `scripts/tuolumne` needs the user's approval before it is made, and so
does a module or Spack change.
**Removes:** the `Known_issues.md` entry
"`Canopy_Test_CartesianTaylor_SERIAL` run directly at 8 OpenMP threads
segfaults before any test", and `scripts/tuolumne/t4_diag.sh` once it is no
longer needed.
**Reference:** log, `## T4` (jobs `f3qxfLTk3tNK`, `f3qxgnfeyxjq`,
`f3qxhTGTBR7u`, `f3qxiGfRVj6P`, `f3qxjrxZWVbu`); `Known_issues.md`.
**Do:**
1. Capture a backtrace of the crash (a core file: lower only the soft core
   limit, `ulimit -S -c`, then raise it, since the hard limit cannot be
   raised; or `catchsegv`/`gdb` with a non-default environment). Record it in
   the log.
2. Fix the cause. A workaround that only lowers the thread count, runs under
   `gdb`, or retries until a run survives is not a fix.
3. Record in the log whether the crash predates T4: the backtrace's frames,
   not a pre-T4 build, decide it.
**Additional information needed:** the crash site (step 1). If the cause is
outside the repository (Kokkos, the OpenMP runtime, ROCm), report it and the
available fixes for the user to choose between.
**Exit criterion:**
- Through the Gate, the extra command
  `OMP_NUM_THREADS=8 ./tests/Canopy_Test_CartesianTaylor_SERIAL --gtest_filter=cartesian_taylor.index_map_bijection --kokkos-num-threads=8`,
  repeated 15 times in the job, exits 0 every time. Before the fix it fails
  12 of 15 (`f3qxiGfRVj6P`), so the run can fail.
- The `CartesianTaylor` stem still passes under ctest in the same job.

**Met.** The cause is the Gate's static-TLS surplus. A core file from job
`f3qxx5RC2sMR` shows the segfault in `get_nprocs` ← `arena_get2` ← `malloc` on
a ROCr `AsyncEventsLoop` thread. In job `f3qxzkPWCe6b` the faulting `rsp` is in
the guard page below that thread's 2,256,896-byte stack. The crash rate there
is 11 of 15 at a surplus of 2000000 and 0 of 15 at each of 1048576, 524288 and
262144. Fix commit `4f48f4b` sets the Gate's surplus to 524288; no compiled
code changed and nothing was built. Exit-criterion Gate job `f3qy2QtKKN5M`
(`t4a`, HEAD `4f48f4b`, binary md5 `1e827640…`, the T4 binary) shows 15 runs
of the `index_map_bijection` command at 8 threads, rc 0 each. The
`CartesianTaylor` stem passed under ctest (`rc_serial=0`, 1 of 1), with
`rc_extra=0` and `### gate status=0`.

### T4 — S4 over host threads — **DONE**
**Depends on:** T1, T4a
**Met.** Code commit `6bb48e7`. Exit-criterion Gate job `f3qyBK6EoW2K` (`t4`,
HEAD `bc98f50`, clean `src tests`, binary md5 `1e827640…`, the `6bb48e7`
build, not rebuilt) passed the `CartesianTaylor` stem under ctest (1 of 1, 13
gtest cases) with `rc_serial=0`. The extra command printed
`1368 keys, 35 x 35 entries each, host concurrency 8, 0 differing entries` and
`PASSED`, with `rc_extra=0` and `### gate status=0`. `build-tuolumne/build_T4.log`
has 0 warnings. The guards run once, in the serial pre-pass; the
`parallel_for` body has none (log `## T4 (exit criterion)`).
**Fill in:**
- `src/Canopy_CartesianTaylorBasis.hpp`: `build_m2l_operators`
  (`:1190-1261`) and its comment block above it (`:1120-1189`).
- `tests/tstCartesianTaylor.hpp`: a new `TEST( cartesian_taylor, m2l_operators_parallel_bitwise )`
  (`:2295`), beside `m2l_fused_vs_fallback` (`:2293`).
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

### T5 — Cold communication fix — **NOT TAKEN**
**Depends on:** T2
**Fill in:** nothing.
**Removes:** nothing.
**Reference:** log, `## T2`, the step 3 table.

No cold-comm component that H2, H5 or H6 explains exceeds 10 % of the np 64
cold solve's `drv_call_wall`, which is 1264.9 ms (`rep_exact_np64`
`first_solve`; threshold 126.5 ms). In T2's `$D/runs_T2`, slowest-rank
medians:
- **H5 (per-Solver, `ct` `cold` − `warmA`):** at most 9.6 ms (`m2l_comm`,
  np 16).
- **H6 (per-setup, `ct` `recold` − `warmA`):** at most 2.3 ms.

  The second sample, `$D/runs_T2_retry`, gives at most 10.3 and 5.1 ms.
- **H2 (off-node peers):** with the wait split on, the cold transfers are
  at or near steady. At np 16 / 32 / 64, `p2p_ghost_comm` moves
  7.3 / 8.0 / 10.1 ms against 4.9 / 5.1 / 9.0 ms steady. `m2l_comm`,
  `m2l_allreduce` and `l2l_comm` move 0.9–6.8 ms.

The cold excess is H1 plus one first-call cost:
- **H1.** The `_wait` keys sum to 1033.9 / 426.0 / 614.6 ms per cold
  evaluation. They absorb the cold S4 build (excess 148.8 ms at np 64, which
  T4 targets) and the cold M2L kernel (excess 168.8 ms at np 64; 442.7 and
  470.8 ms at np 16 and 32).
- **The M2M Allreduce's first call:** 271 / 144 / 216 ms in the transfer
  itself, not growing with np, and with no per-Solver or per-setup part (H3
  is the candidate).

H3 and H4 have no fix in scope. With `HIP_ENABLE_DEFERRED_LOADING=0`
(`rep_exact_np64_hl` in `$D/runs_T2_retry`), the cold M2L kernel excess is
138.8 against 154.2 ms, and the cold wall does not fall. The H2 launch-environment candidate
(`MPICH_OFI_STARTUP_CONNECT=1`) has neither a signal nor a documented
variable (log, T1), so hand-over row B6 does not apply.

### T6 — Serial METIS partition for small per-rank graphs — **DONE**
**Depends on:** T2; T3 (it creates the Gate script `scripts/tuolumne/run_ctest_mncs.flux`)
**Fill in:**
- `src/Canopy_TreePartitioner.hpp`:
  - a member `int _serial_partition_vertices_per_rank = 512;` and a public
    `void set_serial_partition_vertices_per_rank( int v )` beside the
    accessors (`:156-160`). `v` is a vertex count per rank, `v >= 0`, and 0
    disables the serial path. Throw `std::invalid_argument` for `v < 0`.
  - `partition_cells` (`:415-720`) and its comment (`:276-287`).
- `tests/tstTreePartitioner.hpp`: a new
  `TEST( TreePartitioner, testSerialPartitionPath )` after
  `testRefreshKeepsPartition` (`:1158`).
- `tests/data/laplace_solve_P6.txt`: the two np 2 records, regenerated.
- `docs/design.md`, "Load Balancing" (`:13-`): one paragraph on the serial
  path and its threshold.
**Removes:** the np 2 records `(2,0)` and `(2,1)` of
`tests/data/laplace_solve_P6.txt`, which the regenerated ones replace.
`README.md`'s "Partition cost on small trees" entry (`:665-681`) stays until
V0 keeps T6; V2 deletes it then.
**Reference:** T2's step 4 table (log, `## T2`): at np 64,
`partition_parmetis` carries 91.6 ms of `repartition`'s 93.3 ms growth from
np 32. The graph is about 23.1k non-shared vertices at every np, so about 360
per rank at np 64 and about 720 at np 32. The METIS 5.1.0 library is already
linked beside ParMETIS 4.0.3 (`libmetis.so` on every target's link line), and
`<parmetis.h>` includes `<metis.h>`.
**Do:**
1. In `partition_cells`, compute
   `serial = _comm_size > 1 && _serial_partition_vertices_per_rank > 0 && n < static_cast<long long>( _serial_partition_vertices_per_rank ) * _comm_size`
   right after the vertex-count check (`:494-501`). `n` agrees on every rank,
   so every rank takes the same branch.
2. Serial: rank 0 supplies every vertex. Set `supplier[m] = 0` for all `m`
   (`:509-522`) before `vtxdist` is built, so rank 0's rows are the whole
   graph in global IDs 0…n−1 and other ranks have none. Graph building is
   otherwise unchanged.
3. Inside the existing `TIMER_PARTITION_PARMETIS` scope (`:611-680`),
   serial: rank 0 calls `METIS_PartGraphKway` on `xadj`/`adjncy`/`vwgt`/`adjwgt`
   with `ncon`, `nparts = _comm_size`, the same `tpwgts` and `ubvec`, and
   `METIS_OPTION_SEED = 15`, `METIS_OPTION_NUMBERING = 0`. It covers both
   `partition` and `repartition`, because METIS has no adaptive mode. The
   status check reuses `pm_failed`, with the message naming
   `METIS_PartGraphKway`. Skip `MPI_Comm_split` in the serial branch. The
   existing `MPI_Allgatherv` (`:677-679`), with every count 0 except rank 0's,
   delivers the parts to every rank. The part-range check and `result` stay
   as they are. Timer keys are unchanged (Conventions).
4. The test builds a tree of at least a few hundred cells. It calls
   `partition_cells` with the threshold set to 0 (ParMETIS) and to `1 << 30`
   (serial), for `adaptive` false and true. In each case it asserts that
   every non-shared cell has a part in `[0, nprocs)`, that the map's hash
   agrees across ranks (`MPI_Allreduce` min = max), and, at np ≥ 2, that more
   than one rank receives cells. A negative threshold throws
   `std::invalid_argument`.
5. Commit `[T6]`.
   `make -j 32 Canopy_Test_TreePartitioner_MPI_SERIAL Canopy_Test_TreePartitioner_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_HIP`.
6. Before regenerating, run Gate
   `t6pre '^Canopy_Test_LaplaceSolve_MPI_SERIAL_np_[12]$' -`. This is the
   failure direction: `bitForBitArtifacts` at np 2 fails against the old np 2
   records, and np 1 passes.
7. Regenerate as `tests/tstLaplaceSolve.hpp:56-66` describes: run the SERIAL
   test at np 1 and 2 with `CANOPY_LAPLACE_SOLVE_REGENERATE=<dir>` through
   the Gate's extra-command slot, and concatenate the parts into
   `tests/data/laplace_solve_P6.txt` under its header. Commit `[T6]`.
**Exit criterion:**
- Gate
  `t6 '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_SERIAL_np_[1-6]$' '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_HIP_np_[1-4]$'`
  passes at the final T6 commit.
- `git diff <T6 code commit>^ -- tests/data/laplace_solve_P6.txt` changes
  only the np 2 records. The np 1 record is byte-identical, since np 1 does
  not take the serial path.
- The build log has no new warning.
- Failure direction: the `t6pre` Gate shows `bitForBitArtifacts` failing at
  np 2 against the old references. That shows the np 2 solve took the serial
  path.
- Target metric for V0:
  `--metric 'rep_exact_np64:maintain:repartition'` against `$D/runs_T2`
  (117.67 ms there). `repartition` includes migration, so the larger moves a
  non-adaptive partition may cause count against the metric.

**Met.** Gate `t6` job `f3qyJbXg4DWP` at `3355508`: SERIAL 12/12 Passed
(`rc_serial=0`), HIP 8/8 Passed (`rc_hip=0`), `### gate status=0`, flux exit
0; `testSerialPartitionPath` has 21 `[ OK ]` lines at SERIAL np 1–6. Failure
direction: `t6pre` job `f3qyHTsgQvyM` at `df9ad20`, np 1 Passed, np 2 failed
only `bitForBitArtifacts` (`nops` 462/393 against 438/406 now); its extra
command regenerated the parts (`rc_extra=0`). `git diff df9ad20^ --
tests/data/laplace_solve_P6.txt` changes 8 lines, all in the `(2,0)` and
`(2,1)` records; the regenerated np 1 part is byte-identical to the
committed one. `build-tuolumne/build_T6.log`: rc 0, only the HIP
`-Wpass-failed` occupancy note present before T6. V0 measures the metric.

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
4. Run `python3 $S/opt_profile.py compare $D/runs_T2 $D/runs_V0 --all --csv $D/compare_V0.csv`
   with:
   - T3: `--metric 'rep_exact_np16,rep_exact_np32,rep_exact_np64:maintain:commplan_dtt_traversal'`;
   - T4: `--metric 'rep_exact_np16,rep_exact_np32,rep_exact_np64:first_solve:ilist_s4_op_table_build'`
     and `--metric 'ct_np16,ct_np32,ct_np64:cold:ilist_s4_op_table_build'`;
   - T6: `--metric 'rep_exact_np64:maintain:repartition'` (T5 is NOT TAKEN).
5. Apply the acceptance rule. A comm-dominated metric within 5 points of 0 %
   gets a second suite run before its verdict. Revert each rejected fix, and
   rerun only the Gate stems of the code it reverted. If anything was
   reverted, rerun the scale suite into `$D/runs_V0_final` from a stage of the
   final HEAD; otherwise `$D/runs_V0` is final.
6. **Scaling table.** From `compare_V0.csv` (or a `compare` of `runs_T2`
   against `runs_V0_final`), tabulate at np 16, 32 and 64, T2 against the
   final run, slowest-rank medians in ms, with the change in %:
   - `rep_exact_np<n>:first_solve`: `m2m_allreduce`, `m2l_comm`,
     `m2l_allreduce`, `l2l_comm`, `p2p_ghost_comm`, `ilist_s4_op_table_build`,
     `drv_call_wall`;
   - `rep_exact_np<n>:maintain`: `repartition`, `comm_plan_build`,
     `drv_call_wall`;
   - `rep_exact_np<n>:solve`: `drv_call_wall`.

   These are the replay's counterparts of the bubble profile's `first`
   comm and S4 bars, steady `repartition` and steady wall. V2 copies the table
   into the hand-over note.
**Exit criterion:**
- Every taken fix has a KEEP or REJECT in the log, with `compare`'s line.
- No kept fix makes any config's `drv_call_wall` worse by 5 % or more.
- The `MultiSolve` Gate passes at the final HEAD.
- The log has the step 6 table at np 16, 32 and 64, from a suite run whose
  provenance commit is the final HEAD.
- Failure direction: `compare` exits 1 exactly when some metric is REJECT,
  and every REJECT has its revert commit.

### V2 — Settle Canopy's lists and write the Beatnik hand-over note — **NOT STARTED**
**Depends on:** V0
**Fill in:**
- Canopy `Optimizations.md`;
- `README.md` "Future Optimizations" (a kept T6's entry only);
- `tasks/handover_multinode-comm-scaling.md`: new.
**Removes:** from Canopy's `Optimizations.md`, any entry a kept fix settles.
**Reference:** `CLAUDE.md`, "Track optimization opportunities"; read-only, the
Beatnik anchors the note names: `BEATNIK/Optimizations.md`, "## Far-field
(FMM) evaluation" (`:78-87`, `:88-92`, `:134-139`);
`BEATNIK/tasks/canopy_profiling.md` (`:1002-1004`, `:1724-1726`,
`:1763-1774`); `BEATNIK/scripts/tuolumne/runtime_env.sh`;
`BEATNIK/tasks/steve-profiling2.md`, "Runs", "Lustre layout", "Job script".
**Do:**
1. Canopy's `Optimizations.md`: add the optimizations noticed during this
   work, citing their task; delete the entries a kept fix settles.
2. Write the hand-over note to the specification below, reading each Beatnik
   anchor read-only to copy its text exactly.
3. Commit both `[docs]` on the branch.

**Hand-over note specification.** `tasks/handover_multinode-comm-scaling.md`
is self-contained: a session working in Beatnik applies it without reading
this design. It has these sections, in this order.

- **Header.** Title `# Hand-over to Beatnik: multinode-comm-scaling`. Then:
  - what it is: Beatnik-side edits that follow from Canopy's
    multinode-comm-scaling verdicts, not yet applied in Beatnik;
  - the Canopy dependency: branch `opt/multinode-comm-scaling`, the HEAD V0
    judged, and per task (T3–T6) its commit SHAs and its verdict (KEEP,
    REJECT, NOT TAKEN). A Beatnik build sees the kept fixes only at a Canopy
    commit that contains that HEAD (the branch, or `develop` after its merge);
  - that each `tasks/` edit in Beatnik goes through Beatnik's own
    `design-doc-writer`, and the progress-log section is appended last;
  - V0's scaling table (step 6), with the run directories and job IDs.
- **One section per Beatnik change**, `## B<n> — <target file> — <anchor>`.
  Each section has three fields:
  - **Target:** the absolute Beatnik path and the anchor: the heading, or the
    entry's first bold phrase, quoted exactly as it is in the file;
  - **Edit:** the exact text to delete, add, or put in place of the anchored
    text, written out in full (not a rule);
  - **Evidence:** the verdict, the `compare` line and the numbers behind it,
    the Canopy commits, and the job IDs.

  The sections, with the rule V2 applies to produce each **Edit:**:

  | ID | Target and anchor | Edit, by verdict |
  |---|---|---|
  | B1 | `Optimizations.md`, `**Cold-evaluation communication setup grows with node count.**` | The entry covers the cold comm growth and the np 64 `repartition` rise. A half is settled when its fix is kept: cold comm by a kept T5, or by T2 attributing the growth wholly to H1/H3/H4 with T4 kept; `repartition` by a kept T6. Both settled: delete the entry. Otherwise rewrite it to keep only the unsettled half, ending with one sentence of the measured result (np 64 replay numbers from V0's table, the verdict, the job ID). |
  | B2 | `Optimizations.md`, `**The cold operator-table build (S4) does not scale.**` | T4 KEEP: delete the entry. Otherwise keep it and append one sentence: T4's verdict, the np 64 `first_solve` `ilist_s4_op_table_build` before and after, the job ID. |
  | B3 | `Optimizations.md`, `**The indexed comm plan's mark arrays grow with cells × ranks.**` | T3 KEEP: delete the entry. Otherwise as B2, with `commplan_dtt_traversal` at `maintain`. |
  | B4 | `tasks/canopy_profiling.md`, the `**Carried by**` line under `### O4 — Parallelize the host operator-table build` | Replace the line with one stating T4's verdict, its commit, and the np 64 cold S4 figures. The heading's status is unchanged. |
  | B5 | `tasks/canopy_profiling.md`, `### S1… — Scale optimizations`, the bullets containing `NBX sparse peer discovery` and `partition cost on small per-rank trees`; and the `**Carried by**` line under `## Phase S — scale (multi-node)` | A bullet whose candidate T6 took and V0 kept: delete it. Any other: keep it and append T6's verdict for it (taken and rejected, or not taken, with T2's step 4 numbers). Rewrite the `**Carried by**` line to state which candidates are settled. |
  | B6 | `scripts/tuolumne/runtime_env.sh`, the `export OMP_NUM_THREADS` line | Present only when T5 took and kept H2: add `export MPICH_OFI_STARTUP_CONNECT=1` after the anchor, with T5's np 64 launch-wall and cold-excess numbers as evidence. |
  | B7 | `tasks/canopy_profiling-progress-log.md`, end of file | A new section `## Canopy multinode-comm-scaling` holding V0's scaling table, the per-task verdicts and commits, and `**Affects:**` naming S0 (the NBX and partition-cost candidates are settled here) and O4. |

- **Recommended Beatnik follow-up: re-measure on the bubble.** The replay
  table is the evidence for B1–B5. The note recommends that Beatnik rebuild
  `profile_bubble` against the Canopy commit in the header and re-run its
  bubble profile, and gives the run spec:
  - `profile_bubble` with `profile_exact.args`, the `exact` policy, 200 steps,
    as steve-profiling2, "Runs";
  - np 1, 4, 16, 32 and 64 on 1, 1, 4, 8 and 16 nodes, 4 ranks per node,
    `OMP_NUM_THREADS=24`; expected walls 904, 455, 318, 291 and 299 s, the
    steve-profiling job walls (`BEATNIK/reports/steve_profiling/README.md`,
    "Run checks");
  - the comparison against its existing `exact` results
    (`/p/lustre5/stewartj/beatnik/sp2/results/exact`) with
    `compare_profile.py --run exact=… --run <new>=…`;
  - what to tabulate per np: the `first` bars of the five comm phases and S4,
    steady `repartition`, steady `drv_step_wall`;
  - what it confirms: each kept fix lowers its phase on the bubble, and no
    steady `drv_step_wall` is worse than `exact`'s by more than the measured
    run-to-run spread; a kept fix that does not show is re-recorded in
    Beatnik's `Optimizations.md` with those numbers;
  - the check for R4: `OMP_NUM_THREADS` in the job log, and each rank bound to
    its 24 cores.
**Exit criterion:**
- The note exists with the header, every B section that applies (B1–B5 and
  B7 always; B6 only for a kept H2), and the follow-up section.
- Each **Target:** anchor occurs exactly once in its file:
  `grep -cF '<anchor>' <absolute target path>` prints 1 for each.
- Each **Edit:** matches its verdict by the B-table rule, and each
  **Evidence:** names a job ID and a commit on the branch or NOT TAKEN.
- `git diff <V0 HEAD> --stat` lists only `Optimizations.md`, the note, and
  `README.md` when T6 was kept.
- Failure direction: a B section whose fix was rejected or not taken keeps its
  entry with the appended sentence, not a deletion.

## Known risks

**R1 — The replay does not reproduce the bubble's cold growth.** The sheet's
partition, peer count or cell count differs from the bubble's. **Presents
as:** T2's reproduction check fails. The cold `p2p_ghost_comm`/`l2l_comm` stay
flat from np 16 to 64 on `rep_exact` while the bubble's grow 24× and 8×.
**Action:** T2 stops and asks the user. The options are:
- judge T5/T6 on `ct` alone, whose cold states do not depend on the
  trajectory, and keep T3/T4, which do not depend on the reproduction;
- mark T5 and T6 **NOT TAKEN** with the numbers, and add the cold-comm
  split to the hand-over note's recommended Beatnik measurement.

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
`OMP_NUM_THREADS=24` (`BEATNIK/scripts/tuolumne/runtime_env.sh:46`),
and Canopy's suite sets 8. A job with 1 thread sees no gain. **Presents as:**
V0 KEEPs T4 while `first_solve`'s `ilist_s4_op_table_build` does not fall, or
Beatnik's re-measure on the bubble shows no change in its `first` S4 bar.
**Distinguishing:** the concurrency T4's test prints, and `OMP_NUM_THREADS` in
the job log. Rank-to-core binding under `mpibind` must give each rank its
cores. The hand-over note's follow-up section carries this check to Beatnik.

**R5 — Parallel S4 changes bits.** The lambda body may compile with different
contraction or vectorization than the serial loop. **Presents as:** T4's
bitwise case fails by about 1 ulp on some entries at every concurrency,
including 1. A race fails only at concurrency > 1, and differently from run to
run. **Action for the ulp case:** both paths must call the same out-of-line
host function per key. Do not loosen the comparison.

**R6 — Skew moves rather than disappears.** With the wait split on, wait
time is counted at the first barrier after the slow work, so a skew source
upstream of several comm sites is charged once, at the earliest.
**Presents as:** `_wait` large at the M2L shared-locals Allreduce and small
elsewhere, while the unperturbed run shows every site large. **Reading:** sum
the `_wait` keys per evaluation, and attribute each to the cold work between
it and the previous barrier, not to the comm key it precedes.

**R7 — The multi-node exit segfault hides a real failure.** Launches exit
rc 139 after their markers (`Known_issues.md`). **Presents as:** rc 139
everywhere. **Distinguishing:** the done marker. A launch without it failed,
whatever its rc.

**R8 — The serial partition moves more cells per rebalance.** METIS has no
adaptive mode. A serial repartition therefore starts from scratch, where
`ParMETIS_V3_AdaptiveRepart` starts from the current owners, and can migrate
far more particles. **Presents as:** V0's
`rep_exact_np64:maintain:repartition` falls less than `partition_parmetis`
does, or rises, while `partition_parmetis` falls. Steady `comm_plan_build` or
`drv_call_wall` at `maintain` may rise too. **Distinguishing:** the remainder
(`repartition` − `partition_graph` − `partition_parmetis`) against T2's 11.2
ms at np 64. **Action:** V0 judges by the metric as written. A REJECT records
the remainder's growth in the log, for a later design to weigh METIS's
`METIS_PartGraphKway` with a migration-aware refinement.
