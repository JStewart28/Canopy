# Downward sweep round 2: operator-cache eviction, exchange lists, the range guard, the untimed ilist build

**Status:** NOT STARTED

## Problem

Four refinements of `DownwardSweep` (`src/Canopy_DownwardSweep.hpp`) left
after the opt-ilist-build and optimizations1 designs. Each costs Beatnik's
483,074-vertex bubble measurably; none is a correctness issue.

| ID | Optimization | Target metric (`opt_profile.py` form) |
|---|---|---|
| E1 | On a column-cap overflow, keep the cached operators the new tree uses and drop the rest, in place of emptying the cache | none in the suite (its default cap never overflows); judged by T2's own replay pair (keys built, `ilist_s4_op_table_build`) |
| X1 | Build the M2L and L2L exchange lists once per `setup()`, not on every solve and at every depth | `lap_np04,ct_np04,lap_np16,ct_np16,lap_w16,ct_w16:warmA:m2l_comm+l2l_comm` |
| W1 | Widen the M2L key's offset bound for `CartesianTaylorBasis`, so the pairs its range guard refuses take the operator table instead of the per-pair fallback (conditional on T1) | `rep_exact_*:solve:m2l_kernel` |
| R1 | Find and cut the part of `dn_build_ilist` that no stage timer covers (defined by T1) | `lap_*:warmB:dn_build_ilist` |

End state: each optimization has landed in its own commits on branch
`opt/downward-sweep-opt2`, one profiling suite run (V1) has judged X1, W1 and
R1 against this design's baseline (T1), T2's replay pair has judged E1, every
rejected one is reverted, and `tasks/handover_downward-sweep-opt2.md` states
the edits that leave Beatnik's `Optimizations.md` (Far-field section) carrying
only what is left, for a session working in Beatnik to apply. This design
writes nothing in the Beatnik repository.

**Out of scope, because another design owns the code:**
- Batching the per-pair fallback on the device and fusing the per-depth M2L
  launches: `tasks/opt-m2l-kernel.md` (O-FB, O-LA). W1 removes refusals; O-FB
  makes the refusals that remain cheaper. The two compose.
- The shared-cell snapshot and Allreduce
  (`snapshot_shared_locals_at_depth`, `allreduce_shared_locals_at_depth`),
  including their per-depth `_device_cells` mirror at depths with no shared
  cell: `tasks/opt-sweep-comm.md` T2. This design does not edit those two
  functions.
- Raising Beatnik's `FmmParams::m2l_op_count_cap` default:
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/ff-evaluate-overheads.md`. E1 only
  stops a cap overflow from rebuilding operators the cache already holds; it
  does not change which pairs the cap refuses.
- The Canopy `Optimizations.md` entries of `tasks/optimizations1.md`, unless
  T5 takes one (T5 says which).

## Approach

### Where the work happens and how it is measured

All work happens in the existing clone `$CLONE` =
`/g/g20/stewartj/research-bridges/canopy-dev/Canopy-downward-sweep-opt2`,
already on branch `opt/downward-sweep-opt2` off `develop`, build directory
`$CLONE/build-tuolumne/` configured by `run_cmake_tuolumne.sh` (RelWithDebInfo,
HIP, testing and examples on, profiling level 2). Suite output root
`D=/p/lustre5/stewartj/Canopy/opt_downward-sweep-opt2/`. `S` =
`$CLONE/scripts/tuolumne/opt_profile`. Spack environment and run environment
per `systems/tuolumne/claude.md`.

The suite (`scripts/tuolumne/opt_profile/README.md`) runs twelve launches in
13–18 min (jobs `f3pyUehLtCaK` 17.5 min, `f3qLZq5fkxWT` 12 min 43 s), so T1
and V1 wait for it in-session. The shared baseline under `opt_baseline/` is
from `5c0363b`, before three designs merged, so T1 takes this design's own
baseline at the branch point from `develop` plus T1's instrumentation, under `$D/baseline/`.
Nothing is written under `opt_baseline/`.

The replay configs (`rep_*`) replay `deforming_sheet_483k/dense`, the
483,074-vertex bubble trajectory, through `maintain_replay`
(`CartesianTaylorBasis`, `P_ORDER` 3, `m2l_op_count_cap` 262144,
`examples/06_maintain_replay/maintain_replay.cpp:98`, `:432-441`). Its
`rep_exact_np04` builds refuse 90,336–90,348 pairs to the range guard of
8.03 M M2L pairs (`REPLAY level=` lines of
`$D_opt1/runs_0b6d8a3/rep_exact_np04.log`, where
`$D_opt1=/p/lustre5/stewartj/Canopy/opt_optimizations1`), the same population
Beatnik measures on the bubble (85,858–94,638 per evaluation). The replay is
therefore this design's stand-in for Beatnik; no Beatnik build or run is part
of it.

**Acceptance rule** (`scripts/tuolumne/opt_profile/README.md`): an
optimization is kept on any improvement (> 0 %) of its target metric, and
rejected (its commits reverted with `git revert`) otherwise. No kept
optimization may make `drv_call_wall` of any config and state worse by 5 % or
more unless the regression is outside the code it changed. X1's metric is
mostly communication, so a KEEP or REJECT within 5 points of 0 % needs a
second suite run on the branch (the README's second-run rule).

**Why each metric sees only its own optimization:** X1 changes only the two
exchange functions, timed as `m2l_comm` and `l2l_comm`. W1 changes which pairs
take the fallback, which runs inside `m2l_kernel`
(`run_m2l_at_depth`, `:3978-3994`); the scaling configs have no range-guard
refusals (opt-m2l-kernel, Approach), so W1 moves `m2l_kernel` only in
`rep_*`. W1 also enlarges `CartesianTaylorBasis`'s dense key table, which
moves `dn_build_ilist` in `ct_*`, so R1's metric is `lap_*` only, and V1
reports `ct_*` beside it. E1 changes nothing unless the cache overflows,
which the suite's default caps never do (`fb_cap=0` on every `REPLAY` line).

### Build budget

Canopy is header-only: every test or driver target recompiles the library, so
each target costs a full compile, and builds dominate a session's time. Builds
here are the minimum that verifies each task.

| Task | Targets built (one `make -j 32` naming all of them) | Count | Gate stems |
|---|---|---|---|
| T1 | `scaling_breakdown scaling_breakdown_ct maintain_replay Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP` | 5 | `DownwardSweep` |
| T2 | `maintain_replay Canopy_Test_DownwardSweep_MPI_{SERIAL,HIP}` | 3 | `DownwardSweep` |
| T3 | `Canopy_Test_{DownwardSweep,LaplaceSolve,MultiSolve}_MPI_{SERIAL,HIP}` | 6 | `DownwardSweep\|LaplaceSolve\|MultiSolve` |
| T4 | `maintain_replay Canopy_Test_{DownwardSweep,CartesianTaylorSolve,FarFieldContract}_MPI_{SERIAL,HIP}` | 7 | `DownwardSweep\|CartesianTaylorSolve\|FarFieldContract` |
| T5 | `Canopy_Test_{DownwardSweep,LaplaceSolve}_MPI_{SERIAL,HIP}` | 4 | `DownwardSweep\|LaplaceSolve` |
| V1 | the three drivers; after a revert, only the stems of the reverted task | 3 (+ that task's count) | the reverted task's stems |

Why these stems and no others:
- `DownwardSweep` holds every interaction-list, operator-cache and
  dense-classify comparison test (`DownwardSweepCaching.*`), so every task
  that touches the sweep runs it.
- T3 changes communication lists, so it needs the solves that rebuild the
  plan across migrate and rebalance (`MultiSolve`, the regression tier) and
  the bitwise artifact hashes (`LaplaceSolve.bitForBitArtifacts`).
- T4 changes a basis trait: `CartesianTaylorSolve` is the basis's
  end-to-end accuracy test, and `FarFieldContract` is the only stem that
  compiles the test basis `CanopyTest_MonopoleBasis`, which must gain the
  trait. `MultiSolve` and `LaplaceSolve` use `LaplaceKernel`, whose bound does
  not change, so T4 does not run them.
- T5 changes the interaction-list build: `DownwardSweep` checks the list
  against the plan; `LaplaceSolve.bitForBitArtifacts` checks the artifacts.

Rules (Conventions repeats them as checkable rows):
- One `make -j 32 <targets>` per build. A rebuild after a fix names only the
  targets the fix affects; the task's final Gate runs on binaries built from
  its last code commit.
- No task builds a target to learn whether a failure predates it. It reads
  `Known_issues.md` and the `## Sweep` sections of
  `tasks/optimizations1-progress-log.md` (the gate stems passed there),
  records the failure, and stops for the user if that does not settle it.
- **A reviewing session does not recompile.** If `git diff <task's last
  commit>..HEAD -- src tests examples CMakeLists.txt cmake` is empty, it
  re-runs nothing that the implementing session's `**Jobs:**` line already
  shows, and reads that job's output and the binaries' md5 in its provenance
  block. It rebuilds, naming only the task's targets, only when that diff is
  non-empty.
- The profiling suite runs twice in the design: T1 and V1 (a third time only
  under the second-run rule).

### E1 — keep the new tree's cached operators on overflow

Stage 4 of `build_interaction_list_device` (`:3131-3320`) fills the
persistent operator cache with the keys the tree realized and lacks, then
gathers the tree's table from it. When the cache plus the missing keys would
exceed `m2l_effective_op_cap()`, it empties the cache and rebuilds every key
of the tree (`:3184-3190`); it also empties it when the cache is already over
the cap (`:3164-3165`). Under a level-carrying basis on a changing tree the
cache keeps gaining keys, so once its union passes the cap every later build
rebuilds the whole tree's key set (up to the cap, 32768 columns, on Beatnik's
bubble). The comment at `:840-847` argues an eviction policy "would need a
usage order the sweep does not have"; the current tree's key set (`ops`) is
that order, and it is all the sweep needs.

New private member `_evict_m2l_op_cache_to( const std::vector<M2LKey>& keep )`:
- Precondition: `keep` is this build's `ops` (distinct, at most
  `effective_op_cap` keys). It walks `keep` in order, collects the cache
  columns of the keys present, and sorts those source columns ascending.
- Host cache: copies each kept column to positions `0, 1, …` in ascending
  source order, in place (a column moves only to a lower or equal index, and
  ascending order never overwrites a column not yet copied). Rebuilds
  `_m2l_op_cache_index` from the kept keys and their new positions and sets
  `_m2l_op_cache_size` to their count.
- Device copy (`_m2l_op_cache_device`, only where `execution_space` cannot
  read `HostSpace`): the same permutation as one gather kernel from the old
  device View into a fresh `"m2l_op_cache_device"` View of the same extents,
  then a swap, and `_m2l_op_cache_device_size` set to the kept count. The
  kept columns are already on the device, so nothing is uploaded; the copy is
  bitwise.
- Extents are never shrunk; `_grow_m2l_op_cache` then grows as today.

Stage 4 calls it in place of both `clear_m2l_op_cache()` calls: before 4a
when `_m2l_op_cache_size > effective_op_cap`, and inside 4a when
`_m2l_op_cache_size + missing.size() > effective_op_cap`. After eviction the
cache holds a subset of `ops`, so `missing` is recomputed and the refill
always fits. `clear_m2l_op_cache()` stays public and is still what the
parameter and width setters call (`:505`, `:559`). The table is bitwise the
one a clear-and-refill gives, column for column, because each kept column is
a copy of what the builder wrote. `m2l_op_keys_built_count()` keeps counting
only builder calls, so it shows the saving directly.

### X1 — exchange lists built once per setup

`exchange_multipoles_for_m2l` (`:3782-3844`, timer `m2l_comm`) rebuilds, on
every solve, per-peer `std::map`s of the M2L plan's sends and receives with a
hash lookup and a sort per peer. `exchange_locals_after_l2l_at_depth`
(`:4227-4321`, timer `l2l_comm`) mirrors all of `_device_cells` to the host
at every depth and rebuilds the same kind of maps for the L2L plan, filtered
to that depth. Both depend only on the plan and the cell map, which change
only through a `setup()`: every plan rebuild in `Solver` is followed by
`downward.setup()` (`src/Canopy_Solver.hpp:421`, `:494`, `:562`, `:591`).

New private member `_build_exchange_lists( comm_plan )`, run from `execute()`
just before `exchange_multipoles_for_m2l` when `_exchange_lists_dirty` is set
or `&comm_plan` differs from `_exchange_lists_plan`. `setup()` sets
`_exchange_lists_dirty = true` for both `TopologyChange` values (one line).
From one host mirror of `_device_cells` it fills:
- `_m2l_exch_sends`, `_m2l_exch_recvs`: `std::map<int, std::vector<int>>`,
  exactly what the two `sort_and_flatten` calls produce today;
- `_l2l_exch_sends_at_depth`, `_l2l_exch_recvs_at_depth`:
  `std::vector<std::map<int, std::vector<int>>>` of size `_max_depth`, entry
  `d` exactly what `exchange_locals_after_l2l_at_depth( d )` builds today.

The two exchange functions then call `detail::coalesced_view_exchange` with
the stored maps (`src/Canopy_MpiCoalescedExchange.hpp:98-102` takes them by
`const&`, so its signature does not change). A depth whose two maps are empty
returns before the call, as today. Every rank builds its own lists from the
same plan and the same key order, so pack and unpack order is unchanged and
the exchange is bitwise the same.

A key in the plan that is missing from `*_key_to_cell_idx` is skipped today
(`continue` at `:3806`, `:3815`, `:4264`, `:4275`). `_build_exchange_lists`
keeps skipping it: for the exchanges the plan legitimately names cells
another rank's tree view may lack, and changing that is not this design's
question.

### W1 — widen the offset bound for `CartesianTaylorBasis` (conditional)

The classify pass refuses a pair a key, sending it to the per-pair fallback,
when `|dd| > KernelType::m2l_key_dd_max` or any offset component exceeds
`M2L_KEY_OFFSET_MAX = 32` (`:670-677`, `:2474-2479`, dense branch
`:2766-2768` and `:2901-2906`). Offsets are in half-widths at the deeper cell's depth, so a
cross-depth pair at `|dd| ≥ 2` easily exceeds 32. Each refused pair costs
52–109x a table pair on HIP (README, "Batch the per-pair M2L fallback on the
device"); 90k refusals per build are worth several million table pairs, which
is why `m2l_kernel` holds 6.4–11.0 % of Beatnik's HIP step.

**The choice: widen the bound (route b), not batch the fallback (route a).**
Route a is designed in `tasks/opt-m2l-kernel.md` (O-FB) and makes each
refusal cheaper; route b makes the refused pairs ordinary table pairs at the
fused kernel's cost, which O-FB cannot match. The two compose. Route b has
three costs, and T1 measures what decides them:
1. **The dense key table grows with the cube of the bound.** It has
   $L \cdot D \cdot (2W+1)^3$ four-byte slots (`:2766-2779`); for
   `CartesianTaylorBasis` $D = 1$ (`key_needs_dd = false`) and
   $L$ = tree depth + 1. At $L = 11$: $W = 32$ gives 3.0 M slots (12 MB),
   $W = 64$ gives 23.6 M (94 MB), $W = 128$ gives 186.7 M (747 MB). Above 128
   the table is not affordable, so $W \in \{64, 128\}$.
2. **Admitted pairs add distinct keys**, each a host-built operator column
   that counts against the column cap. If the widened demand passes the cap,
   pairs move from the range guard to the count cap and nothing is gained.
3. **Only offset refusals are addressed.** A pair refused by the `|dd|` guard
   stays refused. For this basis that guard is not a precision bound
   (`src/Canopy_CartesianTaylorBasis.hpp:460-470`), but relaxing it is not
   part of W1: it changes the fallback population every basis shares.

The bound becomes a basis trait, `static constexpr int m2l_key_offset_max`,
beside `m2l_key_dd_max`, so `LaplaceKernel` keeps 32 (its dense table has
$D = 13$ and would grow 8x at 64) and the `MultiSolve` fallback regression,
which uses `LaplaceKernel`, keeps its population. `DownwardSweep` reads
`KernelType::m2l_key_offset_max` wherever it reads `M2L_KEY_OFFSET_MAX` now.

**Decision rule (T4 applies it to T1's numbers):** with $R$ the median
range-guard refusals per build on `rep_exact_np01` and $R_{off}(W)$ the
refusals with `|dd|` within its bound and largest offset component at most
$W$, take the smallest $W \in \{64, 128\}$ with $R_{off}(W) \ge R/2$. If
neither qualifies, W1 is NOT TAKEN and T4 records why.

### R1 — the untimed `dn_build_ilist` remainder

`dn_build_ilist` wraps `build_interaction_list_device` and
`compact_m2l_lists` (`:4427-4437`). Its stage timers (`ilist_s1_*` …
`ilist_s5_*`, `dn_compact_m2l`, `src/Canopy_Profiling.hpp:128-169`) leave a
remainder that optimizations1's V1 suite (job `f3qLZq5fkxWT`) puts at 30–40 %
of the build on one rank (Current state). The untimed code is between the
stage scopes: the function head with the host walk summing list sizes
(`:2025-2077`, the walk at `:2070-2071`), stage-3 setup (`:2279-2305`, and on
the dense branch `:2763-2833`: the slot-table allocation and fill, the
`_s3_key_outside` reset), `_m2l_realized_keys = ops` (`:3128`), the start of
stage 4 (`:3157-3195`: the cap check, the missing-key scan), the per-tree
table allocation (`:3246-3248`), and the glue of stage 5 (`:3322-3360` and
between its scopes). T1 puts a timer on each untimed region so the stage
scopes partition `dn_build_ilist`, and T5 then cuts what the baseline shows.

### Ordering, commits and revert units

T1 first. T2, T3, T4 and T5 each depend only on T1 and may run in any order;
they edit disjoint functions of `src/Canopy_DownwardSweep.hpp` (T2 stage 4
and the cache members; T3 the two exchange functions, `setup()` and one call
in `execute()`; T4 the range guards and the dense-table sizing; T5 what T1
locates). V1 last. Commit subjects carry exactly one prefix: `[T1-instr]`,
`[E1]`, `[X1]`, `[W1]`, `[R1]` or `[docs]` (design doc, log, job scripts). A
rejected optimization is reverted by `git revert` of exactly its prefixed
commits, newest first.

### Conventions

| Convention | Why | Check |
|---|---|---|
| One prefix per commit (`[T1-instr]`, `[E1]`, `[X1]`, `[W1]`, `[R1]`, `[docs]`); docs and scripts only in `[docs]` commits | V1 reverts by prefix | `git log --oneline origin/develop..HEAD` |
| Timer keys are added only in T1, as `static constexpr const char* TIMER_<NAME>` in `src/Canopy_Profiling.hpp`, used only through the constant, each with a row in `ilist_phase_entries()` (`:360`); no later task adds, renames or rescopes a key, and a task that moves timed work keeps a scope around the work that replaces it | `opt_profile.py compare` reports a key missing from either run as `ERROR` | `git diff <T1's last [T1-instr] commit> -- src/Canopy_Profiling.hpp` empty after T1 |
| Results unchanged except under W1: E1's table is bitwise the clear-and-refill table; X1's exchanges carry the same bytes in the same order; R1 changes cost only. W1 changes which pairs take the fallback, so its fields differ in rounding only | Every optimization but W1 is a cost change | `LaplaceSolve.bitForBitArtifacts`; `DownwardSweepCaching.deviceOpTableAssemblyBitwise`; T2's and T4's replay field checks |
| Builds: one `make -j 32` naming exactly the task's targets from the Build budget table; never a bare `make` | Build time dominates; `CLAUDE.md`, Builds | the `make` lines in the task's log section |
| **A reviewing session does not recompile when the code is unchanged.** It runs `git diff <the task's last commit>..HEAD -- src tests examples CMakeLists.txt cmake`; if empty, it reuses the binaries and job outputs on the log's `**Commits:**`/`**Jobs:**` lines (the Gate's provenance block gives each binary's md5) and rebuilds nothing. It rebuilds the task's targets only when that diff is non-empty | The bottleneck is compiling; a re-run of an unchanged binary verifies nothing new | the review section's first lines record the diff command and its (empty) output |
| No build to learn whether a failure predates the task | Build time; the prior sweeps record the stems passing | the log section |
| Tests through the Gate script with anchored regexes: SERIAL np 1–6, then HIP np 1–4 | `CLAUDE.md`, Tests; flux refuses HIP np 5–6 | the script's provenance block |
| Kernels are `KOKKOS_LAMBDA` capturing local copies of members; no `this`, `[=]`, `[&]` or `KOKKOS_CLASS_LAMBDA` in a kernel; kernels live in public members (HIP forbids extended lambdas in private ones, `run_m2l_fused` comment) or `detail::` free functions | A captured `this` is a host pointer on the GPU | `git diff origin/develop...HEAD -- src \| grep -nE 'KOKKOS_CLASS_LAMBDA\|\[=\]\|\[&\]\|this->'` shows no kernel hit |
| Functions called in kernels are `KOKKOS_INLINE_FUNCTION`; kernel math uses `Kokkos::` functions | HIP refuses host functions in device code | the HIP build |
| Every new View names its memory space and carries a label; Views are allocated only on a dirty or growth path, never per solve or per depth | No allocation in hot paths | by reading; `grep -n 'View<' ` in the diff |
| Host reads of device output follow a fence or a `deep_copy`; every new timer scope ends with `execution_space().fence()` or a host copy | Timers do not fence (`src/Canopy_Profiling.hpp:545-547`) | by reading each scope's last statement |
| Shared writes are single-writer or atomic; T1's counters are a `parallel_reduce` over one struct, as `FallbackBreakdown` (`:1292`) is | No unsynchronized `+=` | by reading |
| Profiling-only code stays under `#ifdef CANOPY_ENABLE_PROFILING` and feeds nothing into the solve; new accessors return `-1` when unavailable, as the fallback-breakdown accessors do (`:1555-1590`) | Profiling builds must not change results | by reading |
| No `#ifdef KOKKOS_ENABLE_*`; no `MPI_COMM_WORLD` in `src/`; no new collective; every rank builds the same exchange lists from the same plan | One source per backend; collectives in the same order on every rank | `git diff origin/develop...HEAD -- src \| grep -nE 'KOKKOS_ENABLE_\|MPI_COMM_WORLD\|MPI_Allreduce\|MPI_Bcast'` empty |
| Fail loudly: `_evict_m2l_op_cache_to` throws `std::logic_error` if a kept key's column is not below `_m2l_op_cache_size`; `_sync_m2l_op_cache_device`'s out-of-step `std::logic_error` (`:1263-1272`) stays; a basis without `m2l_key_offset_max` fails to compile | A lenient path gives a plausible wrong field | by reading; the `FarFieldContract` build |
| Comments say what the code does now; units, ownership and memory space on new members; no "used to", "previously", "no longer"; math in markdown as `$...$`; no clang-format | `CLAUDE.md` | `git diff origin/develop...HEAD \| grep -niE 'previously\|used to\|no longer\|the old\|\\\\f\$'` empty |
| `README.md` edits only where an API or option text changes (T4: the `dense_key_classify` row's slot formula, `README.md:64`); Canopy `Optimizations.md` only by T5 and V1 | `CLAUDE.md` keeps README in sync; verdicts settle the lists | `git diff origin/develop...HEAD -- README.md Optimizations.md` |
| Nothing is written in the Beatnik repository (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`) and nothing is built, installed or run in a Beatnik spack environment; Beatnik files are read only. V1 writes the Beatnik changes into `tasks/handover_downward-sweep-opt2.md` | A session working in Beatnik owns its repository and applies the note | `git status --porcelain` and `git log -1 --format=%H` in the Beatnik repository are the same before and after the task |
| New code is warning-free: no warning in the build log naming a changed file other than the HIP `-Wpass-failed` occupancy notes | Project warning flags | `grep -n warning` on the build log |

### Deliberate deviations

- **E1 keeps the new tree's keys, not the most recently used ones.** The
  sweep has no access order across builds, and the next tree is most like
  the current one; keys the current tree does not use are the ones to drop.
- **E1 compacts the device copy with a gather into a fresh View** rather than
  in place: a parallel in-place column move has overlapping source and
  destination ranges. The transient second copy is one cache's worth of
  device memory, only on an overflow build.
- **X1 caches `std::map` lists, not device index arrays.**
  `coalesced_view_exchange` takes maps by `const&` and builds its device pack
  indices itself, so caching its input removes the per-solve host work
  without touching the exchange.
- **The per-depth collectives are not coalesced.** The only per-depth
  collective is the shared-cell Allreduce at depths up to
  `replication_depth`, and it must finish before that depth's L2L, which
  feeds the next depth's shared targets. Coalescing would mean computing the
  shared M2L deltas apart from the inherited locals, which changes every
  shared cell's rounding and breaks `LaplaceSolve.bitForBitArtifacts`; its
  gain is bounded by `m2l_allreduce`, 12–13 % of the O10 remainder at Beatnik
  np 4 (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling-progress-log.md`, `## O6`), most of it
  waiting on the slowest rank.
- **There is no "skip unoccupied depths" change.** `execute()`'s loop already
  stops at the deepest occupied depth: `_max_depth` comes from
  `UpwardSweep::max_depth()`, the deepest cell of the tree
  (`src/Canopy_UpwardSweep.hpp:346-349`), and every depth above it has cells.
  The per-depth cost at depths without a shared cell is the `_device_cells`
  mirror in the snapshot (opt-sweep-comm T2) and in the L2L exchange (X1).
- **W1's bound is a basis trait, not a sweep constant,** following
  `m2l_key_dd_max`: what a bound costs (the dense table's `D` factor) and
  whether it is safe are the basis's properties.

## Current state

- The clone exists on `opt/downward-sweep-opt2`. Its build directory and
  `$D` do not exist; T1 creates them.
- `opt-m2l-kernel` and `opt-sweep-comm` are NOT STARTED: their branches
  `origin/opt/m2l-kernel` and `origin/opt/sweep-comm` carry only a docs commit
  on top of `5c0363b`, and their line references predate `d6df8a2`.
- **Operator cache.** Overflow empties and refills it: `:3164-3165` and
  `:3184-3190`. `DownwardSweepCaching.deviceOpTableAssemblyBitwise`
  (`tests/tstDownwardSweep.hpp:1658-1786`) drives a first fill, a growth, a
  no-new-key rebuild, an explicit clear and a cap-overflow clear, and asserts
  at `:1777-1778` that the overflow rebuilds the whole set
  (`keys_built == before + cache_size`).
- **Exchange lists.** Rebuilt every solve (M2L) and every depth (L2L), as in
  X1 above. The confused narration at `:4233-4255` ("Wait — …",
  "Reconsidering: …") describes a contract the code then implements: the
  L2L plan's `cell_key` is the child's key, and the child's local is sent.
- **Range guard.** `M2L_KEY_OFFSET_MAX = 32` is a private sweep constant
  (`:677`), read at `:2476-2479`, `:2531-2546` (debug), `:2766-2767`, `:2901-2906` and
  in `slot_key` (`:2815-2826`). Tests hardcode 32 at
  `tests/tstDownwardSweep.hpp:2010` and `:3361`, and the expected-refusal
  messages at `:2549`, `:2798` and `tests/tstMultiSolve.hpp:268`, `:338`,
  `:2946`, `:2990` name it. The profiling build counts range-guard refusals
  (`_m2l_fallback_pairs_range_guard`, hash branch `:2720-2747`, dense branch
  `:3034-3057`) without splitting `|dd|` from offset. The `REPLAY` line
  (`maintain_replay.cpp:675-711`) prints `fb_range` and `fb_cap` only.
- **Untimed `dn_build_ilist`.** Per-call remainder (`dn_build_ilist` minus
  its top-level stage keys, slowest-rank values) from optimizations1's V1
  logs `$D_opt1/runs_0b6d8a3/`, median over calls: `lap_np01` warmB 43.0 of
  124.1 ms (34.6 %, 4.3 % of `drv_call_wall`); `ct_np01` warmB 41.6 of
  135.3 ms (30.7 %, 17.4 %); `rep_exact_np01` solve 14.1 of 35.5 ms (39.8 %,
  2.8 %); `rep_exact_np04` solve 7.8 of 22.0 ms. At 16 ranks the per-key
  slowest ranks differ and the subtraction goes negative, so only the one-rank
  figures are exact.
- Gate stems `DownwardSweep`, `MultiSolve` and `LaplaceSolve` passed SERIAL
  np 1–6 and HIP np 1–4 in optimizations1's sweep. Known issues
  (`Known_issues.md`): 16-rank launches exit `rc=139` after their done marker;
  HIP is not bit-reproducible run to run, so bitwise checks are SERIAL only;
  `SingleSolve` and `P2P` are excluded.

## Progress log

Session record: [`downward-sweep-opt2-progress-log.md`](downward-sweep-opt2-progress-log.md).
Read it before implementing a task, changing a signature, or reopening a
question this design treats as settled; its `**Affects:**` lines index which
entries change a later task's plan.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**Reviews do not recompile unchanged code.** A reviewing session first runs
`git diff <the task's last commit>..HEAD -- src tests examples CMakeLists.txt
cmake`. If it is empty, the review reuses the implementing session's binaries
and job outputs named on the log's `**Commits:**` and `**Jobs:**` lines and
builds nothing; it rebuilds the task's own targets only when that diff is
non-empty.

## Task sequence

Shared definitions:
- **Gate**: from the clone, `flux batch
  scripts/tuolumne/run_ctest_downward_sweep_opt2.flux <tag> '<StemA|StemB>'`.
  It runs `ctest --output-on-failure -R
  '^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$'`, then, with the HIP
  environment of `systems/tuolumne/claude.md` §4, the same at
  `_MPI_HIP_np_[1-4]$`; echoes HEAD, `git status --porcelain -- src tests`
  and each binary's timestamp and md5; copies each
  `Testing/Temporary/LastTest.log` to
  `build-tuolumne/ctest-dso2-<tag>-{serial,hip}.<jobid>.LastTest.log`. "Gate
  passes" means both `rc` are 0. It is modelled on
  `scripts/tuolumne/run_ctest_optimizations1.flux` with `CANOPY_SRC` set to
  the clone.
- **Replay pair**: `scripts/tuolumne/run_replay_pair_dso2.flux <tag>
  <binA> <binB> <np> <level> -- <extra replay flags>` (T1 writes it, from the
  `launch` function of `scripts/tuolumne/opt_profile/run_opt_profile.flux`).
  It runs `binA` on `DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`
  with the flags plus `--gradient-out-level <level> --gradient-out
  $OUT/A.grad`, then `binB` with the flags plus `--gradient-out-level <level>
  --gradient-ref $OUT/A.grad`, into
  `$OUT=$D/pair_<tag>.<jobid>/{A,B}.log`. One node, 30 min limit, `pdebug`;
  a `rep_exact_np01` replay is about 1 min of measured calls plus input
  reading.

### T1 — Instrument, run the baseline — **NOT STARTED**
**Depends on:** none
**Fill in:** `build-tuolumne/`; `src/Canopy_Profiling.hpp` (one constant
and one `ilist_phase_entries()` row per new scope); `src/Canopy_DownwardSweep.hpp`
(`build_interaction_list_device`'s untimed regions; the range-guard split in
both branches' fallback breakdown; a `RangeGuardBreakdown` struct and its
accessor `m2l_range_guard_breakdown()`); `examples/06_maintain_replay/maintain_replay.cpp`
(`print_report`, and its header comment); `tests/tstDownwardSweep.hpp`
(`denseKeyClassify` comparison of the split); `scripts/tuolumne/run_ctest_downward_sweep_opt2.flux`
and `scripts/tuolumne/run_replay_pair_dso2.flux` (new).
**Removes:** nothing
**Reference:** Approach, "R1" and "W1"; `tasks/optimizations1.md` T1 (the
same baseline procedure); the per-pair key arithmetic at `:2420-2472` (hash branch) and `:2847-2900` (dense branch).
**Do:**
1. In `$CLONE` (already on `opt/downward-sweep-opt2`), configure
   `build-tuolumne/` with `run_cmake_tuolumne.sh`.
2. **Untimed regions.** Give each region listed under R1 its own level-2
   scope (`CANOPY_SCOPED_TIMER_DETAILED`), names `ilist_<stage>_<what>` (for
   example `ilist_s0_head`, `ilist_s3_setup`, `ilist_s4_missing_scan`,
   `ilist_s4_table_alloc`, `ilist_s5_glue`), each ending with a fence or a
   host copy. Target: the top-level children of `dn_build_ilist` partition
   it. Scopes do not nest inside existing ones.
3. **Range-guard split** (profiling only). In both breakdown passes, for a
   pair counted as `range_guard`, recompute `dd` and
   $m = \max(|ii|,|jj|,|kk|)$ from the target entry's and the pair's source
   Morton keys with the classify pass's arithmetic (factor it into one
   `KOKKOS_INLINE_FUNCTION` both passes call; the classify keeps calling it
   too, so the two cannot drift). Count `dd` refusals (`|dd| >
   m2l_key_dd_max`), offset refusals (otherwise, `m > 32`) binned by $m$ into
   $(32, 64]$, $(64, 128]$, $(128, 256]$, $> 256$, and `other` (neither: a
   `max_d` outside `[0, _max_depth]`). `RangeGuardBreakdown` holds the seven
   counts, `-1` each when unavailable; `dd + off_64 + off_128 + off_256 +
   off_inf + other == m2l_n_fallback_pairs_range_guard()`.
4. **Replay report.** Append to the `REPLAY` line: `fb_rg_dd=`,
   `fb_rg_off=<a>/<b>/<c>/<d>` (the four bins), `fb_rg_other=`, each summed
   over ranks (`-1` if any rank reports `-1`); `ops_max=` (max over ranks of
   `m2l_n_unique_ops()`), `cache_max=` (max over ranks of
   `m2l_op_cache_size()`) and `keys_built=` (sum over ranks of
   `m2l_op_keys_built_count()`, cumulative). Update the header comment's
   line format.
5. **Test.** In the `denseKeyClassify` comparison
   (`tests/tstDownwardSweep.hpp:1852-1870`), `EXPECT_EQ` each field of the
   two paths' `m2l_range_guard_breakdown()`, and assert the sum identity on
   each path.
6. Write the two scripts (Shared definitions). Commit code `[T1-instr]`,
   scripts `[docs]`.
7. One `make -j 32` of T1's five targets. Gate tag `t1`, stem
   `DownwardSweep`.
8. `mkdir -p $D/baseline`; `$S/stage_opt_profile.sh build-tuolumne
   $D/baseline/stage`; `flux batch $S/run_opt_profile.flux $D/baseline/stage
   $D/baseline/runs`, no extra arguments; wait (13–18 min). Then `cp
   $D/baseline/stage/COMMIT $D/baseline/COMMIT`, job ID into
   `$D/baseline/JOBID`, `python3 $S/opt_profile.py summary $D/baseline/runs
   --csv $D/baseline/summary.csv`.
9. Record in the log: (a) the remainder after T1 per config and state, as in
   Current state, and each new scope's median at `lap_np01`, `ct_np01` warmB
   and `rep_exact_np01` solve; (b) per `rep_exact_np01` level, `fb_range`
   and the split, and $R$, $R_{off}(64)$, $R_{off}(128)$ as W1 defines them;
   (c) per level `ops_max`, `cache_max` and the `keys_built` increment;
   (d) the baseline medians of the three suite metrics.
**Exit criterion:** the Gate (`t1`, `DownwardSweep`) passes, and its log
shows the split's sum identity holding on both paths of both
`denseKeyClassify` cases with a non-zero `range_guard`; `$D/baseline/runs/`
has twelve `<config>.log` and the job log ends `### suite status=0` with
provenance commit equal to `$D/baseline/COMMIT` and `stage/DIRTY` empty;
on `lap_np01`, `ct_np01` (warmB) and `rep_exact_np01` (solve), the per-call
median of `dn_build_ilist` minus its top-level children is under 2 % of
`dn_build_ilist` (it is 30–40 % without T1's scopes, which is the failing
direction); and every `REPLAY` line of `rep_exact_np01` has
`fb_rg_dd + fb_rg_off(sum) + fb_rg_other == fb_range`.

### T2 — E1: keep the new tree's cached operators on overflow — **NOT STARTED**
**Depends on:** T1
**Fill in:** `src/Canopy_DownwardSweep.hpp` (new private
`_evict_m2l_op_cache_to`, its device gather in a public member or a
`detail::` free function, stage 4's two overflow sites `:3164-3165` and
`:3184-3190`, the cache comment at `:840-847`); `tests/tstDownwardSweep.hpp`
(`deviceOpTableAssemblyBitwise`, its header comment, and a new
`DownwardSweepCaching.overflowKeepsUsedColumns`).
**Removes:** the two overflow `clear_m2l_op_cache()` calls in stage 4; the
"ON OVERFLOW THE CACHE IS EMPTIED AND REFILLED FROM THIS TREE'S KEYS"
paragraph at `:840-847` (rewritten to state E1); the assertion at
`tests/tstDownwardSweep.hpp:1777-1778` and the words "the cap-overflow clear"
in that test's header comment (`:1663`).
**Reference:** Approach, "E1"; `_grow_m2l_op_cache` and
`_sync_m2l_op_cache_device` (`:1199-1290`) for the host/device copy pattern.
**Do:**
1. Implement E1 as Approach states. Commit `[E1]`.
2. `deviceOpTableAssemblyBitwise`: in the cap-under-cache step the tree's
   admitted keys are all cached, so assert
   `m2l_op_keys_built_count() == built_before_overflow` (nothing built) and
   the cache size equals `m2l_n_unique_ops()`; the bitwise table comparison
   stays.
3. New test `overflowKeepsUsedColumns`, on `TwoScaleFixture` with
   `LaplaceKernel` (`tests/tstDownwardSweep.hpp:2526`, `rebuild_with` at
   `:2616`; Laplace's cache survives a width change, `:551-563`): solve tree
   A; set the count cap to A's `m2l_n_unique_ops()`; rebuild with a builder
   of larger padding (tree B) and solve. Assert, per rank: B's realized keys
   intersect A's (precondition, computed from `m2l_realized_keys()` of each
   build; if empty the fixture tests nothing and the test fails saying so);
   the keys-built increment equals the number of B's keys not in A, and is
   below B's `m2l_n_unique_ops()` (the clear-and-refill gives exactly
   `m2l_n_unique_ops()`, which is the failing direction); and B's table is
   bitwise equal, column by key, to that of a fresh sweep built on B
   (`countOpTableMismatches`, `:1674-1708`).
4. One `make -j 32` of T2's three targets. Gate tag `t2`, stem
   `DownwardSweep`.
5. Replay pair, tag `e1`: `binA = $D/baseline/stage/bin/maintain_replay`,
   `binB` the T2 build, np 1, the last level, flags `--label e1
   --m2l-op-count-cap C`, with $C$ = ⌈1.05 × the largest per-level
   `ops_max`⌉ from T1's log. If T1's final `cache_max` at the default cap is
   at most $C$, the replay never overflows at any cap that fits every tree:
   skip the pair, record that, and rest E1's verdict on the unit test alone.
**Exit criterion:** the Gate (`t2`, `DownwardSweep`) passes, including
`overflowKeepsUsedColumns` and the changed `deviceOpTableAssemblyBitwise`;
and, unless step 5 recorded the skip, the pair's B log shows a final
`keys_built` below A's, `ilist_s4_op_table_build` summed over solve calls
below A's, identical `m2l_pairs`, `m2l_fallback`, `fb_range` and `fb_cap` on
every `REPLAY` line, and `REPLAY_FIELD … rel=0` (bitwise equal gradient).

### T3 — X1: exchange lists built once per setup — **NOT STARTED**
**Depends on:** T1
**Fill in:** `src/Canopy_DownwardSweep.hpp`: `setup()` (one line), new
private `_build_exchange_lists` and its members `_exchange_lists_dirty`,
`_exchange_lists_plan`, `_m2l_exch_sends`, `_m2l_exch_recvs`,
`_l2l_exch_sends_at_depth`, `_l2l_exch_recvs_at_depth` (declared beside
`_exch_bufs`, `:620-621`); `execute()` (one call before
`exchange_multipoles_for_m2l`, `:4440`); `exchange_multipoles_for_m2l`
(`:3782-3844`); `exchange_locals_after_l2l_at_depth` (`:4227-4321`).
**Removes:** the per-solve map building in `exchange_multipoles_for_m2l`
(`:3800-3837`) and the per-depth `h_dc` mirror and map building in
`exchange_locals_after_l2l_at_depth` (`:4258-4316`), with their two
`sort_and_flatten` lambdas (one copy moves into `_build_exchange_lists`);
the narration at `:4233-4255`, replaced by a two-line statement of the
contract (the L2L plan's `cell_key` is the child's key; the child's local is
sent to the child's owner and accumulated there).
**Reference:** Approach, "X1"; `tasks/opt-sweep-comm.md` "How O1 works" (the
same dirty-flag-plus-plan-pointer pattern, which that design uses for the
shared-cell lists).
**Do:**
1. Implement X1. Members carry a comment stating they are host-side, keyed by
   peer rank, and valid for `_exchange_lists_plan` until the next `setup()`.
   Commit `[X1]`.
2. One `make -j 32` of T3's six targets. Gate tag `t3`, stems
   `DownwardSweep|LaplaceSolve|MultiSolve`.
**Exit criterion:** the Gate passes, including `LaplaceSolve.bitForBitArtifacts`
(SERIAL np 1–2, committed hashes: a reordered pack or a stale list changes
them) and `MultiSolve` at np 2–6, whose migrate and rebalance steps rebuild
the plan between solves (a list not rebuilt on `setup()` fails there); and,
by reading, neither exchange function contains `create_mirror`,
`std::map<` construction or `_key_to_cell_idx`.

### T4 — W1: widen the offset bound for `CartesianTaylorBasis` — **NOT STARTED**
**Depends on:** T1
**Fill in:** `src/Canopy_LaplaceKernel.hpp` (`m2l_key_offset_max = 32`
beside `m2l_key_dd_max`, `:689-702`); `src/Canopy_CartesianTaylorBasis.hpp`
(`m2l_key_offset_max = W` beside `:460-470`, with its reason);
`tests/CanopyTest_MonopoleBasis.hpp` (`= 32` beside `:142`);
`src/Canopy_DownwardSweep.hpp` (every read of `M2L_KEY_OFFSET_MAX`, Current
state lists them; the range-guard comment `:670-677`);
`tests/tstDownwardSweep.hpp` (`:2009-2011`, `:3360-3363` read the trait;
the messages at `:2549`, `:2798`); `README.md:64` (the slot formula with
$(2 \cdot$ `m2l_key_offset_max` $+ 1)^3$ and the two basis figures).
**Removes:** the sweep constant `M2L_KEY_OFFSET_MAX` (`:677`) and every use;
the literal `32` standing for it in `tests/tstDownwardSweep.hpp:2010`,
`:3361`; the `65^3` in `README.md:64`.
**Reference:** Approach, "W1"; T1's log section, item (b).
**Additional information needed:** $W$, from T1's $R$, $R_{off}(64)$,
$R_{off}(128)$ by the decision rule. If neither qualifies, mark T4 **NOT
TAKEN**, record the numbers and stop; V1's hand-over note then points the
Beatnik range-guard entry at opt-m2l-kernel's O-FB.
**Do:**
1. Apply the decision rule; record $W$ and the numbers.
2. Add the trait to all three bases; make the sweep read it. Check every test
   that asserts a non-zero range-guard population on a
   `CartesianTaylorBasis` fixture (`tests/tstDownwardSweep.hpp:2790-2800` and
   any other `EXPECT_GT` on `m2l_n_fallback_pairs_range_guard()` with that
   basis): if the wider bound empties it, the fixture's geometry no longer
   reaches the bound, so raise its `mac_theta` or depth until it does again,
   and say so in the test's comment; do not delete the assertion. Commit
   `[W1]`.
3. One `make -j 32` of T4's seven targets. Gate tag `t4`, stems
   `DownwardSweep|CartesianTaylorSolve|FarFieldContract`.
4. Replay pair, tag `w1`: `binA = $D/baseline/stage/bin/maintain_replay`,
   `binB` the T4 build, np 1, the last level, flags `--label w1`.
**Exit criterion:** the Gate passes (`denseKeyClassifyCartesianTaylor`
proves the dense and hash paths agree at the new bound;
`CartesianTaylorSolve` holds its accuracy bounds); and in the pair, every
B `REPLAY` line has `fb_range` at most half of A's on the same level and
`fb_cap=0`, B's largest `ops_max` is below `m2l_op_count_cap` (262144), and
`REPLAY_FIELD` rel is at most `1e-10` (fallback and table differ in rounding
only; a larger value is a wrong operator column).

### T5 — R1: cut the untimed `dn_build_ilist` remainder — **NOT STARTED**
**Depends on:** T1
**Fill in:** the regions T1's scopes show to be largest; defined by T1.
**Removes:** what the chosen change supersedes, named when T5 is refined; a
Canopy `Optimizations.md` entry T5 implements (candidates: "Drop the host sum
of list sizes in stage 1", if `ilist_s0_head` carries the cost).
**Reference:** Approach, "R1"; T1's log section, item (a).
**Additional information needed:** which new scopes hold the time at
`lap_np01` and `ct_np01` warmB and `rep_exact_np01` solve. T5 is refined in
this document (through `design-doc-writer`) from those numbers before it is
implemented: one change per scope worth taking, each with its own **Do**. If
no scope exceeds 1 % of `drv_call_wall` on any one-rank config, T5 is **NOT
TAKEN**. T1's scopes stay in either case: keys are never removed.
**Exit criterion (as refined):** the Gate (tag `t5`,
`DownwardSweep|LaplaceSolve`) passes, `DownwardSweepCaching.csrMatchesPlan`
and `LaplaceSolve.bitForBitArtifacts` included (both fail on a changed list).

### V1 — Run the suite, judge X1, W1, R1, settle the lists — **NOT STARTED**
**Depends on:** T2, T3, T4, T5 (each **DONE** or **NOT TAKEN**)
**Fill in:** `git revert` of rejected optimizations; Canopy `Optimizations.md`;
`tasks/handover_downward-sweep-opt2.md` (new).
**Removes:** per verdict: each REJECT's prefixed commits (by `git revert`).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule"; read only: `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`, Far-field section.
**Do:**
1. `git status --porcelain -- src examples` empty. One `make -j 32
   scaling_breakdown scaling_breakdown_ct maintain_replay`.
2. `SHA=$(git rev-parse --short HEAD)`; stage to `$D/stage_$SHA`; `flux batch
   $S/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA`, no extra arguments;
   wait. A launch without its done marker is a defect to fix and rerun.
3. `python3 $S/opt_profile.py compare $D/baseline/runs $D/runs_$SHA --csv
   $D/compare_$SHA.csv` with exactly the metrics of the Problem table for
   the optimizations that are DONE.
4. X1 within 5 points of 0 %: a second suite run, and the verdict uses both.
5. List every `drv_call_wall` row at or below −5 % and attribute each; one in
   code a kept optimization changed rejects it.
6. Verdicts: E1 from T2's pair (KEEP if `keys_built` and
   `ilist_s4_op_table_build` both fell, or, with the pair skipped, if the
   unit test passed and no `drv_call_wall` row is attributable to it); X1,
   W1, R1 from `compare`. Revert each REJECT, one revert commit per commit,
   newest first. After a revert, rebuild only the reverted task's stems and
   run the Gate with tag `v1` on them.
7. Settle Canopy `Optimizations.md` per the verdicts. Record the compare
   output, the second run if any, and the `ct_*` `dn_build_ilist` change
   beside R1's metric.
8. Write `tasks/handover_downward-sweep-opt2.md`, a note a session working in
   Beatnik applies without reading this design. Its sections, in order:
   - **Header:** that the note lists Beatnik edits following from Canopy's
     downward-sweep-opt2 verdicts, to be applied in Beatnik; the Canopy
     branch `opt/downward-sweep-opt2` and the full SHAs of its kept commits
     (and revert commits, if any); and that Beatnik picks the code change up
     at its next Canopy pull and `spack install` once that branch is on
     Canopy `develop`.
   - **One section per Beatnik edit**, each naming the target file
     (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`, Far-field section) and entry by its bold first
     line, the exact edit (the text to delete quoted, or the full replacement
     or added text), and the evidence (verdict, metric, base and new values,
     improvement, job IDs, Canopy commits). The edits, per verdict:
     - E1 KEEP: delete the clause "or *[Canopy-side]* eviction in place of a
       full clear" of the "Raise `FmmParams::m2l_op_count_cap`'s default"
       entry (no section if that entry is gone).
     - X1 KEEP: rewrite the "Downward-sweep communication and the per-depth
       loop at np > 1" entry to what remains: the shared-cell snapshot and
       Allreduce host copies, owned by Canopy's `tasks/opt-sweep-comm.md` T2;
       delete it instead if that task has landed on Canopy `develop`.
     - W1 KEEP: rewrite the "range-guard M2L fallback" entry to the `|dd|`
       refusals and the remaining offset refusals with their measured counts,
       W1's `ops_max` (R2), and a pointer to Canopy's opt-m2l-kernel O-FB; W1
       NOT TAKEN or REJECT: add one sentence to that entry with the
       measurement and the same pointer.
     - R1 KEEP: delete the "Untimed `dn_build_ilist` remainder" entry.
     - E1, X1, R1 REJECT: add to the entry it targets one sentence with the
       measured improvement and job ID.
   - **Reconciliation:** that `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling.md` O3 and O10 are
     covered by these verdicts, so that design can be reconciled.
9. Commit Canopy changes, the hand-over note included, `[docs]` in the clone.
**Exit criterion:** `compare` ran against `$D/baseline/runs` with exactly the
DONE optimizations' metrics and no `ERROR`; each of E1, X1, W1, R1 has KEEP,
REJECT or NOT TAKEN with its number in the log; `git log`, Canopy
`Optimizations.md` and `tasks/handover_downward-sweep-opt2.md` agree with the
verdicts (kept: commits present, the note's edit deletes or rewrites the
entry; rejected: revert commits present, the note's edit adds the measured
sentence and job ID), and every verdict that step 8 maps to a Beatnik edit
has its own section in the note naming its entry; no kept optimization has an attributable
`drv_call_wall` regression of 5 % or more; Gate `v1` passes if step 6
reverted anything; the Beatnik repository is unchanged (Conventions).

## Known risks

**R1 — T1's scopes do not close the remainder.** Presents as T1's 2 %
criterion failing. A region was missed, or a scope does not fence and its
device work lands in the next key. Distinguish by reading the per-call
`CANOPY_TIMER` lines on `lap_np01`: a missed region leaves the remainder
constant across calls; a missing fence moves time between adjacent keys from
call to call.

**R2 — W1 moves pairs from the range guard to the count cap.** Presents as
`fb_cap > 0` in T4's pair. At the replay's cap (262144) that means the wider
key set is very large: record `ops_max` and stop T4 as NOT TAKEN rather than
raising the cap. At Beatnik's default cap 32768 the sibling Beatnik design
decides the cap; V1's hand-over note states W1's `ops_max` for the Beatnik
range-guard entry so that design can size it.

**R3 — W1's larger dense table costs more than the refusals it removes.**
Presents as `rep_exact_*` `dn_build_ilist` or `ct_*` warmB `dn_build_ilist`
rising enough to breach a `drv_call_wall` row. On host backends the table
reset is a host memset of up to 747 MB at $W = 128$; the suite runs HIP only,
so V1 states the SERIAL cost as unmeasured. A breach rejects W1; it is not
tuned around.

**R4 — A wrong operator column under W1 looks like a tolerance failure.**
Presents as `CartesianTaylorSolve` failing an accuracy bound, or
`REPLAY_FIELD` rel above `1e-10`. The fallback and the table evaluate the
same operator, so a rel above rounding is a defect (a key decoded with the
old bound in `slot_key`, or a debug path still at 32), never a reason to
loosen a tolerance. `denseKeyClassifyCartesianTaylor` disagreeing between the
paths localizes it to the dense branch.

**R5 — E1's compaction scrambles a column.** Presents as
`deviceOpTableAssemblyBitwise` or `overflowKeepsUsedColumns` reporting
mismatches, or a non-zero `REPLAY_FIELD` rel in T2's pair. A host-only
mismatch points at the in-place move order (descending order would overwrite
unread columns); a device-only one at the gather or a stale
`_m2l_op_cache_device_size`.

**R6 — X1's lists go stale across a topology change without `setup()`.**
Presents as `MultiSolve` hanging (unmatched sends and receives) or failing a
position bound at np ≥ 2. Every plan rebuild in `Solver` is followed by
`downward.setup()`; a test that rebuilds the plan and calls `execute()`
directly without `setup()` would break, and the plan-pointer check catches
only a different plan object, not a rebuilt one. If a hang appears, check
first whether the failing path calls `setup()` after `CommunicationPlan::build`.

**R7 — Communication noise decides X1.** `m2l_comm` and `l2l_comm` vary up
to 15 % between runs at 16 ranks. The second-run rule applies; do not judge
X1 from one run inside 5 points.
