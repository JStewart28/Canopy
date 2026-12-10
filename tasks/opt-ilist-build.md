# Interaction-list build: device-side pair classification and the M2L operator cache

**Status:** COMPLETE

## Problem

`DownwardSweep::build_interaction_list_device`
(`src/Canopy_DownwardSweep.hpp:1662-3034`) turns the communication plan's
per-target M2L source lists into the device CSRs, the per-tree operator table
and the fallback tables that the M2L kernels read. It runs on every solve that
follows a tree change: every cold solve and every solve after `auto_maintain`.
Its stage 3, the pair classification (timer `ilist_s3_classify_pairs`), runs
on host threads and is the largest single cost of such a solve. In the
Tuolumne scaling runs at 500k particles on one rank (HIP), `dn_build_ilist`
is 3.3–3.8 s, of which stage 3 is 2.3–2.6 s, stage 1 0.4 s and stage 5's CSR
build 0.27 s, against tens of ms for the GPU kernels of the same solve
(`/p/lustre5/stewartj/Canopy/scaling_shared_np01/`,
`scaling_ct_shared_np01/`, `driver.*.log`, rep 1). On the deforming-sheet
replay (np 1, 8.0 M M2L pairs) stage 3 is 252 ms, and inside it the sharded
classify (`ilist_s3_classify_shard`) is 229 ms, the merge 12 ms (of which the
profiling-only demanded-key set is 9.6 ms) and the remap 11 ms
(`build-tuolumne/maintain_replay/replay_t6_L1_dense_np01.f3po4pck1zF1.log`).

This design delivers three optimizations, each measured against the fixed
optimization-profiling baseline and kept only if its target metric improves
by at least 5 %:

- **A — the demanded-key count from the dense merge.** In a profiling build
  the dense path builds a `std::unordered_set` of every distinct key only to
  report its size (`:2432-2453`). The merge's first-occurrence list already
  holds each distinct key once, so the count is that list's length, capped.
- **B — stage 3 on the device.** The dense-key classify, its distinct-key
  compaction and the remap run in the sweep's `execution_space` against a
  dense slot table in `memory_space`; stages 1–2 produce flat arrays instead
  of a vector of per-target vectors, and stage 5 reads per-target data instead
  of four per-pair host arrays.
- **C — the operator cache keyed on the physical operator scale.** For a
  level-keyed basis the cache is keyed on the half-width the column was built
  at, `unit_w[max_d]`, instead of the level, and a root-width change evicts
  only the columns whose width is not on the new tree's width ladder.
  This keeps the cache across an octave crossing of a quantized root width and
  across any return to a width an earlier build used.

**Out of scope.** Incremental update of the pair lists across a `rebalance`:
`CommunicationPlan::build` regenerates `M2LPlan::interaction_lists` from
scratch on every rebuild (`src/Canopy_CommunicationPlan.hpp:746-749`,
`:1373-1375`), and an incremental classify would need an incremental plan
first; the plan build belongs to the opt-exact-maintain design. Moving stage 5
(the CSR gather) to the device. The hash-map classify (`dense_key_classify`
off) stays on host and unchanged; it is the reference the dense path is tested
against. Tolerating a non-power-of-two root-width change for a level-keyed
basis is impossible: such an operator is a different operator.

## Approach

### Measurement and acceptance

Every optimization is judged by the optimization-profiling suite
(`scripts/tuolumne/opt_profile/README.md`, `run_opt_profile.flux`,
`opt_profile.py`, `stage_opt_profile.sh`). The baseline is
`/p/lustre5/stewartj/Canopy/opt_baseline/` (commit `5c0363b`, runs in
`runs/`, one `<config>.log` per launch). Do not write under it. The suite's
configs are `lap_np01 lap_np04 lap_np16 lap_w16 ct_np01 ct_np04 ct_np16
ct_w16` (scaling drivers; states `setup cold warmA warmB maintain tsolve`) and
`rep_exact_np01 rep_exact_np04 rep_adm_np01 rep_adm_np04` (replay; states
`solve maintain`). A metric is `CONFIGS:STATE:KEY[+KEY...]`, summed over the
matching configs of each key's median of the slowest rank's time.

| Opt | Target metric | Why this one |
|---|---|---|
| A | `lap_*,ct_*:warmB:ilist_s3_instrumentation` | The timer encloses exactly the profiling-only count; A keeps the scope around the count read so the key stays defined. B and C do not touch it. |
| B | `lap_*,ct_*:warmB:dn_build_ilist` | B moves cost between stages 1, 3 and 5 and adds transfers; only the whole build measures it honestly. warmB is the steady-state rebuild after maintenance; cold additionally pays first-build allocations. |
| C | `ct_*:warmB:ilist_s4_op_table_build` | The operator builds a level-keyed basis pays per rebuild. |

The globs must not match a `rep_*` config: those have no `warmB` state and
`opt_profile.py` reports a missing key as `ERROR`.

**Predicted outcome of C on this suite: no improvement.** The `ct_*` configs
run with `quantize_root_half_width` off, so the root width drifts by a
non-power-of-two factor at every rebuild and C evicts every column, exactly as
today (`scaling_ct_shared_np01`: `op_cache_size_max=0` after every maintain,
`op_keys_built_max=6356` at every rebuilding solve). The quantized runs
(`scaling_ctq_*`, and `maintain_replay`, whose `--quantize-root` defaults to
1) cross no octave: their rebuilds already build about 0 keys. C is
implemented and measured all the same; the acceptance rule then decides, and a
REJECT reverts it and records the measured figure in README.

**Confounding.** One suite run measures all three together. A's saving is
inside B's metric (stage 3 contains the merge, which contains the
instrumentation timer); C's is inside B's metric for `ct_*`. A's saving is at
most the baseline's `ilist_s3_instrumentation`, and C's at most
`ilist_s4_op_table_build`; T6 subtracts both from B's improvement before
judging B when B lands within 5 points of the threshold.

**Acceptance rule** (from the suite README): an optimization is kept only if
its metric improves by at least 5 %. A rejected one is reverted with
`git revert` of its own commits, and its README "Future Optimizations" entry
stays with one sentence giving the measured improvement and the job ID. A kept
one's entry is deleted. No kept optimization may worsen `drv_call_wall` of any
config and state by 5 % or more unless the regression is outside the code it
changed, which the log explains.

### A: the count from the merge list

In the dense branch the merge already holds `first_seen`, the distinct keys
each once in first-occurrence order (`:2416-2430`). With
`n = first_seen.size()`, the demanded count is `min( n, M2L_DEMAND_COUNT_CAP )`
and `_m2l_demand_saturated` is `n > M2L_DEMAND_COUNT_CAP`, the same values the set produces (`:2440-2451`: inserts stop at the cap and
any later key sets the flag). The hash-map branch keeps its set: its merge
meets a key once per thread (`:2091-2118`).

### B: stage 3 in `execution_space`

The pair order is fixed by stages 1–2: targets sorted by (depth,
`target_idx`), each target's sources in plan order (`:1774-1780`). The
operator columns are admitted in **first-occurrence pair order** and the
column cap is applied in that order (`:2563-2580`); the op_idx
of every pair, which keys get a column under a cap, and so the LaplaceSolve
bit-for-bit hashes all depend on it. B preserves it exactly:

1. **Flat arrays (T3).** Stage 1 collects one record per kept target
   (depth, `target_idx`, `target_key`, shared flag, pointer to its plan
   source list); stage 2 sorts those records; a prefix sum over source counts
   gives `entry_pair_offset`; a parallel host loop then writes the per-pair
   arrays `pair_source` (cell index) and `pair_source_key` (`MortonKey`). The
   per-target arrays are `entry_target_idx`, `entry_depth`,
   `entry_target_key`, `entry_shared`, `entry_pair_offset`. Every per-target
   or per-pair array that a device kernel reads is a host mirror of a
   persistent `memory_space` View (on a host backend the mirror is the View).
   The per-pair host arrays `pair_target`, `pair_target_depth` and
   `pair_target_is_shared` (`:1777-1780`) are removed; stage 5 and the
   fallback table read the per-target arrays and walk each target's pair
   range.
2. **Device classify (T4).** A `TeamPolicy` over targets, `TeamThreadRange`
   over the target's pairs, computes the same integer key as the hash-map
   branch (`:2018-2050`), applies the same range guards, calls
   `KernelType::canonicalize_key`, computes the same slot (`:2494-2499`) and
   lowers the slot's entry in a
   persistent `memory_space` table to the pair index with
   `Kokkos::atomic_min`, after a plain load shows the pair is earlier. It
   writes `pair_slot(p)` (slot, or $-1$ for a range-guard refusal). A key
   outside the table sets a device flag; the host throws the existing
   `std::logic_error` (`:2513-2517`) after the kernel.
3. **Compaction in first-occurrence order.** A `parallel_scan` over pairs
   selects the pairs $p$ with `pair_slot(p) >= 0` and
   `table(pair_slot(p)) == p`; the scan writes their slots in increasing $p$,
   which is first-occurrence order with no sort. Only this list
   ($n_{\text{distinct}}$ ints, about $10^4$) is copied to host, where `ops`
   is built with `slot_key` and A's count is read off its length.
4. **Remap.** On device, `table(distinct(i)) = i < effective_op_cap ? i : -1`;
   then `pair_op_idx(p) = pair_slot(p) >= 0 ? table(pair_slot(p)) : -1`; then
   every claimed slot returns to the empty sentinel. Under
   `CANOPY_ENABLE_PROFILING` the per-reason fallback counts (`:2602-2635`) are
   one scalar reduction over targets per reason after the remap kernel,
   using `entry_depth`. `pair_op_idx` is
   copied to host for stage 5.

Per build B transfers host→device 8 B/pair (source keys) plus about 20 B per
target, and device→host 4 B/pair plus 4 B per distinct key. Stage 5 already
uploads 8 B/pair of CSR (`ilist_s5_device_upload`, 46 ms at the 500k np 1
point), which bounds what these transfers cost.

The hash-map branch keeps running on `Kokkos::DefaultHostExecutionSpace`
threads and reads the flat arrays of step 1. `set_dense_key_classify( true )`
now selects the `execution_space` path; on a host backend that is the host
execution space of the sweep (`Kokkos::Serial` in the SERIAL test builds).

### C: the cache keyed on the physical scale

`CartesianTaylorBasis::build_m2l_operators` reads a key's level only as
`unit_w[max_d]` (`src/Canopy_CartesianTaylorBasis.hpp:1215-1235`), and
`unit_w[d] = w_root / 2^d` is exact in binary floating point
(`src/Canopy_DownwardSweep.hpp:2898-2911`).
So the column for key $(d, 0, i, j, k)$ at root half-width $W$ is bitwise the
column for $(d', 0, i, j, k)$ at root $W'$ whenever
$W / 2^d = W' / 2^{d'}$. C makes the cache key
`M2LCacheKey{ unit_w_bits, dd, ii, jj, kk }`, where `unit_w_bits` is the bit
pattern of `unit_w[max_d]` for a `key_needs_level` basis and 0 otherwise. The
per-tree table and `ops` keep the tree's `M2LKey`; only the cache index
changes.

`set_root_half_width( w )` for a `key_needs_level` basis evicts, instead of
clearing, the cached columns whose width is not $w \cdot 2^{-n}$ for an
integer $n \ge 0$: exactly, a column survives iff its width's `std::frexp`
mantissa equals $w$'s and the width is at most $w$. A drift by a
non-power-of-two factor evicts every column (identical to `clear_m2l_op_cache`
today, including `m2l_op_keys_built_count()`); an octave crossing up keeps
every column; an octave crossing down drops only the old root-level ones. The
list is still marked dirty on any width change, since the table must be
reassembled.

### Ordering, commits and revert units

T1 (investigation) → T2 (A) → T3, T4 (B) → T5 (C) → T6j, T6. Code commits
carry the prefix `ilist-build A:`, `ilist-build B:` or `ilist-build C:` and
contain only that optimization's code, tests and README rows; updates to this
document and to the progress log go in separate commits prefixed
`ilist-build docs:`. So a rejected optimization is reverted by reverting
exactly its prefixed commits. B's two tasks revert together. C touches only
stage 4, the cache members and `set_root_half_width`, so it reverts
independently of B. B builds on A; if A alone were rejected, it is undone by
hand (see **R7**).

### Sibling designs whose files overlap

These designs run concurrently in other clones; expect merge conflicts here:

- **opt-m2l-kernel** — `src/Canopy_DownwardSweep.hpp` M2L fused/fallback
  kernels and `execute()`; reads the CSR and fallback tables this design
  produces (their format does not change).
- **opt-sweep-comm** — `src/Canopy_DownwardSweep.hpp` shared-locals snapshot
  and Allreduce; `src/Canopy_Profiling.hpp` (a new timer).
- **opt-admissible-maintain** — empty live cells in the M2L/P2P kernels; any
  filtering of empty sources out of the M2L CSR edits stage 5, which T3
  rewrites.
- **opt-basis-math** — `src/Canopy_CartesianTaylorBasis.hpp` and
  `src/Canopy_LaplaceKernel.hpp`; T4 annotates `canonicalize_key` in both and
  T5 edits `build_m2l_operators` contract comments.
- **opt-exact-maintain** — `src/Canopy_CommunicationPlan.hpp`, producer of
  `M2LPlan::interaction_lists`, which stage 1 consumes.
- **opt-solve-modes** — per-cell MAC radius in `CommunicationPlan`
  (changes the pair set, not its type) and L2P in `DownwardSweep`.

### Conventions

| Convention | Why | Check |
|---|---|---|
| The interaction list is bitwise the hash-map path's: same CSR targets/offsets/sources, same canonical key per pair, same fallback slices, op table equal column for column. | The op_idx order is load-bearing (cap admission, committed hashes). | `DownwardSweepCaching.denseKeyClassify{Laplace,CartesianTaylor}` and `LaplaceSolve.bitForBitArtifacts` pass, SERIAL and HIP. |
| Each optimization lives in its own commits with its prefix; docs/log in `ilist-build docs:` commits. | Rejection is a `git revert` of exactly those commits. | `git log --oneline` shows no commit mixing two prefixes or code with `tasks/`. |
| Suite timer keys keep their names: `dn_build_ilist`, every `ilist_s*` key. A keeps a `TIMER_ILIST_S3_INSTRUMENTATION` scope around the count read; B keeps `ilist_s3_classify_shard`, `ilist_s3_merge`, `ilist_s3_instrumentation` (nested in merge), `ilist_s3_remap` for its classify, compaction, count and remap parts. | `opt_profile.py compare` reports a key absent from either run as `ERROR`. | `git diff 5c0363b -- src/Canopy_Profiling.hpp` shows no renamed or removed key. |
| No backend `#ifdef` in sweep code. | One source for every backend. | `git diff` greps clean for `KOKKOS_ENABLE_(HIP\|CUDA\|SYCL)`. |
| Device kernels are `KOKKOS_LAMBDA` capturing locals only: members (`_max_depth`, views) and class constants (`M2L_KEY_OFFSET_MAX`, `M2L_KEY_DD_MAX`) are copied to local `const` variables first; no `this` capture. | A captured `this` is a host pointer on the GPU. | By reading every new `parallel_for`/`parallel_scan`; HIP tests pass. |
| Every function a kernel calls is `KOKKOS_INLINE_FUNCTION`: `decode_morton`, `key_depth`, and every basis's `canonicalize_key` (`CartesianTaylorBasis`, `LaplaceKernel`, `tests/CanopyTest_MonopoleBasis.hpp`, `LevelBlindBasis` in `tests/tstFarFieldContract.hpp`). The comments that say "Host-only, not KOKKOS_INLINE_FUNCTION" are rewritten. | HIP refuses a host function in device code; the comments state the contract. | HIP build of the five test stems; `grep -n "Host-only" src/Canopy_*Basis.hpp src/Canopy_LaplaceKernel.hpp tests/CanopyTest_MonopoleBasis.hpp` finds no stale claim about `canonicalize_key`. |
| Memory spaces: the slot table, `pair_slot`, `pair_source_key`, the per-target arrays, `pair_op_idx` and the distinct list live in `memory_space`; their host sides are `create_mirror_view` mirrors. Per build exactly these copies happen: per-target arrays and `pair_source_key` up, the distinct list and `pair_op_idx` down. | Transfers are a design decision. | Count the `deep_copy` calls in stage 3 by reading. |
| Scratch Views are members, labelled `"ilist_s3_<name>"`, grown only when a build needs more (capacity doubling), never reallocated per build otherwise. | No allocation in the per-rebuild path. | `grep -n '"ilist_s3_' src/Canopy_DownwardSweep.hpp`; no `View<...>(` construction inside stage 3 outside a capacity check. |
| Fence before a host read of device output and before a stage-3 timer scope closes (`execution_space().fence()` or a `deep_copy` to host). | Timers do not fence (`src/Canopy_Profiling.hpp:545-547`); an unfenced timer measures a launch. | By reading each sub-timer scope's last statement. |
| The slot table is written only through `Kokkos::atomic_min` during the classify, and by disjoint per-distinct-slot writes afterwards. | No unsynchronized write to a shared slot. | `grep -n "atomic_min" src/Canopy_DownwardSweep.hpp`. |
| Fail loudly: a canonical key outside the table throws `std::logic_error` (existing text); a table over `INT_MAX` slots throws `std::runtime_error` (existing text); a build that threw leaves the table marked dirty and the next build re-fills it with the empty sentinel. | A lenient path would hand a later build stale op indices. | By reading; `_s3_key_slots_dirty` (or its device-table successor) is set before the classify and cleared after the reset. |
| Profiling-only code stays under `#ifdef CANOPY_ENABLE_PROFILING`, and nothing it computes feeds the solve. | Profiling builds must not change results. | `grep -n 'std::unordered_set<M2LKey'` finds the demanded-key set only in the hash-map branch. |
| C reuses a column only at a bit-identical physical width. | A column at the wrong width is a plausible wrong field (**R5**). | `DownwardSweepTwoScale.rootWidthQuantizationRetainsCache` compares the op table bitwise against a fresh sweep in every arm. |
| Library code takes the sweep's communicator; this design adds no MPI call. | Stage 3 is per rank. | `git diff -- src` greps clean for `MPI_`. |
| Tests run the stems a task names on SERIAL at np 1–6 and HIP at np 1–4, selected with anchored regexes, inside a flux batch script. | The registered rank counts (`run_cmake_tuolumne.sh`); CLAUDE.md. | The task's log section names the job IDs and both regexes. |
| Build only the targets a task names; never a bare `make -j`. | CLAUDE.md. | By reading the log's commands. |
| Comments describe the code as it is; math in markdown uses `$...$` / `$$...$$`; no clang-format. | CLAUDE.md. | `git diff` greps clean for `previously\|used to\|no longer\|\\f\$`. |
| `README.md` stays in sync: the `dense_key_classify` row (`README.md:64`) in T4, the `quantize_root_half_width` row (`:61`) in T5, the four Future Optimizations entries only in T6. | CLAUDE.md. | `git diff -- README.md` per task touches only those. |

### Deliberate deviations

- **The dense classify runs in the sweep's `execution_space`, not on
  `DefaultHostExecutionSpace` threads.** On a `Kokkos::Serial` sweep it is
  single-threaded where the host-threaded version used every OpenMP thread.
  Production on Tuolumne is HIP; a CPU user keeps the hash-map path or runs an
  OpenMP sweep. Recorded as **R8**.
- **The hash-map path keeps its demanded-key set and stays on host.** It is
  the reference the dense path is compared against.
- **`ilist_s3_instrumentation` keeps a timer scope around an O(1) count.**
  The scope is what keeps A's metric defined in the branch run.
- **C evicts by width ladder rather than clearing.** Under drift this is
  exactly today's clear; it differs only when a width recurs.

## Current state

- `decode_morton` (`src/Canopy_DownwardSweep.hpp:54-81`) and `key_depth`
  (`src/Canopy_TreeBuilder.hpp:67-77`) are `KOKKOS_INLINE_FUNCTION`.
- Every `canonicalize_key` is a `KOKKOS_INLINE_FUNCTION` static template:
  `src/Canopy_CartesianTaylorBasis.hpp:494-509` (zeroes `dd`),
  `src/Canopy_LaplaceKernel.hpp:745-757` (zeroes `max_d`),
  `tests/CanopyTest_MonopoleBasis.hpp:170-180` (identity),
  `tests/tstFarFieldContract.hpp:899-910` (`LevelBlindBasis`, zeroes `max_d`).
- `M2LPlan::interaction_lists` is
  `std::unordered_map<MortonKey, std::vector<std::pair<MortonKey, int>>>`
  (`src/Canopy_CommunicationPlan.hpp:88-98`), each source carrying its cell
  index.
- Stage 1 (`:1740-1769`) builds one `TargetRecord` per kept target (depth,
  `target_idx`, `target_key`, shared flag, pointer to the plan's source
  list); shared targets are kept on rank 0 only (`:1762`). Stage 2 sorts the
  records (`:1771-1781`). A second stage-1 scope (`:1806-1855`) flattens
  them into the per-target host mirrors `_s3_entry_key_h`,
  `_s3_entry_depth_h`, `_s3_entry_offset_h` and the host vectors
  `_s3_entry_target_idx`, `_s3_entry_shared`, and the per-pair
  `_s3_pair_source_key_h` mirror and `_s3_pair_source` vector. The per-pair
  op index is the host mirror `_s3_pair_op_idx_h` (`:1887-1889`).
- Stage 3 is one timer scope, `ilist_s3_classify_pairs` (`:1905-2648`),
  with nested `ilist_s3_classify_shard`, `ilist_s3_merge` (containing
  `ilist_s3_instrumentation` on the dense path only) and `ilist_s3_remap`
  (`src/Canopy_Profiling.hpp:137-158`, table `:350-366`). The hash-map branch
  (`:1951-2328`) runs on `DefaultHostExecutionSpace` threads. The dense
  branch (`:2330-2647`) runs in the sweep's `execution_space` against
  `_s3_slot_table`, a `memory_space` View (`:854-868`) whose empty value is
  `INT_MAX`; a slot holds the smallest pair index that saw it during the
  classify, and the global op index or −1 from the remap's first kernel until
  its reset kernel. A `CANOPY_ENABLE_DEBUG` side-by-side FP check exists in
  the hash-map branch only (`:2079-2157`).
- The demanded-key set is built in the hash-map merge only (`:2190-2214`);
  the dense merge reads the count off the distinct list's length
  (`:2545-2560`).
  `M2L_DEMAND_COUNT_CAP` is $2^{20}$ (`:702`). Members
  `_m2l_demanded_op_count` (−1 outside profiling) and `_m2l_demand_saturated`
  are at `:944-951`; accessors at `:1371-1377`.
- Stage 4 (`:2706-2895`): the cache index is
  `std::unordered_map<M2LKey, int, M2LKeyHash>` (`:829`), keyed on the
  canonical `M2LKey`, level included for a `key_needs_level` basis. 4a
  collects the keys of `ops` the cache lacks and builds them; `unit_w` is
  computed inside the `ilist_s4_op_table_build` scope, which opens only when
  keys are missing (`:2772-2785`). 4b gathers the table by
  `_m2l_op_cache_index.at( ops[i] )`. The overflow rule clears and refills
  when the cache cannot take the missing keys (`:2755-2766`).
- `set_root_half_width` (`:489-537`) returns early on an unchanged value; on a
  change, for a `key_needs_level` basis, it calls `clear_m2l_op_cache()` and
  marks the list dirty. A level-blind basis is untouched.
  `Solver::_push_root_half_width` (`src/Canopy_Solver.hpp:1170-1195`) calls
  it before every `_downward.setup()`. Keying the cache on the physical width
  (C) measured −2.7 % on its metric and is not in the code (log `## T6`).
- Stage 5 (`:2898-3101`) partitions targets by `_s3_entry_shared`, sorts
  each partition by (depth, `target_idx`), gathers the CSRs from each
  target's pair range of `_s3_pair_source` and `pair_op_idx`, builds the
  fallback tables by walking targets with `entry_depth` and
  `entry_target_idx`, and uploads eight CSR arrays.
- The opt-profile scripts exist in the main checkout's working tree
  (`/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/`)
  and may be absent from this design's clone.

## Progress log

Read [opt-ilist-build-progress-log.md](opt-ilist-build-progress-log.md)
before implementing a task, changing a signature, or reopening a question this
document treats as settled. It holds the measured numbers, the commits and
jobs of each task, and every departure from a task's **Do** steps.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

Work happens in the clone
`/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-ilist-build`, branch
`opt/ilist-build`, build directory `build-tuolumne/` inside it (configure with
`../run_cmake_tuolumne.sh` after the spack activation of
`systems/tuolumne/claude.md` §1, if absent). Test jobs: a flux batch script
saved as `scripts/tuolumne/run_ctest_ilist_<ID>.flux` in the clone, modelled
on `scripts/tuolumne/run_ctest_cheap_t5_hip.flux` (1 node, `--time-limit=30m`,
`-q pdebug`, `--bank=unm`, static-TLS and GPU-aware exports, provenance
block), running the SERIAL regex and then the HIP regex. The SERIAL+HIP sweep
of the five stems is about 15 minutes, so a task submits it and waits.

### T1 — Break down the interaction-list build on the baseline — **DONE**
**Met.** The log's `## T1` section tabulates step 2 for all twelve configs
from `build-tuolumne/ilist_T1/baseline_summary.csv` (written by
`opt_profile.py summary` from baseline job `f3pyUehLtCaK`, spot-checked
against raw `CANOPY_TIMER` lines). Baselines: A 6.093134e-03 s, B
1.036713e+01 s, C 5.555147e-02 s. 5(a) yes (min 99.7 %), 5(b) yes (stage 3
53.7–78.9 % of the build at warmB), 5(c) no (no partial reuse in any `ct_*`
end line). `rep_adm_*` never rebuilds the list at solve, so its `ilist_*` keys
are absent.

**Depends on:** none (needs the baseline job finished: `/p/lustre5/stewartj/Canopy/opt_baseline/JOBID` exists and its job log in `/p/lustre5/stewartj/Canopy/opt_logs/` ends with `### suite status=0`).
**Fill in:** the progress log only. No code.
**Removes:** nothing.
**Reference:** `scripts/tuolumne/opt_profile/opt_profile.py` (`summary`,
`compare --all`); timer nesting in `src/Canopy_Profiling.hpp:137-158`;
`REPLAY` lines' `m2l_pairs=` in the `rep_*` logs.
**Do:**
1. `python3 opt_profile.py summary /p/lustre5/stewartj/Canopy/opt_baseline/runs --csv <scratch>`.
2. For every `lap_*`/`ct_*` config at `cold` and `warmB`, and every `rep_*`
   at `solve`, tabulate (slowest-rank medians) `dn_build_ilist`,
   `ilist_s1_collect_entries`, `ilist_s2_sort_by_depth`,
   `ilist_s3_classify_pairs` and its parts `ilist_s3_classify_shard`,
   `ilist_s3_merge`, `ilist_s3_instrumentation`, `ilist_s3_remap`,
   `ilist_s4_op_table_build`, `ilist_s4_op_table_copy`,
   `ilist_s5_csr_partition_sort`, `ilist_s5_csr_build`,
   `ilist_s5_fallback_table`, `ilist_s5_device_upload`, `drv_call_wall`.
3. Record the baseline value of each of the three target metrics (A, B, C).
4. From the `rep_*` logs, the M2L pair count per rank; estimate B's transfer
   cost per build as $(12\,\text{B}) \times$ pairs scaled from the measured
   `ilist_s5_device_upload` (8 B/pair).
5. Answer: (a) Is `classify_shard + remap` at least 60 % of
   `ilist_s3_classify_pairs` in every scaling config at `warmB`? (b) Is
   stage 3 the largest stage of `dn_build_ilist` in every scaling config?
   (c) Does any `ct_*` or `rep_*` log show a rebuild with
   `op_keys_built_max` below `op_cache_size_max` and above 0 (a partial reuse
   C could extend)?
**Exit criterion:** the log's `## T1` section holds the table of step 2 for
all twelve configs, the three baseline metric values, and a yes/no with
numbers for each of 5(a)–(c). If 5(a) or 5(b) is "no", the section says which
stage dominates instead and lists T4 under **Affects:** for a design-doc
revision before T4 starts.

### T2 — A: read the demanded-key count off the dense merge — **DONE**
**Met.** Job `f3pz6a6vGauD` (`scripts/tuolumne/run_ctest_ilist_T2.flux`, HEAD
`0e34dc4`, clean `src`/`tests`) ran the four targets built with profiling on
(level 2): `^Canopy_Test_(DownwardSweep|LaplaceSolve)_MPI_SERIAL_np_[1-6]$`
passed 12/12 and `^Canopy_Test_(DownwardSweep|LaplaceSolve)_MPI_HIP_np_[1-4]$`
passed 8/8, `rc_serial=0 rc_hip=0`. That includes `testDenseKeyClassify`'s
hash-map vs list-derived count comparison (`tests/tstDownwardSweep.hpp:1652`),
default and under the op-count cap. `grep -n unordered_set
src/Canopy_DownwardSweep.hpp` hits `:38` (include), `:689` (the cap comment,
naming the hash-map path's set) and `:2093` (the hash-map branch). The build
added no warnings.
**Depends on:** T1.
**Fill in:** `src/Canopy_DownwardSweep.hpp` dense merge (`:2432-2453`);
the comment on `TIMER_ILIST_S3_INSTRUMENTATION`
(`src/Canopy_Profiling.hpp:148-152`); the comment on
`M2L_DEMAND_COUNT_CAP` (`:686-696`) where it describes the set's memory.
**Removes:** the `std::unordered_set` in the dense branch and its `reserve`;
the comment text describing the dense path's set.
**Reference:** the set's semantics at `:2440-2451`; `first_seen` at
`:2416-2430`.
**Do:**
1. Inside the existing `TIMER_ILIST_S3_INSTRUMENTATION` scope, replace the
   set with
   `_m2l_demand_saturated = first_seen.size() > M2L_DEMAND_COUNT_CAP;
   _m2l_demanded_op_count = min( first_seen.size(), M2L_DEMAND_COUNT_CAP );`.
2. Rewrite the timer comment: the scope times the profiling-only demanded-key
   count on the dense path.
3. Commit as `ilist-build A: ...`.
**Exit criterion:**
```bash
make -j Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_SERIAL \
        Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_HIP
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve)_MPI_SERIAL_np_[1-6]$'
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve)_MPI_HIP_np_[1-4]$'
```
all pass (inside `run_ctest_ilist_T2.flux`). Both directions are in
`testDenseKeyClassify`: the hash-map path still builds the set, and the
`EXPECT_EQ( m2l_n_demanded_ops() )` at `tests/tstDownwardSweep.hpp:1652`
fails if the list-derived count differs from it, including under the
op-count cap (the `"count cap"` stage). `M2L_DEMAND_COUNT_CAP` is a
`static constexpr` $2^{20}$ that no test reaches, so saturation
(`n > M2L_DEMAND_COUNT_CAP`) is verified by reading against the set's
semantics at `:2440-2451`. `grep -n unordered_set src/Canopy_DownwardSweep.hpp`
hits only the hash branch and includes.

### T3 — B, part 1: flat per-target and per-pair arrays for stages 1–5 — **DONE**
**Met.** Job `f3pzMggtR6dM` (`scripts/tuolumne/run_ctest_ilist_T3.flux`, HEAD
`11cb2a8`, clean `src`/`tests`, the ten binaries built with profiling on at
level 2) exited 0:
`^Canopy_Test_(DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve|FarFieldContract)_MPI_SERIAL_np_[1-6]$`
passed 30/30 and the `_MPI_HIP_np_[1-4]$` regex passed 20/20,
`rc_serial=0 rc_hip=0`. That includes `LaplaceSolve.bitForBitArtifacts` (which
runs on `Kokkos::Serial` at np 1–2 and skips itself elsewhere) and
`DownwardSweepCaching.denseKeyClassify*` on both backends.
`grep -n "pair_target_depth\|pair_target_is_shared\|TargetEntry" src/Canopy_DownwardSweep.hpp`
returns nothing. The build added no warnings.

**Depends on:** T2.
**Fill in:** `build_interaction_list_device` stages 1, 2, the hash-map and
dense branches' reads, stage 5; new private members for the flat storage
(`:869-890`, after the dense-table members `:850-867`); the
`TopologyChange::Changed` branch of `setup()` (`:1660-1684`) if it must drop
them.
**Removes:** `struct TargetEntry` and `entries` (replaced by `TargetRecord`
and `records`, `:1710-1728`); the per-pair host arrays `pair_target`,
`pair_target_depth`, `pair_target_is_shared` (beside `pair_op_idx`, `:1856`)
and every write to them (beside `pair_op_idx[p] = local_op` `:2127` and
`pair_op_idx[p] = slot` `:2460`); the stage-3 `entry_pair_offset`
recomputation (before `entry_begin`, `:1918-1931`), replaced by the stage-1
offsets (`:1762-1827`).
**Reference:** pair order `:1753-1759`; stage 5 `:2850-3085`.
**Do:**
1. Stage 1: one small record per kept target (`depth`, `target_idx`,
   `target_key`, shared flag from `h_dc_for_filter`, `const` pointer to the
   plan's source vector). Stage 2: sort the records with the existing
   comparator.
2. Prefix-sum source counts into `entry_pair_offset` (size
   $n_{\text{entries}} + 1$), then fill `pair_source` and `pair_source_key`
   with a `Kokkos::parallel_for` over entries on
   `DefaultHostExecutionSpace`. Use `int` for counts and offsets, as today.
3. Storage: members `Kokkos::View<T*, memory_space>` labelled
   `"ilist_s3_entry_key"`, `"ilist_s3_entry_depth"`,
   `"ilist_s3_entry_offset"`, `"ilist_s3_pair_source_key"` with
   `HostMirror` mirrors, grown by capacity doubling; per-target
   `entry_target_idx`, `entry_shared` and per-pair `pair_source` stay host
   `std::vector` members (no kernel reads them). Fill through the mirrors.
4. The hash-map and host dense branches read the new arrays; stage 5 builds
   `CsrTargetEntry` from the per-target arrays and walks pair ranges; the
   fallback table iterates targets and their ranges with `entry_depth` and
   `entry_target_idx`.
5. Commit as `ilist-build B: ...`.
**Exit criterion:** the five stems
```bash
make -j Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_SERIAL \
        Canopy_Test_CartesianTaylorSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_SERIAL \
        Canopy_Test_FarFieldContract_MPI_SERIAL \
        Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_HIP \
        Canopy_Test_CartesianTaylorSolve_MPI_HIP Canopy_Test_MultiSolve_MPI_HIP \
        Canopy_Test_FarFieldContract_MPI_HIP
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve|FarFieldContract)_MPI_SERIAL_np_[1-6]$'
ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve|FarFieldContract)_MPI_HIP_np_[1-4]$'
```
pass in `run_ctest_ilist_T3.flux`. The failure direction is
`LaplaceSolve.bitForBitArtifacts`, whose committed hashes of the CSRs and op
indices fail on any change of pair order or op_idx;
`grep -n "pair_target_depth\|pair_target_is_shared\|TargetEntry" src/Canopy_DownwardSweep.hpp`
returns nothing.

### T4 — B, part 2: the dense classify, compaction and remap in `execution_space` — **DONE**
**Met.** Job `f3q97fsXS1Lj` (`scripts/tuolumne/run_ctest_ilist_T4.flux`, HEAD
`e9943b4`, clean `src`/`tests`, the ten binaries rebuilt 09:23–09:36 with
profiling on at level 2) exited 0:
`^Canopy_Test_(DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve|FarFieldContract)_MPI_SERIAL_np_[1-6]$`
passed 30/30 and the `_MPI_HIP_np_[1-4]$` regex passed 20/20,
`rc_serial=0 rc_hip=0`. On HIP that includes
`DownwardSweepCaching.denseKeyClassify{Laplace,CartesianTaylor}` (device
dense path against the host hash-map path, "default cap", "rebuild on the
same table" and "count cap" stages) and `LaplaceSolve.m2lFallbackReasonBreakdown`.
An earlier run, `f3q8tptvheK9` at `134a1c0`, failed 8 HIP tests on the
profiling-only count-cap breakdown; `e9943b4` fixes it (see the log).
`grep -n "std::atomic" src/Canopy_DownwardSweep.hpp` and
`grep -n "_s3_key_slots\|_s3_thread_new_slots\|ilist_s3_classify_dense\|ilist_s3_remap_dense\|#include <atomic>" src/Canopy_DownwardSweep.hpp`
return nothing; `grep -n "Host-only"` over the four `canonicalize_key` files
returns nothing; `git diff 8de18f5 e9943b4 -- src` greps clean for
`KOKKOS_ENABLE_(HIP|CUDA|SYCL)` and `MPI_`. The build added no warnings (the
same 8 HIP `-Wpass-failed` notes on untouched kernels as T3).

**Depends on:** T3.
**Fill in:** the dense branch of stage 3 (`:2330-2647`); dense-table members
(`:855-889`) and `set_dense_key_classify` (`:405-436`, comment included);
`decode_morton` (`:54-81`); `canonicalize_key` in
`src/Canopy_CartesianTaylorBasis.hpp:494-509`,
`src/Canopy_LaplaceKernel.hpp:745-757`,
`tests/CanopyTest_MonopoleBasis.hpp:170-180`,
`tests/tstFarFieldContract.hpp:899-910`, with their "Host-only" comments;
`FmmConfig::dense_key_classify` comment (`src/Canopy_Solver.hpp:162-168`);
`README.md:64`.
**Removes:** `_s3_key_slots` (`std::unique_ptr<std::atomic<int>[]>`),
`_s3_key_slots_size`, `_s3_thread_new_slots` and the host dense classify
lambda `"ilist_s3_classify_dense"`, the host `first_seen` sort, the host
`"ilist_s3_remap_dense"` loop and slot reset; `#include <atomic>` if nothing
else uses it.
**Reference:** dense branch `:2330-2647` (arithmetic, guards, slot encoding,
`slot_key`, cap admission, per-reason breakdown); Approach §B.
**Do:**
1. Mark `decode_morton` and the four `canonicalize_key` definitions
   `KOKKOS_INLINE_FUNCTION`; rewrite their comments to say the classify calls
   them on the device.
2. Members: `Kokkos::View<int*, memory_space>` slot table
   (`"ilist_s3_slot_table"`, $n_{\text{slots}}$ entries, empty sentinel
   `INT_MAX`, filled on allocation and whenever the dirty flag is set at build
   start), `"ilist_s3_pair_slot"`, `"ilist_s3_pair_op_idx"` (with host
   mirror), `"ilist_s3_distinct"` (with host mirror), a one-element
   `"ilist_s3_key_outside"` flag. Grow per-pair views by capacity doubling.
3. Upload the per-target arrays and `pair_source_key`, then the classify
   kernel (Approach §B step 2), then copy the flag to host and throw before
   anything reads the table. Sub-timer `ilist_s3_classify_shard` covers
   upload + kernel + fence.
4. `parallel_scan` compaction (§B step 3) into `distinct`; copy the first
   $n_{\text{distinct}}$ entries to host; build `ops` with `slot_key` up to
   `effective_op_cap`, print the overflow warning once if
   $n_{\text{distinct}}$ exceeds the cap; A's count from $n_{\text{distinct}}$ inside
   the `ilist_s3_instrumentation` scope. Sub-timer `ilist_s3_merge`.
5. Remap kernels (§B step 4), the profiling breakdown as a team reduction
   over targets, slot reset, copy `pair_op_idx` to host. Sub-timer
   `ilist_s3_remap`, ending in the copy.
6. `set_dense_key_classify( false )` releases the device table and scratch.
7. Update the `dense_key_classify` row in README and the Solver comment: the
   table lives in the sweep's memory space and the classify runs in its
   execution space.
8. Commit as `ilist-build B: ...`.
**Additional information needed:** T1's answers 5(a)–(b). If T1 found a
stage other than 3 dominant, this task's scope is revised first.
**Exit criterion:** the five stems of T3's exit criterion pass on SERIAL
np 1–6 and HIP np 1–4 in `run_ctest_ilist_T4.flux`. On HIP,
`DownwardSweepCaching.denseKeyClassify*` now compares the device path
against the host hash-map path; its "count cap" stage fails if admission is
not in first-occurrence order and its "rebuild on the same table" stage fails
if a slot is not reset, so both directions are exercised.
`grep -n "std::atomic" src/Canopy_DownwardSweep.hpp` returns nothing.

### T5 — C: key the operator cache on the physical operator scale — **DONE**
**Met.** Job `f3q9a8iZKMGT` (`scripts/tuolumne/run_ctest_ilist_T5.flux`, HEAD
`802d863`, clean `src`/`tests`, the ten binaries rebuilt 10:13–10:34 after the
last source edit, profiling on at level 2) exited 0:
`^Canopy_Test_(DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve|FarFieldContract)_MPI_SERIAL_np_[1-6]$`
passed 30/30 and the `_MPI_HIP_np_[1-4]$` regex passed 20/20,
`rc_serial=0 rc_hip=0`, including `CartesianTaylorSolve.operatorCacheAcrossDrift*`
and `DownwardSweepTwoScale.rootWidthQuantizationRetainsCache` with its four
arms, each compared bitwise against a fresh sweep. The failure direction was
shown by job `f3q9PW4SMcQF`: the retention test run from a SERIAL binary whose
cache key carries `max_d` in place of the width, with a no-op eviction (not
committed), failed at np 1 and 2. It failed on the in-octave knob-off
`inc == unique2` check (14 vs 46 at np 1), on the fresh-sweep `memcmp`
comparison (32 mismatched columns at np 1, 1 and 2 at np 2) and on the
cross-octave arms' summed `inc < unique2`. A no-op eviction alone cannot
fail the test, because the width is in the key (see the log). The greps for
`invalidates every`, `ENTIRE operator cache`, `empties the entire` and
`expect_retained` return nothing, and `set_root_half_width` calls no
`clear_m2l_op_cache()`. The build added no warnings (the same 8 HIP
`-Wpass-failed` notes on untouched kernels).

**Depends on:** T4.
**Fill in:** `src/Canopy_DownwardSweep.hpp`: a `M2LCacheKey` struct and hash
beside `M2LKey` (`M2LKey` `:743-773`, `M2LCacheKey` and `_m2l_cache_key`
`:775-827`); `_m2l_op_cache_index` (cache comment and members `:851-911`);
`set_root_half_width` and its comment (`:492-545`); stage 4 (`:2859-3068`)
with `unit_w` computed once before 4a; a private
`_evict_m2l_ops_off_ladder( double w_root )` (`:1249-1332`) beside
`_grow_m2l_op_cache` (`:1185-1247`). The `build_m2l_operators` contract
comment in `src/Canopy_LaplaceKernel.hpp:790-894` and
`src/Canopy_CartesianTaylorBasis.hpp:1121-1191` (a `key_needs_level` basis
depends on `max_d` only through `unit_w[max_d]`). `README.md:61`.
`tests/tstDownwardSweep.hpp` `testRootWidthQuantizationRetainsCache`
(`:2436-2606`).
**Removes:** the `clear_m2l_op_cache()` call in `set_root_half_width`; the
comment text there and on `_m2l_op_cache_index` that says a width change
invalidates every cached operator; the B2 test's `expect_retained` boolean,
replaced by the three-way expectation below.
**Reference:** Approach §C; `unit_w` `:2898-2911`; the CT builder
`src/Canopy_CartesianTaylorBasis.hpp:1215-1235`; `countOpTableMismatches`
(`tests/tstDownwardSweep.hpp:1462-1501`); a second sweep on the same
fixture as in `testDenseKeyClassify` (`:1672-1687`).
**Do:**
1. `M2LCacheKey{ std::uint64_t unit_w_bits; int dd, ii, jj, kk; }`, built
   from an `M2LKey` and this build's `unit_w` (`std::bit_cast` or `memcpy` of
   `unit_w[max_d]` when `KernelType::key_needs_level`, else 0). 4a looks up,
   4a inserts and 4b reads through it.
2. `_evict_m2l_ops_off_ladder`: keep a column iff its width's mantissa equals
   `w_root`'s and its width is at most `w_root`; if none survive call
   `clear_m2l_op_cache()`; if all survive do nothing; otherwise copy the
   survivors into a fresh host cache View of the same capacity, rebuild the
   index, and empty the device copy (`_m2l_op_cache_device_size = 0`) so 4b
   re-uploads.
3. `set_root_half_width` calls it for a `key_needs_level` basis and still
   marks the list dirty. Rewrite the comment.
4. Test: each arm also builds a fresh `DownwardSweep` on the second tree
   (same kernel params and root half-width, empty cache) and asserts
   `countOpTableMismatches( fresh, fix.downward ) == 0`. Expectations: in-octave
   knob on — increment 0; in-octave knob off — increment `== unique2`;
   cross-octave up (knob on, `tol2` 0.75) — increment `< unique2`, summed over
   ranks strictly below the summed `unique2`; add a cross-octave-down arm
   (first build with `tol2` 0.75, second with the fixture's 0.1, knob on) with
   the same expectation as cross-octave up.
5. Rewrite the `quantize_root_half_width` README row: the cache survives an
   octave crossing too.
6. Commit as `ilist-build C: ...`.
**Exit criterion:** the five stems of T3's exit criterion pass on SERIAL
np 1–6 and HIP np 1–4 in `run_ctest_ilist_T5.flux`, including
`CartesianTaylorSolve.operatorCacheAcrossDrift*`, whose direct-sum
comparisons are the field-level failure direction. Both directions of the
retention test: the cross-octave arms reuse columns (increment below
`unique2`), and the bitwise comparison against the fresh sweep fails for any
column reused at a different width (a `memcmp` mismatch, not a tolerance).

### T6j — Submit the optimization-profiling suite on the branch — **DONE**
**Depends on:** T5.
**Fill in:** nothing in the source tree; the progress log's `**Jobs:**` line.
**Submits:** `run_opt_profile.flux` (from the clone's
`scripts/tuolumne/opt_profile/` if present, otherwise
`/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/`);
4 nodes × 60 min, `-q pdebug`, `--bank=unm`; expected run time about 18 min
(the suite jobs `f3pyUehLtCaK` and `f3q9JSYriP6o`); staged directory
`/p/lustre5/stewartj/Canopy/opt_ilist-build/stage_<sha>`; output
`/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_<sha>`, job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.<jobid>.log`.
**Removes:** nothing.
**Reference:** `scripts/tuolumne/opt_profile/README.md` "Running it on a
branch".
**Do:**
1. In the clone, `git status --porcelain -- src examples` is empty. Set
   `OPT` to the clone's `scripts/tuolumne/opt_profile` if it exists, else to
   `/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile`.
2. If `build-tuolumne/` is absent: activate spack, `mkdir build-tuolumne &&
   cd build-tuolumne && ../run_cmake_tuolumne.sh`.
3. `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` in
   `build-tuolumne/` and nothing else.
4. `D=/p/lustre5/stewartj/Canopy/opt_ilist-build; SHA=$(git rev-parse --short HEAD)`;
   `$OPT/stage_opt_profile.sh build-tuolumne $D/stage_$SHA`; it must print
   no "uncommitted changes" warning.
5. `flux batch $OPT/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA` with no
   extra arguments.
**Exit criterion:** the three targets built without new warnings;
`$D/stage_$SHA/COMMIT` names HEAD and `DIRTY` is empty; flux accepted the job,
and its ID, `$D/stage_$SHA` and `$D/runs_$SHA` are on the log's `**Jobs:**`
line.
**Met.** `make -j16 scaling_breakdown scaling_breakdown_ct maintain_replay`
in `build-tuolumne/` exited 0 with two warnings, both the known HIP
`-Wpass-failed` occupancy notes (`run_m2l_fallback_at_depth`,
`run_m2m_at_depth`), none in a file this design changed. Staged from HEAD
`c175511` into `/p/lustre5/stewartj/Canopy/opt_ilist-build/stage_c175511`:
no uncommitted-changes warning, `COMMIT` is
`c17551169a1eca880a82f8a85d3549e84373496e` (= `git rev-parse HEAD`), `DIRTY`
is empty, `build_config.txt` shows RelWithDebInfo, profiling ON, level 2. Job
`f3q9okMa8qDZ` was accepted and was `SCHED` (pending) at the check query.

### T6 — Judge each optimization and apply the acceptance rule — **DONE**
**Depends on:** T6j.
**Fill in:** the progress log; `README.md` Future Optimizations entries
"The M2L operator cache empties on every build for a level-keyed basis" (C),
"Keep the M2L operator cache across an octave crossing of the root width" (C),
"Read the demanded-key count off the dense merge (profiling builds)" (A) and
"Host-side pair classification dominates the interaction-list build" (B);
reverts.
**Removes:** for each kept optimization, its README entry (C kept removes
both C entries).
**Reference:** suite README "Comparing" and "The acceptance rule".
**Do:**
1. Confirm the job log ends `### suite status=0`; a launch without its done
   marker is rerun by resubmitting T6j's job, not judged.
2. Run
   ```bash
   # OPT as in T6j; SHA is the short SHA T6j staged (its **Jobs:** line)
   D=/p/lustre5/stewartj/Canopy/opt_ilist-build
   P=$OPT/opt_profile.py; B=/p/lustre5/stewartj/Canopy/opt_baseline/runs
   python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv \
     --metric 'lap_*,ct_*:warmB:ilist_s3_instrumentation' \
     --metric 'lap_*,ct_*:warmB:dn_build_ilist' \
     --metric 'ct_*:warmB:ilist_s4_op_table_build'
   ```
   If C's metric reports `ERROR ... missing` in the new run, check the
   `ct_*` end lines' `op_keys_built_max`: 0 at every warmB means no operator
   was built and C's improvement is 100 %.
3. If B's improvement is within 5 points of 5 %, subtract A's and C's
   absolute savings from B's (Approach, Confounding) before judging.
4. From the CSV, list every `(config, state, drv_call_wall)` with improvement
   $\le -5\,\%$; explain each in the log and reject the responsible
   optimization unless the regression is outside its code.
5. For each REJECT: `git revert` its prefixed commits newest first (B: both
   T3 and T4 commits), and add one sentence to its README entry with the
   measured improvement and the job ID. For each KEEP: delete its README
   entry. Commit README changes as `ilist-build docs: ...`.
6. If anything was reverted, rebuild the five stems' targets and rerun T3's
   exit-criterion regexes in `run_ctest_ilist_T6.flux`.
**Exit criterion:** the log's `## T6` section holds the `compare` output for
the three metrics (base, new, improvement, KEEP/REJECT), the
`drv_call_wall` check result, the job ID, and the SHAs of any reverts; every
REJECT has its commits reverted and its README entry carrying one measured
sentence with the job ID; every KEEP has its entry gone; if any revert
happened, the five stems pass on SERIAL np 1–6 and HIP np 1–4 on the
resulting tree. The REJECT direction is exercised whenever a metric falls
below 5 %; C is predicted to.
**Met.** Suite job `f3q9okMa8qDZ` (stage `c175511`, `### suite status=0`,
every launch with its done marker) compared against the baseline:
A `lap_*,ct_*:warmB:ilist_s3_instrumentation` +99.9 % KEEP, B
`lap_*,ct_*:warmB:dn_build_ilist` +87.2 % KEEP, C
`ct_*:warmB:ilist_s4_op_table_build` −2.7 % REJECT. B is outside 0–10 %, so
no confounding subtraction. Seven `drv_call_wall` rows are at or below −5 %;
each traces to comm-plan construction, M2L/M2M allreduces or sweep setup,
none in A's or B's code (progress log `## T6`). C reverted as `0171eb7`
(`set_root_half_width` calls `clear_m2l_op_cache()`); A's and B's
README entries deleted, both C entries keep their text plus one measured
sentence citing `f3q9okMa8qDZ`. The ten targets rebuilt with only the 8
baseline HIP `-Wpass-failed` notes; `run_ctest_ilist_T6.flux` job
`f3qA9LWwS2Mm` on HEAD `0171eb7` (clean `src`/`tests`) passed SERIAL np 1–6
30/30 and HIP np 1–4 20/20.

## Known risks

**R1 — Atomic contention on hot slots.** About $10^4$ keys absorb $10^7$
pairs. Presents as `ilist_s3_classify_shard` dropping far less than expected
on HIP while the merge and remap are small. Distinguish from transfer cost
(**R3**) by timing the kernel alone between fences in a local run. Mitigation:
the load-before-`atomic_min` test already skips the atomic for any pair later
than the slot's holder; beyond that, a team-local pre-reduction of the
minimum pair index per slot. **Closed by T6:** not seen; the device classify
is 0.8–1.1 ms per config at warmB against 1.0–1.4 s on host.

**R2 — First-occurrence order lost.** A compaction or remap error that keeps
the key set but changes admission order presents as
`denseKeyClassify` passing its "default cap" stage and failing "count cap",
and as `LaplaceSolve.bitForBitArtifacts` hash mismatches. A wrong key
presents as failures in every stage. Do not loosen either test. **Closed by T4:** both tests pass on SERIAL and
HIP; the count-cap stage caught a breakdown defect in `134a1c0`.

**R3 — Transfers or stage 1 dominate after B.** Presents as
`ilist_s3_classify_pairs` dropping but `dn_build_ilist` not, with
`ilist_s1_collect_entries` or the classify-shard upload growing. T1 step 4
gives the expected size; if exceeded, record it and the T6 numbers before
proposing stage-5 or stage-1 work as a new Future Optimizations entry (asking
first, per CLAUDE.md). **Closed by T6:** not seen; stages 1 and 5 and the
upload all fell. Stage 1 (40 %) and stage 5's CSR build (28 %) are the
build's remaining host cost.

**R4 — Stale slot table after an exception.** A throw between the classify
and the reset leaves claimed slots. Presents as wrong op indices on the next
build (hash mismatches, `denseKeyClassify` "rebuild on the same table"). The
dirty flag re-fills the table at the next build start. **Closed by T4:**
`_s3_slot_table_dirty` is set before the classify and cleared after the reset.

**R5 — A column reused at the wrong width.** Presents as a plausible but
wrong field: direct-sum comparisons drifting rather than failing hard. The
bitwise op-table comparison against a fresh sweep (`memcmp`) separates this
from a tolerance problem: any nonzero mismatch count is this defect.
**Closed by T6:** C is not in the code, so the cache never holds a column
across a width change.

**R6 — C predicted REJECT.** The suite exercises no width recurrence
(Approach, Measurement). A REJECT for C is the expected outcome and is not a
defect; T6 reverts it and records the figure. **Closed by T6:** REJECT at
−2.7 %, reverted as `0171eb7`.

**R7 — Revert interactions.** B is built on A's dense-merge change; reverting
A alone after B fails to apply cleanly. If A is rejected while B is kept,
restore the set by hand in B's merge, as its own `ilist-build A:` commit.
Sibling merges may conflict in stage 5 (opt-admissible-maintain) and in the
basis headers (opt-basis-math). **Closed by T6:** A and B kept, C reverted
cleanly; the sibling-merge conflicts remain for whoever merges.

**R8 — Host backends run the dense classify on the sweep's execution space.**
A `Kokkos::Serial` sweep loses the host-thread parallelism of the hash-free
classify. Presents as slower SERIAL test runtimes, not as failures; the suite
does not measure it. Record the SERIAL stems' runtimes in T4's log section. **Open:** no SERIAL
stem slowed at test scale (log `## T4`); the suite does not measure a host
backend at production sizes.

**R9 — Metric confounding.** See Approach, Confounding. Presents as B's
improvement differing from the sum of its stage-timer changes by about A's and
C's savings. **Closed by T6:** B's +87.2 % is far from the threshold, so no
subtraction was needed.

**R10 — Device memory.** About 16 B/pair of persistent scratch on device
(slot, source key, op index), plus the 3–4 M-entry slot table. At $5\times10^7$
pairs per rank that is under 1 GB; presents as an allocation failure only far
above the suite's sizes. **Open:** not exercised beyond the suite's sizes.
