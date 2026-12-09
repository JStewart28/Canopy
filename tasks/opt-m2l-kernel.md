# M2L execution-path optimizations (fallback batching, per-depth launches, basis-interface kernel cost)

**Status:** NOT STARTED

## Problem

Three `README.md` "Future Optimizations" entries live in the M2L execution path
of `src/Canopy_DownwardSweep.hpp`:

| ID | README entry | Code |
|---|---|---|
| **O-FB** | "Batch the per-pair M2L fallback on the device" | `DownwardSweep::run_m2l_fallback_at_depth` (`src/Canopy_DownwardSweep.hpp:3252-3299`) and the fallback table it reads (`:2914-2998`) |
| **O-LA** | "Per-pair launch cost of the HIP M2L kernel" | `DownwardSweep::execute()` (`:3646-3730`), `run_m2l_all` (`:3205-3225`), `run_m2l_at_depth` (`:3227-3249`) |
| **O-BI** | "Recover the M2L kernel time lost behind the basis interface" | `DownwardSweep::run_m2l_fused` (`:3100-3204`), `LaplaceKernel::m2l_core` / `m2l_post_cell` / `m2l_scratch_bytes` (`src/Canopy_LaplaceKernel.hpp:1034-1200`) |

Each is judged by the optimization profiling suite
(`scripts/tuolumne/opt_profile/README.md`): one fixed baseline built from
`5c0363b`, one target metric per optimization, kept only if that metric
improves by at least 5 %. The end state is a branch `opt/m2l-kernel` on which
every kept optimization is present and every rejected one is reverted, and a
`README.md` whose three entries say what was measured.

Out of scope, because sibling designs own the code (see Approach):
interaction-list build stages 1-4 and the M2L operator cache, the basis math
(`CartesianTaylorBasis` derivative ladder, Laplace `Ynm`), the shared-locals
snapshot and Allreduce, tree/partition/communication-plan maintenance, empty-cell
skipping in the M2L and P2P kernels, and solve modes. The SERIAL and OPENMP
backends are not measured: the suite runs HIP only, so every metric here is a
HIP metric. SERIAL and HIP correctness are both gated.

## Approach

**Measure first, then change one thing per optimization.** Two of the three
entries rest on inference. T1j/T1 take a kernel-level profile (rocprofv3 kernel
trace with Kokkos labels, rocprof-compute counters) that answers the open
questions below; O-LA and O-BI are coarse until T1 refines them, and T1 may
close either one as not worth implementing. O-FB is concrete now, because its
per-pair cost is measured (README entry: 52-109× the fused path on HIP).

**Why each metric is where it is.** All three optimizations change time inside
the `m2l_kernel` timer, and one suite run judges all three, so each metric sits
on configurations the other two cannot move:

| Opt | Target metric (`opt_profile.py` form) | Why it is attributable |
|---|---|---|
| O-FB | `rep_*:solve:m2l_kernel` | The scaling configs have zero fallback pairs (`fb_range_guard=0 fb_count_cap=0` on every `[Canopy Diagnostics] M2L operator table` line of `/p/lustre5/stewartj/Canopy/scaling_ct_strong_np16/driver.f3eLGEQAyCv3.log` and `scaling_shared_np01/driver.f3eL7uA3UwBm.log`), so O-FB changes nothing outside `rep_*`. The replay has about 90k fallback pairs per build under `ExactTopology` and about 930k under the admissible configuration (`m2l_fallback=` on the `REPLAY level=` lines of `build-tuolumne/maintain_replay/replay_t6_L1_dense_np01.f3po4pck1zF1.log` and `replay_t6_L2_dense_np01.f3po4pck1zF1.log`). |
| O-LA | `ct_np04,ct_np16:warmA:m2l_kernel` | The README entry's claim is about the warm CT `m2l_kernel` at higher rank counts. O-BI is confined to Laplace code unless T1 finds otherwise, and then T4's exit criterion requires the CT `M2L_fused` kernel unchanged. |
| O-BI | `lap_np01:warmA:m2l_kernel` | The per-depth loop's share of `m2l_kernel` there is 1.7 ms of 755 ms (`dn_m2l_call` against `m2l_kernel`, `warmA`, `scaling_shared_np01/driver.f3eL7uA3UwBm.log`), so O-LA moves this metric by at most 0.2 %. |

**There is no fallback timer key, and none is added.** `compare` needs a key in
both runs; the baseline has no fallback key, so a new one could never be a
metric. The containing key `m2l_kernel` is sensitive enough: on `rep_exact_np01`
it is 92 ms per solve, of which the fallback is about 57 ms (90k pairs at the
measured 6.3e-7 s per pair); on the admissible replay it is 704 ms with about
930k fallback pairs. T1's kernel trace attributes time per kernel
(`M2L_fused`, `M2L_fallback`) without a code change, and every task's
in-session check uses the same trace.

**The M2L launch structure, as the code has it.** `execute()` runs
`run_m2l_all()` once before the per-depth loop: one `M2L_fused` launch over the
nonshared targets of every depth, then a fence (`:3205-3225`, `:3689-3693`).
The per-depth loop then calls `run_m2l_at_depth(d)` for every `d` in
`0.._max_depth`: an `M2L_fused` launch over the depth's shared targets if it has
any, an `M2L_fallback` launch if the depth has fallback pairs, and an
unconditional `Kokkos::fence()` (`:3233-3249`). Shared targets exist only at
depths below `replication_depth` (`OWNER_SHARED`,
`src/Canopy_TreePartitioner.hpp:46,135-168`). So on the scaling configs a solve
issues one big fused launch, a handful of small shared launches and
`_max_depth + 1` fences, and the whole per-depth part is timed by
`dn_m2l_call`: 0.24 ms of a 6.0 ms `m2l_kernel` at `ct` np 16
(`scaling_ct_strong_np16/driver.f3eLGEQAyCv3.log`, `warmA`). Nonshared depths
are already pooled into one launch. Whether the rise in per-pair cost with np is
launch overhead, a small league that underfills the APU, or something else is
T1's question.

**The O-BI regression was measured on SERIAL.** The +18 % on `m2l_kernel`
(0.053-0.055 s before, 0.062-0.068 s after, summed over 24 solves) is
`Canopy_Test_LaplaceSolve_MPI_SERIAL_np_1` under
`scripts/tuolumne/run_laplace_solve_profile.flux`
(`tasks/abstract-solver-backend-progress-log.md`, "R3 — measured, and it
fired", lines 1163-1200). The move it measures is commit `49a88de`; its parent
is `00f64ec`. Neither is reachable from a branch, so a clone does not carry
them: the T1j job builds both from `git -C
/g/g20/stewartj/research-bridges/canopy-dev/Canopy archive <sha>`. T1 decides
whether a HIP regression exists at all; O-BI proceeds only if it does.

**O-FB is a sweep-side restructure; the basis is not touched.** Each fallback
pair's cost is inside the basis's `m2l_translate`, which every team thread runs
in full before its `TeamThreadRange` (the per-pair operator block in
`CartesianTaylorBasis::m2l_translate`, `src/Canopy_CartesianTaylorBasis.hpp:1063-1119`;
the `Ynm` table in `LaplaceKernel::m2l_translate`, `src/Canopy_LaplaceKernel.hpp:552-640`).
That arithmetic belongs to the basis-math sibling, and keying the range-guarded
pairs into an operator table belongs to the interaction-list sibling. O-FB
therefore takes the README's second option, entirely in the sweep:

- The fallback table becomes two target-major CSRs, like the fused path's:
  nonshared targets (all depths in one CSR) and shared targets (sorted by depth,
  with per-depth offsets). Built in the stage-5 fallback-table block, which
  already holds `pair_target_is_shared`, `pair_target_depth`, `pair_target` and
  `pair_source` (`:2914-2998`).
- One team per fallback target. The team zero-fills a team-scratch accumulator
  of shape `(num_coeffs_per_cell, num_comp_slots)` and element type
  `coeff_type`, calls `KernelType::m2l_translate` once per source with that
  scratch view as `L_target_out`, barriers, then adds the accumulator into
  `_locals(target, :, :)` once, non-atomically. Every basis writes
  `L_target_out` through `Kokkos::atomic_add(&L_target_out(i, slot), v)`
  (`CartesianTaylorBasis.hpp:1113`, `LaplaceKernel.hpp` the same shape,
  `tests/CanopyTest_MonopoleBasis.hpp:648`), so a scratch view is a valid
  argument and the atomics stay team-local.
- The nonshared fallback runs once per solve, in `run_m2l_all()` after the
  nonshared fused launch. The shared fallback stays per depth inside
  `run_m2l_at_depth(d)`, so it still falls between that depth's snapshot and
  Allreduce. Moving the nonshared depth-`d` fallback before the loop is correct
  because a target's local must hold all its M2L contributions before
  `run_l2l_at_depth(d)` reads it, and the L2L contribution it receives from
  depth `d-1` is a `+=` that commutes.
- Launches per solve with fallback pairs drop from one per active depth to one
  plus one per shared depth that has fallback pairs; global atomics on `_locals`
  drop from one per (pair, coefficient) to none.

**Sequencing for revertability.** T2, T3 and T4 land in that order, each in its
own commits with its own message prefix, so `git revert` of one leaves the
others. T3 and T4 depend on T2 and T3 to avoid editing the same lines in
parallel.

**Overlapping siblings** (each in its own clone, compared to the same baseline):
`opt-ilist-build` owns stages 1-4 of `build_interaction_list_device` and the
operator cache; T2 edits only the stage-5 fallback-table block, so a merge may
conflict there. `opt-sweep-comm` owns `snapshot_shared_locals_at_depth`,
`allreduce_shared_locals_at_depth` and the per-depth loop's comm, and any fusion
of shared depths across the Allreduce; T3 must not restructure the loop.
`opt-admissible-maintain` skips empty live cells in `run_m2l_fused` and the P2P
kernels; T4 edits `run_m2l_fused` only if T1 puts the cause there.
`opt-basis-math` owns `CartesianTaylorBasis`'s ladder and Laplace `Ynm`; T4 may
edit only `LaplaceKernel::m2l_core`, `m2l_post_cell` and `m2l_scratch_bytes`.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Work in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-m2l-kernel`, branch `opt/m2l-kernel`, build dir `build-tuolumne/` configured by `run_cmake_tuolumne.sh` (systems/tuolumne/claude.md §1-2). | Six siblings build concurrently; the main checkout's tree is not this design's. | `git -C <clone> branch --show-current` prints `opt/m2l-kernel`. |
| Build only named targets: per task, `Canopy_Test_<Stem>_MPI_SERIAL`, `Canopy_Test_<Stem>_MPI_HIP`, `Canopy_Test_<Stem>_SERIAL`/`_HIP` for non-MPI stems, and the three drivers `scaling_breakdown scaling_breakdown_ct maintain_replay`. Never a bare `make -j`. | `CLAUDE.md` "Builds". | Build commands in the log name targets. |
| One optimization per commit series, message prefix `opt(m2l-fallback):` (T2), `opt(m2l-launch):` (T3), `opt(m2l-core):` (T4). No commit mixes two. | T5 reverts a rejected optimization with `git revert` of exactly its commits. | `git log --oneline --grep='^opt(m2l-'` lists each task's commits; `git show --stat` of each touches only its task's **Fill in** files. |
| T2 and T3 do not edit any basis header (`Canopy_CartesianTaylorBasis.hpp`, `Canopy_LaplaceKernel.hpp`, `tests/CanopyTest_MonopoleBasis.hpp`). T4 edits in `Canopy_LaplaceKernel.hpp` only `m2l_core`, `m2l_post_cell`, `m2l_scratch_bytes` and the accumulator typedef they share. | Basis arithmetic belongs to `opt-basis-math`; keeping it out keeps the diffs mergeable and the metrics attributable. | `git diff --stat 5c0363b..HEAD` per task; for T4 `git diff -U0 -- src/Canopy_LaplaceKernel.hpp` hunks lie inside those functions. |
| No edit to stages 1-4 of `build_interaction_list_device`, the operator cache, `snapshot_shared_locals_at_depth`, `allreduce_shared_locals_at_depth`, `exchange_*`, `run_l2l_at_depth`, `CommunicationPlan`, `TreeBuilder`, `TreePartitioner`. | Sibling ownership (Approach). | `git diff 5c0363b..HEAD -- src/` hunks fall in the **Fill in** functions only. |
| No timer key is added, renamed or removed; `src/Canopy_Profiling.hpp` is not edited. Existing `CANOPY_SCOPED_TIMER(TIMER_M2L_KERNEL)` scopes keep covering every M2L launch. | `opt_profile.py compare` matches keys against the baseline; a moved scope changes what the metric measures. | `git diff 5c0363b..HEAD -- src/Canopy_Profiling.hpp` is empty; every `parallel_for` labelled `M2L_*` sits inside a `TIMER_M2L_KERNEL` scope (by reading). |
| No fence is removed that follows enqueued device work in the M2L path. Only a fence with nothing enqueued since the previous fence may be skipped. | Removing a working fence moves the wait into `dn_post_m2l` and shrinks `m2l_kernel` without saving time. | Every removed or conditional `Kokkos::fence()` in the diff is guarded by a host-side count proving no launch preceded it (by reading). |
| Kernels capture by value: copy members into locals before `KOKKOS_LAMBDA`, as `run_m2l_fused` does (`:3142-3144`). No `KOKKOS_CLASS_LAMBDA`, no implicit `this`. A function holding a device lambda is public (CUDA extended-lambda rule, `:1474-1476`). | A captured `this` faults on HIP and passes on SERIAL. | `git diff` has no `KOKKOS_CLASS_LAMBDA` and no `_`-prefixed member name inside a lambda body. |
| No `#ifdef KOKKOS_ENABLE_*` in `src/`. Kernels use `Kokkos::` math. | One source for every backend. | `git diff -- src/ \| grep -E 'KOKKOS_ENABLE_(HIP\|CUDA\|SERIAL\|OPENMP)'` is empty. |
| No View allocation inside `execute()` or any `run_m2l_*`. Fallback CSRs are allocated in `build_interaction_list_device`, labelled `m2l_fb_ns_*` / `m2l_fb_sh_*`; accumulators are team scratch. | Per-solve allocation is a hot-path defect; labels attribute memory in profiles. | `git diff` adds no `Kokkos::View<...>(` construction inside `run_m2l_*` or `execute` (by reading); every new View has a string label. |
| Memory spaces: fallback CSRs are `Kokkos::View<int*, memory_space>`; their per-depth offsets are host `std::vector<int>`, as `_m2l_sh_csr_depth_offsets` is. | Host offsets let the sweep skip empty launches without a device read. | By reading the member declarations. |
| Accumulation: per pair into team scratch through the basis's own `atomic_add`; into `_locals` once per target with a plain `+=`, valid because each target has exactly one team per launch and launches on the default instance are ordered. | Explicit reduction rule (`kokkos-mpi-cmake.md`). | By reading; T2's negative check (dropped flush) fails `m2lPathsAgreeAndCost`. |
| Interfaces: the new fallback runner is `run_m2l_fallback(csr_targets, csr_offsets, csr_sources, target_index_lo, target_index_hi)`, the same parameter order as `run_m2l_fused` minus `csr_op_idx`. No `_at_depth`-style variants. | Overload/one-verb rule; mirrors the fused path a reader already knows. | `grep -n 'run_m2l_fallback' src/Canopy_DownwardSweep.hpp`. |
| No new MPI call, no `MPI_COMM_WORLD` in `src/`. | Library code takes the communicator; these optimizations are on-node. | `git diff -- src/ \| grep -E 'MPI_'` is empty. |
| Correctness gates never loosen: no tolerance in `tests/` changes, no file under `tests/data/` changes. A test whose expectation the optimization breaks is a stop, recorded in the log. | `LaplaceSolve` pins SERIAL bit patterns; regenerating them would hide a change in arithmetic. | `git diff 5c0363b..HEAD -- tests/data` empty; `git diff -- tests/ \| grep -E 'TOL\|tol'` shows no changed value. |
| New code builds without warnings under the project flags. | `kokkos-mpi-cmake.md`. | `grep -E 'warning:' <build log> \| grep -E 'DownwardSweep\|LaplaceKernel'` is empty. |
| Comments state units, ownership and why; present tense only; no "previously", "no longer", "used to". | `CLAUDE.md` general guidelines. | `git diff \| grep -iE 'previously\|no longer\|used to\|is gone'` is empty. |
| Correctness runs go through ctest in a flux batch script under `<clone>/scripts/tuolumne/opt_m2l_kernel/`, modelled on `scripts/tuolumne/run_ctest_cheap_sweep.flux`: SERIAL regex `'^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$'`, then HIP regex `'^Canopy_Test_(<stems>)_MPI_HIP_np_[1-4]$'` with the GPU-aware-MPI exports of systems/tuolumne/claude.md §4, plus non-MPI stems as `'^Canopy_Test_(<stems>)_(SERIAL\|HIP)$'`. `GLIBC_TUNABLES` exported. 1 node, `-q pdebug`, `--bank=unm`, 40 m. | `CLAUDE.md` "Tests" (anchored regexes); HIP MPI tests register at np 1-4 only. | The log's command lines match these regexes. |
| Profiling runs go through `<clone>/scripts/tuolumne/opt_m2l_kernel/run_m2l_profile.flux` (written in T1j) from a staged directory, never the live build tree. | A queued job outlives rebuilds. | The job log's provenance block echoes the staged `COMMIT`. |

### Deliberate deviations

- **O-FB does not build operators for fallback pairs.** The README entry also
  lists grouping fallback pairs into a transient operator table evaluated by the
  fused kernel. That path runs through the key classification and operator
  cache, which `opt-ilist-build` owns, and for `LaplaceKernel` the range guard
  `|dd| > 6` is a precision bound (`src/Canopy_LaplaceKernel.hpp:689-701`), so
  its refused pairs cannot simply be keyed. O-FB keeps per-pair `m2l_translate`
  arithmetic, bit-identical per pair to today.
- **O-FB adds no fallback timer key** (see Approach).
- **The nonshared fallback moves before the per-depth loop.** This reorders
  floating-point additions into nonshared locals that have fallback pairs. Totals
  are unchanged; bits may change on any run that has fallback pairs.

## Current state

- `run_m2l_fallback_at_depth(depth)` (`:3259-3299`) launches
  `TeamPolicy(n_fb, AUTO)` labelled `M2L_fallback`, one team per pair, over the
  depth's slice `[_m2l_fallback_offsets_host[d], [d+1])` of
  `_m2l_fallback_targets` / `_m2l_fallback_sources` (members `:973-984`), and
  `m2l_translate` atomically adds into the `_locals(target, :, :)` subview. The
  table is per depth only, mixing shared and nonshared targets, in
  pair-iteration order. Its only caller is `run_m2l_at_depth` (`:3247`).
- The table is built in the stage-5 block `:2914-2998` under
  `TIMER_ILIST_S5_FALLBACK_TABLE`; `_m2l_fallback_count_per_active_depth` feeds
  `total_fallback_pair_count()` (`:1215-1221`). Pairs with a target depth
  outside `[0, _max_depth]` are dropped there and counted separately
  (`_m2l_fallback_pairs_depth_dropped`, `:907-941`).
- `m2l_interaction_list()` (`:1272-1297`) exposes `fallback_targets`,
  `fallback_sources`, `fallback_offsets`; its only reader is
  `tests/tstDownwardSweep.hpp:1599-1622` (`expectSameInteractionList`), which
  compares a hash-path and a dense-path sweep field by field.
- Fallback correctness coverage: `CartesianTaylorSolve.m2lPathsAgreeAndCost`
  (`tests/tstCartesianTaylorSolve.hpp:1153-1250,1377`) runs the same solve at
  column cap 0, where every pair takes the fallback, and at the default cap, and
  requires potentials and gradients to agree within `CTS_PATH_DEV_TOL =
  6.55e-15` (`:1143`), and every pair to be a fallback pair at cap 0. It also
  prints `[c1-m2l]` per-pair costs. `MultiSolve.M2L_BinEdge_Fallback`
  (`tests/tstMultiSolve.hpp:2059-2112`) runs Laplace with range-guard refusals and
  checks against direct sum plus the reason-sum identity.
  `cartesian_taylor.m2l_fused_vs_fallback` checks per-pair bit identity of
  `m2l_core` and `m2l_translate` (basis-level; unaffected here).
  `FarFieldContract` drives `MonopoleBasis`, whose `m2l_translate` has the same
  `L_target_out` contract.
- `LaplaceSolve` compares SERIAL locals, operator-table and key hashes against
  `tests/data` (`tests/tstLaplaceSolve.hpp:22-41`); it is the bit-for-bit gate for
  any change to the Laplace M2L.
- `run_m2l_fused` zero-fills `m2l_scratch_bytes(NComps)` bytes of team scratch
  byte by byte, then calls `m2l_pre_cell` / `m2l_core` per CSR source and
  `m2l_post_cell` once (`:3131-3204`). `Kokkos::AUTO` picks the team size.
- No kernel-level profile of any M2L kernel exists. Existing numbers are the
  1 ms-resolution timers and the `[c1-m2l]` per-pair costs
  (`tasks/tree-opt-progress-log.md`, C1).
- The profiling suite scripts are untracked files in the main checkout,
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/`,
  so the clone does not have them; tasks call them by that absolute path. The
  baseline is `/p/lustre5/stewartj/Canopy/opt_baseline/runs`.

## Progress log

Consult [`opt-m2l-kernel-progress-log.md`](opt-m2l-kernel-progress-log.md)
before implementing a task, changing a signature, or reopening a question this
design treats as settled. It holds the measured numbers (T1's profile tables
above all) and the reasoning behind each decision.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1j — build, stage and submit the kernel-level M2L profile — **NOT STARTED**

**Depends on:** none.
**Fill in:** new `scripts/tuolumne/opt_m2l_kernel/run_m2l_profile.flux` and
`scripts/tuolumne/opt_m2l_kernel/stage_m2l_profile.sh` in the clone.
**Submits:** `run_m2l_profile.flux <stage> <out> all counters`; 1 node ×
60 min, `-q pdebug`, `--bank=unm`; expected run time 35-45 min (estimate: four
traced driver runs of 1-3 min each, three `LaplaceSolve` HIP runs under 1 min,
and rocprof-compute's multi-pass replay of three kernels, about 10 passes each);
staged directory `/p/lustre5/stewartj/Canopy/opt_m2l-kernel/t1_stage_<sha>`;
output `/p/lustre5/stewartj/Canopy/opt_m2l-kernel/t1_<sha>/`.
**Removes:** nothing.
**Reference:** `scripts/tuolumne/opt_profile/run_opt_profile.flux` (env block,
`launch` helper, done markers `^### CANOPY_SCALING done` and `^REPLAY_DONE`),
`scripts/tuolumne/opt_profile/stage_opt_profile.sh` (staging and `COMMIT`),
`scripts/tuolumne/run_laplace_solve_profile.flux` (the R3 instrument);
`rocprofv3 --help` (`--kernel-trace`, `--kokkos-trace`, `--stats`,
`--output-format csv`, `-d`), `rocprof-compute profile --help`.
**Do:**
1. Create the clone if absent, configure `build-tuolumne/` with
   `run_cmake_tuolumne.sh`, and build `scaling_breakdown scaling_breakdown_ct
   maintain_replay Canopy_Test_LaplaceSolve_MPI_HIP`.
2. Build `Canopy_Test_LaplaceSolve_MPI_HIP` at `00f64ec` and at `49a88de`, each
   from `git -C /g/g20/stewartj/research-bridges/canopy-dev/Canopy archive <sha>`
   unpacked under `/p/lustre5/stewartj/Canopy/opt_m2l-kernel/t1_src_<sha>/`,
   configured with the HEAD `run_cmake_tuolumne.sh` arguments.
3. Make `/p/lustre5/stewartj/Canopy/opt_m2l-kernel/replay_dense_3/` holding
   symlinks to `positions_2001.f64`..`positions_2003.f64` of
   `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`.
4. `stage_m2l_profile.sh` copies the three drivers and the three
   `LaplaceSolve` binaries (named by commit) into `<stage>/bin`, the
   `LaplaceSolve` data dir each binary was compiled against, and writes
   `<stage>/COMMIT` from the clone's `git rev-parse HEAD` and `DIRTY` as
   `stage_opt_profile.sh` does.
5. `run_m2l_profile.flux <stage> <out> <cases> [counters]` echoes a
   provenance block (job ID, `COMMIT`, binary md5s), exports the env of
   `run_opt_profile.flux`, and for each case runs `rocprofv3 --kernel-trace
   --kokkos-trace --stats --output-format csv -d <out>/<case>` around the
   launch. Cases: `lap01` (`scaling_breakdown -N 500000 -l shared -s 1 -r 1
   -w 1`, np 1), `ct04` (`scaling_breakdown_ct -N 500000 -l strong -s 1 -r 1
   -w 1`, np 4), `rep_exact01` and `rep_adm01` (`maintain_replay` on
   `replay_dense_3/`, np 1, the second with the suite's `ADM` flags),
   `lsolve` (the three `LaplaceSolve` HIP binaries, np 1). With `counters`, it
   also runs `rocprof-compute profile` filtered to the `M2L_fused` kernel for
   `lap01` and `ct04`, to `M2L_fallback` for `rep_exact01`, and to `M2L_fused`
   for each `lsolve` binary. Each case is judged by its done marker, as in
   `run_opt_profile.flux`; the script ends with `### m2l profile status=<0|1>`.
6. Submit; put the job ID on the log's `**Jobs:**` line.
**Exit criterion:** the build log for every named target has no `warning:` in
`Canopy_DownwardSweep.hpp` or `Canopy_LaplaceKernel.hpp`; the script declares
`--nodes=1`, `--exclusive`, `--time-limit=60m`, `-q pdebug`, `--bank=unm`;
`<stage>/COMMIT` exists and `<stage>/bin` holds six executables; `flux batch`
returned a job ID, recorded in the log.

### T1 — read the profile and settle O-FB, O-LA and O-BI — **NOT STARTED**

**Depends on:** T1j.
**Fill in:** the progress log; `tasks/opt-m2l-kernel.md` T3 and T4 through
`design-doc-writer`.
**Removes:** nothing.
**Reference:** T1j's output directory; baseline timers in
`/p/lustre5/stewartj/Canopy/opt_baseline/runs/<config>.log`.
**Do:**
1. From the kernel traces, tabulate per solve (`warmA` for `lap01`/`ct04`,
   each `solve` level for `rep_*`): number of dispatches and summed duration of
   `M2L_fused` and `M2L_fallback`; the idle time between consecutive M2L-path
   dispatches inside one solve; workgroup size, arch VGPR count, scratch (spill)
   bytes and LDS bytes of each M2L kernel. Cross-check the summed kernel time
   against `m2l_kernel` from the same log.
2. Answer for O-FB: the `M2L_fallback` share of `m2l_kernel` on `rep_exact01`
   and `rep_adm01`; the workgroup size `AUTO` chose; whether it spills; the
   number of distinct fallback targets, from the dispatch grid sizes. These are
   T2's before-figures.
3. Answer for O-LA: at `ct04`, how much of `m2l_kernel` is (a) the
   `run_m2l_all` dispatch's kernel time, (b) the per-depth dispatches, (c) gaps
   and fences with nothing running. State which of launch overhead, idle
   fences, or a league too small to fill the APU (dispatch grid against
   228 CUs and the occupancy rocprof-compute reports) explains the per-pair cost
   rising with np.
4. Answer for O-BI: `M2L_fused` summed duration, VGPRs, spills, LDS and
   occupancy for `LaplaceSolve` HIP at `00f64ec`, `49a88de` and HEAD. A HIP
   regression exists if `49a88de` is at least 5 % slower than `00f64ec`; name
   the counter that differs.
5. Apply the go/no-go rules and refine T3 and T4 through `design-doc-writer`:
   T3 goes ahead only if (b)+(c) is at least 5 % of `ct04`'s warm
   `m2l_kernel`, or the cause is a league or team shape that T3 can change
   within its constraints; otherwise T3 is closed as "not implemented" with the
   numbers. T4 goes ahead only if step 4 finds a HIP regression; otherwise
   closed the same way. Each surviving task gets concrete **Do** steps naming the
   change. Its metric does not change.
**Exit criterion:** the log's `## T1` section contains the step-1 table for
all five cases and an explicit go/no-go line for T3 and T4 with the number it
rests on; T3 and T4 in this document have no **Additional information needed**
field left, or are marked closed with that number. If the job's last line is not
`### m2l profile status=0`, the failing case is fixed and resubmitted (handed to
the controller in an automated loop).

### T2 — batch the M2L fallback by target (O-FB) — **NOT STARTED**

**Depends on:** T1.
**Fill in:** `src/Canopy_DownwardSweep.hpp`: the fallback members (`:973-984`),
the stage-5 fallback-table block (`:2914-2998`), `m2l_interaction_list_type`
and `m2l_interaction_list()` (`:1272-1297`), the member clear at `:1655-1658`,
`run_m2l_all` (`:3205-3225`), `run_m2l_at_depth` (`:3227-3249`), the
declaration block (`:1466-1482`), and the comment at `:2794-2801`;
`src/Canopy_FarFieldContract.hpp:40-43` (comment naming the fallback runner);
`tests/tstDownwardSweep.hpp:1620-1622`; comments naming the per-pair runner at
`tests/tstMultiSolve.hpp:2126-2129` and `tests/tstCartesianTaylor.hpp:1103-1110`
(which describes the sweep's fallback as one team per pair). New `scripts/tuolumne/opt_m2l_kernel/run_ctest_t2.flux`.
**Removes:** `run_m2l_fallback_at_depth` (declaration `:1466-1467`, definition
`:3251-3299`); members `_m2l_fallback_targets`, `_m2l_fallback_sources`,
`_m2l_fallback_offsets_host`; `m2l_interaction_list_type::fallback_targets`,
`fallback_sources`, `fallback_offsets`; every comment naming them.
**Reference:** `run_m2l_fused` (`:3131-3204`) for the team/scratch pattern;
stage-5 shared/nonshared CSR assembly (`:2812-2912`) for the target-major layout
and depth offsets; `m2l_translate` contracts (Current state).
**Do:**
1. Replace the per-depth table with two target-major CSRs built from the
   fallback pairs in the stage-5 block: `_m2l_fb_ns_targets/_offsets/_sources`
   (nonshared targets, all depths) and `_m2l_fb_sh_targets/_offsets/_sources`
   plus host `_m2l_fb_sh_depth_offsets` (shared targets, sorted by depth), each
   target's sources in pair-iteration order. Keep
   `_m2l_fallback_count_per_active_depth` exactly as now (per target depth,
   both kinds), so `total_fallback_pair_count()` and the reason-sum identity are
   unchanged, and keep the depth-out-of-range drop and its counter.
2. Add public `run_m2l_fallback(csr_targets, csr_offsets, csr_sources,
   target_index_lo, target_index_hi)`: copy views to locals; `TeamPolicy(n,
   team_size)` labelled `M2L_fallback` with team scratch for a
   `Kokkos::View<coeff_type**, Kokkos::LayoutRight, scratch_memory_space,
   Unmanaged>` of `(num_coeffs_per_cell, num_comp_slots)`; zero-fill with
   `coeff_type()`, barrier, per source compute `dx, dy, dz` as source center
   minus target center and call `KernelType::m2l_translate(team, multipoles,
   source, dx, dy, dz, src half_width, target half_width, aux, acc)`, barrier,
   then `TeamThreadRange` over the accumulator adding into `locals(target, i,
   s)`. Return early when the range is empty.
3. `run_m2l_all()` calls `run_m2l_fallback` on the whole nonshared CSR after
   the fused launch, before its fence. `run_m2l_at_depth(d)` calls it on the
   depth-`d` shared slice in place of `run_m2l_fallback_at_depth`.
4. Team size: run the in-session check (step 6) once with `Kokkos::AUTO` and
   once with `team_size = min(64, policy.team_size_max(...))`; keep the faster
   on `rep_exact01`, record both, and say in a comment on the policy why.
5. Update `m2l_interaction_list_type` to expose the new CSRs and
   `expectSameInteractionList` to compare them field by field.
6. In-session check (under 20 min, waited on): `stage_m2l_profile.sh` then
   `flux batch run_m2l_profile.flux <stage> <out> rep_exact01,rep_adm01,ct04`.
   `M2L_fallback` summed time per solve against T1's; `M2L_fallback` absent
   from `ct04`.
7. Commit with prefix `opt(m2l-fallback):`.
**Exit criterion:** in one `run_ctest_t2.flux` job,
`ctest --output-on-failure -R '^Canopy_Test_(CartesianTaylorSolve|MultiSolve|DownwardSweep|FarFieldContract|LaplaceSolve)_MPI_SERIAL_np_[1-6]$'`
and the same stems with `_MPI_HIP_np_[1-4]$` both report 100 % passed (the
`DownwardSweep.testIdempotentExecution` and `SingleSolve` Known Issues are not
in this set); `[c1-paths]` lines show `max_pot_dev` and `max_grad_dev` at or
below `6.55e-15`; T2's trace shows fewer `M2L_fallback` dispatches per solve on
`rep_exact01` than T1 recorded and none on `ct04`. Failure direction: with the
flush in step 2 commented out locally (not committed),
`Canopy_Test_CartesianTaylorSolve_MPI_SERIAL_np_1` fails at
`m2lPathsAgreeAndCost` with "disagree beyond the measured deviation"; the log
quotes the line.

### T3 — cut per-depth launch and fence cost in the M2L path (O-LA) — **NOT STARTED**

**Depends on:** T1, T2.
**Fill in:** `src/Canopy_DownwardSweep.hpp` `run_m2l_all`, `run_m2l_at_depth`,
and the M2L part of `execute()` (`:3689-3722`); new
`scripts/tuolumne/opt_m2l_kernel/run_ctest_t3.flux`. T1 refines this list.
**Removes:** whatever T1's refinement names; nothing otherwise.
**Reference:** Approach, "The M2L launch structure"; T1's step-3 table.
**Do:** coarse until T1. The candidate within this design's constraints is
skipping `run_m2l_at_depth(d)`'s timer scope and fence when the depth has no
shared targets and no shared fallback targets (both known on the host from
`_m2l_sh_csr_depth_offsets` and `_m2l_fb_sh_depth_offsets`). Changing the
`run_m2l_all` launch shape for small leagues is allowed only if it leaves the
`M2L_fused` dispatch on `lap01` unchanged (same workgroup size, summed duration
within 1 %). Restructuring the per-depth loop, or moving shared-target M2L
across the Allreduce, is out of scope (`opt-sweep-comm`). In-session check:
`run_m2l_profile.flux ... ct04,lap01,rep_exact01`. Commit prefix
`opt(m2l-launch):`.
**Additional information needed:** which of T1 step 3's (a)/(b)/(c) dominates
at `ct04`, and whether the per-pair rise with np is underfill rather than
launch cost. T1 answers both and either makes these steps concrete or closes
the task.
**Exit criterion:** if closed by T1, the log's `## T3` section repeats T1's
number and nothing is committed. Otherwise: one `run_ctest_t3.flux` job passes
`'^Canopy_Test_(DownwardSweep|MultiSolve|CartesianTaylorSolve|LaplaceSolve)_MPI_SERIAL_np_[1-6]$'`
and the same stems at `_MPI_HIP_np_[1-4]$`, `LaplaceSolve`'s SERIAL hashes
unchanged (fence placement cannot change arithmetic); the in-session trace shows
the per-solve M2L-path time at `ct04` below T1's and `lap01`'s `M2L_fused`
within 1 % of T1's. Failure direction: with the fence after a nonempty shared
launch removed locally, the conventions check "no fence is removed that follows
enqueued work" names it, and the trace shows `dn_post_m2l` growing by the time
`m2l_kernel` lost; the log records both numbers.

### T4 — recover the Laplace fused M2L kernel time on HIP (O-BI) — **NOT STARTED**

**Depends on:** T1, T3.
**Fill in:** `src/Canopy_LaplaceKernel.hpp` `m2l_core`, `m2l_post_cell`,
`m2l_scratch_bytes` and the accumulator typedef (`:320-340`, `:1034-1200`);
`run_m2l_fused` only if T1 puts the cause there; new
`scripts/tuolumne/opt_m2l_kernel/run_ctest_t4.flux`. T1 refines this list.
**Removes:** whatever T1's refinement names; nothing otherwise.
**Reference:** `00f64ec:src/Canopy_DownwardSweep.hpp` around its `M2L_fused`
kernel (line 1512 there), the pre-move inline contraction; T1's step-4 table;
`tasks/abstract-solver-backend-progress-log.md` T3 "R3" (the two variants
already tried: word-granular zero-fill, raw pointers in place of the unmanaged
accumulator views; neither recovered the time on SERIAL).
**Do:** coarse until T1. The change must keep the Laplace M2L bit-identical on
SERIAL (`LaplaceSolve` hashes) and keep `m2l_scratch_bytes` `constexpr`
(`tasks/abstract-solver-backend-progress-log.md:1068`). If it edits
`run_m2l_fused`, the in-session trace must show `ct04`'s `M2L_fused` summed
duration within 1 % of T1's, or the task stops and records why. In-session
check: `run_m2l_profile.flux ... lsolve,lap01,ct04`. Commit prefix
`opt(m2l-core):`.
**Additional information needed:** whether a HIP regression exists between
`00f64ec` and `49a88de`, and which kernel resource (VGPRs, spills, LDS,
occupancy, instruction count) differs. T1 answers both and either makes these
steps concrete or closes the task.
**Exit criterion:** if closed by T1, the log's `## T4` section repeats T1's
number and nothing is committed. Otherwise: one `run_ctest_t4.flux` job passes
`'^Canopy_Test_(LaplaceKernel)_(SERIAL|HIP)$'`,
`'^Canopy_Test_(LaplaceSolve|MultiSolve|DownwardSweep|FarFieldContract)_MPI_SERIAL_np_[1-6]$'`
and the MPI stems at `_MPI_HIP_np_[1-4]$`, with `LaplaceSolve` SERIAL hashes
matching `tests/data`; the in-session trace shows `lap01` and `lsolve` HEAD
`M2L_fused` faster than T1's figures. Failure direction: the `LaplaceSolve`
hash gate fails on a deliberate reassociation (swap two terms of the `m2l_core`
accumulation locally, not committed) with a locals-hash mismatch, which the log
quotes, showing the gate would catch an arithmetic change.

### T5j — build, stage and submit the optimization profiling suite — **NOT STARTED**

**Depends on:** T2, T3, T4.
**Fill in:** nothing in the repository.
**Submits:**
`/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/run_opt_profile.flux`
with no extra args; 4 nodes × 60 min, `-q pdebug`, `--bank=unm` (declared in the
script); expected run time 35-45 min (`scripts/tuolumne/opt_profile/README.md`,
"The configurations"); staged directory
`/p/lustre5/stewartj/Canopy/opt_m2l-kernel/stage_<sha>`; output
`/p/lustre5/stewartj/Canopy/opt_m2l-kernel/runs_<sha>`; job log in
`/p/lustre5/stewartj/Canopy/opt_logs/`.
**Removes:** nothing.
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Running it on a
branch".
**Do:**
1. In the clone, configure `build-tuolumne/` with `run_cmake_tuolumne.sh` if it
   does not exist; `make -j 32 scaling_breakdown scaling_breakdown_ct
   maintain_replay`.
2. `SHA=$(git rev-parse --short HEAD)`;
   `.../opt_profile/stage_opt_profile.sh build-tuolumne
   /p/lustre5/stewartj/Canopy/opt_m2l-kernel/stage_$SHA`. The `DIRTY` file
   must be empty.
3. `flux batch .../opt_profile/run_opt_profile.flux
   /p/lustre5/stewartj/Canopy/opt_m2l-kernel/stage_$SHA
   /p/lustre5/stewartj/Canopy/opt_m2l-kernel/runs_$SHA`.
**Exit criterion:** the three drivers built with no `warning:` in the changed
files; `stage_<sha>/COMMIT` names the clone's HEAD and `stage_<sha>/DIRTY` is
empty; `flux batch` returned a job ID, recorded on the log's `**Jobs:**` line.

### T5 — judge each optimization against the baseline and close the README entries — **NOT STARTED**

**Depends on:** T5j.
**Fill in:** `README.md` "Future Optimizations" entries "Batch the per-pair M2L
fallback on the device", "Per-pair launch cost of the HIP M2L kernel", "Recover
the M2L kernel time lost behind the basis interface" only; `git revert` of
rejected optimizations; the progress log.
**Removes:** the README entry of every kept optimization; the commits of every
rejected one (by revert).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule".
**Do:**
1. Confirm the job log ends `### suite status=0` and the baseline has all twelve
   `<config>.log`.
2. Run, with `P=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/opt_profile.py`,
   `B=/p/lustre5/stewartj/Canopy/opt_baseline/runs`,
   `D=/p/lustre5/stewartj/Canopy/opt_m2l-kernel`:
   `python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv --metric
   'rep_*:solve:m2l_kernel' --metric 'ct_np04,ct_np16:warmA:m2l_kernel'
   --metric 'lap_np01:warmA:m2l_kernel'`. Pass only the metrics of
   optimizations that were implemented (T3/T4 closed by T1 have none).
3. From the CSV, list every row with `key == drv_call_wall` whose improvement is
   -5 % or worse. Each is explained in the log; a kept optimization whose code
   it runs through is rejected.
4. KEEP (≥ 5 %, no attributable `drv_call_wall` regression): delete its README
   entry. REJECT: `git revert` its commits (`git log --grep='^opt(m2l-<name>):'`,
   newest first), resolving any conflict in favour of the kept optimizations;
   leave its README entry and add one sentence: the metric, its measured
   improvement and the job ID. A task closed by T1 gets the same one sentence
   with T1's number and job ID.
5. If anything was reverted, rerun the union of the kept tasks' ctest gates
   (SERIAL np 1-6, HIP np 1-4) on the final tree in one flux job.
6. Commit the README change and any reverts; record every metric's base, new
   and improvement, the `drv_call_wall` check, and the decisions in the log.
**Exit criterion:** the log's `## T5` section shows the `compare` output with
one KEEP/REJECT per implemented optimization and the `drv_call_wall` rows;
`git log --oneline 5c0363b..HEAD` contains a revert for every REJECT and none
for a KEEP; `README.md` lacks the entry of every KEEP and carries a one-sentence
measured result with a job ID in every other one of the three; step 5's ctest
job, if run, passes 100 %. A metric that `compare` reports missing (a config
whose launch failed) blocks the verdict for that optimization: fix and resubmit
through T5j rather than judging on partial data.

## Known risks

**R1 — `00f64ec` or `49a88de` is gone.** Both are unreachable from any ref in the
main checkout and can be pruned by `git gc`. Presents as `git archive` failing
in T1j. Then O-BI has no before-figure on HIP: T1 closes T4 with that reason
unless an earlier build of `Canopy_Test_LaplaceSolve_MPI_HIP` from that era is
found.

**R2 — the pre-move tree does not configure with HEAD's cmake arguments.**
`00f64ec`'s `run_cmake_tuolumne.sh` lacks the HIP rank options. Presents as a
configure error or no `Canopy_Test_LaplaceSolve_MPI_HIP` target. The binary is
run directly by `flux run`, so the ctest options do not matter; drop the two
`Canopy_TEST_*_HIP` arguments for that tree.

**R3 — T2 changes SERIAL bits on a test that has fallback pairs.** Moving the
nonshared fallback before the loop reorders additions. If `LaplaceSolve`'s hash
gate fails after T2, check its `[m2l-fallback-reason]`/`total_fallback_pair_count`
output: nonzero fallback means the reorder is the cause, and the task stops and
records it for the user rather than regenerating `tests/data`. Zero fallback
means T2 broke something else.

**R4 — T2 is slower.** One team per target serializes a target's fallback
sources, and the redundant per-thread operator build inside `m2l_translate` is
unchanged. If many pairs share few targets, the per-target loop can lose to one
team per pair. T2's in-session trace shows it as a longer `M2L_fallback`; T1's
distinct-target count predicts it. Then T2 records the numbers and the final
suite rejects it; do not compensate by touching basis code.

**R5 — a metric moves for a reason outside its optimization.** Run-to-run
variance on HIP, or one of this design's tasks acting on another's configs
(T3 touching the fused launch).
Presents as a KEEP or REJECT within a few points of 5 %. The `m2l_kernel`
metrics here are kernel time, not communication, so the 15 % comm variance
does not apply; if a verdict sits within 2 points of the threshold, submit a
second suite run through T5j and judge on both before reverting.

**R6 — `m2l_kernel` and kernel time disagree.** The timer brackets launches and
a fence with `MPI_Wtime`; the trace gives kernel durations. If they differ by
more than launch and fence overhead, something else runs inside the scope.
T1's cross-check in step 1 distinguishes this from a profiler artifact.

**R7 — rocprof-compute cannot attribute the Kokkos lambda.** Kernel names are
mangled lambda types; `--kokkos-trace` renames dispatches in the trace, but
counter collection may need a regex on the mangled name. Presents as an empty
counter set. Filter on the kernel's mangled-name substring from the trace CSV.

**R8 — a revert conflicts.** T3 and T4 land after T2 in overlapping functions.
Presents as `git revert` stopping. Resolve keeping the kept optimizations'
code, rebuild, and run step 5's ctest job; record the resolution in the log.
