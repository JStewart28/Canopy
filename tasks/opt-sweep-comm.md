# Sweep communication: shared-cell copies and the upward exchange timer

**Status:** NOT STARTED

## Problem

Both sweeps run a collective over the **shared cells** at every depth: the
cells with `depth <= replication_depth && !is_leaf`, which every rank holds
(`CommunicationPlan::build_vertical_plans`,
`src/Canopy_CommunicationPlan.hpp:894-899`, and the indexed twin at
`:1214-1220`). Shared cells are a property of the tree, not of the rank count:
they exist at np 1 too, but only at np ≥ 2 does their Allreduce sum anything
other than one rank's values.

**Downward sweep.** `DownwardSweep::execute`
(`src/Canopy_DownwardSweep.hpp:3646-3730`) loops over every depth
(`:3700-3720`) and calls:

- `snapshot_shared_locals_at_depth` (`:3355-3406`), under the level-2 timer
  `dn_pre_m2l`. At **every** depth it mirrors all of `_device_cells` to the
  host (`:3369`) to find the shared cells at that depth. Where there are any,
  it mirrors all of `_locals` to the host (`:3390-3391`) to copy out a few
  cells' coefficients into `_shared_snapshot_buf`.
- `allreduce_shared_locals_at_depth` (`:3408-3479`), first in the level-2
  timer `dn_post_m2l`. It mirrors all of `_locals` to the host again
  (`:3432-3433`), packs `current − snapshot` into a host `std::vector`, runs
  `MPI_Allreduce` (timer `m2l_allreduce`, `:3454-3460`), writes
  `snapshot + sum` into the host mirror and copies **all** of `_locals` back
  to the device (`:3478`).

Each shared depth therefore moves $3 \cdot n_{cells} \cdot N_t \cdot N_{slots}$
coefficients across the host–device boundary to read and write
$n_{shared} \cdot N_t \cdot N_{slots}$ of them, and every depth mirrors the
whole cell array. On the 8M-particle weak np 16 runs (median of reps 1–3,
warm A, from `/p/lustre5/stewartj/Canopy/scaling_weak_np16/driver.f3eL7uhWVh6F.log`
and `scaling_ct_weak_np16/driver.f3eLGEoJfzx7.log`):

| ms (mean / max over ranks) | Laplace P = 6 | Cartesian-Taylor p = 2 |
|---|---|---|
| `dn_pre_m2l` | 200.5 / 336.9 | 60.0 / 92.6 |
| `dn_post_m2l` | 1045.1 / 1249.0 | 122.0 / 166.0 |
| of which `m2l_allreduce` | 540.6 / 792.7 | 76.8 / 126.6 |
| of which `l2l_comm` | 120.8 / 226.6 | 22.2 / 33.3 |
| `downward_total` | 1731.1 / 1781.8 | 238.6 / 254.6 |
| `drv_call_wall` | 1956.6 / 1959.8 | 354.3 / 354.8 |

The Allreduce carries a few hundred cells' coefficients, so most of
`m2l_allreduce` is ranks waiting for the slowest rank's host copies.

**Upward sweep.** `UpwardSweep::exchange_multipoles_at_depth`
(`src/Canopy_UpwardSweep.hpp:546-689`) runs at every depth
(`execute`, `:707`, `:712`). Its shared-cell Allreduce already packs and
unpacks on the device and hands device pointers to `MPI_Allreduce`
(`:571-633`), timed as `m2m_allreduce` around the call only. The rest is
untimed: a mirror of all of `_device_cells` at every depth (`:556-557`), host
filtering of the shared keys and of the M2M plan's sends and receives into
per-peer `std::map`s with a sort (`:557-566`, `:637-683`), three device View
allocations and an index upload per shared depth (`:579-598`), and the
coalesced point-to-point exchange (`detail::coalesced_view_exchange`,
`:685-688`). The figures recover all of it as one remainder,
`upward_total − p2m − m2m − m2m_allreduce` (`figures/phases_extended.json`,
last row): 44.7 ms of a 354 ms Cartesian-Taylor warm A call above, 57 ms of
1957 ms for Laplace. Without a timer on the coalesced exchange, host work and
communication cannot be told apart.

**End state.**

- `m2m_comm` is a level-1 timer key around the upward coalesced exchange,
  printed in the `UpwardSweep::execute()` table and in every
  `scaling_breakdown` / `maintain_replay` `CANOPY_TIMER` dump.
- The downward shared-cell snapshot, delta pack, and unpack run as device
  kernels over a per-depth shared-cell index list that is built once per
  `setup()`. No `_locals` or `_device_cells` mirror remains in the two
  functions. The Allreduce takes device buffers, like the upward one. Results
  are bit-identical to the host version.
- If the T3 measurement warrants it, the upward exchange's per-depth host work
  is cached the same way (T4).
- Each optimization is kept or reverted by the acceptance rule of
  `scripts/tuolumne/opt_profile/README.md`, measured against the fixed
  baseline.

**Out of scope.**

- `DownwardSweep::exchange_locals_after_l2l_at_depth` (`:3481-3576`, timer
  `l2l_comm`) mirrors all of `_device_cells` and rebuilds per-peer maps at
  every depth too. It is inside `dn_post_m2l` and so inside T2's metric, but
  no task here changes it. T3 records its numbers.
- `DownwardSweep::exchange_multipoles_for_m2l` (`m2l_comm`), the M2L kernels,
  the interaction-list build and every setup path other than one dirty-flag
  line per sweep belong to sibling designs (see Approach).
- `figures/phases_extended.json` and the committed figures are not
  regenerated.

## Approach

All work happens in the clone
`/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-sweep-comm`, branch
`opt/sweep-comm`, created from `develop` at `5c0363b`. `$CLONE` below names
that path; `$MAIN` names `/g/g20/stewartj/research-bridges/canopy-dev/Canopy`.
The profiling suite (`$MAIN/scripts/tuolumne/opt_profile/`) is not in
`5c0363b`, so every task runs those three scripts from `$MAIN` by absolute
path. `stage_opt_profile.sh` reads the commit from the git checkout that
contains the build directory it is given, so passing `$CLONE/build-tuolumne`
records the clone's commit.

Three things are measured and judged separately:

1. **The `m2m_comm` timer (T1)** is instrumentation, not an optimization. It
   is **exempt from the 5 % acceptance rule** and is kept regardless of what
   the suite shows. Its `README.md` Future Optimizations entry ("A timer for
   the upward multipole exchange") is deleted in T1.
2. **O1, device gather/scatter of the shared-cell locals (T2).** Target
   metric:

   `lap_w16,ct_w16:warmA:dn_pre_m2l+dn_post_m2l`

   `dn_pre_m2l` is exactly the snapshot (plus, on a call after `setup()`, the
   list build). `dn_post_m2l` is the Allreduce with its copies, plus L2L and
   `l2l_comm`, which T2 does not change. Warm A is the state with no
   interaction-list build or setup in it. The weak np 16 configs are where the
   suite has the most shared-cell cost. The metric is mostly communication
   wait, so the second-run rule applies (T3, T5).
3. **O2, cached upward exchange setup (T4, conditional).** Target metric:

   `lap_w16,ct_w16:warmA:upward_total`

   T4 is done only if T3 measures the untimed upward remainder at 5 % or more
   of `drv_call_wall` (see T3).

Each optimization lands in its own commits, which touch nothing the other
optimization or the timer touches except where stated, so `git revert` of
one leaves the others intact. The progress log names every task's commits.

### How O1 works

A new member function `build_shared_cell_lists(comm_plan)` walks
`comm_plan.m2m_plan().shared_cells` in its stored order (the order every
rank's list has today, so the Allreduce buffers line up), looks each key up in
`*_key_to_cell_idx`, and groups the cell indices by depth from **one** host
mirror of `_device_cells`. It stores:

- `_d_shared_cells`: `View<int*, memory_space>`, the indices concatenated in
  depth order;
- `_shared_offset_at_depth`: `std::vector<int>` of size `_max_depth + 2`, so
  depth `d`'s cells are `[off[d], off[d+1])` and
  $n_{shared}(d)$ = `off[d+1] − off[d]`;
- three `View<coeff_type*, memory_space>` buffers (`_d_shared_snapshot`,
  `_d_shared_send`, `_d_shared_recv`), each sized
  $\max_d n_{shared}(d) \cdot$ `shared_slots_per_cell`;
- `_d_shared_slot_marks`: `View<int*, memory_space>` of the same slot count,
  zero-initialized.

It runs when `_shared_lists_dirty` is set, or when `&comm_plan` differs from
the plan the lists were built against (`_shared_lists_plan`). `setup()` sets
`_shared_lists_dirty = true` for **both** `TopologyChange` values. That is one
line, and it is the only change to `setup()`. `execute()` calls it once, before
the depth loop, inside its own `CANOPY_SCOPED_TIMER_DETAILED(TIMER_DN_PRE_M2L)`
scope. A shared key missing from `*_key_to_cell_idx` throws
`std::runtime_error` naming the key. The current code skips such a key
silently (`:3374-3375`). With a cached list, a missing key means the plan and
the sweep's tree disagree, and skipping it would desynchronize the Allreduce
buffers across ranks.

Per depth, with $n = n_{shared}(d)$ read on the host:

- `snapshot_shared_locals_at_depth(d)`: return if $n = 0$. Otherwise one
  `MDRangePolicy<Rank<2>>` kernel over `(i, ci)` in
  $[0, n) \times [0,$ `coeffs_per_cell`$)$, with an inner loop over
  `(c, st)`. It writes `snap(shared_slot(i, ci, c, st)) = locals(cidx, ci,
  c * S + st)`, where `cidx = d_shared(off + i)`. Then one tally kernel, then
  `Kokkos::fence()`.
- `allreduce_shared_locals_at_depth(d)`: return if $n = 0$. Otherwise a pack
  kernel of the same shape, `send(k) = locals(...) − snap(k)`, and a tally.
  Then `Kokkos::fence()`, and `MPI_Allreduce(send.data(), recv.data(),
  scalars_per_coeff * n * shared_slots_per_cell, mpi_scalar, MPI_SUM, _comm)`
  under the existing `m2l_allreduce` timer. Then an unpack kernel,
  `locals(...) = snap(k) + recv(k)`, a tally, and `Kokkos::fence()`.

These are the same per-element expressions, in the same slot layout and
Allreduce order, as `:3445-3447` and `:3472-3473`. The result is therefore
bit-identical to the host version on every backend.

**Slot coverage (R6 counters).** `tests/tstFarFieldContract.hpp:746-760`
asserts, at every rank count, that each of the three passes writes every slot
in $[0, n \cdot$ `shared_slots_per_cell`$)$ exactly once. The counters keep
their accessors and meanings (`:1451-1459`). Counting moves to the device:

- Each pass kernel, for each slot `k` it writes, does
  `Kokkos::atomic_inc(&marks(k))` when `0 <= k < total`, and otherwise
  increments the device counter for aliased slots.
- The tally kernel (`RangePolicy` over `[0, total)`) adds `marks(k)` to that
  pass's write counter, adds 1 to unwritten if `marks(k) == 0`, adds
  `marks(k) − 1` to aliased if `marks(k) > 1`, and resets `marks(k) = 0`.
  It uses atomics into `_d_shared_counters`, a `View<long long[5],
  memory_space>` ordered snapshot writes, pack writes, unpack writes,
  aliased, unwritten.
- `_shared_slot_expected` stays a host `long long`, incremented by `total` per
  shared depth.
- `execute()` zeroes the device counters with one `Kokkos::deep_copy` where
  it zeroes the host ones today (`:3671-3678`).
- Each accessor `deep_copy`s `_d_shared_counters` into a host array and
  returns its entry.

### Parallel work

Six sibling designs are implemented concurrently in their own clones against
the same baseline:

- **`opt-m2l-kernel`** edits `DownwardSweep::execute`'s per-depth loop
  (`run_m2l_at_depth` launches and fences). This design changes only the two
  call lines at `:3705` and `:3715`, plus one new scoped block before the
  loop.
- **`opt-admissible-maintain`** edits sweep `setup()` paths and may build its
  own per-setup lists. This design adds one dirty-flag line to
  `DownwardSweep::setup` (and T4 one to `UpwardSweep::setup`), and builds its
  lists lazily in `execute()` so that a skipped `setup()` on a kept tree
  leaves them valid.
- **`opt-ilist-build`** edits the interaction-list build and its members. The
  shared lists have their own flag, not `_interaction_list_dirty`, and their
  own members, next to the shared-cell members at `:1018-1069`.
- **`opt-exact-maintain`** edits `CommunicationPlan`, which this design only
  reads (`m2m_plan().shared_cells`).
- **`opt-basis-math`** and **`opt-solve-modes`** do not touch the shared-cell
  path.
- `src/Canopy_Profiling.hpp` may gain constants from siblings too. T1 adds one
  constant and one table row.

Keep every diff inside the functions named in each task's **Fill in**.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Timer keys are `static constexpr const char* TIMER_<NAME> = "<name>"` in `src/Canopy_Profiling.hpp`, used only through the constant | One spelling for registry, tables and parsers | `git diff` shows no `"m2m_comm"` literal outside `Canopy_Profiling.hpp` |
| `m2m_comm` is level 1 (`CANOPY_SCOPED_TIMER`), like `m2l_comm` | The suite and figures read level-1 keys at every profiling level | grep `TIMER_M2M_COMM` in `Canopy_UpwardSweep.hpp`: one `CANOPY_SCOPED_TIMER` |
| Every timed scope ends on a fence or a synchronizing call | Unfenced device work is billed to the next timer (`figures/CLAUDE.md`, "Timer fencing") | by reading: each new timed scope or new kernel sequence ends in `Kokkos::fence()` or `MPI_Allreduce` |
| No backend `#ifdef` | One source for SERIAL and HIP | `git diff \| grep -n KOKKOS_ENABLE_` empty |
| Kernels use `KOKKOS_LAMBDA` and capture only locals: copy members (`_locals`, `_d_shared_cells`, buffers, marks, counters, `coeffs_per_cell`, `NCompSlots`, `sets_per_component`) into `const`/`auto` locals first; never `this` | Implicit `this` is a host pointer on HIP | by reading: no `_`-prefixed member name inside a lambda body; grep `KOKKOS_CLASS_LAMBDA\|\[=\]\|\[&\]` in the diff is empty |
| Kernels live in public member functions | HIP/CUDA forbid extended lambdas in private members (comment on `run_m2l_fused`, `Canopy_DownwardSweep.hpp:1469-1476`) | by reading |
| `shared_slot` is the only slot map, `KOKKOS_INLINE_FUNCTION static`, called by all three pass kernels | R6: pack and unpack must agree by construction | grep `shared_slot(` in the diff: the three kernels and nothing computes a slot otherwise |
| State the memory space of every new View: all shared-cell Views are in `memory_space`; no `create_mirror_view*`/`deep_copy` of `_locals` or `_device_cells` inside `snapshot_shared_locals_at_depth` or `allreduce_shared_locals_at_depth` | Removing those transfers is the optimization | grep `create_mirror\|deep_copy` in those two function bodies: none |
| Views are allocated only in `build_shared_cell_lists` (dirty path), never per depth or per solve, and every one carries a label | No allocation in hot paths; attributable in Kokkos tools | grep `View<` constructors in the diff: only inside `build_shared_cell_lists`, each with a string label |
| `MPI_Allreduce` gets device pointers (GPU-aware MPI), after `Kokkos::fence()`; no host staging | Matches the upward M2M Allreduce (`Canopy_UpwardSweep.hpp:613-621`); HIP runs need `MPICH_GPU_SUPPORT_ENABLED=1` | by reading: a fence precedes the call; the HIP ctest script exports the variable |
| The Allreduce runs iff the host count $n_{shared}(d) > 0$, which is identical on every rank; no rank-dependent return precedes it | Every rank calls every collective, in the same order | by reading |
| Library code uses `_comm`, never `MPI_COMM_WORLD` | Communicator-agnostic library | `git diff src \| grep MPI_COMM_WORLD` empty |
| Per-slot arithmetic is `send = locals − snap` and `locals = snap + recv`, in the current slot layout | Bit-identity with the host version | `LaplaceSolve.bitForBitArtifacts` passes (SERIAL np 1–2) |
| Shared-slot coverage accessors keep their signatures and meanings | `tests/tstFarFieldContract.hpp:746-786` asserts them unchanged | `git diff tests/` touches only the comment at `tstFarFieldContract.hpp:739` |
| Failures are loud: a shared key missing from the cell map throws `std::runtime_error` naming the key | A silently skipped key desynchronizes the Allreduce buffers | by reading `build_shared_cell_lists` |
| One optimization per commit set; T1 (timer), T2 (O1) and T4 (O2) never share a commit; acceptance-rule edits to `README.md` are their own commits | `git revert` of one optimization must leave the rest | `git log --stat` per task's `**Commits:**` |
| `README.md` edits only to this design's two Future Optimizations entries ("A timer for the upward multipole exchange", "Copy only the shared cells' locals around the M2L Allreduce") | Sibling designs edit the same file | `git diff README.md` hunks lie inside those entries |
| Build only the targets a task names; never a bare `make` | `CLAUDE.md`, Builds | by reading the log's build commands |
| ctest selection is anchored: `'^Canopy_Test_(…)_MPI_SERIAL_np_[1-6]$'` and `'^Canopy_Test_(…)_MPI_HIP_np_[1-4]$'` | Unanchored stems pull in neighbours (`CLAUDE.md`, Tests) | by reading the job script |
| Comments say what the code does now; units and memory spaces on new member declarations | `CLAUDE.md`, General guidelines | grep the diff for `used to\|previously\|no longer\|old ` |
| New code builds warning-free with the project's flags | Toolchain rule | the build log of each task shows no new warning in touched files |

### Deliberate deviations

- **The snapshot/delta form stays.** Zeroing the shared cells before M2L and
  adding the inherited value back afterwards would remove the snapshot pass.
  It would also change each sum's rounding, which breaks
  `LaplaceSolve.bitForBitArtifacts`. O1 keeps `send = current − snapshot` so
  that it is a pure data-movement change.
- **Slot-coverage counting stays on in every build** and costs one tally
  kernel per pass. It is the only check on the slot map
  (`tstFarFieldContract.hpp:726-760`), and the tests run the same build the
  suite profiles. Its cost is inside T2's metric, so the acceptance rule
  measures it.
- **`m2m_comm` wraps only the `detail::coalesced_view_exchange` call**
  (`Canopy_UpwardSweep.hpp:685-688`). `m2l_comm` wraps the whole of
  `exchange_multipoles_for_m2l`, host maps included (`Canopy_DownwardSweep.hpp:3043`).
  The narrower scope is what separates communication from the host loops that
  T4 targets. `coalesced_view_exchange` ends in `Kokkos::fence()`
  (`src/Canopy_MpiCoalescedExchange.hpp:304`). When a depth has no
  point-to-point traffic, the function returns at `:661-662` before the call,
  so the key is absent at np 1.
- **`figures/phases_extended.json` is unchanged.** `m2m_comm` is nested
  inside `upward_total` and is not subtracted by the
  "Upward multipole exchange (untimed)" row, so no time is counted twice, and
  the committed figures come from runs that have no `m2m_comm` key. T1
  updates the two figure docs that describe that bar and the nesting.
- **The shared lists have their own dirty flag**, set by every `setup()`,
  instead of reusing `_interaction_list_dirty`. That keeps them independent of
  the interaction-list code that `opt-ilist-build` and `opt-m2l-kernel`
  change. Rebuilding on every `setup()` costs one `_device_cells` mirror per
  maintenance call, against one per depth per solve today.

## Current state

- `5c0363b` (`develop`): everything in Problem is as cited. The clone and
  `$CLONE/build-tuolumne` may not exist yet. The first task that builds
  creates the build directory with `run_cmake_tuolumne.sh` (profiling level 2,
  testing and examples on).
- The baseline is being produced under
  `/p/lustre5/stewartj/Canopy/opt_baseline/` (flux job in `JOBID`). Its
  `runs/` must hold the twelve `<config>.log` files before T3 can compare.
  Never write under `opt_baseline/`.
- Timer keys in logs use the names in `src/Canopy_Profiling.hpp:96-124` (for
  example `dn_pre_m2l`, `dn_post_m2l`, `m2l_allreduce`, `upward_total`,
  `m2m_allreduce`), plus the driver's `drv_call_wall`.
- No `m2m_comm` key exists. The upward exchange's host work and
  point-to-point exchange are visible only as the remainder above.
- Tests that cover the changed code: `FarFieldContract` (shared-locals values
  against a host reference and the slot-coverage counters),
  `DownwardSweep`, `UpwardSweep`, `LaplaceSolve` (`bitForBitArtifacts`
  compares hashes of internal FMM artifacts on SERIAL np 1–2),
  `CartesianTaylorSolve` and `MultiSolve`. All are `MPI` stems: SERIAL
  registers np 1–6 and HIP np 1–4 (`run_cmake_tuolumne.sh`).
  `DownwardSweep.testIdempotentExecution`'s locals half is vacuous on SERIAL
  (README Known Issues), so do not rely on it. `SingleSolve` and `P2P` are
  excluded (README Known Issues).
- ctest on Tuolumne runs inside a flux batch script, as
  `$MAIN/scripts/tuolumne/run_ctest_cheap_sweep.flux` does: SERIAL first, then
  HIP with the GPU-aware MPICH variables exported, copying
  `Testing/Temporary/LastTest.log` after each. That five-stem script ran in
  12 minutes (SERIAL 9, HIP 3; job `f3poCCe65nnj`).

## Progress log

Consult [`opt-sweep-comm-progress-log.md`](opt-sweep-comm-progress-log.md)
before implementing a task, changing a signature, or reopening a question this
design treats as settled. It holds the commits, job IDs and measured numbers
for each task.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1 — `m2m_comm` timer around the upward coalesced exchange — **NOT STARTED**

**Depends on:** none

**Fill in:**

- `src/Canopy_Profiling.hpp`: add
  `TIMER_M2M_COMM = "m2m_comm"` after `TIMER_M2M_ALLREDUCE` (`:106`), and the
  row `{ "M2M comm (all depths)", TIMER_M2M_COMM, 1 }` after the
  `"M2M Allreduce"` row in `upward_phase_entries()` (`:284-293`).
- `src/Canopy_UpwardSweep.hpp` `exchange_multipoles_at_depth`: wrap the
  `detail::coalesced_view_exchange(...)` call (`:685-688`) in a block with
  `CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_M2M_COMM )`.
- `figures/CLAUDE.md`, "Phase sets and nesting": the `upward_total` bullet
  becomes "contains `p2m`, `m2m`, `m2m_allreduce`, `m2m_comm` (the coalesced
  point-to-point exchange) and the untimed host loops of
  `exchange_multipoles_at_depth`".
- `figures/README.md:44-47` (the "Upward multipole exchange (untimed)"
  bullet): replace "None of it has its own timer." with a sentence saying that
  the runs plotted here have no `m2m_comm` key, so the bar includes the
  coalesced exchange, and that in a run with `m2m_comm` that key is the
  point-to-point part of the bar.
- `README.md`: delete the "A timer for the upward multipole exchange" entry
  (`:774-784`).
- New `$CLONE/scripts/tuolumne/run_ctest_sweep_comm.flux`: a copy of
  `run_ctest_cheap_sweep.flux` with `CANOPY_SRC=$CLONE` and the stem
  alternation taken from `$1` (for example `UpwardSweep|MultiSolve`), applied
  to both anchored regexes. Its LastTest copies are named
  `ctest-sweep-comm-{serial,hip}.<jobid>.LastTest.log`. 1 node, 40 m, pdebug,
  bank `unm`, output to `$CLONE/build-tuolumne/{{name}}.{{jobid}}.log`.
- New `$CLONE/scripts/tuolumne/run_m2m_comm_smoke.flux`: 1 node, 15 m,
  pdebug, bank `unm`. Exports the section-4 HIP environment of
  `systems/tuolumne/claude.md` and the static-TLS workaround. Runs
  `$CLONE/build-tuolumne/examples/05_scaling_breakdown/scaling_breakdown
  -N 200000 -l smoke -r 1 -w 0 -s 1 -L all` at `--ntasks=1` and at
  `--ntasks=4`, with `--gpus-per-task=1 --cores-per-task=8`, into
  `smoke_np1.log` and `smoke_np4.log` in the build directory.

**Removes:** the README entry named above, and the sentence "None of it has
its own timer." in `figures/README.md`.

**Reference:** `m2l_comm`'s constant, table row and level
(`Canopy_Profiling.hpp:110`, `:299`); the upward table
(`:284-293`); timer nesting rules (`figures/CLAUDE.md`, "Phase sets and
nesting").

**Do:**

1. Configure `$CLONE/build-tuolumne` if it is absent: `mkdir`, `cd`, then
   `$CLONE/run_cmake_tuolumne.sh` after activating the spack environment.
2. Make the edits.
3. Run `make -j 32 Canopy_Test_UpwardSweep_MPI_SERIAL
   Canopy_Test_UpwardSweep_MPI_HIP Canopy_Test_MultiSolve_MPI_SERIAL
   Canopy_Test_MultiSolve_MPI_HIP scaling_breakdown`.
4. `flux batch run_ctest_sweep_comm.flux 'UpwardSweep|MultiSolve'` and
   `flux batch run_m2m_comm_smoke.flux`. Both are expected to finish within
   20 minutes, so wait for them.
5. Commit everything as one commit
   (`feat(profiling): T1 m2m_comm timer around the upward coalesced exchange`).

**Exit criterion:**

- (a) The build is clean.
- (b) The ctest job's log shows `100% tests passed` for both
  `'^Canopy_Test_(UpwardSweep|MultiSolve)_MPI_SERIAL_np_[1-6]$'` and
  `'^Canopy_Test_(UpwardSweep|MultiSolve)_MPI_HIP_np_[1-4]$'`.
- (c) `smoke_np4.log` has a `CANOPY_TIMER … state=warmA … key=m2m_comm` line
  with `max_s > 0`, whose `mean_s` is below that state's `upward_total`
  `mean_s`. Its library table (rep 0, `-L all`) prints an
  "M2M comm (all depths)" row.
- (d) In the failure direction, `smoke_np1.log` has no `key=m2m_comm` line,
  because no depth has point-to-point M2M traffic at np 1. That shows the
  timer covers the exchange and nothing around it.
- (e) `grep -n "timer for the upward multipole" README.md` is empty.

---

### T2 — Device gather/scatter of the shared-cell locals (O1) — **NOT STARTED**

**Depends on:** T1 (for the ctest script and build directory only; the code
is independent)

**Fill in:** `src/Canopy_DownwardSweep.hpp`:

- **Members** (next to `:1018-1069`): `_d_shared_cells`,
  `_shared_offset_at_depth`, `_d_shared_snapshot`, `_d_shared_send`,
  `_d_shared_recv`, `_d_shared_slot_marks`, `_d_shared_counters`,
  `bool _shared_lists_dirty = true`, and
  `const CommunicationPlan<MemorySpace, ExecutionSpace>* _shared_lists_plan =
  nullptr`. Each declaration states its memory space and its extent.
- **`shared_slot`** (`:1424-1428`): add `KOKKOS_INLINE_FUNCTION`. In its
  comment block (`:1390-1423`), describe the three device kernels that call
  it. "Host-only: all three loops run on host" and the sentence about running
  counters go.
- **Coverage comment** (`:1431-1450`): state device-side counting. The last
  sentence about host-side cost goes.
- **Accessors** (`:1451-1459`): read `_d_shared_counters` through a host
  `deep_copy`. `shared_slot_expected()` is unchanged.
- **New public `build_shared_cell_lists(const CommunicationPlan&)`**, declared
  beside the two functions below with a comment giving its trigger and its
  outputs.
- **`snapshot_shared_locals_at_depth` and `allreduce_shared_locals_at_depth`**:
  declarations (`:1498-1512`) and definitions (`:3355-3479`) become
  `(int depth)`.
- **`setup()`**: one line, `_shared_lists_dirty = true;`, placed before the
  `TopologyChange::None` early return (`:1632-1633`).
- **`execute()`** (`:3646-3730`):
  - replace the host-counter zeroing (`:3671-3678`) with
    `_shared_slot_expected = 0` and a device `deep_copy` of zeros;
  - add a `CANOPY_SCOPED_TIMER_DETAILED(TIMER_DN_PRE_M2L)` block that calls
    `build_shared_cell_lists( comm_plan )` before the depth loop;
  - change the two calls at `:3705` and `:3715` to `(d)`.
- `tests/tstFarFieldContract.hpp:739`: the comment's
  `_shared_snapshot_buf` becomes `_d_shared_snapshot`.

**Removes:** `_shared_snapshot_indices`, `_shared_snapshot_buf`,
`_shared_slot_marks` (host), `_shared_snapshot_writes`, `_shared_pack_writes`,
`_shared_unpack_writes`, `_shared_slot_aliased`, `_shared_slot_unwritten`
(host counters), `note_shared_slot`, `tally_shared_slots` and their comments
(`:1018-1069`). It also removes, in the two functions, the
`create_mirror_view_and_copy` of `_device_cells` and of `_locals`, the host
`sendbuf`/`recvbuf` vectors, the `Kokkos::deep_copy( _locals, h_locals )`,
the `comm_plan` parameter, and `(void)comm_plan;`.

**Callers of the changed signatures:**

- `snapshot_shared_locals_at_depth` and `allreduce_shared_locals_at_depth`:
  only `execute()` at `:3705` and `:3715`.
- `tests/tstFarFieldContract.hpp:120` and `:225` name them in comments only;
  the names are unchanged.
- The six coverage accessors: `tests/tstFarFieldContract.hpp:746-786`, with
  signatures unchanged.

**Reference:** current semantics `:3355-3479`; the device pack/unpack and
GPU-aware Allreduce precedent `src/Canopy_UpwardSweep.hpp:571-633`; slot
layout `:1390-1428`; Approach, "How O1 works".

**Do:**

1. Implement as in Approach.
2. Run `make -j 32` on `Canopy_Test_{FarFieldContract,DownwardSweep,LaplaceSolve,CartesianTaylorSolve,MultiSolve}_MPI_{SERIAL,HIP}`
   (ten targets, spelled out).
3. `flux batch run_ctest_sweep_comm.flux
   'FarFieldContract|DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve'`.
   It is estimated at about 15 minutes, from the 12-minute five-stem run in
   Current state, so wait for it.
4. Failure-direction check, not committed: in the pack kernel, change the
   inner set bound to `st < sets_per_component - 1`. Rebuild only
   `Canopy_Test_FarFieldContract_MPI_SERIAL` and run
   `'^Canopy_Test_FarFieldContract_MPI_SERIAL_np_2$'` in a short batch job
   (FarFieldContract's basis has `sets_per_component = 2`). Restore the bound,
   rebuild that target, and confirm `git diff --quiet src`.
5. Commit as one commit
   (`perf(sweep-comm): T2 device gather/scatter of shared-cell locals`).

**Exit criterion:**

- (a) The build is clean.
- (b) The ctest job shows `100% tests passed` for
  `'^Canopy_Test_(FarFieldContract|DownwardSweep|LaplaceSolve|CartesianTaylorSolve|MultiSolve)_MPI_SERIAL_np_[1-6]$'`
  and for the same stems at `_MPI_HIP_np_[1-4]$`. This includes
  `LaplaceSolve.bitForBitArtifacts` (bit-identity) and the six
  `FarFieldContract` coverage assertions at every rank count.
- (c) In the mutated run, `FarFieldContract` fails at np 2 with "the
  Allreduce pack did not cover the slot range exactly once" and
  `slot_unwritten` > 0 in its `[far-field-contract]` line, which shows the
  device counters detect a short pass.
- (d) `grep -n "create_mirror\|h_locals\|h_dc" ` over the bodies of
  `snapshot_shared_locals_at_depth` and `allreduce_shared_locals_at_depth`
  is empty.

---

### T3j — Build, stage and submit the profiling suite for T1 + T2 — **NOT STARTED**

**Depends on:** T1, T2

**Fill in:** nothing in the source tree. Commands only.

**Submits:**

- **Script:** `$MAIN/scripts/tuolumne/opt_profile/run_opt_profile.flux`.
- **Resources:** 4 nodes, 60 m, queue pdebug, bank `unm`.
- **Expected run time:** 35–45 minutes, from
  `scripts/tuolumne/opt_profile/README.md` ("The configurations").
- **Staged directory:** `/p/lustre5/stewartj/Canopy/opt_sweep-comm/stage_<sha>`.
- **Output:** `/p/lustre5/stewartj/Canopy/opt_sweep-comm/runs_<sha>`. The job
  log is under `/p/lustre5/stewartj/Canopy/opt_logs/`.

**Removes:** nothing

**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Running it on a
branch"; `stage_opt_profile.sh`.

**Do:**

1. `git -C $CLONE status --porcelain -- src examples` must be empty, and
   `HEAD` must contain the T1 and T2 commits.
2. Configure `$CLONE/build-tuolumne` with `run_cmake_tuolumne.sh` if it is
   absent.
3. Run `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`
   in it.
4. Run:

   ```bash
   D=/p/lustre5/stewartj/Canopy/opt_sweep-comm; SHA=$(git -C $CLONE rev-parse --short HEAD)
   $MAIN/scripts/tuolumne/opt_profile/stage_opt_profile.sh $CLONE/build-tuolumne $D/stage_$SHA
   flux batch $MAIN/scripts/tuolumne/opt_profile/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA
   ```

   Pass no extra arguments.

**Exit criterion:**

- (a) The three drivers build clean.
- (b) `$D/stage_$SHA/COMMIT` equals `git -C $CLONE rev-parse HEAD`, and
  `$D/stage_$SHA/DIRTY` is empty.
- (c) `flux batch` printed a job ID, and the log's `**Jobs:**` line records
  it with the script, the stage directory and the output directory.

---

### T3 — Judge O1 against the baseline; record `m2m_comm`; decide T4 — **NOT STARTED**

**Depends on:** T3j

**Fill in:**

- `README.md`, the "Copy only the shared cells' locals around the M2L
  Allreduce" entry (`:854-867`), per the verdict.
- `git revert` of T2's commits, if rejected.

**Removes:** on a final KEEP, that README entry. On a final REJECT, T2's
commits, by revert.

**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and
"The acceptance rule".

**Do:**

1. Confirm the job log ends `### suite status=0`, and that
   `/p/lustre5/stewartj/Canopy/opt_baseline/runs/` holds the twelve logs. If
   it does not, stop and record that the baseline is not ready.
2. Run:

   ```bash
   P=$MAIN/scripts/tuolumne/opt_profile/opt_profile.py
   B=/p/lustre5/stewartj/Canopy/opt_baseline/runs
   python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv \
       --metric 'lap_w16,ct_w16:warmA:dn_pre_m2l+dn_post_m2l'
   python3 $P summary $D/runs_$SHA --csv $D/summary_$SHA.csv
   ```

3. Let $I$ be the metric's improvement.
   - $I \ge 10\%$: KEEP, final. Delete the README entry in its own commit.
   - $I < 0\%$: REJECT, final. `git revert` T2's commits. Then add one
     sentence to the README entry giving $I$, the metric and the flux job
     ID, in its own commit.
   - $0\% \le I < 10\%$: provisional, because the metric is
     communication-dominated (README, last rule). Make no README or revert
     change; T5j reruns the suite.
4. In the CSV, check every `drv_call_wall` row. A row with
   `improvement_pct <= -5` at any config and state is explained in the log.
   Such a regression makes O1's verdict provisional (T5j reruns), because
   whole calls vary by up to 48 % between reps (`figures/README.md`). If it
   persists in T5, O1 is rejected.
5. Record, for `lap_w16` and `ct_w16` warm A, from the summary's
   `median_mean_s`:
   - `m2m_comm`;
   - the remainder
     $R$ = `upward_total` − `p2m` − `m2m` − `m2m_allreduce` − `m2m_comm`;
   - `l2l_comm`;
   - `drv_call_wall`.
6. Decide T4. It proceeds if $R \ge 0.05 \cdot$ `drv_call_wall` at either
   config. Otherwise mark T4 **DONE** with a `**Met.**` paragraph stating the
   numbers and that no change was warranted.

**Exit criterion:**

- (a) The log has the compare output verbatim, the verdict for O1 (KEEP,
  REJECT or provisional) and its job ID.
- (b) The `drv_call_wall` check is recorded, with every row at ≤ −5 % listed.
- (c) The table from step 5 and the T4 decision are recorded.
- (d) `git log` and `README.md` match the verdict: entry deleted (KEEP);
  revert commit(s) plus a one-sentence measured result in the entry (REJECT);
  or neither (provisional).

---

### T4 — Cache the upward exchange's per-depth host work (O2, coarse, conditional) — **NOT STARTED**

**Depends on:** T3

**Fill in:** `src/Canopy_UpwardSweep.hpp`:

- `exchange_multipoles_at_depth` (`:546-689`);
- a new `_m2m_lists_dirty` flag set in `setup()` (`:288-413`), next to
  members at `:248`;
- one lazily built per-depth structure:
  - the shared-cell index View, as in O1;
  - persistent `m2m_allreduce` send and receive buffers sized for the
    largest depth;
  - the per-depth `sends_by_peer` / `recvs_by_peer` cell-index lists that
    `coalesced_view_exchange` takes.

**Removes:** the per-depth `create_mirror_view_and_copy` of `_device_cells`
(`:556-557`). It also removes the per-depth `m2m_allreduce_idx/send/recv`
allocations and upload (`:579-598`), and the per-depth host map building and
sorting (`:557-566`, `:637-683`), which move to the lazy build.

**Reference:** O1's `build_shared_cell_lists` (T2); the sort-by-`MortonKey`
order that pack and unpack rely on (`:664-680`).

**Additional information needed:**

- How $R$ splits among the cell mirror, the map building and the
  allocations. T4's first step answers this with temporary level-2 timers,
  removed before commit and recorded in the log. If one part dominates, T4
  may cache only that part.
- Whether `coalesced_view_exchange`'s `std::map<int, std::vector<int>>`
  interface (`src/Canopy_MpiCoalescedExchange.hpp:98-110`) re-uploads the
  index lists on every call (`:157-165`). If it does, caching the maps alone
  leaves that cost. Changing that function would also change the downward
  `m2l_comm` and `l2l_comm` callers (`Canopy_DownwardSweep.hpp:3095`,
  `:3572`), which is beyond this task. Record the finding and stop at the
  upward side.
- Whether `opt-admissible-maintain` has changed `UpwardSweep::setup` call
  sites (`Canopy_Solver.hpp:1009`, `:1057`, `:1101`). The flag must be set on
  every path where the comm plan or the cell list changes.

**Exit criterion:**

- (a) The targets
  `Canopy_Test_{UpwardSweep,FarFieldContract,LaplaceSolve,CartesianTaylorSolve,MultiSolve}_MPI_{SERIAL,HIP}`
  build clean.
- (b) `run_ctest_sweep_comm.flux
  'UpwardSweep|FarFieldContract|LaplaceSolve|CartesianTaylorSolve|MultiSolve'`
  shows `100% tests passed` at SERIAL np 1–6 and HIP np 1–4, including
  `UpwardSweep.testRootMultipoleMatchesDirectP2MMultiRank*` and
  `LaplaceSolve.bitForBitArtifacts`.
- (c) In the failure direction, a temporary edit that reverses the sort in
  the cached send lists only makes `UpwardSweep` or `LaplaceSolve` fail at
  SERIAL np 2. The log records the run, and `git diff --quiet src` holds
  afterwards.
- (d) T4 is one commit
  (`perf(sweep-comm): T4 cache the upward exchange per-depth host work`),
  touching only `src/Canopy_UpwardSweep.hpp`.

---

### T5j — Second suite run (O2, and O1 if provisional) — **NOT STARTED**

**Depends on:** T3, T4

**Fill in:** commands only, as T3j.

**Submits:**

- Same script, resources and expected run time as T3j.
- **Staged directory:** `/p/lustre5/stewartj/Canopy/opt_sweep-comm/stage_<sha>`.
- **Output:** `/p/lustre5/stewartj/Canopy/opt_sweep-comm/runs_<sha>`, at the
  new `HEAD`.

**Removes:** nothing

**Reference:** T3j.

**Do:**

1. If T4 made no commit and T3 left O1's verdict final, there is nothing to
   measure. Record that in the log and mark T5j and T5 **DONE** with
   `**Met.**` paragraphs that say so.
2. Otherwise, T3j's steps 1–4 at the current `HEAD`.

**Exit criterion:** as T3j (a)–(c), or the step-1 record.

---

### T5 — Final verdicts — **NOT STARTED**

**Depends on:** T5j

**Fill in:**

- `README.md`, O1's entry if T3 left it provisional.
- `git revert` of rejected commits.

**Removes:** as T3, per verdict.

**Reference:** T3.

**Do:**

1. Run `compare` against the baseline with
   `--metric 'lap_w16,ct_w16:warmA:dn_pre_m2l+dn_post_m2l'` and, if T4
   committed, `--metric 'lap_w16,ct_w16:warmA:upward_total'`.
2. If O1 was provisional, its final improvement is the mean of T3's and T5's
   values. KEEP if that mean is at least 5 %, else REJECT, with T3 step 3's
   README and revert actions.
3. O2 is judged by its single value (its metric is mostly host work):
   - KEEP if it is at least 5 %, and record it in the log;
   - REJECT otherwise: `git revert` T4's commit and record the value and job
     ID in the log. O2 has no README entry.
4. Repeat T3 step 4's `drv_call_wall` check. A regression of 5 % or more in
   both runs rejects the optimization whose code it is in.

**Exit criterion:**

- (a) The log has both compare outputs, each optimization's final verdict
  with its value and job ID, and the `drv_call_wall` check.
- (b) `git log` and `README.md` match every verdict: a kept optimization's
  entry deleted, a rejected one's commits reverted and its entry (O1 only)
  carrying one sentence of measured result and the job ID.

## Known risks

**R1 — GPU-aware MPI not enabled for a HIP run.**
- *What goes wrong:* O1 hands device pointers to `MPI_Allreduce`, as the
  upward M2M Allreduce already does.
- *How it presents:* without `MPICH_GPU_SUPPORT_ENABLED=1`, HIP tests crash
  or return garbage at np ≥ 2 in `allreduce_shared_locals_at_depth`, while
  SERIAL passes.
- *How to tell it apart:* the upward `UpwardSweep` HIP tests fail the same
  way in the same job. A slot-map bug fails on SERIAL too.
- *What to do:* export the variable in the ctest script's HIP section.

**R2 — Stale shared lists.**
- *What goes wrong:* the comm plan or tree changes without a
  `DownwardSweep::setup()`, for example on a sibling's new kept path.
- *How it presents:* shared-cell locals are wrong only on solves after a
  maintenance call: `MultiSolve` fails after steps while cold solves pass, and
  the coverage counters still pass.
- *How to tell it apart:* a slot-map defect fails `FarFieldContract`'s
  counters and cold solves.
- *What to do:* set `_shared_lists_dirty` on the new path. The plan-address
  check does not catch a plan rebuilt in place.

**R3 — Communication noise in the metric.**
- *What goes wrong:* `dn_post_m2l` holds `m2l_allreduce` and `l2l_comm`, which
  vary ±15 % or more between reps.
- *How it presents:* a verdict near 5 %.
- *What to do:* the provisional band and T5's second run exist for this. Do
  not rerun until a run passes.

**R4 — Tally kernels cost more than expected on HIP.**
- *What goes wrong:* launch overhead of about 10 µs × 3 passes × 2 kernels ×
  shared depths.
- *How it presents:* `dn_pre_m2l` that does not fall at np 1 configs.
- *How to tell it apart:* compare `lap_np01` `dn_pre_m2l` in the compare CSV.
  A large residual there is kernel launch cost, not copies.
- *What to do:* record it. Removing the counters is a correctness-coverage
  decision outside this design.

**R5 — Pre-existing test failures.**
- *What goes wrong:* a gate stem fails for a reason the change did not
  introduce.
- *What to do:* check README Known Issues. Rebuild that target at `5c0363b`
  in a separate build directory and rerun the failing ctest entry. Record it
  in Known Issues if it reproduces there. Do not loosen a tolerance.

**R6 — Baseline not finished when T3 runs.**
- *How it presents:* `compare` exits with "no <config>.log files" or
  "missing" errors.
- *What to do:* wait for job `$(cat /p/lustre5/stewartj/Canopy/opt_baseline/JOBID)`.
  Never produce a substitute baseline.

**R7 — Multi-node exit segfault.**
- *How it presents:* `np16` and `w16` launches exit rc 139 after their done
  marker (README Known Issues).
- *What to do:* the suite judges by the marker. Only a missing marker is a
  failure.

**R8 — Merge conflicts with siblings.**
- *Where:* `execute()`'s depth loop (`opt-m2l-kernel`), `setup()`
  (`opt-admissible-maintain`) and `Canopy_Profiling.hpp`.
- *Why they are small:* the edits are confined to the lines listed in each
  task. Resolve by keeping both sides. No task here reorders the loop body.
