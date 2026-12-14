# Solve work trim: a gradient-only solve, and the demanded-key count

**Status:** NOT STARTED

## Problem

`Solver::solve` evaluates outputs its main consumer does not use. Beatnik's
far-field adapter (`beatnik/src/Beatnik_FarFieldInterface.hpp`) runs
`NComps = 3` solves and reads only `gradient()` for both physical evaluations,
the Birkhoff-Rott velocity (`Contraction::Curl`) and the Riesz scalar
(`Contraction::Trace`). Each solve still allocates and zeroes the potential
(`src/Canopy_Solver.hpp:447-449`), accumulates `phi[c] += qj * inv_r` for every
near pair in P2P (`src/Canopy_P2P.hpp:1220-1236`, `:1328-1380`), and stores the
L2P potential (`src/Canopy_DownwardSweep.hpp:4369-4370`). The only selector is
`bool compute_gradient`, which can drop the gradient and never the potential.
Beatnik reads the potential only through `FarFieldSolver::evaluatePotential`
(`Beatnik_FarFieldInterface.hpp:723-746`), a fidelity measurement path whose
one caller is `Beatnik_Test_FmmScan` (`beatnik/tests/regression_tests/Beatnik_Test_FmmScan.cpp:834`).
That path needs the potential alone.

End state:
- `Solver::solve` takes `Canopy::SolveOutputs` (`Potential`, `Gradient`,
  `PotentialAndGradient`) in place of the `bool`. Each phase skips the
  allocation, zeroing and accumulation of an output that was not asked for.
- One measurement on the 483k replay judges the saving. The change is kept
  only if it improves the target metric.
- Beatnik's adapter asks for `Gradient` on `Curl`/`Trace` and for `Potential`
  on the measurement path.
- Beatnik's `Optimizations.md` has no entry for either item in this design:
  "Canopy always computes the potential" (`beatnik/Optimizations.md:150-154`)
  and "Profiling builds' demanded-key set costs 11–33 % of stage 3"
  (`beatnik/Optimizations.md:145-149`).

The demanded-key item needs no code. The dense stage-3 path reads the count
off its distinct-key list. It does not build a set.
`src/Canopy_DownwardSweep.hpp:2968-2981` sets
`_m2l_demanded_op_count = min( n_distinct, M2L_DEMAND_COUNT_CAP )` inside
`TIMER_ILIST_S3_INSTRUMENTATION`, and `dense_key_classify` defaults to `true`
in Canopy (`src/Canopy_Solver.hpp:170`) and in Beatnik
(`beatnik/src/Beatnik_Params.hpp:532`). That landed as opt-ilist-build T2
(commit `0e34dc4`). Its V1 measured `lap_*,ct_*:warmB:ilist_s3_instrumentation`
at 6.093e-03 s before and 4.41e-06 s after, +99.9 %
(`tasks/opt-ilist-build-progress-log.md`, `## T2` and the V1 compare at line
950). The 11–33 % figure in Beatnik's entry was measured before that change.
S1 deletes the entry.

**Out of scope:**
- The hash-map path's `std::unordered_set` (`src/Canopy_DownwardSweep.hpp:2600-2677`).
  It runs only under `dense_key_classify = false`. It is the reference the
  dense path is compared against (`tasks/opt-ilist-build.md`, Deliberate
  deviations).
- Skipping the potential *arithmetic* inside a basis's `l2p_evaluate`. Both
  bases write `phi_out` always and the gradient only under `compute_gradient`
  (`src/Canopy_CartesianTaylorBasis.hpp:1489-1508`,
  `src/Canopy_LaplaceKernel.hpp:1345-1396`). The basis contract is left as it
  is (see Deliberate deviations).
- The upward sweep and M2L/L2L. The local expansions are needed for either
  output.
- Any `FmmConfig` member. The choice is made per call, because one Beatnik
  solver serves `Curl`, `Trace` and `Potential` evaluations.

## Approach

### The enum

```cpp
// In src/Canopy_Helpers.hpp, namespace Canopy.
enum class SolveOutputs
{
    Potential,            // potential() only; gradient() is zero-extent
    Gradient,             // gradient() only; potential() is zero-extent
    PotentialAndGradient
};
constexpr bool wants_potential( SolveOutputs o ) { return o != SolveOutputs::Gradient; }
constexpr bool wants_gradient( SolveOutputs o ) { return o != SolveOutputs::Potential; }
```

It lives in `Canopy_Helpers.hpp` because `P2P` includes that header
(`src/Canopy_P2P.hpp:17`) and `Solver` and `DownwardSweep` both need it.
`DownwardSweep` gains a direct `#include "Canopy_Helpers.hpp"` and does not
rely on a transitive include. The helpers are host `constexpr` functions.
Kernels capture the two `bool`s computed from them, as they now capture
`compute_gradient`.

Signatures that change. The `bool compute_gradient` parameter is replaced in
place and not overloaded:

| Function | Location | Becomes |
|---|---|---|
| `Solver::solve( AoSoA&, bool )` | `src/Canopy_Solver.hpp:440-487` | `solve( AoSoA&, SolveOutputs )` |
| `DownwardSweep::execute( …, bool compute_gradient, comm_plan )` | decl `src/Canopy_DownwardSweep.hpp:309-316`, def `:4392-4480` | `…, SolveOutputs outputs, comm_plan` |
| `DownwardSweep::run_l2p( …, bool )` | decl `:1706-1710`, def `:4325-4372` | `…, SolveOutputs` |
| `P2P::execute( …, bool compute_gradient )` | decl `src/Canopy_P2P.hpp:245-249`, def `:1116-1600` | `…, SolveOutputs outputs` |

Behaviour per output:
- `Solver::solve`: under `wants_potential` it resizes `_potential` to
  `_num_local` and zeroes it. Otherwise it reallocates `_potential` to zero
  extent, the same way the gradient branch does at `:457-460`. The gradient
  branch keys on `wants_gradient`.
- `run_l2p`: calls `l2p_evaluate( …, wants_gradient )` unchanged and skips the
  `potential_out( p, c ) += phi[c]` loop when `!wants_potential`.
- `P2P::execute`: every `phi[c] +=` accumulation and every
  `potential_out( pi, c ) +=` store is guarded by `want_potential`, as the
  gradient ones are by `compute_gradient`. That covers the intra-leaf kernel
  (`:1208-1236`), the inter-leaf kernel (`:1320-1380`) and the profiling-level-3
  rerun (`:1421-1431` allocates `pot_scratch` at `want_potential ? n : 0`,
  `:1546` guarded).
- `Potential`-only behaviour is exactly what `false` does today, and
  `PotentialAndGradient` is exactly what `true` does. Every existing call site
  maps mechanically: `true` → `PotentialAndGradient`, `false` → `Potential`.

### Callers

Found with
`grep -rn "compute_gradient\|template solve<\|\.solve<\|\.execute(" src tests examples README.md`.
That grep is authoritative, and the table is its result:

| File | `Solver::solve` sites | `DownwardSweep::execute` / `P2P::execute` sites |
|---|---|---|
| `tests/tstLaplaceSolve.hpp` | 2 (`:947`, `:2448`) | 0 |
| `tests/tstCartesianTaylorSolve.hpp` | 2 (`:615`, `:785`) | 0 |
| `tests/tstMultiSolve.hpp` | 16 (`:527` … `:3354`) | 4 |
| `tests/tstDownwardSweep.hpp` | see grep | see grep |
| `tests/tstRebalanceDiag.hpp` | 1 (`:245`) | 0 |
| `tests/tstP2P.hpp` | 0 | 8 |
| `tests/tstSingleSolve.hpp` | 0 | 1 |
| `tests/tstFarFieldContract.hpp` | 0 | 1 |
| `examples/02_full_fmm/example_full_fmm.cpp` | 1 (`:255`; local `bool compute_gradient` at `:201`) | 0 |
| `examples/03_gravity_solve/gravity_solve.cpp` | 1 (`:270`; local at `:176`) | 0 |
| `examples/04_nan_replay/nan_replay.cpp` | 1 (`:258`) | 0 |
| `examples/05_scaling_breakdown/scaling_breakdown.cpp` | 1 (`:416`) | 0 |
| `examples/06_maintain_replay/maintain_replay.cpp` | 1 (`:672`) | 0 |
| `README.md` | `:116-121`, `:219` | 0 |
| `beatnik/src/Beatnik_FarFieldInterface.hpp` (other repo, T2) | 1 (`:933-936`) | 0 |

The examples' `bool compute_gradient` locals become `Canopy::SolveOutputs`
locals initialized to `PotentialAndGradient`. Commented-out code that names
`compute_gradient` (`example_full_fmm.cpp:262`, `:287`, `:349`) is left as it
is: it is not compiled, and editing it is a drive-by.

### Measurement

`maintain_replay` (`examples/06_maintain_replay/`) is Beatnik's shape:
`CartesianTaylorBasis`, `P_ORDER = 3`, `N_COMPS = 3` (`:98-99`), the
deforming-sheet 483k replay, gradient only read. T1 adds
`--solve-outputs both|gradient` (default `both`, so the opt_profile suite's
replay launches are unchanged). V1 runs one binary in both modes, so the
comparison has no build or commit difference in it:

| Config | Ranks | Flags |
|---|---|---|
| `rep_exact_np01` | 1 | defaults, `--solve-outputs both` / `gradient` |
| `rep_exact_np04` | 4 | same |

The two modes write to separate run directories under the same config names,
so `opt_profile.py compare` pairs them. The `both` run is the baseline.

- **Target metric:** `rep_exact_*:solve:p2p_total+l2p`. That is the work the
  change removes. Both keys are in the replay's `timer_totals()` read
  (`maintain_replay.cpp:225-260`; `TIMER_P2P_TOTAL`, `TIMER_L2P` in
  `src/Canopy_Profiling.hpp:121`, `:172`).
- **Kept** on any improvement (> 0 %), per
  `scripts/tuolumne/opt_profile/README.md` "The acceptance rule".
- **Guard:** `rep_exact_*:solve:drv_call_wall` no worse by 5 % or more.
- The `both` launch at each rank count also writes `--gradient-out` at one
  level, and the `gradient` launch reads it with `--gradient-ref`. The
  `REPLAY_FIELD` line is a sanity check at production scale. T1's unit cases
  are the correctness gate.

### Build budget

Canopy is header-only, so every test or driver target recompiles the whole
library. Waiting on those compiles is the bottleneck of this design, so each
task builds and runs only what verifies it.

| Task | Built | Run |
|---|---|---|
| S1 | nothing | nothing |
| T1 | one `make -j 32` naming: `Canopy_Test_{LaplaceSolve,CartesianTaylorSolve}_MPI_{SERIAL,HIP}`, `Canopy_Test_P2P_MPI_SERIAL` (run), plus compile-only `Canopy_Test_{DownwardSweep,MultiSolve,RebalanceDiag,SingleSolve,FarFieldContract}_MPI_SERIAL` and `example_fmm gravity_solve nan_replay scaling_breakdown scaling_breakdown_ct maintain_replay` | `LaplaceSolve`, `CartesianTaylorSolve`: SERIAL np 1–6, HIP np 1–4. `P2P`: SERIAL np 1–6. Nothing else. |
| V1 | nothing: the job runs T1's `maintain_replay`, staged | 4 replay launches |
| T2 (Beatnik) | one `spack install` of the Beatnik dev env (Canopy is a develop spec there) | `Beatnik_Test_FmmScan` through `scripts/tuolumne/t5_fmm_scan.flux`: twice on the existing install before the edit, once after |

Rules (Conventions repeats them as checkable rows):
- The compile-only targets prove that the mechanical call-site edits compile.
  They are not run: their only change is `true`/`false` → enum, which cannot
  change behaviour once it compiles. `MultiSolve`'s full pipeline is covered by
  the `LaplaceSolve`/`CartesianTaylorSolve` runs. Those exercise the changed
  `Solver::solve`, `DownwardSweep::execute` and `P2P::execute` on both bases.
- `P2P` is run because its kernels are edited and `tstP2P` calls
  `P2P::execute` directly, so it is the closest test of the guarded stores.
- A rebuild after a fix names only the targets the fix affects. The task's
  final run uses binaries built from its last code commit.
- No task builds a target to find out whether a failure predates it. It reads
  `Known_issues.md` and the opt-ilist-build and optimizations1 sweep sections,
  records the failure, and stops for the user if that does not settle it.
- V1 builds nothing. `--solve-outputs` is added in T1, so V1 stages T1's
  `maintain_replay`.
- **Reviews do not rebuild unchanged code.** A reviewing session first runs
  `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`
  (in Beatnik: `-- src tests examples CMakeLists.txt`). If it is empty, the
  review reuses the implementing session's binaries and job outputs, which the
  log's `**Commits:**` and `**Jobs:**` lines name. It reads those logs and
  compiles nothing. It rebuilds, naming only the affected targets, only when
  that diff is non-empty or the recorded binaries are gone.

### Ordering, branches and revert units

- Canopy work goes on branch `opt/solve-work-trim` off `develop`, as the
  earlier `opt/*` designs did. It merges by PR after V1.
- T1 lands in its own commits, so that a V1 REJECT is one `git revert` range.
- **T1 breaks Beatnik's `+canopy` build until T2 lands.** Beatnik's call
  passes a `bool` (`Beatnik_FarFieldInterface.hpp:933-936`), and an
  `enum class` does not convert from one. The Beatnik dev spack env builds
  Canopy as a develop spec from this clone (`canopy@=develop` in
  `../spack.yaml`). So nobody runs a Beatnik dev `spack install` with this
  clone on `opt/solve-work-trim` between T1 and T2, except T2 itself. The
  Beatnik production env has its own clones and is unaffected.
- On a V1 REJECT, T1 is reverted and T2 is not started.

### Conventions

| Convention | Why | Check |
|---|---|---|
| The output choice is `Canopy::SolveOutputs`, never a `bool`, on `Solver::solve`, `DownwardSweep::execute`, `DownwardSweep::run_l2p` and `P2P::execute`. | A call reads without the header. A `bool` cannot say "gradient only". | `grep -n "bool compute_gradient" src/Canopy_{Solver,DownwardSweep,P2P}.hpp` returns nothing. The basis `l2p_evaluate` keeps its `bool` (Deliberate deviations). |
| The `bool` signatures are replaced, not overloaded or wrapped. | Two spellings of one call drift. | `grep -rn "solve<[^>]*>( *[a-z_]*, *\(true\|false\)\|compute_gradient=\*/" tests examples src README.md` returns nothing. |
| An output not asked for is zero-extent after `solve()`, never stale and never sized but unwritten. | A caller that reads it by mistake indexes out of range in a debug build. It never silently reads last call's values. | Unit cases assert `potential().extent(0) == 0` after `Gradient` and `gradient().extent(0) == 0` after `Potential`. |
| Selected outputs are bitwise unchanged. | The change only skips stores to the other output. The arithmetic of the selected one is untouched. | Unit cases: the `Gradient` result differs from `PotentialAndGradient` by no more than two `PotentialAndGradient` solves differ from each other (0 on Serial). |
| Kernels capture two host-computed `bool`s (`want_potential`, `want_gradient`) by value. They never capture the enum through `this`. | Kernels use `KOKKOS_LAMBDA` by-value capture. A member read in a device lambda faults on HIP. | By reading the diff of `P2P::execute` and `run_l2p`. |
| No new allocation in `solve()`. The zero-extent reallocation happens only on a change of mode. | The per-step path stays allocation-free for a fixed mode. | By reading: allocation guarded by an extent test, as `:447-460` now is. |
| No `#ifdef KOKKOS_ENABLE_*` and no `MPI_COMM_WORLD` in `src/`. No collective inside a mode-dependent branch. | One source per backend. A mode branch around a collective deadlocks when ranks disagree. | `git diff develop -- src \| grep -n "KOKKOS_ENABLE_\|MPI_COMM_WORLD"` returns nothing. By reading: `P2P`'s ghost gather and the profiling `MPI_Reduce` run in every mode. |
| New tests are `TEST( <Stem>, <name> )` cases in the existing `tests/tstLaplaceSolve.hpp` and `tests/tstCartesianTaylorSolve.hpp`, not new stems. | New stems are new targets and new full-library compiles. Both stems already run on SERIAL and HIP at every `Canopy_TEST_MPI_RANKS`. | `git diff develop -- tests/CMakeLists.txt` is empty. |
| ctest regexes are anchored. | An unanchored stem pulls in neighbours (`CLAUDE.md`, Tests). | The exit-criterion commands match `^…$`. |
| Builds name targets, one `make -j 32` per build, never a bare `make`. | `CLAUDE.md`, Builds, and the Build budget above. | The log's build line lists exactly the Build budget row's targets. |
| A reviewing session does not recompile when `git diff <impl commits>..HEAD -- src tests examples CMakeLists.txt cmake` is empty. It reuses the binaries and job logs on the implementing section's `**Commits:**`/`**Jobs:**` lines. | Compiles are the bottleneck. An unchanged tree gives the same binary. | The `## <ID> review` section quotes the empty diff, or names the rebuilt targets and the non-empty diff that forced them. |
| `README.md` is updated in the same commit as the API change. | `CLAUDE.md`, "Keep `README.md` in sync". | `git show <T1 commit> --stat` lists `README.md`. |
| Comments describe the code as it is, with no history. | `CLAUDE.md`, General guidelines. | `git diff develop -- src \| grep -n "used to\|previously\|no longer"` returns nothing. |
| No clang-format. | `CLAUDE.md`. | By reading: the diff touches only changed lines. |
| New files carry the BSD-3-Clause header with `SPDX-License-Identifier: BSD-3-Clause`. | Project convention (`src/Canopy_Solver.hpp:1-10`, `scripts/tuolumne/*.flux`). | `grep -L SPDX <new files>` returns nothing. |

### Deliberate deviations

- **`l2p_evaluate` keeps `bool compute_gradient` and always writes `phi_out`.**
  It is the basis contract (`src/Canopy_FarFieldContract.hpp`). It is
  implemented by `LaplaceKernel`, `CartesianTaylorBasis` and the test basis
  `tests/CanopyTest_MonopoleBasis.hpp:886`, and called directly by
  `tests/tstCartesianTaylor.hpp:798` and `tests/tstLaplaceKernel.hpp:598`,
  `:738`. Changing it adds three test targets to T1's build for at most the
  L2P potential arithmetic, which is one polynomial evaluation per particle
  against P2P's per-pair work. Whether the compiler drops the unused `phi`
  after inlining is not assumed. If V1 shows `l2p` unchanged and the cost
  matters, that is a new `Optimizations.md` entry, not a change here.
- **canopy0.md C8's exit criterion is not used.** C8 (`tasks/canopy0.md:937-967`)
  asks for the full `unit` + `regression` suites at ranks 1–6. Here the
  compile-only targets prove the mechanical edits compile, and two solve stems
  plus `P2P` prove behaviour (Build budget). T1 marks C8 DONE with a pointer
  here.
- **V1 compares two modes of one binary, not against the opt_profile
  baseline.** The saving is a mode, not a code-path change of the default. A
  same-binary A/B removes commit and build variance. The suite's own baseline
  is from older code and would mix in every change since.

## Current state

- `Solver::solve( particles, bool compute_gradient )` always resizes and zeroes
  `_potential` (`src/Canopy_Solver.hpp:447-449`). It allocates and zeroes the
  gradient under `compute_gradient` and reallocates it to zero extent
  otherwise (`:451-460`). It passes the `bool` to `DownwardSweep::execute`
  (`:477-478`) and `P2P::execute` (`:482-483`).
- `run_l2p` always adds `phi` into `potential_out`
  (`src/Canopy_DownwardSweep.hpp:4369-4370`). P2P always accumulates and
  stores the potential (`src/Canopy_P2P.hpp:1220-1236`, `:1375`, `:1546`).
- No `SolveOutputs` type exists. `maintain_replay` has no `--solve-outputs`
  option (usage at `examples/06_maintain_replay/maintain_replay.cpp:384-419`)
  and calls `solve( particles, true )` (`:671-673`).
- `README.md:843-850` has the Future Optimizations entry "A gradient-only
  solve", which points at canopy0 C8 (NOT STARTED).
- Beatnik: `Impl::solve( aosoa_type& )` always passes `true`
  (`beatnik/src/Beatnik_FarFieldInterface.hpp:843-844`, `:931-936`). The one
  call is `_impl->solve( _canopy_particles )` at `:1669-1673`, before the
  contraction is applied. The `Potential` contraction reads `_impl->potential()`
  (`:1699-1712`). The file header describes the potential as a free third read
  of the same traversal (`:88-125`).
- The demanded-key count is O(1) on the default dense path
  (`src/Canopy_DownwardSweep.hpp:2968-2981`). Beatnik's `Optimizations.md`
  still carries the pre-opt-ilist-build 11–33 % entry
  (`beatnik/Optimizations.md:145-149`).

## Progress log

Read [solve-work-trim-progress-log.md](solve-work-trim-progress-log.md) before
implementing a task, changing a signature, or reopening a question this design
treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**Reviews reuse binaries.** A reviewing session does not recompile when
`git diff <implementing commits>..HEAD -- src tests examples CMakeLists.txt cmake`
(Beatnik: `-- src tests examples CMakeLists.txt`) is empty. It reuses the
binaries and job outputs named on the implementing section's `**Commits:**` and
`**Jobs:**` lines, and rebuilds only the targets a non-empty diff affects.

## Task sequence

### S1 — Delete Beatnik's stale demanded-key entry — **NOT STARTED**

**Depends on:** none.

**Fill in:** `beatnik/Optimizations.md`.

**Removes:** the entry "**Profiling builds' demanded-key set costs 11–33 % of
stage 3.**" (`beatnik/Optimizations.md:145-149`).

**Reference:** `src/Canopy_DownwardSweep.hpp:2968-2981` (count off the
distinct list), `src/Canopy_Solver.hpp:170` and
`beatnik/src/Beatnik_Params.hpp:532` (dense path default on both sides),
`tasks/opt-ilist-build-progress-log.md` `## T2` (commit `0e34dc4`) and its V1
compare (+99.9 % on `ilist_s3_instrumentation`).

**Do:**
1. Confirm the three code references still read as cited. If the dense branch
   builds a set again, or either default is `false`, stop: the entry is not
   stale, and the log records why.
2. Delete the entry. Commit in the Beatnik repo (`docs(optimizations): …`).
   Append `## S1` to this log, citing the Beatnik commit.

**Exit criterion:** `grep -n "demanded-key set" ../beatnik/Optimizations.md`
returns nothing, and `grep -n "std::unordered_set<M2LKey" src/Canopy_DownwardSweep.hpp`
finds the set only inside the `if ( !_dense_key_classify )` branch. Nothing
is built.

### T1 — `SolveOutputs` through `solve`, `DownwardSweep` and `P2P` — **NOT STARTED**

**Depends on:** none.

**Fill in:** `src/Canopy_Helpers.hpp` (enum and two helpers),
`src/Canopy_Solver.hpp` (`solve`), `src/Canopy_DownwardSweep.hpp`
(`execute`, `run_l2p`, the include, the header comment at `:103-106`),
`src/Canopy_P2P.hpp` (`execute` and its comment at `:225-244`), every caller in
the Callers table except Beatnik, `examples/06_maintain_replay/maintain_replay.cpp`
(`--solve-outputs`), `README.md`, `tests/tstLaplaceSolve.hpp`,
`tests/tstCartesianTaylorSolve.hpp`, `tasks/canopy0.md` (C8),
`scripts/tuolumne/run_ctest_swt_T1.flux` (new).

**Removes:** the `bool compute_gradient` parameter of `Solver::solve`,
`DownwardSweep::execute`, `DownwardSweep::run_l2p` and `P2P::execute`, and
every comment describing it (`src/Canopy_DownwardSweep.hpp:103-106`,
`:296-303`; `src/Canopy_P2P.hpp:229-243`). The `bool compute_gradient` locals
in `example_full_fmm.cpp:201` and `gravity_solve.cpp:176`. The
`compute_gradient` spellings in `README.md:116-121` and `:219`.

**Reference:** Approach, "The enum" and "Callers". The gradient branch's
zero-extent pattern is at `src/Canopy_Solver.hpp:451-460`. P2P's guarded
gradient stores are at `src/Canopy_P2P.hpp:1220-1236`.

**Do:**
1. Add the enum and helpers. Change the four signatures and their bodies as
   Approach states.
2. Update every caller found by the Callers grep. Map `true` →
   `PotentialAndGradient` and `false` → `Potential`.
3. `maintain_replay`: add `--solve-outputs both|gradient` (default `both`) to
   the option table, `print_usage` and the file-header comment. The `solve`
   lambda passes the chosen value. `--gradient-out`/`--gradient-ref` work in
   both modes.
4. Add one `TEST` to each of `tstLaplaceSolve.hpp` and
   `tstCartesianTaylorSolve.hpp`, named `solveOutputsSelectWork`, on the
   file's existing multi-rank fixture with `NComps = 3`. One tree, then in
   order:
   - (a) `PotentialAndGradient` → copy `potential` P₀ and `gradient` G₀.
   - (b) `PotentialAndGradient` again → G₁, P₁. The floors are
     `f_G = max|G₁−G₀|` and `f_P = max|P₁−P₀|`.
   - (c) `Gradient` → assert `potential().extent(0) == 0` and
     `max|G−G₀| ≤ f_G`.
   - (d) `Potential` → assert `gradient().extent(0) == 0` and
     `max|P−P₀| ≤ f_P`.
   - (e) Failure direction: scale one owned particle's charges by 2 on every
     rank that owns any, solve `Gradient`, and assert `max|G−G₀|` over ranks
     `> f_G`. This proves the comparison is not vacuous.
   - On `Kokkos::Serial` additionally assert `f_G == 0` and `f_P == 0`.
   - Reduce maxima with `MPI_Allreduce` on the fixture's communicator, on
     every rank.
5. `README.md`: the usage block at `:116-121` and the call at `:219` use the
   enum. Document the three values and that an unrequested output is
   zero-extent.
6. `tasks/canopy0.md`: mark C8 **DONE**, with a `**Met.**` paragraph naming
   this design's T1.
7. Build once per the Build budget row. Run with
   `scripts/tuolumne/run_ctest_swt_T1.flux`, modelled on
   `scripts/tuolumne/run_ctest_ilist_T2.flux` (SERIAL and HIP phases in one
   job, `rc_serial`/`rc_hip` printed).

**Exit criterion:**
- The single `make -j 32` of the Build budget's T1 targets succeeds with no
  new warnings.
- In the job log, both of these pass:
  `ctest --output-on-failure -R '^Canopy_Test_(LaplaceSolve|CartesianTaylorSolve|P2P)_MPI_SERIAL_np_[1-6]$'`
  and
  `ctest --output-on-failure -R '^Canopy_Test_(LaplaceSolve|CartesianTaylorSolve)_MPI_HIP_np_[1-4]$'`.
  The log shows `rc_serial=0 rc_hip=0`.
- `LaplaceSolve.bitForBitArtifacts` passes unchanged. It is the
  `PotentialAndGradient` path, checked against committed hashes.
- `solveOutputsSelectWork` passes in all four binaries, including its step (e)
  inequality. That is the failure direction.
- The Conventions table's two greps for `bool compute_gradient` and
  `compute_gradient=*/` return nothing.

### V1 — Measure `gradient` against `both` on the 483k replay; keep or revert — **NOT STARTED**

**Depends on:** T1.

**Fill in:** `scripts/tuolumne/solve_work_trim_v1.flux` (new; BSD header),
`README.md` (Future Optimizations), `../beatnik/Optimizations.md` (on REJECT
only), this design (T2 status on REJECT).

**Removes:** on KEEP, `README.md`'s Future Optimizations entry "A gradient-only
solve" (`README.md:843-850`). On REJECT, T1's commits (one `git revert`
range). Nothing else is deleted: the README entry and Beatnik's entry stay,
each extended with one sentence giving the measured improvement and the job
ID.

**Reference:** `scripts/tuolumne/opt_profile/run_opt_profile.flux:34`
(`DATA`), `:88-102` (the `launch` helper and the replay lines),
`scripts/tuolumne/opt_profile/stage_opt_profile.sh` (staging),
`scripts/tuolumne/opt_profile/opt_profile.py compare`, and the README's
acceptance rule.

**Do:**
1. Confirm `git diff <T1 last commit>..HEAD -- src examples` is empty, then
   reuse T1's `build-tuolumne/maintain_replay`. Rebuild it alone only if the
   diff is not empty.
2. Stage it with `stage_opt_profile.sh build-tuolumne
   /p/lustre5/stewartj/Canopy/opt_solve-work-trim/stage_<sha>`.
3. Write the job script, reusing `run_opt_profile.flux`'s `launch` helper and
   environment. Four launches, `rep_exact_np01` and `rep_exact_np04`:
   - `--solve-outputs both --gradient-out-level <L> --gradient-out <dir>/grad_np<n>.f64`
     into `runs_both/`;
   - then `--solve-outputs gradient --gradient-out-level <L> --gradient-ref <same file>`
     into `runs_grad/`.
   - `<L>` is the replay's last level (read from the data directory's
     `positions_<level>.f64` names).
   - The job ends with `### suite status=<n>`, as the suite does.
4. Run `opt_profile.py compare runs_both runs_grad --metric 'rep_exact_*:solve:p2p_total+l2p' --metric 'rep_exact_*:solve:drv_call_wall' --csv <dir>/compare.csv`.
5. Apply the acceptance rule:
   - **KEEP** if the target improves (> 0 %) and `drv_call_wall` is not worse
     by ≥ 5 %. Delete the README entry.
   - **REJECT** otherwise. `git revert` T1's range, extend both entries with
     the measured improvement and job ID, and mark T2 **NOT NEEDED** in this
     design with one sentence citing V1.
   - A target within 5 points of 0 % on `rep_exact_np04` alone needs a second
     job before it is final (README, comm-dominated variance).

**Exit criterion:**
- The job log ends `### suite status=0`.
- Both `REPLAY_FIELD` lines report `rel ≤ 1e-12`. A larger `rel` is a defect
  in T1: stop and record it.
- `compare.csv` exists, and the log's `## V1` section quotes the KEEP or REJECT
  lines for both metrics.
- The repository matches the verdict: on KEEP, `grep -n "A gradient-only solve" README.md`
  returns nothing. On REJECT, `git log` shows the revert and
  `grep -n "bool compute_gradient" src/Canopy_Solver.hpp` finds the parameter
  again.

Expected run time: under 20 minutes, waited on in-session. The opt_profile
suite's twelve launches, four of them these replay configs, took 14.6–17.5 min
(jobs `f3q9okMa8qDZ`, `f3pyUehLtCaK`; `scripts/tuolumne/opt_profile/README.md`).
The session records the measured wall. If it exceeds 20 minutes, a rerun
belongs in a `V1j`/`V1` pair.

### T2 — Beatnik asks for only the output each contraction reads — **NOT STARTED**

**Depends on:** V1 (KEEP).

**Fill in:** `beatnik/src/Beatnik_FarFieldInterface.hpp`: `Impl::solve` (decl
`:843-844`), `ImplFor::solve` (`:931-936`), the call at `:1669-1673`, and the
header comment `:88-125`. `beatnik/Optimizations.md`.

**Removes:** the `/*compute_gradient=*/true` argument and the doc line
"`Solver::solve` with `compute_gradient = true`" (`:843`). The header's
statement that the potential is a free read of the same traversal
(`:116-125`): that solve now computes only what its contraction reads. The
Beatnik `Optimizations.md` entry "**Canopy always computes the potential.**"
(`beatnik/Optimizations.md:150-154`).

**Reference:** Approach, "The enum". `Contraction` is at
`Beatnik_FarFieldInterface.hpp:764-777`. `evaluatePotential` is at
`:723-746`. Beatnik's build and run rules are in
`beatnik/systems/tuolumne/claude.md` and `beatnik/CLAUDE.md` (spack mode:
`spack install` in the dev env, never cmake; never launch on a login node).

**Do:**
1. Before any edit, with `../canopy` on `opt/solve-work-trim` but no Beatnik
   dev `spack install` since T1, submit `scripts/tuolumne/t5_fmm_scan.flux`
   **twice** against the existing dev install. These are the baselines. Rows
   that differ between the two runs set each row's run-to-run spread.
2. `Impl::solve( aosoa_type&, Canopy::SolveOutputs )`. `ImplFor::solve`
   forwards it. At `:1672` pass `Gradient` for `Contraction::Curl` and
   `Contraction::Trace`, and `Potential` for `Contraction::Potential`, through
   a `switch` with no `default`, so a new enumerator fails to compile with
   `-Wswitch`.
3. In the `Potential` branch, throw `std::logic_error` if
   `phi.extent( 0 ) != num_local`. In the `Curl`/`Trace` branch, throw if
   `gradient.extent( 0 ) != num_local`. A wrong mapping then fails loudly, not
   by reading out of range.
4. Rewrite the header comment at `:88-125` to say each evaluation asks Canopy
   for the one output it reads.
5. One dev `spack install`, as Beatnik's `systems/tuolumne/claude.md` states.
   Then submit `t5_fmm_scan.flux` once more.
6. Delete the Beatnik `Optimizations.md` entry. Commit in Beatnik. Append
   `## T2` here, with both repos' commits and all three job IDs.

**Exit criterion:**
- The `spack install` succeeds.
- `Beatnik_Test_FmmScan`'s post-change run exits 0.
- Every printed row is identical to the baselines, or within the run-to-run
  spread the two baselines show for that row. That covers velocity and
  potential errors, and every rank and backend row. The velocity rows cover
  `Gradient`, and the potential rows cover `Potential`.
- Failure direction: the extent checks in step 3 are the loud failure for a
  wrong mapping, and the log records reading them.
- No other Beatnik test is built or run: `FmmScan` exercises every
  `Contraction`.

Expected run time: 82 s of launch wall for the scan (job `f3aPSQYSVTpb`,
`beatnik/tasks/canopy/add-canopy-progress-log.md`, `## T5`), so each
submission is in-session. Expected `spack install`: 10–11 min wall, 90–100 CPU
min for a change to `Beatnik_FarFieldInterface.hpp` (`beatnik/Optimizations.md`,
"Instantiate the six Canopy basis/order arms once").

## Known risks

**R1 — HIP run-to-run nondeterminism looks like a changed gradient.**
Canopy is bitwise-reproducible only on Serial at np 1–2
(`tests/tstLaplaceSolve.hpp:1211-1223`). A HIP diff between `Gradient` and
`PotentialAndGradient` could be either cause. T1's floor (two
`PotentialAndGradient` solves) and T2's two baselines measure the
nondeterminism directly. A diff above its floor is the change's. A diff
within it is not, and no tolerance is widened to cover either.

**R2 — Beatnik's dev build breaks between T1 and T2.** It presents as a
compile error at `Beatnik_FarFieldInterface.hpp:933-936` ("no matching
function … `solve`"). Cause: a Beatnik dev `spack install` while `../canopy`
is on `opt/solve-work-trim`. Do T2, or check `../canopy` out at `develop` for
the unrelated install. Do not add a `bool` overload to Canopy.

**R3 — The saving is too small to measure.** P2P's per-pair cost is dominated
by the `sqrt` and division, and the potential adds one FMA per component. The
expected gain is a few percent of `p2p_total`. A REJECT within noise on np 4
needs the second job V1 names. A REJECT on np 1, which is not communication
dominated, is final.

**R4 — `l2p` unchanged while `p2p_total` improves.** This is expected (see the
`l2p_evaluate` deviation). It is not a defect, and the sum is the metric.

**R5 — A `Potential` evaluation in Beatnik silently gets zero-extent output.**
It presents as a crash or garbage in `FmmScan`'s potential column if step 2's
mapping is wrong. Step 3's extent checks turn it into a `std::logic_error`
naming the branch.
