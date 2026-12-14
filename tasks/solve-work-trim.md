# Solve work trim: a gradient-only solve, and the demanded-key count

**Status:** IN PROGRESS

## Problem

`Solver::solve` evaluates outputs its main consumer does not use. Beatnik's
far-field adapter (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp`)
runs `NComps = 3` solves and reads only `gradient()` for both physical evaluations,
the Birkhoff-Rott velocity (`Contraction::Curl`) and the Riesz scalar
(`Contraction::Trace`). Each solve still allocates and zeroes the potential
(`src/Canopy_Solver.hpp:447-449`), accumulates `phi[c] += qj * inv_r` for every
near pair in P2P (`src/Canopy_P2P.hpp:1220-1236`, `:1328-1380`), and stores the
L2P potential (`src/Canopy_DownwardSweep.hpp:4369-4370`). The only selector is
`bool compute_gradient`, which can drop the gradient and never the potential.
Beatnik reads the potential only through `FarFieldSolver::evaluatePotential`
(`Beatnik_FarFieldInterface.hpp:723-746`), a fidelity measurement path whose
one caller is `Beatnik_Test_FmmScan` (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tests/regression_tests/Beatnik_Test_FmmScan.cpp:834`).
That path needs the potential alone.

End state:
- `Solver::solve` takes `Canopy::SolveOutputs` (`Potential`, `Gradient`,
  `PotentialAndGradient`) in place of the `bool`. Each phase skips the
  allocation, zeroing and accumulation of an output that was not asked for.
- One measurement on the 483k replay judges the saving. The change is kept
  only if it improves the target metric.
- `tasks/handover_solve-work-trim.md` in this repository holds every Beatnik
  change this design implies, written so a session working in Beatnik applies
  it without reading this design: the adapter asking for `Gradient` on
  `Curl`/`Trace` and `Potential` on the measurement path, the compile-breaking
  `solve` call, and what becomes of the two Beatnik `Optimizations.md`
  entries "Canopy always computes the potential" (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:150-154`)
  and "Profiling builds' demanded-key set costs 11–33 % of stage 3"
  (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:145-149`).

The demanded-key item needs no code. The dense stage-3 path reads the count
off its distinct-key list. It does not build a set.
`src/Canopy_DownwardSweep.hpp:2968-2981` sets
`_m2l_demanded_op_count = min( n_distinct, M2L_DEMAND_COUNT_CAP )` inside
`TIMER_ILIST_S3_INSTRUMENTATION`, and `dense_key_classify` defaults to `true`
in Canopy (`src/Canopy_Solver.hpp:170`) and in Beatnik
(`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_Params.hpp:532`). That landed as opt-ilist-build T2
(`fee4db3`, the squash merge of PR #26; `0e34dc4` on the pre-squash branch). Its V1 measured `lap_*,ct_*:warmB:ilist_s3_instrumentation`
at 6.093e-03 s before and 4.41e-06 s after, +99.9 %
(`tasks/opt-ilist-build-progress-log.md`, `## T2` and the V1 compare at line
950). The 11–33 % figure in Beatnik's entry was measured before that change.
S1 hands the entry's deletion over to Beatnik.

**Out of scope:**
- Building, installing, running, checking out or editing anything in Beatnik's
  spack envs (`/g/g20/stewartj/spack_envs/tuolumne_beatnik`,
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling`) or their clones,
  the `canopy/` clone included. Beatnik files are read-only references here,
  cited by absolute path.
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
| `tests/tstMultiSolve.hpp` | 15 (`:527` … `:3354`) | 3 |
| `tests/tstDownwardSweep.hpp` | 0 | 14, all `false` |
| `tests/tstRebalanceDiag.hpp` | 1 (`:245`) | 0 |
| `tests/tstP2P.hpp` | 0 | 8 |
| `tests/tstSingleSolve.hpp` | 0 | 2 (`:184-185`, `:189`), forwarding `testFullSolve`'s runtime `bool compute_gradient` (`:80`): they pass `compute_gradient ? PotentialAndGradient : Potential`, and `testFullSolve`'s signature is unchanged |
| `tests/tstFarFieldContract.hpp` | 0 | 2 (`:357-359`, `:1037-1040`) |
| `examples/02_full_fmm/example_full_fmm.cpp` | 1 (`:255`; local `bool compute_gradient` at `:201`) | 0 |
| `examples/03_gravity_solve/gravity_solve.cpp` | 1 (`:270`; local at `:176`) | 0 |
| `examples/04_nan_replay/nan_replay.cpp` | 1 (`:258`; header comment `:15`) | 0 |
| `examples/05_scaling_breakdown/scaling_breakdown.cpp` | 1 (`:416`) | 0 |
| `examples/06_maintain_replay/maintain_replay.cpp` | 1 (`:672`) | 0 |
| `README.md` | `:116-121`, `:219` | 0 |
| `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp` (other repo; handed over by H1, never edited here) | 1 (`:931-936`) | 0 |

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
| T1 | one `make -j 32` naming: `Canopy_Test_{LaplaceSolve,CartesianTaylorSolve}_MPI_{SERIAL,HIP}`, `Canopy_Test_P2P_MPI_SERIAL` (run), plus compile-only `Canopy_Test_{DownwardSweep,MultiSolve,RebalanceDiag,SingleSolve,FarFieldContract}_MPI_SERIAL` and `example_fmm gravity_solve nan_replay scaling_breakdown scaling_breakdown_ct maintain_replay`. `RebalanceDiag` is not registered in `tests/CMakeLists.txt` and `nan_replay` is a standalone project (`examples/04_nan_replay/CMakeLists.txt`), so neither is a target of the top-level configure: those two files are checked with `-fsyntax-only` and the project's flags | `LaplaceSolve`, `CartesianTaylorSolve`: SERIAL np 1–6, HIP np 1–4. `P2P`: SERIAL np 1–6. Nothing else. |
| V1 | nothing: the job runs T1's `maintain_replay`, staged | 4 replay launches |
| H1 | nothing | nothing |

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
  `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`.
  If it is empty, the
  review reuses the implementing session's binaries and job outputs, which the
  log's `**Commits:**` and `**Jobs:**` lines name. It reads those logs and
  compiles nothing. It rebuilds, naming only the affected targets, only when
  that diff is non-empty or the recorded binaries are gone.

### Ordering, branches and revert units

- Canopy work goes on branch `opt/solve-work-trim` off `develop`, as the
  earlier `opt/*` designs did. After V1's REJECT it is not merged; only its
  design updates are carried into `develop`.
- T1 lands in its own commits, so that a V1 REJECT is one `git revert` range.
- **T1 is a compile-breaking change for Beatnik once Beatnik pulls it.**
  Beatnik's call passes a `bool` (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp:931-936`),
  and an `enum class` does not convert from one. Beatnik's dev env builds
  Canopy as a develop spec from its own clone
  (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy`, on `develop`), which
  no task here touches. Beatnik is therefore unaffected until that clone pulls
  a Canopy `develop` containing T1. The hand-over's B2 section states the
  break and its fix; Canopy keeps no `bool` overload to soften it.
- Every Beatnik change is a section of `tasks/handover_solve-work-trim.md`
  (S1, H1). Its format is "The hand-over file" below.
- V1 was a REJECT. T1 never reaches `develop` (user decision: no revert on
  the branch, the branch is not merged), so `develop`'s `solve` keeps the
  `bool` form, and H1's hand-over states that no Beatnik code change follows.
  H1's "V1's verdict commit" is `35b3f81`.

### The hand-over file

`tasks/handover_solve-work-trim.md` is read by a session working in Beatnik
that has not read this design. Everything it needs is in the file itself:
no field says "see the design".

Header, before any section:
- Title `# Beatnik hand-over: Canopy solve-work-trim`, and one paragraph saying
  what the file is: changes Beatnik should make as a consequence of Canopy's
  solve-work-trim work, which Canopy sessions did not make because they do not
  edit, build or run Beatnik.
- **Canopy branch:** `opt/solve-work-trim`, and whether it is merged into
  Canopy `develop` (the merge SHA, or "not merged").
- **Canopy commits:** T1's range, V1's verdict commit (KEEP: the README
  removal; REJECT: the revert), each as a short SHA with its subject.
- **Beatnik read at:** the Beatnik commit the anchors were read against
  (`git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik rev-parse --short HEAD`,
  a read-only command).
- **Sections:** the list of `## B<n>` sections, each with one line saying
  whether it is required (a build breaks without it) or advisory.

One section per Beatnik change, headed `## B<n> — <change>`, with exactly
these fields:
- **Target:** the absolute file path, and an anchor that survives line drift:
  the line range at the recorded Beatnik commit *and* a short quoted line.
- **Applies when:** the Canopy state the change needs (for example "once
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy` is at a `develop`
  containing <T1 range>"), or "now".
- **Edit:** the exact change. Text to delete is quoted; text to add is given
  whole (code blocks for code). For a Canopy API it uses, the enum or
  signature is spelled out with its header path.
- **Evidence:** why, with the numbers: V1's verdict and measured percentages,
  job IDs, Canopy commits, and for S1 the opt-ilist-build measurement.
- **Verify:** the Beatnik commands and the pass condition, including the
  failure direction, with expected run times from Beatnik's own records.

### Conventions

| Convention | Why | Check |
|---|---|---|
| The output choice is `Canopy::SolveOutputs`, never a `bool`, on `Solver::solve`, `DownwardSweep::execute`, `DownwardSweep::run_l2p` and `P2P::execute`. | A call reads without the header. A `bool` cannot say "gradient only". | `grep -n "bool compute_gradient" src/Canopy_{Solver,DownwardSweep,P2P}.hpp` returns nothing. The basis `l2p_evaluate` keeps its `bool` (Deliberate deviations). |
| The `bool` signatures are replaced, not overloaded or wrapped. | Two spellings of one call drift. | `grep -rn "solve<[^>]*>( *[a-z_]*, *\(true\|false\)\|compute_gradient=\*/" tests examples src README.md` returns nothing. |
| An output not asked for is zero-extent after `solve()`, never stale and never sized but unwritten. | A caller that reads it by mistake indexes out of range in a debug build. It never silently reads last call's values. | Unit cases assert `potential().extent(0) == 0` after `Gradient` and `gradient().extent(0) == 0` after `Potential`. |
| Selected outputs are unchanged to rounding, and the `Gradient` result is bitwise unchanged on Serial. | The change only skips stores to the other output. The arithmetic of the selected one is untouched in source; the gradient-off kernels may round the potential by about an ulp (log `## T1`). | Unit cases: a selected output differs from `PotentialAndGradient` by at most `max( f_X, 16·DBL_EPSILON·max|X₀| )`, `f_X` the difference between two `PotentialAndGradient` solves. On Serial `f_G = f_P = 0` and the `Gradient` result equals `PotentialAndGradient`'s bitwise. |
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
| No task builds, `spack install`s, runs, checks out, switches branches in, or edits anything under `/g/g20/stewartj/spack_envs/tuolumne_beatnik` or `/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling`. Beatnik files are read, by absolute path, and nothing else. | Those envs and clones belong to sessions working in Beatnik; a Canopy session that installs or switches branches there changes what their jobs and builds see. Relative `../beatnik` paths do not resolve from this clone. | `grep -n "\.\./beatnik\|\.\./canopy\|spack install" tasks/solve-work-trim-progress-log.md` finds no command a task ran (the hand-over's **Verify:** fields name Beatnik commands for Beatnik to run, and are exempt). By reading: no task's `**Commits:**` line names a Beatnik commit, and `git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy branch --show-current` prints `develop`. |
| Every Beatnik change is a `## B<n>` section of `tasks/handover_solve-work-trim.md` with the fields **Target:**, **Applies when:**, **Edit:**, **Evidence:**, **Verify:**. | A Beatnik session applies it without this design ("The hand-over file"). | `grep -c "^\*\*\(Target\|Applies when\|Edit\|Evidence\|Verify\):\*\*" tasks/handover_solve-work-trim.md` is five times the `grep -c "^## B"` count. |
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
- **Beatnik's caller is handed over, not edited, and `solve` has no `bool`
  overload.** The change to `Solver::solve` breaks Beatnik's build when
  Beatnik next pulls Canopy `develop`. Canopy carries no compatibility
  overload for that window: the hand-over's B2 gives Beatnik the one-line fix
  and the full adapter change, and Beatnik applies them on its own schedule.

## Current state

- `Canopy::SolveOutputs` (`Potential`, `Gradient`, `PotentialAndGradient`)
  and `wants_potential`/`wants_gradient` are in `src/Canopy_Helpers.hpp`
  (T1). `Solver::solve( particles, SolveOutputs outputs )`
  (`src/Canopy_Solver.hpp:442-495`) resizes and zeroes each requested output
  and reallocates an unrequested one to zero extent only when its extent is
  not already 0. It passes `outputs` to `DownwardSweep::execute` and
  `P2P::execute`.
- `run_l2p` (`src/Canopy_DownwardSweep.hpp:4328-4381`) passes
  `want_gradient` to `l2p_evaluate` and adds `phi` into `potential_out` only
  under `want_potential`. `P2P::execute` (`src/Canopy_P2P.hpp:1116-1610`)
  guards every `phi[c] +=` and every potential store with `want_potential`,
  and the gradient ones with `want_gradient`; the ghost gather and the
  level-3 `MPI_Reduce` run in every mode.
- `maintain_replay` takes `--solve-outputs both|gradient` (default `both`),
  prints it as `solve_outputs=` in `REPLAY_CONFIG`, and passes it to every
  solve.
- `Canopy_Test_P2P_*` compiles: `tests/tstP2P.hpp:454-456` uses the
  six-element `TreeBuilder` tolerance (T1).
- V1 rejected the gradient-only mode (−0.12 % on
  `rep_exact_*:solve:p2p_total+l2p`, jobs `f3qxhkbWrXnX`, `f3qxjPRqMzwZ`).
  T1's code stays on `opt/solve-work-trim`, which is not merged into
  `develop`; only the design updates go there. `README.md` "A gradient-only
  solve" (Future Optimizations) describes `develop`'s `bool` solve and gives
  the measurement. canopy0 C8 is **REJECTED**.
- Beatnik, read at commit `035c18a`: `Impl::solve( aosoa_type& )` (decl
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp:844-845`, doc line "`Solver::solve`
  with `compute_gradient = true`") always passes `true` in `ImplFor::solve`
  (`:931-936`). The one call is `_impl->solve( _canopy_particles )` at
  `:1669-1673` ("Step 4: one traversal, gradient on."), before the
  contraction is applied in Step 5 (`:1676`). The `Potential` contraction
  reads `_impl->potential()` (`:1699-1712`). `Contraction` is at `:766-777`,
  `evaluatePotential` at `:723-746`. The file header's "ONE CANOPY SOLVE, TWO
  CONTRACTIONS" section (`:88-129`) describes the potential as a third read
  of the same traversal (`:116-125`).
- The demanded-key count is O(1) on the default dense path
  (`src/Canopy_DownwardSweep.hpp:2968-2981`). Beatnik's `Optimizations.md`
  carries the pre-opt-ilist-build 11–33 % entry (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:145-149`).
- `tasks/handover_solve-work-trim.md` holds its header and `## B1` (S1).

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
is empty. It reuses the
binaries and job outputs named on the implementing section's `**Commits:**` and
`**Jobs:**` lines, and rebuilds only the targets a non-empty diff affects.

## Task sequence

### S1 — Hand over the deletion of Beatnik's stale demanded-key entry — **DONE**

**Met.** `grep -n "std::unordered_set<M2LKey" src/Canopy_DownwardSweep.hpp`
finds one set, at `:2612`, inside `if ( !_dense_key_classify )` (`:2351`,
closing at `:2759`); the dense path's count is at `:2968-2981`. Both
`dense_key_classify` defaults read `true` (`src/Canopy_Solver.hpp:170`,
Beatnik `Beatnik_Params.hpp:532`). `tasks/handover_solve-work-trim.md` has
the four header lines and `## B1`; the hand-over grep counts 5 fields for 1
section. Beatnik read at `035c18a`. Nothing was built or run, and nothing
under `/g/g20/stewartj/spack_envs/` was written. See the log's `## S1`.

**Depends on:** none.

**Fill in:** `tasks/handover_solve-work-trim.md` (new): the header and
section `## B1 — Delete the stale demanded-key Optimizations.md entry`.

**Removes:** nothing.

**Reference:** `src/Canopy_DownwardSweep.hpp:2968-2981` (count off the
distinct list), `src/Canopy_Solver.hpp:170` and
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_Params.hpp:532` (dense path default on both sides),
`tasks/opt-ilist-build-progress-log.md` `## T2` (`fee4db3`, the squash merge of PR #26; `0e34dc4` on the pre-squash branch) and its V1
compare (+99.9 % on `ilist_s3_instrumentation`). The entry is
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:145-149`. The file format is Approach, "The hand-over
file".

**Do:**
1. Confirm the three code references still read as cited. If the dense branch
   builds a set again, or either default is `false`, stop: the entry is not
   stale, no B1 is written, and the log records why.
2. Create the hand-over file with its header. At this point **Canopy
   commits:** reads "none yet (T1 not started)" unless T1 has landed, and
   **Canopy branch:** reads `opt/solve-work-trim`, not merged.
3. Write B1:
   - **Target:** `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`,
     lines 145-149 at the recorded Beatnik commit, the bullet beginning
     "**Profiling builds' demanded-key set costs 11–33 % of stage 3.**".
   - **Applies when:** now. Canopy `develop` already contains `fee4db3`.
   - **Edit:** delete that whole bullet (quote it).
   - **Evidence:** the dense stage-3 path reads the count off its distinct-key
     list and builds no set (`src/Canopy_DownwardSweep.hpp:2968-2981`, quoted:
     `_m2l_demanded_op_count = min( n_distinct, M2L_DEMAND_COUNT_CAP )`);
     `dense_key_classify` defaults to `true` in Canopy
     (`src/Canopy_Solver.hpp:170`) and Beatnik (`Beatnik_Params.hpp:532`);
     opt-ilist-build T2, in `develop` as `fee4db3`, measured
     `ilist_s3_instrumentation` 6.093e-03 s → 4.41e-06 s (+99.9 %). The
     entry's 11–33 % predates that commit.
   - **Verify:** `grep -n "demanded-key set" Optimizations.md` in Beatnik
     returns nothing. No build or run: the change is documentation.
4. Commit the hand-over file in Canopy (`docs(tasks): …`). Append `## S1` to
   this log with that commit.

**Exit criterion:**
- `grep -n "std::unordered_set<M2LKey" src/Canopy_DownwardSweep.hpp` finds the
  set only inside the `if ( !_dense_key_classify )` branch.
- `tasks/handover_solve-work-trim.md` has the header lines **Canopy branch:**,
  **Canopy commits:**, **Beatnik read at:** and **Sections:**, and one
  `## B1` section whose five fields pass the Conventions table's hand-over
  grep.
- `git show --stat <S1 commit>` lists only `tasks/handover_solve-work-trim.md`
  and this log. Nothing is built, and nothing under
  `/g/g20/stewartj/spack_envs/` is written (failure direction: a Beatnik diff
  or commit from this task fails it).

### T1 — `SolveOutputs` through `solve`, `DownwardSweep` and `P2P` — **DONE**

**Depends on:** none.

**Fill in:** `src/Canopy_Helpers.hpp` (enum and two helpers),
`src/Canopy_Solver.hpp` (`solve`), `src/Canopy_DownwardSweep.hpp`
(`execute`, `run_l2p`, the include, the header comment at `:103-106`),
`src/Canopy_P2P.hpp` (`execute` and its comment at `:225-244`), every caller in
the Callers table except Beatnik, `examples/06_maintain_replay/maintain_replay.cpp`
(`--solve-outputs`), `README.md`, `tests/tstLaplaceSolve.hpp`,
`tests/tstCartesianTaylorSolve.hpp`, `tests/tstP2P.hpp` (its `TreeBuilder`
construction at `:449`), `Known_issues.md`, `tasks/canopy0.md` (C8),
`scripts/tuolumne/run_ctest_swt_T1.flux` (new).

**Removes:** the `bool compute_gradient` parameter of `Solver::solve`,
`DownwardSweep::execute`, `DownwardSweep::run_l2p` and `P2P::execute`, and
every comment describing it (`src/Canopy_DownwardSweep.hpp:103-106`,
`:296-303`; `src/Canopy_P2P.hpp:229-243`). The `bool compute_gradient` locals
in `example_full_fmm.cpp:201` and `gravity_solve.cpp:176`. The
`compute_gradient` spellings in `README.md:116-121` and `:219`. The
`Known_issues.md` entry "The `P2P` `unit` test target does not compile".

**Reference:** Approach, "The enum" and "Callers". The gradient branch's
zero-extent pattern is at `src/Canopy_Solver.hpp:451-460`. P2P's guarded
gradient stores are at `src/Canopy_P2P.hpp:1220-1236`.

**Do:**
1. Add the enum and helpers. Change the four signatures and their bodies as
   Approach states.
2. Update every caller found by the Callers grep. Map `true` →
   `PotentialAndGradient` and `false` → `Potential`.
   `tests/tstP2P.hpp:449-450` passes `std::array<double, 3>` to the
   `TreeBuilder` constructor, which takes `std::array<double, 6>`
   (`src/Canopy_TreeBuilder.hpp:373-374`), so `Canopy_Test_P2P_*` does not
   compile. Change it to the six-element form the file's other constructions
   use (`:116-117`), fix any further compile error from the same signature
   drift, and delete the `Known_issues.md` entry. A P2P case that then fails
   for a reason T1 did not cause is recorded in `Known_issues.md`, and the
   session stops for the user rather than fixing it.
3. `maintain_replay`: add `--solve-outputs both|gradient` (default `both`) to
   the option table, `print_usage` and the file-header comment. The `solve`
   lambda passes the chosen value. `--gradient-out`/`--gradient-ref` work in
   both modes.
4. Add one `TEST` to each of `tstLaplaceSolve.hpp` and
   `tstCartesianTaylorSolve.hpp`, named `solveOutputsSelectWork`, on the
   file's own particle set and configuration constants: `LS_NCOMPS = 1` in
   LaplaceSolve (`tests/tstLaplaceSolve.hpp:137`), `CTS_NCOMPS = 3` in
   CartesianTaylorSolve (`tests/tstCartesianTaylorSolve.hpp:150`). The
   `NComps = 3` per-component loops are covered by the CartesianTaylorSolve
   case; P2P's and L2P's guarded loops are basis-independent. Neither
   fixture hands its callback the solver (`with_laplace_solve`,
   `tests/tstLaplaceSolve.hpp:807-808`; `with_cartesian_taylor_solve`,
   `tests/tstCartesianTaylorSolve.hpp:497-499`), so each case has its own
   short body that sets up one solver, in the pattern of
   `testReportingSwitch` (`tests/tstLaplaceSolve.hpp:2362-2380`). One tree,
   then in order:
   - (a) `PotentialAndGradient` → copy `potential` P₀ and `gradient` G₀.
   - (b) `PotentialAndGradient` again → G₁, P₁. The floors are
     `f_G = max|G₁−G₀|` and `f_P = max|P₁−P₀|`.
   - (c) `Gradient` → assert `potential().extent(0) == 0` and
     `max|G−G₀| ≤ tol_G`.
   - (d) `Potential` → assert `gradient().extent(0) == 0` and
     `max|P−P₀| ≤ tol_P`.
   - `tol_X = max( f_X, 16·DBL_EPSILON·max|X₀| )`, `max|X₀|` reduced over
     ranks. One repeat is one sample of HIP's run-to-run noise, and on
     Serial the gradient-off kernels round the potential by about an ulp
     (log `## T1`).
   - (e) Failure direction: scale one owned particle's charges by 2 on every
     rank that owns any, solve `Gradient`, and assert `max|G−G₀|` over ranks
     `> f_G`. This proves the comparison is not vacuous.
   - On `Kokkos::Serial` additionally assert `f_G == 0`, `f_P == 0`, and
     that (c)'s gradient equals `G₀` bitwise.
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

**Met.** Commits `ad088a1` (API, callers, README, tests) and `9c190f1`
(the (c)/(d) bound the user set). Job `f3qxWb8vpDQK` on HEAD `9c190f1`, clean
`src tests`: `rc_serial=0 rc_hip=0`, 18/18 SERIAL and 8/8 HIP.
`solveOutputsSelectWork` passed on every rank of all four binaries; (e)'s
`perturbed_dG` was 120–3315 against floors of at most `1.2e-10`. On Serial
`f_G = f_P = grad_only_dG = 0` at np 1–6; `pot_only_dP` reached `7.3e-12`
(CTS np 5), under `tol_P = 3.0e-10`. `LaplaceSolve.bitForBitArtifacts`
passed. The targets built with only the pre-existing `-Wpass-failed`
occupancy warnings in `UpwardSweep`/`DownwardSweep` M2M/M2L kernels; the
build took three `make` calls because `Canopy_Test_RebalanceDiag_MPI_SERIAL`
and `nan_replay` are not targets, and those two files pass `-fsyntax-only`
with the project's flags. Both Conventions greps return nothing, and
`git show ad088a1 --stat` lists `README.md`.

### V1 — Measure `gradient` against `both` on the 483k replay; keep or revert — **DONE** (REJECT)

**Depends on:** T1.

**Fill in:** `scripts/tuolumne/solve_work_trim_v1.flux` (new; BSD header),
`README.md` (Future Optimizations).

**Removes:** on KEEP, `README.md`'s Future Optimizations entry "A gradient-only
solve" (`README.md:855-861`). On REJECT, T1's commits (one `git revert`
range); the README entry stays, extended with one sentence giving the
measured improvement and the job ID. What becomes of Beatnik's entry is H1's.

**Reference:** `scripts/tuolumne/opt_profile/run_opt_profile.flux:34`
(`DATA`), `:65-85` (the `launch` helper), `:99-103` (the replay lines),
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
   - **REJECT** otherwise. `git revert` T1's range, and extend the README
     entry with the measured improvement and job ID.
   - Either way, the log's `## V1` section records the verdict, both metrics'
     percentages at each rank count, the job ID and the verdict commit: H1
     copies them into the hand-over.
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

**Met.** Verdict **REJECT**. Two jobs of
`scripts/tuolumne/solve_work_trim_v1.flux` ran one staged binary (T1's,
`stage_e1833ca`) in both modes, each ending `### suite status=0` in about
1.7 min. Job `f3qxhkbWrXnX`: `rep_exact_*:solve:p2p_total+l2p` +0.008 %
(np01 +0.185 %, np04 −0.175 %), `drv_call_wall` −0.004 %. np04 was within 5
points of 0 %, so job `f3qxjPRqMzwZ` repeated it: target −0.122 % (np01
−0.105 %, np04 −0.140 %), `drv_call_wall` −0.264 %. `l2p` alone improves
7–14 % but is under 0.1 % of `p2p_total` (R4). The four `REPLAY_FIELD` lines
report `rel` 2.06e-15, 2.75e-15, 2.23e-15, 2.11e-15. `compare.csv` and
`compare2.csv` are under `/p/lustre5/stewartj/Canopy/opt_solve-work-trim/`.
By the user's decision, T1 is **not reverted on this branch**: the branch
is not merged into `develop`, and only the design updates are carried there.
The REJECT exit-criterion line (`git log` shows the revert) is therefore
replaced by: `README.md`'s "A gradient-only solve" entry gives the
measurement and says the change is not merged (commit `35b3f81`), and
`tasks/canopy0.md` C8 is **REJECTED**.

### H1 — Write the Beatnik hand-over for V1's verdict — **NOT STARTED**

**Depends on:** S1, V1 (either verdict).

**Fill in:** `tasks/handover_solve-work-trim.md`: the header's **Canopy
branch:**, **Canopy commits:**, **Beatnik read at:** and **Sections:** lines,
and section `## B2`.

**Removes:** nothing.

**Reference:** the log's `## T1` and `## V1` sections (commits, verdict,
numbers, job ID). Approach, "The enum" and "The hand-over file". Beatnik,
read-only, at the anchors in Current state. Beatnik's build and run rules,
which B2 cites for Beatnik's session: `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/systems/tuolumne/claude.md`
(spack mode: `spack install` in the dev env, never a hand-built cmake;
never launch on a login node). The FmmScan job script is
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/scripts/tuolumne/t5_fmm_scan.flux`. Its run time is 82 s of launch wall
(job `f3aPSQYSVTpb`, `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy/add-canopy-progress-log.md:1238-1239`);
a dev `spack install` after a change to `Beatnik_FarFieldInterface.hpp`
takes 10–11 min wall, 90–100 CPU min (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`, entry
"Instantiate the six Canopy basis/order arms once").

**Do:**
1. Re-read every Beatnik anchor below at Beatnik's current HEAD (read-only).
   Where a line moved, cite the new range; where the quoted text is gone,
   stop and record it in the log. Update **Beatnik read at:**.
2. Update the header: **Canopy commits:** gets T1's range and V1's verdict
   commit; **Canopy branch:** gets the merge SHA if `opt/solve-work-trim` is
   merged into `develop`, else "not merged".
3. **On KEEP**, write `## B2 — Adapter: ask Canopy for only the output each
   contraction reads` (required), with:
   - **Target:** `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp`, at these anchors: `Impl::solve` decl `:844-845`
     ("`Solver::solve` with `compute_gradient = true`."), `ImplFor::solve`
     `:931-936` (`particles, /*compute_gradient=*/true );`), the call
     `:1669-1673` ("Step 4: one traversal, gradient on."), the Step 5
     contraction `:1676-1712`, and the header section "ONE CANOPY SOLVE, TWO
     CONTRACTIONS" `:88-129`. `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:150-154` ("**Canopy
     always computes the potential.**").
   - **Applies when:** the dev env's Canopy clone
     (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy`) is at a `develop`
     containing T1's range. From that pull on, Beatnik does not compile
     without at least step (a) below: `Canopy::Solver::solve` takes a
     `Canopy::SolveOutputs`, an `enum class` that no `bool` converts to, and
     Canopy has no `bool` overload. The compile error is "no matching
     function … `solve`" at `ImplFor::solve`.
   - **Edit:**
     - (a) The enum, quoted whole with its header
       (`src/Canopy_Helpers.hpp`, in Beatnik's dev env
       `/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy/src/Canopy_Helpers.hpp`)
       and the two helpers, and the new call
       `_solver->template solve<…>( particles, outputs )`. The minimal
       compile fix, alone, is `Canopy::SolveOutputs::PotentialAndGradient`
       in place of `/*compute_gradient=*/true`; it computes what Beatnik
       computes now.
     - (b) `Impl::solve( aosoa_type&, Canopy::SolveOutputs )`, and its doc
       line naming the parameter. `ImplFor::solve` forwards it.
     - (c) At the call, choose the output from `contraction` through a
       `switch` with no `default`, so a new `Contraction` enumerator fails to
       compile under `-Wswitch`: `Curl` and `Trace` → `Gradient`,
       `Potential` → `Potential`. Give the code.
     - (d) In Step 5, the `Potential` branch throws `std::logic_error` naming
       the branch if `phi.extent( 0 ) != num_local`; the `Curl`/`Trace`
       branches throw if `gradient.extent( 0 ) != num_local`. A wrong mapping
       in (c) then fails loudly instead of reading a zero-extent view. Give
       the code.
     - (e) Rewrite the header text at `:88-129` that calls the potential a
       third read of the same traversal (`:116-125`) and "`compute_gradient =
       true`" (`:91`): each evaluation asks Canopy for the one output it
       reads; `evaluatePotential` asks for `Potential`, `Curl`/`Trace` for
       `Gradient`.
     - (f) Delete the `Optimizations.md` entry "Canopy always computes the
       potential" (quote it).
   - **Evidence:** V1 KEEP; `rep_exact_np01` and `rep_exact_np04`
     percentages for `solve:p2p_total+l2p` and `solve:drv_call_wall`; V1's
     job ID; T1's commits; the unit test `solveOutputsSelectWork` that shows
     the `Gradient` result matches `PotentialAndGradient` within run-to-run
     spread (bitwise on Serial).
   - **Verify** (Beatnik's session, in Beatnik's dev env, per
     `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/systems/tuolumne/claude.md`):
     1. Before pulling Canopy or editing, submit `t5_fmm_scan.flux`
        **twice** on the existing install. These are the baselines; rows that
        differ between them set each row's run-to-run spread.
     2. Pull the Canopy clone to the `develop` named in **Applies when:**,
        apply (a)–(f), one `spack install`, submit `t5_fmm_scan.flux` once.
     3. Pass: the install succeeds; `Beatnik_Test_FmmScan` exits 0; every
        printed row (velocity and potential errors, every rank and backend
        row) is identical to the baselines or within the spread they show.
        The velocity rows cover `Gradient`; the potential rows cover
        `Potential`.
     4. Failure direction: a row outside the spread is a defect in (c) or in
        Canopy's T1, not noise, and no tolerance is widened. The extent
        checks in (d) are the loud failure for a wrong mapping.
     5. Expected cost: 82 s per scan, 10–11 min per install.
4. **On REJECT**, write `## B2 — Record the rejected gradient-only solve`
   (advisory), with:
   - **Target:** `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md:150-154` ("**Canopy always computes the potential.**").
   - **Applies when:** now.
   - **Edit:** keep the entry, rewritten to state that Canopy measured a
     gradient-only solve on its 483k replay and rejected it, with the
     percentages and job ID, so the entry is not reopened without new
     evidence. Give the replacement text whole. State in the same field that
     Canopy's `Solver::solve` keeps its `bool compute_gradient` signature on
     `develop`, so Beatnik's adapter needs no change.
   - **Evidence:** V1 REJECT, both metrics at both rank counts, the job ID,
     T1's range and the revert commit.
   - **Verify:** `grep -n "Canopy always computes the potential" Optimizations.md`
     finds the rewritten entry with the job ID. No build or run.
5. Commit the hand-over file in Canopy (`docs(tasks): …`). Append `## H1` to
   this log with that commit.

**Exit criterion:**
- The hand-over file has `## B1` and `## B2`, and the Conventions table's
  hand-over grep passes (five fields per section).
- Every Canopy SHA in the header resolves: `git cat-file -e <sha>` succeeds
  for each.
- On KEEP: B2's **Edit:** contains the `SolveOutputs` enum text verbatim as in
  `src/Canopy_Helpers.hpp`, the minimal-fix line, the `switch`, both extent
  checks, and the `Optimizations.md` deletion; and
  `grep -n "bool compute_gradient" src/Canopy_Solver.hpp` returns nothing,
  which is the break B2 announces. On REJECT: that grep finds the parameter,
  and B2 says no Beatnik code change follows.
- Failure direction: `git show --stat <H1 commit>` lists only the hand-over
  file and this log, and no command in the `## H1` log section builds, runs
  or writes under `/g/g20/stewartj/spack_envs/`.

## Known risks

**R1 — HIP run-to-run nondeterminism looks like a changed gradient.**
Canopy is bitwise-reproducible only on Serial at np 1–2
(`tests/tstLaplaceSolve.hpp:1211-1223`). A HIP diff between `Gradient` and
`PotentialAndGradient` could be either cause. T1's floor (two
`PotentialAndGradient` solves) samples the nondeterminism once, which job
`f3qx59qb1nsy` showed is too few to bound it. The bound is
`max( floor, 16·DBL_EPSILON·max|X₀| )`, set by the user after that job (log
`## T1`); step (e) shows a real change exceeds it by at least 11 orders of
magnitude.

**R2 — Beatnik stops compiling after it pulls Canopy `develop` with T1.** It
presents, in a Beatnik session, as "no matching function … `solve`" at
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp:931-936`. It is the expected effect of
replacing the `bool` (Deliberate deviations), and the hand-over's B2 is its
fix. If it is reported before H1 has written B2, H1 is the next task; Canopy
gets no `bool` overload.

**R3 — The saving is too small to measure.** P2P's per-pair cost is dominated
by the `sqrt` and division, and the potential adds one FMA per component. The
expected gain is a few percent of `p2p_total`. A REJECT within noise on np 4
needs the second job V1 names. A REJECT on np 1, which is not communication
dominated, is final.

**R4 — `l2p` unchanged while `p2p_total` improves.** This is expected (see the
`l2p_evaluate` deviation). It is not a defect, and the sum is the metric.

**R5 — A hand-over anchor has drifted by the time Beatnik applies it.**
Beatnik keeps changing after H1 reads it. Each **Target:** carries a quoted
line next to its range and the header names the Beatnik commit read, so the
Beatnik session finds the anchor by text. A quoted line that is gone at H1
time stops H1 (its Do step 1).
