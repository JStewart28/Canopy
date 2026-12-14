# Solve work trim — progress log

Session record for solve-work-trim. Companion to `solve-work-trim.md`, which
holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `solve-work-trim.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced, all in Canopy (no task commits in Beatnik). A
reviewer finds the task's diff from this line; without it, the diff has to
be guessed from file history, and a guess that includes a neighbor's commit reviews the wrong code.
**Follow it with `**Jobs:**`** when jobs verified the exit criterion — each
job's ID, script, output path, and the direction it showed — and the build
directory or install the binaries live in, so a review can verify the task
from that output instead of rebuilding or queueing another run.

Reviews of a task are recorded here too, as `## <ID> review` sections written
by `review-task`, and a feature-wide sweep as `## Sweep`. They follow the same
rules, end with the same `**Affects:**` line, and are how a later session
learns what a review required. A review states whether it rebuilt: it quotes
the empty `git diff <impl commits>..HEAD -- src tests examples CMakeLists.txt cmake`
that let it reuse the recorded binaries, or names the targets it rebuilt and
why.

**End each section with `**Affects:**`** — the later task IDs whose stated plan
this entry changes, one clause each on how, or `none`. A finding that
invalidates a later task is worthless if the session starting that task has to
read the whole log to notice it; this line is the index that makes it findable.

Worth recording, because none of it is recoverable from the code afterwards:
semantic decisions and what forced them, signature changes and why they could
not stay as they were, bugs that only running revealed, measured numbers, and
approaches tried that did not work. Record too where the implementation
departed from the task's stated **Do** steps, and why — a task marked `**DONE**`
that was done differently than it was written is the quietest way for a design
to stop describing the code.

## S1

**Commits:** `c23aedf` (`docs(tasks): mark solve-work-trim S1 done; cite fee4db3 for opt-ilist-build T2`, design doc only), then the commit that adds this section and `tasks/handover_solve-work-trim.md` (`docs(tasks): Beatnik hand-over B1 for solve-work-trim S1`). No Beatnik commits.

No jobs: S1 builds and runs nothing.

- **Do step 1, staleness check.** `grep -n "std::unordered_set<M2LKey"
  src/Canopy_DownwardSweep.hpp` prints one line, `:2612`. Brace matching from
  `if ( !_dense_key_classify )` at `:2351` closes the branch at `:2759`, so the
  set is hash-map-path only. The dense path's count is at `:2968-2981`
  (`_m2l_demanded_op_count = static_cast<int>( std::min( n_distinct_sz, demand_cap ) )`
  under `TIMER_ILIST_S3_INSTRUMENTATION`). Both defaults read
  `bool dense_key_classify = true;` (`src/Canopy_Solver.hpp:170`, Beatnik
  `src/Beatnik_Params.hpp:532`). The entry is stale; B1 was written.
- **Beatnik read at `035c18a`**, from
  `git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik rev-parse --short HEAD`
  (read-only; no other git command was run in the Beatnik clones). The entry
  sits at `Optimizations.md:145-149` there, as the design cites.
- **`0e34dc4` → `fee4db3`.** The design cited opt-ilist-build T2 as `0e34dc4`,
  which does not resolve here: PR #26 was squash-merged as `fee4db3`
  ("Opt/ilist build (#26)"), an ancestor of `develop` and `HEAD`. The design
  (`:43`, `:377`, S1 Do step 3) now cites `fee4db3`, keeping `0e34dc4` only as
  the pre-squash T2 commit. B1's **Applies when:** and **Evidence:** cite
  `fee4db3`; `0e34dc4` appears only as the T2 commit named in
  opt-ilist-build's log. The design's Current state line about the hand-over
  file was updated to say it now exists.
- **Decisions taken as given (from the prompt):** the header's **Canopy
  commits:** reads "none yet (T1 not started)"; **Canopy branch:** reads
  `opt/solve-work-trim`, not merged; **Sections:** lists B1 as advisory, since
  no build breaks without it. B1's **Edit:** quotes the whole five-line bullet
  verbatim, from "- **Profiling builds' demanded-key set costs 11–33 % of
  stage 3.**" through "Observed in canopy_profiling O9 (`## O9`)."
- **Implementation choices.** B1's **Verify:** adds a second grep confirming
  the following "Canopy always computes the potential" entry survives, so an
  over-deletion is caught. The hand-over grep counts 5 fields for 1 `## B`
  section; the four header lines each match `^\*\*…:\*\*`.

**Affects:** H1 updates the hand-over header lines S1 wrote (**Canopy
commits:**, **Canopy branch:**, **Sections:**) and adds B2; B1's anchors are
recorded at Beatnik `035c18a`, and H1 re-reads Beatnik HEAD and updates
**Beatnik read at:** if it has moved.

## S1 review

**Verdict:** Passed
**Reviewed:** `c23aedf^..dbd23cc` (`tasks/solve-work-trim.md`, `tasks/handover_solve-work-trim.md`, this log; no file outside `tasks/`)
**Evidence:** no job; the criterion is greps and file reads, re-run on the
login node at `dbd23cc`. Nothing rebuilt:
`git diff dbd23cc..HEAD -- src tests examples CMakeLists.txt cmake` is empty,
and S1 has no binaries. What each check showed:
- `grep -n "std::unordered_set<M2LKey" src/Canopy_DownwardSweep.hpp` prints
  only `:2612`. Brace matching from `if ( !_dense_key_classify )` at `:2351`
  closes at `:2759`, followed by the dense `else`; the dense count is
  `_m2l_demanded_op_count = static_cast<int>( std::min( n_distinct_sz, demand_cap ) )`
  at `:2979-2980` under `TIMER_ILIST_S3_INSTRUMENTATION`.
  `src/Canopy_Solver.hpp:170` and Beatnik `src/Beatnik_Params.hpp:532` both
  read `bool dense_key_classify = true;`.
- The hand-over file has the four header lines; the Conventions hand-over grep
  counts 5 fields against 1 `## B` section. B1's quoted bullet matches Beatnik
  `Optimizations.md:145-149` verbatim, and `:150` is the "Canopy always computes
  the potential" entry B1 says survives. Beatnik's checked-out branch
  `large-rollup` is at `035c18a6`, the **Beatnik read at:** value.
- `fee4db3` resolves, is "Opt/ilist build (#26)", and is on `develop` and
  `origin/develop`, so **Applies when:** now holds. The 6.093e-03 s → 4.41e-06 s
  (+99.9 %) figures are at `tasks/opt-ilist-build-progress-log.md:950`.
- Failure direction: `git show --stat dbd23cc` lists only the hand-over file
  and this log, and `c23aedf` only this design; neither names a Beatnik
  commit. The Beatnik dev env's Canopy clone is on `develop` (its `.git/HEAD`),
  and `grep -n "\.\./beatnik\|\.\./canopy\|spack install"` on this log finds
  nothing.
- `review_checks.py --range c23aedf^..dbd23cc`: no candidates (no file
  outside `tasks/`). No prompt file `tasks/solve-work-trim_S1.md` remains.

The `0e34dc4` → `fee4db3` re-citation in the design (log `## S1`) is a
cosmetic correction inside the implementer's authority and is not a finding.

1. [nit] `tasks/handover_solve-work-trim.md` B1 **Evidence:** and
   `tasks/solve-work-trim.md:43-46` call the measurement "the V1 compare"
   of opt-ilist-build. That design has no V1; line 950 sits in its `## T6`
   log section (the T6 acceptance compare). The line number is right, so a
   reader finds it; the label is inherited from the design, which S1 was told
   to copy. Accepted.
2. [nit] `tasks/handover_solve-work-trim.md` has no `SPDX-License-Identifier`
   line, which the Conventions row "New files carry the BSD-3-Clause header"
   reads as covering. No markdown file in the repository carries one, and the
   row cites code and job scripts as its precedent. Accepted; the sweep can
   settle whether the row covers `tasks/` markdown.
3. [nit] `tasks/solve-work-trim.md:3` still reads **Status:** NOT STARTED
   with S1 **DONE**. Accepted; the next implementing task can set it.

**Affects:** none.

## T1

**Commits:** `ad088a1` (API, every caller, `maintain_replay --solve-outputs`,
README, P2P test repair, `solveOutputsSelectWork` in both files, the job
script), `9c190f1` (the (c)/(d) bound below, and the job script naming its
saved ctest logs by jobid). Range `59e0a67..9c190f1`.
**Jobs:** `f3qxWb8vpDQK`, `scripts/tuolumne/run_ctest_swt_T1.flux`, output
`build-tuolumne/canopy-ctest-swt-t1.f3qxWb8vpDQK.log` (ctest detail in
`build-tuolumne/swt_T1_{serial,hip}.f3qxWb8vpDQK.LastTest.log`), binaries in
`build-tuolumne/`. HEAD `9c190f1`, `git status --porcelain -- src tests`
empty. `rc_serial=0 rc_hip=0`: 18/18 SERIAL, 8/8 HIP. Both directions shown:
(c)/(d) within the bound, (e)'s `perturbed_dG` 120–3315 against floors of at
most `1.2e-10`. The earlier job `f3qx59qb1nsy` (HEAD `ad088a1`) failed on
the tolerance described below; its logs stay beside this one.

Signatures. `Solver::solve( AoSoA&, SolveOutputs )`,
`DownwardSweep::execute( …, SolveOutputs, … )`, `DownwardSweep::run_l2p( …,
SolveOutputs )` and `P2P::execute( …, SolveOutputs )` replace their
`bool compute_gradient`, with no overload. `SolveOutputs` and
`wants_potential`/`wants_gradient` are in `src/Canopy_Helpers.hpp`. Kernels
capture host `bool`s `want_potential`/`want_gradient` by value. `solve()`
reallocates `_potential` to zero extent only when its extent is not already
0, mirroring the gradient branch. P2P's ghost gather and the level-3
`MPI_Reduce` sit outside every mode branch.

Decisions (from the prompt, recorded as instructed):
- The LaplaceSolve case uses `LS_NCOMPS = 1`; the CartesianTaylorSolve case
  (`CTS_NCOMPS = 3`) covers `NComps = 3`. Each case sets up its own solver
  with the file's generator and constants, since neither fixture hands its
  callback the solver.
- T1 repairs `Canopy_Test_P2P_*`: `tests/tstP2P.hpp`'s two-particle
  `TreeBuilder` takes the six-element tolerance the file uses elsewhere. No
  further compile error came from that drift. P2P passed at np 1–6, so no
  new `Known_issues.md` entry; the old one is deleted.
- `tests/tstSingleSolve.hpp` forwards `testFullSolve`'s runtime `bool` as
  `compute_gradient ? PotentialAndGradient : Potential`; its signature is
  unchanged.

Only running revealed: the design's original (c)/(d) bound,
`max|X−X₀| ≤ f_X`, failed in job `f3qx59qb1nsy`, for reasons that are not a
T1 defect.
- Serial: `f_P = 0` but `pot_only_dP` was `2.3e-13`–`4.5e-13` in every
  LaplaceSolve run and `7.3e-12` in CartesianTaylorSolve np 5 (an ulp or two
  of potentials of order `1e3`–`1e4`). With the gradient off, `l2p_evaluate`
  and P2P take a different code path for the potential and the compiler
  rounds it differently. The gradient stayed bitwise (`grad_only_dG = 0`
  everywhere).
- HIP: one `PotentialAndGradient` repeat is one sample of the run-to-run
  noise, so (c) or (d) landed above it on some ranks counts (e.g. CTS np 1
  `pot_only_dP = 2.9e-11` vs `f_P = 1.5e-11`; LaplaceSolve np 3
  `pot_only_dP = 2.3e-13` vs `f_P = 0`).

The user decided (question after `f3qx59qb1nsy`, answer A): (c) and (d)
pass when `max|X−X₀| ≤ max( f_X, 16·DBL_EPSILON·max|X₀| )`, `max|X₀|`
reduced over ranks, on every backend. On `Kokkos::Serial` the case also
asserts `f_G == f_P == 0` and `grad_only_dG == 0`, so the `Gradient` path
Beatnik uses stays bitwise. Commit `9c190f1` implements it; the design's
T1 Do step 4, the Conventions row "Selected outputs …" and R1 state it.
Measured in `f3qxWb8vpDQK`: `tol_P`/`tol_G` are `5.5e-12`/`3.0e-11`
(LaplaceSolve) and `3.0e-10`/`1.2e-9` (CTS); the largest (c)/(d) diff was
`1.2e-10` (CTS HIP np 4 `grad_only_dG`), and (e) exceeds the bound by more
than 11 orders of magnitude.

Departures from the Do steps, within the implementer's authority:
- Build. The one `make -j 32` stopped at
  `No rule to make target 'Canopy_Test_RebalanceDiag_MPI_SERIAL'`: the stem
  is not registered in `tests/CMakeLists.txt`. `nan_replay` failed the same
  way: it is a standalone project (`examples/04_nan_replay/CMakeLists.txt`).
  The remaining targets were built in two further `make` calls
  (`build-tuolumne/build{,2,3}.log`), and the four solve-test targets were
  rebuilt after `9c190f1` (`build4.log`). `tests/tstRebalanceDiag.hpp` (via a
  TU in `build-tuolumne/syntax_check/`) and `nan_replay.cpp` pass
  `-fsyntax-only` with the MultiSolve SERIAL target's defines, includes and
  HIP flags. The Build budget row now says so. The only warnings are the
  pre-existing `-Wpass-failed` occupancy notes on `UpwardSweep` M2M and
  `DownwardSweep` M2L fallback kernels, which T1 does not touch.
- No `.clang-tidy` and no `compile_commands.json`, so no clang-tidy run.
- Design corrections from the prompt: the Callers table counts
  (`tstFarFieldContract.hpp` 2 sites, `tstSingleSolve.hpp` forwarding a
  runtime value, `nan_replay.cpp:15` header comment; `tstMultiSolve.hpp` and
  `tstDownwardSweep.hpp` recounted from the grep), **Status:** IN PROGRESS
  (S1 review nit 3), and the Current state bullets T1 made false.
  canopy0 C8 is **DONE** with a **Met.** paragraph naming this T1.

**Affects:** V1 stages `build-tuolumne/maintain_replay` (built at `ad088a1`;
`9c190f1` changes only tests and the job script) and reverts
`59e0a67..9c190f1` on REJECT. H1 hands over the same range and should state
the Serial ulp on the potential with the gradient off, and that the
`Gradient` result is bitwise on Serial.

## T1 review

**Verdict:** Passed
**Reviewed:** `ad088a1^..9c190f1` (`59e0a67` and `8020d1f` touch only `tasks/`)
**Evidence:** implementing session's job `f3qxWb8vpDQK`, output read —
`scripts/tuolumne/run_ctest_swt_T1.flux`,
`build-tuolumne/canopy-ctest-swt-t1.f3qxWb8vpDQK.log`; COMPLETED, exit 0,
queue wait 0 s, run time 8.6 min. Nothing rebuilt:
`git diff 9c190f1..HEAD -- src tests examples CMakeLists.txt cmake` is empty.
The job echoes `git HEAD: 9c190f1`; every binary it ran is newer than every
`src/` and test header it includes, and `git status --porcelain -- src tests
examples` is clean. Both directions:
- SERIAL np 1–6 (LaplaceSolve, CartesianTaylorSolve, P2P) 18/18, HIP np 1–4
  (LaplaceSolve, CartesianTaylorSolve) 8/8, `rc_serial=0 rc_hip=0`.
  `LaplaceSolve.bitForBitArtifacts` OK at SERIAL np 1–2 (skipped elsewhere by
  design). `solveOutputsSelectWork` OK on every rank of all four binaries.
- Serial: `f_P = f_G = grad_only_dG = 0` at every rank count; `pot_only_dP`
  at most `7.3e-12` (CTS np 5) against `tol_P = 3.0e-10`. HIP: largest
  (c)/(d) difference `1.16e-10` (CTS np 4 `grad_only_dG`) against
  `tol_G = 1.18e-9`.
- Failure direction (e): `perturbed_dG` 120–3315 against floors at most
  `1.16e-10`.
- Build logs `build-tuolumne/build{,2,3,4}.log` name exactly the Build budget
  targets less the two non-targets the log records, and carry only the
  pre-existing `-Wpass-failed` warnings.

Checks: both Conventions greps (`bool compute_gradient` in the three headers;
`solve<…>( x, true|false )` / `compute_gradient=*/`) return nothing;
`git diff ad088a1^..9c190f1 -- src` has no `KOKKOS_ENABLE_`,
`MPI_COMM_WORLD`, or history phrasing; `tests/CMakeLists.txt` is untouched;
`git show ad088a1 --stat` lists `README.md`. Kernels in `P2P::execute` and
`run_l2p` capture host `bool`s `want_potential`/`want_gradient`; the
level-3 profiling rerun sizes and zeroes `pot_scratch` only under
`want_potential`; the pair count and `MPI_Reduce` sit outside every mode
branch. `Solver::solve` reallocates the unrequested view only when its extent
is non-zero. `review_checks.py`: K4 candidates are the pre-existing
zeroing in `solve()`, the profiling-only scratch zeroing, and test host
copies (dismissed). The S4 `compute_gradient` hits are the basis
`l2p_evaluate` contract (Deliberate deviations), the commented-out code in
`example_full_fmm.cpp` the design leaves alone, and `testFullSolve`'s
unchanged `bool` parameter. **Removes:** every listed item is gone, including
the `Known_issues.md` P2P entry. No prompt file `tasks/solve-work-trim_T1.md`
remains. canopy0 C8 is **DONE** with a **Met.** naming this T1.

1. [nit] `tests/tstLaplaceSolve.hpp` and `tests/tstCartesianTaylorSolve.hpp`,
   `testSolveOutputsSelectWork`: the `ASSERT_EQ` on the selected view's
   extent in (c) and (d) returns from the failing rank before the
   `MPI_Allreduce` in `global_max_abs_diff`, so a failed extent check on some
   ranks hangs the others until the ctest timeout instead of failing. It only
   affects how a failure presents. `EXPECT_EQ` plus skipping the host copy
   would fail cleanly. Accepted.

**Affects:** none.

## V1

**Commits:** `35b3f81` (verdict: job script `scripts/tuolumne/solve_work_trim_v1.flux`, README "A gradient-only solve", `tasks/canopy0.md` C8 REJECTED); this log/design commit follows it. No revert (user decision below).

**Jobs:** (both from stage `/p/lustre5/stewartj/Canopy/opt_solve-work-trim/stage_e1833ca`, COMMIT `e1833ca`, DIRTY empty, `maintain_replay` md5 `a6a3830c23a5dda909217123e073462d`; RelWithDebInfo, profiling ON level 2)
- `f3qxhkbWrXnX`, `solve_work_trim_v1.flux <stage> /p/lustre5/stewartj/Canopy/opt_solve-work-trim`, log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-swt-v1.f3qxhkbWrXnX.log`, runs `runs_both/`, `runs_grad/`, `compare.csv`. Target +0.008 % (KEEP by the glob, but np04 −0.175 %, within 5 points of 0 %).
- `f3qxjPRqMzwZ`, same with suffix arg `2`, log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-swt-v1.f3qxjPRqMzwZ.log`, runs `runs_both2/`, `runs_grad2/`, `compare2.csv`. Target −0.122 % (REJECT). This is the verdict job.

Both end `### suite status=0`; every launch has `REPLAY_DONE`; `REPLAY_CONFIG` shows `solve_outputs=both`/`gradient` as intended; np04 binding is one GPU per rank (mpibind lines). Job wall 1.70 min and 1.73 min (launches 17–27 s).

**Verdict: REJECT.**

| Metric | Job | np01 | np04 | Summed (glob) |
|---|---|---|---|---|
| `solve:p2p_total+l2p` | f3qxhkbWrXnX | +0.185 % | −0.175 % | +0.008 % (KEEP) |
| `solve:drv_call_wall` | f3qxhkbWrXnX | +0.057 % | −0.078 % | −0.004 % (REJECT line, guard met) |
| `solve:p2p_total+l2p` | f3qxjPRqMzwZ | −0.105 % | −0.140 % | −0.122 % (REJECT) |
| `solve:drv_call_wall` | f3qxjPRqMzwZ | −0.240 % | −0.294 % | −0.264 % (REJECT line, guard met) |

Quoted `compare` lines:
- Job 1: `KEEP rep_exact_*:solve:p2p_total+l2p: base 7.496015e-01 s  new 7.495389e-01 s  improvement +0.0%`; `REJECT rep_exact_*:solve:drv_call_wall: base 9.574847e-01 s  new 9.575260e-01 s  improvement -0.0%`.
- Job 2: `REJECT rep_exact_*:solve:p2p_total+l2p: base 7.500303e-01 s  new 7.509463e-01 s  improvement -0.1%`; `REJECT rep_exact_*:solve:drv_call_wall: base 9.572219e-01 s  new 9.597522e-01 s  improvement -0.3%`.

`l2p` alone: +14.3 %/+7.5 % (job 1), +14.0 %/+6.9 % (job 2) at np01/np04, but it is ~4e-4 s against ~0.38 s of `p2p_total` (R4). The P2P potential FMA is not measurable (R3). The np01 target is negative in the second job, so per R3 the REJECT is final.

`REPLAY_FIELD` (level 2013, `field_scale` 5.088135e+04): job 1 np01 `rel=2.056788e-15`, np04 `rel=2.751549e-15`; job 2 np01 `rel=2.234410e-15`, np04 `rel=2.106367e-15`. All ≤ 1e-12.

Decisions:
- Reused T1's binaries: `git diff 9c190f1..HEAD -- src examples` was empty; nothing built. `<L>` = 2013 (confirmed by `ls`).
- Gradient files go to `<out_dir>/grad_np<n><suffix>.f64` rather than inside `runs_both/`, so the run directories hold only logs; the script takes an optional suffix so the second job writes `runs_both2/`/`runs_grad2/`.
- Verdict read on the two glob metrics; per-rank-count percentages from a second `compare` with per-config specs.
- **User decision on REJECT (question result):** do not revert T1 on this branch. The branch is not merged into `develop`; a separate session merges only the design updates there and rules this optimization out. This replaces the exit-criterion line "on REJECT, `git log` shows the revert and `grep -n "bool compute_gradient" src/Canopy_Solver.hpp` finds the parameter" — neither holds on this branch.
- **User decision on wording:** README entry is the pre-T1 text (describing `develop`'s `bool` solve) with "not yet implemented" → "not implemented: measured with no gain", plus a sentence giving −0.12 % and both job IDs. On this branch that entry describes `develop`, not the branch's own `solve`. canopy0 C8 status → **REJECTED** (measured, reverted), pointing here.
- Design-doc cosmetic fixes: V1 **Reference** line ranges (`:65-85` helper, `:99-103` replay lines), V1 **Removes** README range (`:855-861`).

**Affects:** H1 — copy the REJECT verdict, the table above, jobs `f3qxhkbWrXnX`/`f3qxjPRqMzwZ`, T1 range `59e0a67..9c190f1` (`ad088a1`, `9c190f1`) and verdict commit `35b3f81`; the hand-over says no Beatnik code change follows because T1 does not reach `develop` (Beatnik's `bool` call stays valid; there is no B2 break). Any review/sweep must not expect a revert on this branch.
