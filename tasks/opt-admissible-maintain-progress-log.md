# Cheaper kept-tree maintenance and empty-cell skipping under `AdmissibleTopology` — progress log

Session record for opt-admissible-maintain. Companion to `opt-admissible-maintain.md`, which holds the design, the
task sequence and the risks; this file holds what actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `opt-admissible-maintain.md` can cite it by ID.
No dates: the order of the sections is the chronology. If a session covers more
than one task, name them all; if it belongs to no task, name the topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run.

Reviews of a task are recorded here too, as `## <ID> review` sections written
by `review-task`, and a feature-wide sweep as `## Sweep`. They follow the same
rules, end with the same `**Affects:**` line, and are how a later session
learns what a review required.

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

## T1

**Commits:** the single commit that adds this section, subject `feat(solver): add Solver::upward() and Solver::p2p() diagnostic accessors` (`git log -1 --format=%H -- tasks/opt-admissible-maintain-progress-log.md` at the end of T1; its SHA cannot be written into itself).

- `build-tuolumne/` was absent in `$CLONE`; created it and ran `../run_cmake_tuolumne.sh` from inside it after `source /usr/workspace/stewartj/spack/share/spack/setup-env.sh && spack env activate ${HOME}/spack_envs/tuolumne_trilinos`. Configure succeeded first try. The directory is ignored by git.
- Added `upward()` above and `p2p()` below the existing `downward()` (`src/Canopy_Solver.hpp:773-775`), under the unchanged "Read-only access to internal sweep stages" comment, so the three sweep accessors read in pipeline order.
- `make -j 16 Canopy_Test_MultiSolve_MPI_SERIAL` exited 0 with zero warnings in its output. The repository has no `.clang-tidy`, so clang-tidy was skipped as the prompt allows.
- Nothing was run; nothing calls the accessors yet.

**Affects:** none

## T1 review

**Verdict:** Passed
**Reviewed:** `2aaf955^..2aaf955`
**Evidence:** no job needed (the criterion is a build). The reviewer touched `src/Canopy_Solver.hpp` and reran `make -j 16 Canopy_Test_MultiSolve_MPI_SERIAL` in `$CLONE/build-tuolumne` under the tuolumne spack environment at commit `2aaf955`: exit 0, `[100%] Built target Canopy_Test_MultiSolve_MPI_SERIAL`, zero lines matching `warning`. `grep -n 'upward() const\|p2p() const' src/Canopy_Solver.hpp` prints lines 773 and 775. The failure direction does not apply: the criterion runs no test, and nothing calls the accessors yet.

The diff is two `const` accessors returning `const upward_type&` and `const p2p_type&` beside `downward()`, under the existing comment, in `src/Canopy_Solver.hpp` only (the task's **Fill in**). The commit carries no `opt(...)` prefix, as the Conventions require of T1. `review_checks.py` reported no candidates, and no prompt file `tasks/opt-admissible-maintain_T1.md` remains. **Removes** is "nothing".

**Affects:** none

## T2

**Commits:** `63e74e5` (gate script, no prefix), `b443276` (`opt(O1): …`, source and test), and the commit that adds this section (design-doc corrections, T2 marked DONE).
**Jobs:** `f3pzNmRh6Lsy`, `scripts/tuolumne/run_ctest_opt_admissible.flux` on the system queue (pdebug), at HEAD `b443276`. Job log `build-tuolumne/canopy-ctest-opt-admissible.f3pzNmRh6Lsy.log`; kept logs `build-tuolumne/ctest-opt-admissible-serial.f3pzNmRh6Lsy.LastTest.log` and `build-tuolumne/ctest-opt-admissible-hip.f3pzNmRh6Lsy.LastTest.log`. SERIAL 24/24 (np 1–6, 261 s), HIP 16/16 (np 1–4, 153 s). It shows the passing direction and, inside the same test, the failure direction: Check B is an `ASSERT_GT` on the count of changed entries (a stale index would give 0 and fail), and the two refusals are `EXPECT_THROW`s that passed.

- Decision (prompt): `_sort_and_refresh_kept` does not call `_push_root_half_width()`. Checked: `DownwardSweep::setup` neither reads nor resets `_root_half_width`; only `set_root_half_width` writes it, and `rebin` does not change `builder.root_half_width()`. So the value pushed at the last full setup stays in force.
- Decision (prompt, my call): no check that `leaf_off( num_cells ) == partitioner.num_local_particles()` in `P2P::refresh_particles`; it would cost a host read per evaluation. Both come from the same `sort_particles_by_leaf` over `particles.size()` entries, and `_num_local_after` equals that after `redistribute`. `_particle_to_league` is sized from `num_local_particles()` and reallocated only when the count changes.
- `UpwardSweep::refresh_particles` and `DownwardSweep::refresh_particles` are inline in the class (no kernel launch); `P2P::refresh_particles` is declared beside `setup` and defined after it, filling −1 with `deep_copy` on the execution space and then a `parallel_for` over target leagues (`"p2p_refresh_particle_to_league"`), capturing local copies only. `DownwardSweep::refresh_particles` also throws when `_device_cells.data()` is null (never set up), so two never-set-up sweeps cannot compare equal.
- The refusal cases are in `AdmissibleKeptRefresh` itself (`tests/tstMultiSolve.hpp`), not in `tstDownwardSweep.hpp`'s `CachingFixture`: a second `upward_type` set up on the solver's cells gives the `std::logic_error`, and a `particle_cell_idx_view_type` one entry short (one entry long on a rank with no particles) gives the `std::invalid_argument`. The test file gained `#include <unordered_map>`.
- Job submission: the gate's 40 min walltime first did not fit the loop's allocation (wrapper exit 6, relocated to the login node), then exceeded the policy's 30 min `max_walltime_minutes` (exit 3). The user approved the script unchanged, once; the walltime was not shortened.
- `AdmissibleKeptRefresh` numbers (`checkB_changed` = particles whose leaf index changed, counted over particles that stayed on their rank):

  | backend | np 1 | np 2 | np 3 | np 4 | np 5 | np 6 |
  |---|---|---|---|---|---|---|
  | SERIAL Check B | 57 | 136 | 234 | 370 | 529 | 610 |
  | HIP Check B | 54 | 131 | 245 | 364 | — | — |
  | HIP G1/G2 max rel | 0 | 0 | 1.15e-16 | 2.40e-16 | — | — |

  Check A was 0 mismatches everywhere; SERIAL G1 `==` G2 at every np. HIP and SERIAL Check B counts differ slightly because the partition differs between backends.
- Build: the eight gate targets built from the touched headers at `b443276`, exit 0. Warnings are only HIP `-Wpass-failed` occupancy notes on `run_m2m_at_depth` (3) and `run_m2l_fallback_at_depth` (5), kernels this task does not touch. `git diff 56fbde9..b443276` leaves `src/Canopy_Profiling.hpp`, `tests/CMakeLists.txt` and `README.md` untouched, and adds no `MPI_` call in `src/`.
- Design-doc corrections (cosmetic, from the prompt): Solver line numbers after T1 and T2, the `strays` citation reworded to `rebinned.strays > 0` → `Reason::Strays` at `:872-873`, `OutsideLiveSet_Rebalances` at `:1869-2057`, `build_particle_cell_idx` at `:448-468`, and the Upward/Downward/P2P line numbers in Approach O1, the first five Current-state bullets and the T2 entry moved to their post-T2 values. The first Current-state bullet now describes the Migrate branch calling `_sort_and_refresh_kept`.
- Optimization opportunity noticed, not acted on: `sort_particles_by_leaf` still builds its sorted key table on the host each call (O(cells)); on the kept path the cell list is unchanged, so the table could be cached. Not in T2's scope; recorded here only.

**Affects:** T3, T4 — `src/Canopy_DownwardSweep.hpp` lines below `:249` moved by +24 and `src/Canopy_P2P.hpp` lines below `:125` by +16 (setup now `:278-332`), so their cited line numbers are stale; T5 — the replay check exercises `_sort_and_refresh_kept` on every Migrate step.

## T2 review

**Verdict:** Passed
**Reviewed:** `63e74e5^..30454a6` (code in `63e74e5` and `b443276`; `30454a6` touches only `tasks/`)
**Evidence:** implementing session's job `f3pzNmRh6Lsy`, output read. Script `scripts/tuolumne/run_ctest_opt_admissible.flux`; job log `build-tuolumne/canopy-ctest-opt-admissible.f3pzNmRh6Lsy.log`, kept logs `build-tuolumne/ctest-opt-admissible-{serial,hip}.f3pzNmRh6Lsy.LastTest.log`. Flux reports COMPLETED, return code 0; queue wait 4.9 min (submit 15:04:24, start 15:09:19), run time 7.2 min. The job echoed git HEAD `b4432769cc2f`, the task's last code commit (the later commit touches only `tasks/`). SERIAL 24/24 (np 1–6) and HIP 16/16 (np 1–4), each ctest `rc=0`, the log ending after the HIP summary. `AdmissibleKeptRefresh` is OK on every rank at every count; its printed line shows action Migrate, reason 0, `checkA_mismatches 0`, `checkB_changed` 57/136/234/370/529/610 (SERIAL np 1–6) and 54/131/245/364 (HIP np 1–4), `g1_g2_max_rel` 0 on SERIAL and ≤ 2.396e-16 on HIP. Failure direction: Check B is an `ASSERT_GT` on the changed count, and the two refusal `EXPECT_THROW`s (`std::logic_error` from `DownwardSweep::refresh_particles` against a second sweep, `std::invalid_argument` from `UpwardSweep::refresh_particles` with a short view) pass inside the OK test. All four evidence checks (provenance, completion, both directions, agreement with **Met.**) pass, so no verification job was run.

The diff touches exactly the **Fill in** files. The three `refresh_particles` match their specified contracts; `_sort_and_refresh_kept` is called only from `_auto_maintain_admissible`'s Migrate branch, which is reached only with `rebinned.strays == 0` (`src/Canopy_Solver.hpp:872-873`), so the partitioner's index has no key outside the cell list. Borrowed views do not alias storage that a later setup writes in place: `TreePartitioner::sort_particles_by_leaf` allocates fresh `_leaf_particle_offsets` and `_particle_leaf_cell_idx` (`src/Canopy_TreePartitioner.hpp:1401-1405`) and `UpwardSweep::build_particle_cell_idx` allocates a fresh `_particle_cell_idx` (`src/Canopy_UpwardSweep.hpp:454`). `P2P::refresh_particles` reproduces `setup`'s `_particle_to_league` loop on the device with captured locals, labels its View, and reallocates only on a count change; P2P's ghost exchange reads `_leaf_particle_offsets` at execute time (`src/Canopy_P2P.hpp:517`), so no other particle-dependent P2P state is kept stale. Conventions: commit subjects carry `opt(O1)` only on the source/test commit and none on the script commit; no `KOKKOS_CLASS_LAMBDA`, `[=]` or `this->` added; no `MPI_` call added in `src/`; `src/Canopy_Profiling.hpp`, `tests/CMakeLists.txt` and `README.md` untouched; the gate script carries the SPDX line. `review_checks.py` candidates were dismissed: the K4 `deep_copy` in `P2P::refresh_particles` is the designed device fill, the other K4 and both M3 hits are in the test and hand host `std::vector` data to MPI. **Removes** is nothing, and `_sort_and_setup_kept` keeps its caller `_finish_topology_stable`. No prompt file `tasks/opt-admissible-maintain_T2.md` remains. The design-doc edits in `30454a6` are line numbers, the strays citation and the Current-state description of the Migrate branch; no criterion or tolerance changed.

**Affects:** none
