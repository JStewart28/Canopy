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

## T3

**Commits:** `c69b3a4` (`opt(O2): compact the kept M2L interaction list to occupied cells`, source and test), and the commit that adds this section (design-doc corrections, T3 marked DONE).
**Jobs:** `f3pziQiZwc8o`, `scripts/tuolumne/run_ctest_opt_admissible.flux` on the system queue (pdebug), at HEAD `c69b3a4`, porcelain of `src examples tests` empty. Job log `build-tuolumne/canopy-ctest-opt-admissible.f3pziQiZwc8o.log`; kept logs `build-tuolumne/ctest-opt-admissible-serial.f3pziQiZwc8o.LastTest.log` and `build-tuolumne/ctest-opt-admissible-hip.f3pziQiZwc8o.LastTest.log`. SERIAL 24/24 (np 1–6, 236 s), HIP 16/16 (np 1–4, 142 s). Passing direction: P1 and P3 equal P0 and P1 bit for bit. Failure direction inside the same test: the wrong-occupancy solve P2 is an `EXPECT_GT( p2_rel, 1e-6 )` after an `MPI_MAX`, and it gave 0.61–1.0; the size-mismatch refusal is an `EXPECT_THROW` that passed. The wrapper accepted the 40 min script without an approval this time (exit 0). The session was interrupted while waiting; the job had completed and its logs were read on resume.

- Decision (prompt): `setup`'s `TopologyChange::Changed` drop also resets `_m2l_built` to a default `m2l_interaction_list_type`, `_m2l_compacted_build_count` to −1, and every `_m2l_active_*` buffer to an empty View. Otherwise `m2l_interaction_list()` would return the previous tree's built list until the next build, and the old lists and buffers would stay allocated. The edit is confined to the end of the drop block.
- Decision (prompt): `compact_m2l_lists()` throws `std::logic_error` naming itself when occupancy is set and its size differs from `_device_cells.extent( 0 )`. Not tested: provoking it needs a second fixture `setup` with a different cell count, which is not cheap, so the test case was skipped as the prompt allows.
- Signatures added (all public on `DownwardSweep`): `void set_cell_occupancy( const std::vector<CellInfo>& cells )`, `void compact_m2l_lists()`, `long long active_m2l_pair_count() const`, and `int num_empty_cells() const` (my call: the test asserts it against its own count of `global_count == 0` cells; it is a diagnostic accessor beside the pair counts). `set_cell_occupancy` also throws `std::logic_error` when `setup` never ran (Conventions, "preconditions fail loudly"). Two free helpers in `Canopy::detail` launch the CSR compaction kernels (`compact_csr_by_occupancy`) and read one device entry to the host (`read_view_entry`); free functions are outside the CUDA private-member lambda rule.
- Implementation choices: per CSR, a `parallel_for` counts kept entries per row (into the output offsets buffer as scratch), two exclusive `parallel_scan`s give the kept-entry offsets (`*_entry_pos`) and kept-row positions (`*_row_pos`), and a row-parallel scatter writes targets, offsets and the kept `(source, op_idx)` entries in order. The new shared depth offsets are `row_pos( old_depth_offset[d] )`, and the fallback offsets are `fb_pos( old_offset[d] )`; these `max_depth + 2` reads plus the kept-row and kept-entry totals are the only host reads, each after a fence. The scratch buffers `*_row_pos`, `*_entry_pos`, `fb_pos` are allocated with the outputs, only when the build count changes, all labelled `"m2l_active_*"`. With no empty cell, the members are set to the built copy and nothing runs.
- Deviation from **Do** step 3 (test shape): particles are drawn in two opposite corners (95 % in $[0, 0.3]^3$, every 20th in $[0.7, 1]^3$) rather than one, so the complete-octant tree spans the box with empty leaves between the clusters at every rank count. The test builds its own `TreeBuilder` with `complete_octants = true` rather than parametrizing `CachingFixture`, whose constructor `opt-sweep-comm` and other tests share.
- `occupancyCompaction` numbers (identical on SERIAL and HIP at np 1–4; `p1_rel` and `p3_rel` 0 everywhere on both backends):

  | np | empty / cells | global total pairs | global active pairs | `p2_rel` | bad cell |
  |---|---|---|---|---|---|
  | 1 | 49 / 161 | 4542 | 1494 | 0.941 | 25 |
  | 2 | 91 / 337 | 31600 | 14526 | 0.969 | 25 |
  | 3 | 110 / 537 | 80724 | 49822 | 1.000 | 17 |
  | 4 | 141 / 737 | 140468 | 90300 | 0.624 | 305 |
  | 5 | 155 / 793 | 148586 | 96064 | 0.611 | 329 |
  | 6 | 169 / 873 | 167312 | 110226 | 1.000 | 17 |

  The fallback table is non-empty on some ranks at np 4–6 (up to 432 B), so the fallback compaction path also ran with results unchanged.
- R3, built list sizes in bytes (int32), np 4, per rank: nonshared CSR 262004 / 302636 / 291196 / 273244 (ranks 0–3), shared CSR 460 / 4 / 4 / 4, fallback 128 / 0 / 0 / 0. The output buffers double this, plus scan scratch of 8 B per built row. This is a 1000-particles-per-rank test; the replay's figure is still to be seen (T5/T6).
- Bugs only running revealed: none. The first build was killed by the 10 min background-command limit while compiling `Canopy_Test_MultiSolve_MPI_HIP`; an incremental restart finished, exit 0, no new warning.
- Design-doc corrections (cosmetic, from the prompt): the T3 entry's `execute` scope, Reference line numbers and `solve` range; Approach O1's `setup`/`execute` citations; the `DownwardSweep::setup` Current-state bullet; and the M2L-lists Current-state bullet rewritten to describe the code after T3. Approach O2's `src/Canopy_TreeBuilder.hpp:1246-1262` was confirmed current.
- Optimization opportunity noticed, not acted on: `read_view_entry` issues one small `deep_copy` per depth boundary (about 2 × (`max_depth` + 2) per recompaction); one subview copy of the whole `row_pos` / `fb_pos` would do, but recompaction is rare on the replay.

**Affects:** T4 — mirrors this contract (`set_cell_occupancy` also throws `std::logic_error` before `setup`; the `Solver::solve` block at `src/Canopy_Solver.hpp:460-462` is where `_p2p.set_cell_occupancy` goes); T5 — `Solver::solve` now hands occupancy to `DownwardSweep` on every complete-octant solve.

## T3 review

**Verdict:** Passed
**Reviewed:** `c69b3a4^..afb1cd7` (code in `c69b3a4`; `afb1cd7` touches only `tasks/`)
**Evidence:** implementing session's job `f3pziQiZwc8o`, output read. Script `scripts/tuolumne/run_ctest_opt_admissible.flux`; job log `build-tuolumne/canopy-ctest-opt-admissible.f3pziQiZwc8o.log`, kept logs `build-tuolumne/ctest-opt-admissible-{serial,hip}.f3pziQiZwc8o.LastTest.log`. The job ran on the system queue, which the reviewer could not query from inside a loop allocation, so its queue wait is unknown; its ctest run times are 236 s (SERIAL) and 142 s (HIP). The job echoed git HEAD `c69b3a4b83e6`, the task's only code commit. SERIAL 24/24 (np 1–6) and HIP 16/16 (np 1–4), each ctest `rc=0`, the log ending after the HIP summary; `LaplaceSolve` (with `bitForBitArtifacts`) passed on both. Every `[occupancy-compaction]` line shows a positive `empty_cells` (49–169), `global_active < global_total` (1494 < 4542 at np 1 up to 110226 < 167312 at np 6), `p1_rel` and `p3_rel` 0 on both backends, and the failure direction `p2_rel` 0.61–1.0 against the `EXPECT_GT( p2_rel, 1e-6 )`; the size-mismatch `EXPECT_THROW( std::invalid_argument )` passes inside the OK test. All four evidence checks pass, so no verification job was run. The reviewer also touched `src/Canopy_DownwardSweep.hpp` and `tests/tstDownwardSweep.hpp` and rebuilt `Canopy_Test_DownwardSweep_MPI_SERIAL` at `afb1cd7`: exit 0, zero lines matching `warning`.

The diff touches exactly the **Fill in** files. `set_cell_occupancy`, `compact_m2l_lists`, `active_m2l_pair_count` and the `m2l_interaction_list()` / `total_m2l_pair_count()` changes match the contract. The compaction cannot alias the build's storage: `build_interaction_list_device` allocates fresh CSR and fallback Views on every rebuild (`upload_int`, `src/Canopy_DownwardSweep.hpp:3247-3253`), and the R2 `data()` check stands as a guard. Dropping a row whose target is occupied but whose sources are all empty is safe because `m2l_post_cell` adds into `_locals` (`:3551`). The shared-locals snapshot and allreduce iterate `comm_plan.m2m_plan().shared_cells`, not the shared CSR, so a rank whose shared rows compact differently from another rank's still makes the same collectives. The CSR members are read only by the build, the compaction and `run_m2l_all` / `run_m2l_at_depth` / `run_m2l_fallback_at_depth`. `Solver::solve` is the only caller of `_downward.execute`, and it hands over occupancy under `_builder.complete_octants()` just before. Conventions: subject prefix `opt(O2)` only; no `KOKKOS_CLASS_LAMBDA`, `[=]` or `this->` added; kernels capture locals; every new View labelled (`"cell_occupied"`, `"m2l_active_*"`); host reads of scan results go through `read_view_entry`'s `deep_copy` after the scatter's fence; output buffers are allocated only when the build count changes; no `MPI_` call added in `src/`; `src/Canopy_Profiling.hpp`, `tests/CMakeLists.txt` and `README.md` untouched. The additions beyond **Fill in** (`num_empty_cells()`, the `std::logic_error`s, the `detail` helpers, the `TopologyChange::Changed` reset, the two-corner test layout) are recorded in the T3 log section. `review_checks.py` candidates were dismissed: the K4 hits are the occupancy upload, the boundary reads and test-side copies, and the S2 hit is comment prose. **Removes** is nothing; no prompt file `tasks/opt-admissible-maintain_T3.md` remains. The design-doc edits in `afb1cd7` are line numbers and Current-state descriptions; no criterion or tolerance changed.

**Affects:** none

## T4

**Commits:** `6374a3f` (`opt(O2): compact the kept P2P neighbour lists to occupied leaves`, source and test), and the commit that adds this section (design-doc corrections, T4 marked DONE).
**Jobs:** `alloc:f3q8tnQ29qkK:fBpfP7YbZ`, `scripts/tuolumne/run_ctest_opt_admissible.flux` run through the loop wrapper inside allocation `f3q8tnQ29qkK` (time limit cut to 34 min by the wrapper; the job finished well inside it, exit code 0), at HEAD `6374a3f`, porcelain of `src examples tests` empty. Job log `build-tuolumne/canopy-ctest-opt-admissible.fBpfP7YbZ.log`; kept logs `build-tuolumne/ctest-opt-admissible-serial.fBpfP7YbZ.LastTest.log` and `build-tuolumne/ctest-opt-admissible-hip.fBpfP7YbZ.LastTest.log`. SERIAL 24/24 (np 1–6, 250 s), HIP 16/16 (np 1–4, 149 s). Passing direction: F_occ `==` F_all on every entry on both backends with E_occ < E_all. Failure direction inside the same test: F_bad differs from F_all (`EXPECT_GT( f_bad_max_rel, 0 )` after an `MPI_MAX`), by 0.19–2.0.

- Decision (prompt): `P2P::set_cell_occupancy` mirrors T3: `std::logic_error` naming itself when `setup` never ran (`_leaf_particle_offsets` null), `std::invalid_argument` when `cells.size() + 1 != _leaf_particle_offsets.extent( 0 )`. `compact_neighbor_lists` throws `std::logic_error` naming itself when the stored occupancy is for another cell count, and (R2) when any `_built_*` View's `data()` equals an output buffer's `data()`.
- Decision (prompt): F_occ `==` F_all is required on every backend, HIP included: both P2P phases are single-writer per particle and compaction keeps entry order. The `execute` doc comment's "atomic accumulation" was left alone.
- Decision (prompt): `refresh_particles` does not mark the active lists stale; only `setup` and an occupancy change do. The test zeroes the outputs by allocating fresh potential and gradient views before each direct `p2p.execute`.
- Implementation choice (mine): the ghost-leaf resolution (`_d_ghost_leaf_cell`) and the `"p2p_active_*"` buffer allocation run at the end of `setup` only when `tree_builder.complete_octants()`, the only configuration with empty leaves and the only one in which `Solver::solve` hands over occupancy. So the default path allocates nothing extra, and the new `std::logic_error` for a ghost leaf key missing from the cell list cannot fire on it. Both edits are at the end of `setup`, after the `_particle_to_league` block, rather than right after `build_exchange_plan`; the key map is still in scope there. On a non-complete-octant tree `setup` clears the buffers, and `compact_neighbor_lists` with occupancy set throws `std::logic_error` ("setup() ran on a tree without complete octants") rather than allocating outside `setup`. `setup` always takes the `_built_*` handle copies (no storage of their own) and marks the active lists stale.
- Implementation choice (mine): the compaction kernels live in a free function `Canopy::detail::compact_nbr_list_by_occupancy` in `src/Canopy_P2P.hpp`: a per-league count `parallel_for` into the output offsets, an in-place exclusive `parallel_scan` over `n_leagues + 1` entries, and an order-preserving per-league scatter, then a fence and one host read of the kept total. It takes an optional `entry_cell` map (`_d_ghost_leaf_cell` for ghost entries, empty for local entries, which are cell indices already). It does not reuse T3's `detail::read_view_entry`, because `Canopy_P2P.hpp` does not include `Canopy_DownwardSweep.hpp`. No row is dropped, so the offsets keep one entry per league plus one, and no scan scratch is needed. With no empty cell the members are set to the built lists and nothing launches.
- Signatures added (all public on `P2P`): `void set_cell_occupancy( const std::vector<CellInfo>& cells )`, `void compact_neighbor_lists()`, `long long active_neighbor_entry_count() const`. No `num_empty_cells()` accessor (the test does not need it).
- `Solver::solve`'s `complete_octants()` block gained braces around its two calls (`src/Canopy_Solver.hpp:461-465`).
- Test layout: the leaf for F_bad is the first occupied non-self neighbour key in rank 0's `comm_plan().p2p_plan().neighbor_lists`, broadcast by cell index. The test also checks refusals: a cell list one entry short gives `std::invalid_argument`, and a fresh `P2P` gives `std::logic_error`. The true occupancy is restored at the end.
- `P2POccupancyCompaction` numbers (global sums; identical on SERIAL and HIP at np 1–4, `f_occ_mismatch` 0 everywhere):

  | np | E_all | E_occ | bad cell | `f_bad_max_rel` |
  |---|---|---|---|---|
  | 1 | 3806 | 3728 | 23 | 2.006 |
  | 2 | 12664 | 12230 | 12 | 0.247 |
  | 3 | 32360 | 30337 | 20 | 0.731 |
  | 4 | 45006 | 41664 | 17 | 1.033 |
  | 5 | 51484 | 48123 | 141 | 0.209 |
  | 6 | 52768 | 49849 | 90 | 0.190 |

- R3, built P2P list sizes (int32): neighbour entries are 4 B each, so 15,224 B at np 1 and 211,072 B summed over ranks at np 6 (E_all × 4); the two offset arrays add 8 B per target league, and `_d_ghost_leaf_cell` 4 B per ghost leaf. The output buffers double the entry and offset storage on complete-octant trees. This is a 400-particles-per-rank test, so the replay's figure is still to be seen (T5/T6).
- Bugs only running revealed: none. A smoke run of `P2POccupancyCompaction` on SERIAL at np 1 and 3 inside the allocation passed before the commit. The first `make` call exceeded the tool's 10 min foreground limit and was moved to the background; it finished with exit 0.
- Build: the eight gate targets, exit 0; warnings are only the 8 HIP `-Wpass-failed` notes on `run_m2m_at_depth` (3) and `run_m2l_fallback_at_depth` (5) that predate this work. `git diff HEAD~1 HEAD` adds no `MPI_` call in `src/` and leaves `src/Canopy_Profiling.hpp`, `tests/CMakeLists.txt` and `README.md` untouched.
- Design-doc corrections (cosmetic, from the prompt): in the T4 entry, the `TIMER_P2P_TOTAL` citation (`:848`), the Reference ranges (`:423-497`, `:980-1111`) and the Solver block location (`:461-462`). The `P2P::setup` and P2P-kernels Current-state bullets are rewritten to describe the code after T4. My edits moved some Current-state line numbers, so I updated them: the Solver Migrate-branch bullet (`:864-936`, `:916`, `:1120-1141`, `:1093-1117`, `:1076-1090`) and the accessor bullet (`:777-786`). That bullet still said `upward()` and `p2p()` did not exist, which T1 made untrue; it now lists all six accessors and the `solve` occupancy hand-off.
- Optimization opportunity noticed, not acted on: `set_cell_occupancy` is called on both `DownwardSweep` and `P2P` every complete-octant solve, so each builds and compares its own O(cells) host occupancy vector from `_builder.cells()`. One shared vector, computed once per solve, would halve that host work.

**Affects:** T5 — `Solver::solve` now hands occupancy to `P2P` as well as `DownwardSweep` on every complete-octant solve, so the replay check exercises the P2P compaction on every evaluation; T6 — the P2P output buffers add to R3's device-memory doubling on complete-octant trees, and the compaction runs inside `p2p_total`.

## T4 review

**Verdict:** Passed
**Reviewed:** `6374a3f^..be86e50` (code in `6374a3f`; `be86e50` touches only `tasks/`)
**Evidence:** implementing session's job `alloc:f3q8tnQ29qkK:fBpfP7YbZ`, output read. Script `scripts/tuolumne/run_ctest_opt_admissible.flux`; job log `build-tuolumne/canopy-ctest-opt-admissible.fBpfP7YbZ.log`, kept logs `build-tuolumne/ctest-opt-admissible-{serial,hip}.fBpfP7YbZ.LastTest.log`. Flux reports COMPLETED, return code 0; it ran inside the loop allocation with no queue wait (submit and start 09:31:52), run time 6.8 min. The job echoed git HEAD `6374a3f99980`, the task's only code commit. SERIAL 24/24 (np 1–6) and HIP 16/16 (np 1–4), each ctest `rc=0`, the log ending after the HIP summary; `LaplaceSolve` (with `bitForBitArtifacts`) passed on both. `P2POccupancyCompaction`, `occupancyCompaction` and `AdmissibleKeptRefresh` each have 21 SERIAL and 10 HIP rank-level OK lines and no FAILED line. Every `[P2POccupancyCompaction]` line shows E_occ < E_all (3728 < 3806 at np 1 up to 49849 < 52768 at np 6) and `f_occ_mismatch 0` on both backends. Failure direction: the wrong-occupancy run gives `f_bad_max_rel` 0.19–2.0 against the `EXPECT_GT( bad_rel, 0.0 )`, and the refusals (`std::invalid_argument` on a short cell list, `std::logic_error` on a fresh `P2P`) pass inside the OK test. All four evidence checks pass, so no verification job was run. The reviewer also touched `src/Canopy_P2P.hpp` and `tests/tstMultiSolve.hpp` and rebuilt `Canopy_Test_MultiSolve_MPI_SERIAL` at `be86e50`: exit 0, zero lines matching `warning`.

The diff touches exactly the **Fill in** files. `set_cell_occupancy`, `compact_neighbor_lists`, `active_neighbor_entry_count` and the `setup` additions match the contract. Local entries are cell indices (`build_neighbor_lists_device` stores `cell_key_to_idx` values) and ghost entries are mapped through `_d_ghost_leaf_cell`, so both are tested against the per-cell `global_count`; a ghost leaf's global count includes its owner's particles, so no occupied remote leaf is dropped. The compaction cannot alias the build's storage: `build_neighbor_lists_device` allocates fresh Views through `upload_int` on every `setup` (`src/Canopy_P2P.hpp:745-761`), `setup` reallocates the output buffers, and the R2 `data()` check stands as a guard. Every reader of `_local_nbr_*` and `_ghost_nbr_*` is in `execute` after `compact_neighbor_lists()`; the ghost exchange reads `_ghost_leaf_keys` and the exchange plan, not the neighbour lists. Offsets keep one entry per league plus one, so `_particle_to_league` and `_local_leaf_cells` stay valid. `Solver::solve` hands over occupancy only under `_builder.complete_octants()`, and on other trees `setup` allocates nothing extra and `compact_neighbor_lists` returns at once. Conventions: subject prefix `opt(O2)` only; no `KOKKOS_CLASS_LAMBDA`, `[=]` or `this->` added; kernels live in the free function `detail::compact_nbr_list_by_occupancy` and capture locals; every new View labelled (`"cell_occupied"`, `"p2p_ghost_leaf_cell"`, `"p2p_active_*"`); the one host read of the kept total follows a fence; output buffers are allocated only in `setup`; the `MPI_` calls added are all in the test; `src/Canopy_Profiling.hpp`, `tests/CMakeLists.txt` and `README.md` untouched. The departures from **Do** (ghost-leaf resolution and buffers at the end of `setup` and only on complete-octant trees, the extra `std::logic_error`s, the free kernel helper) are recorded in the T4 log section. `review_checks.py` candidates were dismissed: the K4 hits are the occupancy upload on a flip, the ghost-cell upload in `setup`, the post-fence kept-count read and test-side copies; the two S2 hits are comment prose. **Removes** is nothing; no prompt file `tasks/opt-admissible-maintain_T4.md` remains. The design-doc edits in `be86e50` are line numbers and Current-state descriptions; no criterion or tolerance changed.

**Affects:** none

## T5

**Commits:** `9c38f95` (`scripts(tuolumne): replay check for opt-admissible-maintain (T5)`), and the commit adding this section.
**Jobs:** `alloc:f3q8tnQ29qkK:fJxDzRfCT`, script `scripts/tuolumne/run_opt_admissible_replay_check.flux` with argument `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/check_9c38f95`; job log `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/logs/canopy-opt-admissible-replay-check.fJxDzRfCT.log`; per-launch logs and reference gradients in `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/check_9c38f95/` (`<letter>_npNN.log`, `ref_{adm,exact}_npNN.f64`). Ran inside the loop allocation (time limit cut to 18 min by the wrapper; it finished in about 5 min), exit 0, `### job status=0`. Directions: d and e pass (branch equals baseline to HIP noise); f is the failure direction and shows the comparison detects a real difference.

Provenance from the job log: host `tuolumne1021`, env `tuolumne_trilinos`, Cray clang 20.0.0, commit `9c38f95f11f6c5164d4281488027c4b61c15d13c`, branch binary md5 `86fa62058871a29c6ee830c382286d07`, baseline binary (`opt_baseline/stage/bin/maintain_replay`) md5 `9ff40b0a46d087af5dc1f0ed64271cdd`. `git status --porcelain -- src examples` was empty when building and staging; `git diff --stat 6374a3f 9c38f95` touches only the new script and `tasks/`.

`REPLAY_FIELD` at level 2013 (`rel` = max per-row diff norm / field scale):

| launch | binary | flags | compares with | np 1 `rel` | np 4 `rel` | verdict |
|---|---|---|---|---|---|---|
| a | baseline | admissible | (writes `ref_adm`) | — | — | `REPLAY_DONE` |
| b | baseline | admissible | `ref_adm` | 1.888103e-15 | 1.880379e-15 | noise floor |
| c | baseline | defaults | (writes `ref_exact`) | — | — | `REPLAY_DONE` |
| d | branch | admissible | `ref_adm` | 1.882590e-15 | 2.301293e-15 | pass (≤ 1e-10) |
| e | branch | defaults | `ref_exact` | 2.187256e-15 | 1.900035e-15 | pass (≤ 1e-10) |
| f | branch | admissible | `ref_exact` | 6.015325e-03 | 6.015325e-03 | ≥ 1e-4, detects |

b is below $10^{-11}$ at both np, so the "10 × b" reading never applies; d and e pass under either reading of the tolerance. f matches cheap-maintain T6's 6.015e-3.

`REPLAY` sequences: a and d, at np 1 and np 4, each print `REPLAY_SETUP level=2001` and then 12 `REPLAY` lines (levels 2002–2013), all `action=Migrate reason=None strays=0 ilist_builds=1`, matching the baseline suite's `rep_adm_np0{1,4}.log`. So the kept path (`_sort_and_refresh_kept`) ran on every step, and the M2L and P2P compactions ran on every solve, without a rebuild.

Per-launch wall time (from the script, including `flux run` startup and the gradient I/O):

| launch | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
| np 1 | 31 s | 29 s | 25 s | 16 s | 25 s | 15 s |
| np 4 | 21 s | 21 s | 19 s | 15 s | 19 s | 15 s |

The branch's admissible launches (d, f) are 15–16 s against the baseline's 21–31 s for the same configuration; the default-path launches (c, e) take the same time. Evidence for T6, not a measurement: these are whole-launch wall times, and T6 judges by the suite's metrics.

Decisions (made by the prompt, recorded here):
- The script takes the check directory `$D/check_<sha>` as its first argument and reads `bin/maintain_replay` and `COMMIT` from it; it exits 2 with a usage message if `$1/COMMIT` is missing. Reference gradients go in the same directory.
- `<sha>` is `git rev-parse --short HEAD` after committing the script (`9c38f95`); `COMMIT` holds the full SHA. Built and staged from a tree with empty `git status --porcelain -- src examples`.
- `$D/logs` created before submitting.
- Tolerance reading for d and e: pass if `rel` ≤ $10^{-10}$, or, when b's `rel` exceeds $10^{-11}$, if `rel` ≤ 10 × b's. Not exercised: b was ~1.9e-15.
- The script judges each launch by `REPLAY_DONE` in its log, records the exit code and the wall time, and exits non-zero if any launch lacks `REPLAY_DONE`; tolerances are applied from the logs.

Own choices: each launch passes `--label <letter>_npNN`, so `REPLAY_DONE run=` names the launch; the script also prints a per-launch wall time. The live-console filter drops `REPLAY_CONFIG`/`REPLAY_SETUP` (both stay in the per-launch logs).

Build: `make -j 16 maintain_replay` in `build-tuolumne`, exit 0, zero lines matching `warning`. No `.clang-tidy`, so clang-tidy was skipped. Bugs only running revealed: none. Every launch printed `WARNING: OMPT initialization failed` and `[CRAYBLAS_WARNING] Application linked against multiple cray-libsci libraries`, both from the environment and present in the baseline binary's launches too.

**Affects:** T6 — if any optimization is reverted, rebuild `maintain_replay`, stage it into a new `$D/check_<sha>/` (`bin/maintain_replay`, `COMMIT`) and rerun this script on it; d, e and f must pass as here.

## T5 review

**Verdict:** Passed
**Reviewed:** `9c38f95^..83e855f` (code in `9c38f95`, the job script; `83e855f` touches only `tasks/`)
**Evidence:** implementing session's job `alloc:f3q8tnQ29qkK:fJxDzRfCT`, output read. Script `scripts/tuolumne/run_opt_admissible_replay_check.flux` with check directory `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/check_9c38f95`; job log `/p/lustre5/stewartj/Canopy/opt_admissible-maintain/logs/canopy-opt-admissible-replay-check.fJxDzRfCT.log` (276 lines, ending `### job status=0`). Flux reports COMPLETED, return code 0; it ran inside the loop allocation with no queue wait (submit and start 09:47:30), run time 4.3 min. Provenance: the job echoed commit `9c38f95f11f6`, which is the staged `COMMIT`; the staged branch binary's md5 `86fa62058871a29c6ee830c382286d07` and the baseline's `9ff40b0a46d087af5dc1f0ed64271cdd` match the files on disk now; `9c38f95`'s source is `6374a3f`'s (only the script and `tasks/` differ), so the binary is the T2–T4 code. All twelve launches print `REPLAY_DONE` with rc 0. `REPLAY_FIELD rel` at np 1 / np 4, read from the per-launch logs: b 1.888103e-15 / 1.880379e-15; d 1.882590e-15 / 2.301293e-15; e 2.187256e-15 / 1.900035e-15; f 6.015325e-3 / 6.015325e-3. Passing direction: d and e ≤ $10^{-10}$ (b is below $10^{-11}$, so the 10 × b clause does not apply). Failure direction: f ≥ $10^{-4}$, so the comparison detects the admissible-vs-exact difference. Launches a and d at both np each have one `REPLAY_SETUP` at level 2001 and 12 of 12 `REPLAY` lines with `action=Migrate reason=None strays=0 ilist_builds=1` (cells 37793, empty leaves 14183–14189). All four evidence checks pass, so no verification job was run.

The diff is the one new script in **Fill in**, with the directives the task names (1 node, `--time-limit=20m`, `-q pdebug`, `--bank=unm`, output `$D/logs/{{name}}.{{jobid}}.log`) and the SPDX line. It reads only the staged `<check_dir>/bin/maintain_replay`, `<check_dir>/COMMIT` and the baseline's staged binary, echoes `COMMIT` and both md5s, runs launches a–f at np 1 and np 4 with the admissible flags and `--gradient-out-level 2013` as specified, and exits non-zero if any launch lacks `REPLAY_DONE`. The commit subject carries no `opt(...)` prefix, as the Conventions require of job scripts; `README.md` and everything under `src/` and `tests/` are untouched. `review_checks.py` reported no candidates. **Removes** is nothing; no prompt file `tasks/opt-admissible-maintain_T5.md` remains. The design-doc edit in `83e855f` is the DONE mark and the **Met.** paragraph; no criterion or tolerance changed.

**Affects:** none

## T6j

**Commits:** the commit adding this section (no code commits; the staged code is `6374a3f`'s, HEAD `1509ab0` differs from it only in scripts and `tasks/`).
**Jobs:** `f3q9JSYriP6o` (system queue, `pdebug`) — script `$OP/run_opt_profile.flux`, staged directory `$D/stage_1509ab0`, output `$D/runs_1509ab0/<config>.log`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3q9JSYriP6o.log`; pending: read by `T6`.

Decisions (made by the prompt and the user, recorded here):
- Submitted through the loop wrapper, not bare `flux batch`: `"$TASKLOOP_SUBMIT" --purpose "opt-admissible-maintain T6j: profiling suite on the branch for O1/O2 acceptance" $OP/run_opt_profile.flux -- $D/stage_1509ab0 $D/runs_1509ab0`, no third or fourth argument. The exit criterion's "`flux batch` returned a job ID that `flux jobs` lists" is met by the wrapper's job ID and `flux jobs`.
- `run_opt_profile.flux` used unchanged (4 nodes, `--exclusive`, 60 min, `pdebug`, `--bank=unm`), matching the baseline run.
- `SHA` = `git rev-parse --short HEAD` = `1509ab0`, staged from a tree with empty `git status --porcelain -- src examples`.
- Approval: the first submission exited 3 (`NEEDS APPROVAL (script sha256 8d1919e47366): 4 nodes exceeds max_nodes 2; 4.00 node-hours exceeds max_node_hours_per_job 2.`). The user approved submitting the script unchanged, once; the second submission returned `f3q9JSYriP6o`. Not relocated: it went to the system queue.
- Design-doc fix: the **Submits:** run-time estimate now reads about 18–25 min (baseline job `f3pyUehLtCaK` took 17.5 min, `$OP/README.md:26`), replacing the clone README's older 35–45 min figure.

Build: `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` in `build-tuolumne` (RelWithDebInfo, profiling ON, level 2), exit 0. Warnings: only the two usual `amdgpu-waves-per-eu` occupancy warnings (`-Wpass-failed`) in `UpwardSweep::run_m2m_at_depth` and `DownwardSweep::run_m2l_fallback_at_depth` from `Kokkos_HIP_KernelLaunch.hpp`; none new.

Stage `$D/stage_1509ab0`: `COMMIT` = `1509ab0b9577375cdb703dda603c7af16ad34590` (= HEAD), `DIRTY` empty, `build_config.txt` = `CMAKE_BUILD_TYPE:STRING=RelWithDebInfo`, `Canopy_ENABLE_PROFILING:BOOL=ON`, `Canopy_PROFILING_LEVEL:STRING=2`. Binary md5s:
- `maintain_replay` `86fa62058871a29c6ee830c382286d07` (same as T5's checked binary)
- `scaling_breakdown` `0ca7f4e9eabf29f4a4fd02da2a67f05d`
- `scaling_breakdown_ct` `acccf159a62cb56165ec472d0f9421fa`

Scheduler state at submission: `S` (pending), 4 nodes, 1 h limit, flux ETA 13.3 min. Wait estimate: ~14 min queue + ~20 min run ≈ 35 min. Recent `pdebug` waits (start − submit) ranged 0–21 min.

**Affects:** T6 — reads job `f3q9JSYriP6o`'s log and `$D/runs_1509ab0` (with `SHA=1509ab0`).

## T6j review

**Verdict:** Passed
**Reviewed:** `d9428ba^..d9428ba` (touches only `tasks/`; T6j has no code commits, and its staged code is `6374a3f`'s: `git diff --stat 6374a3f 1509ab0 -- src examples tests` is empty)
**Evidence:** a submit task, verified without a verification job. Job `f3q9JSYriP6o` (`$OP/run_opt_profile.flux`, 4 nodes, `pdebug`) is known to the scheduler and still pending (`SCHED`, submitted 09:59:53), so its job log and `$D/runs_1509ab0` do not exist yet; whether it passes is T6's question. Staged directory `$D/stage_1509ab0` exists: `COMMIT` is `1509ab0b9577375cdb703dda603c7af16ad34590`, `DIRTY` is 0 bytes, `build_config.txt` shows `RelWithDebInfo`, profiling ON, level 2; the binary md5s on disk match the log (`maintain_replay` `86fa6205…`, the same binary T5 checked; `scaling_breakdown` `0ca7f4e9…`; `scaling_breakdown_ct` `acccf159…`). The script takes the stage directory as `$1`, refuses to run without `$1/COMMIT`, runs the binaries from `$1/bin`, and echoes `COMMIT`, `DIRTY`, `build_config.txt` and each binary's md5 (`run_opt_profile.flux:22-57,89`). The build output is recorded as clean apart from the two pre-existing HIP `-Wpass-failed` notes.

The design-doc edit in `d9428ba` is the DONE mark, the **Met.** paragraph and the run-time estimate in **Submits:** (18–25 min, from the baseline job's 17.5 min); no criterion, tolerance or scale changed. Submitting through the loop wrapper rather than bare `flux batch`, after the user approved the 4-node size, is recorded in the T6j section. **Removes** is nothing; no prompt file `tasks/opt-admissible-maintain_T6j.md` remains. No code was touched, so the mechanical pass has nothing to check.

**Affects:** none

## T6

**Commits:** reverts: none. README/doc commit: the commit adding this section (`README.md`, `tasks/opt-admissible-maintain.md`, this log).
**Jobs:** `f3q9JSYriP6o` (the suite, read) — INACTIVE, exit code 0, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3q9JSYriP6o.log`, output `$D/runs_1509ab0/<config>.log`; both metrics KEEP. No gate or replay-check job (nothing reverted).

Decisions (made by the prompt, recorded here):
- `SHA=1509ab0` throughout (`$D/runs_1509ab0`, `$D/compare_1509ab0.csv`), `$D` = `/p/lustre5/stewartj/Canopy/opt_admissible-maintain`.
- The suite run is complete and not rerun: log ends `### suite status=0` with all twelve `### <config> done` lines. `lap_np16`, `lap_w16`, `ct_np16`, `ct_w16` show `rc=139` (known multi-node segfault at exit, `$OP/README.md:61-62`, also in the baseline); a launch is judged by its done marker. Core files left in place.
- The `awk` column mapping (`$3` key, `$6` improvement) matches `compare`'s CSV header `config,state,key,base_max_s,new_max_s,improvement_pct`.
- Neither metric is mostly communication, so each KEEP is final on this one run.
- HEAD `4d00222` (merge of `origin/develop` plus a `CLAUDE.md`/`optimizations.md`-only commit) has the same `src tests examples` as `1509ab0`, so the suite measured HEAD's code.

Provenance: `$D/stage_1509ab0/COMMIT` = `1509ab0b9577375cdb703dda603c7af16ad34590`; the job log echoes the same commit, empty `uncommitted:`, RelWithDebInfo, profiling level 2, and the binary md5s recorded in T6j. `$D/runs_1509ab0` and `/p/lustre5/stewartj/Canopy/opt_baseline/runs` each hold twelve config logs.

`compare` output (`python3 $OP/opt_profile.py compare /p/lustre5/stewartj/Canopy/opt_baseline/runs $D/runs_1509ab0 --csv $D/compare_1509ab0.csv --metric 'rep_adm_*:maintain:maint_sweep_setup' --metric 'rep_adm_*:solve:m2l_kernel+dn_build_ilist+p2p_total'`, rc 0, job `f3q9JSYriP6o`):
```
KEEP rep_adm_*:maintain:maint_sweep_setup: base 8.305378e-01 s  new 1.323255e-04 s  improvement +100.0% (threshold 5%)
KEEP rep_adm_*:solve:m2l_kernel+dn_build_ilist+p2p_total: base 1.922503e+00 s  new 9.294008e-01 s  improvement +51.7% (threshold 5%)
```

Per-config values of the metric keys (base → new, seconds, improvement %):

| config | state | key | base | new | % |
|---|---|---|---|---|---|
| rep_adm_np01 | maintain | maint_sweep_setup | 6.859116e-01 | 5.784500e-05 | 100.0 |
| rep_adm_np04 | maintain | maint_sweep_setup | 1.446261e-01 | 7.448050e-05 | 99.9 |
| rep_adm_np01 | solve | m2l_kernel | 7.164792e-01 | 9.486645e-02 | 86.8 |
| rep_adm_np01 | solve | dn_build_ilist | 1.230000e-06 | 7.734494e-03 | -628720.7 |
| rep_adm_np01 | solve | p2p_total | 4.760930e-01 | 3.972177e-01 | 16.6 |
| rep_adm_np04 | solve | m2l_kernel | 2.546010e-01 | 2.806059e-02 | 89.0 |
| rep_adm_np04 | solve | dn_build_ilist | 9.800001e-07 | 7.363056e-03 | -751232.1 |
| rep_adm_np04 | solve | p2p_total | 4.753273e-01 | 3.941585e-01 | 17.1 |

`dn_build_ilist` rises from ~1 µs (the dirty-flag check on the kept list) to ~7.5 ms: that is O2's `compact_m2l_lists`, placed inside the timer's scope as R6 requires, and it is counted in the metric. The O1 metric's near-zero value means the kept path's refresh does far less than the full setups; `drv_call_wall` of `rep_adm_*` confirms the saving is real and not moved outside the timers (below).

`drv_call_wall` per config and state (improvement %; negative is slower):

| config | cold | maintain | setup | tsolve | warmA | warmB | solve |
|---|---|---|---|---|---|---|---|
| lap_np01 | -0.5 | 0.0 | -0.0 | -2.1 | -2.4 | -4.2 | |
| lap_np04 | -0.9 | -14.6 | -15.8 | -3.6 | 0.1 | -0.2 | |
| lap_np16 | -0.3 | -5.7 | -6.1 | -0.6 | -5.6 | -4.6 | |
| lap_w16 | -0.3 | -15.0 | -13.0 | -0.2 | -25.2 | -3.5 | |
| ct_np01 | 0.5 | 2.8 | 1.8 | 0.2 | 0.1 | -0.2 | |
| ct_np04 | 2.4 | -4.7 | -3.5 | 0.4 | -5.6 | -0.4 | |
| ct_np16 | -8.4 | -7.8 | -7.5 | -3.1 | 7.9 | -4.6 | |
| ct_w16 | -2.6 | -11.1 | -21.1 | -7.3 | 18.9 | 2.5 | |
| rep_exact_np01 | | 3.0 | | | | | -0.6 |
| rep_exact_np04 | | 1.3 | | | | | 0.9 |
| rep_adm_np01 | | 99.0 (695.3 → 6.6 ms) | | | | | 57.3 (1207.9 → 515.3 ms) |
| rep_adm_np04 | | 95.5 (151.8 → 6.9 ms) | | | | | 38.2 (773.3 → 477.8 ms) |

`awk -F, '$3=="drv_call_wall" && $6+0 <= -5' $D/compare_1509ab0.csv` output:
```
ct_np04,warmA,drv_call_wall,3.959564e-02,4.181053e-02,-5.6
ct_np16,cold,drv_call_wall,2.585072e-01,2.801527e-01,-8.4
ct_np16,maintain,drv_call_wall,5.882524e-01,6.339566e-01,-7.8
ct_np16,setup,drv_call_wall,5.708733e-01,6.136504e-01,-7.5
ct_w16,maintain,drv_call_wall,4.871068e+00,5.409427e+00,-11.1
ct_w16,setup,drv_call_wall,3.954390e+00,4.790196e+00,-21.1
ct_w16,tsolve,drv_call_wall,2.039752e+00,2.188771e+00,-7.3
lap_np04,maintain,drv_call_wall,1.258830e+00,1.442827e+00,-14.6
lap_np04,setup,drv_call_wall,1.229777e+00,1.424080e+00,-15.8
lap_np16,maintain,drv_call_wall,6.110081e-01,6.457649e-01,-5.7
lap_np16,setup,drv_call_wall,5.850342e-01,6.206573e-01,-6.1
lap_np16,warmA,drv_call_wall,1.919365e-01,2.027161e-01,-5.6
lap_w16,maintain,drv_call_wall,4.776661e+00,5.493603e+00,-15.0
lap_w16,setup,drv_call_wall,4.043932e+00,4.570587e+00,-13.0
lap_w16,warmA,drv_call_wall,1.722817e+00,2.157745e+00,-25.2
```
Every row is in a `lap_*` or `ct_*` config, none in `rep_*`. Those run `scaling_breakdown`/`scaling_breakdown_ct`, which never enable `complete_octants` (`grep -l 'complete_octants\|AdmissibleTopology' examples/` finds only `06_maintain_replay`). There `Solver` never calls `set_cell_occupancy` (`src/Canopy_Solver.hpp:461-465`, gated on `_builder.complete_octants()`), so `compact_m2l_lists` and `compact_neighbor_lists` return at their first line (`_has_cell_occupancy` false), and `_sort_and_refresh_kept` is reached only from `_auto_maintain_admissible`. The rows (mostly `setup`/`maintain` at 16 ranks across nodes, and `warmA` swinging both ways, e.g. `ct_w16 warmA` +18.9) are run-to-run variance of code neither optimization changed; they reject nothing. Between the baseline commit `5c0363b` and `1509ab0`, `src examples` changed only by T1's accessors and O1/O2.

Decisions:
- O1: KEEP (+100.0 %, no attributable regression). README entry "Cheaper sweep setups on a kept complete-octant tree" deleted.
- O2: KEEP (+51.7 %, no attributable regression). README entry "Skip empty live cells in the M2L and P2P kernels" deleted.
- No revert, so **Do** step 4 (rebuild, gate, replay check) did not apply; nothing built or submitted. `refresh_particles`, `_sort_and_refresh_kept`, `set_cell_occupancy`, `compact_m2l_lists`, `compact_neighbor_lists` stay, as the rule requires.
- Design-doc corrections: the Problem table's README citations (`README.md:802-812`, `:786-800`) replaced by "deleted in T6, kept", since both entries are gone; the top-level **Status:** line (stale `NOT STARTED`) now reads DONE (T1–T6; review and sweep pending). Current state bullets unchanged (no code reverted).

**Affects:** none

## T6 review

**Verdict:** Passed
**Reviewed:** `48202d7^..48202d7` (`README.md`, the design doc and this log; no reverts, so no code commits. `4d0fbd2` and the merge `4d00222` between T6j's review and T6 are not T6's, and `git diff --stat 1509ab0 4d00222 -- src tests examples` is empty)
**Evidence:** suite job `f3q9JSYriP6o` (`$OP/run_opt_profile.flux`, staged `$D/stage_1509ab0`, output `$D/runs_1509ab0`), output read and the comparison recomputed. Flux reports COMPLETED, return code 0; queue wait 38.9 min (submit 09:59:53, start 10:38:45), run time 17.9 min. Provenance: `$D/stage_1509ab0/COMMIT` is `1509ab0b9577375cdb703dda603c7af16ad34590`, whose `src tests examples` equal HEAD's. Completion: the job log ends `### suite status=0` with twelve `### <config> done` lines; `$D/runs_1509ab0` and `/p/lustre5/stewartj/Canopy/opt_baseline/runs` each hold twelve config logs. The reviewer reran `opt_profile.py compare` with both metrics into a scratch CSV: rc 0, the same two `KEEP` lines (+100.0 %, 830.5 → 0.13 ms; +51.7 %, 1922.5 → 929.4 ms), and a CSV identical to `$D/compare_1509ab0.csv` after sorting. The `awk` regression check gives the same 15 rows, none in a `rep_*` config. Failure direction: the rule's REJECT branch did not fire for either metric, which the recomputed `KEEP` lines confirm; there is no revert to check.

The diff matches **Fill in** and **Removes**: `README.md` loses exactly the two Future Optimizations entries ("Skip empty live cells in the M2L and P2P kernels", "Cheaper sweep setups on a kept complete-octant tree") and nothing else, and `git grep` finds neither title outside this design and log. `git log` shows no revert, as the rule requires for two KEEPs. The 15 regression rows are explained as the task's **Do** step 3 allows: they are all `lap_*` / `ct_*`, whose drivers never enable `complete_octants` (`git grep -l 'complete_octants\|AdmissibleTopology' -- examples/` lists only `06_maintain_replay`); occupancy is handed over only under `_builder.complete_octants()` (`src/Canopy_Solver.hpp:461-465`), and `_sort_and_refresh_kept` is called only from the Migrate branch (`:916`). Between the baseline commit `5c0363b` and `1509ab0`, `src examples` changed only by `2aaf955`, `b443276`, `c69b3a4` and `6374a3f`. The design-doc edits are the status line, the Problem table's README citations, the DONE mark and the **Met.** paragraph; no criterion, tolerance or scale changed. The **Met.** paragraph agrees with the recomputed output. No prompt file `tasks/opt-admissible-maintain_T6*.md` remains. No code was touched, so the mechanical pass has nothing to check.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `2aaf955^..6e6d72f` (code in `2aaf955`, `63e74e5`, `b443276`, `c69b3a4`, `6374a3f`, `9c38f95`; the merge `4d00222` brings only `CLAUDE.md`, `optimizations.md`, `scripts/tuolumne/opt_profile/README.md` and `tasks/opt-solve-modes.md`; `git diff --stat 6374a3f HEAD -- src tests examples cmake CMakeLists.txt` is empty)
**Evidence:** implementing session's job `alloc:f3q8tnQ29qkK:fBpfP7YbZ` (T4's gate), output re-read: the feature's full test tier is the gate script `scripts/tuolumne/run_ctest_opt_admissible.flux` (`DownwardSweep`, `LaplaceSolve`, `MultiSolve`, `UpwardSweep` on SERIAL np 1–6 and HIP np 1–4), and no later job ran it. Job log `build-tuolumne/canopy-ctest-opt-admissible.fBpfP7YbZ.log`, kept logs `build-tuolumne/ctest-opt-admissible-{serial,hip}.fBpfP7YbZ.LastTest.log`. It ran inside a loop allocation that has since ended, so flux no longer knows the job ID; per the T4 review it had no queue wait and ran 6.8 min, exit 0. Provenance: it echoes git HEAD `6374a3f99980`, the last commit that touches code, and every later commit leaves `src tests examples` and the CMake files unchanged, so it ran HEAD's code. Completion: `100% tests passed, 0 tests failed out of 24` with `ctest SERIAL rc=0`, then `out of 16` with `ctest HIP rc=0`, the log's last line. Both directions and agreement were checked by the T4 review (Check B, the wrong-occupancy solves and the refusals all inside OK tests) and are unchanged. The replay check (T5, job `alloc:f3q8tnQ29qkK:fJxDzRfCT`) and the suite (T6, job `f3q9JSYriP6o`) ran the same code. All four evidence checks pass, so no verification job was run.

Mechanical pass over the whole range (`review_checks.py --range 2aaf955^..HEAD`, no renamed or removed names to pass): 21 K4, 2 M3 and 3 S2 candidates, each already dismissed by the task reviews (occupancy and ghost-cell uploads, the post-fence boundary and kept-count reads, `P2P::refresh_particles`'s device fill, test-side copies, test-side MPI on host vectors, and comment prose). No prompt file `tasks/opt-admissible-maintain_*.md` remains.

Cross-task staleness: every symbol the feature added has a user — `refresh_particles` (three, called from `_sort_and_refresh_kept`), `_sort_and_refresh_kept` (Migrate branch, `src/Canopy_Solver.hpp:916`), `set_cell_occupancy` (both, from `Solver::solve` `:461-465`), `compact_m2l_lists` and `compact_neighbor_lists` (from their `execute`), `active_m2l_pair_count`, `active_neighbor_entry_count` and `num_empty_cells` (tests), `detail::compact_csr_by_occupancy`, `detail::read_view_entry`, `detail::compact_nbr_list_by_occupancy` (the compactions), `Solver::upward()` and `Solver::p2p()` (tests). `_sort_and_setup_kept` keeps its caller `_finish_topology_stable`. The only **Removes** entries are T6's two README Future Optimizations entries, and both are still gone.

Consistency: T3 and T4 apply the same contract (`std::invalid_argument` on a size mismatch, `std::logic_error` before `setup`, the R2 `data()` guard, compaction inside the existing timer scope, output buffers allocated only when the built lists change, kernels in free `detail` functions capturing locals). Across the range: commit subjects carry `opt(O1)` on `b443276` only and `opt(O2)` on `c69b3a4` and `6374a3f` only; no added `KOKKOS_CLASS_LAMBDA`, `[=]`, `this->`, TODO or history wording; no `MPI_` call added under `src/`; `src/Canopy_Profiling.hpp` and `tests/CMakeLists.txt` untouched; both new job scripts carry the SPDX line.

The doc: Current-state line citations were spot-checked against HEAD and hold. The Known risks stay stated as open conditions (R1, R2 guards in the code; R3's replay-scale byte figure was never recorded; R5 did not arise since nothing was reverted; R6 holds, the compaction is inside `dn_build_ilist`). Cosmetic edits made with this verdict: **Status:** set to COMPLETE, and the Current-state measurements bullet labelled as the replay figures without O1 and O2, pointing at `## T6` for the suite's results.

1. [follow-up] `optimizations.md` — the three optimization opportunities this feature noticed (T2: cache `sort_particles_by_leaf`'s sorted key table on the kept path; T3: read the per-depth boundaries in one subview copy instead of one `deep_copy` each; T4: build the solve's occupancy vector once and share it between `DownwardSweep` and `P2P`) are only in this log. The `CLAUDE.md` rule to record them in `Optimizations.md` arrived with the `develop` merge after T2–T4, which followed the rule then in force; the file is still a bare heading. Recording them there is a docs change outside this design's tasks.
2. [follow-up] R3 — the replay-scale size of the built M2L and P2P lists (and so the device memory the output buffers add) was never measured; worth recording before running complete-octant trees at much larger N.

**Affects:** none
