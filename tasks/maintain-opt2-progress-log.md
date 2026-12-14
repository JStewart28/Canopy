# Maintenance round 2 — progress log

Session record for maintain-opt2. Companion to `maintain-opt2.md`, which holds
the design, the task sequence and the risks; this file holds what actually
happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `maintain-opt2.md` can cite it
by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. Name the binaries those jobs
ran (path, timestamp, md5 from the gate's provenance block): a review whose
`git diff <commits>..HEAD -- src tests examples CMakeLists.txt cmake` is empty
reuses them and recompiles nothing.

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

**Commits:** `2d3cebe` `[docs]` (gate script `scripts/tuolumne/run_ctest_maintain_opt2.flux`); `0abe343` `[T1-timers]` (the nine scopes).
**Jobs:** suite `f3qwQR98PP7m`, `scripts/tuolumne/opt_profile/run_opt_profile.flux`, stage `/p/lustre5/stewartj/Canopy/opt_maintain-opt2/baseline/stage`, runs `/p/lustre5/stewartj/Canopy/opt_maintain-opt2/baseline/runs`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qwQR98PP7m.log`: criterion met (`### suite status=0`, every launch `done`, `commit: 0abe343c48e8233cd73b0d110f3d4baed690d3b1` = `stage/COMMIT`).

Staged binaries (provenance block): `maintain_replay` md5 `b117001f57c3f6e0bcdf1e3cf25730e2`, `scaling_breakdown` md5 `8a6590c82b8b0cfefd46276ae88e9371`, `scaling_breakdown_ct` md5 `e3fd7dd12ffd9367717c0ce0c10be995`, all built from `0abe343` in `build-tuolumne/` (configured by `run_cmake_tuolumne.sh`: RelWithDebInfo, profiling level 2) with `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` (log `build-tuolumne/make-t1.log`, rc 0). No warning names a changed file; the only warnings are the HIP `-Wpass-failed` occupancy notes.

Decisions:
- **Commit order `[docs]` first, `[T1-timers]` last**, so that `stage_opt_profile.sh` records the timer commit in `stage/COMMIT`. No commit came between the timer commit and staging; `stage/DIRTY` is empty. The design doc and log commit follows staging.
- **Only `_finish_topology_change` has the `maint_*_setup` children.** `_sort_and_setup_kept` and `_sort_and_refresh_kept` open `maint_sweep_setup` without children. The pre-setup `Kokkos::fence` stays inside `maint_sweep_setup` and outside the three children.
- In both indexed finalizers the `offsets`/`payload` scratch vectors are declared inside the `*_group` / `*_lists` brace block, so their deallocation is timed with the grouping. The `clear()` calls at the top of each finalizer stay outside the sub-scopes.
- `TIMER_P2P_SETUP_NBR_LISTS` sits after `TIMER_MAINT_P2P_SETUP` in `Canopy_Profiling.hpp`. It has no profiled parent in `P2P::setup`.
- The suite needs 4 nodes, so it was submitted from a login node to the system queue rather than inside the loop's 1-node allocation (same stage directory, no re-stage).
- The 16-rank scaling launches exit `rc=139` after their done marker (the known issue in `Known_issues.md`). They leave `.core` files in `$D/baseline/runs/`.

Baseline, `rep_exact_*` `maintain`, `opt_profile.py summary` `median_max_s` (ms, share of `drv_call_wall`):

| Key | `rep_exact_np01` (ms) | share | `rep_exact_np04` (ms) | share |
|---|---|---|---|---|
| `drv_call_wall` | 733.73 | 100 % | 284.36 | 100 % |
| `comm_plan_build` | 558.48 | 76.1 % | 197.56 | 69.5 % |
| — `commplan_finalize_m2l` | 356.24 | 48.6 % | 140.61 | 49.4 % |
| —— `commplan_m2l_group` | 124.82 | 17.0 % | 23.17 | 8.1 % |
| —— `commplan_m2l_sort` | 231.52 | 31.6 % | 118.17 | 41.6 % |
| —— `commplan_m2l_xfer` | 0.0035 | 0.0 % | 0.52 | 0.2 % |
| — `commplan_finalize_p2p` | 100.68 | 13.7 % | 23.11 | 8.1 % |
| —— `commplan_p2p_lists` | 100.67 | 13.7 % | 21.91 | 7.7 % |
| —— `commplan_p2p_xfer` | 0.0035 | 0.0 % | 1.27 | 0.4 % |
| — `commplan_dtt_traversal` | 98.09 | 13.4 % | 32.14 | 11.3 % |
| `maint_sweep_setup` | 130.55 | 17.8 % | 39.71 | 14.0 % |
| — `maint_up_setup` | 7.86 | 1.1 % | 7.16 | 2.5 % |
| — `maint_dn_setup` | 3.09 | 0.4 % | 3.60 | 1.3 % |
| — `maint_p2p_setup` | 119.34 | 16.3 % | 29.84 | 10.5 % |
| `p2p_setup_nbr_lists` | 116.93 | 15.9 % | 26.93 | 9.5 % |
| `maint_compare_build` | 24.14 | 3.3 % | 17.41 | 6.1 % |
| `repartition` | 13.98 | 1.9 % | 25.69 | 9.0 % |
| `builder_build` | 0.53 | 0.1 % | 0.84 | 0.3 % |

`p2p_setup_nbr_lists` is 98 % / 90 % of `maint_p2p_setup`. The P2P finalize at np01 is entirely the grouping and per-list sort.

**Coverage and the user's decision on judging it.** From `median_max_s`, the sub-key sums ÷ parents are 99.8 % (sweep), 100.03 % (M2L), 99.99 % (P2P) at np01, but 102.2 % (sweep: 40.60 / 39.71 ms), 100.9 % (M2L) and 100.3 % (P2P) at np04. The sweep sum at np04 exceeds the literal 2 %. Cause: `max_s` is a per-key maximum over ranks, and the up, down and P2P setups have their slowest rank on different ranks, so a sum of per-key maxima is at least the per-rank maximum of the sum. Per-call evidence from the `CANOPY_TIMER` lines of `runs/rep_exact_np0{1,4}.log`: at np04 the `max_s` sum ÷ parent is 1.012–1.048 for the sweep in all 12 maintain calls, but the `mean_s` ratio is 0.9989–0.9992 in every call (M2L 0.9999, P2P 0.9997–0.9999). At np01, max = mean and the ratio is 0.9994–0.9995. Every maintain call is a `Rebalance`: 13 `maint_sweep_setup` lines for 13 `drv_call_wall` lines in each log. The remaining 0.1–0.3 % is the pre-setup fence. The user decided that coverage is judged on `median_mean_s` at np04 and `median_max_s` at np01: sweep 99.7 % (38.42 / 38.54 ms), M2L 99.99 %, P2P 99.98 % at np04. All are within 2 %, so the criterion is met.

**Entry conditions** (5 % of `drv_call_wall` in either `rep_exact` config, `median_max_s`):
- O2 / T3: `p2p_setup_nbr_lists` = 15.9 % (np01), 9.5 % (np04) → **taken**.
- O3 / T4: `maint_up_setup + maint_dn_setup` = 10.95 ms, 1.5 % (np01); 10.77 ms, 3.8 % (np04) → **NOT TAKEN**, marked so in `maintain-opt2.md`.

**Affects:** T3: taken (`p2p_setup_nbr_lists` 15.9 % / 9.5 % of `drv_call_wall`). T4: NOT TAKEN (`maint_up_setup + maint_dn_setup` 1.5 % / 3.8 %). T2: baseline `commplan_finalize_m2l` 356.2 / 140.6 ms splits as `commplan_m2l_sort` 231.5 / 118.2, `commplan_m2l_group` 124.8 / 23.2, `commplan_m2l_xfer` 0.0035 / 0.52 ms. `commplan_m2l_xfer` is not large (R1), so O1 removes nearly all of the M2L finalize. V1: baseline runs are `/p/lustre5/stewartj/Canopy/opt_maintain-opt2/baseline/runs` (summary `$D/baseline/summary.csv`); per-key coverage at np>1 is judged on `mean_s`, not on summed `max_s`.

## T1 review

**Verdict:** Passed
**Reviewed:** `2d3cebe^..0abe343`
**Evidence:** implementing session's job `f3qwQR98PP7m`, output read; nothing rebuilt or resubmitted (`git diff 0abe343..HEAD -- src tests examples CMakeLists.txt cmake` is empty). Script `scripts/tuolumne/opt_profile/run_opt_profile.flux`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qwQR98PP7m.log`; flux reports `COMPLETED`, rc 0, queue wait 79 min (submit 11:45:05, start 13:04:10), run time 13.27 min. The log echoes `commit: 0abe343c48e8233cd73b0d110f3d4baed690d3b1` with empty `uncommitted:`, equal to `$D/baseline/stage/COMMIT` (`stage/DIRTY` empty) and to the `[T1-timers]` commit; it ends `### suite status=0` with all twelve launches `done` (the four 16-rank launches `rc=139`, the known issue). The exit criterion's grep of `$D/baseline/summary.csv` gives 18 lines, all `median_max_s` > 0. Coverage from `summary.csv` medians: np01 `median_max_s` sweep 99.8 %, M2L 100.0 %, P2P 100.0 %; np04 `median_mean_s` (the basis the user settled in `## T1`) sweep 99.7 %, M2L 99.6 %, P2P 99.9 %, all within 2 %. Failure direction: this criterion's failing case is a scope outside its parent, which would push a sum above 102 %; none does on the settled basis.

Diff: the nine constants sit beside their parents in `src/Canopy_Profiling.hpp`; the scopes in `finalize_m2l_plan_indexed`, `finalize_p2p_plan_indexed`, `_finish_topology_change` and `P2P::setup` wrap exactly the work the Measurement table names and move no statement across a boundary that changes behaviour (only the `offsets`/`payload` scratch moved into the group/lists block, recorded in `## T1`). All are `CANOPY_SCOPED_TIMER_DETAILED`, feed nothing into the solve, and add no MPI call, kernel, View or `KOKKOS_ENABLE_*`. The gate script differs from `run_ctest_optimizations1.flux` only by clone path, `mo2` prefix, the `serial|both` argument and HIP-stem selection by binary existence, as Fill in and the Gate definition state. Commit prefixes are `[docs]` and `[T1-timers]`, not mixed. `review_checks.py` found no candidates; the build log `build-tuolumne/make-t1.log` has only the HIP `-Wpass-failed` notes. No prompt file remains.

1. [nit] `tasks/maintain-opt2.md` T1 **Met.** — states np04 `median_mean_s` coverage as M2L 100.0 % / P2P 100.0 % (the log says 99.99 % / 99.98 %, from per-call ratios); the sums of the `summary.csv` medians give 99.6 % / 99.9 %. Both bases are within 2 %, so the criterion holds; recorded, no change.

**Affects:** none

## T2

**Commits:** `6dd04c3` `[O1]` (plan, `DownwardSweep` stage 1, `Solver`, `maintain_replay`, tests, `README.md:63`); `21a27c3` `[docs]` (design doc **DONE** and two stale line numbers, this log, `scripts/tuolumne/run_mo2_t2_failure.flux`).
**Jobs:**
- Gate `f3qxKKuphx1M`, `scripts/tuolumne/run_ctest_maintain_opt2.flux o1 'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxKKuphx1M.log`: **pass**. Flux `COMPLETED` rc 0 (queued 13:41:08, ran 13:56:36–14:01:30). `rc_serial=0 rc_hip=0`, SERIAL 24/24, HIP 8/8. Provenance: HEAD `6dd04c38fe7158d40c4f89056d1ee2d2d08c128a`, `git status --porcelain -- src tests examples` empty. The copied ctest logs are `build-tuolumne/ctest-mo2-o1-serial.nojob.LastTest.log` and `build-tuolumne/ctest-mo2-o1-hip.nojob.LastTest.log`: inside a job the wrapper submits, `FLUX_JOB_ID` is unset, so the gate script echoes `jobid: nojob` and names its copies `.nojob.` instead of `.<jobid>.`. The next gate run will overwrite them under the same name.
- Step 5 `f3qxVVVKCYwH`, `scripts/tuolumne/run_mo2_t2_failure.flux`, log `build-tuolumne/canopy-mo2-t2-failure.f3qxVVVKCYwH.log`: **fails at `EXPECT_THROW`**. Flux `FAILED` rc 1. The provenance shows the uncommitted edit, which removes the throw from `m2l_interaction_lists()`. The only `Failure` lines are `tstCommunicationPlan.hpp:801` (`EXPECT_THROW( lean.m2l_interaction_lists(), std::logic_error )`, "Actual: it throws nothing"), once per rank at np 2. Binary md5 `06e777bfd9672344dc68dc604380f50c`. The source was then restored (`git checkout -- src/Canopy_CommunicationPlan.hpp`) and `Canopy_Test_CommunicationPlan_MPI_SERIAL` rebuilt (`make-t2-step5.log`, `make-t2-restore.log`, both rc 0). The md5 was `df8fcf3d…` before the edit, `06e777bf…` with it, and `df8fcf3d…` after the restore, the same as the gate's binary.

Binaries the gate ran, all in `build-tuolumne/` and built from `6dd04c3`:

| Binary | Timestamp | md5 |
|---|---|---|
| `tests/Canopy_Test_CommunicationPlan_MPI_SERIAL` | 2026-12-14 13:28:23 (rebuilt 14:04:59, same md5) | `df8fcf3dff20c18bcf9bc8710228d42d` |
| `tests/Canopy_Test_DownwardSweep_MPI_SERIAL` | 2026-12-14 13:30:13 | `35d363be428f7298fa09bb362136b070` |
| `tests/Canopy_Test_FarFieldContract_MPI_SERIAL` | 2026-12-14 13:31:37 | `a86686d13227494961e33966b2134052` |
| `tests/Canopy_Test_LaplaceSolve_MPI_SERIAL` | 2026-12-14 13:33:12 | `64f9379c2d42a311b0d93a2cf5080657` |
| `tests/Canopy_Test_DownwardSweep_MPI_HIP` | 2026-12-14 13:36:15 | `2b1b9645b8e210e16d5d781fec8abee5` |
| `tests/Canopy_Test_LaplaceSolve_MPI_HIP` | 2026-12-14 13:38:51 | `76a9a3e4107b511fe83985631763d2bd` |
| `examples/06_maintain_replay/maintain_replay` (not run) | 2026-12-14 13:40:55 | `8aaf8363eba1175522f23919e92cf190` |

Build: `make -j 32 Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_FarFieldContract_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_HIP maintain_replay`, log `build-tuolumne/make-t2.log`, rc 0. The log has no warning other than the HIP `-Wpass-failed` occupancy notes. Step 5 rebuilt only `Canopy_Test_CommunicationPlan_MPI_SERIAL`, twice.

Decisions:
- **Name of the storage query:** `M2LListStorage built_m2l_list_storage() const`, beside the setter `set_m2l_list_storage` and the getter `m2l_list_storage()` of the next build. `build()` sets `_built_m2l_list_storage` at its start, after the `EmissionsOnly` check. `m2l_interaction_lists()` throws when it is not `Materialized`. `DownwardSweep` stage 1 reads the query; it does not catch the exception.
- **`build()` check first:** the `EmissionsOnly`-without-indexed `std::logic_error` is the first statement of `build()`, so a refused build changes no member. The test asserts `valid()` stays false after it.
- **Stage 1 shape:** on an indexed plan, `n_list_pairs = m2l_emissions().size()`. On a hash-driven plan, it is the sum over `m2l_interaction_lists()`, which that branch needs anyway to flatten the lists. The emissions-vs-lists consistency check runs inside the `ilist_s1_collect_entries` scope, only on a `Materialized` indexed plan. Its error message is unchanged.
- **`finalize_m2l_plan_indexed`:** both scopes, `commplan_m2l_group` and `commplan_m2l_sort`, are kept and wrap an `if ( materialize )`. Under `Materialized` it executes exactly the statements it did before, inside the same scopes. `src/Canopy_Profiling.hpp` is untouched, including its `:143` comment (`git diff 0abe343 -- src/Canopy_Profiling.hpp` empty).
- `Optimizations.md` and the rest of `README.md` are V1's to edit. T2 changed only the `indexed_comm_plan` row.
- **Comments:** every comment listed in Approach O1 now names `m2l_interaction_lists()`. The two `tstFarFieldContract.hpp` comments that cited `CommunicationPlan.hpp:96, :219` for the public field now cite the accessor without line numbers. Comments that say `sort_interaction_lists()` or `build_all_interaction_lists` stay as they are.
- **`emissionsOnlyListMatches`:** it builds a second `DownwardSweep` from an `EmissionsOnly` plan on the `CachingFixture` tree and compares it with the fixture's `Materialized` plan through `countInteractionListDiffs`. It covers both classifies, under the default cap and under a count cap of half the keys. Both bases, `LaplaceKernel` and `CartesianTaylorBasis` (softening 1e-3), are tested as `csrMatchesPlan` does. Under the count cap the np 1 output shows `fallback=505` pairs, so the fallback table is exercised.
- **Step 5 ordering:** the temporary edit and its rebuild were made after the gate finished, not just after it was submitted. The gate sat in `SCHED` for 15 minutes, and a rebuild while it was waiting would have replaced the `CommunicationPlan` binary it was about to run.
- **Conventions:** over `git diff origin/develop...HEAD -- src`, the `KOKKOS_CLASS_LAMBDA|[=]|this->`, `MPI_` and `KOKKOS_ENABLE_|MPI_COMM_WORLD` greps are empty. The history grep's only hit is a context line of the README diff (the `tree_balance_max_level_delta` row, where "refused to" matches `used to`), not an added line. Removes: the `M2LPlan::interaction_lists` field and every `.interaction_lists` expression are gone. The remaining list-size sum (`DownwardSweep.hpp:2076`) runs only on the hash-driven branch.

No `Solver`-driven test threw from `m2l_interaction_lists()` (R2 did not surface). `LaplaceSolve` passed at SERIAL np 1–6 and HIP np 1–4 with the `Solver` on `EmissionsOnly`. The skips in the logs are what these stems already skip: `bitForBitArtifacts` outside SERIAL np 1–2, `FarFieldContract.levelReachesTheKey`, and `LaplaceSolve.crossRankAgreement` at np 1.

**Affects:** V1: O1 targets `commplan_finalize_m2l` (baseline 356.2 / 140.6 ms at `rep_exact_np01` / `np04`) and through it `comm_plan_build` and `drv_call_wall`. Under the `Solver`, `commplan_m2l_group` and `commplan_m2l_sort` keep their keys but time only an untaken branch (expect ≈ 0 ms, still present, so `compare` reports no `ERROR`). `commplan_m2l_xfer` should stay ≈ 0.0035 / 0.52 ms. `ilist_s1_collect_entries` loses the host size sum. The gate script copies its `LastTest.log` files as `.nojob.` under the loop's wrapper (V1 reading gate output should look there).

## T2 review

**Verdict:** Passed
**Reviewed:** `6dd04c3^..6dd04c3` (code); `21a27c3`, `6a80892` are `[docs]` only (`tasks/`, `scripts/tuolumne/run_mo2_t2_failure.flux`).
**Evidence:** implementing session's jobs, output read; nothing rebuilt or resubmitted. `git diff 6dd04c3..HEAD -- src tests examples CMakeLists.txt cmake` is empty, and the md5 of all six test binaries in `build-tuolumne/tests/` equals the gate's provenance block. Gate `f3qxKKuphx1M` (`scripts/tuolumne/run_ctest_maintain_opt2.flux o1 'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxKKuphx1M.log`): flux `COMPLETED` rc 0, queue wait 15.5 min (submit 13:41:08, start 13:56:36), run time 4.9 min; HEAD `6dd04c38fe7158d40c4f89056d1ee2d2d08c128a`, empty `git status --porcelain -- src tests examples`; SERIAL np 1–6 24/24 passed, HIP np 1–4 8/8 passed, `rc_serial=0 rc_hip=0`. In `ctest-mo2-o1-serial.nojob.LastTest.log`, `CommunicationPlan.emissionsOnlyKeepsTransfers` and `DownwardSweepCaching.emissionsOnlyListMatches` are `OK` 21 times each (one per rank over np 1–6) and `LaplaceSolve.bitForBitArtifacts` `OK` 3 times (np 1–2), skipped elsewhere; in the HIP log `emissionsOnlyListMatches` is `OK` 10 times (np 1–4). Failure direction: step 5 job `f3qxVVVKCYwH` (`scripts/tuolumne/run_mo2_t2_failure.flux`, log `build-tuolumne/canopy-mo2-t2-failure.f3qxVVVKCYwH.log`), flux `FAILED` rc 1, no queue wait, run time 29 s; its provenance shows HEAD `6dd04c3` plus exactly the uncommitted removal of the throw from `m2l_interaction_lists()`, and its only failures are `tstCommunicationPlan.hpp:801` (`EXPECT_THROW( lean.m2l_interaction_lists(), std::logic_error )`, "it throws nothing") on both ranks at np 2. The exit criterion's `.interaction_lists` grep over `src tests examples` is empty; `maintain_replay` built (`make-t2.log`, rc 0).

Diff: every touched file is in Fill in (the `README.md:63` row sits in the `[O1]` commit, as Do step 1 and the README Conventions row require, so a V1 revert takes it with the code). The enum, setter, getters, private `_m2l_lists`, the throwing accessor and the `build()` check match Approach O1 and the decisions in `## T2`; the refused `build()` leaves the plan invalid and unchanged. Under `Materialized`, `finalize_m2l_plan_indexed` runs the same statements in the same scopes; under `EmissionsOnly` it keeps the `receives`/`sends` transfer, and `build_all_interaction_lists_indexed` clears `_m2l_lists`, so no stale lists survive. Stage 1 reads the lists only on a hash-driven plan or for the consistency check of a `Materialized` indexed plan; the hash-driven branch still throws on a target missing from the sweep's tree, so dropping the general size check there loses no failure case. No `src`/`examples` reader of the lists remains outside the hash-driven or `Materialized` paths. Convention greps over `git diff origin/develop...HEAD -- src` (`KOKKOS_CLASS_LAMBDA|[=]|this->`, `MPI_`, `KOKKOS_ENABLE_|MPI_COMM_WORLD`) are empty; no added line matches the history-wording grep; `git diff 0abe343 -- src/Canopy_Profiling.hpp` is empty. No new kernel, View or MPI call. `review_checks.py` gave one candidate (S2 at `CommunicationPlan.hpp:269`), a prose comment, dismissed; `make-t2.log` has only the HIP `-Wpass-failed` notes. Removes: the field and every `.interaction_lists` expression are gone; the unconditional size-sum loop is gone. No prompt file `tasks/maintain-opt2_T2.md` remains.

1. [follow-up] `tests/tstFarFieldContract.hpp:52`, `:438` — the comments cite `src/Canopy_CommunicationPlan.hpp:481` and `:477-486` for where the plan puts a target's list on one rank; that code is `emit_m2l_pair` (`:712-730`). The citations were already off before T2 (they predate this design); T2 rewrote the surrounding words but not the line numbers. Not charged to T2.

**Affects:** none

## T3

**Commits:** `a918351` `[O2]` (`CommunicationPlan` CSR and `p2p_neighbor_csr()`, `P2P::setup` and `build_neighbor_lists_device`, the two new tests, the `tstP2P.hpp:449` constructor fix); the `[docs]` commit that adds this section (design doc **DONE** and stale line citations, this log, `Known_issues.md`, `scripts/tuolumne/run_mo2_t3_failure.flux`).
**Jobs:**
- Gate `f3qxmeF6GVG3`, `scripts/tuolumne/run_ctest_maintain_opt2.flux o2 'CommunicationPlan|P2P|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxmeF6GVG3.log`: **pass**. Exit rc 0 (submitted 14:38:51, started 14:39:49, about 4 min of run time). `rc_serial=0 rc_hip=0`, SERIAL 18/18, HIP 8/8 (HIP stems `P2P|LaplaceSolve`; the script reports `Canopy_Test_CommunicationPlan_MPI_HIP MISSING`, as intended). Provenance: HEAD `a9183519dfc7a3e17ab5ca15faf97a1bb1148c83`, `git status --porcelain -- src tests examples` empty. Copied ctest logs: `build-tuolumne/ctest-mo2-o2-serial.nojob.LastTest.log`, `build-tuolumne/ctest-mo2-o2-hip.nojob.LastTest.log` (no `FAILED` line in either). `CommunicationPlan.p2pCsrMatchesNeighborLists` `OK` 21 times in the SERIAL log (every rank, np 1–6); `P2P.indexedPlanMatchesHashPlan` `OK` 21 times SERIAL and 10 times HIP (every rank, np 1–4); `LaplaceSolve.bitForBitArtifacts` `OK` 3 times (np 1–2), skipped elsewhere.
- Step 6 `f3qxpQYpeNHM`, `scripts/tuolumne/run_mo2_t3_failure.flux`, log `build-tuolumne/canopy-mo2-t3-failure.f3qxpQYpeNHM.log`: **fails on the field comparison**. Exit code 1, 20.5 s. Its provenance shows HEAD `a918351` plus exactly the uncommitted edit (`for ( int n = first; n < last - 1; ++n )` in the indexed branch of `build_neighbor_lists_device`). The only failures are `tstP2P.hpp:916` (the per-particle `ADD_FAILURE` of a differing potential or gradient, ten per rank) and `tstP2P.hpp:925` (`EXPECT_EQ( mismatches, 0 )`, "Which is: 973" and "Which is: 1022" on the two ranks at np 2). Binary md5 with the edit `8624e03cc7d81154c3fbb636fed5ce24`. The source was restored (`git checkout -- src/Canopy_P2P.hpp`) and `Canopy_Test_P2P_MPI_SERIAL` rebuilt (`make-t3-step6.log`, `make-t3-restore.log`, both rc 0); the restored binary's md5 `3bb6b1e1…` equals the gate's.

Binaries the gate ran, all in `build-tuolumne/` and built from `a918351`:

| Binary | Timestamp | md5 |
|---|---|---|
| `tests/Canopy_Test_CommunicationPlan_MPI_SERIAL` | 2026-12-14 14:29:54 | `167bdd781c44b34281d0732f869f9197` |
| `tests/Canopy_Test_P2P_MPI_SERIAL` | 2026-12-14 14:32:00 (rebuilt 14:48:21 after step 6, same md5) | `3bb6b1e1ab59c47c1de8c99a64452f5b` |
| `tests/Canopy_Test_LaplaceSolve_MPI_SERIAL` | 2026-12-14 14:33:48 | `c2c9288568aa049e39c0e868eb3c2527` |
| `tests/Canopy_Test_P2P_MPI_HIP` | 2026-12-14 14:35:29 | `0e79c069b3a6545236f9404f9777852f` |
| `tests/Canopy_Test_LaplaceSolve_MPI_HIP` | 2026-12-14 14:38:37 | `c47d0fd3932f291921b537969d75211e` |

Build: `make -j 32 Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_P2P_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_P2P_MPI_HIP Canopy_Test_LaplaceSolve_MPI_HIP`, log `build-tuolumne/make-t3.log`. The first run built `CommunicationPlan` SERIAL and stopped at the pre-existing `tstP2P.hpp:449` error (below); the same line rerun after the fix, rc 0, overwrote the log (the `CommunicationPlan` binary was up to date and not relinked). The log has no warning other than two HIP `-Wpass-failed` occupancy notes (`UpwardSweep::run_m2m_at_depth`, `DownwardSweep::run_m2l_fallback_at_depth`), neither in a changed file. Step 6 rebuilt only `Canopy_Test_P2P_MPI_SERIAL`, twice.

Step 1, the two facts (read before coding):
- **Target order does not reach the result.** `P2P::execute` launches `P2P_intra_leaf` and `P2P_inter_leaf` (and the level-3 `P2P_inter_leaf_rerun`) as one thread per local particle `pi`; each reads its league `particle_to_league( pi )`, sums over its own leaf (intra) or its league's local then ghost neighbour list (inter) in list order into registers, and adds into `potential_out( pi, · )` / `gradient_out( pi, ·, · )` only (`P2P.hpp`, the "Single-writer: no atomic needed" stores). No write is shared between targets; each target's lists keep the source key order on both paths (the CSR groups are sorted by source key, and the local/ghost split preserves relative order). The league numbering changes (ascending cell index instead of map order), but a particle's league maps to the same cell and the same lists. So the result stays bitwise and the test uses `==` (no tolerance question arose).
- **No target is skipped.** The map walk skips a `neighbor_lists` key not in `key_to_idx`. Every key is `cells[t].key` of a traversal index `t`, and the indexed traversal reaches each key through `_key_to_idx` (only the occurrence the key map holds is linked into the tree, `build_index_tables`), the same last-occurrence rule as `P2P::setup`'s `key_to_idx` over the same `tree_builder.cells()`. So it skips none, and the CSR walk visits every target with a non-empty group, which is exactly the map's key set (`p2pCsrMatchesNeighborLists` checks this).

Decisions:
- **`key_to_idx` in `P2P::setup` stays.** `build_exchange_plan` resolves send cells through it, and `setup` resolves ghost leaves through it. **Removes** therefore reduces to: on an indexed plan, `build_neighbor_lists_device` does no `key_to_idx` or `_ghost_leaf_key_to_idx` lookup. Confirmed by reading: its indexed branch (`if ( comm_plan.has_p2p_neighbor_csr() )`) reads only the CSR, `ghost_cell` and a local `cell_ghost` array; every `find` is in the `else` branch (the map walk, unchanged apart from indentation under the new braces). The comments that described the lookups as the only path (`setup`'s comment before the scope, the function header) now name both paths.
- **Ghost resolution shared.** `setup` resolves `_ghost_leaf_keys` to cell indices once (`ghost_cell`), before the `p2p_setup_nbr_lists` scope, and both the indexed branch (which inverts it into the per-cell ghost-buffer index `cell_ghost`, inside the scope) and the complete-octant branch (`_d_ghost_leaf_cell`) use it. An unresolved ghost key throws `std::logic_error` on an indexed plan or a complete-octant tree, as the complete-octant branch already did; the hash-driven plan on a tree without complete octants keeps tolerating it, as before.
- **Validity flag.** `p2p_neighbor_csr()` and the new `bool has_p2p_neighbor_csr() const` read the existing `_m2l_emits_valid` ("the last `build()` was indexed"), whose comment now names both buffers. `P2P` branches on `has_p2p_neighbor_csr()`, not on the `indexed_build()` setting, so a plan whose setting changed after its last build is walked by what it holds.
- **CSR size check.** The indexed branch throws `std::logic_error` if the CSR's `offsets.size()` differs from `_leaf_particle_offsets.extent( 0 )` (both `cells.size() + 1`) while it has sources or ghosts, so a plan built on another cell list fails loudly instead of indexing the wrong cells.
- **CSR kept in the finalizer.** `finalize_p2p_plan_indexed` passes the members `_p2p_csr.offsets` / `_p2p_csr.sources` to `impl::for_each_target_group` (so their capacity survives across builds), sorts each group in place by `cells[s].key`, and fills `neighbor_lists` from the sorted group, so the per-list `std::sort` of keys is gone and the list content and order are unchanged (the traversal names each key by one index, so sorting indices by key gives the same key sequence). All of it is inside the existing `commplan_p2p_lists` scope; `git diff 0abe343 -- src/Canopy_Profiling.hpp` is empty. The hash-driven `finalize_p2p_plan` is untouched.
- **Equality on every backend.** `indexedPlanMatchesHashPlan` compares with `==` on SERIAL and HIP: the HIP non-reproducibility of `Known_issues.md` is run to run of a whole solve, while here both P2P objects run the same kernel on identical lists in one process, which the `EXPECT_EQ` of `testP2PIdempotentExecution` already relies on in this stem on HIP. It also asserts a nonzero field and, at np > 1, a nonzero global ghost count, so the equality is not vacuous. HIP passed at np 1–4.
- **Step ordering, as in T2:** the step 6 edit and its rebuild were made after the gate had finished (it ran from 14:39:49 and exited before 14:44), not merely after it was submitted.
- **Pre-existing build break fixed in scope.** The first build stopped at `tests/tstP2P.hpp:449` (`TreeBuilder` constructed with `std::array<double, 3>`; the constructor takes `std::array<double, 6>`), recorded in `Known_issues.md` as "The `P2P` `unit` test target does not compile", pre-existing (signature drift from `8b0298e`). The exit criterion needs the P2P stem to build, and `tests/tstP2P.hpp` is in T3's Fill in, so the call now passes `std::array<double, 6>{0.1, …}` like the file's other constructors, and the entry is removed from `Known_issues.md`. Every pre-existing `P2P` test then passed at SERIAL np 1–6 and HIP np 1–4. The fix sits in the `[O2]` commit, so a V1 revert of O2 would bring the compile error back; V1 should keep that one line if it reverts.
- **Conventions:** over `git diff origin/develop...HEAD -- src`, the `KOKKOS_CLASS_LAMBDA|[=]|this->`, `MPI_` and `KOKKOS_ENABLE_|MPI_COMM_WORLD` greps are empty; no added `src`/`tests` line matches the history-wording grep. No new View, kernel or MPI call; the new host loops are serial (R4). `README.md` and `Optimizations.md` are untouched (`git diff origin/develop...HEAD` shows only T2's README row).

Signatures added: `struct P2PNeighborCSR { std::vector<int> offsets; std::vector<int> sources; }` (`CommunicationPlan.hpp`), `const P2PNeighborCSR& CommunicationPlan::p2p_neighbor_csr() const`, `bool CommunicationPlan::has_p2p_neighbor_csr() const`. Changed: `P2P::build_neighbor_lists_device( comm_plan, cell_key_to_idx, const std::vector<int>& ghost_cell )` (public internal helper; its only caller is `P2P::setup`).

Bugs only running revealed: none beyond the pre-existing compile break above.

Optimization opportunity noticed (not recorded in `Optimizations.md`: the Conventions row reserves that file for V1, which this prompt's out-of-scope list repeats; V1 should carry it over if O2 is kept): `P2P::setup` still builds a hash over every cell (`key_to_idx`) for `build_exchange_plan`'s send-cell resolution and the ghost resolution. On an indexed plan the finalizer already knows both as cell indices (`_p2p_ghost_buf`/`_p2p_send_buf` are filled from `cells[s].key`/`cells[t].key`), so the plan could hand them over as indices and `setup` would need no cell hash. The upload of the five lists also copies each `std::vector` element by element into a fresh host mirror; an unmanaged host View over the vector (as `_d_ghost_leaf_cell` does) would skip that copy.

**Affects:** V1: O2's target metric is `rep_exact_*:maintain:maint_p2p_setup` (baseline 119.34 / 29.84 ms at `rep_exact_np01` / `np04`), of which `p2p_setup_nbr_lists` was 116.93 / 26.93 ms; the remaining hash is `setup`'s one pass over the cells. `commplan_p2p_lists` now sorts indices by key in place of keys (same scope, should not grow materially); `commplan_finalize_p2p` is not O2's target. If V1 reverts `[O2]`, keep the `tests/tstP2P.hpp:449` fix (else the P2P stem stops compiling) and restore the `Known_issues.md` entry otherwise.

## T3 review

**Verdict:** Passed
**Reviewed:** `a918351^..a918351` (code); `8260cf7` is `[docs]` only (`tasks/`, `Known_issues.md`, `scripts/tuolumne/run_mo2_t3_failure.flux`).
**Evidence:** implementing session's jobs, output read; nothing rebuilt or resubmitted. `git diff a918351..HEAD -- src tests examples CMakeLists.txt cmake` is empty, and the md5 of all five test binaries in `build-tuolumne/tests/` equals the gate's provenance block. Gate `f3qxmeF6GVG3` (`scripts/tuolumne/run_ctest_maintain_opt2.flux o2 'CommunicationPlan|P2P|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxmeF6GVG3.log`): flux `COMPLETED` rc 0, queue wait 1.0 min (submit 14:38:51, start 14:39:49), run time 3.4 min; HEAD `a9183519dfc7a3e17ab5ca15faf97a1bb1148c83`, empty `git status --porcelain -- src tests examples`; SERIAL np 1–6 18/18 passed, HIP np 1–4 of `P2P|LaplaceSolve` 8/8 passed, `rc_serial=0 rc_hip=0`. In `ctest-mo2-o2-serial.nojob.LastTest.log`, `CommunicationPlan.p2pCsrMatchesNeighborLists` and `P2P.indexedPlanMatchesHashPlan` are `OK` 21 times each and `LaplaceSolve.bitForBitArtifacts` 3 times; in the HIP log `indexedPlanMatchesHashPlan` is `OK` 10 times; neither log has a `FAILED` line. Failure direction: step 6 job `f3qxpQYpeNHM` (`scripts/tuolumne/run_mo2_t3_failure.flux`, log `build-tuolumne/canopy-mo2-t3-failure.f3qxpQYpeNHM.log`), flux `FAILED` rc 1, queue wait 1.4 min, run time 42 s; its provenance shows HEAD `a918351` plus exactly the uncommitted `n < last - 1` edit in the CSR branch of `build_neighbor_lists_device`, and its only failures are `tstP2P.hpp:916` (per-particle field mismatch) and `tstP2P.hpp:925` (`mismatches` 973 and 1022) in `P2P.indexedPlanMatchesHashPlan` on both ranks at np 2.

Diff: every touched file is in Fill in; the `tstP2P.hpp:449` constructor fix is in a Fill-in file and recorded in `## T3` with its reason. The CSR members, `p2p_neighbor_csr()` (throws `std::logic_error` unless the last build was indexed, tested by `EXPECT_THROW` on a hash-driven plan) and `has_p2p_neighbor_csr()` match Approach O2; the flag is the existing `_m2l_emits_valid`, cleared at the start of every `build()` and set only by an indexed one. `finalize_p2p_plan_indexed` sorts each group by `cells[s].key` in place and fills `neighbor_lists` from it inside the unchanged `commplan_p2p_lists` scope (`git diff 0abe343 -- src/Canopy_Profiling.hpp` empty). The CSR branch of `build_neighbor_lists_device` classifies sources ghost-first, as the map walk does, excludes self, and does no hash lookup; the map walk is unchanged in the `else` branch. The two step-1 facts are recorded and agree with the kernels (single-writer stores per particle), so the `==` comparison on SERIAL and HIP is justified. Host loops are serial; no new View, kernel, MPI call, `KOKKOS_ENABLE_*` or `MPI_COMM_WORLD` in `src` (convention greps over the commit empty); no history wording in added lines. `build_neighbor_lists_device`'s signature change has one caller, `P2P::setup`, updated. Removes: on an indexed plan neither `key_to_idx` nor `_ghost_leaf_key_to_idx` is looked up in `build_neighbor_lists_device`; `key_to_idx` stays because `build_exchange_plan` and the ghost resolution use it. `review_checks.py` gave five K4 candidates, all test-fixture `deep_copy`/mirror calls in `tstP2P.hpp:845-884`, dismissed; `make-t3.log` has only the two HIP `-Wpass-failed` notes. No prompt file `tasks/maintain-opt2_T3.md` remains.

1. [follow-up] `src/Canopy_P2P.hpp:677-680` — `build_exchange_plan` still fills `_ghost_leaf_key_to_idx` on every setup, but after O2 only the hash-driven branch (`:796`) reads it. On an indexed plan it is unused work (one hash insert per ghost leaf, small next to the removed per-pair lookups). Not dead code (the hash path reads it); an optimization for V1 to list beside the `key_to_idx` note in `## T3`.

**Affects:** none

## V1

**Commits:** the `[V1]` commit that adds this section (`README.md`, `Optimizations.md`, `tasks/handover_maintain-opt2.md`, the design doc, this log). No revert commits.
**Jobs:** suite `f3qy3VEYuYVV`, `scripts/tuolumne/opt_profile/run_opt_profile.flux /p/lustre5/stewartj/Canopy/opt_maintain-opt2/stage_d4b9ae6 /p/lustre5/stewartj/Canopy/opt_maintain-opt2/runs_d4b9ae6`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qy3VEYuYVV.log`: **criterion met**. Flux `COMPLETED` rc 0. It was submitted 15:13:36 and started 15:27:55 (14.3 min queue wait), then ended 15:36:41 (8.8 min run). The log's `commit: d4b9ae6998cb0b749205235fdb802241e73749f2` with empty `uncommitted:` equals `stage_d4b9ae6/COMMIT` (`DIRTY` empty). It ends `### suite status=0` with all twelve launches `done` (the four 16-rank launches `rc=139`, the known issue). `runs_d4b9ae6/JOBID` and `runs_d4b9ae6/summary.csv` were written beside the logs; compare CSV `/p/lustre5/stewartj/Canopy/opt_maintain-opt2/compare_d4b9ae6.csv`.

Build: `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` in `build-tuolumne/` from HEAD `d4b9ae6` (code identical to `a918351`), log `build-tuolumne/make-v1.log`, rc 0. The only warnings are the HIP `-Wpass-failed` occupancy notes. Staged md5: `maintain_replay` `0607b483a4884bd9720a006e80db68a2`, `scaling_breakdown` `247861a66aa891af7b3dbba53c64f649`, `scaling_breakdown_ct` `da9e37d9a05f83fcce0348fdd1118af9`.

`compare` (verbatim, rc 0):

```
$ python3 scripts/tuolumne/opt_profile/opt_profile.py compare $D/baseline/runs $D/runs_d4b9ae6 \
      --csv $D/compare_d4b9ae6.csv \
      --metric 'rep_exact_*:maintain:commplan_finalize_m2l' \
      --metric 'rep_exact_*:maintain:maint_p2p_setup'
KEEP rep_exact_*:maintain:commplan_finalize_m2l: base 4.968469e-01 s  new 5.054215e-04 s  improvement +99.9% (threshold 0%)
KEEP rep_exact_*:maintain:maint_p2p_setup: base 1.491779e-01 s  new 2.249679e-02 s  improvement +84.9% (threshold 0%)
```

Verdicts:
- **O1 KEEP.** `commplan_finalize_m2l` 496.8 → 0.51 ms (+99.9 %). Both are far outside ±10 % (R1), so no second run was needed.
- **O2 KEEP.** `maint_p2p_setup` 149.2 → 22.5 ms (+84.9 %).
- **O3 NOT TAKEN** (T1), so it has no metric.

Step 4: no `drv_call_wall` row of any config and state is at or below −5 %. The lowest rows are `lap_np04` `warmB` −3.6 %, `ct_np01` `warmA` −1.7 %, `rep_adm_np0{1,4}` `solve` −1.8 / −1.9 % and `lap_np04` `warmA` −1.5 %. All are solve states that run neither the plan build nor `P2P::setup`, within noise. Every `maintain` and `setup` row improved by 40–65 %.

Per-key, `rep_exact_np01` / `np04` `maintain` (`median_max_s`, ms, base → new):

| Key | np01 | np04 |
|---|---|---|
| `drv_call_wall` | 733.7 → 309.3 | 284.4 → 133.7 |
| `comm_plan_build` | 558.5 → 242.1 | 197.6 → 71.2 |
| `commplan_finalize_m2l` | 356.2 → 0.005 | 140.6 → 0.50 |
| `commplan_m2l_group` / `_sort` | 124.8 / 231.5 → ≈ 0 / ≈ 0 | 23.2 / 118.2 → ≈ 0 / ≈ 0 |
| `commplan_finalize_p2p` | 100.7 → 147.3 | 23.1 → 37.0 |
| `commplan_p2p_lists` | 100.7 → 147.3 | 21.9 → 36.3 |
| `commplan_dtt_traversal` | 98.1 → 91.7 | 32.1 → 30.2 |
| `maint_sweep_setup` | 130.5 → 25.8 | 39.7 → 16.4 |
| `maint_p2p_setup` | 119.3 → 15.2 | 29.8 → 7.3 |
| `p2p_setup_nbr_lists` | 116.9 → 12.7 | 26.9 → 4.1 |
| `maint_up_setup` / `maint_dn_setup` | 7.9 / 3.1 → 7.5 / 2.9 | 7.2 / 3.6 → 6.7 / 3.1 |
| `maint_compare_build` | 24.1 → 23.4 | 17.4 → 15.6 |
| `repartition` | 14.0 → 12.5 | 25.7 → 27.5 |

**`commplan_finalize_p2p` regressed** by 46.3 % / 60.2 % (+46.6 / +13.9 ms), all of it in `commplan_p2p_lists`. That is code O2 changed: `finalize_p2p_plan_indexed` sorts each group's source indices by `cells[s].key`, a gather per comparison, where the baseline sorted the keys directly. It is not O2's target metric, and the acceptance rule's guard is on `drv_call_wall`, which improved. O2's net effect on the maintain call (`commplan_finalize_p2p + maint_p2p_setup`) is 220.0 → 162.5 ms at np01 and 52.9 → 44.3 ms at np04. Recorded in Canopy `Optimizations.md` ("Sort the P2P finalizer's groups on a contiguous key array") and in the README entry's options.

Decisions:
- Revert units were O1 = `6dd04c3` and O2 = `a918351`. Nothing was reverted, so the `tstP2P.hpp:449` contingency and gate `v` did not arise.
- README "Rebuild the communication plan incrementally, or into flat arrays" stays, because it covers more than O1. Its figures and M2L-finalizer description are replaced with this run's numbers and O1's measured sentence. It keeps the traversal, the P2P finalizer (now with its indirect sort) and its map as candidates, and adds the reason an incremental plan is not pursued (repartition on every `Rebalance`). That reason was in the design but not in the README. The opt-exact-maintain O2 sentence stays.
- `Optimizations.md`: "Drop the host sum of list sizes in stage 1" is deleted (O1 kept). A new `## Maintenance round 2` section records the P2P finalizer's indirect sort (this V1), the cell-key hash `P2P::setup` keeps for `build_exchange_plan` together with the `_ghost_leaf_key_to_idx` fill only the hash path reads (`## T3`, `## T3 review`), and the element-by-element host copy of the five neighbour-list uploads (`## T3`).
- Hand-over: every taken optimization is kept, so the Beatnik `Optimizations.md` edit is "delete the entry". The progress-log text carries R5's note.

Beatnik repository: before the task `git log -1` was `22d1e93948259c25c41326d298a38bad1ccb12c7` (porcelain md5 `36afce43…`, 10 lines). After it, `3303afa95e688d73a3c889aa3fd236da5e42819e` (porcelain md5 `fa46ee65…`). The change is two commits by a concurrent Beatnik session (ff-evaluate-overheads T3a): `b70cfa6` at 15:08 and `3303afa` at 15:33. Its porcelain differences are that session's untracked files. This session only read Beatnik files and wrote nothing there. Neither commit touches the O11 `Optimizations.md` entry, and `p2pPairCountLocal` still reads `p2p_plan().neighbor_lists` (`Beatnik_FarFieldInterface.hpp:1503`), so the hand-over stays valid.

**Affects:** Sweep: O1 and O2 kept with no reverts; the sweep reviews `0abe343`, `6dd04c3`, `a918351` and this `[V1]` commit. The `commplan_finalize_p2p` regression is recorded, not fixed.

## V1 review

**Verdict:** Passed
**Reviewed:** `1e12bc4^..1e12bc4` (the `[V1]` commit: `README.md`, `Optimizations.md`, `tasks/`). No code changed: `git diff a918351..HEAD -- src tests examples CMakeLists.txt cmake` is empty, and no revert commit exists in `origin/develop..HEAD`. The review was made in the session that implemented V1, so it is not independent of the implementation. Every check below was re-run from the files and the scheduler, not from the log's prose.
**Evidence:** the implementing session's suite job `f3qy3VEYuYVV` was read, and nothing was rebuilt or resubmitted. Script `scripts/tuolumne/opt_profile/run_opt_profile.flux`, job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qy3VEYuYVV.log`. Flux reports `COMPLETED` rc 0, a 14.3 min queue wait (submit 15:13:36, start 15:27:55) and an 8.7 min run time. Provenance: the log's `commit:` line `d4b9ae6998cb0b749205235fdb802241e73749f2` with empty `uncommitted:` equals `stage_d4b9ae6/COMMIT` (`DIRTY` empty). `d4b9ae6` has the same code as `a918351`, the last code commit. The log's binary md5s equal the staged binaries' md5s. Completion: twelve `done` lines, ending `### suite status=0`. A fresh `opt_profile.py compare` of `$D/baseline/runs` against `$D/runs_d4b9ae6`, with exactly the two taken metrics, reproduces the logged output: `commplan_finalize_m2l` +99.9 % KEEP, `maint_p2p_setup` +84.9 % KEEP. Both are outside ±10 %, so no second run was needed. `compare_d4b9ae6.csv` has no `drv_call_wall` row at or below −5 %, which is the regression direction. The README, `Optimizations.md` and hand-over figures match `compare_d4b9ae6.csv`. Agreement with the verdicts: `git log` shows no revert. The README entry carries the O1 sentence (metric, base and new ms, +99.9 %, both job IDs) and keeps the other candidates. `Optimizations.md` no longer has "Drop the host sum of list sizes in stage 1". `grep -n 'canopy_profiling O11' tasks/handover_maintain-opt2.md` finds the entry, and its edit is "delete", matching all-kept. The README's cited readers exist: `M2LListStorage` at `src/Canopy_CommunicationPlan.hpp:162`, and `maintain_replay.cpp:690` reads `neighbor_lists`. No history wording or Doxygen math in the added doc lines. `review_checks.py` found no candidates. No `tasks/maintain-opt2_*.md` prompt file remains.

1. [nit] `tasks/maintain-opt2-progress-log.md` `## V1` — the `**Commits:**` line names "the `[V1]` commit that adds this section" rather than its SHA, which is `1e12bc4`. That is the same form as `## T3`; recorded here, no change.
2. [follow-up] Conventions row "Nothing is written in the Beatnik repository": its literal check (same `git status --porcelain` and HEAD before and after) does not hold. Beatnik moved from `22d1e93` to `3303afa` through two commits of a concurrent ff-evaluate-overheads session (`b70cfa6`, `3303afa`), as `## V1` records. Neither commit touches the O11 entry or the `neighbor_lists` reader the hand-over relies on (`Beatnik_FarFieldInterface.hpp:1503`). Not charged to V1. The check needs a "by this session" reading whenever Beatnik is worked on in parallel.
3. [follow-up] `commplan_finalize_p2p` rose by 46 % / 60 % in code O2 changed. It is recorded in `## V1` and in `Optimizations.md` ("Sort the P2P finalizer's groups on a contiguous key array"). It is not O2's metric, and `drv_call_wall` improved, so the acceptance rule keeps O2.
4. [follow-up] `tasks/maintain-opt2.md` "Current state" still describes the pre-design code ("Nothing of this design exists"). Updating it belongs to the Sweep.

**Affects:** Sweep: every task is DONE or NOT TAKEN and reviewed. The sweep updates "Current state" (finding 4) and reviews `2d3cebe^..1e12bc4`.

## Sweep

**Verdict:** Passed
**Reviewed:** `2d3cebe^..1e12bc4`. Code is in `0abe343` `[T1-timers]`, `6dd04c3` `[O1]` and `a918351` `[O2]`; the rest of the range is `[docs]`, `[V1]` and review commits. The sweep was made in the session that implemented and reviewed V1.
**Evidence:** existing gate output, read; nothing was rebuilt or resubmitted (the user chose this over a fresh five-stem gate on HEAD).
- Gate `f3qxmeF6GVG3` (`scripts/tuolumne/run_ctest_maintain_opt2.flux o2 'CommunicationPlan|P2P|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxmeF6GVG3.log`) ran HEAD `a918351`, the last code commit, with a clean porcelain. It passed SERIAL 18/18 and HIP 8/8 (`rc_serial=0 rc_hip=0`), with a 1.0 min queue wait and a 3.4 min run. Those five binaries in `build-tuolumne/tests/` still have the md5s it recorded (`167bdd78…`, `3bb6b1e1…`, `c2c92885…`, `0e79c069…`, `c47d0fd3…`).
- Gate `f3qxKKuphx1M` (`… o1 'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve' both`, log `build-tuolumne/canopy-ctest-mo2.f3qxKKuphx1M.log`) ran HEAD `6dd04c3` with a clean porcelain. It passed SERIAL 24/24 and HIP 8/8, with a 15.5 min queue wait and a 4.9 min run.
- **Gap, accepted by the user:** `DownwardSweep` (SERIAL and HIP) and `FarFieldContract` (SERIAL) were last run on `6dd04c3`, not on `a918351`. `a918351` changes `src/Canopy_CommunicationPlan.hpp` (the P2P finalizer and the new CSR members) and `src/Canopy_P2P.hpp`. Neither stem reads the P2P plan or calls `P2P`. The M2L path both stems exercise is untouched by `a918351`, and `CommunicationPlan` (including `emissionsOnlyKeepsTransfers` and the indexed-versus-hash equality tests) passed on `a918351`. The tier is verified on the last code commit for three of five stems, and on the commit before it for the other two.
- The profiling suite `f3qy3VEYuYVV` ran `d4b9ae6` (code equal to `a918351`) to completion (`## V1`, `## V1 review`).

Mechanical pass: `review_checks.py --range 2d3cebe^..1e12bc4 --old-names interaction_lists` gave five K4 candidates, the test-fixture `deep_copy`/mirror calls in `tstP2P.hpp:845-884` dismissed in `## T3 review`, and one S2 candidate, a prose comment at `CommunicationPlan.hpp:281`, dismissed in `## T2 review`. Both were dismissed again. Over `git diff origin/develop...HEAD -- src`, the `KOKKOS_CLASS_LAMBDA|[=]|this->`, `MPI_` and `KOKKOS_ENABLE_|MPI_COMM_WORLD` greps on added lines are empty. The history-wording grep hits only `tasks/` log lines. `git diff 0abe343 -- src/Canopy_Profiling.hpp` is empty. No `tasks/maintain-opt2_*.md` prompt file remains.

Cross-task staleness:
- Every added symbol has a user outside its definition: `M2LListStorage`, `set_m2l_list_storage`, `built_m2l_list_storage`, `m2l_interaction_lists`, `P2PNeighborCSR`, `p2p_neighbor_csr`, `has_p2p_neighbor_csr`, `_m2l_lists`, `_p2p_csr`, the nine timer constants, and the four new tests.
- The one exception is the getter `m2l_list_storage()` (`CommunicationPlan.hpp:248`), the read side of `set_m2l_list_storage`, named as a decision in `## T2`, like `indexed_build()` beside `set_indexed_build`. Nit 1.
- Removes still hold: `git grep '\.interaction_lists' src tests examples` is empty, the unconditional stage-1 size sum is gone, and `Optimizations.md` has no "Drop the host sum" entry. T4 removed nothing (NOT TAKEN).

Consistency:
- Every task used commit prefixes as Ordering states.
- Fail-loudly accessors throw `std::logic_error` uniformly (`m2l_emissions()`, `m2l_interaction_lists()`, `p2p_neighbor_csr()`, the `EmissionsOnly`-without-indexed `build()`), each with a failure-direction test or run.
- Both T2 and T3 followed the timer-key rule.
- Both consumers branch on the indexed plan in slightly different ways (follow-up 2).

The doc: "Current state" still describes the code before the design, and the Known risks are not marked with their outcomes. Both are corrected through `design-doc-writer` together with the status COMPLETE.

1. [nit] `src/Canopy_CommunicationPlan.hpp:248` — `m2l_list_storage()` has no caller in `src`, `tests` or `examples`. It is a symmetric getter recorded in `## T2`, so it is accepted.
2. [follow-up] `src/Canopy_DownwardSweep.hpp:2068` — stage 1 chooses its branch from `indexed_build()`, the setting for the next build. `P2P::setup` instead branches on `has_p2p_neighbor_csr()`, what the last build holds (`## T3`). If the setting changes between a build and a sweep setup, stage 1 throws from `m2l_emissions()` or `m2l_interaction_lists()` rather than using what the plan holds. That fails loudly, and the choice predates this design (`origin/develop` `DownwardSweep.hpp:2081`). Branching on what the plan holds, as P2P does, would make the two consistent. Not charged to any task.
3. [follow-up] `commplan_finalize_p2p` rose by 46 % / 60 % from O2's indirect key sort. It is recorded in `Optimizations.md` and in `## V1`.
4. [follow-up] Beatnik's `p2pPairCountLocal` rebuilds a pair index from the key-hashed `neighbor_lists`. Once Beatnik reads `p2p_neighbor_csr()`, Canopy could drop that map (README "Rebuild the communication plan incrementally, or into flat arrays"). That is Beatnik-side work for its canopy_profiling tasks.

**Affects:** none. The design is COMPLETE.
