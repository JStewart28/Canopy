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
