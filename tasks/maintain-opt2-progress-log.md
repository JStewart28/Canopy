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
