# Multi-node and cold-start scaling — progress log

Session record for multinode-comm-scaling. Companion to
`multinode-comm-scaling.md`, which holds the design, the task sequence and the
risks; this file holds what actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `multinode-comm-scaling.md`
can cite it by ID. No dates: the order of the sections is the chronology. If a
session covers more than one task, name them all; if it belongs to no task,
name the topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. Name the build directory and
staged directory the binaries came from, too: a review reuses them and does not
recompile when `git diff <last implementing commit>..HEAD -- src tests examples
cmake CMakeLists.txt` is empty.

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

**Commits:** `627f09f` ([T1]: instrument, drivers, scripts, READMEs); the
`[docs]` commit that follows it (design doc and this section).
**Jobs:** `fGEdcbYyu` (inside allocation `f3qw8qZYMJgw`),
`scripts/tuolumne/mncs_t1_smoke.flux`, job log
`/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/mncs-t1-smoke.fGEdcbYyu.log`,
launch logs and `summary.csv` in `$D/smoke_T1/`. It showed both directions:
all six `*_wait` keys with `-W`/`--comm-wait-split`, none without. Binaries
from `build-tuolumne/` (configured by `run_cmake_tuolumne.sh`; build log
`build-tuolumne/build_T1.log`), staged into `$D/stage_T1`
(`COMMIT` = `627f09f`, `DIRTY` empty; md5 `scaling_breakdown_ct`
`39a4b5c6…`, `maintain_replay` `c096db46…`). T2 runs this stage, and it is
never rebuilt.

**Build.** One `make -j 32 scaling_breakdown_ct maintain_replay`, 3 min 41 s.
`grep -ci warning` on the log gives 0, and it links only those two targets.

**Decisions (settled before this session):**
- `figures/CLAUDE.md` is not edited: the automated loop forbids agents from
  editing any `CLAUDE.md`. It is the one part of **Fill in** not done, and it
  is not part of the exit criterion. Text for the user to apply, in the
  "States per rep" list at `figures/CLAUDE.md:31-36`, after the `warmB` bullet:
  ```
  - `resetup` (with `-S`): a second `setup()` on the same `Solver`, right
    after `warmA`.
  - `recold` (with `-S`): the solve after `resetup`.
  ```
  and in the following line, `Also recorded: ...`, nothing changes. `-S`
  produces `resetup` and `recold`. Without it neither state appears.
- `comm_wait` goes outside each existing scope, immediately before it. At a
  function-entry site it is the function's first statement, before the
  `CANOPY_SCOPED_TIMER`.
- At the M2L shared-locals Allreduce, `comm_wait` sits after the `nshared ==
  0` early return, which depends only on replicated data.
- **User decision (path access):** this session may write under
  `/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling` (`D`). The guard
  first refused `mkdir -p $D/logs`. With the access granted, a command
  spelling the path out in full passed: the guard matches the literal
  `$D/...` text, not the expanded path. Later sessions should write the
  absolute path in commands that write under `D`.

**Implementation choices:**
- The six key constants, `set_comm_wait_split`, `comm_wait_split_enabled` and
  `comm_wait` are in `src/Canopy_Profiling.hpp:73-115`, outside `#ifdef
  CANOPY_ENABLE_PROFILING`, not beside their parent keys. The prompt requires
  them to exist without profiling, and the parents are inside the `#ifdef`.
  The call sites are plain function calls, not macros, so a build without
  profiling compiles them to empty inline calls. `comm_wait` is declared
  `inline` there and defined after `accumulate()` (`:284`). `<mpi.h>` is now
  included unconditionally at the top of the header for `MPI_Comm`.
- `scaling_breakdown -S` runs `setup( particles, solver.num_local_particles() )`
  after `warmA` in every rep, then `recold`, then the steps. Both drivers'
  config lines gain `comm_wait_split=` (and the scaling driver
  `resetup=`).
- `opt_profile.py`: `parse_scaling` renames reps with id ≤ 0 to
  `<state>_w0` instead of dropping them. Measured reps keep the plain names,
  so all existing rows are unchanged. `parse_replay` adds `first_solve` from
  the `CANOPY_TIMER` lines at `state=solve level=<first>` (`first` from
  `REPLAY_CONFIG`), with `n` = 1. Check: the old and new parsers on
  `opt_baseline/runs` give 1374 and 2726 rows. Every old row is present
  unchanged, and the additions are only `*_w0` and `first_solve`.
- `run_scale_profile.flux` passes `HIP_ENABLE_DEFERRED_LOADING=0` to the
  `_hl` launch as `env VAR=0 <exe>` inside `launch`'s `flux run`. The job's
  own log goes to `$D/logs/`.

**Env-variant documentation check (step 2):**
- `MPICH_OFI_STARTUP_CONNECT`: **dropped** (`ct_np64_sc`,
  `rep_exact_np64_sc`). The MPICH in use is 9.0.1 (`MPICH_DIR`,
  `/opt/cray/pe/mpich/default`). Its `ofi/man/man3/intro_mpi.3` has no
  `STARTUP_CONNECT` entry. The variable is documented through 8.1.32, with
  "This option is not beneficial on a Slingshot-11 system", and absent from
  8.1.33, 9.0.0, 9.0.1 and 9.1.0. `strings libmpi_cray.so` (9.0.1) still
  shows `MPIR_CVAR_OFI_STARTUP_CONNECT`, so the library reads it, but the
  design's rule is "documented", so it is dropped. The H2 row of the
  hypothesis table now says H2 is read from the np 16→64 growth alone.
- `HIP_ENABLE_DEFERRED_LOADING`: **kept** (`rep_exact_np64_hl`). It is
  documented under the loaded ROCm 6.4.2 in
  `/opt/rocm-6.4.2/share/info/rocgdb/gdb.info` (and `share/html/rocgdb/AMD-GPU.html`):
  "can be used to disable deferred code object loading by the HIP runtime",
  `export HIP_ENABLE_DEFERRED_LOADING=0`. `libamdhip64.so` reads it.

**Reachability of each `comm_wait` site** (every rank of `_comm` arrives on
every call). The cell list is identical on every rank
(`src/Canopy_TreeBuilder.hpp:315`), so `_max_depth`, `_key_to_cell_idx` and the
shared-cell lists built from `m2m_plan().shared_cells` are replicated.
- `m2m_allreduce_wait` (`src/Canopy_UpwardSweep.hpp:647`): inside `if (
  !shared_cell_indices.empty() )`, immediately before the block's
  `MPI_Allreduce` on the same `_comm`, with no branch in between. The
  condition is computed from replicated data (shared cells filtered by the
  replicated key map and depth), and the existing Allreduce already needs
  every rank to enter the block.
- `m2l_comm_wait` (`src/Canopy_DownwardSweep.hpp:3788`): first statement of
  `exchange_multipoles_for_m2l`, which `execute` calls unconditionally
  (`:4446`). `execute` is collective, since it ends with the
  `CANOPY_PRINT_*` reductions.
- `m2l_allreduce_wait` (`src/Canopy_DownwardSweep.hpp:4201`): after the only
  early return, `nshared == 0` on `_shared_snapshot_indices`, which
  `snapshot_shared_locals_at_depth` builds from replicated data. It is
  directly before the existing `MPI_Allreduce`. Called for every `d` in `0 ..
  _max_depth` (replicated).
- `l2l_comm_wait` (`src/Canopy_DownwardSweep.hpp:4236`): first statement of
  `exchange_locals_after_l2l_at_depth`, called under `if ( d < _max_depth )`.
  `_max_depth` is replicated.
- `p2p_ghost_comm_wait` (`src/Canopy_P2P.hpp:791`): first statement of
  `gather_ghost_particles`, which `P2P::execute` calls unconditionally
  (`:1138`).
- `repartition_wait` (`src/Canopy_Solver.hpp:1049`, `:1065`): both inside
  `_finish_topology_change`, unbranched, each directly before a
  `TIMER_REPARTITION` scope that runs collectives (ParMETIS, ownership
  refresh). Every caller (`:532`, `:578`, `:721`, `:923`) branches on
  replicated or all-reduced values: key changes on the replicated cell list,
  `occupied_leaves_outside_live` ("reads replicated data only"), and the
  `auto_maintain` reasons, which are all-reduced (`:631-634`).
The smoke at np 4 reached every done marker with the split on, so no site
deadlocked there.

**Smoke numbers** (np 4, one node; `summary.csv`, median_max_s):
- `rep_exact_np04_wt` `first_solve`: `m2l_allreduce_wait` 0.421 s,
  `l2l_comm_wait` 0.403 s, `m2l_comm_wait` 0.026 s, `m2m_allreduce_wait`
  0.001 s, `p2p_ghost_comm_wait` 0.0005 s. With the split on, the transfers
  are `m2l_allreduce` 0.0003 s and `l2l_comm` 0.0013 s, against 0.094 s and
  0.101 s unsplit in `rep_exact_np04` `first_solve`. So the cold M2L Allreduce
  and L2L excess at np 4 is wait (skew), not transfer. `m2m_allreduce` stays
  0.254 s with only 0.001 s of wait: the first M2M Allreduce's cost is in the
  call itself (H3, the first GPU-aware MPI call, is the candidate). Its
  unsplit value is 0.191 s.
- `rep_exact_np04_wt` steady `solve`: wait keys 0.0003–0.006 s. `maintain`
  `repartition_wait` 0.001 s against `repartition` 0.026 s.
- `ct_np04_wt` `cold_w0`: `m2l_allreduce_wait` 0.023 s, `m2m_allreduce_wait`
  0.010 s, and `m2m_allreduce`/`m2l_allreduce` themselves ≈ 0.0001 s.
  `recold`: `m2l_allreduce_wait` 0.011 s. `maintain` (rebalance)
  `repartition_wait` 0.007 s against `repartition` 0.181 s.
- `first_solve` `drv_call_wall` is 2.01 s with the split and 1.30 s
  without. One sample each, so this is the perturbation and noise R2/R6 warn
  of. Never read a `_wt` run's wall.

**Doc corrections made (cosmetic):** the instrument's site table now gives
the post-edit line ranges (`comm_wait` line through the scope's
`CANOPY_SCOPED_TIMER`). "Beside their parents (`:96-157`)" now reads where
the keys actually are (`:73-115`, the parents at `:139-237`). The
`set_reporting` range is now `:44-70`. The "`parse_replay` reads only
`REPLAY_MEDIAN` lines today" sentence is rewritten in the present tense. The
scale-suite table loses the `_sc` row. Current state is updated.

**Affects:** T2: the suite has no `_sc` configs, so step 3's "`_sc` and `_hl`
variants" line reduces to `_hl`, and H2 is judged from the np 16→64 growth of
the cold excess alone. T5: its H2 candidate (`MPICH_OFI_STARTUP_CONNECT=1`)
has no measurement to be taken on, unless the user reinstates the variant.
V2: hand-over row B6 depends on that H2 candidate.

## T1 review

**Verdict:** Passed
**Reviewed:** `627f09f^..627f09f` (the `[docs]` commit `6207157` touches only
`tasks/`). `git diff 627f09f..HEAD -- src tests examples cmake CMakeLists.txt`
is empty, so nothing was recompiled; the review reused `$D/stage_T1` and the
smoke output.
**Evidence:** implementing session's job `fGEdcbYyu`, output read —
`scripts/tuolumne/mncs_t1_smoke.flux`, job log
`$D/logs/mncs-t1-smoke.fGEdcbYyu.log`, launch logs and `summary.csv` in
`$D/smoke_T1/`. Flux: COMPLETED, rc 0, queue wait 0 s (inside the
allocation), run time 1.29 min. Provenance commit `627f09f`, `DIRTY` empty,
binary md5s match the log. All four launches print their done marker and the
job ends `### smoke status=0`. New direction: `ct_np04_wt` and
`rep_exact_np04_wt` print `CANOPY_TIMER` lines for all six `*_wait` keys;
`repartition_wait` is present at every one of the replay's 12 `maintain`
levels (12 `action=Rebalance` lines) and in the `ct` `maintain` records.
Both `ct` launches print 64 `state=resetup` lines and `recold` records.
`summary.csv` has `first_solve` rows for both replay configs and `cold_w0`
rows for both `ct` configs. Failure direction: `ct_np04.log` and
`rep_exact_np04.log` contain zero `key=*_wait` lines. The build log
(`build-tuolumne/build_T1.log`) has no warning; `review_checks.py` over the
range reported no candidates.

Reading: each `comm_wait` site matches the reachability argument in the T1
section (M2M inside the replicated `!shared_cell_indices.empty()` block,
after the pack fence; M2L Allreduce after the replicated `nshared == 0`
return; three function-entry sites; both `_finish_topology_change` sites
unbranched). `comm_wait`'s definition sits inside `#ifdef
CANOPY_ENABLE_PROFILING`, so the no-profiling stubs do not collide with it. No
`MPI_COMM_WORLD`, no class lambda, no history wording in the diff; existing
timer keys and scopes are unchanged. `parse_scaling`'s `rep <= 0` matches the
driver's `rep_id` (warm-ups are numbered `-(warmups-1) … 0`).

1. [follow-up] `tasks/multinode-comm-scaling.md`, T2 step 1 and its exit
   criterion — they still say 15 launches and 15 done markers. With the `_sc`
   configs dropped (T1, settled), `run_scale_profile.flux` runs 13 launches
   (12 in the np loop plus `rep_exact_np64_hl`). T2's prompt should use 13.
2. [follow-up] `figures/CLAUDE.md` — the `resetup`/`recold` states edit from
   **Fill in** is not applied, because the loop may not edit a `CLAUDE.md`
   (settled in the T1 section, which holds the text). The user applies it.

**Affects:** T2: the suite has 13 launches, so step 1's count and the exit
criterion's "15 done markers" read 13.

## T2

**Commits:** `af04a78` ([docs]: marks T2 DONE; design doc, this
section, `Known_issues.md`) and the follow-up that fills in this SHA. T2
changes no code.
**Jobs:** both run `scripts/tuolumne/opt_profile/run_scale_profile.flux` on
the system queue (pbatch, 16 nodes; the loop's 1-node allocation could not
hold them), from the stage `$D/stage_T1`. Job logs are in
`/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/canopy-scale-profile.<jobid>.log`.
Both record provenance commit `627f09f245ca16fea8b94600e9e40a09d9a8c836`
(equal to `$D/stage_T1/COMMIT`), uncommitted empty, and md5s
`maintain_replay` `c096db46…` and `scaling_breakdown_ct` `39a4b5c6…`, both
matching T1.
- `f3qwTC68KD1q` → `$D/runs_T2/` (launch logs, `summary.csv`). 12 of 13
  launches reached their done markers, `rep_exact_np64_hl` failed, and the
  job ends `### suite status=1`. Queue about 80 min, run 325 s. **This
  directory is the metric baseline** that every later `compare` names: all
  12 metric configs are complete in it, and the step 3/4 tables below are
  from it. Keep it where it is.
- `f3qxAuRVT3VH` → `$D/runs_T2_retry/` (launch logs, `summary.csv`). All 13
  done markers, and the job ends `### suite status=0`. This job meets the
  exit criterion. It is the source of the `_hl` numbers and a second sample
  of every other figure. Queue 26 min, run 5.6 min.

**Decisions (settled before this session):** the suite has no `_sc` variant
(T1), so H2 is read from the np 16 → 64 growth of the cold excess with
off-node peers alone. No build: T2 runs `$D/stage_T1` as is. T5 and T6 keep
their IDs; splitting, adding or reordering tasks needs the user.

**User decisions (this session):**
- **Failed `_hl` launch:** resubmit the unchanged suite once, and stop T2 if
  `_hl` failed again. The retry went into `$D/runs_T2_retry` so that
  `$D/runs_T2` stays as it is. It passed.
- **T6:** written as the small-tree serial METIS partition. The committed
  np 2 references of `LaplaceSolve.bitForBitArtifacts` are regenerated as
  part of T6, and the build budget gains the two `LaplaceSolve` targets.

**Session decisions:**
- **The metric baseline stays `$D/runs_T2`,** not the retry. Every metric
  config is complete there. T5/T6/V0 already name it. The retry agrees
  within run-to-run noise on everything a metric reads: steady
  `repartition` at np 64 is 117.7 vs 118.8 ms, `partition_parmetis` 101.9
  vs 102.4, and cold `ilist_s4_op_table_build` 186.4 vs 184.6.
- **T6 shape:** a public setter `set_serial_partition_vertices_per_rank`
  (default 512, 0 disables) lets the new test force either path. Below the
  threshold, rank 0 supplies every vertex, so the existing graph build and
  `MPI_Allgatherv` serve unchanged. T6 also depends on T3, which creates
  the Gate script. At 512, only np 64 of the replay takes the serial path
  (about 360 vertices per rank, against about 720 at np 32).
- **T6 risk R8 added:** METIS has no adaptive mode, so a serial
  repartition may migrate more. The metric `repartition` includes
  migration, so this counts against it.

**Doc corrections (cosmetic):** T2 step 1 and the exit criterion read 13
launches / 13 done markers (12 in the np loop plus `rep_exact_np64_hl`); step
3's last bullet reads "for the `_hl` variant"; step 1's submission goes
through the loop's job wrapper. The Approach "Fixes" T5/T6 entries, the
"Results unchanged" Conventions row, a deviation bullet (T6 regenerates
reference data), V0 step 4's T6 metric and the Build budget's T5/T6 rows
follow the T5/T6 rewrite. The README "Partition cost on small trees" entry is
at `README.md:665-681` (the np 2 references sentence at `:676-677`); NBX's is
at `:538-556`.

**The `_hl` failure in the first run (not reproduced).** In `f3qwTC68KD1q`,
`rep_exact_np64_hl` (`env HIP_ENABLE_DEFERRED_LOADING=0 maintain_replay …`)
exited rc 134 with no done marker. Its log (`$D/runs_T2/rep_exact_np64_hl.log`)
has `REPLAY_CONFIG` and no `CANOPY_TIMER` line: it died in the first `setup`.
Two ranks print `double free or corruption (!prev)` and one `corrupted size
vs. prev_size`. Ranks 52 and 60 then abort in `MPI_Barrier(MPI_COMM_WORLD)`
with `OFI poll failed … PTLTE_NOT_FOUND`, because a peer had died. Flux:
`task rank 9 on host tuolumne1289 exited (Aborted)` at 37.9 s. The identical
launch in `f3qxAuRVT3VH` completed. So the failure is intermittent; it was
seen only with the variable set. It is recorded in `Known_issues.md`.

**Reproduction check (step 2): passes.** `rep_exact_np{16,32,64}`
`first_solve`, ms per evaluation, slowest rank: `p2p_ghost_comm` 34.6 /
449.6 / 223.7 (×6.5 from np 16 to 64, peak at np 32); `l2l_comm` 451.3 /
456.2 / 301.0 (×0.67). The bubble's figures are 6.6 → 157.3 and 15.0 → 120.1.
`p2p_ghost_comm` passes the ≥ 3× rule; `l2l_comm` is already large at np 16
here. Each figure is one sample per process (R2).

**Step 3 table** (ms, `median_max_s`). excess = `rep_exact` `first_solve` −
`solve`; skew = `rep_exact_*_wt` `first_solve` `<key>_wait`; wt xfer = the
`_wt` run's split transfer at `first_solve` (attribution only); process-once
= `ct` `cold_w0` − `cold`; per-Solver = `cold` − `warmA`; per-setup =
`recold` − `warmA`.

| np | key | excess | skew | wt xfer | process-once | per-Solver | per-setup |
|---|---|---|---|---|---|---|---|
| 16 | `m2m_allreduce` | 378.8 | 5.0 | 271.0 | 7.8 | −3.4 | −6.7 |
| 16 | `m2l_comm` | 55.8 | 56.3 | 4.8 | −2.2 | 9.6 | 1.8 |
| 16 | `m2l_allreduce` | 414.7 | 413.0 | 0.9 | 8.1 | −15.0 | −17.4 |
| 16 | `l2l_comm` | 448.2 | 559.3 | 1.7 | 2.5 | −2.1 | −2.1 |
| 16 | `p2p_ghost_comm` | 29.7 | 0.3 | 7.3 | 2.1 | −0.1 | −2.7 |
| 32 | `m2m_allreduce` | 265.1 | 3.4 | 143.7 | 8.2 | 0.6 | 0.2 |
| 32 | `m2l_comm` | 67.6 | 70.8 | 5.2 | −1.1 | 6.3 | 2.3 |
| 32 | `m2l_allreduce` | 410.9 | 110.5 | 1.4 | 11.2 | −5.1 | −3.7 |
| 32 | `l2l_comm` | 453.2 | 241.0 | 1.4 | 8.1 | 0.1 | 1.7 |
| 32 | `p2p_ghost_comm` | 444.5 | 0.3 | 8.0 | 8.8 | 1.5 | 1.6 |
| 64 | `m2m_allreduce` | 212.7 | 7.1 | 216.3 | 15.3 | −0.8 | −2.3 |
| 64 | `m2l_comm` | 14.3 | 64.1 | 6.8 | −0.8 | 6.6 | 1.2 |
| 64 | `m2l_allreduce` | 109.1 | 122.8 | 1.4 | 13.1 | −9.4 | −3.2 |
| 64 | `l2l_comm` | 298.4 | 420.2 | 1.5 | 1.9 | −0.0 | −0.1 |
| 64 | `p2p_ghost_comm` | 214.8 | 0.4 | 10.1 | 1.7 | 1.3 | 0.1 |

`_hl` variant (from `$D/runs_T2_retry`, against that run's
`rep_exact_np64`; one sample each): the cold excess of `m2l_kernel` is
138.8 vs 154.2 ms, `ilist_s4_op_table_build` 148.4 vs 145.7, and
`drv_call_wall` at `first_solve` 1047.6 vs 978.9. The comm keys are within
the cold run-to-run spread (`l2l_comm` 253.9 vs 217.0, `p2p_ghost_comm`
239.3 vs 197.1). The launch walls are 20 s and 20 s
(`### rep_exact_np64_hl done rc=139 20s`, `### rep_exact_np64 done rc=139
20s`). So lazy code-object loading (H4) is at most about 15 ms of the cold M2L
kernel's excess, and turning it off does not lower the total.

Reading (R6: per evaluation, the `_wait` keys sum to 1033.9 / 426.0 /
614.6 ms at np 16 / 32 / 64):
- `m2l_comm`, `m2l_allreduce` and `l2l_comm`: the excess is wait (H1). Once
  peers are synchronized, each cold transfer is at or below its steady
  value. The cold work before those barriers carries the skew: at np 64,
  `ilist_s4_op_table_build` excess 148.8 ms and `m2l_kernel` excess 168.8 ms
  (442.7 and 470.8 ms at np 16 and 32).
- `p2p_ghost_comm`: its own wait is 0.3 ms, but with the earlier barriers
  in place its transfer is 7.3 / 8.0 / 10.1 ms against 4.9 / 5.1 / 9.0 ms
  steady. So the unsplit excess is skew from upstream (R6), and the
  off-node-peer growth H2 would predict is at most about 1–3 ms.
- `m2m_allreduce`: the excess is in the call (wait ≤ 7 ms; split transfer
  271 / 144 / 216 ms). It does not grow with np, so it is not H2. `ct`
  shows no per-Solver or per-setup part. It is a first-call cost (H3 is the
  candidate), as T1's np 4 smoke found.
- `ct` does not reproduce the replay's cold magnitudes. `ct` `cold_w0`
  `drv_call_wall` is 137.5 / 106.4 / 96.2 ms, and its cold S4 is about 15 ms,
  against the replay's `first_solve` walls of 2008.8 / 2223.4 / 1264.9 ms and
  cold S4 of 275.4 / 228.0 / 186.4 ms. The per-Solver and per-setup columns
  are therefore upper bounds from a lighter cold path, and all of them are
  ≤ 9.6 ms.

**Step 4 table** (`rep_exact` `maintain`, ms, n = 12 levels; cells is the
median of the records' `cells=`, identical at every np; marks = `2 × cells ×
np` bytes).

| np | cells | marks (B) | `commplan_dtt_traversal` | `comm_plan_build` | `repartition` | `partition_graph` | `partition_parmetis` | remainder | `repartition_wait` (`_wt`) |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 23,632 | 756,224 | 13.06 | 119.76 | 25.06 | 5.25 | 9.36 | 10.45 | 1.59 |
| 32 | 23,632 | 1,512,448 | 8.16 | 106.04 | 24.34 | 4.90 | 10.27 | 9.17 | 1.44 |
| 64 | 23,632 | 3,024,896 | 5.11 | 99.18 | 117.67 | 4.63 | 101.88 | 11.16 | 2.01 |

From np 32 to 64, `repartition` grows by 93.3 ms, and `partition_parmetis`
carries 91.6 ms of it. The remainder (migration and ownership refresh,
including the `MPI_Alltoall` of counts NBX targets) is flat at 9–11 ms, and
`repartition_wait` is ≤ 2 ms, so the growth is not skew. At np 64 the
partition has about 370 cells per rank.

**T5 (step 5): NOT TAKEN by the step's rule.** 10 % of the np 64 cold solve's
`drv_call_wall` is 126.5 ms. Of the components H2, H5 or H6 can explain, the
largest is per-Solver `m2l_comm` at 9.6 ms (np 16). Per-setup is ≤ 2.3 ms.
The cold-transfer growth an H2 reading allows is ≤ 3 ms for
`p2p_ghost_comm` and nothing for the others. The cold excess is H1 (waits:
skew from cold S4, which T4 targets, and from the cold M2L kernel) plus the
M2M Allreduce's first-call cost.

**Second sample (`$D/runs_T2_retry`).** The retry repeats every reading
above. Reproduction: `p2p_ghost_comm` `first_solve` 27.6 / 443.1 / 206.0 ms
(×7.5). The `_wait` sums are 982.5 / 481.3 / 585.0 ms. Per-Solver is at most
10.3 ms and per-setup at most 5.1 ms. Steady `repartition` is 24.2 / 25.3 /
118.8 ms and `partition_parmetis` 8.7 / 10.6 / 102.4 ms. One figure moves a
lot: the M2M Allreduce's first call, 434.9 / 483.5 / 414.3 ms at
`first_solve` against 380.5 / 267.2 / 215.2 ms in `runs_T2`. That variation
also moves the np 64 cold `drv_call_wall` (1441.8 against 1264.9 ms). A
first-call cost is one sample per process, so this is R2's warning in
practice: no metric should rest on a cold M2M Allreduce figure.

**T6 (step 6):** `partition_parmetis` carries the growth. Of the
candidates, NBX targets the remainder, which does not grow, so NBX is not
taken. The small-tree serial METIS partition targets `partition_parmetis`,
and T6 is written that way (user decision above). Its target metric is
`rep_exact_np64:maintain:repartition` against `$D/runs_T2` (117.67 ms). Its
Gate is `TreePartitioner` and `LaplaceSolve` at SERIAL np 1–6 and HIP np 1–4,
with a pre-regeneration Gate where `bitForBitArtifacts` at np 2 must fail.
Optimization noted for `Optimizations.md` (V2 writes it): the M2M
Allreduce's first call (215–484 ms cold at np 16–64, 1.7–2.5 ms steady) is
the largest single cold cost no task targets.

**Affects:**
- T5: NOT TAKEN, with the numbers in its entry. It has no metric.
- T6: rewritten as the serial METIS partition. Depends on T2 and T3; 4
  targets; metric `rep_exact_np64:maintain:repartition` against
  `$D/runs_T2`; regenerates the np 2 `LaplaceSolve` records.
- V0: step 4's metrics are T3's, T4's and T6's
  (`rep_exact_np64:maintain:repartition`), against `$D/runs_T2`. T5 counts
  as NOT TAKEN for V0's dependency.
- V2: B6 does not apply (no H2 fix). B1's cold half is settled only by T4
  kept plus T2's attribution to H1/H3/H4. B5's NBX bullet takes "not taken"
  with the step 4 numbers. The M2M Allreduce first-call cost goes into
  `Optimizations.md`.

## T2 review

**Verdict:** Passed
**Reviewed:** `af04a78^..aa7e428` (both `[docs]`; they touch only `tasks/`
and `Known_issues.md`). T2 changes no code:
`git diff 627f09f..HEAD -- src tests examples cmake CMakeLists.txt scripts`
is empty, so nothing was recompiled and `review_checks.py` had no code to
scan.
**Evidence:** implementing session's jobs, output read.
- `f3qxAuRVT3VH` (`scripts/tuolumne/opt_profile/run_scale_profile.flux`,
  `$D/logs/canopy-scale-profile.f3qxAuRVT3VH.log`, `$D/runs_T2_retry/`).
  Flux: COMPLETED, rc 0, queue wait 25.9 min, run 5.54 min. Provenance
  commit `627f09f245ca…` equals `$D/stage_T1/COMMIT`, uncommitted empty,
  md5s `c096db46…`/`39a4b5c6…` match T1. All 13 configs print `done`
  markers (rc 139 after the marker, the known exit segfault), and the log
  ends `### suite status=0`. This meets the first exit-criterion bullet.
- `f3qwTC68KD1q` (`$D/runs_T2/`, the metric baseline). Flux: FAILED, rc 1,
  queue wait 79.7 min, run 5.57 min, same provenance. 12 of 13 markers;
  `rep_exact_np64_hl` is `FAILED rc=134 (no done marker)` and the log ends
  `### suite status=1`, as the T2 section records. The suite's failure
  direction works: a launch without its marker fails the job.
- Tables re-derived from `$D/runs_T2/summary.csv` (`median_max_s`): the
  reproduction figures (`p2p_ghost_comm` `first_solve` 34.6 → 223.7 ms;
  `l2l_comm` 451.3 → 301.0), the step 3 excess for all five keys at np 16
  and `m2l_comm` at np 64, the skew of `l2l_comm`/`m2l_allreduce` at np 16
  and 64, the `ct_np16` `m2l_comm` process-once/per-Solver/per-setup
  (−2.2 / 9.6 / 1.8), the step 4 `repartition`, `partition_graph`,
  `partition_parmetis` and `commplan_dtt_traversal` at np 32 and 64, and
  `drv_call_wall` 1264.9 ms at np 64 `first_solve` (T5's threshold). Every
  checked figure matches the log.
- Reproduction check (failure direction): recorded with its numbers;
  `p2p_ghost_comm` grows ×6.5, so the "neither grows 3×" stop did not apply.

Reading: T5 is NOT TAKEN by step 5's rule (largest H2/H5/H6 component
9.6 ms against a 126.5 ms threshold). T6 names `partition_parmetis` as the
np 32 → 64 growth (91.6 of 93.3 ms) and is a fine-grained task with Fill
in, Do, Exit criterion, a failure direction, targets and the metric
`rep_exact_np64:maintain:repartition` against `$D/runs_T2`. Its anchors were
spot-checked against the tree: `partition_cells` at
`src/Canopy_TreePartitioner.hpp:415`, the vertex check at `:494-501`,
`supplier` at `:509-522`, the ParMETIS timer scope from `:611`,
`MPI_Comm_split` at `:616`, `MPI_Allgatherv` at `:677`, the accessors at
`:156-160`, `testRefreshKeepsPartition` at `tests/tstTreePartitioner.hpp:1158`,
the regeneration recipe at `tests/tstLaplaceSolve.hpp:56-66`, "Load
Balancing" at `docs/design.md:13`, and `libmetis.so` on the drivers' link
lines. The T6 → T3 dependency, R8 and the `Known_issues.md` entry are
recorded in the T2 section. No prompt file `tasks/multinode-comm-scaling_T2.md`
remains. No finding.

**Affects:** none

## T3

**Commits:** `f6265ac` ([T3]: send marks over owned cells), `4467377` and
`b4b245e` ([docs]: the Gate script, then its job-ID fix), and the [docs]
commit that marks T3 DONE (this section, the design doc).
**Jobs:** both through `scripts/tuolumne/run_ctest_mncs.flux t3
'^Canopy_Test_CommunicationPlan_MPI_SERIAL_np_[1-6]$' -` on pdebug, 1 node,
about 1 min each.
- `f3qxV9RYQKXd` (at `b4b245e`) is the exit-criterion run. Log
  `/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/canopy-ctest-mncs.f3qxV9RYQKXd.log`,
  `LastTest.log` copied to
  `build-tuolumne/ctest-mncs-t3-serial.f3qxV9RYQKXd.LastTest.log`. Flux
  COMPLETED rc 0; np 1–6 Passed; `rc_serial=0`, `### gate status=0`. The
  three TESTs each have 21 `[ OK ]` lines (one per rank over np 1–6) and no
  `FAILED`. Pass direction, with the `nprocs > 1` non-empty-traffic assertion
  (`tests/tstCommunicationPlan.hpp:699`) exercised at np 2–6.
- `f3qxUS6Byg6b` (at `4467377`) passed identically with the same binary md5,
  but its provenance printed `jobid: nojob` and its copy is
  `build-tuolumne/ctest-mncs-t3-serial.nojob.LastTest.log`: inside a
  `flux batch` instance `FLUX_JOB_ID` is unset. `b4b245e` reads the ID from
  `flux getattr jobid` (as f58), and the rerun above shows it.

Build: `build-tuolumne/`, one `make -j 32
Canopy_Test_CommunicationPlan_MPI_SERIAL`, output in
`build-tuolumne/build_T3.log`, rc 0, `grep -ci warning` = 0. Binary
`build-tuolumne/tests/Canopy_Test_CommunicationPlan_MPI_SERIAL` md5
`ecaeb3d2ee5059f3b0be37dcc2daff7a`. Keep these outputs: the review reuses them.
`.clang-tidy` and `compile_commands.json` do not exist, so clang-tidy was not
run.

**Decisions (settled before this session):**
- The Gate takes `<tag> '<serial regex>' '<hip regex or ->' ['<extra command>']`,
  full anchored regexes; `-` skips HIP.
- `_owned_slot` is a `std::vector<int>`, `_n_owned` an `int`, both filled in
  `build_index_tables`'s `_cell_owner` loop.
- The `std::logic_error` for a −1 slot is checked at both send-mark sites.

**Decisions (this session):**
- `_owned_slot` numbers owned cells in cell-list order (`_n_owned++` as the
  loop meets them). The marks are indexed `slot * _nprocs + rank`, sized
  `_n_owned * _nprocs` as `std::size_t`.
- The Gate's part order is SERIAL ctest, then the extra command, then HIP.
  The extra command runs whatever the SERIAL rc, so a regeneration (T6
  step 7) is not skipped by an expected SERIAL failure; it runs before the HIP
  exports, i.e. in the SERIAL environment, with the script's
  `OMP_NUM_THREADS=8` (a command may override it, as T4's does).
- The provenance lists binaries from `ctest -N -R <regex>` inside the job,
  stripping `_np_<n>`, so a non-MPI stem (T4's
  `Canopy_Test_CartesianTaylor_SERIAL`) is found too.
- The script is committed without the executable bit (the loop's guard
  refused `chmod +x`). `flux batch` and the wrapper do not need it.
- Cosmetic doc fixes: Approach's emitter ranges and the Conventions/Approach
  precedent `:1083-1087` → `:1088-1092` (shifted by 5 lines of new members and
  comment). The Problem section's `:369-378`/`:1401-1405` describe the
  pre-T3 state and were left.

**Gate interface (for T4, T6, V0):** `flux batch
scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->'
['<extra command>']`, or the loop wrapper with the same arguments after `--`.
It echoes `rc_serial`, then `rc_extra` if an extra command was given, then
`rc_hip` unless the HIP regex is `-`, and ends `### gate status=<0|1>`; the
job exits 1 if any echoed rc is non-zero. `LastTest.log` copies are
`build-tuolumne/ctest-mncs-<tag>-{serial,hip}.<jobid>.LastTest.log`; the job
log is `$D/logs/canopy-ctest-mncs.<jobid>.log`. Walltime 20 min: a
multi-stem SERIAL+HIP run (T6, V0) may need more; raise `--time-limit` in the
script if so. This matches the design's Shared definitions; the only
additions are the `### gate status=` line and the part order above.

**Mark sizes at T2's scale.** T2's step 4 table gives `2 × cells × np` =
756,224 / 1,512,448 / 3,024,896 B at np 16 / 32 / 64 (cells = 23,632). Now
the two send marks are `2 × n_owned × np` B. `n_owned` was not recorded per
rank; with about 23.1k non-shared cells split over np ranks (T2/T6 reference)
it is about 23.1k / np on average, so `2 × n_owned × np` ≈ 46 kB at every np
(more on a rank above the average). The two `O(cells)` receive/ghost marks
add `2 × 23,632` B unchanged.

**Optimizations:** none noticed beyond what T2 recorded.

**Affects:**
- T4, T6, V0: the Gate exists with the interface above; the extra command
  runs regardless of the SERIAL rc and before the HIP pass. A run that needs
  more than 20 min must raise the script's `--time-limit`.
- V0: T3's metric (`commplan_dtt_traversal`) compares a build with these
  marks against `$D/runs_T2`.

## T3 review

**Verdict:** Passed
**Reviewed:** `f6265ac^..b4b245e` (`f6265ac` is the code; `4467377` and
`b4b245e` add the Gate script; `80950a3` touches only `tasks/`).
`git diff b4b245e..HEAD -- src tests examples cmake CMakeLists.txt` is empty,
so nothing was recompiled; the review reused `build-tuolumne/` and the Gate
output.
**Evidence:** implementing session's job `f3qxV9RYQKXd`, output read —
`scripts/tuolumne/run_ctest_mncs.flux t3
'^Canopy_Test_CommunicationPlan_MPI_SERIAL_np_[1-6]$' -`, job log
`$D/logs/canopy-ctest-mncs.f3qxV9RYQKXd.log`, `LastTest.log` copy
`build-tuolumne/ctest-mncs-t3-serial.f3qxV9RYQKXd.LastTest.log`. Flux:
COMPLETED, rc 0, queue wait 2 s, run 1.11 min. Provenance: HEAD `b4b245e`
(after `f6265ac` only the Gate script and `tasks/` change), `git status` of
`src tests` empty, binary md5 `ecaeb3d2…`, which is the binary in
`build-tuolumne/tests/` now, built after `f6265ac` was committed. np 1–6 all
Passed, `rc_serial=0`, `### gate status=0`. `testIndexedMatchesLegacyDeep`,
`testIndexedMatchesLegacyBasic` and `liveSetIndexedMatchesLegacy` each have
21 `[ OK ]` lines and no `FAILED`. Failure direction: the `nprocs > 1`
block of `testIndexedMatchesLegacy` (`tests/tstCommunicationPlan.hpp:699`)
asserts non-empty cross-rank traffic, and it ran at np 2–6, so the
comparison of send lists was not vacuous. `build-tuolumne/build_T3.log`
builds only `Canopy_Test_CommunicationPlan_MPI_SERIAL` and has no warning.
`review_checks.py` over the range reported no candidates (no
`compile_commands.json`, so clang-tidy was skipped).

Reading: `_owned_slot` is filled with `_cell_owner` in `build_index_tables`,
which `build()` calls before `build_all_interaction_lists_indexed` whenever
the indexed build is on, so the slot table always matches the cells the
emitters see. The M2L send mark is reached only under `os == _rank` and the
P2P send mark only for `t_owned` (`oa`/`ob == _rank`), so the −1-slot
`std::logic_error` guards are unreachable unless an ownership test changes,
as the task intends. Both marks are assigned `_n_owned * _nprocs` as
`std::size_t`; no index over the full cell count remains (`git grep` of the
old `s )`/`t ) * _nprocs` indexing and of "cells x nprocs" in `src`,
`README.md`, `docs` is empty). The emission order is unchanged, so every
plan list is too. The diff touches only `Fill in` files; no `MPI_COMM_WORLD`,
no new timer key, no history wording. No prompt file
`tasks/multinode-comm-scaling_T3.md` remains. No finding.

**Affects:** none

## T4

**Status:** DONE; the exit-criterion run and its record are in
`## T4 (exit criterion)` below.

**Commits:** `6bb48e7` ([T4]: parallel build and the bitwise test); the
[docs] commit of this note, `Known_issues.md` and `scripts/tuolumne/t4_diag.sh`.
**Build:** `build-tuolumne/`, one `make -j 32 Canopy_Test_CartesianTaylor_SERIAL`
after `6bb48e7`, output `build-tuolumne/build_T4.log`, rc 0, `grep -ci
warning` = 0. Binary md5 `1e827640c12d61c364c939cad5c95abc`.
**Jobs** (all `scripts/tuolumne/run_ctest_mncs.flux`, SERIAL regex
`'^Canopy_Test_CartesianTaylor_SERIAL$'`, HIP `-`, pdebug, HEAD `6bb48e7`,
`git status` of `src tests` clean, md5 as above; logs
`/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/canopy-ctest-mncs.<jobid>.log`):
- `f3qxfLTk3tNK` (`t4`, the exit-criterion command): `rc_serial=0` (ctest
  Passed; `LastTest.log` copy
  `build-tuolumne/ctest-mncs-t4-serial.f3qxfLTk3tNK.LastTest.log` has
  `m2l_operators_parallel_bitwise` OK at concurrency 1, 0 differing entries,
  13 tests PASSED), `rc_extra=139` (segfault), `### gate status=1`.
- `f3qxgnfeyxjq` (`t4diag`): the new test passes at 1 and 2 threads
  (concurrency printed 1 and 2, 0 differing). At 8 threads it segfaults, and
  so do `m2l_fused_vs_fallback` and `index_map_bijection`, with no output.
  Under `gdb -batch -ex run` at 8 threads it passed: "host concurrency 8, 0
  differing entries", PASSED.
- `f3qxhTGTBR7u`, `f3qxiGfRVj6P`, `f3qxjrxZWVbu` (`t4diag2..4`): the crash is
  start-up, intermittent at 8 threads (60–100 % of runs), absent at 1–2
  threads, and not avoided by any OpenMP/HSA setting tried. Details in
  `Known_issues.md`.

**Decisions (settled before this session):** the softening guard stays before
the loop; the two per-key guards (`max_d` range, `unit_w[max_d] > 0`) move to
one serial pre-pass with unchanged `Kokkos::abort` texts; the parallel body
computes `R` from `keys[j]` and `unit_w[keys[j].max_d]`, declares its own
`op[m2l_op_entries]` and writes column `j` only; the test's reference calls
`Basis::m2l_operator_block` per key and never `build_m2l_operators`.

**Decisions (this session):**
- A `Kokkos::DefaultHostExecutionSpace().fence( "ct_build_m2l_operators" )`
  follows the `parallel_for`, so `ops` is complete on return whatever the
  host space's dispatch semantics.
- Test key set: `P = 4`, `n_levels = 6`, `unit_w[d] = 0.7 / 2^d` (not dyadic,
  so `R` is a general double), `eps = 0.025`, every offset in `[-3, 3]^3`
  except `(0,0,0)` at depths 2..5, `dd = 0`: 1368 distinct keys, 35 × 35
  entries each. The first 5 mismatches are reported with key and entry; the
  case asserts the mismatch count is 0 and prints it with the concurrency.
- clang-tidy skipped: no `compile_commands.json` in `build-tuolumne/` and no
  `.clang-tidy` (as T3).
- Decided (user, via the loop): T4 is held, and a fix task for the 8-thread
  start-up segfault comes first. It is T4a in the design doc, and T4 now
  depends on it. T4a's exit criterion repeats the crashing command 15 times
  at 8 threads and requires every run to exit 0. Before the fix it fails
  12 of 15, so the criterion can fail. Retrying until one run survives, running
  under gdb, and accepting the gdb-hosted pass were rejected as ways to meet
  T4's criterion.
- Cosmetic doc fixes: `build_m2l_operators` is cited at `:1190-1261`, its
  header comment at `:1120-1189`; the Current state bullet describes the
  parallel build.
- Correction to the diagnostics above: no core file was produced because
  `t4_diag.sh` ran `ulimit -c 0` before the core step, which lowered the hard
  limit as well, so the later `ulimit -c unlimited` failed. The script now
  sets only the soft limit (`-S`) and has not been rerun.

**Optimizations:** none noticed.

**Affects:**
- T4a: new; starts from the jobs above and `scripts/tuolumne/t4_diag.sh`.
- T4: held until T4a is DONE and reviewed; its code (`6bb48e7`) and binary
  stay as they are, and it then needs only the Gate run and its docs. T4's
  1- and 2-thread results show no race, so V0's two
  `ilist_s4_op_table_build` metrics are unaffected unless T4a changes the
  host-thread set-up that production runs use (R4).

## T4a

**Commits:** `4f48f4b` ([T4a]: the Gate's static-TLS surplus 2000000 → 524288);
the [docs] commit of this section, the design doc, `Known_issues.md` and the
removal of `scripts/tuolumne/t4_diag.sh`.
**Build:** none. The fix is the Gate's environment only; the binary is T4's
(`6bb48e7`, md5 `1e827640c12d61c364c939cad5c95abc`).
**Jobs** (all `scripts/tuolumne/run_ctest_mncs.flux`, SERIAL regex
`'^Canopy_Test_CartesianTaylor_SERIAL$'`, HIP `-`, pdebug; logs
`/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/canopy-ctest-mncs.<jobid>.log`):
- `f3qxx5RC2sMR` (`t4a-bt`, HEAD `c98a0bf`, extra `bash ../scripts/tuolumne/t4_diag.sh`
  in its step-1 form, soft core limit raised): the backtrace. Run 1 passed and
  run 2 dumped a core (687 MB, `/var/tmp`, deleted after reading). A gdb run
  with `set disable-randomization off` crashed at the same frame.
  `rc_serial=0`.
- `f3qxzkPWCe6b` (`t4a-tls`, HEAD `c98a0bf`, extra: the same script with the
  rate and stack-mapping form): `rsp` and mapping of the faulting thread; crash
  rate per surplus (below). `rc_serial=0`.
- `f3qy2QtKKN5M` (`t4a`, HEAD `4f48f4b`, the exit criterion): 15 runs of
  `OMP_NUM_THREADS=8 ./tests/Canopy_Test_CartesianTaylor_SERIAL --gtest_filter=cartesian_taylor.index_map_bijection --kokkos-num-threads=8`,
  `run 1 rc=0` … `run 15 rc=0`; ctest `Canopy_Test_CartesianTaylor_SERIAL`
  Passed (`LastTest.log` copy
  `build-tuolumne/ctest-mncs-t4a-serial.f3qy2QtKKN5M.LastTest.log`);
  `rc_serial=0`, `rc_extra=0`, `### gate status=0`. The fix touches only
  `scripts/`, which the Gate's `git status -- src tests` line does not cover;
  the run's commit is HEAD `4f48f4b` as echoed.

**Backtrace** (core, `f3qxx5RC2sMR`; faulting thread, LWP 123796):
```
#0 get_nprocs () libc.so.6
#1 arena_get2.part () libc.so.6
#2 tcache_init.part () libc.so.6
#3 malloc () libc.so.6
#4 operator new(unsigned long) () libstdc++.so.6
#5 rocr::core::Runtime::AsyncEventsLoop(void*) () libhsa-runtime64.so.1 (ROCm 6.4.2)
#6 rocr::os::ThreadTrampoline(void*) ()
#7 start_thread () libpthread.so.0
```
The main thread was in `hsaKmtAllocMemoryAlign` under
`hip::FatBinaryInfo::BuildProgram` ← `hip::Var::getStatDeviceVar`, which is
HIP code-object loading in start-up. Seven threads were libomp workers parked
in `__kmp_fork_barrier`, and one was another `AsyncEventsLoop` thread in
`ioctl`.

**Cause.** In `f3qxzkPWCe6b` the faulting `rsp` (`0x155521bd8600`) lies in a
4096-byte mapping (the guard page) directly below a 2,256,896-byte mapping, the
thread's stack. So this is a stack overflow. glibc places each thread's static
TLS, surplus included, inside its stack block. `optional_static_tls=2000000`
plus libsci_cray_mp's 184,648-byte TLS block (`readelf -lW`, PT_TLS memsz
`0x2d148`) leave that ROCr thread a few KB. Why it needs 8 threads and is
intermittent: malloc's `arena_get2` calls `get_nprocs` only once more than 8
arenas exist (`arena_test` = 8 on 64-bit), which 8 OpenMP threads plus
the runtime threads reach and 1–2 threads do not. `get_nprocs` allocas its
8 KB read buffer only when its once-per-second cache is stale, and glibc's
alloca cutoff counts the TLS-inflated stack block as stack. gdb's slower
start-up usually lands within the cached second, which is why
`gdb -batch -ex run` passed in T4.

Crash rate at 8 threads, 15 runs each (`f3qxzkPWCe6b`):

| `GLIBC_TUNABLES` | failed |
|---|---|
| `optional_static_tls=2000000` (Gate before the fix) | 11 / 15 |
| `optional_static_tls=2000000:glibc.malloc.arena_max=8` | 0 / 15 |
| `optional_static_tls=1048576` | 0 / 15 |
| `optional_static_tls=524288` | 0 / 15 |
| `optional_static_tls=262144` | 0 / 15 |

Every run at the smaller surpluses loaded libsci (rc 0, no static-TLS error).

**Fix.** The Gate exports `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=524288`.
That is 2.8× libsci's TLS block, so the loader workaround still holds, and it
returns about 1.5 MB to every thread's stack. `glibc.malloc.arena_max=8` was
rejected: it only avoids the one `get_nprocs` call and leaves the thread a few
KB of stack. 262144 was rejected as leaving only 77 KB of TLS headroom.

**Predates T4: yes.** No frame on any thread is Canopy code. The crash is in
start-up (ROCr runtime thread, HIP code-object loading, before
`RUN_ALL_TESTS`), and its trigger is the Gate's exported environment, which T3
created. T4's code is never reached.

**Decisions (settled before this session, user via the loop, log `## T4`):**
the exit criterion stands as written (15 runs at 8 threads in one Gate job,
every one rc 0). Lowering the thread count, running under gdb, retrying, or a
partial pass rate is not a fix. Whether the crash predates T4 is decided from
the backtrace's frames, not a pre-T4 build.

**Decisions (this session):**
- The fix stays within `scripts/tuolumne/run_ctest_mncs.flux`. The other
  `scripts/tuolumne/*.flux` scripts and `systems/tuolumne/claude.md` (read-only
  here) still set 2000000; `Known_issues.md` records the risk. Production
  launches (`run_scale_profile.flux`, `run_opt_profile.flux`) are unchanged.
- `t4_diag.sh` was trimmed to step 1 (core, then the gdb stack mapping and the
  surplus sweep) and is removed now that the exit criterion has passed.
- Design-doc cosmetics: a T4a row (0 targets) in the Build budget table; the
  Current state bullet states the cause and the fix.
- The multi-node rc 139 exit segfault (R7) was not examined; nothing in this
  backtrace shows it shares the cause, so its entry is unchanged.

**Optimizations:** none noticed.

**Affects:**
- T4: its Gate run at 8 threads is now expected to start. It runs under the
  Gate's new `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=524288`. The T4
  binary (`6bb48e7`) needs no rebuild; the Gate environment changed, not the
  code.
- T6: every Gate run, the SERIAL and HIP ctest passes, now exports
  `optional_static_tls=524288` instead of 2000000.
- V0: its Gate runs get the same export. Production metric launches
  (`run_scale_profile.flux`) keep 2000000, so the host-thread set-up those
  runs use is unchanged and R4 is not affected.

## T4a review

**Verdict:** Passed
**Reviewed:** `4f48f4b^..8b01feb` (`4f48f4b` is the fix in
`scripts/tuolumne/run_ctest_mncs.flux`; `8b01feb` updates `Known_issues.md`,
deletes `scripts/tuolumne/t4_diag.sh` and touches `tasks/`).
`git diff 4f48f4b..HEAD -- src tests examples cmake CMakeLists.txt` is empty,
and T4a compiled nothing, so nothing was recompiled.
**Evidence:** implementing session's job `f3qy2QtKKN5M`, output read —
`scripts/tuolumne/run_ctest_mncs.flux t4a '^Canopy_Test_CartesianTaylor_SERIAL$' -`
with the 15-run `index_map_bijection` extra command, job log
`$D/logs/canopy-ctest-mncs.f3qy2QtKKN5M.log`. Flux: COMPLETED, rc 0, queue
wait 0 s, run 46 s. Provenance: git HEAD `4f48f4b` echoed, `git status` of
`src tests` empty, binary md5 `1e827640…` (T4's `6bb48e7` binary). The
commit after it does not touch the Gate script. Passing direction: `run 1 rc=0`
… `run 15 rc=0`, `rc_extra=0`. The ctest stem passed, `rc_serial=0`, and the job ends
`### gate status=0`. Failure direction: job `f3qxzkPWCe6b` (HEAD `c98a0bf`,
same binary, COMPLETED rc 0, queue wait 35 s, run 2.2 min) runs the same
command under the old surplus 2000000 and fails 11 of 15 (rc 139). It fails
0 of 15 at 524288 in that job too, so 524288 has two independent clean
15-run samples. The backtrace (core from `f3qxx5RC2sMR`) has no Canopy frame.
Its faulting `rsp` is in the guard page below the ROCr thread's stack. The
crash therefore predates T4, and the cause is the stack space that the TLS
surplus takes, not a thread-count or retry workaround.
`review_checks.py` over the range reported no candidates. There is no
`compile_commands.json` and no build, so clang-tidy and warnings do not apply.

Reading: the change sits in the Gate's environment, which **Fill in** names,
and nothing outside `scripts/tuolumne` and `Known_issues.md` changed. **Removes**
holds: `git grep` finds the old `Known_issues.md` heading only in the design
doc's own Removes field, and `t4_diag.sh` is deleted with no remaining
reference outside `tasks/`. The script comment describes the code as it now
is. No prompt file `tasks/multinode-comm-scaling_T4a.md` remains. The fix
choice (524288 over `arena_max=8` and 262144) and keeping the other scripts
at 2000000 are recorded under the log's Decisions. No blocking finding.

1. [follow-up] `scripts/tuolumne/opt_profile/run_scale_profile.flux:49`,
   `run_opt_profile.flux:47`, `mncs_t1_smoke.flux:41`, and
   `systems/tuolumne/claude.md` still export
   `optional_static_tls=2000000`. T4 makes the production S4 build use host
   threads, so a V0 metric launch on the HIP backend with 8 or more host
   threads can hit the same start-up overflow. That launch would show the
   crash rather than a wrong number. `Known_issues.md` records the risk. If
   the surplus should change for production launches, or in the system doc
   (read-only to the loop), the user decides; R4 then applies.

**Affects:** none

## T5

**Commits:** this section's commit ([docs]). T5 changes no code and no file
outside this log.
**Jobs:** none

**Decisions (settled before this session):**
- T5 is NOT TAKEN. By T2 step 5's rule, no component that H2, H5 or H6
  explains exceeds 10 % of the np 64 cold solve's `drv_call_wall`: the
  largest is 9.6 ms (per-Solver `m2l_comm`, np 16) against the 126.5 ms
  threshold. The decision rests on T2's reviewed numbers (`## T2 review`,
  Passed); nothing was re-measured.
- T5 has no metric, no build (Build budget: 0 targets), no Gate run and no
  job.
- The M2M Allreduce first-call cost, the largest cold cost no task targets,
  is V2's to record in `Optimizations.md` (T2's **Affects:** line). It is not
  written here.

**Figure check:** every figure in the T5 entry of
`tasks/multinode-comm-scaling.md` matches `## T2`: threshold 126.5 ms of
`drv_call_wall` 1264.9 ms; H5 ≤ 9.6 ms; H6 ≤ 2.3 ms (np 32 `m2l_comm`);
retry 10.3 / 5.1 ms; H2 `p2p_ghost_comm` transfers 7.3 / 8.0 / 10.1 against
4.9 / 5.1 / 9.0 ms steady, the other keys' split transfers 0.9–6.8 ms;
`_wait` sums 1033.9 / 426.0 / 614.6 ms; cold S4 excess 148.8 ms; cold M2L
kernel excess 168.8 / 442.7 / 470.8 ms; M2M Allreduce first call 271 / 144 /
216 ms (271.0 / 143.7 / 216.3 rounded); `_hl` M2L kernel excess 138.8 vs
154.2 ms. The design doc is unchanged; T5's heading stays **NOT TAKEN**.

**Affects:** V0 (T5 counts as NOT TAKEN; no T5 metric)

## T4 (exit criterion)

**Commits:** `6bb48e7` ([T4]: the code and the bitwise test; no fix commit);
the [docs] commit of this section and of T4's **DONE** in the design doc.
**Jobs:** Gate job `f3qyBK6EoW2K`, `scripts/tuolumne/run_ctest_mncs.flux -- t4
'^Canopy_Test_CartesianTaylor_SERIAL$' - 'OMP_NUM_THREADS=8
./tests/Canopy_Test_CartesianTaylor_SERIAL
--gtest_filter=cartesian_taylor.m2l_operators_parallel_bitwise
--kokkos-num-threads=8'`. Log
`/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/canopy-ctest-mncs.f3qyBK6EoW2K.log`;
`LastTest.log` copy `build-tuolumne/ctest-mncs-t4-serial.f3qyBK6EoW2K.LastTest.log`.
It shows the pass direction at concurrency 8 (the direction that can fail).
Runtime 27 s on `tuolumne1010`.
**Build:** `build-tuolumne/`, not rebuilt. `git diff 6bb48e7..HEAD -- src tests
examples cmake CMakeLists.txt` was empty and the binary
`build-tuolumne/tests/Canopy_Test_CartesianTaylor_SERIAL` had md5
`1e827640c12d61c364c939cad5c95abc` (the `6bb48e7` build) before submission;
the job's provenance shows the same md5, HEAD `bc98f50`, and an empty
`git status --porcelain -- src tests`. Warning evidence:
`build-tuolumne/build_T4.log`, 0 warnings. No clang-tidy (no
`compile_commands.json` or `.clang-tidy`).

Results:
- ctest, `^Canopy_Test_CartesianTaylor_SERIAL$`: 1 of 1 passed (13 gtest
  cases), `rc_serial=0`. Under ctest's pinned `OMP_NUM_THREADS=1` the bitwise
  case printed `1368 keys, 35 x 35 entries each, host concurrency 1, 0
  differing entries`.
- Extra command at 8 threads: `1368 keys, 35 x 35 entries each, host
  concurrency 8, 0 differing entries`, `[  PASSED  ] 1 test.` (129 ms),
  `rc_extra=0`. `### gate status=0`.
- No start-up segfault at 8 threads under T4a's surplus 524288.
- **Removes** holds by reading `src/Canopy_CartesianTaylorBasis.hpp:1190-1261`:
  the softening guard and the two per-key guards (`max_d` range,
  `unit_w[max_d] > 0`) each appear once, before the `parallel_for`
  (`:1198-1232`); the lambda body (`:1238-1258`) has no guard and there is no
  serial per-key build loop.

Decisions (made before this session, recorded here):
- No rebuild; the run uses the `6bb48e7` binary as is, after re-checking the
  empty diff and the md5.
- No code change; `6bb48e7`'s serial guard pre-pass with unchanged
  `Kokkos::abort` texts, per-iteration `op[]`, fence after the `parallel_for`,
  and the 1368-key `P = 4` test stand.
- The Gate's `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=524288` (T4a) stays.
  `run_scale_profile.flux`, `run_opt_profile.flux`, `mncs_t1_smoke.flux` and
  `systems/tuolumne/claude.md` still export 2000000; out of scope here, tracked
  in `Known_issues.md` and the T4a review's follow-up.
- Design doc cosmetic corrections: T4's **Fill in** test location (`:2295`,
  beside `m2l_fused_vs_fallback` at `:2293`); the held-note paragraph replaced
  by **Met.**; the Current state bullet now says the bitwise test passes at
  concurrency 1 and 8 under the Gate.

No bug surfaced from running. Nothing bears on R4 beyond what V0 measures.

**Affects:** none

## T4 review

**Verdict:** Passed
**Reviewed:** `6bb48e7^..f003603`, T4's commits only: `6bb48e7` (the code
and the bitwise test) and the [docs] commits `b5c1972`, `c98a0bf`, `bc98f50`,
`f003603`. `4f48f4b`, `8b01feb`, `8c8221d` (T4a) and `7a67e4f` (T5) in that
range are not T4's. `git diff 6bb48e7..HEAD -- src tests examples cmake
CMakeLists.txt` is empty, so nothing was recompiled; the review reused
`build-tuolumne/` and the Gate output.
**Evidence:** implementing session's job `f3qyBK6EoW2K`, output read —
`scripts/tuolumne/run_ctest_mncs.flux t4 '^Canopy_Test_CartesianTaylor_SERIAL$' -
'OMP_NUM_THREADS=8 ./tests/Canopy_Test_CartesianTaylor_SERIAL
--gtest_filter=cartesian_taylor.m2l_operators_parallel_bitwise
--kokkos-num-threads=8'`, job log
`$D/logs/canopy-ctest-mncs.f3qyBK6EoW2K.log`, `LastTest.log` copy
`build-tuolumne/ctest-mncs-t4-serial.f3qyBK6EoW2K.LastTest.log`. Flux:
COMPLETED, rc 0, queue wait 1 s, run 26.9 s. Provenance: HEAD `bc98f50`
echoed (no `src`/`tests` change after `6bb48e7`), empty `git status
--porcelain -- src tests`, binary md5 `1e827640…`, timestamped after the
`6bb48e7` commit. `build-tuolumne/build_T4.log` builds only
`Canopy_Test_CartesianTaylor_SERIAL`, `make rc=0`, no warning. Results: ctest
1 of 1 passed, 13 gtest cases `[ OK ]`, the bitwise case at concurrency 1
with 0 differing entries, `rc_serial=0`. The extra command printed `1368 keys,
35 x 35 entries each, host concurrency 8, 0 differing entries` and `[  PASSED  ]
1 test.`, `rc_extra=0`, `### gate status=0`. Failure direction: the reference
is a plain serial `m2l_operator_block` loop in the test that never calls
`build_m2l_operators`, compared with `==` on every entry, so a race or shared
scratch would show at concurrency 8, the run the job made. The 8-thread
start-up crash that blocked the first attempt (`f3qxfLTk3tNK`) is T4a's,
reviewed Passed.
`review_checks.py` over `6bb48e7` reported no candidates (no
`compile_commands.json`, so clang-tidy was skipped).

Reading: `build_m2l_operators` (`src/Canopy_CartesianTaylorBasis.hpp:1189-1261`)
keeps the softening guard, then checks the two per-key guards in one serial
loop with unchanged `Kokkos::abort` texts, so an abort happens on the calling
thread. The `parallel_for` over `RangePolicy<DefaultHostExecutionSpace>` uses
a `[&]` lambda. Each iteration declares its own `op[m2l_op_entries]` and writes
only column `j` of `ops`, and a host fence follows. Nothing is shared between
iterations except read-only `keys`, `unit_w` and `b`. The only caller
(`src/Canopy_DownwardSweep.hpp:3233`) still makes one call per missing set,
from host code outside any parallel region, under the
`ilist_s4_op_table_build` timer. **Removes** holds: no serial per-key build
loop remains, and no guard is duplicated in the lambda. The diff touches only
the two **Fill in** files. It adds no timer key, `MPI_COMM_WORLD`,
`KOKKOS_CLASS_LAMBDA`, `[=]` or `this->`, and no history wording. The rewritten
header comment describes the parallel build as it is. No prompt file
`tasks/multinode-comm-scaling_T4.md` remains. No finding.

**Affects:** none

## T6

**Commits:** `df9ad20` ([T6]: the serial METIS path and
`testSerialPartitionPath`), `3355508` ([T6]: the regenerated np 2
`LaplaceSolve` records), `170c16a` ([docs]: this section, Current state,
`Known_issues.md`), and the [docs] commit that adds the `docs/design.md`
paragraph and marks T6 DONE. `docs/design.md` is outside the loop's default
writable paths; the user granted write access to it (user decision), and the
serial-path bullet went under "Distribution and solve".
**Jobs:** both through `scripts/tuolumne/run_ctest_mncs.flux` on pdebug,
1 node; logs under `/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/`.
- `f3qyHTsgQvyM`, tag `t6pre`, at `df9ad20`:
  `t6pre '^Canopy_Test_LaplaceSolve_MPI_SERIAL_np_[12]$' -` plus the extra
  command `mkdir -p $D/regen_T6 && CANOPY_LAPLACE_SOLVE_REGENERATE=$D/regen_T6 ctest --output-on-failure -R '^Canopy_Test_LaplaceSolve_MPI_SERIAL_np_[12]$'`.
  Log `canopy-ctest-mncs.f3qyHTsgQvyM.log`, `LastTest.log` copy
  `build-tuolumne/ctest-mncs-t6pre-serial.f3qyHTsgQvyM.LastTest.log`.
  Failure direction: np 1 Passed; np 2 Failed with only
  `LaplaceSolve.bitForBitArtifacts` failing (9 other TESTs pass), `nops`
  462/393 → 438/406 and the `locals`/`optab`/`keys` hashes differ;
  `rc_serial=8`. The extra command (regeneration) ran both np Passed,
  `rc_extra=0`; `### gate status=1` as expected. The parts are in
  `$D/regen_T6/`.
- `f3qyJbXg4DWP`, tag `t6`, at `3355508`: the exit-criterion Gate
  `t6 '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_SERIAL_np_[1-6]$' '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_HIP_np_[1-4]$'`.
  Log `canopy-ctest-mncs.f3qyJbXg4DWP.log`, copies
  `build-tuolumne/ctest-mncs-t6-{serial,hip}.f3qyJbXg4DWP.LastTest.log`.
  Pass: SERIAL 12/12 Passed `rc_serial=0`, HIP 8/8 Passed `rc_hip=0`,
  `### gate status=0`, flux exit 0. `testSerialPartitionPath` has 21 `[ OK ]`
  lines in the SERIAL copy (np 1–6). Well within the 20 min walltime; the
  script was not changed.

Build: `build-tuolumne/`, one `make -j 32 Canopy_Test_TreePartitioner_MPI_SERIAL
Canopy_Test_TreePartitioner_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL
Canopy_Test_LaplaceSolve_MPI_HIP`, output `build-tuolumne/build_T6.log`,
rc 0. Its only warnings are the HIP `-Wpass-failed` occupancy note on
`DownwardSweep::run_m2l_fallback_at_depth` (Kokkos header, already present
before T6); none names a changed file. md5s: TreePartitioner SERIAL
`5b9780d0e176ccff89494a3cafe06ecd`, HIP `2eac3d540ba25e55a2b2a78ad564fc89`;
LaplaceSolve SERIAL `3871ce99fbad0e7393c8f365014d30fc`, HIP
`50b926b96a83f8c6d0b1a6c1038c5456`. Both Gates print these. No rebuild
after the code commit.

**Reference data:** `git diff df9ad20^ -- tests/data/laplace_solve_P6.txt`
changes 8 lines, all inside the `set 2 0` and `set 2 1` records (`locals`,
`optab`, `nops`, `keys`); `fallback` and `atable` are unchanged. The
regenerated np 1 part is byte-identical (`cmp`) to the committed lines
94–747 (the `(1,0)` record, `initial` and `field`), so it was not written.
The header's provenance paragraph still names the earlier regeneration;
it was left as is (it states the np 1 records' origin, which did not move).

**Decisions (settled before this session):** the serial predicate
`_comm_size > 1 && threshold > 0 && n < threshold * _comm_size`, default 512,
0 disables, negative throws `std::invalid_argument`; rank 0 supplies every
vertex (`supplier[m] = 0` overrides both the block and the adaptive rule) so
`vtxdist`, the graph build and `MPI_Allgatherv` are unchanged; serial METIS
for `adaptive` false and true (R8 accepted, judged by V0's metric);
`METIS_SetDefaultOptions`, `SEED = 15`, `NUMBERING = 0`, same `tpwgts`,
`ubvec`, `ncon`, `nparts = _comm_size`, vertex and edge weights; regeneration
through ctest as the Gate's extra command.

**Decisions (this session):**
- `_comm_size > 1` is implicit: `partition_cells` returns before the
  vertex-count check at np 1, so the predicate is computed only at np ≥ 2.
- The serial branch skips `MPI_Comm_split` and leaves `n_keep` at 0; every
  rank still reaches the `pm_failed` Allreduce and the `MPI_Allgatherv`.
  Ranks other than 0 have `n_local = 0` and do not call METIS. `vsize` is
  `nullptr` (METIS's default, unused for edge-cut).
- The ParMETIS block was re-indented into an `else`; its content is
  unchanged.
- The failure message names `METIS_PartGraphKway`,
  `ParMETIS_V3_AdaptiveRepart` or `ParMETIS_V3_PartKway`; the part-range
  error says "the partitioner returned part". Both checks are unchanged.
- The profiling-only `[Canopy diag] partition method=` line reports
  `PartGraphKway` on the serial path (nothing parses it). The class header
  comment names both partitioners.
- The regeneration ran in the same job as `t6pre` (as its extra command),
  so a single job showed the failure direction and wrote the parts; the
  records were committed only after the failure direction was confirmed.
- Test shape: 10000 particles per rank, ncrit 32, max depth 15,
  replication depth 3, giving 935 (np 1) to 5063 (np 6) non-shared vertices;
  the test asserts ≥ 300. It sets the threshold before each of four
  `partition_cells` calls after an initial `partition()` that fills the
  adaptive starting owners.

**Vertices where the serial path was taken** (`[Canopy diag]` lines, t6pre
and t6): `LaplaceSolve` at np 2 has 83 and 90 vertices (all 9 partitions of
each run take PartGraphKway); np 3–6 likewise 83/90 plus the other tests'
trees. `TreePartitioner`'s small tests take it too (np 2: 71–681; np 6:
357–2374); `testBasicPartition`-size trees (16k vertices) stay on ParMETIS.

**Out-of-scope comment contradicted:** `tests/tstLaplaceSolve.hpp:166`
("n_unique_ops … 121-400 per rank at np 2-6"): np 2 now realizes 438 and 406.
The data file header (line 23, "393/462 at np=2") is likewise stale. Neither
was edited (task constraint).

**Optimizations:** none noticed.

**Affects:**
- V0: its MultiSolve Gate and `rep_exact_np64:maintain:repartition` metric
  now run with the serial path on small graphs (np 64 of the replay at
  ~360 vertices per rank). R8's remainder check applies.
- V2: deletes `README.md`'s "Partition cost on small trees" entry if V0
  keeps T6; the stale np 2 counts in `tests/tstLaplaceSolve.hpp:166` and the
  data header line 23 are candidates for its cleanup.

## T6 review

**Verdict:** Passed
**Reviewed:** `df9ad20^..1f05c6c`: `df9ad20` and `3355508` ([T6]) and the
[docs] commits `170c16a`, `1f05c6c`. `git diff 3355508..HEAD -- src tests
examples cmake CMakeLists.txt` is empty, so nothing was recompiled; the review
reused `build-tuolumne/` and the Gate outputs.
**Evidence:** implementing session's jobs, output read.
- `f3qyJbXg4DWP` (exit criterion): `scripts/tuolumne/run_ctest_mncs.flux t6
  '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_SERIAL_np_[1-6]$'
  '^Canopy_Test_(TreePartitioner|LaplaceSolve)_MPI_HIP_np_[1-4]$'`, log
  `$D/logs/canopy-ctest-mncs.f3qyJbXg4DWP.log`. Flux: COMPLETED, rc 0, queue
  wait 31 s, run 2.9 min. Provenance: HEAD `3355508` echoed, empty `git status
  --porcelain -- src tests`, the four binary md5s match `build_T6.log`'s
  session record. SERIAL 12/12 Passed (`rc_serial=0`), HIP 8/8 Passed
  (`rc_hip=0`), `### gate status=0`.
- `f3qyHTsgQvyM` (failure direction): `t6pre` at `df9ad20` (same SERIAL
  LaplaceSolve binary md5 `3871ce99…`), log
  `$D/logs/canopy-ctest-mncs.f3qyHTsgQvyM.log`. Flux: FAILED rc 1 as intended
  (`### gate status=1`), queue wait 58 s, run 56.8 s. np 1 Passed; np 2 failed
  only `LaplaceSolve.bitForBitArtifacts`, on the keys, `optab` extent
  (462→438, 393→406), `optab` and `locals` hashes, i.e. a different
  partition, not a numerical error. The extra regeneration command passed at
  np 1 and 2 (`rc_extra=0`).
- `git diff -U0 df9ad20^ 3355508 -- tests/data/laplace_solve_P6.txt` has two
  hunks, at `set 2 0` and `set 2 1`; the `set 1 0` record (line 94) is
  untouched.
- `build-tuolumne/build_T6.log`: only HIP `-Wpass-failed` occupancy notes in
  Kokkos headers (on `run_m2m_at_depth` and `run_m2l_fallback_at_depth`);
  none names a changed file.

`review_checks.py` over the range reported no candidates (no
`compile_commands.json`, so clang-tidy was skipped).

Reading: the predicate is computed after the `_comm_size == 1` early return
and the vertex-count Allreduce, from `n` (agreed on every rank) and the
threshold (documented as set identically on every rank), so every rank takes
the same branch. `supplier[m] = 0` makes rank 0's rows the whole graph in
global IDs 0…n−1, so `adjncy` is valid as serial METIS input. Only rank 0
(`n_local > 0`) calls `METIS_PartGraphKway`, with `METIS_SetDefaultOptions`,
seed 15, numbering 0, the same `ncon`, `tpwgts`, `ubvec` and weights; every
rank still reaches the `pm_failed` Allreduce and the `MPI_Allgatherv`, so no
collective sits behind a rank-dependent branch. The ParMETIS branch is
unchanged apart from indentation. Both `std::runtime_error` cases remain, with
messages naming the partitioner. `set_serial_partition_vertices_per_rank`
throws `std::invalid_argument` for `v < 0`. No timer key is added;
`Canopy_Profiling.hpp` is unchanged; no `MPI_COMM_WORLD` in `src/`, no
`KOKKOS_CLASS_LAMBDA`, `[=]`, `this->` or history wording. The test covers
threshold 0 and `1 << 30`, adaptive false and true, part range, cross-rank
agreement, more than one rank receiving cells at np ≥ 2, and the negative
threshold. **Removes** holds (old np 2 records replaced). The
`Known_issues.md` wording edit is outside **Fill in** but only keeps that
entry accurate about the partitioner, and the log records it. No prompt file
`tasks/multinode-comm-scaling_T6.md` remains.

1. [nit] `src/Canopy_TreePartitioner.hpp:112` — the edited class header
   comment line runs to 120 columns where its neighbours wrap at 80
   (`CLAUDE.md`, comments succinct/consistent; no clang-format). Rewrap by
   hand when the file is next touched.
2. [nit] `## T6`, Build paragraph — says the build log's only warning is the
   `-Wpass-failed` note on `run_m2l_fallback_at_depth`; `build_T6.log` also has
   one on `run_m2m_at_depth`. Both are Kokkos-header occupancy notes outside
   the changed files, so the Conventions row holds.
3. [follow-up] `tests/tstLaplaceSolve.hpp:166` and the data header line 23 of
   `tests/data/laplace_solve_P6.txt` still quote the old np 2 counts (the
   `## T6` section already hands these to V2).

**Affects:** none
