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
