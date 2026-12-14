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
