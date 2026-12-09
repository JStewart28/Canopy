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
