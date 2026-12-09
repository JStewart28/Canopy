# Cheaper `ExactTopology` maintenance — progress log

Session record for opt-exact-maintain. Companion to `opt-exact-maintain.md`,
which holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `opt-exact-maintain.md` can
cite it by ID. No dates: the order of the sections is the chronology. If a
session covers more than one task, name them all; if it belongs to no task,
name the topic.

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

## O0

**Commits:** `38df2dc` `[O0] gate script`; the docs commit that follows it
(design doc DONE + this section).
**Jobs:** `fBeDtas9H` (inside allocation `f3pz472onTX5`, wrapper ID
`alloc:f3pz472onTX5:fBeDtas9H`), `scripts/tuolumne/run_ctest_opt_exact_maintain.flux
o0 'TreeBuilder|TreePartitioner|CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|CartesianTaylorSolve|MultiSolve'`;
log `build-tuolumne/canopy-ctest-opt-exact-maintain.fBeDtas9H.log`;
`build-tuolumne/ctest-oem-o0-serial.fBeDtas9H.LastTest.log`,
`build-tuolumne/ctest-oem-o0-hip.fBeDtas9H.LastTest.log`. Baseline gate
recorded.

- **Configure/build.** `build-tuolumne/` created and configured with
  `../run_cmake_tuolumne.sh` unchanged, spack env active. Exactly the 16 targets
  `Canopy_Test_<S>_MPI_{SERIAL,HIP}` for the eight stems were built
  (`make help | grep` found all 16 before building) with
  `timeout 540 make -j 32 <targets>`, repeated until rc 0 (five passes; the
  earlier ones were cut by the timeout or by loop interruptions, never by a
  compile error).
- **Provenance.** HEAD `38df2dc`; `git status --porcelain -- src examples tests`
  empty; `git diff --quiet 5c0363b HEAD -- src tests examples` rc 0, re-checked
  just before submitting, so the gate records the baseline source. All 16
  binaries' md5s are in the job log.
- **Results.** SERIAL np 1-6: 48/48 passed, 656.38 s. HIP np 1-4: 32/32
  passed, 269.54 s. No entry failed at any backend or rank count; nothing
  added to README Known Issues.
- **Tagged lines.** `sed -E 's/^[0-9]+: //' build-tuolumne/ctest-oem-o0-serial.fBeDtas9H.LastTest.log | grep -E '^\[(multisolve-dev|Canopy diag\] (partition|refresh_ownership|auto_maintain))' | sort | wc -l`
  = 2083.
- **Run time.** SERIAL took 11 min, longer than the 3.4 min of the five-stem
  cheap-maintain sweep (three more stems, LaplaceSolve and FarFieldContract
  among them); the whole job fits the 30 min limit with about 14 min to spare.
- **Decisions (from the task prompt).** HEAD is the `[O0]` commit on top of
  docs-only commits over `5c0363b`, not `5c0363b` itself; the gate script takes
  `<tag>` as `$1` and `<stems>` as `$2` (pipe-separated), builds both regexes
  and loops the provenance md5 over `${STEMS//|/ }` — no hard-coded stem list;
  `--output` and `CANOPY_SRC` point at the clone (`grep 'canopy-dev/Canopy/'`
  finds only clone paths). The script also prints `tag:` and `stems:` in the
  provenance block and exits 2 on missing arguments.
- **Design doc.** "Current state" corrected: `opt_profile/` is present in the
  clone and V1j uses it; the "Nothing is implemented yet" line names the gate
  script and the configured `build-tuolumne/`.

**Affects:** none

## O0 review

**Verdict:** Passed
**Reviewed:** `38df2dc^..5448e66` (code: `38df2dc`, the gate script; `5448e66`
is docs only)
**Evidence:** implementing session's job `fBeDtas9H`, output read in full —
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux o0 <eight stems>`, log
`build-tuolumne/canopy-ctest-opt-exact-maintain.fBeDtas9H.log`. Flux: COMPLETED,
returncode 0, queue wait under 1 s (inside allocation `f3pz472onTX5`), run time
15.6 min against a 30 min limit. Provenance: HEAD `38df2dc`, empty
`git status --porcelain -- src examples tests`, md5 of all 16 binaries;
`git diff --quiet 5c0363b 38df2dc -- src tests examples` rc 0, so the gate
records the baseline source. SERIAL `100% tests passed, 0 tests failed out of
48` (= 8 stems × np 1-6), `rc=0`; HIP `0 tests failed out of 32` (= 8 × np 1-4),
`rc=0`. Tagged-line count of `ctest-oem-o0-serial.fBeDtas9H.LastTest.log`
recomputed: 2083, matching the log. The failure direction (a failing ctest
makes the job exit 1) is shown by reading: `rc_serial`/`rc_hip` checked at the
end of the script; O0 is a baseline record and its criterion has no failing
case to exercise.

Diff: one file, in **Fill in**. Against its reference
`run_ctest_cheap_sweep.flux` it differs only in job name, the 30 min limit the
task specifies, output and `CANOPY_SRC` paths of the clone, the `<tag>` /
`<stems>` arguments with an exit-2 usage check, `tag:`/`stems:` provenance
lines, the md5 loop over `${STEMS//|/ }`, and the `ctest-oem-<tag>-*` copy
names — all as **Do** step 2 and the log's decisions state. Regexes are
anchored, SERIAL np 1-6 then HIP np 1-4 with the HIP environment of the
reference. `bash -n` clean. `review_checks.py` found no candidates. Design-doc
edits in `5448e66` (Current state, DONE, **Met.**) agree with the evidence. No
prompt file `tasks/opt-exact-maintain_O0.md` remains.

**Affects:** none
