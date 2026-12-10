Read `tasks/opt-exact-maintain.md` and implement `V1`: judge O1, O2 and O3 against the fixed baseline, revert any rejected one, and settle `README.md`.

**This V1 is resumed after a rule change.** An earlier V1 session ran both
suite runs, reverted O2 (`ee647b8`) and O3 (`8cc17df`), and committed a draft
of its `README.md` edits as `[V1]`. The acceptance threshold has since changed
from 5 % to **any improvement (> 0 %)** (user decision; see the last section of
`tasks/opt-exact-maintain-progress-log.md`, "V1 — acceptance rule changed").
Under it O3 (`repartition` mean +3.6 % over runs `f3qAcudUXfZ9` and
`f3qAsWEVeaeK`) is **KEEP**; O1 (KEEP) and O2 (REJECT, attributable
`drv_call_wall` regression on `rep_exact_np04` maintain) do not change. So the
remaining work is: restore O3 with `git revert 8cc17df` (prefix `[O3]`);
rewrite README's "Partition cost on small trees" per V1 **Do** 6 KEEP for O3
(the committed draft says "not applied"); confirm O1's and O2's README entries
against **Do** 6; run gate `v` (step 7) on the code with O2 reverted and O3
restored; then finish as below. Do not resubmit either suite run; the job
checks below are already satisfied, but re-read both logs' end lines.

First, check that job `f3qAcudUXfZ9` from `V1j` has finished, with one
`flux jobs --no-header f3qAcudUXfZ9` query. If it is still queued or running,
do nothing else: write a waiting result as your instructions describe, with the
job ID and a fresh wait estimate, and stop. Otherwise read its state and exit
code, then read its whole log at
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qAcudUXfZ9.log`.
Finishing is not succeeding. The provenance `commit:` line must equal
`/p/lustre5/stewartj/Canopy/opt_exact-maintain/stage_b7a915f/COMMIT`
(`b7a915f3…`, V1j's commit; its `src`/`examples` equal O3's `56b53aa`).

Read these before starting, and skip the rest of the document:
- `tasks/opt-exact-maintain.md`: the `V1` task entry (`:594` on), the
  Conventions table (`:206` on; the rows on commit prefixes, timer keys,
  `README.md` and the gate), Known risks R1, R5, R6.
- `tasks/opt-exact-maintain-progress-log.md`: sections `O1` (step 6 and the
  fallback count; commits `f316097`, `7122ffc`), `O2` (its **Affects:** says
  to judge the `comm_plan_build` sum, which includes the new `_key_rank`
  sort), `O3` (its **Affects:** says a REJECT reverts `56b53aa` and keeps
  `[O3-timers]` `b378eb4`), and `V1j` (job, stage and output paths).
- `scripts/tuolumne/opt_profile/README.md`, sections "Comparing" and "The
  acceptance rule".
- `README.md` Future Optimizations entries: "Partition cost on small trees"
  (`:643-655`), "Build the rebin mirrors only when `rebin` needs them"
  (`:818-826`), "Replace the second tree build of a maintenance call with
  `rebin`" (`:828-841`), "Rebuild the communication plan incrementally, or into
  flat arrays" (`:843-856`).

Paths used below: `P=scripts/tuolumne/opt_profile/opt_profile.py` (the clone's
copy; it is read-only to you), `B=/p/lustre5/stewartj/Canopy/opt_baseline/runs`
(read-only), `D=/p/lustre5/stewartj/Canopy/opt_exact-maintain`, `SHA=b7a915f`.
Write `compare_*.csv` files under `$D`, never under `opt_baseline/`.

Decisions already made. Do not reopen them, and record them in
`tasks/opt-exact-maintain-progress-log.md` under `## V1`:
- **README for a kept O2 or O3 is a rewrite, not a delete.** The design's
  step 6 states the content (`tasks/opt-exact-maintain.md`, V1 **Do** 6).
  Only O1's own entry is deleted on KEEP. O2's entry keeps the flat-array and
  device-build candidates, which are deferred because opt-ilist-build rewrites
  their main consumer, and records the incremental plan as rejected. O3's entry
  keeps the serial-METIS candidate, noting that it changes the partition and the
  np 2 `bitForBitArtifacts` references. Each gets one measured sentence.
- **A REJECT reverts code commits only:** O1 `7122ffc` then `f316097`; O2
  `66edec0` (done: `ee647b8`); O3 `56b53aa` (reverted as `8cc17df` under the
  old rule; undo it, since O3 is KEEP). Never revert `[O0]` or `[O3-timers]`, nor the
  `[O<k>]`-prefixed commits that touch only `tasks/` or `scripts/`. Reverting
  those would undo the task records and the failure-direction scripts.
- **`rc=139` is not a failed launch.** The four multi-node launches
  (`lap_np16`, `lap_w16`, `ct_np16`, `ct_w16`) exit with `rc=139`. This is
  README Known Issues "Multi-node HIP runs of `scaling_breakdown` segfault at
  exit", and the baseline job `f3pyUehLtCaK` shows the same four. The suite
  judges a launch by its done marker, and `### suite status=0` says every
  launch reached it. The `*.core` files in `runs_b7a915f/` come from those
  exits. Leave them in place.
- **Acceptance threshold is > 0 %.** `opt_profile.py compare` now defaults to
  `--threshold 0` and marks KEEP when the improvement is above it; the suite
  README's "The acceptance rule" says the same. The 5 % `drv_call_wall`
  regression rule is unchanged.
- **O3 is judged on the mean of two runs.** Step 4's second run is done
  (`f3qAsWEVeaeK`, `$D/runs_b7a915f_r2`, `$D/compare_b7a915f_r2.csv`): +5.0 %
  and +2.2 %, mean +3.6 %, so KEEP. Re-run both `compare`s to quote their
  output (they now print the 0 % threshold); the second run's other two
  metrics do not change the O1 and O2 verdicts.

Constraints specific to this task:
- Run `compare` with exactly the three `--metric` specs of **Do** 3. It exits
  1 when any metric is REJECT, which is expected and is not a script error.
- `drv_call_wall` rows at or below $-5$ % reject a kept optimization only if
  the regressed config/state runs code that optimization changed. Say for each
  row which code that is.
- `README.md`: edit only the four entries above. Present tense, no history
  words ("previously", "no longer", "used to"). Use KaTeX math delimiters if any
  math appears.
- The `[Canopy diag] rekey fallback` count: grep `$D/runs_b7a915f/rep_*.log`.
  Also state that `maintain_replay` calls `Profiling::set_reporting(false)`
  (`examples/06_maintain_replay/maintain_replay.cpp:627`), and that the
  line prints only when reporting is enabled. A zero there is not evidence on
  its own, so cite O1's gate count (0) beside it.
- `partition_graph` and `partition_parmetis`: give their `rep_exact_*`
  `maintain` medians from `compare_b7a915f.csv`. If they appear only in the new
  run, use `python3 $P summary $D/runs_b7a915f`. They are new keys and have no
  baseline row.
- `Optimizations.md` is outside your writable paths. Do not edit it.
- Out of scope: the O1-O2 review follow-ups (the throw-on-one-rank hangs) and
  the optimization opportunities in the O2/O3 log sections.

Running on the cluster. This machine (Tuolumne) uses Flux:

- Do not run executables directly: no `srun`, no `flux run`, no bare `mpirun`,
  and no running a binary or `ctest` on the login node. `opt_profile.py` is
  host Python that reads logs, so running it on the login node is allowed.
  Everything that runs a Canopy binary goes into a job script submitted to the
  `pdebug` queue. Build on the login node.
- Submit only through the loop's wrapper. The script must declare its node
  count, walltime, queue and account in `# flux:` directives, because the
  wrapper reads them from there and takes no scheduler options:
  - gate `v` (step 7: O2 is reverted and O3 restored), with the gate script
    unchanged (1 node, 30 min, `pdebug`, `--bank=unm`):
    `jobid=$("$TASKLOOP_SUBMIT" --purpose "V1 step 7: gate v, all eight stems after revert" scripts/tuolumne/run_ctest_opt_exact_maintain.flux -- v 'TreeBuilder|TreePartitioner|CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|CartesianTaylorSolve|MultiSolve')`.
    The O0 gate took 15.6 min. Output goes to
    `build-tuolumne/canopy-ctest-opt-exact-maintain.<jobid>.log` and
    `build-tuolumne/ctest-oem-v-{serial,hip}.<jobid>.LastTest.log`.
  - Cancel only with `"$TASKLOOP_SUBMIT" --cancel <jobid>`.
- Both scripts already carry their environment, rank-to-GPU binding and
  provenance echo. The gate activates `~/spack_envs/tuolumne_trilinos` and sets
  the HIP environment (`HSA_XNACK=1`, `OMP_NUM_THREADS=8`, …) for its second
  ctest. The suite pins one APU per rank. Do not edit either script, and do not
  simplify the binding: a wrong binding does not fail, it returns a plausible
  number.
- Rebuild before gate `v` (step 7): activate the Spack environment
  (`systems/tuolumne/claude.md` §1) and build exactly the 16 targets
  `Canopy_Test_<S>_MPI_{SERIAL,HIP}` for the eight stems. One compile exceeds
  90 s, so run the build detached:
  `nohup bash build-tuolumne/oem_o3_make.sh build-tuolumne/v1_make.log <targets> &`.
  Poll the log in short steps until `BUILD_RC=`. Never end the session with a
  build still running.
- Wait for a job with
  `timeout 90 flux job status -v "$jobid"; echo "status rc=$?"`, repeated while
  it exits 124 with no `exited` line. Keep every command under 100 seconds.
  Never use `flux job wait` or `flux job attach`, and never submit with
  `--flags=waitable`. Wait at most 10 minutes in total. After that, write a
  waiting result naming the job and stop. `wait_minutes` is the queue wait plus
  the remaining run time, rounded up: for the suite, about 20 min of run time
  plus the recent `pdebug` wait (`flux jobs -a -q pdebug -o "{t_submit!d} {t_run!d}"`);
  for the gate, about 16 min.
- Finishing is not succeeding. Check the exit state and read the job's whole
  log before concluding anything. A suite run must end `### suite status=0` with
  provenance `commit:` equal to `stage_b7a915f/COMMIT`. The gate must show both
  `ctest ... rc=0` lines and pass every entry that passed in O0 (all 48 SERIAL
  and 32 HIP).
- Stop and report rather than work around. If the build or a job fails twice
  the same way, write a stopped result with what you tried and the error
  verbatim. Never shrink a run, skip a stem or rank count, or judge on a
  partial suite. If a decision would let you continue, write a question result
  instead.

Exit criterion (corrected in the design doc to match the README decisions
above): `compare` was run with exactly the three metrics against
`opt_baseline/runs`, and its output is in the log. For each of O1, O2 and O3
the log states KEEP or REJECT with the number (O3 on the two-run mean if step 4
applied), and `git log` and `README.md` agree with it:
- kept O1: commits present, its entry absent, and the rebin-mirrors entry
  rewritten to the residual;
- kept O2 or O3: commits present, and the entry holds only the out-of-scope
  candidates plus the measured sentence;
- rejected: revert commits present, and the entry ends with the measured
  sentence and the job ID(s).

No kept optimization has an attributable `drv_call_wall` regression of 5 % or
more. If step 7 ran, gate `v` passes every entry that passed in O0.

Before marking the task done, if anything was reverted, confirm the 16-target
rebuild log shows no warning naming `Canopy_Solver.hpp`,
`Canopy_CommunicationPlan.hpp` or `Canopy_TreePartitioner.hpp` beyond Kokkos HIP
occupancy ones. Then confirm that `git diff 5c0363b -- README.md` touches only
the four entries.

When done, in this order:
- Mark `V1` **DONE** in `tasks/opt-exact-maintain.md` with a **Met.**
  paragraph stating what was actually verified. Update "Current state" to the
  code as it now is: rewrite or delete a bullet that a revert made untrue.
- Append a `## V1` section to `tasks/opt-exact-maintain-progress-log.md`.
  Begin it with a `**Commits:**` line listing the `[V1]` README commit and any
  revert SHAs. Follow it with a `**Jobs:**` line: `f3qAcudUXfZ9` (and the
  step 4 job and gate `v` if they ran), each with its script, output path and
  what it showed. Keep those outputs where they are; the review may verify from
  them. Record the decisions above, every metric line of each `compare`, the
  `drv_call_wall` rows at or below $-5$ % with their attribution, the
  `partition_graph`/`partition_parmetis` medians, and the rekey fallback count
  with its caveat. End the section with an `**Affects:**` line (the sweep, or
  `none`).
- Commit `README.md` as `[V1] ...`, and the design doc and log, by explicit
  path.
- This file is tracked: remove it with `git rm tasks/opt-exact-maintain_V1.md`
  and commit that. If you stop without completing the task, for example at the
  waiting result for gate `v`, leave it in place.
