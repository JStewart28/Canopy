# Optimizations round 1: interaction-list build and admissible-topology maintenance — progress log

Session record for optimizations1. Companion to `optimizations1.md`, which holds
the design, the task sequence and the risks; this file holds what actually
happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `optimizations1.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. Record the `make` line and
its wall time too: build time is this design's main cost.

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

**Commits:** `733de98` `[T1-timers]` (the three scopes); `c760c8b` `[docs]`
(Gate script `scripts/tuolumne/run_ctest_optimizations1.flux`); this
section's `[docs]` commit (design doc and log).
**Jobs:** `f3qBjg4irqwm`, `scripts/tuolumne/opt_profile/run_opt_profile.flux
$D/baseline/stage $D/baseline/runs` (no extra arguments), job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qBjg4irqwm.log`,
per-launch logs and `provenance.f3qBjg4irqwm.txt` in `$D/baseline/runs`.
Ran 12 min 52 s. Ends `### suite status=0`, twelve done markers; the four
16-rank launches `rc=139` after their marker (known exit segfault). Showed
both directions of the key check: `solve_cell_occupancy` and
`dn_compact_m2l` present at `solve` in `rep_adm_np01`/`rep_adm_np04`, and no
`solve_cell_occupancy` row in `rep_exact_np01`/`rep_exact_np04`;
`ilist_s3_remap_kernels` present at `warmB` in every `lap_*`/`ct_*` config.

Decisions taken as given (not reopened):
- Three keys, all `CANOPY_SCOPED_TIMER_DETAILED` (level 2), as in the
  Measurement table: `solve_cell_occupancy`, `dn_compact_m2l`,
  `ilist_s3_remap_kernels`. `ilist_phase_entries()` gains "compact M2L lists"
  under "Build ilist (total)" and "remap kernels" under "S3c remap". The
  remap-kernels scope ends with `execution_space().fence()` and closes before
  the `pair_op_idx` copy down; nothing else in the code changed.
- The baseline is this design's own, under
  `/p/lustre5/stewartj/Canopy/opt_optimizations1/baseline/`; nothing was
  written under `opt_baseline/`.
- The Gate script is committed but not run; T2 runs it first. Arguments
  `<tag> '<StemA|StemB>'`, job name `canopy-ctest-opt1`, output
  `.../Canopy-optimizations1/build-tuolumne/{{name}}.{{jobid}}.log`. The HIP
  variables of `systems/tuolumne/claude.md` §4 are exported only before the
  HIP `ctest`; `OMP_NUM_THREADS=8` throughout, as in
  `run_ctest_ilist_T6.flux`.

Setup: clone at `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-optimizations1`,
branch `opt/optimizations1` from `origin/develop` `603d019`;
`build-tuolumne/` configured with `../run_cmake_tuolumne.sh`.

Build: `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`
in `build-tuolumne/`, wall time 307 s (log `build-tuolumne/build-T1.log`).
No warning other than the HIP `-Wpass-failed` occupancy notes; none names
`Canopy_Solver.hpp`, `Canopy_DownwardSweep.hpp` or `Canopy_Profiling.hpp`.

Staged commit `c760c8b` (`$D/baseline/COMMIT`); `git diff 733de98 c760c8b --
src examples` is empty and `stage/DIRTY` is empty. `$D/baseline/JOBID`,
`$D/baseline/summary.csv` (`opt_profile.py summary`), and
`$D/baseline/metrics_self_compare.txt` (the sums below, from `opt_profile.py
compare` of the baseline against itself) are beside it.

Baseline, the six target metrics (sum over the matching configs of the
slowest rank's median):

| ID | Metric | Baseline (s) |
|---|---|---|
| O1 | `rep_adm_*:maintain:sort_by_leaf` | 4.158564e-03 |
| O2 | `rep_adm_*:solve:solve_cell_occupancy` | 3.343725e-04 |
| O3 | `rep_adm_*:solve:dn_compact_m2l` | 1.504930e-02 |
| O4+O5 | `lap_*,ct_*:warmB:ilist_s3_remap_kernels` | 1.054107e-02 |
| O6 | `lap_*,ct_*:warmB:dn_build_ilist` | 1.271415e+00 |

The stage keys at `lap_*,ct_*` warmB (T4 reads these):

| Metric | Baseline (s) |
|---|---|
| `lap_*,ct_*:warmB:ilist_s1_collect_entries` | 5.007410e-01 |
| `lap_*,ct_*:warmB:ilist_s2_sort_by_depth` | 2.215977e-02 |
| `lap_*,ct_*:warmB:ilist_s5_csr_partition_sort` | 1.016507e-02 |
| `lap_*,ct_*:warmB:ilist_s5_csr_build` | 3.506880e-01 |
| `lap_*,ct_*:warmB:ilist_s5_fallback_table` | 1.519789e-01 |
| `lap_*,ct_*:warmB:ilist_s5_device_upload` | 1.379470e-01 |
| `lap_*,ct_*:warmB:ilist_s3_remap` | 1.056220e-02 |

Per config, warmB, slowest-rank median in ms:

| key | lap_np01 | lap_np04 | lap_np16 | lap_w16 | ct_np01 | ct_np04 | ct_np16 | ct_w16 |
|---|---|---|---|---|---|---|---|---|
| `dn_build_ilist` | 301.057 | 81.999 | 57.962 | 212.420 | 294.166 | 85.263 | 33.987 | 204.560 |
| `ilist_s1_collect_entries` | 123.519 | 30.738 | 29.121 | 90.204 | 115.192 | 26.647 | 7.879 | 77.441 |
| `ilist_s2_sort_by_depth` | 5.040 | 1.234 | 0.347 | 4.940 | 5.075 | 1.255 | 0.320 | 3.948 |
| `ilist_s3_remap` | 2.089 | 0.901 | 0.763 | 1.505 | 2.137 | 0.927 | 0.735 | 1.505 |
| `ilist_s3_remap_kernels` | 2.086 | 0.899 | 0.762 | 1.503 | 2.128 | 0.926 | 0.733 | 1.503 |
| `ilist_s5_csr_partition_sort` | 2.645 | 0.607 | 0.148 | 1.710 | 2.632 | 0.617 | 0.145 | 1.660 |
| `ilist_s5_csr_build` | 85.620 | 24.221 | 12.984 | 59.733 | 81.941 | 23.210 | 6.346 | 56.633 |
| `ilist_s5_fallback_table` | 40.742 | 10.377 | 2.971 | 27.101 | 35.494 | 9.106 | 2.564 | 23.624 |
| `ilist_s5_device_upload` | 34.113 | 9.717 | 3.400 | 23.918 | 32.590 | 9.372 | 2.934 | 21.902 |

Observations:
- `ilist_s3_remap_kernels` is 99.8 % of `ilist_s3_remap` (1.0541e-02 of
  1.0562e-02 s summed): the `pair_op_idx` copy down that O6 removes is about
  21 µs over the eight configs, so O6's gain is in stages 1 and 5, not in
  stage 3.
- `dn_compact_m2l` is 1–3 µs in every scaling config and in `rep_exact_*`
  (no complete octants, early return), and 6.6–7.7 ms per solve in
  `rep_adm_*`, as the Measurement section expects.
- Stages 1 and 5 together are 1.152 s of the 1.271 s `dn_build_ilist` sum
  (91 %).

**Affects:** T2 — its O1–O3 targets are the first three rows above, and the
Gate script it runs first is `c760c8b`'s. T3, T5 — O4+O5 and O6 are judged
against the fourth and fifth rows. T4 — reads the stage-key tables. V1 —
compares against `$D/baseline/runs` from job `f3qBjg4irqwm`.
