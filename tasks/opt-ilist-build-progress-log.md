# Interaction-list build: device-side pair classification and the M2L operator cache — progress log

Session record for opt-ilist-build. Companion to `opt-ilist-build.md`, which
holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `opt-ilist-build.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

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

**Commits:** none in code; this section lands in the T1 docs commit.

Baseline: suite job `f3pyUehLtCaK` (commit `5c0363b`), logs in
`/p/lustre5/stewartj/Canopy/opt_baseline/runs/`. Summary written with
`python3 scripts/tuolumne/opt_profile/opt_profile.py summary
/p/lustre5/stewartj/Canopy/opt_baseline/runs --csv
build-tuolumne/ilist_T1/baseline_summary.csv` (scratch, not committed; 1375
lines, byte-identical after sorting to the suite's own `summary.csv`). Every
number below is read from that CSV.

**Decisions** (made before the session, recorded here):
- "Slowest-rank median" is the `median_max_s` column of `opt_profile.py summary --csv`.
- The scratch CSV lives at `build-tuolumne/ilist_T1/baseline_summary.csv`;
  nothing is written under `/p/lustre5/stewartj/Canopy/opt_baseline/`.
- 5(c) is answered from the `### CANOPY_SCALING end` lines of the `ct_*`
  logs; the `rep_*` logs carry no `op_keys_built_max` / `op_cache_size_max`
  fields, so 5(c) covers the scaling configs only.
- A key absent from a config/state is tabulated as `—` with a footnote, never as 0.
- The transfer estimate for B is $1.5\times$ the measured
  `ilist_s5_device_upload` of the same config and state
  ($12\,\text{B}/8\,\text{B}$ per pair).

### Step 2: stage breakdown (ms, slowest-rank median)

Columns: `dn_build_ilist`, `ilist_s1_collect_entries`,
`ilist_s2_sort_by_depth`, `ilist_s3_classify_pairs`, its nested
`ilist_s3_classify_shard`, `ilist_s3_merge`, `ilist_s3_instrumentation`
(nested in merge), `ilist_s3_remap`, then `ilist_s4_op_table_build`,
`ilist_s4_op_table_copy`, `ilist_s5_csr_partition_sort`,
`ilist_s5_csr_build`, `ilist_s5_fallback_table`, `ilist_s5_device_upload`,
`drv_call_wall`. Nested timers are already inside their parents; medians of
the slowest rank do not add exactly (stages 1–5 sum to 83–104 % of the build).

| config | state | build | s1 | s2 | s3 | s3 shard | s3 merge | s3 instr | s3 remap | s4 build | s4 copy | s5 psort | s5 csr | s5 fb | s5 upload | call wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lap_np01` | cold | 2522.93 | 400.17 | 9.18 | 1426.79 | 1360.68 | 0.23 | 0.12 | 63.80 | 106.44 | 4.43 | 5.58 | 279.16 | 40.75 | 61.80 | 3435.47 |
| `lap_np01` | warmB | 2416.44 | 440.54 | 7.13 | 1421.70 | 1355.38 | 0.61 | 0.45 | 64.99 | — ¹ | 0.37 | 5.59 | 286.75 | 40.77 | 61.49 | 3303.64 |
| `lap_np04` | cold | 741.18 | 98.56 | 2.31 | 409.88 | 391.58 | 0.25 | 0.14 | 16.44 | 107.32 | 4.11 | 1.33 | 45.31 | 10.37 | 29.37 | 1014.37 |
| `lap_np04` | warmB | 591.33 | 107.72 | 1.69 | 411.48 | 394.05 | 0.50 | 0.41 | 17.34 | — ¹ | 0.36 | 1.54 | 18.61 | 10.39 | 10.62 | 858.40 |
| `lap_np16` | cold | 330.95 | 25.62 | 0.71 | 170.32 | 164.60 | 0.34 | 0.16 | 4.21 | 106.58 | 5.75 | 0.36 | 5.20 | 2.95 | 3.34 | 506.11 |
| `lap_np16` | warmB | 225.94 | 28.03 | 0.48 | 178.34 | 172.85 | 0.54 | 0.44 | 4.89 | — ¹ | 0.38 | 0.34 | 5.05 | 2.98 | 3.35 | 359.83 |
| `lap_w16` | cold | 2088.99 | 269.05 | 6.59 | 1027.75 | 981.42 | 0.84 | 0.69 | 43.72 | 132.02 | 22.23 | 3.47 | 203.90 | 27.25 | 61.91 | 4002.52 |
| `lap_w16` | warmB | 1905.98 | 288.21 | 6.93 | 1023.82 | 979.09 | 0.94 | 0.76 | 44.15 | — ¹ | 0.41 | 3.42 | 196.71 | 27.16 | 39.87 | 3257.74 |
| `ct_np01` | cold | 2545.00 | 376.88 | 9.71 | 1491.47 | 1433.36 | 0.62 | 0.43 | 55.98 | 13.17 | 1.22 | 5.61 | 282.21 | 35.47 | 61.88 | 2649.94 |
| `ct_np01` | warmB | 2458.94 | 427.00 | 7.18 | 1485.26 | 1427.54 | 1.06 | 0.80 | 56.78 | 13.51 | 1.29 | 5.61 | 281.69 | 35.57 | 56.87 | 2561.58 |
| `ct_np04` | cold | 616.88 | 92.14 | 2.16 | 410.71 | 395.16 | 0.71 | 0.52 | 14.42 | 12.60 | 1.36 | 1.34 | 45.47 | 9.10 | 14.59 | 667.59 |
| `ct_np04` | warmB | 600.00 | 106.28 | 1.61 | 421.96 | 406.08 | 1.21 | 1.00 | 14.78 | 12.78 | 1.61 | 1.34 | 17.90 | 9.08 | 9.93 | 644.29 |
| `ct_np16` | cold | 230.10 | 24.67 | 0.51 | 175.11 | 170.09 | 0.72 | 0.58 | 3.76 | 12.10 | 1.40 | 0.32 | 17.43 | 2.61 | 5.12 | 258.51 |
| `ct_np16` | warmB | 228.60 | 26.81 | 0.41 | 174.31 | 169.54 | 1.11 | 0.91 | 4.18 | 12.22 | 1.47 | 0.50 | 4.85 | 2.46 | 3.06 | 253.32 |
| `ct_w16` | cold | 1927.45 | 251.22 | 5.50 | 1069.09 | 1026.30 | 1.05 | 0.78 | 41.23 | 16.77 | 3.17 | 3.72 | 199.91 | 23.64 | 39.55 | 2220.85 |
| `ct_w16` | warmB | 1939.90 | 276.05 | 5.39 | 1072.28 | 1029.27 | 1.68 | 1.33 | 41.16 | 17.05 | 2.09 | 3.46 | 192.46 | 23.68 | 39.55 | 2101.75 |
| `rep_exact_np01` | solve | 378.51 | 60.94 | 1.20 | 249.62 | 225.71 | 12.37 | 9.63 | 10.80 | 0.19 | 3.17 | 0.88 | 10.13 | 14.73 | 5.38 | 854.81 |
| `rep_exact_np04` | solve | 176.99 | 14.95 | 0.29 | 134.47 | 123.79 | 10.21 | 7.70 | 2.95 | 1.02 | 3.48 | 0.19 | 2.83 | 3.78 | 1.72 | 585.51 |
| `rep_adm_np01` | solve | 0.0012 | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | 1207.92 |
| `rep_adm_np04` | solve | 0.0010 | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | — ² | 773.32 |

¹ Absent: on `lap_*` at warmB the level-keyed Laplace cache is fully reused
(`op_keys_built_max=0`, `op_cache_size_max=2356`/`2886`), so the op-table
build scope never opens. C's metric globs `ct_*` only, so this does not reach
a target metric.
² Absent: the admissible replay (`action=Migrate` on every level,
`ilist_builds=1` throughout) never rebuilds the interaction list after setup;
`dn_build_ilist` at solve is the ~1 µs early-out.

`ilist_s3_instrumentation` is present in every config that builds, so the
baseline runs the dense-key path everywhere.

Spot checks against raw `CANOPY_TIMER` lines (warm-up `rep=0` excluded, median
of reps 1–3 of `max_s`): `ct_np01` warmB `ilist_s3_classify_pairs` reps
1.485264/1.484493/1.496549 s → 1485.26 ms; `lap_np04` warmB `dn_build_ilist`
0.592828/0.591333/0.583880 s → 591.33 ms; `ct_w16` warmB
`ilist_s4_op_table_build` 0.017048/0.017095/0.017035 s → 17.05 ms;
`rep_exact_np01` `REPLAY_MEDIAN ... key=ilist_s5_device_upload
median_max_s=5.383e-03` → 5.38 ms. All match the table.

### Step 3: baseline target metrics

| Opt | Metric | Baseline | Contributors (ms) |
|---|---|---:|---|
| A | `lap_*,ct_*:warmB:ilist_s3_instrumentation` | 6.093134e-03 s | all eight: lap 0.446, 0.406, 0.437, 0.759; ct 0.803, 1.002, 0.910, 1.331 |
| B | `lap_*,ct_*:warmB:dn_build_ilist` | 1.036713e+01 s | all eight (table, warmB rows) |
| C | `ct_*:warmB:ilist_s4_op_table_build` | 5.555147e-02 s | all four ct: 13.51, 12.78, 12.22, 17.05 |

A's metric is 0.06 % of B's and sub-millisecond per config: its percentage
change will be sensitive to noise. In the replay, where A is not measured,
the instrumentation is a larger share (`rep_exact_np01`: 9.63 of 12.37 ms of
merge, 3.9 % of stage 3).

### Step 4: M2L pair count and B's transfer estimate

`rep_*` pair counts (`m2l_pairs=`, `REPLAY_SETUP` value, then the range over
the 12 `REPLAY` lines): `rep_exact_np01` 8,025,660 (8,012,776–8,029,698);
`rep_exact_np04` the same figures; `rep_adm_np01`/`np04` 24,247,900 on setup
and every level. The np04 value equals the np01 value, so the field is the
global count, not per rank; per rank at np04 it is about a quarter
(~2.0M for `rep_exact`), the exact split is not logged.

Estimate of B's added transfers per build, $1.5\times$ `ilist_s5_device_upload`:

| config | state | upload (ms) | estimate (ms) | estimate / `dn_build_ilist` |
|---|---|---:|---:|---:|
| `rep_exact_np01` | solve | 5.38 | 8.07 | 2.1 % |
| `rep_exact_np04` | solve | 1.72 | 2.59 | 1.5 % |
| `lap_np01` | warmB | 61.49 | 92.24 | 3.8 % |
| `lap_np04` | warmB | 10.62 | 15.93 | 2.7 % |
| `lap_np16` | warmB | 3.35 | 5.02 | 2.2 % |
| `lap_w16` | warmB | 39.87 | 59.80 | 3.1 % |
| `ct_np01` | warmB | 56.87 | 85.30 | 3.5 % |
| `ct_np04` | warmB | 9.93 | 14.90 | 2.5 % |
| `ct_np16` | warmB | 3.06 | 4.59 | 2.0 % |
| `ct_w16` | warmB | 39.55 | 59.33 | 3.1 % |

`rep_adm_*` has no upload at solve (no rebuild), so no estimate. For
`rep_exact_np01` the measured upload implies
$8\,\text{B}\times 8.03\text{M}/5.38\,\text{ms}\approx 12\,\text{GB/s}$, and
B's 12 B/pair is ~96 MB per build. The scaling configs do not log a pair
count, so for them the formula above is the only estimate. This is the size
R3 is judged against: about 2–4 % of the build, against a classify shard of
51–77 % of it at warmB.

### Step 5: answers

**(a) Yes.** `(classify_shard + remap) / ilist_s3_classify_pairs` at warmB:
lap_np01 99.9 %, lap_np04 100.0 %, lap_np16 99.7 %, lap_w16 99.9 %, ct_np01
99.9 %, ct_np04 99.7 %, ct_np16 99.7 %, ct_w16 99.8 % (minimum 99.7 % ≥ 60 %).
The shard alone is 95–97 % of stage 3; the merge is ≤ 0.6 %. At cold the
ratio is 99.1–99.9 %. In the replay (`rep_exact_*`) it is 94.3–94.7 %, with
the merge 5.0–7.6 %.

**(b) Yes.** Stage 3 is the largest stage of `dn_build_ilist` in every
scaling config at warmB: share of the build 58.8, 69.6, 78.9, 53.7 % (lap
np01/np04/np16/w16), 60.4, 70.3, 76.3, 55.3 % (ct). Second is stage 1
(11.7–18.2 %), then stage 5 (4.8–16.3 %). At cold stage 3 is also largest
(49.2–76.1 %); the closest runner-up is stage 4 on `lap_np16` cold (33.9 %,
the first build of the Laplace op table). `rep_exact` at solve: 65.9 / 76.0 %.

**(c) No.** No `ct_*` `### CANOPY_SCALING end` line has
$0 < $ `op_keys_built_max` $<$ `op_cache_size_max` (52 lines per config,
checked every line). Per state, every config shows the same pattern: cold,
tsolve and warmB build all keys (`built = cache` = 6356 for ct_np01, 6081
ct_np04, 5827 ct_np16, 8108 ct_w16); warmA reuses all (`built=0`); maintain
and setup show `0/0` (cache evicted). No partial reuse exists for C to
extend. The `rep_*` logs do not report these fields, so (c) covers the
scaling configs only. (For reference, the `lap_*` end lines show no partial
reuse either: every rebuild after cold builds 0 keys against a full cache.)

### Observation: teardown segfault

`ct_np16`, `ct_w16`, `lap_np16` and `lap_w16` each end in
`flux-job: task(s) Segmentation fault` after their `### CANOPY_SCALING done`
line, and `runs/` holds 64 small `*.core` files from those launches (16 ranks
× 4 configs). All timer data precede the crash and are complete. Not
investigated; out of scope for this design. The four 16-rank configs are the
ones affected; no other log contains the segfault line.

**Affects:** none — 5(a) and 5(b) are yes, so T4's scope stands; all three
target metrics have a nonzero baseline in every config they sum.

## T1 review

**Verdict:** Passed
**Reviewed:** `de9323c^..de9323c` (touches only `tasks/opt-ilist-build-progress-log.md` and the T1 status/**Met.** lines of `tasks/opt-ilist-build.md`; no code)
**Evidence:** no job needed; the criterion is the log section. Recomputed on the
login node from the suite's own `/p/lustre5/stewartj/Canopy/opt_baseline/summary.csv`
(baseline job `f3pyUehLtCaK`, `COMMIT` `5c0363b`, job log ends `### suite status=0`):
all 300 cells of the step-2 table (20 config/state rows × 15 keys) match
`median_max_s` within rounding, and every `—` cell is a key absent from the CSV.
The three target metrics recompute to A 6.093134e-03 s, B 1.036713e+01 s,
C 5.555147e-02 s. 5(a): `(shard+remap)/s3` at warmB 99.7–100.0 % per config.
5(b): stage 3 share 53.7–78.9 %, stage 1 next (11.7–18.2 %). 5(c): the 208
`ct_*` `### CANOPY_SCALING end` lines hold only `built=0`, `built=cache`, or
`0/0`; no partial reuse. `rep_*` `m2l_pairs=` ranges, the segfault lines in the
four 16-rank logs and the 64 `*.core` files also match the section. No prompt
file `tasks/opt-ilist-build_T1.md` remains.

1. [follow-up] The teardown segfault after `### CANOPY_SCALING done` in
   `lap_np16`, `lap_w16`, `ct_np16`, `ct_w16` is a confirmed defect not fixed
   in this design; CLAUDE.md asks that such a defect be recorded under README
   "Known Issues". T1's **Fill in** is the log only, so it is not charged to T1;
   whether to record it (and whether it predates `5c0363b`'s maintain work) is
   for the user.

**Affects:** none

## T2

**Commits:** `0e34dc4` (`ilist-build A: read the dense path's demanded-key count off first_seen`)
**Jobs:** `f3pz6a6vGauD`, script `scripts/tuolumne/run_ctest_ilist_T2.flux`,
output `build-tuolumne/canopy-ctest-ilist-t2.f3pz6a6vGauD.log`. SERIAL
np 1-6 12/12 passed, HIP np 1-4 8/8 passed, `rc_serial=0 rc_hip=0`, at HEAD
`0e34dc4` with clean `src`/`tests`. The pass direction is
`testDenseKeyClassify`'s `EXPECT_EQ( hash_path.m2l_n_demanded_ops(),
dense_path.m2l_n_demanded_ops() )` (`tests/tstDownwardSweep.hpp:1652`), which
compares the hash-map set's count with the list-derived count. It runs in the
default stage and in the `"count cap"` (op-count cap) stage, in the
DownwardSweep binaries of both backends.

- The dense branch sets `_m2l_demand_saturated = first_seen.size() >
  demand_cap` and `_m2l_demanded_op_count = static_cast<int>( std::min(
  first_seen.size(), demand_cap ) )`, with `demand_cap =
  static_cast<std::size_t>( M2L_DEMAND_COUNT_CAP )`. Comparing in `size_t`
  avoids `-Wsign-compare`, and the cast to `int` is safe because the min is at
  most the cap. `n == cap` is not saturated, which matches the set: it inserts
  while `size < cap`, so the flag is raised only by a key after the cap-th.
  Saturation is checked by reading only. `M2L_DEMAND_COUNT_CAP` ($2^{20}$) is
  `static constexpr` and no test reaches it.
- The timer scope and the `#ifdef` guard are where they were. The comments are
  rewritten on the dense count, on `M2L_DEMAND_COUNT_CAP` (the hash-map path
  holds up to $2^{20}$ keys in a set, about 56 MB; the dense path reads the
  count off its merge list) and on `TIMER_ILIST_S3_INSTRUMENTATION`.
  `slot_key` is still used by the op admission loop.
- I configured `build-tuolumne/` for the first time with
  `../run_cmake_tuolumne.sh` (profiling on, level 2) and built only the four
  exit-criterion targets. The only build warnings are 4
  `-Wpass-failed` HIP occupancy notes on `run_m2l_fallback_at_depth` kernels,
  none from this change.
- The step was interrupted once: the loop guard blocked `spack env activate`
  until the policy allowed it. There was no other deviation from the Do steps.
- Design doc: I reworded the T2 exit criterion's "including under the count cap"
  clause. It now says the count is compared under the op-count cap, and that
  saturation is verified by reading.

**Affects:** none. T4 reads A's count as
`min( n_distinct, M2L_DEMAND_COUNT_CAP )` from the merge list, as this change
does.

## T2 review

**Verdict:** Passed
**Reviewed:** `0e34dc4^..0e34dc4` (`src/Canopy_DownwardSweep.hpp`, `src/Canopy_Profiling.hpp`; the following `9868f64` touches only `tasks/` and the job script)
**Evidence:** implementing session's job `f3pz6a6vGauD`, output read —
`scripts/tuolumne/run_ctest_ilist_T2.flux`, output
`build-tuolumne/canopy-ctest-ilist-t2.f3pz6a6vGauD.log`; flux `COMPLETED`,
return code 0, queue wait 3 s, run time 3.6 min. Provenance: echoed HEAD
`0e34dc4`, `git status --porcelain -- src tests` empty, the four binaries
built 14:22–14:28 from sources last modified 14:17, and `build-tuolumne/`
has `Canopy_ENABLE_PROFILING=ON` (level 2), so `CANOPY_ENABLE_PROFILING` is
defined and `m2l_n_demanded_ops()` is a real count, not −1 on both sides.
SERIAL np 1–6 12/12 and HIP np 1–4 8/8 passed under the anchored regexes,
`rc_serial=0 rc_hip=0`. The failure direction is the
`EXPECT_EQ( hash_path.m2l_n_demanded_ops(), dense_path.m2l_n_demanded_ops() )`
in `tests/tstDownwardSweep.hpp:1652`, run in the default and `"count cap"`
stages; saturation (unreachable by tests) verified by reading: `first_seen`
gets one entry per slot (the single CAS that replaces the 0 pushes it), one
slot per canonical key, so its size is the set's size before capping;
`n > cap` raises the flag exactly when the set would have refused a key.
Mechanical checks (`review_checks.py`) found no candidates. **Removes:** the
dense branch's set and `reserve` are gone; `git grep unordered_set` in the
file hits only the include, the cap comment and the hash-map branch
(`:2093`); `S3_PER_THREAD_KEYMAP_RESERVE` and `slot_key` keep other users.
Timer key names unchanged. No prompt file `tasks/opt-ilist-build_T2.md` remains.

1. [nit] `scripts/tuolumne/run_ctest_ilist_T2.flux` landed in the
   `ilist-build docs:` commit `9868f64`. It is not optimization code, so the
   revert-unit convention is unaffected; accepted.
2. [nit] The design doc's Current state still says "The demanded-key set is
   built in both merges (`:2091-2118`, `:2440-2451`)"; after T2 only the
   hash-map merge builds it. Cosmetic; for the next doc touch.

**Affects:** none

## T3

**Commits:** `11cb2a8` (`ilist-build B: flat per-target and per-pair arrays for the interaction-list build`); docs and the job script in the following `ilist-build docs:` commit.
**Jobs:** `f3pzMggtR6dM`, script `scripts/tuolumne/run_ctest_ilist_T3.flux`,
output `build-tuolumne/canopy-ctest-ilist-t3.f3pzMggtR6dM.log`. Flux exit 0;
echoed HEAD `11cb2a8`, `git status --porcelain -- src tests` empty. SERIAL
np 1-6 30/30 passed, HIP np 1-4 20/20 passed, `rc_serial=0 rc_hip=0`. The
direction shown: `LaplaceSolve.bitForBitArtifacts` passed, so the committed
CSR and op-index hashes are unchanged. It runs on `Kokkos::Serial` at np 1-2
only and skips itself on HIP and at np >= 3 (`tests/tstLaplaceSolve.hpp:1211-1223`).
On HIP, the evidence that the output is unchanged is
`DownwardSweepCaching.denseKeyClassify{Laplace,CartesianTaylor}`, which compares
the dense path with the hash-map path. Both now read the same flat arrays.
ctest prints gtest output only on failure, so the log shows binary-level passes.

- Stage 1 builds a `TargetRecord{ depth, target_idx, target_key, shared,
  const PlanSources* sources }` per kept target. `PlanSources` is the plan
  map's `mapped_type`. Stage 2 sorts the records with the unchanged (depth,
  `target_idx`) comparator. Then a second `TIMER_ILIST_S1_COLLECT_ENTRIES`
  scope fills the per-target arrays, the prefix sum, and the pair arrays.
  The pair arrays are filled by `Kokkos::parallel_for( "ilist_s1_fill_pairs" )`
  on `DefaultHostExecutionSpace`, followed by a fence. **Departure:** stage 1's
  timer is opened twice, before and after the S2 sort, because the offsets
  and pair fill need the sorted order. `Profiling::accumulate` sums scopes by
  key, so the key name and nesting are unchanged.
- New members (`src/Canopy_DownwardSweep.hpp:869-890`):
  `Kokkos::View<MortonKey*, memory_space> _s3_entry_key` (`"ilist_s3_entry_key"`),
  `Kokkos::View<int*, memory_space> _s3_entry_depth` (`"ilist_s3_entry_depth"`),
  `Kokkos::View<int*, memory_space> _s3_entry_offset` (`"ilist_s3_entry_offset"`,
  $n_{\text{entries}} + 1$ used),
  `Kokkos::View<MortonKey*, memory_space> _s3_pair_source_key`
  (`"ilist_s3_pair_source_key"`). Each has a `host_mirror_type` mirror,
  `_s3_entry_key_h`, `_s3_entry_depth_h`, `_s3_entry_offset_h` and
  `_s3_pair_source_key_h`. Host `std::vector` members are
  `_s3_entry_target_idx` (int), `_s3_entry_shared` (unsigned char) and
  `_s3_pair_source` (int). A local generic `grow` lambda reallocates a View
  only when the build needs more than its extent, to
  `max( n, 2 * extent )`, and re-creates the mirror. Nothing is copied to the
  device; that upload is T4's job. The `TopologyChange::Changed` branch of
  `setup()` does not drop them. They are scratch that each build overwrites,
  kept only for their capacity.
- Decisions from the prompt, applied as given:
  - stage 5's `CsrTargetEntry` is renamed `CsrTarget`;
  - every comment naming `pair_target_depth`, `pair_target_is_shared` or
    `pair_target` was rewritten (the fallback-breakdown member comment, the
    hash-map remap comment, and the stage-5 header);
  - `pair_op_idx` stays a per-pair host `std::vector<int>`;
  - both remaps' profiling breakdowns loop over each thread's entries
    (`entry_begin[t]` to `entry_begin[t+1]`), reading `entry_depth` once per
    entry, then over that entry's pairs;
  - the per-entry `tci` gather is gone from the dense classify; in the
    hash-map classify it remains only under `CANOPY_ENABLE_DEBUG`, for the FP
    side-by-side check, which needs `tci.center`;
  - the fallback table walks targets in entry order and each target's pair
    range, skipping a target whose depth is outside $[0, \text{max depth}]$.
    This gives the same per-depth slot order as the per-pair walk.
- Stage 3 keeps a function-local `entry_begin`, a lower_bound over the
  stage-1 offsets. The per-entry offset recomputation is gone. Stage 5 reads
  `entry_shared` for the partition, as the T3 Do step says.
- Build: I built the ten targets on the login node. The only warnings are HIP
  `-Wpass-failed` occupancy notes on untouched device kernels:
  `DownwardSweep::run_m2l_fallback_at_depth` (5) and
  `UpwardSweep::run_m2m_at_depth` (3). This change edits host code only.
  T2's four-target build reported 4 notes of the first kind. Of the 8 here,
  the 4 notes beyond that 4 come from the three extra HIP stems; I did not
  rebuild the base commit to compare counts. One header edit (`PlanSources`
  as `mapped_type`) landed while the first build ran, so I deleted the
  DownwardSweep SERIAL object and rebuilt it. That binary's 15:01 mtime is in
  the job's provenance. clang-tidy was not run: there is no
  `build-tuolumne/compile_commands.json` and no `.clang-tidy`.
- Design doc: I updated the T3 entry's line references to the code after
  this change, and replaced the `invalidate` mention with the
  `TopologyChange::Changed` branch of `setup()`. I fixed the Current state
  sentence on the demanded-key set: only the hash-map merge builds it.
- SERIAL stem runtimes, np 1-6 in seconds, for T4's **R8** comparison:
  - CartesianTaylorSolve: 107.21, 58.28, 46.36, 36.67, 33.39, 30.72
  - DownwardSweep: 8.95, 9.78, 9.47, 10.46, 11.35, 12.31
  - FarFieldContract: 3.87, 4.25, 5.23, 6.33, 7.24, 8.07
  - LaplaceSolve: 8.23, 7.83, 7.90, 8.51, 9.21, 10.11
  - MultiSolve: 11.11, 12.16, 17.32, 19.00, 24.90, 24.98
  - Total SERIAL time: 571.28 s.
- HIP stem runtimes, np 1-4 in seconds:
  - CartesianTaylorSolve: 18.18, 14.74, 14.71, 14.86
  - DownwardSweep: 6.91, 8.66, 10.29, 11.60
  - FarFieldContract: 4.02, 4.50, 5.49, 6.68
  - LaplaceSolve: 6.66, 7.68, 8.61, 9.64
  - MultiSolve: 8.99, 12.09, 15.11, 19.27
  - Total HIP time: 208.75 s.

**Affects:** T4. Its entry names the per-target arrays generically. The
members are `_s3_entry_key`, `_s3_entry_depth`, `_s3_entry_offset` and
`_s3_pair_source_key`, with `_h` host mirrors. Inside
`build_interaction_list_device` they have the local aliases `entry_key`,
`entry_depth`, `entry_pair_offset` and `pair_source_key`, which are host-mirror
copies. T4's kernels must capture the device Views, not these aliases.

## T3 review

**Verdict:** Passed
**Reviewed:** `11cb2a8^..11cb2a8` (`src/Canopy_DownwardSweep.hpp` only; the following `7d3c02c` touches `tasks/` and the job script)
**Evidence:** implementing session's job `f3pzMggtR6dM`, output read —
`scripts/tuolumne/run_ctest_ilist_T3.flux`, output
`build-tuolumne/canopy-ctest-ilist-t3.f3pzMggtR6dM.log`; flux `COMPLETED`,
return code 0, queue wait 7.3 min (submit 15:02:01, start 15:09:19), run time
13.6 min. Provenance: echoed HEAD `11cb2a8` (code commit; `7d3c02c` after it
touches no code). `src/Canopy_DownwardSweep.hpp` was last modified 14:38:56;
nine test objects finished compiling 14:41–14:59 and the DownwardSweep SERIAL
object at 15:01:52, after the log's recorded rebuild. The LaplaceSolve SERIAL
object (finished 14:41:35) may have started before the last edit, but that
edit introduced `PlanSources` as an alias of the plan map's `mapped_type`, a
type-identical spelling, so generated code is unaffected. SERIAL np 1–6 30/30
and HIP np 1–4 20/20 passed under the anchored five-stem regexes,
`rc_serial=0 rc_hip=0`, with the profiling build. Directions: the failure
direction is `LaplaceSolve.bitForBitArtifacts` (committed CSR / op-index
hashes, Serial np 1–2) and `DownwardSweepCaching.denseKeyClassify*` (dense vs
hash-map, both backends); both passed, so pair order, op_idx and fallback
slices are unchanged. By reading: the fallback table now walks entries then
each entry's pairs, which visits pairs in the same increasing-`p` order as the
old per-pair walk, so per-depth slot order is identical; the hash-map and
dense remaps' per-thread pair ranges equal the old
`entry_pair_offset[entry_begin[t]]..[t+1]` ranges; the profiling depth test
reads `entry_depth` with the same bounds. Mechanical checks: one K4 candidate
(`create_mirror_view` inside the `grow` lambda, `:1779`) runs only on capacity
growth, by design; S4 hits for the removed names are none in code.
**Removes:** `git grep` finds no `TargetEntry`, `CsrTargetEntry`,
`pair_target_depth`, `pair_target_is_shared`, per-pair `pair_target`, or
`entries`/`e.sources`/`source_keys` in the sweep; the stage-3 offset
recomputation is gone (`entry_begin` is a `lower_bound` over the stage-1
offsets). The second `TIMER_ILIST_S1_COLLECT_ENTRIES` scope is a recorded
departure and keeps the key name. No prompt file `tasks/opt-ilist-build_T3.md`
remains.

1. [nit] `src/Canopy_DownwardSweep.hpp:869-875` — the member comment says the
   Views "are filled through their host mirrors", but in this commit nothing
   copies the mirrors to `memory_space`, so on HIP the device Views hold no
   data. Rule: comments describe the code as it is. T4 adds the upload;
   rewrite the sentence then (the mirrors are filled and uploaded once per
   build).
2. [nit] `scripts/tuolumne/run_ctest_ilist_T3.flux` landed in the
   `ilist-build docs:` commit `7d3c02c`, as in T2. Not optimization code, so
   the revert-unit convention is unaffected; accepted.

**Affects:** T4 — nit 1: when it adds the per-target / `pair_source_key`
upload, make the member comment at `:869-875` state it.

## T4

**Commits:** `134a1c0` (`ilist-build B: dense classify, compaction and remap in execution_space`), `e9943b4` (`ilist-build B: per-reason fallback breakdown as scalar reductions`); docs and the job script in the following `ilist-build docs:` commit.
**Jobs:** `f3q97fsXS1Lj`, script `scripts/tuolumne/run_ctest_ilist_T4.flux`,
output `build-tuolumne/canopy-ctest-ilist-t4.f3q97fsXS1Lj.log`. Flux exit 0
(queued 09:36, ran 09:44–09:56); echoed HEAD `e9943b4`,
`git status --porcelain -- src tests` empty. SERIAL np 1-6 30/30 passed, HIP
np 1-4 20/20 passed, `rc_serial=0 rc_hip=0`. The direction shown: on HIP,
`DownwardSweepCaching.denseKeyClassify{Laplace,CartesianTaylor}` compare the
device dense path with the host hash-map path (CSRs, per-pair canonical keys,
op table column for column, fallback counts, demanded count, per-reason
breakdown) in the "default cap", "rebuild on the same table" and "count cap"
stages, and pass. Both directions are live: the first run (below) failed
exactly these comparisons on a breakdown counter.
Earlier job `f3q8tptvheK9` (same script, HEAD `134a1c0`, output
`build-tuolumne/canopy-ctest-ilist-t4.f3q8tptvheK9.log`) exited 1: SERIAL
30/30, HIP 12/20. All 8 HIP failures were `m2l_n_fallback_pairs_count_cap()`
(`denseKeyClassify*` at `tests/tstDownwardSweep.hpp:1659`, and
`LaplaceSolve.m2lFallbackReasonBreakdown` at `tests/tstLaplaceSolve.hpp:2307`),
where the dense path reported about half the hash-map count (264 vs 505 at
np 1). The CSRs, per-pair keys, op tables and total fallback counts matched.

- Decisions from the prompt, applied as given:
  - `pair_op_idx` is the member View `_s3_pair_op_idx` (`"ilist_s3_pair_op_idx"`,
    `memory_space`) with a `create_mirror_view` mirror `_s3_pair_op_idx_h`,
    grown by doubling before stage 3. The local `pair_op_idx` is that mirror:
    the hash-map branch writes it, the dense branch fills it with one
    device→host copy, stage 5 reads it. `pair_op_idx[p]` became
    `pair_op_idx( p )` throughout. The −1 initialisation of the old vector is
    gone; both branches write every pair.
  - The slot table's empty value is `INT_MAX`. The classify lowers a slot with
    `Kokkos::atomic_min` only after a plain load shows `table( slot ) > p`.
    The remap's first kernel sets `table( distinct( i ) ) = i < cap ? i : -1`,
    the reset kernel returns every slot in `distinct` to `INT_MAX`.
  - A's count is `min( n_distinct, M2L_DEMAND_COUNT_CAP )`, saturated when
    `n_distinct > M2L_DEMAND_COUNT_CAP`, compared in `size_t`, inside the
    `TIMER_ILIST_S3_INSTRUMENTATION` scope under `#ifdef CANOPY_ENABLE_PROFILING`.
  - The hash-map branch keeps its `DefaultHostExecutionSpace` threads.
    `nthreads` and `entry_begin` moved inside it, since the dense branch no
    longer uses them; that branch's computation is unchanged.
- **Departure (the fix in `e9943b4`):** the Do step and Approach §B step 4
  name a team reduction for the profiling breakdown. `134a1c0` wrote it as a
  `TeamPolicy` `parallel_reduce` with three combined reducers, a nested
  two-value `TeamThreadRange` reduction and a `single( PerTeam )` add. It was
  correct on Serial and under-counted on HIP; I did not isolate which part.
  `e9943b4` writes `pair_op_idx` in one `RangePolicy` kernel over pairs in
  every build, and under profiling runs one scalar `RangePolicy`
  `parallel_reduce` over targets per reason (dropped, range guard, count cap),
  each walking its target's pair range. Approach §B step 4 now says this.
  Profiling-only cost: three extra light kernels in `ilist_s3_remap`.
- Other implementation choices:
  - Stage 1's `grow` lambda is hoisted above the stage-1 scope and split into
    `grow_view` (no mirror) and `grow` (re-creates the mirror on growth), so
    stage 3 reuses it.
  - `_s3_distinct` is grown to `min( n_pairs, n_slots )`, an upper bound on
    $n_{\text{distinct}}$, so the scan needs no count pass first.
  - `_s3_key_outside` is a rank-0 `View<int, memory_space>` with a host mirror,
    allocated once, zeroed (a fill, not a transfer) at each dense build.
  - The slot table is reallocated `WithoutInitializing` when `n_slots`
    changes and filled with `deep_copy( table, INT_MAX )` whenever the dirty
    flag is set; reallocation sets the flag. The flag is set again just
    before the classify scope and cleared after the remap scope, whose last
    statement is the `pair_op_idx` copy down (which fences).
  - `set_dense_key_classify( false )` releases the slot table, `_s3_pair_slot`,
    `_s3_distinct` (and mirror) and `_s3_key_outside` (and mirror), and clears
    the flag. `_s3_pair_op_idx` is kept: the hash-map branch uses it.
  - Admission: `n_admitted = max( 0, min( n_distinct, effective_op_cap ) )`
    keys get columns `0..n_admitted-1` from `slot_key( distinct_h( i ) )`; the
    overflow warning prints once when `n_distinct > n_admitted`. Same order and
    the same op index as the serial loop it replaces.
  - `#include <atomic>` is removed; `<memory>` stays (other users).
  - Design doc: line references in the T4 entry and Approach §B updated to
    the code after this change, and the Current state bullets on
    `decode_morton`, `canonicalize_key`, stage 1, stage 3 and the demanded
    count rewritten (the first two were also stale, beyond the prompt's list).
  - The rebuild after the fix ran the SERIAL and HIP target sets as two
    concurrent `make -j 8` invocations of five targets each; still only the
    ten exit-criterion targets.
- Final kernel and View layout of the dense branch (all in `execution_space`):
  - Members in `memory_space`: `_s3_slot_table` (`"ilist_s3_slot_table"`,
    $n_{\text{slots}}$ ints), `_s3_pair_slot` (`"ilist_s3_pair_slot"`),
    `_s3_distinct` + `_h` (`"ilist_s3_distinct"`), `_s3_key_outside` + `_h`
    (`"ilist_s3_key_outside"`), `_s3_pair_op_idx` + `_h`
    (`"ilist_s3_pair_op_idx"`), plus T3's four Views.
  - `ilist_s3_classify_shard`: upload (subviews of the used prefixes) of
    `_s3_entry_key`, `_s3_entry_depth`, `_s3_entry_offset` ($n_{\text{entries}}+1$),
    `_s3_pair_source_key`; kernel `"ilist_s3_classify_device"`,
    `TeamPolicy( n_entries, AUTO )` with `TeamThreadRange` over the target's
    pairs; copy of the key-outside flag down (ends the scope). The
    `std::logic_error` is thrown on the host right after.
  - `ilist_s3_merge`: `parallel_scan` `"ilist_s3_compact"` over pairs into
    `_s3_distinct`, returning $n_{\text{distinct}}$; copy of the first
    $n_{\text{distinct}}$ entries down; A's count; `ops`; trailing fence.
  - `ilist_s3_remap`: `"ilist_s3_remap_slots"`, `"ilist_s3_remap_pairs"`,
    under profiling three `"ilist_s3_remap_breakdown"` reductions,
    `"ilist_s3_reset_slots"`, then the `pair_op_idx` copy down.
  - Kernels capture only local copies (`max_depth`, `key_offset_max`,
    `key_dd_max`, `n_off`, `n_lvl`, `n_dd`, `needs_dd`, `op_cap`, the device
    View handles); `Kokkos::abs` replaces `std::abs`.
- SERIAL stem runtimes, np 1-6 in seconds, T4 (T3 in parentheses), for **R8**:
  - CartesianTaylorSolve: 106.38, 56.83, 42.39, 35.19, 32.69, 28.39 (107.21, 58.28, 46.36, 36.67, 33.39, 30.72)
  - DownwardSweep: 6.26, 7.49, 8.89, 9.86, 10.67, 11.70 (8.95, 9.78, 9.47, 10.46, 11.35, 12.31)
  - FarFieldContract: 3.24, 3.80, 4.79, 5.55, 6.63, 7.48 (3.87, 4.25, 5.23, 6.33, 7.24, 8.07)
  - LaplaceSolve: 7.87, 7.14, 7.46, 7.98, 8.63, 9.44 (8.23, 7.83, 7.90, 8.51, 9.21, 10.11)
  - MultiSolve: 9.12, 10.35, 15.06, 16.77, 22.04, 22.20 (11.11, 12.16, 17.32, 19.00, 24.90, 24.98)
  - Total SERIAL: 532.29 s (571.28 s). **R8** did not present at test scale:
    no stem slowed. The tests' trees are small, so the single-threaded
    `Kokkos::Serial` classify is not visible; this says nothing about the
    suite sizes.
- HIP stem runtimes, np 1-4 in seconds, T4 (T3):
  - CartesianTaylorSolve: 17.25, 13.71, 13.64, 13.74 (18.18, 14.74, 14.71, 14.86)
  - DownwardSweep: 6.24, 7.96, 9.43, 10.75 (6.91, 8.66, 10.29, 11.60)
  - FarFieldContract: 3.41, 3.87, 4.88, 5.83 (4.02, 4.50, 5.49, 6.68)
  - LaplaceSolve: 6.15, 6.95, 8.02, 9.02 (6.66, 7.68, 8.61, 9.64)
  - MultiSolve: 8.74, 11.35, 14.56, 17.68 (8.99, 12.09, 15.11, 19.27)
  - Total HIP: 193.18 s (208.75 s). Whole-test times only; the stage-3
    timers are T6j's to measure, so nothing here bears on **R1** yet.
- Optimization opportunities, for the user to decide on (not added to README):
  - The three profiling breakdown reductions could be one pass with a custom
    three-field reduction type, once a multi-value reduction is shown correct
    on HIP.
  - The `"ilist_s3_remap_slots"` and `"ilist_s3_reset_slots"` kernels each
    launch over $n_{\text{distinct}}$ (~$10^4$) and could be folded into the
    neighbouring kernels if launch latency shows in `ilist_s3_remap`.
  - The hash-map branch still fills `_s3_pair_op_idx_h` on the host; on HIP it
    never needs the device View, which it keeps allocated.

**Affects:** none. T5 edits stage 4 and the cache only; T6 should read
`ilist_s3_remap` on profiling builds knowing it includes the three breakdown
reductions.

## T4 review

**Verdict:** Passed
**Reviewed:** `134a1c0^..e9943b4` (`134a1c0`, `e9943b4`: `src/Canopy_DownwardSweep.hpp`, `src/Canopy_CartesianTaylorBasis.hpp`, `src/Canopy_LaplaceKernel.hpp`, `src/Canopy_Solver.hpp`, `tests/CanopyTest_MonopoleBasis.hpp`, `tests/tstFarFieldContract.hpp`, `tests/tstDownwardSweep.hpp` (one comment), `README.md`; the following `1b751ad` touches only `tasks/` and the job script)
**Evidence:** implementing session's job `f3q97fsXS1Lj`, output read —
`scripts/tuolumne/run_ctest_ilist_T4.flux`, output
`build-tuolumne/canopy-ctest-ilist-t4.f3q97fsXS1Lj.log`; flux `COMPLETED`,
return code 0, queue wait 7.9 min (submit 09:36:16, start 09:44:10), run time
12.4 min. Provenance: echoed HEAD `e9943b4` (last code commit),
`git status --porcelain -- src tests` printed nothing; every changed source was
last modified by 09:21:50 and the ten binaries are stamped 09:23–09:36, so
all were built from the reviewed tree. SERIAL np 1–6 30/30 and HIP np 1–4
20/20 passed under the anchored five-stem regexes, `rc_serial=0 rc_hip=0`,
profiling build. Directions: on HIP `DownwardSweepCaching.denseKeyClassify*`
compares the device dense path against the host hash-map path ("default cap",
"rebuild on the same table", "count cap") and passed; the failure direction is
shown live by the earlier job `f3q8tptvheK9` at `134a1c0`, which failed 8 HIP
tests on exactly those comparisons (the count-cap breakdown counter) before
`e9943b4`. `LaplaceSolve.bitForBitArtifacts` passed on Serial.
By reading: the classify kernel reproduces the hash-map branch's arithmetic,
range guards and slot encoding; slots are written only by `atomic_min` (after
a plain-load test) during the classify and by per-distinct-slot writes after;
the scan selects `table( pair_slot( p ) ) == p` in increasing `p`, i.e.
first-occurrence order, and admission takes the first
`min( n_distinct, effective_op_cap )`; the per-reason breakdown matches the
hash-map remap's depth-first classification. Every kernel captures local
copies only (`[&]` at `:2443` is the nested `TeamThreadRange` lambda inside a
`KOKKOS_LAMBDA`, by design). Each stage-3 sub-timer ends in a host copy or a
fence. Per build: four uploads (entry key/depth/offset, pair source key), and
downloads of the key-outside flag, the distinct prefix and `pair_op_idx`, as
the design says. The dirty flag is set before the classify and cleared after
the reset. Timer keys unchanged (`src/Canopy_Profiling.hpp` untouched); the
diff adds no `KOKKOS_ENABLE_(HIP|CUDA|SYCL)` or `MPI_`. The T3 review's nit 1
(member comment on the upload) is resolved.
**Removes:** `git grep` over `src tests README.md` finds no `_s3_key_slots`,
`_s3_thread_new_slots`, `ilist_s3_classify_dense`, `ilist_s3_remap_dense`,
`std::atomic` or `#include <atomic>`; `first_seen` is gone; no "Host-only" claim
remains in the four `canonicalize_key` files. `S3_PER_THREAD_KEYMAP_RESERVE`
keeps hash-map users. **R8:** SERIAL runtimes are recorded in the T4 section;
no stem slowed. No prompt file `tasks/opt-ilist-build_T4.md` remains.
Mechanical checks: one K2 candidate (dismissed above), K4 candidates are the
designed transfers and capacity-growth mirrors, the S2 candidate is prose.

1. [nit] `src/Canopy_DownwardSweep.hpp:33` — `#include <memory>` has no user in
   the file now: it came in with `<atomic>` for the removed
   `std::unique_ptr<std::atomic<int>[]> _s3_key_slots`, and nothing else in the
   file uses `<memory>`. The T4 log's "`<memory>` stays (other users)" is
   inaccurate. Rule: stale code made dead by the diff; harmless, and not in
   **Removes**. Drop it at the next touch of the file's includes.
2. [nit] `scripts/tuolumne/run_ctest_ilist_T4.flux` landed in the
   `ilist-build docs:` commit `1b751ad`, as in T2 and T3; not optimization
   code, so the revert-unit convention is unaffected; accepted.

**Affects:** none

## T5

**Commits:** `802d863` (`ilist-build C: key the M2L operator cache on the physical width`); `e62800b` (`ilist-build B: drop the unused #include <memory>`, the T4 review's nit 1, kept apart so a revert of C does not touch it); docs, both job scripts and this section in the following `ilist-build docs:` commit.
**Jobs:**
- `f3q9a8iZKMGT`, script `scripts/tuolumne/run_ctest_ilist_T5.flux`, output
  `build-tuolumne/canopy-ctest-ilist-t5.f3q9a8iZKMGT.log`. The exit criterion.
  Flux exit 0 (queued 10:34, ran 10:38–10:52); echoed HEAD `802d863`,
  `git status --porcelain -- src tests` empty, binaries 10:13–10:34 (after the
  10:09 commit and the restore of the temporary break below). SERIAL np 1-6
  30/30, HIP np 1-4 20/20, `rc_serial=0 rc_hip=0`. Shows the pass direction:
  every retention arm reuses or rebuilds as expected and matches a fresh sweep
  bit for bit; `CartesianTaylorSolve.operatorCacheAcrossDrift*` passes.
- `f3q9PW4SMcQF`, script `scripts/tuolumne/run_ilist_T5_failure_direction.flux`,
  output `build-tuolumne/canopy-ilist-t5-faildir.f3q9PW4SMcQF.log`, binary
  `build-tuolumne/t5_failure_direction/Canopy_Test_DownwardSweep_MPI_SERIAL_broken`.
  The failure direction. Flux exit 0 by design; the test itself failed at np 1
  and np 2 (`rc_all=1`).

- Decisions from the prompt, applied as given:
  - C++17, so `unit_w_bits` comes from `std::memcpy` of the `double` into a
    `std::uint64_t` (`<cstring>`); `<cmath>` added for `std::frexp`, and
    `<cstdint>` made explicit.
  - `M2LCacheKey{ unit_w_bits, dd, ii, jj, kk }`, no `max_d`; `unit_w_bits`
    is 0 when `!KernelType::key_needs_level`. `ops`, `_m2l_realized_keys` and
    the table stay `M2LKey`. The helper `_m2l_cache_key( key, unit_w )` serves
    4a's `find`, 4a's `emplace` and both 4b lookups. It reads
    `unit_w.at( max_d )`, so an out-of-range level throws rather than reading
    past the array.
  - `unit_w` is computed once before 4a whenever `n_unique_ops > 0`, outside
    the `ilist_s4_op_table_build` scope, which still opens only when keys are
    missing.
  - `_evict_m2l_ops_off_ladder( double w_root )`: a column survives iff its
    width's `frexp` mantissa equals `w_root`'s and the width is `<= w_root`.
    None survive → `clear_m2l_op_cache()`; all survive → nothing; otherwise one
    `deep_copy` per contiguous run of survivors into a fresh `"m2l_op_cache"`
    host View of the same extents, columns `0..n_survivors-1` in old order,
    rebuilt index, `_m2l_op_cache_size = n_survivors`,
    `_m2l_op_cache_device_size = 0` with the device allocation left in place.
    `_m2l_op_keys_built` is not touched.
  - `set_root_half_width` keeps its early return. For a `key_needs_level`
    basis it evicts and marks the list dirty; a level-blind basis is unchanged.
  - Test: `enum class Expect { Retained, Rebuilt, Partial }` replaces
    `expect_retained`. Arms: in-octave knob on (Retained), in-octave knob off
    (Rebuilt: `w1 != w2`, mantissas differ, `inc == unique2`), cross-octave-up
    and cross-octave-down (Partial: `w1 != w2`, equal mantissas,
    `inc <= unique2` per rank, `MPI_Allreduce` sums with `inc_sum < unique2_sum`).
    The down arm rebuilds with the 0.75 builder before the first solve and with
    `fix.builder` before the second. Every arm builds a fresh sweep set up as
    `hash_path` in `testDenseKeyClassify` and asserts
    `countOpTableMismatches( fresh, fix.downward ) == 0`. The header comment is
    rewritten; the `[b2-retain]` line also prints `cache_size`.
  - README: only the `quantize_root_half_width` row (`:61`). The Future
    Optimizations entries are left to T6.
- **Departure, 4a deduplicates cache keys.** `ops` is distinct as `M2LKey`s,
  but two of them share an `M2LCacheKey` when two levels share a width. That
  happens only when `unit_w` is all zero (a sweep never given a root width,
  for example the `MonopoleBasis` tests, which declare `key_needs_level = true`
  and whose operator ignores the level). Without dedup, both keys would be
  built into separate columns and the second `emplace` would leave an
  unindexed column. `collect_missing` skips a cache key already pending; the
  overflow path re-runs it after the clear instead of `missing = ops`. On such
  a sweep the cache holds one column per shared width and
  `m2l_op_keys_built_count()` counts those. No test reads it for that basis.
  Positive widths are distinct per level, so nothing else changes.
- **Departure, failure direction shown differently from the prompt's
  suggestion.** An early `return` in `_evict_m2l_ops_off_ladder` alone cannot
  fail the test. The width is in the key, so a column kept at the wrong width
  is never looked up; it only takes cache space. The correctness argument
  (**R5**) rests on the key, and eviction is a capacity policy. I broke both
  together: the key carried `max_d` instead of the width bits, and eviction
  returned at once. That is exactly the R5 defect (level-keyed cache, no clear).
  I built `Canopy_Test_DownwardSweep_MPI_SERIAL`, copied it aside, restored the
  source (`git status` clean) and ran job `f3q9PW4SMcQF` at np 1 and 2:
  - in-octave knob off: `inc` 14 vs `unique2` 46 (np 1); 6 vs 7 and 31 vs 33
    (np 2);
  - fresh-sweep `memcmp`: 32 mismatched columns (np 1); 2 and 1 (np 2);
  - cross-octave up and down: `inc_sum == unique2_sum` (158, 242), since with
    a level key an octave shift moves every key to a different `max_d`;
  - in-octave knob on passed, as it should (same widths).
- Other implementation choices:
  - `_m2l_op_cache_device` comment: columns change only through a clear or an
    eviction, and both reset `_m2l_op_cache_device_size`.
  - Comments rewritten in the present tense: `set_root_half_width`,
    the persistent-cache block, `_m2l_op_cache_index`, `clear_m2l_op_cache`
    (callers are `set_m2l_kernel_params` and `_evict_m2l_ops_off_ladder`), the
    stage-4 header, `CartesianTaylorBasis::key_needs_level`, and the
    `build_m2l_operators` contracts in `CartesianTaylorBasis` (a new paragraph:
    `max_d` is read only as `unit_w[max_d]`) and `LaplaceKernel` (a
    `key_needs_level` basis must depend on `max_d` only through
    `unit_w[max_d]`).
  - `tests/tstCartesianTaylorSolve.hpp`, comments only: the three the prompt
    names (`:114`, `:219`, `:1301`) plus two more making the same "any change
    empties the cache" claim (`:640-648`, `:682`). Each now says the setter
    evicts columns off the new width ladder, which on these trajectories
    (non-power-of-two drift) is every column. No test code changed.
  - Design doc: line references in the T5 entry, Approach §C and the
    Current state bullets on stage 4 and `set_root_half_width` updated to the
    post-change code (the test is `:2436-2606`; the prompt's `:2425` start
    was the end of the previous test).
- Survivor counts per arm: not available from the passing run, since ctest
  prints gtest output only on failure. The broken run's `cache_size` column
  shows its own (wrong) behaviour only.
- SERIAL stem runtimes, np 1-6 in seconds, T5 (T4 in parentheses):
  - CartesianTaylorSolve: 108.97, 58.76, 43.88, 36.64, 34.08, 29.87 (106.38, 56.83, 42.39, 35.19, 32.69, 28.39)
  - DownwardSweep: 7.17, 8.48, 10.04, 10.92, 11.82, 12.98 (6.26, 7.49, 8.89, 9.86, 10.67, 11.70)
  - FarFieldContract: 3.90, 4.32, 5.39, 6.67, 7.45, 8.50 (3.24, 3.80, 4.79, 5.55, 6.63, 7.48)
  - LaplaceSolve: 8.42, 7.82, 8.21, 8.72, 9.48, 10.53 (7.87, 7.14, 7.46, 7.98, 8.63, 9.44)
  - MultiSolve: 11.24, 12.98, 18.94, 20.44, 26.81, 27.62 (9.12, 10.35, 15.06, 16.77, 22.04, 22.20)
  - Total SERIAL: 581.14 s (532.29 s). Every stem is a few percent slower,
    including stems C does not touch (FarFieldContract, LaplaceSolve, Laplace
    caches are level-blind and their path is unchanged except one empty
    `unit_w` vector per build), which points at node-to-node variation (this
    run on `tuolumne1023`). DownwardSweep also gained the extra arm and four
    fresh sweeps.
- HIP stem runtimes, np 1-4 in seconds, T5 (T4):
  - CartesianTaylorSolve: 18.62, 15.03, 15.18, 15.51 (17.25, 13.71, 13.64, 13.74)
  - DownwardSweep: 6.93, 8.88, 10.78, 12.43 (6.24, 7.96, 9.43, 10.75)
  - FarFieldContract: 3.94, 4.57, 5.83, 7.08 (3.41, 3.87, 4.88, 5.83)
  - LaplaceSolve: 6.72, 7.74, 9.03, 10.15 (6.15, 6.95, 8.02, 9.02)
  - MultiSolve: 9.52, 12.23, 16.04, 19.45 (8.74, 11.35, 14.56, 17.68)
  - Total HIP: 215.71 s (193.18 s), the same uniform shift.
- Optimization opportunities: none beyond what README's Future Optimizations
  already tracks. The eviction is $O(\text{cache size})$ per width change and
  copies at most the survivors once; under drift it is the clear.
- Build: the ten targets, no warnings beyond the 8 baseline HIP
  `-Wpass-failed` notes. Removes greps clean.

**Affects:** T6: C's metric (`ilist_s4_op_table_build`) is expected to show no
improvement on the suite, since no width recurs there (**R6**). A REJECT is
the predicted outcome, not a defect.

## T5 review

**Verdict:** Passed
**Reviewed:** `802d863^..802d863` (`ilist-build C:`: `src/Canopy_DownwardSweep.hpp`, `src/Canopy_CartesianTaylorBasis.hpp`, `src/Canopy_LaplaceKernel.hpp`, `tests/tstDownwardSweep.hpp`, `tests/tstCartesianTaylorSolve.hpp` (comments only), `README.md`) and `e62800b^..e62800b` (`ilist-build B:`, drops `#include <memory>`, the T4 review's nit 1). The merge `c9c69b6` between them brings in `develop` and touches no `src`, `tests` or `README.md`; `9f4f9f1` after them touches only `tasks/` and the two job scripts.
**Evidence:** implementing session's job `f3q9a8iZKMGT`, output read —
`scripts/tuolumne/run_ctest_ilist_T5.flux`, output
`build-tuolumne/canopy-ctest-ilist-t5.f3q9a8iZKMGT.log`; flux `COMPLETED`,
return code 0, queue wait 4.5 min (submit 10:34:18, start 10:38:45), run time
13.6 min. Provenance: echoed HEAD `802d863` (last code commit),
`git status --porcelain -- src tests` printed nothing. The temporarily broken
source was restored at 10:10:56.13 (`src/Canopy_DownwardSweep.hpp` mtime),
after the broken binary was copied aside at 10:10:56.08; the DownwardSweep
SERIAL object is stamped 10:13:00 and all ten binaries 10:13–10:34, so every
binary the job ran was built from the committed tree. SERIAL np 1–6 30/30 and
HIP np 1–4 20/20 passed under the anchored five-stem regexes,
`rc_serial=0 rc_hip=0`, profiling build. Pass direction: every arm of
`DownwardSweepTwoScale.rootWidthQuantizationRetainsCache` and
`CartesianTaylorSolve.operatorCacheAcrossDrift*` passed on both backends.
Failure direction: job `f3q9PW4SMcQF`
(`scripts/tuolumne/run_ilist_T5_failure_direction.flux`, output
`build-tuolumne/canopy-ilist-t5-faildir.f3q9PW4SMcQF.log`, `COMPLETED`, run
30 s) ran a SERIAL binary whose cache key held `max_d` instead of the width
and whose eviction was a no-op (the R5 defect). It failed at np 1 and 2 on
`tests/tstDownwardSweep.hpp:2574` (in-octave knob off, `inc` 14 vs
`unique2` 46 at np 1), `:2603` (fresh-sweep `memcmp`, 32 mismatched columns at
np 1, 1 and 2 at np 2) and `:2590` (cross-octave `inc_sum == unique2_sum`,
158 and 242), as the log says. Using a different failure direction from the
prompt's is a recorded departure: an eviction-only break cannot fail the
test, because the width is part of the key.
By reading: `M2LCacheKey` holds `unit_w[max_d]`'s bits for a
`key_needs_level` basis and 0 otherwise; 4a's lookup, 4a's insert and both 4b
gathers go through `_m2l_cache_key`, and `unit_w` is computed once before 4a.
`_evict_m2l_ops_off_ladder` keeps a column iff the `frexp` mantissas are equal
and `w <= w_root` (both exact), clears when none survive, does nothing when
all survive, and otherwise compacts survivors in order into a fresh host View
and sets `_m2l_op_cache_device_size = 0`. `_sync_m2l_op_cache_device` then
re-uploads `[0, size)` into the existing allocation (same extents, size 0,
so its consistency check passes). `set_root_half_width` keeps its early return
and calls the eviction only for a `key_needs_level` basis. Cache-key
deduplication in 4a, including the overflow path's re-collect, is a recorded
departure and is correct for all-zero `unit_w`. The diff adds no `MPI_`,
`KOKKOS_ENABLE_(HIP|CUDA|SYCL)`, history wording or `\f$`.
`src/Canopy_Profiling.hpp` timer keys are unchanged since `5c0363b`. README
changes only the `quantize_root_half_width` row. No kernel was added, so the
K and M items do not apply.
**Removes:** `set_root_half_width` calls no `clear_m2l_op_cache()` (only
`set_m2l_kernel_params`, the eviction's none-survive path and stage 4's
overflow rule call it); `git grep` over `src tests README.md` finds no
`invalidates every`, `ENTIRE operator cache`, `empties the entire` or
`expect_retained`. Nothing in `src/Canopy_DownwardSweep.hpp` uses `<memory>`
after `e62800b`. `M2LKeyHash` keeps users (the hash-map classify and its set).
No prompt file `tasks/opt-ilist-build_T5.md` remains. Mechanical checks: the
K4 candidate (`:1320`) is the eviction's per-run host-to-host `deep_copy`,
run only on a partial-survival width change. The three S2 candidates are
prose in the test's header comment.

1. [nit] `src/Canopy_DownwardSweep.hpp:2924`: 4a's `pending` set is a
   second `std::unordered_set` outside the hash-map branch. So the Conventions
   row "Profiling-only code ..." loses its literal Check (`grep -n
   unordered_set` finds the set only in the hash-map branch), even though the
   convention holds: the set is not profiling code. Fix: the Check column
   should name the demanded-key set (`std::unordered_set<M2LKey`) rather than
   any `unordered_set`. Cosmetic, for the next doc touch.
2. [nit] `tests/tstCartesianTaylorSolve.hpp` is outside T5's **Fill in**.
   The log records the change, and it rewrites only comments whose claim
   ("any change empties the cache") the task made stale. Accepted.
3. [nit] Both job scripts landed in the `ilist-build docs:` commit `9f4f9f1`,
   as in T2–T4. Accepted.

**Affects:** none

## T6j

**Commits:** none in code; the doc corrections and this section land in the `ilist-build docs: T6j submitted (opt-profile job f3q9okMa8qDZ)` commit.
**Jobs:** `f3q9okMa8qDZ`, script `scripts/tuolumne/opt_profile/run_opt_profile.flux`,
staged directory `/p/lustre5/stewartj/Canopy/opt_ilist-build/stage_c175511`,
output `/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_c175511`, job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3q9okMa8qDZ.log`.
4 nodes × 60 min, pdebug, bank unm. Submitted 11:04, `SCHED` at the check
query. Pending: read by `T6`.

- Decisions from the prompt, applied as given:
  - `OPT` is the clone's `scripts/tuolumne/opt_profile` (exists; run, not
    edited or copied).
  - `build-tuolumne/` was used as configured (RelWithDebInfo,
    `Canopy_ENABLE_PROFILING=ON`, `Canopy_PROFILING_LEVEL=2`,
    `Canopy_ENABLE_EXAMPLES=ON`, checked in `CMakeCache.txt`); not
    reconfigured.
  - Staged from HEAD as it stood, `c175511` (the T5 review commit). T6j
    commits no code; the later docs commit does not touch `src` or
    `examples`, so the staged binaries match the code at that SHA.
  - No extra scaling or replay arguments, so the run is comparable to
    baseline `f3pyUehLtCaK`.
- Build: `make -j16 scaling_breakdown scaling_breakdown_ct maintain_replay`
  only, spack env activated, output in `build-tuolumne/build_T6j.log` (not
  committed); `MAKE_EXIT=0`. Warnings: two, both
  `Kokkos_HIP_KernelLaunch.hpp:75` `-Wpass-failed` occupancy notes ("desired
  occupancy was 4, final occupancy is 3") on `run_m2l_fallback_at_depth` and
  `run_m2m_at_depth`, the same notes T3–T5 logged. None in
  `src/Canopy_DownwardSweep.hpp`, `src/Canopy_CartesianTaylorBasis.hpp` or
  `src/Canopy_LaplaceKernel.hpp`.
- Staging: `stage_opt_profile.sh build-tuolumne $D/stage_c175511` printed no
  uncommitted-changes warning; `COMMIT` =
  `c17551169a1eca880a82f8a85d3549e84373496e` = `git rev-parse HEAD`; `DIRTY`
  empty; `build_config.txt` RelWithDebInfo, profiling ON, level 2. Binaries
  `scaling_breakdown` 11:00, `scaling_breakdown_ct` 11:02, `maintain_replay`
  11:03.
- Submission went through the loop's `$TASKLOOP_SUBMIT` wrapper (exit 0), not
  the `flux batch` of the task's **Do** step 5, which is left as written
  because it is what a person runs. The script is unmodified.
- Doc corrections (cosmetic, in this task's docs commit): T6j **Submits:** run
  time is about 18 min (`f3pyUehLtCaK` 17.5 min, `f3q9JSYriP6o` 17.9 min), not
  35–45; the Conventions row on profiling-only code checks
  `std::unordered_set<M2LKey`, since stage 4a's `pending` set
  (`std::unordered_set<M2LCacheKey, ...>`, `src/Canopy_DownwardSweep.hpp:2924`)
  is a second `unordered_set` and not profiling code (T5 review nit 1).
- Wait estimate: 60 min. The two earlier 4-node suite jobs waited 21 and
  39 min in pdebug; the queue was otherwise empty at submit, so up to about
  40 min of queue plus about 18 min of run, rounded up.

**Affects:** T6 reads SHA `c175511`, `/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_c175511`
and the job log `canopy-opt-profile.f3q9okMa8qDZ.log`; none beyond that.

## T6j review

**Verdict:** Passed
**Reviewed:** submit task, no code commits; the docs commit `b9aabde` (T6j's
**Met.**, log section, and two cosmetic doc corrections) and the staged
directory `/p/lustre5/stewartj/Canopy/opt_ilist-build/stage_c175511`.
**Evidence:** submit-task evidence, no verification job. `flux jobs` knows
`f3q9okMa8qDZ`, state `RUN` (submitted 11:04:10, started 11:04:13, so a
3 s queue wait), on `tuolumne1025`. `stage_c175511/COMMIT` is
`c17551169a1eca880a82f8a85d3549e84373496e`. The last code commit is
`802d863`, and `git diff --stat 802d863 c175511` touches only `scripts/` and
`tasks/` (no `src`, `examples`), so the staged binaries are built from the
last code commit's sources. `DIRTY` is empty, `build_config.txt` shows
RelWithDebInfo, profiling ON, level 2. The staged binaries (11:00–11:03) are
newer than `802d863` (10:09). `run_opt_profile.flux` takes the stage directory
as `$1`, runs binaries only from `${STAGE}/bin` and echoes `COMMIT`, `DIRTY`,
the build config and each binary's md5. The job log's provenance block shows
all of them, and its first launch, `lap_np01`, finished `rc=0`.
`build-tuolumne/build_T6j.log` holds exactly the two known HIP `-Wpass-failed`
occupancy notes (`run_m2m_at_depth`, `run_m2l_fallback_at_depth`) and no new
warning. The doc corrections in `b9aabde` (the run-time estimate and the
profiling-only Conventions row's grep) are cosmetic and recorded in the T6j
section. No prompt file `tasks/opt-ilist-build_*.md` remains. Whether the
suite passes is T6's question.

**Affects:** none

## T6

**Commits:** `0171eb7` (`Revert "ilist-build C: key the M2L operator cache on the physical width"`, reverts `802d863`); `fd7dc6d` (`ilist-build docs:`: README, design doc, `scripts/tuolumne/run_ctest_ilist_T6.flux` and this section).
**Jobs:**
- `f3q9okMa8qDZ` (T6j's suite job), job log
  `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3q9okMa8qDZ.log`,
  output `/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_c175511`. The
  measured metrics. `INACTIVE`, return code 0, ran 11:04:13–11:18:52 on
  `tuolumne1025`; log ends `### suite status=0`; provenance commit
  `c17551169a1eca880a82f8a85d3549e84373496e`, matching `stage_c175511/COMMIT`
  (code equal to `802d863`). All 12 launches have their done marker;
  `lap_np16`, `lap_w16`, `ct_np16`, `ct_w16` end `rc=139` (the teardown
  segfault after `### CANOPY_SCALING done` that T1 recorded and baseline
  `f3pyUehLtCaK` shows too; core files land in `runs_c175511/`).
- `f3qA9LWwS2Mm`, script `scripts/tuolumne/run_ctest_ilist_T6.flux`, output
  `build-tuolumne/canopy-ctest-ilist-t6.f3qA9LWwS2Mm.log`. Revert check.
  Flux exit 0 (ran 11:47–11:59 on `tuolumne1041`); echoed HEAD
  `0171eb753b9f2c663f1e63d610d87d2850e76e30`, `git status --porcelain -- src
  tests` empty, binaries 11:27–11:46 (after the 11:25 revert). SERIAL np 1–6
  30/30, HIP np 1–4 20/20, `rc_serial=0 rc_hip=0`.

### Compare

`python3 scripts/tuolumne/opt_profile/opt_profile.py compare
/p/lustre5/stewartj/Canopy/opt_baseline/runs
/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_c175511 --csv
build-tuolumne/ilist_T6/compare_c175511.csv` with the three metrics of T6
**Do** step 2; exit 1 (a REJECT), stdout verbatim:

```
KEEP lap_*,ct_*:warmB:ilist_s3_instrumentation: base 6.093134e-03 s  new 4.410000e-06 s  improvement +99.9% (threshold 5%)
KEEP lap_*,ct_*:warmB:dn_build_ilist: base 1.036713e+01 s  new 1.328608e+00 s  improvement +87.2% (threshold 5%)
REJECT ct_*:warmB:ilist_s4_op_table_build: base 5.555147e-02 s  new 5.706142e-02 s  improvement -2.7% (threshold 5%)
```

The base values equal T1's. No `ERROR`. The CSV (1374 rows) is scratch in
`build-tuolumne/ilist_T6/`, not committed.

| Opt | Metric | base (s) | new (s) | improvement | verdict |
|---|---|---:|---:|---:|---|
| A | `lap_*,ct_*:warmB:ilist_s3_instrumentation` | 6.093e-03 | 4.41e-06 | +99.9 % | KEEP |
| B | `lap_*,ct_*:warmB:dn_build_ilist` | 10.367 | 1.329 | +87.2 % | KEEP |
| C | `ct_*:warmB:ilist_s4_op_table_build` | 5.555e-02 | 5.706e-02 | −2.7 % | REJECT |

**Confounding (step 3):** not applied. B is +87.2 %, outside 0–10 %. For
scale, A's saving is 6.09 ms and C's is −1.5 ms against B's 9,038 ms.

**C (R6):** REJECT, as predicted. The `ct_*` configs run unquantized, so the
root width drifts by a non-power-of-two factor at every rebuild and C evicts
every column, the same as a clear. The −2.7 % is a 1.5 ms difference on 55 ms
summed over 4 configs (per config −2.2 % to −2.7 %), the cost of the width-keyed
index and ladder check over the clear. It is 7.7 points from the threshold and
`ilist_s4_op_table_build` is a host compute phase, not comm, so no second suite
run is called for.

### `drv_call_wall` check (step 4)

All 56 `drv_call_wall` rows read; seven are at or below −5 %. Attribution
from the same CSV (base → new, slowest-rank medians):

| config | state | improvement | Δ wall | where it goes | in kept code? |
|---|---|---:|---:|---|---|
| `ct_np01` | setup | −6.7 % | +234 ms | `comm_plan_build` +253 ms, of which `commplan_dtt_traversal` +211 ms (−33 %) | no |
| `ct_np04` | setup | −8.1 % | +94 ms | `comm_plan_build` +81 ms (`commplan_finalize_m2l` +56 ms), `partition` +8 ms | no |
| `lap_np01` | setup | −6.3 % | +217 ms | `comm_plan_build` +226 ms, of which `commplan_dtt_traversal` +216 ms (−34 %) | no |
| `ct_np16` | warmA | −56.8 % | +19.4 ms | `m2l_allreduce` +11.7 ms, `m2m_allreduce` +8.3 ms, `dn_pre_m2l` +9.5 ms; `m2l_kernel` −0.6 % | no |
| `lap_np04` | warmA | −8.8 % | +25.8 ms | `dn_post_m2l` +23.9 ms (`m2l_allreduce` +8.4 ms), `m2l_kernel` +7.6 ms (−3.9 %) | no |
| `lap_w16` | warmA | −14.3 % | +246 ms | `m2l_allreduce` +241 ms, `dn_pre_m2l` +205 ms | no |
| `rep_adm_np04` | maintain | −6.1 % | +9.3 ms | `maint_sweep_setup` +8.8 ms | no (see below) |

- The setup rows are the comm plan's traversal and finalize
  (`src/Canopy_CommunicationPlan.hpp`), which no commit of this design
  touches (`git diff --stat 5c0363b 0171eb7 -- src` lists only
  `Canopy_DownwardSweep.hpp`, `Canopy_CartesianTaylorBasis.hpp`,
  `Canopy_LaplaceKernel.hpp`, `Canopy_Profiling.hpp`, `Canopy_Solver.hpp`).
  B made `decode_morton` and `canonicalize_key` `KOKKOS_INLINE_FUNCTION`;
  the comm plan calls neither. The setup state builds no interaction list.
- The warmA rows have no interaction-list build (`dn_build_ilist` < 2 µs in
  both runs at warmA). The time is in the MPI allreduces and the snapshot
  around them (comm-dominated, which the suite README says varies up to 15 %
  between reps). `lap_np04`'s `m2l_kernel` +3.9 % is within that, and B's list
  is bitwise the baseline's (Conventions).
- `rep_adm_np04` maintain: the state has no `dn_build_ilist` key;
  `maint_sweep_setup` (`src/Canopy_Solver.hpp:1056`, `:1100`) runs
  `UpwardSweep::setup`, `_push_root_half_width`, `DownwardSweep::setup` and
  `P2P::setup`. `DownwardSweep::setup` (`src/Canopy_DownwardSweep.hpp:1572-1705`)
  only marks the list dirty and contains none of B's hunks. The only code of
  this design in that scope is C's `set_root_half_width`, now reverted. +6 % on
  a 145 ms scope with its sub-phases `maint_rebin` and `maint_admissibility`
  also +5 %, which suggests node-to-node variation rather than one phase.

No regression falls inside A's or B's code, so neither is rejected for it.
None of the three metrics is comm-dominated or within 5 points of the
threshold, so no second suite run is needed.

### B's per-stage change (R1, R3)

Summed over `lap_*,ct_*` at warmB (base → new, s):

| stage | base | new | change |
|---|---:|---:|---:|
| `dn_build_ilist` | 10.367 | 1.329 | +87.2 % |
| `ilist_s1_collect_entries` | 1.701 | 0.527 | +69.0 % |
| `ilist_s2_sort_by_depth` | 0.031 | 0.022 | +29.1 % |
| `ilist_s3_classify_pairs` | 6.189 | 0.032 | +99.5 % |
| `ilist_s3_classify_shard` | 5.934 | 0.0049 | +99.9 % |
| `ilist_s3_merge` | 0.0077 | 0.0139 | −80.9 % |
| `ilist_s3_instrumentation` | 0.0061 | 0.0000044 | +99.9 % |
| `ilist_s3_remap` | 0.248 | 0.0106 | +95.7 % |
| `ilist_s4_op_table_build` (`ct_*` only) | 0.0556 | 0.0571 | −2.7 % |
| `ilist_s4_op_table_copy` | 0.0080 | 0.0056 | +29.6 % |
| `ilist_s5_csr_build` | 1.004 | 0.377 | +62.4 % |
| `ilist_s5_csr_partition_sort` | 0.0218 | 0.0100 | +54.3 % |
| `ilist_s5_device_upload` | 0.225 | 0.141 | +37.5 % |
| `ilist_s5_fallback_table` | 0.152 | 0.152 | +0.4 % |

- **R1** (atomic contention): not seen. The device classify
  (`ilist_s3_classify_shard`) is 0.8–1.1 ms per config, against
  1.0–1.4 s on host.
- **R3** (transfers or stage 1 dominate): not seen as a regression. Stage 1
  and stage 5 both fell (flat arrays instead of per-pair host vectors);
  `ilist_s5_device_upload` fell 37.5 %. The merge, which now holds the
  distinct-list copy to host, rose 6.2 ms in sum, well under T1's
  transfer estimate (5–92 ms per config). After B the build's largest parts
  are stage 1 (40 % of the new build), stage 5's CSR build (28 %) and the
  fallback table (11 %, unchanged).
- **R9:** with A's 6 ms and C's −1.5 ms, B's stage sum and its metric agree
  to within the timer gaps; no confounding visible.

### Verdicts and actions

- **A: KEEP.** README "Read the demanded-key count off the dense merge
  (profiling builds)" deleted. `0e34dc4` stays.
- **B: KEEP.** README "Host-side pair classification dominates the
  interaction-list build" deleted. `11cb2a8`, `134a1c0`, `e9943b4`, `e62800b`
  stay.
- **C: REJECT.** `git revert --no-edit 802d863` → `0171eb7`, clean (no
  conflict). `set_root_half_width` calls `clear_m2l_op_cache()` again for a
  `key_needs_level` basis; `M2LCacheKey`, `_evict_m2l_ops_off_ladder` and the
  cross-octave retention arms are gone; `git diff --stat c9c69b6 0171eb7 --
  src tests examples` is empty, so the code is exactly B-after-merge. Both
  C README entries ("The M2L operator cache empties on every build for a
  level-keyed basis", "Keep the M2L operator cache across an octave crossing
  of the root width") keep their text and gain one sentence with −2.7 % and
  `f3q9okMa8qDZ`. The `quantize_root_half_width` row T5 rewrote returned to its
  pre-C text with the revert.
- Rebuild: `make -j 16` of the ten targets (`Canopy_Test_{DownwardSweep,
  LaplaceSolve,CartesianTaylorSolve,MultiSolve,FarFieldContract}_MPI_{SERIAL,HIP}`)
  in `build-tuolumne/`, spack env activated, `make rc=0`, log
  `build-tuolumne/ilist_T6/build.log` (not committed). Warnings: 8, all HIP
  `-Wpass-failed` occupancy notes (5 `run_m2l_fallback_at_depth`, 3
  `run_m2m_at_depth`), the baseline set. None introduced by the revert.

### Decisions

- From the prompt, applied as given: `OPT` is the clone's
  `scripts/tuolumne/opt_profile`; `SHA` is `c175511`; the compare CSV went to
  `build-tuolumne/ilist_T6/compare_c175511.csv`, nothing written under
  `opt_ilist-build/` or `opt_baseline/`; the four 16-rank `rc=139` launches
  were judged (done markers present); `compare`'s exit 1 is the REJECT
  verdict; the README entries stay in `README.md`; revert units by prefix,
  only `802d863` reverted; README edits in an `ilist-build docs:` commit.
- `scripts/tuolumne/run_ctest_ilist_T6.flux` is `run_ctest_ilist_T5.flux` with
  the job name `canopy-ctest-ilist-t6` and a T6 header comment; nothing else
  changed.
- Doc correction (cosmetic): T6 **Fill in**/**Removes** name the four README
  entries by heading instead of the stale line numbers `:565`, `:625`, `:745`,
  `:760`.
- The session was interrupted while waiting on `f3qA9LWwS2Mm`; on resume the
  job was already `INACTIVE` with exit 0, so it was read, not resubmitted.
- New optimization opportunity (not added to `Optimizations.md`, outside
  writable paths): after B, `ilist_s1_collect_entries` (0.53 s summed, 40 %
  of the warmB build), `ilist_s5_csr_build` (0.38 s, 28 %) and
  `ilist_s5_fallback_table` (0.15 s, 11 %, unchanged by B) are the
  interaction-list build's remaining host cost; moving stage 1's collection
  and stage 5's CSR assembly to `execution_space` would address it (R3's
  "stage-5 or stage-1 work").

**Affects:** none in this design (T6 is the last task). The sweep reads C
as rejected: the operator cache still clears on any root-width change.

## T6 review

**Verdict:** Passed
**Reviewed:** `0171eb7^..5348451`: the revert `0171eb7` (of `802d863`, C) and
the docs commits `fd7dc6d` (README, design doc, `scripts/tuolumne/run_ctest_ilist_T6.flux`,
this log) and `5348451` (log only).
**Evidence:** implementing session's jobs, output read, plus an independent
rerun of `compare` on the login node (analysis only, no binary run).
Suite job `f3q9okMa8qDZ` (`scripts/tuolumne/opt_profile/run_opt_profile.flux`,
job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3q9okMa8qDZ.log`,
output `/p/lustre5/stewartj/Canopy/opt_ilist-build/runs_c175511`): flux
`COMPLETED`, return code 0, queue wait 3 s, run time 14.6 min, staged commit
`c175511` (code equal to `802d863`, the last code commit before the judgment),
log ends `### suite status=0`, 12 done markers. Rerunning
`opt_profile.py compare` with the three metrics of T6 **Do** step 2 against
`/p/lustre5/stewartj/Canopy/opt_baseline/runs` reproduces the log's output
verbatim (A +99.9 % KEEP, B +87.2 % KEEP, C −2.7 % REJECT, exit 1) and the
same seven `drv_call_wall` rows at or below −5 % out of 56; the `lap_w16`
warmA (`m2l_allreduce` −51 %, `dn_pre_m2l` −99.6 %, `dn_build_ilist` 1.4 µs)
and `ct_np01` setup (`commplan_dtt_traversal` −33 %) attributions match the
CSV. Both directions of the acceptance rule are exercised: two KEEPs, one
REJECT. Revert check `f3qA9LWwS2Mm` (`scripts/tuolumne/run_ctest_ilist_T6.flux`,
output `build-tuolumne/canopy-ctest-ilist-t6.f3qA9LWwS2Mm.log`): `COMPLETED`,
return code 0, queue wait 0 s, run time 12.4 min, echoed HEAD `0171eb7`
(every later commit touches only `tasks/`, `README.md` prose and
`scripts/`), binaries 11:27–11:46 after the revert, the anchored five-stem
regexes SERIAL np 1–6 30/30 and HIP np 1–4 20/20, `rc_serial=0 rc_hip=0`.
By reading: `git diff --stat c9c69b6 0171eb7 -- src tests examples README.md`
is empty, so the tree is exactly B after the merge; `git grep` finds no
`M2LCacheKey`, `_m2l_cache_key` or `_evict_m2l_ops_off_ladder` in `src` or
`tests`. README drops exactly the A and B Future Optimizations entries and
adds one measured sentence citing `f3q9okMa8qDZ` to each C entry; no other
README change. Confounding correctly not applied (B outside 0–10 %). No
prompt file `tasks/opt-ilist-build_*.md` remains.

1. [nit] `README.md:646-648`: the added sentence on the octave-crossing entry
   says the suite's configs "cross no octave with quantization on", but the
   `ct_*` configs run with `quantize_root_half_width` off, which is why every
   width differs (T6 log, C (R6)). Accurate wording: the configs run
   unquantized, so no width recurs. Accepted; for the next README touch.
2. [nit] `tasks/opt-ilist-build.md` T6 **Met.**: "calls `clear_m2l_op_cache()`
   again" narrates history (CLAUDE.md "Describe the code as it is now");
   design docs are not exempt. Cosmetic.
3. [follow-up] `tasks/opt-ilist-build.md` **Current state** (the stage-4 and
   `set_root_half_width` bullets) still describes C: `M2LCacheKey`,
   `_m2l_cache_key`, `_evict_m2l_ops_off_ladder`. After `0171eb7` the cache
   index is keyed on `M2LKey` and `set_root_half_width` clears the cache for
   a `key_needs_level` basis. Outside T6's **Fill in**; the sweep's doc check
   corrects it through `design-doc-writer`.
4. [follow-up] The new optimization opportunity the T6 section names (stage 1
   collection and stage 5 CSR assembly as the remaining host cost after B) is
   not in the repository's optimizations file, which is outside this loop's
   writable paths (CLAUDE.md "Track optimization opportunities"). For the user
   to add.

**Affects:** none (T6 is the last task; the sweep reads findings 3 and 4).

## Sweep

**Verdict:** Passed
**Reviewed:** `de9323c..0171eb7` (parent of T2's `0e34dc4` through C's revert
`0171eb7`; later commits touch only `tasks/`, README prose and `scripts/`).
The merge `c9c69b6` brings no `src`, `tests` or `examples` change. Net code
change: `src/Canopy_DownwardSweep.hpp`, `Canopy_CartesianTaylorBasis.hpp`,
`Canopy_LaplaceKernel.hpp`, `Canopy_Profiling.hpp` (one comment),
`Canopy_Solver.hpp` (one comment), `tests/CanopyTest_MonopoleBasis.hpp`,
`tests/tstDownwardSweep.hpp` (one comment), `tests/tstFarFieldContract.hpp`,
`README.md`.
**Evidence:** implementing session's job `f3qA9LWwS2Mm`, output read; it is
the most recent full-tier run, the five stems at SERIAL np 1–6 and HIP np 1–4
(`scripts/tuolumne/run_ctest_ilist_T6.flux`, output
`build-tuolumne/canopy-ctest-ilist-t6.f3qA9LWwS2Mm.log`). Flux `COMPLETED`,
return code 0, queue wait 0 s, run time 12.4 min. Provenance: echoed HEAD
`0171eb7`, the last code commit; binaries 11:27–11:46, after the revert. The
anchored regexes passed SERIAL 30/30 and HIP 20/20, `rc_serial=0 rc_hip=0`, in
a profiling build. No test changed after T5's revert. The failure directions
of the tests the Conventions table relies on were shown live earlier: in job
`f3q8tptvheK9` (T4, 8 HIP `denseKeyClassify`/breakdown failures) and in job
`f3q9PW4SMcQF` (T5; that retention test went with the C revert).

Whole-feature checks:
- Mechanical pass (`review_checks.py`) over the range, with every removed or
  renamed name as `--old-names`. The K2 candidate (`:2442`, the nested
  `TeamThreadRange` lambda inside a `KOKKOS_LAMBDA`) and the K4 candidates (the
  designed per-build transfers and the capacity-growth mirrors) are the ones
  T4 dismissed. S2 is prose. S4 `expect_retained` is the pre-C test field,
  restored by the revert, as it should be.
- Cross-task staleness. Every member T3/T4 added is still read
  (`_s3_entry_key`, `_s3_entry_depth`, `_s3_entry_offset`,
  `_s3_pair_source_key`, `_s3_entry_target_idx`, `_s3_entry_shared`,
  `_s3_pair_source`, `_s3_slot_table`, `_s3_pair_slot`, `_s3_distinct`,
  `_s3_key_outside`, `_s3_pair_op_idx`, `TargetRecord`, `PlanSources`,
  `CsrTarget`, `grow_view`). T2's `first_seen` count was superseded by T4's
  `n_distinct` count in the same scope, and `first_seen` is gone. No
  `TargetEntry`, `pair_target_depth`, `pair_target_is_shared`, `_s3_key_slots`,
  `_s3_thread_new_slots`, `ilist_s3_classify_dense`, `ilist_s3_remap_dense`,
  `std::atomic`, `M2LCacheKey`, `_m2l_cache_key` or `_evict_m2l_ops_off_ladder`
  remains in `src`/`tests`/README. No "Host-only" claim about
  `canonicalize_key` remains. The one "Host-only" hit (`:1467`, `shared_slot`)
  predates this design.
- Consistency. Timer keys are unchanged since `5c0363b` (one comment
  rewritten). The diff adds no `KOKKOS_ENABLE_(HIP|CUDA|SYCL)`, `MPI_` or
  history wording. Every `"ilist_s3_*"` View label follows one scheme. The
  demanded-key `std::unordered_set<M2LKey` is in the hash-map branch only. The
  revert-unit prefixes held, which let C be reverted alone, cleanly. The job
  scripts went into the docs commits in every task, as accepted in each review.
- The doc. Current state still described C (T6 review follow-up 3) and had stale
  stage-5 text from before T3. Corrected (below). Each Known risk now carries
  its closing status. No prompt file `tasks/opt-ilist-build_*.md` remains.

Doc changes applied through `design-doc-writer` (cosmetic, describing the
code as it is): Status COMPLETE; the Current state bullets on stage 4, on
`set_root_half_width` (clears the cache for a `key_needs_level` basis), on
stage 5 (`_s3_entry_shared`, pair ranges), and the demanded-count line
references; R1–R10 each marked closed by a task or open (R8, R10); T6
**Met.** loses "again".

1. [follow-up] The teardown segfault after `### CANOPY_SCALING done` in the
   four 16-rank configs (T1 observation, T1 review finding 1) is not in README
   "Known Issues". It predates this design (baseline `5c0363b` shows it). For
   the user.
2. [follow-up] The remaining host cost of the build after B (stage 1
   collection 40 %, stage 5 CSR build 28 %, fallback table 11 %; log `## T6`)
   is not in the repository's optimizations file, which is outside this loop's
   writable paths. For the user to add.
3. [nit] `README.md:646-648` "cross no octave with quantization on" (T6 review
   nit 1) stands; accepted.

**Affects:** none
