# Near-field balance: weight the partition by P2P pair work — progress log

Session record for near-field-balance. Companion to `near-field-balance.md`,
which holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `near-field-balance.md` can
cite it by ID. No dates: the order of the sections is the chronology. If a
session covers more than one task, name them all; if it belongs to no task,
name the topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced, in the Canopy clone. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. Name the binaries the jobs
ran (path and md5): a review whose `git diff` against these commits is empty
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

**Commits:** `77e0061` (gate script), `96cfa46` (`p2p_leaf_work`, weights,
diag), `bb89405` (tests), `e4933ce` (gate script jobid fix), `1d21387`
(granularity diagnostics in the test), `095e77c` (PartKway rerun), `c364a41`
(`docs/design.md` Weights bullet). The last commit touching
`src tests examples` is `095e77c`, and the gate ran at that commit.
`docs/design.md` was refused by the loop guard four times after the user's
grants. The fifth try, after the loop was restarted, succeeded.

**Jobs:**

- `f3qwnVuBHpZ5`: this is the exit-criterion run. Script
  `scripts/tuolumne/run_ctest_near_field_balance.flux t1 'CommunicationPlan|TreePartitioner' serial`
  at HEAD `095e77c`. Job log
  `build-tuolumne/canopy-ctest-nfb.f3qwnVuBHpZ5.log`, LastTest
  `build-tuolumne/ctest-nfb-t1-serial.f3qwnVuBHpZ5.LastTest.log`. Binaries:
  `build-tuolumne/tests/Canopy_Test_CommunicationPlan_MPI_SERIAL` md5
  `65c908ab761ccfd82183beab05cf633d`, and
  `build-tuolumne/tests/Canopy_Test_TreePartitioner_MPI_SERIAL` md5
  `7bce970b9b0edf402546cf8f5c3548b7`. Direction: pass. All 12 entries
  (both stems, SERIAL np 1–6) pass, with `rc_serial=0 rc_hip=skipped`.
  `p2pLeafWork` and `nearFieldWorkBalance` show `[ OK ]` on all 21 rank
  instances. The latter includes the failure direction: a `leaf_work` one
  entry short throws `std::invalid_argument` on every rank at np 1–6, and
  the following `MPI_Barrier` returns. `p2pLeafWork` also covers the
  `std::logic_error` on an unbuilt plan.
- `f3qwEEJB4NGo` (HEAD `bb89405`): failed at np 6 only. Its `near` was
  1.1521 > 1.10, so R5 fired. Logs are
  `build-tuolumne/canopy-ctest-nfb.f3qwEEJB4NGo.log` and
  `build-tuolumne/ctest-nfb-t1-serial.f3qwEEJB4NGo.LastTest.log`. The same
  file was also written as `...nojob.LastTest.log`; see the jobid fix below.
- `f3qwQoG1qukK` (HEAD `1d21387`): the diagnosis run. It failed the same
  way, with granularity numbers below.

Builds: `make -j 32 Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_TreePartitioner_MPI_SERIAL`
(`build-tuolumne/build-t1.log`). Rebuilds:
`build-t1-diag.log` (CommunicationPlan only, a test-only change) and
`build-t1-kway.log` (both targets). None of the build logs has a warning.

**Decisions** (from the prompt, not reopened):

- `owner_map_agrees_across_ranks` is a local copy in
  `tests/tstCommunicationPlan.hpp` (namespace `LeafWorkTest`). Including
  `tstTreePartitioner.hpp` would register its `TEST`s twice.
- `nearFieldWorkBalance` measures a partition's work imbalance this way:
  each rank sums the non-negative `p2p_leaf_work( builder.cells() )` under
  the plan built for that partition, then one `MPI_Allgather` gives
  max/mean.
- The fixture is `generate_test_particles` (30 % Gaussian cluster). No
  `.clang-tidy` exists, so there is no clang-tidy step.

**Decisions taken in this session:**

- `nearFieldWorkBalance` fixture: 48,000 particles in total, split over the
  ranks, with ncrit 32, max_depth 10, tolerance 0.1,
  `set_near_softening( 0.01, 4.0 )` and `imbalance_tolerance` 0.05.
  **`replication_depth` = `max_depth`**, so every vertex is a leaf and
  `B = 0`. With bands, the cluster's deep cells form their own band, which
  forces an even split of the cluster under either weight. The
  `ParticleCount` work imbalance then stays near 1, under the fixture
  guard's 1.20. Guard values, with min leaves/rank in parentheses: np 2
  1.3636 (1890), np 3 1.7618 (1176), np 4 1.5717 (941), np 5 1.8267 (734),
  np 6 2.1861 (600).
- `p2pLeafWork` uses 4,000 particles per rank, ncrit 32, max_depth 10 and
  replication depth 2. The rebuilt tree uses 60 % of each rank's local
  particles. The test asserts that at least one listed neighbour vanishes
  globally, so the "missing contributes 0" path is exercised.
- `repartition` gains a private `_repartition( …, const std::vector<std::int64_t>* )`
  beside `_partition_cells`, so the two public `repartition` overloads share
  one body. This is the same pattern as `partition_cells`, and both public
  overloads are inline in the class. No public signature exists beyond the
  design's.
- The `[nfb-fixture]` and `[nfb-diag]` lines stay in the test as
  diagnostics. They print the heaviest leaf's share, the LPT bound,
  PartKway's imbalance, and the near imbalance from the owner map as a
  cross-check of the per-plan measurement.
- The diag line's constraint-0 `imbalance` field now comes from the gathered
  weights ParMETIS saw. Under `ParticleCount` these are the same
  `global_count` values as before.

**Bugs found by running:**

- **R5 fired, and the cause was AdaptiveRepart, not granularity.** In job
  `f3qwEEJB4NGo`, `near` at np 6 was 1.1521. The diagnosis job showed the
  heaviest leaf is at most 1.52 % of the mean rank work, and the LPT bound
  is 1.0000 at every np. `PartKway` on the same fully known work gives
  1.027–1.030. `AdaptiveRepart` (itr 100), started from the particle-count
  partition, missed its own `ubvec` 1.05: 1.0689 at np 2 and 1.1521 at
  np 6. The user chose option A, now in the design under Approach,
  "Weights", in Conventions and in T1's **Fill in**. Under `NearFieldWork`,
  after `AdaptiveRepart`, every rank gathers the scaled constraint-0
  weights. If max/mean exceeds `1 + imbalance_tolerance`, it reruns
  `PartKway` and keeps the lower-imbalance result. The ParMETIS solve moved
  into a `solve( use_adaptive )` lambda. `ParticleCount` makes the same
  ParMETIS call, `pm_failed` Allreduce and parts `Allgatherv` in the same
  order; `MPI_Comm_free( &pm_comm )` moved after the gather. The existing
  `TreePartitioner` tests pass at np 1–6.
- The gate script's `JOBID=${FLUX_JOB_ID:-nojob}` gave `nojob` inside
  `flux batch`, so `LastTest.log` was copied as `...nojob...`. Fixed in
  `e4933ce`: it now falls back to `flux getattr jobid`, converted to f58.

**`[nfb]` numbers (job `f3qwnVuBHpZ5`), work max/mean:**

| np | count | near | path taken (diag line) | fallback |
| --- | --- | --- | --- | --- |
| 2 | 1.3636 | 1.0283 | AdaptiveRepart 1.0689 → PartKway 1.0283 kept | 0 |
| 3 | 1.7618 | 1.0498 | AdaptiveRepart | 0 |
| 4 | 1.5717 | 1.0494 | AdaptiveRepart | 0 |
| 5 | 1.8267 | 1.0499 | AdaptiveRepart | 0 |
| 6 | 2.1861 | 1.0300 | AdaptiveRepart 1.1521 → PartKway 1.0300 kept | 0 |

**Design-doc corrections (cosmetic):** the vertex-count `MPI_Allreduce` was
re-cited `:494-501`, the diag block `:692-779` and `repartition` `:1152-1165`.
T1's **Fill in** now says **Do** step 1 creates `build-tuolumne/`.

**Optimization noted:** the PartKway rerun costs one extra ParMETIS solve
plus migration away from the current owners. It happens whenever
AdaptiveRepart misses the tolerance, which T2's first work repartition
after a `ParticleCount` setup is likely to do. It is recorded in
`Optimizations.md`.

**Affects:**

- T2: T2 cites line numbers in `src/Canopy_TreePartitioner.hpp`, which have
  shifted. `repartition` is now an inline overload pair in the class
  calling `_repartition`. T2's first `NearFieldWork` repartition in
  `_full_setup` may take the PartKway rerun, so it migrates more than an
  adaptive step would. That cost belongs in R7's `S`.
- T3/T4: `[Canopy diag] partition` carries `c0_adaptive`/`c0_kway` and a
  `method=AdaptiveRepart->PartKway` value, but replay runs print no diag
  lines.

## T1 review

**Verdict:** Passed
**Reviewed:** `77e0061^..c364a41` (code through `095e77c`; `c364a41` is
`docs/design.md` only; `tasks/` commits excluded)
**Evidence:** implementing session's job `f3qwnVuBHpZ5`, output read, no
verification job. Script `scripts/tuolumne/run_ctest_near_field_balance.flux t1 'CommunicationPlan|TreePartitioner' serial`;
job log `build-tuolumne/canopy-ctest-nfb.f3qwnVuBHpZ5.log`, LastTest
`build-tuolumne/ctest-nfb-t1-serial.f3qwnVuBHpZ5.LastTest.log`. Flux:
COMPLETED, return code 0, queue wait 30.6 min (submit 12:33:31, start
13:04:10), run time 1.8 min. Provenance: the job echoes `git HEAD: 095e77c`
with clean `git status -- src tests`, and binary md5s
`65c908ab…` (CommunicationPlan) and `7bce970b…` (TreePartitioner), which
match the binaries in `build-tuolumne/tests/` now.
`git diff 095e77c..HEAD -- src tests examples CMakeLists.txt cmake` is empty,
so nothing was recompiled. Pass direction: 12/12 ctest entries pass,
`rc_serial=0 rc_hip=skipped`, and 42 `[ OK ]` lines for `p2pLeafWork` and
`nearFieldWorkBalance` (2 tests × 21 rank instances). `[nfb]` count/near:
np 2 1.3636/1.0283, np 3 1.7618/1.0498, np 4 1.5717/1.0494, np 5
1.8267/1.0499, np 6 2.1861/1.0300, fallback 0. All count values are ≥ 1.20
and all near values ≤ 1.10. Failure direction: the one-short `leaf_work`
`EXPECT_TRUE( threw )` plus the `MPI_Barrier` sit in `nearFieldWorkBalance`,
which passes at np 1–6. The unbuilt-plan `std::logic_error` sits in
`p2pLeafWork`, which passes at np 1–6. `build-t1.log`, `build-t1-diag.log`
and `build-t1-kway.log` have no warnings (`BUILD_EXIT 0`).
`git grep 'H2 SCRATCH\|H2SCR' src` is empty.

Checks made by reading:
- `ParticleCount` path: the `solve( use_adaptive )` lambda makes the same
  ParMETIS call with the same arguments, then the same `pm_failed`
  `MPI_Allreduce` and parts `MPI_Allgatherv`, in the original order. The
  graph section changes only the constraint-0 comment and the size flag in
  `n_minmax`.
- The weight `MPI_Allreduce`s run on every rank whenever `leaf_work` is
  given at np > 1, before the `MPI_Comm_split`.
- The AdaptiveRepart check compares against `_imbalance_tolerance`. That
  member stores `1 + imbalance_tolerance` (`src/Canopy_TreePartitioner.hpp:159`),
  so the threshold is right. The check reads only gathered (replicated)
  data.
- Under profiling, the diag `gather_w0` runs outside the `_rank == 0`
  branch and is skipped only when `all_w0` is already filled.
- Convention greps are empty: no `MPI_COMM_WORLD`, `KOKKOS_ENABLE_`,
  `View<` or `parallel_` in `src`; no `…WithWork`/`…Weighted` names; no
  history wording; no CMake change. No `idx_t` is assigned from an unscaled
  work value.
- Script candidates were all false positives: M3 hits are host
  `std::vector`s, and S2 hits are prose comments.
- Recorded departures are settled and not findings: the private
  `_repartition`, the PartKway rerun (the user chose option A), the
  `replication_depth = max_depth` fixture, and the `[nfb-fixture]` and
  `[nfb-diag]` lines.

**Affects:** none

## T2

**Commits:** `8497283` (Solver: `FmmConfig::partition_weight`, setup work
pass, work-based `_rank_imbalance`, README, `tstMultiSolve.hpp` plumbing and
`NearFieldWorkPartition`), `f3ba289` (exact arm on `clustered = false`). The
gate ran at `f3ba289`, the last commit touching `src tests`.

**Jobs:**

- `f3qxWf5edR1q`: this is the exit-criterion run. Script
  `scripts/tuolumne/run_ctest_near_field_balance.flux t2 'MultiSolve' both`
  at HEAD `f3ba289`, with `git status -- src tests` clean. Job log
  `build-tuolumne/canopy-ctest-nfb.f3qxWf5edR1q.log`, LastTest logs
  `build-tuolumne/ctest-nfb-t2-serial.f3qxWf5edR1q.LastTest.log` and
  `build-tuolumne/ctest-nfb-t2-hip.f3qxWf5edR1q.LastTest.log`. Binaries:
  `build-tuolumne/tests/Canopy_Test_MultiSolve_MPI_SERIAL` md5
  `603ef460d2acac57a15e82f130d8f018`, and
  `build-tuolumne/tests/Canopy_Test_MultiSolve_MPI_HIP` md5
  `38fc43ef1b99442f9a1fbbb0fcf842f5`. Both md5s still match the files on
  disk. Direction: pass, with `rc_serial=0 rc_hip=0`: SERIAL np 1–6 is 6/6
  and HIP np 1–4 is 4/4. `NearFieldWorkPartition` shows `[ OK ]` on every
  rank at every np.
- `f3qxEjT2nkMM` (HEAD `8497283`, exact arm on `clustered = true`): failed.
  `NearFieldWorkPartition` failed at SERIAL np 2–6 and HIP np 2–4, and only
  in the exact arm. Its `max_pos_rel` / `max_vel_rel` values (SERIAL; HIP
  agrees to about 1e-12):
  np 1 3.87e-5 / 1.97e-4, np 2 5.08e-4 / 2.50e-3, np 3 5.67e-4 / 8.97e-4,
  np 4 6.65e-3 / 6.99e-3, np 5 5.07e-3 / 9.11e-3, np 6 1.66e-3 / 2.76e-3.
  The bounds are 4.5e-4 / 1.3e-3. It ran at
  `8497283`, with md5s `a8bd7709a588c959e2f8f6e9c119fcb5` (SERIAL) and
  `c965704bd383b83a07c4b7b59327bb8a` (HIP). Its logs are kept beside the
  passing run's.

**Decisions:**

- **Test plumbing** (set by the prompt). `testMultiStepGravity` gains two
  trailing defaulted parameters after `empty_leaf_pairs`:
  `Canopy::PartitionWeight partition_weight = ParticleCount` and
  `double rebalance_imbalance_tolerance = 0.10`. Both are copied into `cfg`.
  `testAutoAdmissibleArm` passes the same two through as trailing defaults.
  `MaintainTrace` gains `setup_imbalance`, which is
  `last_maintenance().rank_imbalance` right after `setup()`, and
  `setup_work_imbalance`. Each rank sums the non-negative
  `p2p_leaf_work` entries, and one `MPI_Allgather` on every rank gives
  max × nprocs / sum − 1. These are the changed helper signatures. The
  defaults keep every existing call site's behaviour.
- **The work pass runs inside `_full_setup`, after step 6** (set by the
  prompt). It is step 6b and mirrors `_finish_topology_change`: a
  `repartition` with the work overload, `_num_local` refresh, rekey, sort by
  leaf, ownership refresh, plan build, and interaction-list invalidation. It
  runs only when the weight is `NearFieldWork` and the communicator has more
  than one rank. The comment that said setup never re-partitions now says
  that the step-5 refresh does not re-partition and that setup
  re-partitions only in step 6b.
- **Exact arm fixture: `clustered = false`.** This was the user's answer
  (option a) after `f3qxEjT2nkMM`. `AutoMaintain`'s bounds were measured on
  that fixture. The design's T2 **Do** step now says `clustered = false`.
- `_fill_report`'s collective note now names `_rank_imbalance`'s one
  collective, which is an `MPI_Allreduce` under `ParticleCount` and an
  `MPI_Allgather` under `NearFieldWork`. The
  `rebalance_imbalance_tolerance` comment names the active weight. Both
  were added to the T2 **Fill in**, along with the line-number corrections
  the prompt listed. These are cosmetic doc corrections.

**Measured** (`f3qxWf5edR1q`; SERIAL and HIP identical where both ran):

- Exact arm (`NearFieldWork`, unclustered), `max_pos_rel` / `max_vel_rel`:
  np 1 6.29e-7 / 1.22e-6, np 2 2.11e-6 / 2.87e-6, np 3 1.90e-5 / 4.04e-5,
  np 4 1.80e-4 / 2.48e-4, np 5 2.21e-4 / 6.19e-4, np 6 9.88e-5 / 3.71e-4.
  These match `AutoMaintain` (`ParticleCount`) in the same run to about
  1e-12 relative. So the trajectory does not depend on the partition
  weight, as the design assumed.
- `setup_imbalance` = `setup_work_imbalance`, the work imbalance after
  setup's work pass: np 1 0, np 2 0.0478, np 3 0.0484, np 4 0.0160,
  np 5 0.0432, np 6 0.0415.
- `RankImbalance` steps out of 8 in the factor-2 arm at the default
  tolerance: 0 at every np. The arm migrates 4 times at np 1 and once at
  np ≥ 2. The other steps are `Escaped` rebuilds and `LeafOccupancy`
  rebalances as the tree deforms (`max_imbalance` 0.52 at np 2 up to
  4.26 at np 6, after topology steps). At tolerance 0 it is 1 of 8 at
  np 2–6: step 0 turns from Migrate into Rebalance.
- PartKway rerun: under `weight=near_field` the `[Canopy diag]` lines show
  `AdaptiveRepart->PartKway` twice at np 4 and once at np 6 across the whole
  SERIAL MultiSolve run. Every other `near_field` repartition kept
  `AdaptiveRepart`. The diag line does not say whether it came from setup or
  from a later topology change, so whether the setup pass took the rerun
  can't be told from these logs.
- The METIS stderr lines `Cannot bisect a graph with 0 vertices` /
  `too many parts` show up in existing tests too (`AutoMaintain`,
  `AutoRebalance`, `IntermediateMotion_Rebalance`, …). They are not new to
  T2 and do not fail anything.

**Bugs found only by running:** none in `src`. The only failure was the
clustered exact arm (above), a fixture/bounds mismatch.

**Warnings:** `build-t2.log` and `build-t2-unclustered.log` each hold only
the four existing HIP `-Wpass-failed` occupancy notes in
`Kokkos_HIP_KernelLaunch.hpp`. No warning names a changed file.
`git diff 095e77c..HEAD` over the four T1 files is empty.

**Affects:** T3 and T4. Under `NearFieldWork` every `setup()`/`rebuild()`
adds a second partition, migration and plan build, which counts toward R7's
$S$. After setup the work imbalance is 0.016–0.048 at np 2–6, which is
below the 0.10 default, so R3's `RankImbalance` does not fire on the first
step.

## T2 review

**Verdict:** Passed
**Reviewed:** `8497283^..f3ba289` (`fb7177b` is `tasks/` only and is excluded)
**Evidence:** implementing session's job `f3qxWf5edR1q`, output read, no
verification job. Script `scripts/tuolumne/run_ctest_near_field_balance.flux t2 'MultiSolve' both`;
job log `build-tuolumne/canopy-ctest-nfb.f3qxWf5edR1q.log`, LastTest logs
`build-tuolumne/ctest-nfb-t2-serial.f3qxWf5edR1q.LastTest.log` and
`build-tuolumne/ctest-nfb-t2-hip.f3qxWf5edR1q.LastTest.log`. Flux: COMPLETED,
return code 0, queue wait 0 (submit and start both 14:05:59), run time
3.8 min. Provenance: the job echoes `git HEAD: f3ba289` with clean
`git status -- src tests`, and binary md5s `603ef460…` (SERIAL) and
`38fc43ef…` (HIP), which match the binaries in `build-tuolumne/tests/` now.
`git diff f3ba289..HEAD -- src tests examples CMakeLists.txt cmake` is empty,
so nothing was recompiled. Pass direction: SERIAL np 1–6 6/6 and HIP np 1–4
4/4 (`rc_serial=0 rc_hip=0`), with `[  PASSED  ] 24 tests.` on all 21 SERIAL
and 10 HIP rank instances, so every existing MultiSolve test passes too. The
exact arm's `max_pos_rel` / `max_vel_rel` are within 4.5e-4 / 1.3e-3 at every
np (worst 2.21e-4 / 6.19e-4 at np 5). `[nfb-t2]` lines: `setup_imbalance`
equals `setup_work_imbalance` at every np (np 2 0.047784, np 3 0.048401,
np 4 0.015982, np 5 0.043221, np 6 0.041462; np 1 0), and the default
tolerance arm has 0 `RankImbalance` steps of 8. Failure direction: the
tolerance-0 arm has 1 `RankImbalance` step of 8 at np 2–6 on SERIAL and
np 2–4 on HIP, where step 0 turns from Migrate into Rebalance. The four-file
`git diff 095e77c..f3ba289` over the T1 files is empty. `build-t2.log` and
`build-t2-unclustered.log` warn only in the four HIP `-Wpass-failed` notes
from `Kokkos_HIP_KernelLaunch.hpp`.

Checks made by reading:
- `_finish_topology_change` passes `p2p_leaf_work( _builder.cells() )` of the
  plan in force (the previous tree's) under `NearFieldWork`, and makes the
  same three-argument call as before under `ParticleCount`.
- Step 6b of `_full_setup` repeats `_finish_topology_change`'s sequence
  (repartition, `_num_local`, rekey, sort, ownership refresh, plan build,
  interaction-list invalidation) before the step-7 sweep setups. Its branch
  depends only on `_partition_weight` and the communicator size, so it is the
  same on every rank.
- `_rank_imbalance` under `NearFieldWork` sums the non-negative entries as
  `long long` and runs one `MPI_Allgather` on every rank. Under
  `ParticleCount` it is unchanged apart from where `nprocs` is declared.
- Convention greps over the `src` diff are empty: no `MPI_COMM_WORLD`,
  `KOKKOS_ENABLE_`, `View<` or `parallel_`, and no history wording. No CMake
  or `tests/CMakeLists.txt` change. **Removes**: the "We DO NOT re-partition"
  sentence is gone, and the refresh comment says when setup does
  re-partition.
- Script candidates were all false positives. M3 hits are host scalars and
  `std::vector`s. S2 hits are prose comments.
- The admissible arm's `max_imbalance` (0.52 at np 2 up to 4.26 at np 6)
  equals the `ParticleCount` `AutoAdmissible` factor-2 arm's in the same run
  to the third decimal. It comes from the fixture's overfull leaves after its
  topology steps (`max_leaf` up to 1051 with `ncrit` 16), not from the weight.
- Recorded departures are settled and are not findings: the exact arm's
  `clustered = false` (the user's answer after `f3qxEjT2nkMM`), and the
  `_fill_report` and `rebalance_imbalance_tolerance` comment edits.

1. [nit] `README.md:194`: the `MaintenanceReport` table's `rank_imbalance`
   row still reads "max over ranks of local particle count ÷ mean − 1, after
   the call". Under `NearFieldWork` it is the work imbalance, as
   `README.md:70` and the `MaintenanceReport::rank_imbalance` comment in
   `src/Canopy_Solver.hpp` say. This breaks the `CLAUDE.md` README sync rule
   and Approach, "Solver integration" ("`MaintenanceReport::rank_imbalance` …
   documented against the active weight"). T2's README **Fill in** did not
   name the row. Fix: have the row name the active `partition_weight`, in the
   wording of the `rebalance_imbalance_tolerance` row.

**Affects:** T3. T3 already edits `README.md`, so it can fold in nit 1 (the
`rank_imbalance` row at `README.md:194`).
