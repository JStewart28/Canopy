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

## T3

**Commits:** `abb7c6b` (`[NFB-T3]`: `maintain_replay --partition-weight`,
`REPLAY_CONFIG partition_weight=`, README), `9ac0492` (`[NFB-T3] scripts`:
`stage_nfb.sh`, `run_nfb_replay.flux`, `compare_weight.py`), `3b9a373`
(`[NFB-T3] scripts`: `compare_weight.py` sets `sys.dont_write_bytecode`, so
importing `opt_profile` leaves no `__pycache__/` in `scripts/tuolumne/opt_profile/`).
The binary was built from the tree at `9ac0492`. `3b9a373` touches only
`compare_weight.py`.

**Jobs:**

- `f3qxiUwZCkFH`: the exit-criterion run. Script copy
  `N/stage/jobs/run_nfb_replay.n1.pdebug-15m.flux`, with arguments
  `N/stage_t3 N/runs/t3_smoke 4 ex count,near-field,bogus a`, where `N` =
  `/p/lustre5/stewartj/Canopy/opt_near-field-balance`. Stage `N/stage_t3`:
  `COMMIT` `9ac049202e7ac37dfeaf6854bc5949aedd964351`, `DIRTY` empty,
  binary md5 `fef663c0a8dd21459e2ae8f1cce30420`, which equals `MD5`.
  Job log `N/logs/canopy-nfb-replay.f3qxiUwZCkFH.log`. Run directory
  `N/runs/t3_smoke/` holds `ex_count_np04_a.log` and `ex_near_np04_a.log`.
  The bogus launch log was moved to `N/runs/t3_smoke_bogus/ex_bogus_np04_a.log`.
  `N/runs/t3_theta/` is the edited copy. Submitted 14:31:55 and started
  14:33:29 (1.6 min queue wait). It ran 1.1 min, and flux shows it as
  FAILED with exit 1. That exit is by design, from `### nfb status=1`,
  because the bogus launch has `done=0`.
  Directions: `### launch ex_count_np04_a rc=0 done=1` and
  `### launch ex_near_np04_a rc=0 done=1` (pass);
  `### launch ex_bogus_np04_a rc=1 done=0` (failure direction).

**Decisions:**

- **T2 review nit 1 is folded in** (set by the prompt). The `README.md:194` `MaintenanceReport`
  `rank_imbalance` row now names the active `partition_weight`. It uses the
  wording of the `rebalance_imbalance_tolerance` row: particle count under
  `ParticleCount`, and the owned leaves' near-field pair work under
  `NearFieldWork`. This row was added to T3's README **Fill in**.
- **`compare_weight.py` on a partial run set** (set by the prompt). It exits 0.
  Clauses that need a missing weight print `n/a`. The void check prints `n/a`
  when no `count` arm at np ≥ 16 is present. The final line is
  `VERDICT INCOMPLETE missing <arm list>`.
- **Submission goes through `"$TASKLOOP_SUBMIT"`** (set by the prompt), with
  script arguments after `--`. The script's usage comment gives the
  `flux batch` form.
- Implementation choices made within **Fill in**:
  - In `compare_weight.py`, the spread over reps is (max − min) / mean,
    which equals $|x_a - x_b| / \bar{x}$ for two reps. A clause is marked
    `CLOSE` only when both arms have exactly two reps. With one rep there is
    no spread. With more reps (the `c`, `d` repeat) the noise rule makes
    the judgement final.
  - The verdict is checked in this order: INCOMPLETE, then VOID, then
    NEEDS-REPEAT, then KEEP/REJECT.
  - $B$ counts only `REPLAY ` lines, not `REPLAY_SETUP`.
  - The script also exits 1, naming the file and the field, when a tag
    disagrees with its `REPLAY_CONFIG` (`maintain_policy`, `np`), or when
    `partition_weight` is absent or not `count`/`near-field`.
  - `run_nfb_replay.flux` validates its arguments. It exits 2 on a wrong
    argument count, a non-numeric `<np>` or an unknown policy. When the
    staged binary's md5 differs from `MD5`, it prints `### nfb status=1`
    and exits before any launch.
  - The bad-value line goes to stderr before `bad` is set, so the usage
    follows it in the launch log.
- Cosmetic design-doc corrections: the option enum anchor is `:449-468`, in
  Current state and in T3 **Fill in**. The README anchors are `:403`,
  `:412` and `:421-429`.
- The exec bit is not set on `stage_nfb.sh` or `compare_weight.py`: the
  loop's guard refused `chmod`. Run them as `bash stage_nfb.sh …` and
  `python3 compare_weight.py …`.

**Step 3 (copies):** `diff scripts/tuolumne/near_field_balance/run_nfb_replay.flux <copy>`:

```
### run_nfb_replay.n1.pdebug-15m.flux
diff rc=0
bash -n ok
### run_nfb_replay.n4.pdebug-20m.flux
3c3
< # flux: --nodes=1
---
> # flux: --nodes=4
5c5
< # flux: --time-limit=15m
---
> # flux: --time-limit=20m
diff rc=1
bash -n ok
### run_nfb_replay.n8.pbatch-20m.flux
3c3
< # flux: --nodes=1
---
> # flux: --nodes=8
5,6c5,6
< # flux: --time-limit=15m
< # flux: -q pdebug
---
> # flux: --time-limit=20m
> # flux: -q pbatch
diff rc=1
bash -n ok
### run_nfb_replay.n16.pbatch-30m.flux
3c3
< # flux: --nodes=1
---
> # flux: --nodes=16
5,6c5,6
< # flux: --time-limit=15m
< # flux: -q pdebug
---
> # flux: --time-limit=30m
> # flux: -q pbatch
diff rc=1
bash -n ok
```

**Build:** `make -j 32 maintain_replay` in `build-tuolumne/` under the
spack env, with output in `build-tuolumne/build-t3.log`. The edit made the
object stale, so `maintain_replay.cpp.o` was recompiled from source.
`grep -ci warning build-t3.log` gives 0. An earlier attempt was killed by my
own 95 s `timeout` wrapper, not by a compile error. The rerun was detached
and finished with `make rc=0`.

**Smoke-run evidence:**

- `ex_bogus_np04_a.log` holds the 8 `libz.so.1: no version information`
  loader notes, then
  `maintain_replay: --partition-weight: unknown value 'bogus' (count|near-field)`,
  then the usage, which includes the new `--partition-weight count|near-field`
  line. `grep -c REPLAY_CONFIG` gives 0.
- `compare_weight.py N/runs/t3_smoke` (rc=0):

```
== ex np 4
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          1     0.7166        n/a     0.7135     0.6184     1.9645        n/a     1.9821     1.2410         12     0.0276     0.2017     0.0240
  near-field          1     0.7766        n/a     0.7726     0.8005     1.9956        n/a     2.0111     1.2355         12     0.0577     0.2037     0.0639
  clause E*_near <= 1.02 E*_count: 0.7766 / 0.7166 = 1.0837 FAIL
void check: n/a (no count arm at np >= 16)
VERDICT INCOMPLETE missing ex_count_np16,ex_near_np16,ex_count_np32,ex_near_np32,ex_count_np64,ex_near_np64,adm_count_np16,adm_near_np16,adm_count_np64,adm_near_np64
```

- `compare_weight.py N/runs/t3_theta` (rc=1). The `near` log's
  `REPLAY_CONFIG` has `theta=0.4` and the `count` log's has `theta=0.3`:

```
compare_weight: /p/lustre5/stewartj/Canopy/opt_near-field-balance/runs/t3_theta/ex_near_np04_a.log: REPLAY_CONFIG field theta=0.4 differs from /p/lustre5/stewartj/Canopy/opt_near-field-balance/runs/t3_theta/ex_count_np04_a.log (theta=0.3)
```

**Measured** (np 4, `ex`, one rep each, so these are an early look only and
not T4's figures):

- `REPLAY_MEDIAN state=solve key=p2p_total` max/mean: `count`
  0.3576 / 0.1821 ($P$ 1.964), and `near-field` 0.3626 / 0.1817 ($P$ 1.996).
  $P_{\text{inter}}$ is 1.98 and 2.01. At np 4 the work weight did not lower
  the slowest rank's P2P time. The `REPLAY ... imbalance=` under `near-field`
  (the pair-work imbalance the partition targeted) averages 0.064. So pair
  work is balanced to about 6 %, while the P2P inter kernel's max/mean stays
  about 2. That is R1's signature (or a kernel time that does not track
  pair count), seen at np 4 already. Both arms took 12 × `Rebalance`/`KeysChanged`
  with identical `keys_changed`.
- $S$ (R7): `count` 0.618 s and `near-field` 0.801 s, a ratio of 1.30.
  That is below the 2× threshold, so nothing is recorded in `Optimizations.md`.
- Maintain `drv_call_wall` median max: `count` 0.286 s and `near-field`
  0.341 s (+54 ms). `repartition` is 0.028 s versus 0.058 s. Solve
  `drv_call_wall` median max is 0.427 s versus 0.430 s. The near-field $E^{*}$
  is 8 % above count at np 4 (one rep), which would fail the np 4
  $\le 1.02$ clause.

**Affects:** T4. It runs `N/stage/jobs/*` and `compare_weight.py` as
committed here. It should stage `N/stage` from a tree whose
`git diff 9ac0492..HEAD -- src examples` is empty. The np 4 smoke shows no
$P$ improvement under `near-field` while the work imbalance is about 0.06.
If T4 sees the same at np ≥ 16, R1 or R4 (Known risks) is the likely reason.

## T3 review

**Verdict:** Passed
**Reviewed:** `abb7c6b^..3b9a373` (`cb7d528` is `tasks/` only and is excluded)
**Evidence:** implementing session's job `f3qxiUwZCkFH`, output read, no
verification job. Script `N/stage/jobs/run_nfb_replay.n1.pdebug-15m.flux`
(byte-identical to the committed `run_nfb_replay.flux`) with
`N/stage_t3 N/runs/t3_smoke 4 ex count,near-field,bogus a`; job log
`N/logs/canopy-nfb-replay.f3qxiUwZCkFH.log`. Flux: FAILED, return code 1,
which is the designed `### nfb status=1` from the bogus launch; queue wait
1.6 min (submit 14:31:55, start 14:33:29), run time 1.1 min. Provenance: the
job echoes stage `COMMIT` `9ac0492…`, empty `DIRTY`, profiling level 2
`RelWithDebInfo`, and binary md5 `fef663c0…` equal to `MD5`; the staged
binary's md5 still matches. `git diff 9ac0492..HEAD -- src tests examples CMakeLists.txt cmake`
is empty (`3b9a373` touches only `compare_weight.py`), so nothing was
recompiled. Pass direction: `### launch ex_count_np04_a rc=0 done=1` and
`### launch ex_near_np04_a rc=0 done=1`; their `REPLAY_CONFIG` lines carry
`partition_weight=count` and `partition_weight=near-field`, and each log has
one `REPLAY_DONE`. Failure direction: `### launch ex_bogus_np04_a rc=1 done=0`;
`N/runs/t3_smoke_bogus/ex_bogus_np04_a.log` has
`maintain_replay: --partition-weight: unknown value 'bogus' (count|near-field)`
followed by the usage, and no `REPLAY_CONFIG`. `compare_weight.py` at HEAD
(`3b9a373`) was rerun on the login node: on `N/runs/t3_smoke` it exits 0 with
the `ex` np 4 row (count/near $E^{*}$ 0.7166/0.7766, $S$ 0.6184/0.8005,
$P$ 1.9645/1.9956, $B$ 12/12) and `VERDICT INCOMPLETE missing …`, identical
to the log's quote; on `N/runs/t3_theta` it exits 1 naming `theta=0.4`
against `theta=0.3`. `build-tuolumne/build-t3.log` recompiles
`maintain_replay.cpp.o` and has 0 warnings. The four `N/stage/jobs/` copies
were re-diffed against the committed script: each differs only in its
`--nodes`, `-q` and `--time-limit` lines (the n1 copy not at all).

Checks made by reading:
- Scope: the five changed files (`maintain_replay.cpp`, `README.md`, and the
  three scripts) are all in T3's **Fill in**. No `src`, `tests` or CMake change.
- `maintain_replay.cpp`: the option enum, `long_opts` entry, `case`, usage
  line and `REPLAY_CONFIG` field sit where **Fill in** puts them; the bad
  value prints on rank 0's stderr, sets `bad`, and the existing `bad` path
  exits 1 before `REPLAY_CONFIG`. `rank` is set before option parsing.
- `run_nfb_replay.flux`: directives as **Fill in** lists; nesting rep →
  policy → weight; `--nodes` = max(1, np/4); `near-field` tags as `near`;
  `done` from `^REPLAY_DONE `; provenance echoes the stage files and checks
  the md5 before any launch; no `git rev-parse` at run time.
- `stage_nfb.sh` writes `bin/maintain_replay`, `COMMIT`, `DIRTY`
  (`-- src examples`), `build_config.txt` and `MD5`.
- `compare_weight.py`: imports `KV`/`parse_replay` from `opt_profile.py`
  (tuple order `(median_mean_s, median_max_s, n)` used correctly for $P$);
  $E$ is the median over the maintain levels of maintain + solve
  `drv_call_wall` max, $S$ the setup level, $E^{*} = E + S/200$; the clause
  table matches the verdict rule (strict `<` for `ex` 32/64 $E^{*}$ and all
  $P$ clauses, `<= 1.02` elsewhere, $B \le B_{count}+1$); void uses `count`
  $P < 1.5$ at the five np ≥ 16 arms; `CLOSE` only with exactly two reps per
  arm, threshold window `max(0.05, s_count, s_near)`; $B$ takes the max over
  reps; `REPLAY_DONE` and `REPLAY_CONFIG` mismatches exit 1 naming file and
  field.
- Convention greps over the diff are empty: no history wording, `\f$`,
  TODO, `MPI_COMM_WORLD` or `tuolumne_beatnik`. All three scripts carry the
  SPDX header. README gains the synopsis entry, the `--partition-weight`
  sentence with its `REPLAY_CONFIG` field, the `near_field_balance/` sentence,
  and the `rank_imbalance` row (T2 review nit 1).
- `review_checks.py` reported no candidates. No prompt file
  `tasks/near-field-balance_T3.md` remains.
- Recorded departures are settled and are not findings: the `INCOMPLETE`
  verdict state, submission through the loop's wrapper, the extra tag/config
  checks, and the missing exec bit (T4 runs the scripts as `bash stage_nfb.sh`
  and `python3 compare_weight.py`).

**Affects:** none


## T4

**Commits:** none for code. Stage `N/stage` (`N` =
`/p/lustre5/stewartj/Canopy/opt_near-field-balance`) holds `COMMIT`
`13d890deac37c017181cf8db1719b9e88b2eec0f` (HEAD at staging), an empty `DIRTY`,
`build_config.txt` `RelWithDebInfo`, profiling ON, level 2, and `MD5`
`fef663c0a8dd21459e2ae8f1cce30420`. The binary is T3's
`build-tuolumne/examples/06_maintain_replay/maintain_replay`, built at
`9ac0492`. Its md5 is the same as T3's staged binary. `git diff 9ac0492..HEAD -- src examples`
is empty, so `COMMIT` differs from `9ac0492` only outside `src examples`.

**Jobs:** every job used the `N/stage/jobs/` copy for its node count, and its
first three arguments were `N/stage N/runs/<npNN> <np>`. Every job log is at
`N/logs/canopy-nfb-replay.<jobid>.log`. Every job ended `### nfb status=0`
and flux shows COMPLETED.

| Job | Copy | Args after `<np>` | Nodes | Queue | Limit | Queue wait | Run time | Run dir |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f3qxmkoZxAxo` | `run_nfb_replay.n1.pdebug-15m.flux` | `ex count,near-field a,b` | 1 | `pdebug` | 15m | 0.9 min | 1.6 min | `N/runs/np04` |
| `f3qxmm5kQLM5` | `run_nfb_replay.n4.pdebug-20m.flux` | `ex,adm count,near-field a,b` | 4 | `pdebug` | 20m | 1.8 min | 2.8 min | `N/runs/np16` |
| `f3qxmmNctALf` | `run_nfb_replay.n8.pbatch-20m.flux` | `ex count,near-field a,b` | 8 | `pbatch` | 20m | 2.8 min | 1.6 min | `N/runs/np32` |
| `f3qxmmemrLSb` | `run_nfb_replay.n16.pbatch-30m.flux` | `ex,adm count,near-field a,b` | 16 | `pbatch` | 30m | 39.1 min | 3.2 min | `N/runs/np64` |
| `f3qxp2BSarsH` | `run_nfb_replay.n4.pdebug-20m.flux` | `ex,adm count,near-field c,d` | 4 | `pdebug` | 20m | 0.9 min | 2.9 min | `N/runs/np16` |
| `f3qxp2TPh8iT` | `run_nfb_replay.n8.pbatch-20m.flux` | `ex count,near-field c,d` | 8 | `pbatch` | 20m | 0.6 min | 1.7 min | `N/runs/np32` |
| `f3qy7GocYGZV` | `run_nfb_replay.n16.pbatch-30m.flux` | `ex,adm count,near-field c,d` | 16 | `pbatch` | 30m | 0.7 min | 3.2 min | `N/runs/np64` |

The last three rows are the noise-rule repeats. An interim
`compare_weight.py` over np 4/16/32 after reps `a,b` marked `ex` np 16
$E^{*}$ (0.9914) and `ex` np 32 $P$ (0.9620) CLOSE, so np 16 and np 32 were
repeated while np 64 was still queued. The full run over np 4–64 then printed
`VERDICT NEEDS-REPEAT 64`, because `ex` np 64 $P$ (0.9727) was CLOSE, so np 64
was repeated. Every run directory is kept in place for the review.

**Audit (Do step 3), per job:**
- The provenance block shows `In environment /g/g20/stewartj/spack_envs/tuolumne_trilinos`,
  Cray clang 20.0.0, `COMMIT` `13d890d…` and an empty `DIRTY`. The binary md5
  `fef663c0…` equals the stage `MD5`, and `np`/`nodes` are 4/1, 16/4, 32/8 or
  64/16.
- Every `### launch` line has `done=1`. The `rc=139` at np ≥ 16 is the known
  segfault at exit after `REPLAY_DONE` (`Known_issues.md`). np 4 has `rc=0`.
- Every launch log's `REPLAY_CONFIG` matches its tag in `maintain_policy`
  (`exact`/`admissible`), `np` and `partition_weight` (`count`/`near-field`).
- Every `REPLAY_MEDIAN` line in every launch log has `n=12`.
- No job failed the audit, and none was resubmitted.

**Comparison** (`python3 scripts/tuolumne/near_field_balance/compare_weight.py N/runs/np04 N/runs/np16 N/runs/np32 N/runs/np64 --csv N/results/compare_weight.csv`,
rc=0, output teed to `N/results/compare_weight.txt`) after every repeat:

```
== ex np 4
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          2     0.7286     0.0024     0.7256     0.5910     1.9868     0.0000     2.0016     1.3043         12     0.0277     0.2091     0.0240
  near-field          2     0.7908     0.0023     0.7865     0.8595     1.9953     0.0011     2.0100     1.2840         12     0.0594     0.2096     0.0639
  clause E*_near <= 1.02 E*_count: 0.7908 / 0.7286 = 1.0854 FAIL
== ex np 16
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.6174     0.0056     0.6146     0.5562     3.7375     0.0052     3.8429     1.2188         12     0.0251     0.1205     0.0815
  near-field          4     0.6130     0.0047     0.6092     0.7587     3.5387     0.0040     3.6434     1.2088         12     0.0327     0.1205     0.0768
  clause E*_near <= 1.02 E*_count: 0.6130 / 0.6174 = 0.9928 PASS
  clause P_near < 1.00 P_count: 3.5387 / 3.7375 = 0.9468 PASS
== ex np 32
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.5778     0.0076     0.5753     0.5015     5.0209     0.0070     5.3164     1.1901         12     0.0250     0.1060     0.0663
  near-field          4     0.6316     0.0373     0.6282     0.6879     4.8348     0.0054     5.0989     1.1959         12     0.0667     0.1055     0.0871
  clause E*_near < 1.00 E*_count: 0.6316 / 0.5778 = 1.0932 FAIL
  clause P_near < 1.00 P_count: 4.8348 / 5.0209 = 0.9629 PASS
== ex np 64
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.7089     0.0126     0.7065     0.4949     6.5353     0.0111     7.4629     1.1122         12     0.1174     0.0994     0.0916
  near-field          4     0.8032     0.0096     0.7997     0.6978     6.3821     0.0035     7.2392     1.1067         12     0.2154     0.0992     0.1079
  clause E*_near < 1.00 E*_count: 0.8032 / 0.7089 = 1.1329 FAIL
  clause P_near < 1.00 P_count: 6.3821 / 6.5353 = 0.9766 PASS
== adm np 16
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.4681     0.0086     0.4644     0.7452     3.1542     0.0075     3.9534     1.1782          0        n/a        n/a     0.0607
  near-field          4     0.5979     0.0109     0.5912     1.3388     2.9729     0.0055     3.7703     1.1651          2     0.0000     0.0000     0.0988
  clause E*_near <= 1.02 E*_count: 0.5979 / 0.4681 = 1.2772 FAIL
  clause B_near <= B_count + 1: 2 vs 0 FAIL
== adm np 64
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.4652     0.0154     0.4623     0.5830     4.8389     0.0090     8.0004     1.1059          0        n/a        n/a     0.0990
  near-field          4     1.1260     0.0081     1.1209     1.0232     4.4747     0.0110     7.3949     1.1122          8     0.2500     0.1737     0.1038
  clause E*_near <= 1.02 E*_count: 1.1260 / 0.4652 = 2.4204 FAIL
  clause B_near <= B_count + 1: 8 vs 0 FAIL
void check (count P >= 1.5): ex np16 P=3.7375, ex np32 P=5.0209, ex np64 P=6.5353, adm np16 P=3.1542, adm np64 P=4.8389 ok
VERDICT REJECT
```

**Verdict: REJECT** (`VERDICT REJECT`). The void check passes. The `count`
$P$ values are `ex` np 16 3.7375, np 32 5.0209 and np 64 6.5353, and `adm`
np 16 3.1542 and np 64 4.8389, all ≥ 1.5. The clauses, with the near/count
values:

| Clause | near | count | ratio | Result |
| --- | --- | --- | --- | --- |
| `ex` np 4 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.7908 | 0.7286 | 1.0854 | FAIL |
| `ex` np 16 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.6130 | 0.6174 | 0.9928 | PASS |
| `ex` np 32 $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ | 0.6316 | 0.5778 | 1.0932 | FAIL |
| `ex` np 64 $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ | 0.8032 | 0.7089 | 1.1329 | FAIL |
| `ex` np 16 $P_{\text{near}} < P_{\text{count}}$ | 3.5387 | 3.7375 | 0.9468 | PASS |
| `ex` np 32 $P_{\text{near}} < P_{\text{count}}$ | 4.8348 | 5.0209 | 0.9629 | PASS |
| `ex` np 64 $P_{\text{near}} < P_{\text{count}}$ | 6.3821 | 6.5353 | 0.9766 | PASS |
| `adm` np 16 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.5979 | 0.4681 | 1.2772 | FAIL |
| `adm` np 16 $B_{\text{near}} \le B_{\text{count}} + 1$ | 2 | 0 | — | FAIL |
| `adm` np 64 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 1.1260 | 0.4652 | 2.4204 | FAIL |
| `adm` np 64 $B_{\text{near}} \le B_{\text{count}} + 1$ | 8 | 0 | — | FAIL |

Every $E^{*}$ clause at np 32 and 64 fails, and so does every `adm` clause.
The near-field weight lowers $P$ by 2–5 % under `ex`, and by 6–8 % under
`adm`. It never lowers the slowest rank's evaluation wall.

**Risk readings:**
- **R1/R4.** In every `near-field` arm, $P_{\text{inter}}$ stays far above the
  work imbalance the partition targeted (`imbalance=`, the max/mean − 1 of
  pair work). `ex`: 2.01 vs 0.064 (np 4), 3.64 vs 0.077 (np 16), 5.10 vs 0.087
  (np 32), 7.24 vs 0.108 (np 64). `adm`: 3.77 vs 0.099 (np 16), 7.39 vs 0.104
  (np 64). $P_{\text{ghost}}$ is 1.10–1.28 in every arm, so `p2p_total`'s
  imbalance comes from the inter kernel, not ghost communication. R4's
  signature (high $P_{\text{ghost}}$ with $P_{\text{inter}}$ near 1) is absent.
  The R1 signature is present, but at every np including np 4, not only at
  high np. The design's R1 remedy (raise $K$) applies when they disagree only at
  high np. The disagreement at np 4 suggests that the per-rank inter-kernel time
  does not track the pair count. That is an inference from these figures; no
  run tested it.
- **R2.** `ex` `near` $P$ exceeds `adm` `near` $P$: 3.54 vs 2.97 at np 16 (1.19×)
  and 6.38 vs 4.47 at np 64 (1.43×). The `count` arms show the same gap,
  though: 3.74 vs 3.15 (1.18×) and 6.54 vs 4.84 (1.35×). The gap is therefore
  a property of the policy (tree and lists), not of stale or estimated work.
  The `adm` arm, whose work is exact after the setup pass, also leaves
  $P_{\text{inter}}$ at 3.8–7.4 with the work imbalance at about 0.10, so an
  exact-work traversal would not close it. **Decision (mine):** the R2
  condition is not taken as met, and no `Optimizations.md` entry is added
  for it.
- **R3.** `adm` `near` takes 2 (np 16) and 8 (np 64) `Rebalance` actions,
  against 0 for `count`. Every one is `reason=RankImbalance`, with
  `imbalance` 0.096–0.156 (for example `adm_near_np64_a.log`, levels
  2002–2010). This is R3's drifting-work-metric signature. Each Rebalance
  costs `repart_s` 0.25 s and `cpb_s` 0.17 s at np 64. That explains most of
  the `adm` np 64 $E$ (1.12 s vs 0.46 s).
- **R7.** The $S_{\text{near}}/S_{\text{count}}$ ratios are 1.45 (`ex` np 4),
  1.36 (`ex` 16), 1.37 (`ex` 32), 1.41 (`ex` 64), 1.80 (`adm` 16) and
  1.75 (`adm` 64). None exceeds 2, so nothing goes into `Optimizations.md`.
- The `ex` $E$ cost is mostly the repartition. `repart_s` (near vs count) is
  0.059 vs 0.028 at np 4, 0.067 vs 0.025 at np 32 and 0.215 vs 0.117 at np 64,
  while `cpb_s` is unchanged.

**Decisions:**
- Set by the prompt: do not rebuild. `git diff 9ac0492..HEAD -- src examples`
  is empty, so T3's binary was staged.
- Set by the prompt: stage into `N/stage/` although `N/stage/jobs/` exists.
  `stage_nfb.sh` adds only `bin/` and the four record files, and `jobs/` was
  not touched.
- Each `N/stage/jobs/` copy was re-diffed against the committed
  `run_nfb_replay.flux` before submission. The n1 copy is identical, and the
  n4, n8 and n16 copies differ only in their `--nodes`, `-q` and
  `--time-limit` lines (output identical to `## T3`, Step 3). Each copy passes
  `bash -n`.
- The np 16 and np 32 `c,d` repeats were submitted from the interim
  comparison, before the np 64 job had started. Their CLOSE clauses come from
  their own np's reps, so the np 64 result could not change the need for
  them.
- The loop's guard refused a `mkdir -p $N/results` written with the shell
  variable. The same directory written as a literal absolute path was
  allowed.
- The exit segfaults (`rc=139`) left 1536 untracked `tuolumne*-maintain_replay-*.core`
  files (24 MB) in the clone's root, the jobs' working directory. They are
  not committed. The repository root is outside this session's writable
  paths, so they are left for the user to delete.
- Cosmetic design-doc corrections in T4 **Do**: step 1 names
  `9ac0492` and `bash scripts/tuolumne/near_field_balance/stage_nfb.sh`, and
  step 4 names `python3 scripts/tuolumne/near_field_balance/compare_weight.py`.

**Affects:** T5. The verdict is **REJECT**, so T5's **REJECT** branch of
**Fill in** applies:
- the note;
- a `git revert` of every `[NFB-T1]`, `[NFB-T2]` and `[NFB-T3]` commit, newest
  first;
- the `Optimizations.md` entry "Balance near-field P2P work across ranks", with
  these figures and job IDs:
  - `ex` np 32 $E^{*}$ 0.6316/0.5778 = 1.0932, np 64 0.8032/0.7089 = 1.1329;
  - $P$ 0.9629 and 0.9766;
  - jobs `f3qxmmNctALf`, `f3qxp2TPh8iT`, `f3qxmmemrLSb` and `f3qy7GocYGZV`.

The table points to neither R2 nor R4 as the cause. It points to a P2P
inter-kernel time that does not follow pair work (the R1 signature at every
np) and to R3's extra `RankImbalance` Rebalances under `adm`. Name those.

## T4 review

**Verdict:** Passed
**Reviewed:** `17f6739` (`tasks/` only; T4's **Fill in** is nothing in the
tree). `git diff 9ac0492..HEAD -- src tests examples CMakeLists.txt cmake` is
empty, and `git diff 9ac0492..HEAD -- scripts README.md docs` shows only
`3b9a373` (T3, reviewed), so nothing was recompiled.
**Evidence:** implementing session's jobs, output read, no verification job.
Flux shows all seven COMPLETED with return code 0, at the nodes and queues of
the `**Jobs:**` table: `f3qxmkoZxAxo` (1, `pdebug`, wait 0.9 min, run
1.6 min), `f3qxmm5kQLM5` (4, `pdebug`, 1.8, 2.8), `f3qxmmNctALf` (8, `pbatch`,
2.8, 1.6), `f3qxmmemrLSb` (16, `pbatch`, 39.1, 3.2), `f3qxp2BSarsH` (4,
`pdebug`, 0.9, 2.9), `f3qxp2TPh8iT` (8, `pbatch`, 0.6, 1.7), `f3qy7GocYGZV`
(16, `pbatch`, 0.7, 3.2). Provenance: every job log
`N/logs/canopy-nfb-replay.<id>.log` echoes stage `COMMIT` `13d890d…`, empty
`DIRTY`, and binary md5 `fef663c0…` equal to `MD5`; the staged binary and
`build-tuolumne/examples/06_maintain_replay/maintain_replay` still hash to
`fef663c0…`. Completion: each job ends `### nfb status=0`, every `### launch`
line has `done=1` (`rc=139` at np ≥ 16 is the exit segfault in
`Known_issues.md`). Audit re-done independently over all 44 launch logs (4 at
np 4, 16 at np 16, 8 at np 32, 16 at np 64, matching the arms × reps a–d,
np 4 a–b): each has one `REPLAY_DONE`, a `REPLAY_CONFIG` matching its tag in
`maintain_policy`, `np` and `partition_weight`, and only `n=12`
`REPLAY_MEDIAN` lines. `compare_weight.py` at HEAD rerun on the login node
over `N/runs/np04 np16 np32 np64` exits 0, and its output is byte-identical to
`N/results/compare_weight.txt`, ending `VERDICT REJECT` with no
`NEEDS-REPEAT`. Both directions: the void check passes (every `count` $P$ at
np ≥ 16 is 3.15–6.54), and the verdict follows from failing clauses that the
table states with both numbers (`ex` $E^{*}$ at np 4, 32, 64; every `adm`
clause). The `adm` $B$ figures were spot-checked: every `adm_near` log at
np 16 has 2 and at np 64 has 8 `action=Rebalance` lines, all
`reason=RankImbalance`; every `adm_count` log has 0.

Checks made by reading:
- Exit criterion: the `## T4` section holds the comparison table, exactly one
  verdict (REJECT) matching the script's final line, the void check with its
  five values, every $E^{*}$, $P$ and $B$ clause with both numbers and
  PASS/FAIL, and every job's ID, nodes, queue, limit and run time.
- The noise rule was followed: np 16 and 32 were repeated from the interim
  CLOSE clauses, np 64 from the full run's `NEEDS-REPEAT 64`, and the final
  judgement uses four reps at np 16–64.
- The design-doc edits in `17f6739` are the DONE mark, the **Met.**
  paragraph and the logged cosmetic **Do** corrections; no exit criterion,
  rule or tolerance changed.
- No prompt file `tasks/near-field-balance_T4.md` remains.
- The R1–R7 readings and the decision not to record R2 in `Optimizations.md`
  are logged decisions and are not findings.

1. [follow-up] the clone's root holds the 1536 untracked
   `tuolumne*-maintain_replay-*.core` files the exit segfaults left (logged in
   `## T4`); they are outside every session's writable paths, so the user
   deletes them.
2. [follow-up] `tasks/near-field-balance.md:3` still reads
   `**Status:** NOT STARTED` with T1–T4 DONE; the sweep sets the final status.

**Affects:** none

## T5

**Commits:** reverts, newest code commit first: `7ac4ddb` (of `3b9a373`),
`1152e19` (`9ac0492`), `207bc07` (`abb7c6b`), `0e30bc7` (`f3ba289`),
`8267a28` (`8497283`), `27f4b70` (`c364a41`), `bb4aa60` (`095e77c`),
`c16b91a` (`1d21387`), `a5cf32a` (`e4933ce`), `b348e00` (`bb89405`),
`bdb9586` (`96cfa46`), `acb069a` (`77e0061`); `c4604e3` (`[NFB-T5]`
`Optimizations.md`); `c448b49` (hand-over note); `f38eb6e` (note records its
own commit).

**Verdict applied:** REJECT (log `## T4`, passed in `## T4 review`). Nothing
was built, compiled or submitted.

**Beatnik `git -C /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik status --porcelain`,
first thing in the session** (HEAD `b70cfa63b1738de640f9d45f8c3944b3fa9870ef`):

```
 M tasks/ff-evaluate-overheads.md
?? commands.sh
?? "paper/From PME to FMM_ A Modern Approach to Long-Range Force Calculation in GROMACS - 478900c474.pdf"
?? reports/rising_bubble_python_beatnik/
?? reports/steve_large_rollup/
?? reports/steve_profiling/
?? reports/steve_profiling2/
?? scripts/tuolumne/kchg_probe.flux
?? tasks/ff-evaluate-overheads_T3a.md
?? tuolumne1031-profile_bubble-273321.core
?? tuolumne1043-profile_bubble-3161656.core
```

**Same command, last thing before the closing commit:** identical, line for
line (the eleven lines above). Beatnik was touched only by `grep`, `Read`,
`git rev-parse` and `git status --porcelain` (and one `git diff --quiet HEAD`
over the named files, which printed nothing and confirmed they match HEAD).

**Branch check:** `git log --format='%h %s' origin/develop..HEAD` before the
reverts listed exactly the 12 `[NFB-T*]` code commits the prompt named.
`origin/develop` is `d5fe89dcdd0ab1d31ff5123e6d49cab1748798aa`, equal to
`git merge-base origin/develop HEAD`, so it is `<pre-T1 origin/develop>`.

**Reverts:** `git revert --no-edit <sha>` once per commit, newest first; all
12 applied without conflict.
- `git diff d5fe89d..HEAD -- src tests examples scripts README.md docs`:
  empty (0 bytes).
- `git grep -n 'PartitionWeight\|partition_weight\|p2p_leaf_work\|partition-weight\|near_field_balance' -- src tests examples scripts README.md docs`:
  empty, rc=1.
- `grep -n 'Balance near-field P2P work' Optimizations.md`:
  `48:- **Balance near-field P2P work across ranks.** Weighting ParMETIS`.

**B1–B9 anchors** (`grep -nF`, at Beatnik `b70cfa6`; `$B` =
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`):

| § | Command | Output |
| --- | --- | --- |
| B1 | `grep -nF 'enum class FmmEmptyLeafPairs' $B/src/Beatnik_Types.hpp` | `233:enum class FmmEmptyLeafPairs` |
| B2 | `grep -nF 'FmmEmptyLeafPairs empty_leaf_pairs' $B/src/Beatnik_Params.hpp` | `516:    FmmEmptyLeafPairs empty_leaf_pairs = FmmEmptyLeafPairs::All;` |
| B3 | `grep -nF 'switch ( _params.empty_leaf_pairs )' $B/src/Beatnik_FarFieldInterface.hpp` | `1195:        switch ( _params.empty_leaf_pairs )` |
| B4 | `grep -nF 't["br-fmm-empty-leaf-pairs"]' $B/examples/02_adaptive_mesh_bubble/InputFile.hpp` | `558:    t["br-fmm-empty-leaf-pairs"] = {` |
| B5 | `grep -nF 'empty_leaf_pairs=<all\|near_occupied>' $B/examples/02_adaptive_mesh_bubble/profile_bubble.cpp` | `53: *       complete_octants=<0\|1> empty_leaf_pairs=<all\|near_occupied>` |
| B6 | `grep -nF 'CONFIG_FIELDS = (' $B/scripts/tuolumne/steve_profiling/parse_profile.py` | `77:CONFIG_FIELDS = ("theta", "ncrit", "maintain_policy", "complete_octants",` |
| B7 | ``grep -nF '\| `--br-fmm-empty-leaf-pairs`' $B/README.md`` | ``470:\| `--br-fmm-empty-leaf-pairs` \| `empty_leaf_pairs` \| `all` \| **No Python counterpart.** …`` |
| B8 | `grep -nF 'Balance near-field work, not vertex count' $B/Optimizations.md` | `50:- **Balance near-field work, not vertex count, across ranks.** Strong scaling of` |
| B9 | `grep -nF 'canopy@develop +profiling profiling_level=2' $B/systems/tuolumne/spack.yaml` | `16:  - canopy@develop +profiling profiling_level=2 amdgpu_target=gfx942 …` |

**Beatnik anchors that moved since `035c18a`** (the design keeps its
`035c18a` numbers; the note uses these):
- B1 `enum class FmmEmptyLeafPairs`: `:212` → `:233`.
- B2 `FmmEmptyLeafPairs empty_leaf_pairs`: `:490` → `:516`.
- B3 `empty_leaf_pairs` switch in `buildConfig`: `:1191-1199` → `:1195`
  (`buildConfig` at `:1152`).
- B4 help text `:1183-1186` → `:1184`; knob comment `:494-504` → `:497`;
  the option table entry stays at `:558`.
- B5 `### BEATNIK_PROFILE config` printf `:316-335` → `:319`; the grammar
  comment (`:53`) and `--help` grammar (`:236`) did not move.
- B6 `CONFIG_FIELDS` did not move (`:77-78`).
- B7 FMM-tunables sentence `:452-456` → `:454`; `:370`, `:470`, `:497` and
  `:512` did not move.
- B8 the entry "Balance near-field work, not vertex count, across ranks":
  `:65-78` → `:50-62`.
- B9 had no line anchor in the design; its anchor is the `canopy` spec line
  `systems/tuolumne/spack.yaml:16` (the env's `develop:` entry for `canopy`
  is `:36-37`).

**Decisions:**
- Set by the prompt: the **Do** steps ran in the order reverts →
  `Optimizations.md` → note, not note → tree changes, because the note's
  header lists the revert and `Optimizations.md` SHAs. A commit cannot hold
  its own SHA, so the follow-up `docs(tasks)` commit `f38eb6e` adds the
  note's SHA (`c448b49`) to its header. No exit criterion changed.
- Set by the prompt: reverts by `git revert --no-edit`, one commit each,
  git's default `Revert "[NFB-T…] …"` messages.
- Set by the prompt: the `Optimizations.md` entry replaces the bullet
  "Avoid the second ParMETIS solve under `NearFieldWork`" (it named
  `_partition_cells`, which the reverts remove, and was added by the
  `docs(tasks)` commit `8e1091f`, so no revert touched it). The entry names
  neither R2 nor R4, and names the R1 signature at every np and R3's extra
  `RankImbalance` Rebalances, plus one sentence on T1's PartKway rerun.
- Mine: the entry and the note give the $P_{\text{inter}}$ range over every
  `near-field` arm as 2.0–7.4, not the prompt's 2.0–7.2. 7.2 is the `ex`
  maximum (7.24 at np 64); the `adm` np 64 arm has 7.39, and the sentence
  covers every arm. The targeted work imbalance range 0.06–0.11 covers both
  policies.
- Mine: the entry closes with one sentence saying a further attempt should
  first find what the per-rank inter-kernel time tracks.
- Mine: anchors are quoted as `grep -nF` (fixed string) because B5 and B6
  contain `|` and `(`.
- Mine: B9's anchor is in `systems/tuolumne/spack.yaml` rather than
  `systems/tuolumne/claude.md`, since the spack.yaml line is the dependency
  spec itself.
- The B8 sentences are given in the note as a quoted block, to be appended
  after `:62` of Beatnik's `Optimizations.md`. Beatnik itself was not edited.
- The 1536 untracked `tuolumne*-maintain_replay-*.core` files in the clone's
  root were left alone.

**Affects:** none

## T5 review

**Verdict:** Passed
**Reviewed:** `7ac4ddb^..725a22a` (the 12 reverts, `c4604e3`, `c448b49`,
`f38eb6e`, `725a22a`). `git diff d5fe89d..HEAD -- src tests examples scripts README.md docs`
is 0 bytes, and outside `tasks/` the branch differs from `d5fe89d` only in
`Optimizations.md`, so nothing was built or recompiled.
**Evidence:** no job; T5's criterion is checked on the login node, and was
re-run here:
- `git merge-base origin/develop HEAD` = `origin/develop` = `d5fe89d`.
  `git log origin/develop..HEAD` lists 12 `[NFB-T*]` code commits (T1 ×7,
  T2 ×2, T3 ×3) and 12 reverts; each revert's body names its original
  (`7ac4ddb`→`3b9a373`, `1152e19`→`9ac0492`, `207bc07`→`abb7c6b`,
  `0e30bc7`→`f3ba289`, `8267a28`→`8497283`, `27f4b70`→`c364a41`,
  `bb4aa60`→`095e77c`, `c16b91a`→`1d21387`, `a5cf32a`→`e4933ce`,
  `b348e00`→`bb89405`, `bdb9586`→`96cfa46`, `acb069a`→`77e0061`), newest first.
- `git grep` for `NearFieldWork`, `PartitionWeight`, `partition_weight`,
  `p2p_leaf_work`, `partition-weight`, `near_field_balance`,
  `run_ctest_near_field` and `_partition_cells` over the whole tree outside
  `tasks/` finds nothing, so every **Removes** item is gone.
- `grep -n 'Balance near-field P2P work' Optimizations.md` → `:48`; the entry
  gives the `ex` np 32/64 $E^{*}$ and $P$ figures, the failing clause, the four
  job IDs and T4, names neither R2 nor R4 (as T4's **Affects:** says), and
  matches T4's table.
- The note names REJECT, the branch, every code SHA with its revert, the
  `Optimizations.md` and note SHAs, Beatnik HEAD `b70cfa6`, T4's comparison
  output and clause table, and B1–B9 with absolute paths; only B8 carries an
  edit. `git show b70cfa6:<file> | grep -nF '<anchor>'` finds all nine anchors
  at the lines the note gives (233, 516, 1195, 558, 53, 77, 470, 50, 16);
  `:62` of Beatnik's `Optimizations.md` at `b70cfa6` is the line the B8 edit
  follows. The API citations `Canopy_TreePartitioner.hpp:76` and
  `Canopy_Solver.hpp:221` at `f3ba289` are `enum class PartitionWeight` and
  `FmmConfig::partition_weight`.

Checks made by reading: scope is the REJECT **Fill in** (note, reverts,
`Optimizations.md`); removing the "Avoid the second ParMETIS solve" bullet is
a logged decision. `review_checks.py` over the range flagged
`Canopy_TreePartitioner.hpp:677` (M3) and `Canopy_Solver.hpp:625` (S2); both
are `d5fe89d` lines restored by the reverts, not T5 code. No prompt file
`tasks/near-field-balance_T5.md` remains.

1. [follow-up] Beatnik's HEAD is now `3303afa` (a `docs(tasks)`
   ff-evaluate-overheads commit at 15:33:32, during T5's closing commits), so
   its `git status --porcelain` no longer shows ` M tasks/ff-evaluate-overheads.md`
   and `?? tasks/ff-evaluate-overheads_T3a.md`. That commit touches only
   Beatnik's own ff-evaluate-overheads files and is other work, not T5's.
   The nine anchors read the same lines in the current Beatnik tree, so the
   note's line numbers still hold.
2. [follow-up] The 1536 untracked `tuolumne*-maintain_replay-*.core` files in
   the clone's root (T4 review, item 1) remain for the user to delete.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `d5fe89d..b1a266d` (parent of T1's first commit `77e0061` through
the T5 review), the whole `[NFB-T*]`, revert and `docs(tasks)` history.
**Evidence:** no job. The verdict is REJECT, so the feature's end state is the
pre-feature code: `git merge-base origin/develop HEAD` = `origin/develop` =
`d5fe89d`, and `git diff --stat d5fe89d..HEAD -- . ':!tasks'` lists only
`Optimizations.md` (20 insertions). `src`, `tests`, `examples`, `scripts`,
`README.md`, `docs`, CMake are byte-identical to `d5fe89d`, so no test tier
can differ from `develop`'s and nothing was built or run.

Checks:
- Cross-task staleness: `git grep -nE 'NearFieldWork|PartitionWeight|partition_weight|p2p_leaf_work|partition-weight|near_field_balance|run_ctest_near_field|_partition_cells|nfb' -- . ':!tasks'`
  is empty. Everything T1–T3 added (types, overloads, the work pass, tests,
  `--partition-weight`, both script directories) is gone with its docs.
- `review_checks.py --range d5fe89d..HEAD` flags one S4 candidate:
  `H2SCR` at `src/Canopy_TreePartitioner.hpp:763`. That block is in `d5fe89d`
  and was restored by the revert of `96cfa46`, as T5's REJECT **Removes**
  requires (all T1 changes reverted); not a finding.
- `Optimizations.md:46-64` records the rejection with T4's figures and job IDs,
  and the replaced "Avoid the second ParMETIS solve" bullet is gone.
  `Known_issues.md` names nothing from this design.
- `tasks/handover_near-field-balance.md` is committed (`c448b49`, `f38eb6e`),
  names REJECT and carries B1–B9 with only B8 as an edit (checked in
  `## T5 review`).
- No prompt file `tasks/near-field-balance_*.md` remains.
- The doc's Current state describes `d5fe89d`, which is again the code. Known
  risks R1–R8 are settled by T4's REJECT and the `Optimizations.md` entry
  (R1 and R3 signatures named there; R2, R4 not indicated by T4's table).
  The status line read NOT STARTED; it is set to COMPLETE with this sweep.

1. [follow-up] The `H2 SCRATCH` diag block (`src/Canopy_TreePartitioner.hpp:757-766`
   on `develop`) prints a granularity bound for a finished investigation. T1
   removed it and the REJECT revert restored it; removing it on `develop` is
   its own small change.
2. [follow-up] The 1536 untracked `tuolumne*-maintain_replay-*.core` files in
   the clone's root remain for the user to delete (T4 review, T5 review).

**Affects:** none
