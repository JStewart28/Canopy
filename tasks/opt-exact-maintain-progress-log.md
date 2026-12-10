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

## O1

**Commits:** `f316097` `[O1] re-key migrated particles with TreeBuilder::rebin`;
`c1c54d1` `[O1] docs(tasks)` (design corrections: bounding-box pad);
`7122ffc` `[O1] sort_particles_by_leaf: throw when particle keys and AoSoA differ in size`;
`93d087d` `[O1] docs(tasks)` (Fill in, Do 6); the docs commit that follows
(DONE + this section).
**Jobs:** final gate `fKyyveeb1` (wrapper ID `alloc:f3q8u4ArSfdh:fKyyveeb1`),
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux o1 'TreeBuilder|MultiSolve|LaplaceSolve|CartesianTaylorSolve'`;
log `build-tuolumne/canopy-ctest-opt-exact-maintain.fKyyveeb1.log`;
`build-tuolumne/ctest-oem-o1-serial.fKyyveeb1.LastTest.log`,
`build-tuolumne/ctest-oem-o1-hip.fKyyveeb1.LastTest.log`. Passing direction:
provenance HEAD `7122ffc`, empty `git status --porcelain -- src examples tests`,
SERIAL 24/24, HIP 16/16, both `rc=0`; it ended 2 s before its time limit, which the wrapper
had cut to end inside allocation `f3q8u4ArSfdh`. An earlier gate `f3zH2AStw` (same script and
arguments, HEAD `f316097`, before the `sort_particles_by_leaf` check) also
passed 24/24 + 16/16; its logs are kept beside it. Failure direction (step 6),
run directly in the allocation, not committed: re-key skipped in
`_rekey_migrated` (`const RebinResult r{ 0, 0 };` in place of the `rebin`
call), `Canopy_Test_MultiSolve_MPI_SERIAL` rebuilt, then
`flux run -n <np> --cores-per-task=1 tests/Canopy_Test_MultiSolve_MPI_SERIAL --gtest_filter=MultiSolve.MigrateRekeyMatchesBuild`
for np 1-4; logs `build-tuolumne/o1_step6/step6_np{1..4}.log` (before the
check) and `step6b_np{1..4}.log` (after it).

- **Decisions (from the task prompt).** `_rekey_migrated` calls
  `_builder.rebin` directly, not `Solver::_rebin`, so the step stays under
  `builder_build`. Leaf totals are `long long` sums of `global_count` over
  `is_leaf` cells; `global_count` and `RebinResult::strays` are global, so no
  extra `MPI_Allreduce` is needed and the branch is the same on every rank.
- **The stray premise did not hold (user decision A).** The pair
  `lo = 0.49543508709194095`, `hi = 0.9449261518806791` still gives
  `c - h > lo` in bare double, but `compute_global_bounding_box`
  (`TreeBuilder.hpp:606-614`) pads each face by `1e-10 * width` first. A debug
  run printed root `c = 0x1.70bb839fd03dep-1`, `hw = 0x1.cc4762bdfde89p-3`,
  so `c - hw = 0.4954350870469919 < lo` and `c + hw = 0.9449261519256282 > hi`:
  zero strays, and the `lo` particle had key 788. The user chose to keep the
  `build()` fallback as defensive code, to have `rebinRootRounding` assert
  `strays == 0` with neither extreme `ROOT_KEY`, and to change step 6 to
  skipping the re-key. The design doc (Approach O1, Deliberate deviations
  bullet 1, Do 3/6, R1) now states this (`c1c54d1`).
- **Step 6, and a bug only running revealed (user decision: fix it in O1).**
  With the re-key skipped, `MigrateRekeyMatchesBuild` passed at np 1-2: no
  particle changes rank in that cloud, so the stale keys stay correct. At np 3-4
  it segfaulted after the `auto_maintain` repartition (np 3 rank 0, np 4
  rank 3). `particle_keys()` kept its pre-migration extent, and
  `sort_particles_by_leaf`'s classify kernel read `pk( i )` for every index
  of the larger AoSoA. The user asked for the crash to be fixed in this task,
  so `sort_particles_by_leaf` now throws `std::logic_error` when the two sizes
  differ (`7122ffc`). Every caller re-keys exactly `particles.size()`
  particles after migration (`_num_local_after = particles.size()`,
  `TreePartitioner.hpp:1053`; `tstP2P.hpp:72,722` and `tstSingleSolve.hpp:147`
  build with `num_local`), so the check cannot fire on a correct path.
  Step 6 after the fix: np 1-2 OK; np 3 `C++ exception with description
  "Canopy::TreePartitioner::sort_particles_by_leaf: builder has 201 particle
  keys for 185 particles; build() or rebin() the current particles first"
  thrown in the test body.` (and `195 ... for 209` on another rank); np 4
  `"... builder has 198 particle keys for 195 particles; ..."`. Source
  restored; the rebuilt binaries are the ones gate `fKyyveeb1` ran.
- **Fallback count.** 0 `[Canopy diag] rekey fallback` lines in
  `ctest-oem-o1-serial.fKyyveeb1.LastTest.log` (and 0 in the HIP log, and in
  both `f3zH2AStw` logs).
- **Tagged lines.** With the design's `sed`/`grep`, restricted to
  ctest entries of the four stems, O0 gives 1686 lines. Every one appears in
  O1's log with the same multiplicity, and O1's only extra lines are 25, printed
  by `MigrateRekeyMatchesBuild` (its `partition`, `refresh_ownership` and
  `auto_maintain` diag lines). Ranks interleave their output, so splitting by
  `[ RUN ]` markers misattributed 5 of `AutoMaintain`'s lines to the new test.
  The comparison was therefore done as a multiset: O0 ⊆ O1, and O1 − O0
  consists only of the new test's lines. `compare_tagged_lines.py` was not used
  because its tag set differs from the design's.
- **New tests at every rank count.** `MigrateRekeyMatchesBuild` and
  `rebinRootRounding` report `OK` on every rank of SERIAL np 1-6 (21 + 21 lines) and
  HIP np 1-4 (10 + 10).
- **`-Wall -Wextra`, `tstMultiSolve` SERIAL.** The baseline was compiled from
  `git archive` of HEAD `2cd4167` (source identical to `5c0363b`) put first on
  the include path, rather than from the edited tree. After: archive of
  `7122ffc` (and of `f316097`). Both give the same 8 warnings
  (`CommunicationPlan.hpp` unused `ownership` ×2, `DownwardSweep.hpp` unused
  `depth` ×2, `TreeBuilder.hpp` `-Wreorder-ctor` ×2 and unused `inf` ×2),
  none in a changed file. Lists: `build-tuolumne/oem_o1_wextra_{before,after}.txt`;
  helper `build-tuolumne/wextra_multisolve.sh <tag> [srcroot]`.
- **Flow comments.** `migrate()` and `rebalance()` list `rebin` after the
  migration. `setup()`/`rebuild()` go through `_full_setup`, whose second
  `build` stays (Out of scope), so their comments keep it; all four lose a
  trailing `→ build` after `sort_by_leaf` that no code runs, and
  `rebalance()`'s comment loses a `builder.update` step that no code runs.
- **Build.** Only the eight `Canopy_Test_<S>_MPI_{SERIAL,HIP}` targets, each
  `make` under `timeout 540`, repeated until rc 0 (several passes ended at the
  timeout, none on an error). The session ran across three allocations and
  a login node, so the work was split by allocation stops.

**Affects:** V1 — the fallback count on the gate is 0, and the bounding-box pad
predicts 0 in the suite as well; `builder_build` after O1 times `rebin` alone.
O3 — `Canopy_TreePartitioner.hpp` gains a size check in
`sort_particles_by_leaf` (`[O1]` commit `7122ffc`), not in `partition_cells`;
a V1 revert of O1 also reverts it.

## O1 review

**Verdict:** Passed
**Reviewed:** `f316097^..b88cffc` (code: `f316097`, `7122ffc`; `c1c54d1`,
`93d087d`, `b88cffc` are docs only)
**Evidence:** implementing session's job `fKyyveeb1`, output read in full —
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux o1 'TreeBuilder|MultiSolve|LaplaceSolve|CartesianTaylorSolve'`,
log `build-tuolumne/canopy-ctest-opt-exact-maintain.fKyyveeb1.log`. Flux:
COMPLETED, returncode 0, queue wait under 1 s (inside allocation
`f3q8u4ArSfdh`), run time 11.1 min. Provenance: HEAD `7122ffc` (every later
commit touches only `tasks/`), empty `git status --porcelain -- src examples
tests`, md5 of all 8 binaries. SERIAL `0 tests failed out of 24` (4 stems ×
np 1-6), `rc=0`; HIP `0 tests failed out of 16` (4 × np 1-4), `rc=0`, so every
entry that passed in O0 for these stems passes. Failure direction read from
`build-tuolumne/o1_step6/step6b_np{1..4}.log`: with the re-key skipped,
`MigrateRekeyMatchesBuild` is `OK` on the 3 ranks of np 1-2 and `FAILED` on all
7 ranks of np 3-4, each with `sort_particles_by_leaf`'s "builder has N particle
keys for M particles" `std::logic_error`, as **Met.** states. Tagged-line
multiset comparison, fallback count (0) and `-Wall -Wextra` lists taken from
the O1 section; not recomputed.

Diff: four files, all in **Fill in** (the `sort_particles_by_leaf` check was
added to **Fill in** by user decision, `93d087d`). `_rekey_migrated` follows
**Do** 1: leaf totals read before and after `_builder.rebin` (not `_rebin`),
throw naming both totals and the strays, fallback `build()` and the rank-0
`[Canopy diag] rekey fallback` line on `_comm` under profiling. Both branches
depend only on global values (`global_count`, `RebinResult::strays`). Both
calls sit inside the existing `TIMER_BUILDER_BUILD` scopes; every caller of
`_finish_topology_*` (`migrate`, `rebalance`, `auto_maintain`,
`_auto_maintain_admissible`) runs `_builder.build()` just before the
migration, so `rebin`'s mirrors are valid. **Removes** checked: no
post-migration `build` outside the fallback; `git grep 'Rebuild particle_keys'`
hits only `tasks/`. Flow comments match the log's account. Convention greps:
no `KOKKOS_ENABLE`/`MPI_COMM_WORLD` added in `src/`, no history words,
`Canopy_Profiling.hpp` unchanged, `README.md` untouched by O1, all code commits
`[O1]`-prefixed. `review_checks.py` candidates (5 K4 deep_copies) are all in
test setup and were dismissed. No prompt file `tasks/opt-exact-maintain_O1.md`
remains.

1. [follow-up] `src/Canopy_TreePartitioner.hpp:1292` — the size check throws
   on the ranks whose counts differ only; a rank whose key count happens to
   match would go on into later collectives and hang rather than fail. It
   fires only on a precondition violation (in step 6 every rank threw), and it
   replaces a segfault, so it is not charged to O1.

**Affects:** none

## O2

**Commits:** `66edec0` `[O2] presorted, parallel finalize of the indexed communication plan`;
`75aebbb` `[O2] scripts` (step 6 and step 7 batch scripts); the `[O2]` docs
commit that follows (design doc DONE + this section).
**Jobs:** gate `f3q9qEnWxQ9m`,
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux o2 'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|MultiSolve'`;
log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3q9qEnWxQ9m.log`,
`build-tuolumne/ctest-oem-o2-{serial,hip}.f3q9qEnWxQ9m.LastTest.log`. Passing
direction: HEAD `66edec0`, empty `git status --porcelain -- src examples tests`,
SERIAL 30/30 (299 s), HIP 20/20 (175 s), both `rc=0`, job exit 0, 8.2 min.
Step 6 `f3q9hzr1jUWs`, `scripts/tuolumne/run_oem_o2_threads.flux` (no
arguments); log `build-tuolumne/canopy-oem-o2-threads.f3q9hzr1jUWs.log`. Passing
direction: HEAD `66edec0`, clean `src`, `OMP_NUM_THREADS=8`,
`*IndexedMatchesLegacy*` (`testIndexedMatchesLegacyDeep`, `…Basic`,
`liveSetIndexedMatchesLegacy`) `PASSED 3 tests` on every rank, `N=1 rc=0`,
`N=4 rc=0`. Step 7 `f3q9cu1SmdzP`, `scripts/tuolumne/run_oem_o2_fail.flux` (no
arguments); log `build-tuolumne/canopy-oem-o2-fail.f3q9cu1SmdzP.log`. Failing
direction, as intended: the log's provenance shows the one-line broken diff,
`testIndexedMatchesLegacyBasic` `FAILED` on both ranks, `np=2 rc=1`.

- **Decisions (from the task prompt).** The hash-driven finalizers
  (`finalize_m2l_plan`, `finalize_p2p_plan`) and `sort_interaction_lists` are
  untouched; only the declaration comment of `sort_interaction_lists` changes,
  "(both builds)" → "(hash-driven build)". Map entries are created serially in
  ascending target order with `try_emplace`, no `reserve`. A target key already
  in the map throws `std::logic_error` ("… two target cells share key <k>"),
  the guard against two fill iterations writing one list (R4); the code before
  O2 merged such lists silently.
- **Members and helper.** `std::vector<int> _key_rank` (per cell of the last
  `build()`, position in ascending `(key, index)` order) and its scratch
  `_key_order`, filled at the end of `build_index_tables` by `std::iota` and a
  `std::sort` with the comparator key, then index: a strict order (R3).
  Grouping scratch, reused per build: `_group_offsets` (`n_cells + 1`),
  `_group_sources`, `_group_scratch` (`std::vector<std::pair<int,int>>`),
  `_group_targets`, and the list-pointer arrays `_m2l_fill_lists`,
  `_p2p_fill_lists`. No `Kokkos::View`. The helper is
  `inline void impl::group_by_target_ranked( const std::vector<std::pair<int,int>>& pairs, const std::vector<int>& source_rank, int n_cells, std::vector<int>& offsets, std::vector<int>& sources, std::vector<std::pair<int,int>>& scratch )`:
  counting sort by `source_rank[p.second]` into `scratch`, then a stable
  counting sort of `scratch` by `p.first` into `sources`. Each scatter advances
  `offsets[k]` in place and the final one shifts `offsets` back by one, so it
  needs no per-call cursor vector (the old helper allocated one). The fill is
  one `Kokkos::parallel_for` per finalizer
  (`"finalize_m2l_fill_lists"`, `"finalize_p2p_fill_lists"`) over
  `RangePolicy<DefaultHostExecutionSpace>`, capturing raw pointers by value;
  iteration `i` resizes and writes only `*lists[i]`.
- **`<numeric>`** is added to the header's includes for `std::iota`.
- **Why rank order equals the old sort.** `MortonKey` is `uint64_t`, and both
  `std::sort` on `(key, index)` pairs and the unsigned radix sort order by key;
  a target never lists one source key twice, so ties never arise in a list.
  The gate's `testIndexedMatchesLegacy*` and the step 6 run confirm it.
- **Step 7 failure text.** With
  `list[list.size() - 1 - j] = { cell[s].key, s };` in the M2L fill,
  `Canopy_Test_CommunicationPlan_MPI_SERIAL --gtest_filter='*IndexedMatchesLegacyBasic*'`
  at np 2: `tests/tstCommunicationPlan.hpp:135: Failure  Expected equality of
  these values:  sources … it->second … m2l list of 2126061` (and 1475 more
  "m2l list of <key>" failures across both ranks, none "p2p list of"), ending
  `[  FAILED  ] CommunicationPlan.testIndexedMatchesLegacyBasic`. The broken
  build reversed only the M2L fill, so the P2P lists stayed equal. Source
  restored (`git status --porcelain -- src` empty, `src` equal to `66edec0`)
  and all ten targets rebuilt before steps 6 and the gate ran.
- **Tagged lines.** Helper `build-tuolumne/oem_tagged_compare.sh <base> <new> '<stems>'`
  keeps a `LastTest.log`'s output of the ctest entries `^Canopy_Test_(<stems>)_MPI_SERIAL_np_[1-6]$`
  (by its `N/M Testing:` headers), applies the design's `sed`/`grep`, sorts
  and diffs. O0 vs O2 for the five stems: 1700 vs 1725 lines, no O0 line
  missing, and the 25 extra lines equal, line for line, the 25 that O0 vs O1
  gives for `MultiSolve|LaplaceSolve` (O1's `MigrateRekeyMatchesBuild`, which
  is at HEAD). O1 vs O2 on `MultiSolve|LaplaceSolve`: 1425 = 1425, multisets
  equal. So with O1's test lines removed, O2's tagged lines match O0's.
- **`-Wall -Wextra`, `tstCommunicationPlan` SERIAL.** Helper
  `build-tuolumne/wextra_commplan.sh <tag> [srcroot]` (adapted from
  `wextra_multisolve.sh`; compiles `build-tuolumne/tests/SERIAL/tstCommunicationPlan_SERIAL.cpp`).
  Before: `git archive 2cd4167` (`src`/`tests` equal to `5c0363b`); after:
  `git archive 66edec0`. Both give the same 6 warnings: `CommunicationPlan.hpp`
  unused parameter `ownership` ×2, `TreeBuilder.hpp` `-Wreorder-ctor` ×2 and
  unused variable `inf` ×2 (host and gfx942 passes). O2 adds none. Lists:
  `build-tuolumne/oem_o2_wextra_{before,after}.txt`.
- **Build.** Only the ten `Canopy_Test_<S>_MPI_{SERIAL,HIP}` targets, each pass
  `timeout 540 make -j 32 <targets>` until rc 0 (three passes for the first
  build, three for the rebuild after step 7; the cut passes ended at the
  timeout, never on an error). No warning names `Canopy_CommunicationPlan.hpp`
  (only Kokkos HIP occupancy warnings). Log of the first build:
  `build-tuolumne/oem_o2_build.log`.
- **Removes, checked.** `git grep -n for_each_target_group` hits only `tasks/`;
  neither indexed finalizer contains `sort_interaction_lists` or `std::sort`;
  "both builds" appears nowhere in `src/`. The indexed-build section comment
  above `build_index_tables` now says the hash-driven build sorts its lists and
  the indexed build orders sources by `_key_rank` while grouping. Convention
  greps against `5c0363b`: no `KOKKOS_ENABLE_`/`MPI_COMM_WORLD` added in `src/`,
  no history words in `src tests examples`, `src/Canopy_Profiling.hpp`
  unchanged, `README.md` untouched by O2.
- **Design doc.** "Current state" bullet on the indexed finalizers rewritten to
  describe the O2 grouping (it said they sort every list).
- **Optimization opportunity.** `build_index_tables` now runs an
  $O(n \log n)$ `std::sort` of the cell indices on every `build()`, timed under
  `commplan_cell_map_fill`. If the `cells` vector handed to `build()` is
  already in key order (not verified here), a `std::is_sorted` check could set
  `_key_rank[i] = i` in $O(n)$. V1's `comm_plan_build` delta should be read
  with this cost included. Not added to `Optimizations.md` (outside this
  loop's writable paths).

**Affects:** V1 — `comm_plan_build` after O2 includes the new `_key_rank` sort
in `commplan_cell_map_fill` and loses the per-list sorts in
`commplan_finalize_m2l` / `commplan_finalize_p2p`; judge the sum, not the
finalize keys alone.

## O2 review

**Verdict:** Passed
**Reviewed:** `66edec0^..f2ca55a` (code: `66edec0`; `75aebbb` adds the step 6
and step 7 batch scripts; `f2ca55a` is docs only)
**Evidence:** implementing session's jobs, output read in full. Gate
`f3q9qEnWxQ9m`, `scripts/tuolumne/run_ctest_opt_exact_maintain.flux o2 'CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|MultiSolve'`,
log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3q9qEnWxQ9m.log`: Flux
COMPLETED, returncode 0, queue wait 62 s, run time 8.3 min. Provenance HEAD
`66edec0` (every later commit touches only `scripts/` or `tasks/`), empty
`git status --porcelain -- src examples tests`, all 10 binaries built after the
commit. SERIAL `0 tests failed out of 30` (5 stems × np 1-6), HIP `0 tests
failed out of 20` (5 × np 1-4), both `rc=0`, so every entry that passed in O0
for these stems passes. Tagged lines recomputed with
`build-tuolumne/oem_tagged_compare.sh`: O0 vs O2 on
`CommunicationPlan|DownwardSweep|FarFieldContract` 300 = 300, multisets equal;
O1 vs O2 on `MultiSolve|LaplaceSolve` 1425 = 1425, multisets equal (O1's
review accepted its 25 extra test lines over O0). Step 6 `f3q9hzr1jUWs`
(`run_oem_o2_threads.flux`, log `build-tuolumne/canopy-oem-o2-threads.f3q9hzr1jUWs.log`):
COMPLETED, returncode 0, queue wait 10 s, run 36 s; HEAD `66edec0`, clean
tree, the HIP binary's md5 equals the gate's, `OMP_NUM_THREADS=8`,
`--cores-per-task=8`, `PASSED 3 tests` on every rank, `N=1 rc=0`, `N=4 rc=0`.
The installed Kokkos defines `KOKKOS_ENABLE_OPENMP`, so the host fill ran on
the OpenMP space with 8 threads. Failure direction, step 7 `f3q9cu1SmdzP`
(`run_oem_o2_fail.flux`, log `build-tuolumne/canopy-oem-o2-fail.f3q9cu1SmdzP.log`):
FAILED, returncode 1, as intended; its provenance prints the one-line
reversed-fill diff on top of `66edec0`; `testIndexedMatchesLegacyBasic`
`FAILED` on both ranks with 1476 "m2l list of" failures and no "p2p list of",
`np=2 rc=1`. `-Wall -Wextra` lists `build-tuolumne/oem_o2_wextra_{before,after}.txt`
differ only in the `/tmp` source root and one line number: the same 6
warnings.

Diff: `src/Canopy_CommunicationPlan.hpp` only, all in **Fill in**, plus the two
batch scripts **Do** 6 allows under `scripts/tuolumne/`. `_key_rank` is filled
at the end of `build_index_tables` with a `(key, index)` comparator, a strict
order (R3). `impl::group_by_target_ranked` matches its declared contract: the
first counting sort by source rank, the second scatter iterates `scratch` in
order and so is stable by target, `offsets` is shifted back to group starts,
inputs are `const`. Each finalizer creates map entries serially in ascending
target order with `try_emplace`, no `reserve`, and throws `std::logic_error`
on a duplicate key; the host `parallel_for` over
`RangePolicy<DefaultHostExecutionSpace>` captures only local raw pointers, and
iteration `i` writes only `*lists[i]`. Both finalizers run in `build()` after
`build_index_tables` on the same `cells`, and `build()` clears both plan maps
first, so `try_emplace` cannot meet a previous build's entry. Send, receive and
ghost handling is unchanged. **Removes** checked: `git grep for_each_target_group`
hits only `tasks/`; neither indexed finalizer calls `sort_interaction_lists`
or `std::sort`; the one remaining "both builds" (`tests/tstLaplaceSolve.hpp:262`)
is about profiling builds, unrelated. Convention greps against `5c0363b`: no
`KOKKOS_ENABLE_`/`MPI_COMM_WORLD`/history words added in `src/`,
`Canopy_Profiling.hpp` unchanged, `README.md` untouched by O2's commits, no
`Kokkos::View` added, public `M2LPlan`/`P2PPlan` unchanged, all commits
`[O2]`-prefixed. `review_checks.py` found nothing else. No prompt file
`tasks/opt-exact-maintain_O2.md` remains.

1. [follow-up] `src/Canopy_CommunicationPlan.hpp:1564`, `:1628` — the
   duplicate-key throw fires only on a rank whose emissions reach the shared
   key; other ranks would go on into later collectives and hang. It fires
   only on a precondition violation and replaces a silent list merge, so it
   is not charged to O2 (same pattern as O1 review item 1).
2. [follow-up] The O2 section's optimization opportunity (skip the
   `_key_order` sort when `cells` is already in key order) is not in
   `Optimizations.md`, which this loop cannot write; record it there when a
   session can.

**Affects:** none

## O3

**Commits:** `b378eb4` `[O3-timers] partition_graph and partition_parmetis timers in partition_cells`;
`56b53aa` `[O3] partition graph without per-edge hashing`; `db36861`
`[O3] scripts: step 4 failure-direction run`; the `[O3] docs(tasks)` commit
that follows (design doc DONE + this section).
**Jobs:** gate `f3qAWUDdyRJ7`,
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux o3 'TreePartitioner|MultiSolve|LaplaceSolve'`;
log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3qAWUDdyRJ7.log`,
`build-tuolumne/ctest-oem-o3-{serial,hip}.f3qAWUDdyRJ7.LastTest.log`. Passing
direction: HEAD `db36861` (src equal to `56b53aa`), empty
`git status --porcelain -- src examples tests`, SERIAL 18/18 (195 s), HIP
12/12 (108 s), both `rc=0`, job exit 0. Step 4 `f3qAPJbtX2By`,
`scripts/tuolumne/run_oem_o3_fail.flux` (no arguments); log
`build-tuolumne/canopy-oem-o3-fail.f3qAPJbtX2By.log`. Failing direction, as
intended: provenance shows the one-line diff
`add_edge( lattice_to_key( nbu, c.depth ), 1 )` → `…, 2 )`; the binary still
passes its 19 tests (`np=3 rc=0`, the weight is not checked by any test), and
its `partition` hashes differ from O0's.

- **Decisions (from the task prompt).** Each timed region is its own brace
  block holding a `CANOPY_SCOPED_TIMER_DETAILED` guard (the macro's guard name
  pastes `__LINE__` unexpanded, so two in one scope would collide). The
  locals later code reads (`vtx`, `n`, `band_cells`, `num_bands`, `ncon`,
  `result`, `vtxdist`, `gid_of_m`, `m_of_gid`, `n_local`, `xadj`, `adjncy`,
  `adjwgt`, `vwgt`) are declared before the `partition_graph` block and
  assigned inside it; `n_keep` and `all_parts` before the `partition_parmetis`
  block. `deepest` and `g_lo` are read only inside the graph block and stay
  there. No lambda, no `std::optional<ScopedTimer>`. The `_comm_size == 1`
  early return is inside the `partition_graph` block. The part-range check,
  the `result` fill and the profiling block are outside both blocks.
  `[O3-timers]` is the same statements in the same order (declarations with
  constructor arguments became `assign` calls) plus two keys in
  `Canopy_Profiling.hpp`; no `PhaseEntry` table changes.
- **Sorted lookup.** `inline int impl::find_sorted_key( const std::vector<std::pair<MortonKey,int>>&, MortonKey )`
  next to `partition_cells`: `std::lower_bound` on `.first` and an equality
  test, `-1` when absent. `partition_cells` builds `m_by_key` (`(cells[vtx[m]].key, m)`
  for every `m`, `std::sort`); keys are distinct (sentinel bit,
  `ROOT_KEY = 1`), so the lookup equals `m_of_key.find`. `add_edge` pushes
  nothing on `-1`. `<utility>` added to the includes. The returned `result`
  map is unchanged.
- **Shifted-key sort.** After the vertex loop, `std::vector<MortonKey> shifted( cells.size() )`
  holds `cells[i].key << 3*(deepest - depth)` for each vertex `i`; the sort
  compares `shifted`, then depth, as the comparator did.
- **Step 4 differing line.** np 3 MultiSolve `[Canopy diag] partition`
  lines: O0 (`ctest-oem-o0-serial.fBeDtas9H.LastTest.log`) 77, fail run 79 (O1's
  test adds 2); 47 of O0's 77 are absent from the fail run (47 of O1's 79 as
  well). First O0 line missing:
  `[Canopy diag] partition method=AdaptiveRepart np=3 nverts=122 B=3 bands=3-4,5-5,6-6 band_cells=48,24,24 imbalance=2.1050,1.3750,1.7500,1.0000 pc_pairs=72 pc_cut=0.0417 pc_cut_vote=0.0833 ranks_without_leaf=0 hash=0x73725a869ce547bc`;
  first fail-run line absent from O0:
  `[Canopy diag] partition method=AdaptiveRepart np=3 nverts=122 B=3 bands=3-4,5-5,6-6 band_cells=48,24,24 imbalance=2.1050,1.1250,1.0000,1.0000 pc_pairs=72 pc_cut=0.0139 pc_cut_vote=0.0139 ranks_without_leaf=0 hash=0x3ea6d8b73859d83c`.
  Source restored (`git status --porcelain -- src` empty) and the six targets
  rebuilt before the gate.
- **Tagged lines** (`build-tuolumne/oem_tagged_compare.sh`). O0 vs O3, three
  stems: 1497 vs 1522, no O0 line missing, and the 25 extra lines are
  identical to the 25 O0 vs O1 gives on `MultiSolve|LaplaceSolve`
  (`MigrateRekeyMatchesBuild`). O1 (`ctest-oem-o1-serial.fKyyveeb1.LastTest.log`)
  vs O3 on `MultiSolve|LaplaceSolve`: 1425 = 1425, multisets equal. O0 vs O3
  on `TreePartitioner`: 97 = 97, equal.
- **`-Wall -Wextra`, `tstTreePartitioner` SERIAL.** Helper
  `build-tuolumne/wextra_partitioner.sh <tag> [srcroot]` (from
  `wextra_commplan.sh`). Before `git archive 2cd4167`, after
  `git archive 56b53aa`: the same 4 warnings (`TreeBuilder.hpp` unused
  `inf` ×2, `-Wreorder-ctor` ×2). Lists
  `build-tuolumne/oem_o3_wextra_{before,after}.txt`.
- **Build.** Only the six `Canopy_Test_{TreePartitioner,MultiSolve,LaplaceSolve}_MPI_{SERIAL,HIP}`
  targets. `timeout 90 make` never got past the MultiSolve SERIAL TU (one
  compile exceeds 90 s; four cut passes), so each build ran detached through
  `build-tuolumne/oem_o3_make.sh <log> <targets>` and was polled to
  `BUILD_RC=0`: `oem_o3_timers_build.log`, `oem_o3_build.log`,
  `oem_o3_fail_build.log` (MultiSolve SERIAL only), `oem_o3_rebuild.log`. No
  warning names `Canopy_TreePartitioner.hpp` or `Canopy_Profiling.hpp` (only
  Kokkos HIP occupancy warnings). No `.clang-tidy` or `compile_commands.json`,
  so clang-tidy was not run.
- **Removes, checked.** `grep -rn m_of_key src/` empty; the vertex sort
  comparator reads `shifted[]` only. Convention greps: no
  `KOKKOS_ENABLE_`/`MPI_COMM_WORLD`/`Kokkos::View`/history words in the O3
  diffs; `git diff 5c0363b -- src/Canopy_Profiling.hpp` is two added lines.
- **Design doc.** O3 entry, Approach O3 and "Current state" re-cited to the
  code as it is (`partition_cells` `:400-769`, sort `:432-441`, `m_by_key`
  `:531-534`, helper `:384-398`, early return `:474-479`, profiling block
  `:679-766`); Removes lists the removed items without line numbers.
- **Optimization opportunity.** `partition_graph` still builds `m_by_key` by
  an $O(n \log n)$ sort each call; `vtx` is already in shifted-key order, and
  for vertices of one depth that is key order, so a per-depth merge (or
  key-sorted `cells` input, if `TreeBuilder` guarantees it) would make it
  $O(n)$. The `std::unordered_map` `result` fill and `_cell_owner_map` lookups
  in the supplier loop remain hash-driven. Not added to `Optimizations.md`
  (outside this loop's writable paths).

**Affects:** V1 — `partition_graph` and `partition_parmetis` (level 2) exist
under `partition`/`repartition`, from `[O3-timers]` (`b378eb4`); a REJECT
reverts `[O3]` (`56b53aa`) alone and must leave `[O3-timers]` in place.

## O3 review

**Verdict:** Passed
**Reviewed:** `b378eb4^..39deb12` (code: `b378eb4` `[O3-timers]`, `56b53aa`
`[O3]`; `db36861` adds the step 4 batch script; `39deb12` is docs only)
**Evidence:** implementing session's jobs, output read in full. Gate
`f3qAWUDdyRJ7`, `scripts/tuolumne/run_ctest_opt_exact_maintain.flux o3 'TreePartitioner|MultiSolve|LaplaceSolve'`,
log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3qAWUDdyRJ7.log`: Flux
COMPLETED, returncode 0, queue wait under 1 s, run time 5.4 min. Provenance HEAD
`db36861` (src equal to `56b53aa`; every later commit touches only `tasks/`),
empty `git status --porcelain -- src examples tests`, all 6 binaries built
after `56b53aa`. SERIAL `0 tests failed out of 18` (3 stems × np 1-6), HIP
`0 tests failed out of 12` (3 × np 1-4), both `rc=0`, so every entry that
passed in O0 for these stems passes; `LaplaceSolve.bitForBitArtifacts` `OK` on
np 1 and both np 2 ranks. Tagged lines recomputed with
`build-tuolumne/oem_tagged_compare.sh`: O0 vs O3 on `TreePartitioner` 97 = 97,
multisets equal; O1 vs O3 on `MultiSolve|LaplaceSolve` 1425 = 1425, multisets
equal (O1's review accepted its 25 extra lines over O0), so every `partition`
and `refresh_ownership` hash is unchanged. Failure direction, step 4
`f3qAPJbtX2By` (`scripts/tuolumne/run_oem_o3_fail.flux`, log
`build-tuolumne/canopy-oem-o3-fail.f3qAPJbtX2By.log`): COMPLETED, queue wait
under 1 s, run 3.3 min; provenance prints the one-line neighbour-weight
`1` → `2` diff on top of `db36861`; recomputed: 47 of O0's 77 np 3 MultiSolve
`[Canopy diag] partition` lines are absent from the run's 79, as **Met.**
states. `-Wall -Wextra` lists `build-tuolumne/oem_o3_wextra_{before,after}.txt`:
the same 4 warnings.

Diff: `src/Canopy_Profiling.hpp` (two added keys) and
`src/Canopy_TreePartitioner.hpp`, both in **Fill in**, plus the step 4 batch
script under `scripts/tuolumne/`. `[O3-timers]` read with `git diff -w`: the
same statements in the same order, locals hoisted before the two brace blocks
and assigned inside them, the `_comm_size == 1` early return inside the
`partition_graph` block, `partition_parmetis` spanning `MPI_Comm_split`
through `MPI_Allgatherv`; no collective moved relative to any branch. `[O3]`:
`shifted` computed once per vertex and the comparator orders by
`(shifted, depth)` exactly as before; `m_by_key` holds `(cells[vtx[m]].key, m)`
sorted, keys distinct, and `impl::find_sorted_key` returns the same `m` that
`m_of_key.find` did, so edge order and weights are unchanged. **Removes**
checked: `git grep m_of_key` empty outside `tasks/`; the vertex comparator
reads only `shifted`. Convention greps against `5c0363b`: no
`KOKKOS_ENABLE_`/`MPI_COMM_WORLD`/`Kokkos::View` added in `src/`, no history
words in the O3 diffs, `README.md` untouched, commits prefixed `[O3-timers]`
and `[O3]` with no mixing, so V1 can revert `56b53aa` alone. `review_checks.py`
raised one M3 candidate (`MPI_Allgatherv` of `local_parts`), a host
`std::vector`, dismissed. No prompt file `tasks/opt-exact-maintain_O3.md`
remains.

**Affects:** none

## V1j

**Commits:** none of code; only the docs commit that records this section.

**Jobs:** `f3qAcudUXfZ9` — `scripts/tuolumne/opt_profile/run_opt_profile.flux`;
staged `/p/lustre5/stewartj/Canopy/opt_exact-maintain/stage_b7a915f`
(`COMMIT` `b7a915f3b9860b93a6553b0cb957d0c1a99db9a3`, `DIRTY` empty); output
`/p/lustre5/stewartj/Canopy/opt_exact-maintain/runs_b7a915f`; job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qAcudUXfZ9.log`;
pending: read by `V1`.

- **Checks.** `git status --porcelain -- src examples` empty;
  `git log 56b53aa..HEAD` holds only `db36861` (`scripts/tuolumne/run_oem_o3_fail.flux`),
  `39deb12` and `b7a915f` (`tasks/` only).
- **Decisions (given by the prompt).** The clone's
  `scripts/tuolumne/opt_profile` is used, run from the clone root.
  `build-tuolumne/` is used as configured (`RelWithDebInfo`,
  `Canopy_ENABLE_PROFILING=ON`, `Canopy_PROFILING_LEVEL=2`, as the baseline),
  not reconfigured. No extra scaling or replay arguments. Stage and output
  directories are `stage_$SHA`/`runs_$SHA` with `SHA=b7a915f` taken at staging.
- **Build.** `bash build-tuolumne/oem_o3_make.sh build-tuolumne/v1j_make.log
  scaling_breakdown scaling_breakdown_ct maintain_replay` under `nohup … &`
  (the helper lacks the execute bit, so it is invoked through `bash`; the
  first attempt without `bash` exited 126 before running make). Log
  `build-tuolumne/v1j_make.log` ends `BUILD_RC=0`; no line names
  `Canopy_Solver.hpp`, `Canopy_CommunicationPlan.hpp`,
  `Canopy_TreePartitioner.hpp` or `Canopy_Profiling.hpp`; the only warnings
  are Kokkos HIP occupancy (`-Wpass-failed`).
- **Stage/submit.** `stage_opt_profile.sh` rc 0; `COMMIT` equals
  `git rev-parse HEAD`, `DIRTY` empty. Submitted through `$TASKLOOP_SUBMIT`
  (rc 0); `flux jobs` showed `R` on `tuolumne[1018-1021]` seconds later.
- **Design-doc corrections.** "Current state" baseline bullet rewritten: the
  baseline is complete (`JOBID` `f3pyUehLtCaK`, log ends `### suite status=0`).
  V1j **Submits:** names the clone's copy only and gives about 20 min run time
  (baseline `f3pyUehLtCaK` ran 17.5 min).
- **Wait estimate.** The job started immediately (recent pdebug waits were
  0-40 min); about 20 min of run time remains, estimate 22 min.

**Affects:** `V1` reads this job's output: job `f3qAcudUXfZ9`, `SHA` `b7a915f`,
`/p/lustre5/stewartj/Canopy/opt_exact-maintain/stage_b7a915f` and
`/p/lustre5/stewartj/Canopy/opt_exact-maintain/runs_b7a915f`.

## V1j review

**Verdict:** Passed
**Reviewed:** `3f0c45c` (docs only; V1j has no code commits). The staged
binaries are of `b7a915f`, whose `src`/`examples` equal O3's `56b53aa`; O1-O3
each have a Passed review.
**Evidence:** submit task, verified without a verification job. Flux knows
job `f3qAcudUXfZ9` (`RUN`, submitted and started within 1 s, on
`tuolumne[1018-1021]`). `stage_b7a915f/COMMIT` is
`b7a915f3b9860b93a6553b0cb957d0c1a99db9a3` = `git rev-parse b7a915f`, and
`DIRTY` is empty; every commit after `b7a915f` touches only `tasks/`. The
staged binaries were written after `56b53aa` was committed. The job log's
provenance block echoes that `COMMIT`, an empty uncommitted list, the build
config (`RelWithDebInfo`, profiling on, level 2, as the baseline) and the md5 of
the three staged binaries. Every launch runs `${STAGE}/bin/*`; the only other
paths the script reads are the replay dataset and the output directory.
`build-tuolumne/v1j_make.log` ends `BUILD_RC=0`, names none of the four changed
headers, and its only warnings are Kokkos HIP `-Wpass-failed` occupancy ones.
Whether the suite passes is V1's question (step 1).

No findings. No prompt file `tasks/opt-exact-maintain_V1j.md` remains.

**Affects:** none

## V1 — acceptance rule changed to "any improvement"; O3 accepted

**Commits:** none of code. The design-doc change is in the working tree with
the V1 session's uncommitted `README.md` edits.

**Jobs:** none new. The numbers below are the V1 session's, from
`/p/lustre5/stewartj/Canopy/opt_exact-maintain/compare_b7a915f.csv` (job
`f3qAcudUXfZ9`) and `compare_b7a915f_r2.csv` (job `f3qAsWEVeaeK`), against
baseline `f3pyUehLtCaK`.

- **Decision (user).** An optimization is kept when its target metric shows
  any improvement (> 0 %), not only at 5 % or more: a smaller gain is still a
  gain. `scripts/tuolumne/opt_profile/README.md` ("The acceptance rule") and
  `opt_profile.py` (`--threshold` default 0, KEEP when the improvement is
  above it) say so in this clone, on `develop`, and in the clones whose
  designs are not yet implemented (basis-math, m2l-kernel, solve-modes,
  sweep-comm), whose design docs were changed to match; admissible-maintain
  and ilist-build are already merged and untouched, and no verdict of theirs
  changes under the new rule. The 5 % `drv_call_wall` regression rule still
  applies. The
  design's V1 step 6, step 4 (second run now on $(-10, 10)$ %), the end-state
  paragraph, Current state and R5 say so.
- **Why O3 changes verdict.** The V1 session judged O3 REJECT and committed
  the revert `8cc17df`: `rep_exact_*:maintain:repartition`, summed over np 1
  and 4, went from 41.1 ms to 39.1 ms (+5.0 %, run 1) and 40.2 ms (+2.2 %,
  run 2), mean +3.6 %, below 5 %. Under the new rule +3.6 % > 0, so **O3 is
  KEEP**. No other verdict changes: O1 was kept above 5 %, and O2 (+8.2 %) is
  rejected by its `drv_call_wall` regression (`rep_exact_np04` maintain
  −10.2 %, from `commplan_finalize_p2p` at np 4 rising 23.1 → 100.0 ms), not
  by the threshold.
- **What V1 still has to do for O3.** `git revert 8cc17df` (prefix `[O3]`) to
  restore `56b53aa`; rewrite README's "Partition cost on small trees" per V1
  step 6 KEEP for O3 (the uncommitted draft currently says "not applied");
  include O3's restoration in the step 7 gate `v`.

**Affects:** V1 — O3 is KEEP; undo revert `8cc17df` and write O3's README
entry as kept. The prompt `tasks/opt-exact-maintain_V1.md` is updated to
match.

## V1

**Commits:** `[V1]` README commits `ae1f106` (O1 kept, O2 rejected) and
`e1353c8` (O3 kept); O2 revert `ee647b8` (of `66edec0`); O3 revert `8cc17df`
(of `56b53aa`, made under the 5 % rule) and its undo `ecf6a35` (`[O3]`,
restores `56b53aa`); the docs commit that records this section.
**Jobs:**
- `f3qAcudUXfZ9` (V1j), `scripts/tuolumne/opt_profile/run_opt_profile.flux`,
  stage `/p/lustre5/stewartj/Canopy/opt_exact-maintain/stage_b7a915f`, output
  `/p/lustre5/stewartj/Canopy/opt_exact-maintain/runs_b7a915f`, log
  `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qAcudUXfZ9.log`:
  `INACTIVE`, exit 0; provenance `commit:` `b7a915f3b9860b93a6553b0cb957d0c1a99db9a3`
  = `stage_b7a915f/COMMIT`, empty uncommitted list; all twelve launches have
  done markers (the four 16-rank ones `rc=139`), ends `### suite status=0`.
- `f3qAsWEVeaeK` (step 4, second run), same script and stage, output
  `/p/lustre5/stewartj/Canopy/opt_exact-maintain/runs_b7a915f_r2`, log
  `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qAsWEVeaeK.log`:
  `INACTIVE`, exit 0, ran 13:19:38-13:34:57; same provenance commit; twelve
  done markers (the same four `rc=139`), ends `### suite status=0`.
- `f3qBJZHwmsKd` (step 7, gate `v`),
  `scripts/tuolumne/run_ctest_opt_exact_maintain.flux v 'TreeBuilder|TreePartitioner|CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|CartesianTaylorSolve|MultiSolve'`;
  log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3qBJZHwmsKd.log`,
  `build-tuolumne/ctest-oem-v-{serial,hip}.f3qBJZHwmsKd.LastTest.log`:
  `INACTIVE`, exit 0, 14:14:35-14:30:23; provenance `git HEAD`
  `e1353c8` (O2 reverted, O3 restored), binaries built from 13:50 on, after
  `ecf6a35`. SERIAL `100% tests passed, 0 tests failed out of 48`
  (`ctest SERIAL rc=0`), HIP `… out of 32` (`ctest HIP rc=0`): every entry
  that passed in O0 passes.

- **Decisions (from the prompt).** README for a kept O2 or O3 is a rewrite,
  not a delete; only O1's own entry is deleted on KEEP. A REJECT reverts code
  commits only (O1 `7122ffc`, `f316097`; O2 `66edec0`; O3 `56b53aa`), never
  `[O0]`, `[O3-timers]` `b378eb4` or the `tasks/`/`scripts/`-only `[O<k>]`
  commits. `rc=139` on `lap_np16`, `lap_w16`, `ct_np16`, `ct_w16` is README
  Known Issues "Multi-node HIP runs of `scaling_breakdown` segfault at exit"
  (the baseline `f3pyUehLtCaK` shows the same four); the `*.core` files in
  the run directories stay. Step 4: O3's first-run improvement (+5.0 %) is in
  the second-run window, so the second run was submitted first and O1/O2
  settled while it ran. Acceptance threshold is > 0 % (user decision, section
  "V1 — acceptance rule changed" above); the 5 % `drv_call_wall` rule is
  unchanged. O3 is judged on the mean of its two runs.
- **`compare`, run 1** (`python3 scripts/tuolumne/opt_profile/opt_profile.py
  compare /p/lustre5/stewartj/Canopy/opt_baseline/runs $D/runs_b7a915f --csv
  $D/compare_b7a915f.csv` with the three `--metric` specs of **Do** 3), rc 0:
  ```
  KEEP rep_exact_*:maintain:builder_build: base 3.518570e-02 s  new 1.299450e-03 s  improvement +96.3% (threshold 0%)
  KEEP rep_exact_*:maintain:comm_plan_build: base 7.598148e-01 s  new 6.975446e-01 s  improvement +8.2% (threshold 0%)
  KEEP rep_exact_*:maintain:repartition: base 4.112169e-02 s  new 3.907286e-02 s  improvement +5.0% (threshold 0%)
  ```
  Under the earlier 5 % default the same run printed the same numbers with
  `repartition` REJECT (rc 1).
- **`compare`, run 2** (same, `$D/runs_b7a915f_r2`, `--csv
  $D/compare_b7a915f_r2.csv`), rc 0:
  ```
  KEEP rep_exact_*:maintain:builder_build: base 3.518570e-02 s  new 1.360008e-03 s  improvement +96.1% (threshold 0%)
  KEEP rep_exact_*:maintain:comm_plan_build: base 7.598148e-01 s  new 6.935333e-01 s  improvement +8.7% (threshold 0%)
  KEEP rep_exact_*:maintain:repartition: base 4.112169e-02 s  new 4.021702e-02 s  improvement +2.2% (threshold 0%)
  ```
- **`drv_call_wall` rows at or below −5 %.**
  - `rep_exact_np04 maintain` −10.2 % (run 1), −11.5 % (run 2). Attributable
    to O2: in the same rows `commplan_finalize_p2p` goes 23.1 → 100.0 ms
    (−333 %) and `comm_plan_build` 202.6 → 247.5 ms (−22.2 %), while O1's
    `builder_build` improves 93.7 % and O3's `repartition` 2.8 % (run 1). The
    maintain call runs O1 (`_rekey_migrated`), O2 (indexed finalizers) and O3
    (`partition_cells`); only O2's code regresses.
  - `lap_w16 warmA` −8.8 % (run 1; −3.6 % in run 2): a solve (immediate
    second solve), no maintenance; the deltas are `m2l_allreduce` (−34 %),
    `dn_pre_m2l`, `dn_post_m2l`. None of O1 (`_finish_topology_*`), O2 (plan
    build) or O3 (`partition_cells`) runs in it. Not attributable.
  - `lap_np01 warmB` −8.1 % (run 2; −4.5 % in run 1): a solve after step 5;
    deltas in `dn_build_ilist` and `downward_total`. No changed code runs.
    Not attributable.
  - `lap_np04 cold` −9.3 % (run 2; −0.4 % in run 1): the first solve after
    setup; deltas in `m2l_comm`, `m2l_allreduce`, `ilist_s5_csr_build`. No
    changed code runs. Not attributable.
- **Verdicts.**
  - **O1 KEEP**: `builder_build` +96.3 % (35.19 → 1.30 ms), +96.1 % in run 2;
    no attributable regression. Commits `f316097`, `7122ffc` present. README:
    "Replace the second tree build of a maintenance call with `rebin`"
    deleted; "Build the rebin mirrors only when `rebin` needs them" rewritten
    to the residual (`_full_setup`'s first build, once per `setup()`,
    `rebuild()` or escape; not measured) (`ae1f106`).
  - **O2 REJECT**: `comm_plan_build` +8.2 % (759.8 → 697.5 ms; +8.7 % in run
    2) clears the threshold, but the attributable `rep_exact_np04 maintain`
    `drv_call_wall` regression (−10.2 %) rejects it. Reverted `ee647b8`.
    README "Rebuild the communication plan incrementally, or into flat arrays"
    keeps its text and ends with the measured sentence and job IDs.
  - **O3 KEEP**: `repartition` +5.0 % and +2.2 %, mean +3.6 % > 0 %; no
    attributable regression. `56b53aa` present again via `ecf6a35`. README
    "Partition cost on small trees" holds only the serial-METIS candidate
    (noting it changes the partition and the np 2
    `LaplaceSolve.bitForBitArtifacts` references), one sentence that the graph
    uses a key-sorted lookup, and the measured sentence (`e1353c8`).
- **`partition_graph` / `partition_parmetis`** (new keys, no baseline row, so
  from `opt_profile.py summary`, `maintain` median of the slowest rank): run 1
  `rep_exact_np01` `partition_graph` 1.453 ms; `rep_exact_np04`
  `partition_graph` 8.859 ms, `partition_parmetis` 7.493 ms. Run 2: 1.544 ms;
  9.028 ms, 7.652 ms. At np 1 `partition_cells` returns after the vertex sort,
  so there is no `partition_parmetis` row.
- **Rekey fallback count.** 0 `[Canopy diag] rekey fallback` lines in
  `$D/runs_b7a915f/rep_*.log` (and 0 in `runs_b7a915f_r2`). `maintain_replay`
  calls `Profiling::set_reporting(false)`
  (`examples/06_maintain_replay/maintain_replay.cpp:627`), and the line prints
  only when reporting is enabled, so this zero is not evidence on its own; O1's
  gate count is 0 (`ctest-oem-o1-serial.fKyyveeb1.LastTest.log` and the HIP
  log).
- **Build.** The 16 targets `Canopy_Test_<S>_MPI_{SERIAL,HIP}` of the eight
  stems, `nohup bash build-tuolumne/oem_o3_make.sh build-tuolumne/v1_make.log
  …`, at HEAD `e1353c8` (`src` = `56b53aa` with `66edec0` reverted): log ends
  `BUILD_RC=0`; no warning names `Canopy_Solver.hpp`,
  `Canopy_CommunicationPlan.hpp` or `Canopy_TreePartitioner.hpp`; every warning
  is a Kokkos HIP `-Wpass-failed` occupancy one. Two earlier attempts were
  stopped by hand, not failed: the first when O3 was reverted under the 5 %
  rule, the second when the rule changed (logs
  `build-tuolumne/v1_make_aborted{,2}.log`).
- **README scope.** `git diff 5c0363b -- README.md` has four hunks: the three
  Future Optimizations regions of the four named entries, and `:425` (the
  `opt_profile/` pointer), which comes from `5902fb6`, a commit before O0, not
  from V1.
- **Design doc.** "Current state" bullets on the indexed finalizers (O2
  reverted) and on `partition_cells` (O3 restored, line numbers of the
  restored file) rewritten.

**Affects:** the sweep — O2's code is reverted (`ee647b8`), so the O2-only
items (`_key_rank`, `group_by_target_ranked`, the O2 scripts' targets) are no
longer in `src/`; O3's `b378eb4` timers and `56b53aa` are in.

## O3 review

**Verdict:** Passed
**Reviewed:** `ecf6a35` (`[O3]` restore, the revert of `8cc17df`), against
the earlier Passed review of `b378eb4^..39deb12`. `git diff 56b53aa HEAD --
src/Canopy_TreePartitioner.hpp src/Canopy_Profiling.hpp` is empty, and
`git diff 8cc17df^ ecf6a35` touches no file under `src/`: the restored code is
byte for byte the reviewed `56b53aa`. The only `src/` difference between
`56b53aa` and HEAD is O2's revert `ee647b8` in `Canopy_CommunicationPlan.hpp`.
**Evidence:** V1's gate `v` `f3qBJZHwmsKd`,
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux v` with all eight O0
stems; log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3qBJZHwmsKd.log`.
Flux COMPLETED, returncode 0, queue wait under 1 s, run time 15.8 min.
Provenance HEAD `e1353c8` (every later commit touches only `tasks/`), empty
`git status --porcelain -- src examples tests`, all 16 binaries built from
13:50 on, after `ecf6a35` (13:49). SERIAL `0 tests failed out of 48`, HIP
`0 tests failed out of 32`, both `rc=0`: every entry that passed in O0 passes;
`LaplaceSolve.bitForBitArtifacts` `OK` on np 1 and both np 2 ranks. Tagged
lines recomputed with `build-tuolumne/oem_tagged_compare.sh` on
`ctest-oem-v-serial.f3qBJZHwmsKd.LastTest.log`: O3 gate (`f3qAWUDdyRJ7`) vs
`v` on `TreePartitioner|MultiSolve|LaplaceSolve` 1522 = 1522, multisets
equal; O0 vs `v` on `TreePartitioner` 97 = 97, equal; O1 vs `v` on O1's four
stems 1711 = 1711, equal. So every `partition` and `refresh_ownership` hash is
unchanged with O3 restored and O2 reverted. The failure direction (step 4,
`f3qAPJbtX2By`) ran on the same O3 source and stands.

The design doc's "Current state" citations for `partition_cells` (`:389`,
`:417`, `:474`, `:550`, `:599`, `:680`) match the restored file. `grep -rn
m_of_key src/` is empty. No prompt file `tasks/opt-exact-maintain_O3.md`
remains. No findings.

**Affects:** none

## V1 review

**Verdict:** Passed
**Reviewed:** `ee647b8^..299fdf0`, V1's commits: `ee647b8` (revert of O2
`66edec0`), `8cc17df` (revert of O3 under the 5 % rule), `ae1f106` and
`e1353c8` (`[V1]` README), `ecf6a35` (`[O3]` restore), `51cc6ac` and
`299fdf0` (docs, prompt removal). `f260d87` (`opt_profile` acceptance rule)
and `3a6d614` (design change) in the same range are the user decision of the
section "V1 — acceptance rule changed", not V1's code, and were not reviewed
as such.
**Evidence:** implementing session's jobs, output read. Suite run 1
`f3qAcudUXfZ9` and run 2 `f3qAsWEVeaeK` (`scripts/tuolumne/opt_profile/run_opt_profile.flux`,
stage `stage_b7a915f`, logs `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.<id>.log`):
Flux COMPLETED, returncode 0, queue wait 1 s each, run 18.0 and 15.3 min;
provenance `commit:` equals `stage_b7a915f/COMMIT`, empty uncommitted list;
twelve done markers each, only `lap_np16`, `lap_w16`, `ct_np16`, `ct_w16` at
`rc=139` (README Known Issues); both end `### suite status=0`. Baseline has
`rep_exact_np01.log`, `rep_exact_np04.log`, `JOBID` `f3pyUehLtCaK`.
`opt_profile.py compare` re-run here with exactly the three metrics (CSV to
`/tmp`): the six metric lines equal the V1 section's character for character
(`builder_build` +96.3 / +96.1 %, `comm_plan_build` +8.2 / +8.7 %,
`repartition` +5.0 / +2.2 %, mean +3.6 %). `drv_call_wall` rows at or below
−5 % recomputed: run 1 `lap_w16 warmA` −8.8 %, `rep_exact_np04 maintain`
−10.2 %; run 2 `lap_np01 warmB` −8.1 %, `lap_np04 cold` −9.3 %,
`rep_exact_np04 maintain` −11.5 % — the set the log lists. In the
`rep_exact_np04 maintain` rows `commplan_finalize_p2p` rises 23.1 → 100.0 ms
(−333 % / −335 %) while `builder_build` improves 93.7 / 93.3 % and
`repartition` +2.8 / −0.5 %, so the regression is O2's, and O2 is the one
reverted. Gate `v` `f3qBJZHwmsKd` (`scripts/tuolumne/run_ctest_opt_exact_maintain.flux v`,
all eight O0 stems, log `build-tuolumne/canopy-ctest-opt-exact-maintain.f3qBJZHwmsKd.log`):
COMPLETED, returncode 0, queue wait under 1 s, run 15.8 min; HEAD `e1353c8`
(every later commit touches only `tasks/`), empty `git status --porcelain`
output, all 16 binaries built 13:50-14:14, after `ecf6a35` (13:49); SERIAL
`0 tests failed out of 48`, HIP `0 tests failed out of 32`, both `rc=0`.
`build-tuolumne/v1_make.log` ends `BUILD_RC=0` and no warning names a changed
header. The reject direction is shown by O2: above threshold on its metric,
rejected by the attributable regression, reverted.

Agreement of `git log`, `README.md` and the verdicts: `git diff 66edec0^ HEAD
-- src/Canopy_CommunicationPlan.hpp` is empty (O2 fully reverted; `git grep`
finds no `_key_rank` or `group_by_target_ranked`, and
`impl::for_each_target_group` is back); `git diff 56b53aa HEAD --
src/Canopy_TreePartitioner.hpp src/Canopy_Profiling.hpp` is empty (O3 and its
timers present); `f316097`, `7122ffc` present (O1). `git diff 5c0363b --
README.md`: O1's entry deleted; the rebin-mirrors entry is the
`_full_setup` residual, "Not measured"; "Partition cost on small trees" holds
the serial-METIS candidate with its `bitForBitArtifacts` caveat, the
sorted-lookup sentence and the measured sentence with both job IDs; the
communication-plan entry keeps its text and ends with O2's measured sentence
and job ID. The only other hunk (`:425`) is from `5902fb6`, before O0.
Reverts were made with `git revert`, none of `[O0]` or `[O3-timers]`.
Convention greps against `5c0363b`: no `KOKKOS_ENABLE_`/`MPI_COMM_WORLD` and
no history words added in `src`, `tests` or `README.md`. `review_checks.py`
found no candidates. No prompt file `tasks/opt-exact-maintain_V1.md`
remains.

1. [follow-up] `tasks/opt-exact-maintain.md:3` — the status line still reads
   NOT STARTED with every task DONE; the sweep sets it to COMPLETE.
2. [follow-up] `scripts/tuolumne/run_oem_o2_threads.flux`,
   `run_oem_o2_fail.flux` verify the reverted O2; they now exercise only
   `*IndexedMatchesLegacy*` of the code as it is. The sweep decides whether
   they stay.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `38df2dc^..HEAD` (= `5c0363b`'s descendants through `40c2a19`).
Code at HEAD against `5c0363b`: `src/Canopy_Solver.hpp` (O1),
`src/Canopy_TreePartitioner.hpp` (O1 size check, `[O3-timers]`, O3),
`src/Canopy_Profiling.hpp` (two keys), `tests/tstMultiSolve.hpp`,
`tests/tstTreeBuilder.hpp` (O1 tests); `src/Canopy_CommunicationPlan.hpp` is
identical to `5c0363b` (O2 `66edec0` reverted by `ee647b8`). The other non-`tasks/`
files in the range (`CLAUDE.md`, `optimizations.md`, `scripts/tuolumne/opt_profile/`,
the `README.md` `:425` pointer) come from `5902fb6`, `4d0fbd2` and the
`develop` merge `ac3d84f`, not from this feature's tasks.
**Evidence:** V1's gate `v` `f3qBJZHwmsKd`, output read — the full tier (all
eight O0 stems, SERIAL np 1-6 and HIP np 1-4),
`scripts/tuolumne/run_ctest_opt_exact_maintain.flux v '<eight stems>'`, log
`build-tuolumne/canopy-ctest-opt-exact-maintain.f3qBJZHwmsKd.log`. Flux
COMPLETED, returncode 0, submitted and started 14:14:35, run 15.8 min, queue
wait under 1 s. Provenance `git HEAD` `e1353c8`; `git diff e1353c8 HEAD`
touches only `tasks/`; the porcelain status line is empty; all 16 binaries
dated 13:50-14:14, after the last `src/` commit `ecf6a35`. SERIAL
`100% tests passed, 0 tests failed out of 48`, `ctest SERIAL rc=0`; HIP
`0 tests failed out of 32`, `ctest HIP rc=0`. The failure direction of each
kept optimization stands from its task (O1 step 6 `build-tuolumne/o1_step6/step6b_np*.log`,
O3 step 4 `f3qAPJbtX2By`), on source equal to HEAD's for those files. The
suite verdicts (`f3qAcudUXfZ9`, `f3qAsWEVeaeK`) were re-checked by the V1
review and are not repeated.

Cross-task checks. Everything the kept tasks added is used:
`_rekey_migrated` (`Canopy_Solver.hpp:1035`, `:1076`), `impl::find_sorted_key`
(`Canopy_TreePartitioner.hpp:550`), `TIMER_PARTITION_GRAPH` / `_PARMETIS`
(`:417`, `:599`), both new tests registered (`tstMultiSolve.hpp:1531`,
`tstTreeBuilder.hpp:1489`). Every **Removes** still holds: `git grep` of
`m_of_key`, "Rebuild particle_keys", `_key_rank`, `group_by_target_ranked`
in `src tests examples README.md` is empty; no post-migration `build` in
`_finish_topology_*` outside `_rekey_migrated`'s fallback; O2's removals are
undone by its revert, as V1 decided. Conventions are applied the same way
across tasks: every code commit is `[O1]`, `[O2]`, `[O3-timers]` or `[O3]`
prefixed, or a `git revert`; `git diff 5c0363b -- src/Canopy_Profiling.hpp` is
two added lines; no `KOKKOS_ENABLE_` and no history words added in `src`,
`tests`, `README.md`; `MPI_COMM_WORLD` appears only in the new tests, not in
`src/`; no `Kokkos::View` added in `src/`. `review_checks.py` over the range:
5 K4 `deep_copy` candidates, all test setup, and the M3 `MPI_Allgatherv` of a
host `std::vector` (`Canopy_TreePartitioner.hpp:664`) — all dismissed, as in
the O1 and O3 reviews. The design doc's "Current state" citations were checked
against HEAD (`TreeBuilder.hpp:1118`, `:1170-1174`, `:1180-1181`, `:1660`;
`CommunicationPlan.hpp:1470`; `TreePartitioner.hpp:389`, `:417`, `:474`,
`:550`, `:599`, `:680`; `maintain_replay.cpp:627`) and match. No prompt file
`tasks/opt-exact-maintain_*.md` remains. Known risks: R1 did not occur (0
fallbacks on the gates); R2 did not occur; R3 and R4 are moot with O2
reverted; R5 occurred as predicted (O3 kept at +3.6 %); R8 closed by V1j; R6
and R7 remain general cautions for any rerun or merge.

1. [nit] `scripts/tuolumne/run_oem_o2_threads.flux`, `run_oem_o2_fail.flux` —
   they verified O2, which is reverted. Kept: they are the scripts of the jobs
   the O2 section's **Jobs:** line cites, their headers name the O2 steps they
   ran, and they run only existing tests (the failure build is a manual edit,
   not part of the script), so they do nothing wrong on the current code.
2. [follow-up] `optimizations.md` holds none of this feature's opportunities.
   The O3 section's (build `m_by_key` without the $O(n \log n)$ sort; the
   hash-driven `result` fill and `_cell_owner_map` lookups in the supplier
   loop) applies to kept code and belongs there; the O2 one is moot. The file
   is outside this loop's writable paths.
3. [follow-up] O1 review item 1 stands: `sort_particles_by_leaf`'s size check
   (`Canopy_TreePartitioner.hpp:1336`) throws only on ranks whose counts differ.

**Affects:** none
