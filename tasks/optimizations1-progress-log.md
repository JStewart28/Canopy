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

## T2

**Commits:** `d71c7e4` `[O1]`; `b491e5b`, `e7cbdc2`, `a47f260`, `9fe78fa`
`[O2]` (the last three touch `MultiSolve.sharedOccupancy` only, and land
after `[O3]`); `21e887c` `[O3]`; `01f0f2d` and this section's follow-up
`[docs]` commit (design doc and log).
**Jobs:** `f3qKuAsRYWzj`, `scripts/tuolumne/run_ctest_optimizations1.flux t2
'DownwardSweep|MultiSolve'` (unchanged, `c760c8b`), job log
`build-tuolumne/canopy-ctest-opt1.f3qKuAsRYWzj.log`, LastTest logs
`build-tuolumne/ctest-opt1-t2-{serial,hip}.f3qKuAsRYWzj.LastTest.log`.
`rc_serial=0 rc_hip=0`, SERIAL 12/12, HIP 8/8. Both directions shown:
`sortKeyTableCache` builds `1 1 2` (reuse on unchanged keys, rebuild on
changed keys) at every rank count on both backends; `sharedOccupancy`
generation unchanged across unchanged solves and new after the flip (np 1–6
SERIAL: `43 43 46`, `37 37 40`, `47 47 50`, `46 46 49`, `47 47 50`,
`51 51 54`; HIP np 1–4 the same as SERIAL np 1–4), both components on the
solver's generation after every solve (`components_on_other 0 0 0`), fields
`==` on SERIAL (`field_mismatch 0 0 0`); `occupancyCompaction`'s bad
occupancy `p2_rel` 6.1e-01–1.0, so the `> 1e-6` check still fails the bad run.
An earlier Gate, `f3qKoLixmRgT` (HEAD `e7cbdc2`), failed only
`sharedOccupancy` at np ≥ 2 on both backends with `Cabana::deep_copy:
Attempted to deep copy AoSoA objects of different sizes` (a test bug, below);
its logs are `build-tuolumne/canopy-ctest-opt1.f3qKoLixmRgT.log` and
`ctest-opt1-t2-{serial,hip}.f3qKoLixmRgT.LastTest.log`.

Decisions taken as given (not reopened):
- Tasks are not reviewed one by one; T2 depended only on T1 being DONE, and
  one `review-task` sweep after all tasks decides COMPLETE.
- `sharedOccupancy` compares potentials and gradients `==` on SERIAL only;
  on HIP it asserts only the generation behaviour (`Known_issues.md`, HIP not
  bit-reproducible; `P2POccupancyCompaction` has no HIP tolerance to reuse).
- Read-only diagnostics added for the test, and nothing else public beyond
  the design's: `std::uint64_t cell_occupancy_generation() const` on
  `DownwardSweep` and `P2P`, `const CellOccupancy<memory_space>&
  cell_occupancy() const` on `Solver`.

Signatures added: `int TreePartitioner::sorted_key_table_builds() const`;
`template <class MemorySpace> struct CellOccupancy` with `bool update( const
std::vector<CellInfo>& )` and `detail::next_cell_occupancy_generation()`
(`src/Canopy_TreeBuilder.hpp`); `void set_cell_occupancy( const
CellOccupancy<memory_space>& )` on `DownwardSweep` and `P2P`; the three
diagnostics above. `detail::compact_csr_by_occupancy` and
`detail::compact_nbr_list_by_occupancy` take the occupancy as a separate
template parameter `OccView`, because `CellOccupancy::occupied` is a
`View<const int*>` and the other arguments are `View<int*>` (my call; no
caller outside the two components).

Implementation choices (mine):
- O1: the Views are reallocated only when the cell count changes, otherwise
  rewritten in place on a rebuild; a rebuild happens after the previous
  call's kernels have finished (the gather fences), and the host-to-device
  `deep_copy` fences too. Validity is the key comparison only; `rebin` does
  not invalidate.
- O2: `CellOccupancy::update` compares the cells with its host copy without
  allocating and returns early when they match. On a change it reallocates
  `"cell_occupied"` if the extent differs, otherwise calls `Kokkos::fence`
  before the in-place `deep_copy` (R6; the code comment says so). Each
  component stores the handed-in occupancy's public fields in
  `CellOccupancy<memory_space> _cell_occupancy` (its private host vector and
  device View stay empty, so no $O(\text{cells})$ copy) and owns a private
  `_own_cell_occupancy` behind the `std::vector<CellInfo>` overload, which
  checks setup and the cell count with the existing texts, updates the own
  occupancy and forwards. Generation 0 means "none set". The
  `CellOccupancy` overload throws `std::invalid_argument` "the occupancy's
  extent differs from the cell count of the last setup()" for a wrong extent.
- O3: the five host mirrors are created next to the output buffers (only when
  the build count changes); each position View is copied down once after its
  scan. The fallback path keeps its explicit `Kokkos::fence()` before the
  copy. `detail::read_view_entry` had no caller left and is deleted.
- Reference mechanism of `sharedOccupancy`: the same solver. After each
  `solve` (and after the generation checks), the test reaches the components
  through `const_cast` (the `P2POccupancyCompaction` pattern), hands them the
  occupancy through the `std::vector<CellInfo>` overloads, and reruns
  `solve`'s three stages by hand (`upward.execute`, `downward.execute`,
  `p2p.execute`) into fresh views, then compares with `solver.potential()` /
  `gradient()`. The next `solve` hands the solver's occupancy back (a new
  generation from the components' view), so the generation checks after it
  also cover switching back from the own occupancy. The reference runs on
  both backends; HIP prints its mismatch count but asserts nothing on it.
- Occupancy flip: every eighth particle is reflected through the cloud
  centre (`x -> 0.65 - x`), then `auto_maintain`; the test asserts (all-reduced)
  that the occupancy by cell key changed.
- `sortKeyTableCache` uses its own `TreeBuilder` and `TreePartitioner` (no
  partition step); the reference is a fresh builder and partitioner on a copy
  of the particles taken before each sort, compared on cell keys,
  `leaf_particle_offsets()` and `particle_leaf_cell_idx()`. Moving every
  fourth particle halfway toward the low corner changed the cell keys at
  every rank count.

Build (from `build-tuolumne/`, spack env active):
`make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP 2>&1 | tee build-T2.log`,
271 s, built both DownwardSweep targets and stopped at
`Canopy_Test_MultiSolve_MPI_SERIAL` (my test used `P_ORDER` without
`using namespace MultiSolveTest`). Rebuilds of only the fix's targets:
`make -j 32 Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP`,
436 s (`build-T2b.log`, after `e7cbdc2`) and 433 s (`build-T2c.log`, after
`a47f260`). No warning in any of the three logs other than the HIP
`-Wpass-failed` occupancy notes. No `.clang-tidy` or `compile_commands.json`
exists, so clang-tidy was not run.

Only running revealed:
- `sharedOccupancy` first copied the particles to a host AoSoA of size `npp`
  after `setup`, which had migrated them; at np ≥ 2 the sizes differ and
  `Cabana::deep_copy` throws. Fixed by resizing the host copy (`a47f260`).
- On HIP the by-hand reference differs from `solve()` in a few field entries
  at np ≥ 2 (`field_mismatch` 5/2/3, 0/4/3, 10/6/10 at np 2/3/4) and in none
  at np 1: the known run-to-run non-reproducibility, not asserted.
- The Gate script prints `jobid: nojob` and names its LastTest copies
  `ctest-opt1-<tag>-{serial,hip}.nojob.LastTest.log`: `FLUX_JOB_ID` is not set
  in the batch script's environment. I copied each run's pair to the
  `.<jobid>.` names given above; the `.nojob.` files are overwritten by every
  Gate run. The script is left unchanged (the prompt said to use it as is).

Checks: `git diff 436c8d1 -- src | grep -nE
'KOKKOS_CLASS_LAMBDA|\[=\]|this->|KOKKOS_ENABLE_|MPI_'` hits only the
unchanged context line `MPI_Comm _comm;` of `TreePartitioner`; no added line
matches. The history-wording grep over the T2 diff first found "no longer" in a
`sharedOccupancy` comment; `9fe78fa` rewords it on the same line (no line
moves, so the gated binaries are what that source compiles to), and the grep
now hits only the Conventions table's own text. `git diff
733de98 -- src/Canopy_Profiling.hpp` is empty; `solve_cell_occupancy` wraps
the `_occupancy.update` and the two hand-offs. **Removes** confirmed by
`grep` over `src` and `tests`: no `sorted_keys_d`, `sorted_cell_idx_d`,
`_cell_occupancy_host`, `_d_cell_occupied`, `_num_empty_cells`,
`_has_cell_occupancy` or `read_view_entry` remains.

Revert note for V1: `[O2]` and `[O3]` both edit `compact_m2l_lists`
(`[O2]` the occupancy reads, `[O3]` the boundary reads a few lines below).
Reverting `[O2]` alone while keeping `[O3]` may need a manual merge there;
reverting `[O3]` alone is clean.

Design-doc corrections (in this section's `[docs]` commit): the Measurement
table cites `src/Canopy_Solver.hpp:463-470`; Approach O2 and O3 describe the
baseline without line numbers that T2 moved; Current state describes the
code after T2 (the "No timer covers ..." sentence is gone).

Optimization opportunity noticed (recorded here only; `Optimizations.md` is
V1's): `CellOccupancy::update` still walks all cells on every solve to
compare; a `TreeBuilder` counter of `global_count` writes would make the
unchanged case O(1), at the cost of the same "every writer must bump it" risk
that O1's deviation avoids.

**Affects:** V1 — judges O1–O3 against T1's rows; the revert note above
applies if O2 is rejected and O3 kept. Gate users (T3, T5) — the LastTest
copies are named `.nojob.`, so copy them to the job ID after each run.

## T2 review

**Verdict:** Passed
**Reviewed:** `d71c7e4^..9fe78fa` (code commits `d71c7e4` `[O1]`, `b491e5b`
`[O2]`, `21e887c` `[O3]`, `e7cbdc2`, `a47f260`, `9fe78fa` `[O2]`; the
`[docs]` commits `01f0f2d`, `760aa4b` excluded). Files: the five `src/`
headers and `tests/tstMultiSolve.hpp`, all in **Fill in**.
**Evidence:** implementing session's Gate job `f3qKuAsRYWzj`, output read
(no verification job): `scripts/tuolumne/run_ctest_optimizations1.flux t2
'DownwardSweep|MultiSolve'`, job log
`build-tuolumne/canopy-ctest-opt1.f3qKuAsRYWzj.log`, LastTest copies
`build-tuolumne/ctest-opt1-t2-{serial,hip}.f3qKuAsRYWzj.LastTest.log`.
Flux: COMPLETED, return code 0, queue wait under 1 s, run time 4.8 min.
Provenance: HEAD `a47f260`, `git status --porcelain -- src tests` empty,
binaries newer than their sources; the one later code commit, `9fe78fa`,
rewords one test comment on the same line, so the gated binaries are what
the final source compiles to. Ends `rc_serial=0 rc_hip=0`, SERIAL 12/12,
HIP 8/8. Both directions, read from the LastTest logs: `sortKeyTableCache`
builds `1 1 2`, `keys_changed 1`, `mismatch 0 0 0` at np 1–6 SERIAL and
np 1–4 HIP (reuse on unchanged keys, rebuild on changed keys);
`sharedOccupancy` generation unchanged across the two unchanged solves and
new after the flip at every rank count on both backends, `flipped 1`,
`components_on_other 0 0 0`, `field_mismatch 0 0 0` on SERIAL (compared);
HIP mismatches printed and not asserted, as the task specifies;
`occupancyCompaction`'s bad occupancy `p2_rel` 6.24e-01–1.0 on every rank of
both backends, so its `> 1e-6` check still rejects the bad run. Build logs
`build-T2{,b,c}.log` hold only the HIP `-Wpass-failed` occupancy notes.

Checks: Conventions greps over the diff (`KOKKOS_CLASS_LAMBDA|[=]|this->|
KOKKOS_ENABLE_|MPI_` on added `src` lines; history wording on added lines)
are empty. **Removes** confirmed by `git grep -w`: no `sorted_keys_d`,
`sorted_cell_idx_d`, `_cell_occupancy_host`, `_d_cell_occupied`,
`_num_empty_cells`, `_has_cell_occupancy` or `read_view_entry` in `src`,
`tests` or `examples`. Every new symbol (`CellOccupancy`,
`next_cell_occupancy_generation`, `sorted_key_table_builds`,
`cell_occupancy_generation`, `Solver::cell_occupancy`) has a caller. The
in-place rewrites (O1's table on an equal cell count, O2's `_device`) are
preceded by a fence (`CellOccupancy::update` explicitly, R6) or by the
fencing global `Kokkos::deep_copy`; O3's host mirrors are copied after the
scans by global `deep_copy`, and the fallback path keeps its explicit fence.
No prompt file `tasks/optimizations1_T2.md` remains.

1. [follow-up] `Optimizations.md:31` still names `detail::read_view_entry`
   in O3's entry. Not T2's to change: Conventions reserve `Optimizations.md`
   for V1, whose KEEP of O3 deletes the entry.
2. [follow-up] `scripts/tuolumne/run_ctest_optimizations1.flux` (T1) prints
   `jobid: nojob` and names its LastTest copies `.nojob.`, because
   `FLUX_JOB_ID` is unset in the batch environment; the T2 section records the
   manual renaming. A fix (e.g. reading the ID from `flux getattr jobid`) would
   save T3, T5 and V1 the step.

**Affects:** none

## T3

**Commits:** `[O6]` `b8b84aa` (`DownwardSweepCaching.csrMatchesPlan`),
`bf76997` (stage 5 in `execution_space`); `[O4]` `16be180`; `[O5]`
`5345b61`; `[docs]` `f05d90d` (step-1 job script
`scripts/tuolumne/run_ctest_opt1_t3_step1.flux`) and this section's commit
(design doc and log).
**Jobs:**
- Step 1: `f3qL23fZDY5V`, `scripts/tuolumne/run_ctest_opt1_t3_step1.flux`
  (no arguments), job log
  `build-tuolumne/canopy-ctest-opt1-t3s1.f3qL23fZDY5V.log`, LastTest copy
  `build-tuolumne/ctest-opt1-t3s1-serial.f3qL23fZDY5V.LastTest.log`.
  COMPLETED, 54 s run. `rc_serial=0`, `Canopy_Test_DownwardSweep_MPI_SERIAL`
  np 1 and 2 passed. Ran against the host stage 5: the binary
  (08:43:03, md5 `58c3f7d7…`) was built from `b8b84aa`'s test with `src/`
  equal to `743a5f0`; the provenance HEAD reads `bf76997` because that
  commit landed (08:48:47) while the job was starting, after the build.
  `csrMatchesPlan` matched the reference for both bases, both classify
  branches and both caps on every rank (np 2 rank 0: 23 shared targets,
  657 shared pairs; under the cap 4899/7762 fallback pairs for
  Laplace/CartesianTaylor), and the swapped copy was rejected
  (`swapped_diffs=2`, sources and op_idx) every time.
- Gate: `f3qL9cNJKHP5`, `scripts/tuolumne/run_ctest_optimizations1.flux t3
  'DownwardSweep|LaplaceSolve'` (unchanged), job log
  `build-tuolumne/canopy-ctest-opt1.f3qL9cNJKHP5.log`, LastTest copies
  `build-tuolumne/ctest-opt1-t3-{serial,hip}.f3qL9cNJKHP5.LastTest.log`.
  COMPLETED, queue wait 1 s, run 3.7 min. Provenance HEAD `5345b61`, `git
  status --porcelain -- src tests` empty, the four binaries built
  08:53–08:59, after `5345b61` (08:51). `rc_serial=0 rc_hip=0`, SERIAL
  12/12, HIP 8/8. From the LastTest logs, on the device stage 5:
  `csrMatchesPlan` OK on all 21 SERIAL and 10 HIP rank processes, its 168
  SERIAL and 80 HIP `[csr-matches-plan]` lines all `swapped_diffs=2` (none
  0), with shared targets on rank 0 at np ≥ 2 and fallback pairs under the
  cap; `denseKeyClassify{Laplace,CartesianTaylor}` (op tables, per-pair keys,
  per-reason breakdown counts of the two classify branches) and
  `LaplaceSolve.m2lFallbackReasonBreakdown` OK on every rank of both
  backends; `LaplaceSolve.bitForBitArtifacts` OK at SERIAL np 1–2 (3 rank
  processes) and SKIPPED elsewhere, as the test is written (Kokkos::Serial,
  np 1–2 only).

Decisions taken as given (not reopened):
- Both branches give stage 5 device inputs. The dense branch's uploads stay
  in the `ilist_s3_classify_shard` scope and gain `entry_target_idx`,
  `entry_shared` and `pair_source`. The hash-map branch uploads
  `entry_depth`, `entry_offset`, `entry_target_idx`, `entry_shared`,
  `pair_source` and its `pair_op_idx` mirror after its remap; **scope
  chosen: `ilist_s5_device_upload`** (opened right after the hash-map
  branch's `ilist_s3_remap` scope), so `ilist_s3_remap` keeps timing the
  remap alone.
- New device scratch uses `grow`: `_s3_entry_target_idx`
  (`"ilist_s3_entry_target_idx"`), `_s3_entry_shared`
  (`"ilist_s3_entry_shared"`, `unsigned char`) and `_s3_pair_source`
  (`"ilist_s3_pair_source"`) are Views with host mirrors `_h`; stage 1
  fills the mirrors in place of the deleted `std::vector`s. The
  `CANOPY_ENABLE_DEBUG` readers read the mirrors. `_s3_pair_op_idx_h` stays
  (the hash-map branch writes it).
- Every `ilist_s5_*` key keeps a scope, each ending with a fence or a host
  copy: `ilist_s5_csr_partition_sort` around the two scans over targets
  (row and first slot); `ilist_s5_csr_build` around the per-target gather
  (targets, offsets, sources, op_idx) and the shared-depth counts;
  `ilist_s5_fallback_table` around the fallback count and scan and, when
  there are fallback pairs, the fill; `ilist_s5_device_upload` around the
  fresh allocation of the ten output Views and, in a second scope at the
  end, the copy down of the $O(\text{max\_depth})$ depth counts. The scopes
  run in the order partition, fallback count, upload (allocate), build,
  fallback fill, upload (copy down): the fallback table's size must be on
  the host before its Views are allocated. Keys accumulate across scopes
  (`Profiling::accumulate`), so splitting two keys over two scopes keeps one
  total per key.
- Step 1 used its own job script (`f05d90d`); the Gate script is unchanged.
- `csrMatchesPlan`'s expected `op_idx` comes from each pair's raw key, range
  guards, `canonicalize_key` and the key's column in `m2l_realized_keys()`,
  −1 otherwise; a fallback pair enters the table only for a target depth in
  $[0, \text{max\_depth}]$ and stays in the CSR.

Implementation choices (mine):
- `csrMatchesPlan` is one `TEST` running LaplaceKernel (softening 0) and
  CartesianTaylorBasis (softening 1e-3, as `denseKeyClassifyCartesianTaylor`)
  on `CachingFixture`, building on one sweep with `set_dense_key_classify`
  true then false, at the default cap and then at `max(1, n_keys / 2)`. The
  reference reads the target index and sharedness from `UpwardSweep`'s
  `key_to_cell_idx()` and `device_cells()` (the same sources stage 1 reads)
  and hard-codes the offset bound 32 (`M2L_KEY_OFFSET_MAX` is private). The
  comparator returns the number of differing arrays and prints each,
  offsets before sources (R3). The swapped copy swaps the first two pairs
  (source and op_idx together) of the first row with two.
- Device stage 5: two `parallel_scan`s over entries give each entry its row
  (shared count before it, or its index less that) and first slot (shared
  pair count before it, or its pair offset less that). One team per entry
  writes `targets(row)` and `offsets(row + 1)` and copies its pairs with
  `TeamThreadRange`; offsets are allocated zero-filled for their leading 0.
  The fallback count is a team `TeamThreadRange` sum per entry (zero outside
  $[0, \text{max\_depth}]$), a scan gives each entry its first table slot,
  and one thread per entry with fallback pairs fills its slots in pair
  order. Because entries are in ascending depth, entry order is the table's
  per-depth order. Shared-target counts by `clamp(depth + 1, 0, max_depth +
  2)` and fallback counts by depth are integer atomics into
  `_s5_depth_hist`; their prefix sums on the host give
  `_m2l_sh_csr_depth_offsets`, `_m2l_fallback_offsets_host` and
  `_m2l_fallback_count_per_active_depth`.
- New private members: `_s5_entry_row`, `_s5_entry_first`, `_s5_entry_fb`,
  `_s5_entry_fb_first`, `_s5_depth_hist` (+ `_h`), grown by `grow_view`/
  `grow`. New public nested type `FallbackBreakdown` (under
  `CANOPY_ENABLE_PROFILING`), O5's reduction value type. No signature
  changed.
- O4: `op_cap` moved from the remap scope to the compaction scan; the remap
  kernel writes −1 for refused pairs and copies `d_pair_op_idx( p0 )` for
  pairs that are not their key's first occurrence.

Build (from `build-tuolumne/`, spack env active):
- `make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL`, 97 s
  (`build-T3a.log`), after `b8b84aa`'s test edit only.
- `make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL
  Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL
  Canopy_Test_LaplaceSolve_MPI_HIP`, 496 s (`build-T3b.log`), at `5345b61`.
  Between the two, stage 5, O4 and O5 were checked with `-fsyntax-only`
  compiles of the DownwardSweep test source for SERIAL and HIP (no object
  written), so the step-1 binary was not overwritten while its job was
  queued.
- Neither log has a warning other than the HIP `-Wpass-failed` occupancy
  notes, which name the same two kernels as T2's log
  (`UpwardSweep::run_m2m_at_depth`, `DownwardSweep::run_m2l_fallback_at_depth`).

Checks: over `git diff 436c8d1 -- src`, no added line matches
`KOKKOS_CLASS_LAMBDA|\[=\]|this->` or `KOKKOS_ENABLE_|MPI_`; the
history-wording grep over `git diff 436c8d1` hits only the log's and the
Conventions table's own text. `git diff 733de98 --
src/Canopy_Profiling.hpp` is empty. **Removes** confirmed by `git grep` in
`src`: no `CsrTarget`, `build_csr`, `ns_target_entries`/`sh_target_entries`,
`sort_by_depth`, `*_targets_h`/`*_offsets_h`/`*_sources_h`/`*_op_idx_h`,
`fb_targets_h`, `fb_sources_h`, `fb_counts` or `"ilist_s3_remap_slots"`;
the dense branch's `pair_op_idx` copy down is gone; the three `std::vector`
members are gone. `git grep -n
'"ilist_s3_remap_slots"\|upload_int\|CsrTarget' src` is **not** empty: it
hits `src/Canopy_P2P.hpp:752-771`, P2P's own `upload_int` lambda (present
at `436c8d1`, `:742-761`, untouched by this design), while
`src/Canopy_DownwardSweep.hpp` has none.

User decision (asked after the Gate): the exit criterion's grep is scoped to
`src/Canopy_DownwardSweep.hpp` (design-doc change only; P2P's `upload_int`
is outside this design), and T3 is marked DONE on Gate `f3qL9cNJKHP5`
without a rebuild or rerun. That grep is empty.

Only running revealed: nothing; the test passed first time on the host
stage 5 and on the device stage 5.

Design-doc corrections (in this section's `[docs]` commit): line citations
moved by T2 and T3 (Measurement row `ilist_s3_remap_kernels`, O4, O5, O6
"Pair order" and "Stage 5 (T3)", T3 **Fill in**), with the stage-5
`std::sort` and `upload_int` citations dropped (removed code); "Stage 5
(T3)" says the hash-map branch uploads its inputs, `pair_source` and
`pair_op_idx` after its remap; Current state's stage-3 and stage-5 bullets
describe the code after T3, tagged `(T3)`.

Optimization opportunity noticed (recorded here only; `Optimizations.md` is
V1's): the fallback count pass reads every pair's `op_idx` once more on every
build although fallback pairs are rare; the dense remap's breakdown (under
profiling) and the hash-map remap already see each fallback pair, so a
per-entry fallback count could be produced there and the count pass skipped.

**Affects:** T5 — stage 5 reads the device Views `_s3_entry_target_idx`,
`_s3_entry_depth`, `_s3_entry_shared`, `_s3_entry_offset`, `_s3_pair_source`
and `_s3_pair_op_idx`, entries in (depth, `target_idx`) order; a device
stage 1 must fill those Views (not only the mirrors) and can drop the
uploads of `entry_target_idx`, `entry_shared` and `pair_source` from the
dense branch's `ilist_s3_classify_shard` scope and the hash-map branch's
`ilist_s5_device_upload` scope. V1 — O4 moves the first-occurrence
`d_pair_op_idx` writes into `"ilist_s3_compact"`, inside `ilist_s3_merge`
and outside `ilist_s3_remap_kernels`, so report `ilist_s3_merge` beside
O4+O5's metric.

## T3 review

**Verdict:** Passed
**Reviewed:** `b8b84aa^..5345b61` (code commits `b8b84aa`, `bf76997` `[O6]`,
`16be180` `[O4]`, `5345b61` `[O5]`; `[docs]` `f05d90d` is the step-1 job
script, and the later `[docs]` commits `2e38f91`, `8c9d0ba` touch only
`tasks/`). Code files: `src/Canopy_DownwardSweep.hpp` and
`tests/tstDownwardSweep.hpp`, both in **Fill in**.
**Evidence:** implementing session's jobs, output read (no verification job;
all four checks passed).
- Step 1: `f3qL23fZDY5V`, `scripts/tuolumne/run_ctest_opt1_t3_step1.flux`,
  job log `build-tuolumne/canopy-ctest-opt1-t3s1.f3qL23fZDY5V.log`. Flux:
  COMPLETED, return code 0, queue wait 5 min 14 s, run 54 s. Binary built
  from `b8b84aa`'s test against the host stage 5, as the T3 section records.
- Gate: `f3qL9cNJKHP5`, `scripts/tuolumne/run_ctest_optimizations1.flux t3
  'DownwardSweep|LaplaceSolve'`, job log
  `build-tuolumne/canopy-ctest-opt1.f3qL9cNJKHP5.log`, LastTest copies
  `build-tuolumne/ctest-opt1-t3-{serial,hip}.f3qL9cNJKHP5.LastTest.log`.
  Flux: COMPLETED, return code 0, queue wait 1 s, run 3.7 min. Provenance
  HEAD `5345b61` (the last code commit; every later commit touches only
  `tasks/`), `git status --porcelain -- src tests` empty, the four binaries
  stamped 08:53–08:59, after the commit (08:51). `rc_serial=0 rc_hip=0`,
  SERIAL 12/12, HIP 8/8. From the LastTest logs: `csrMatchesPlan` OK on 21
  SERIAL and 10 HIP rank processes, none FAILED or SKIPPED; all 168 SERIAL
  and 80 HIP `[csr-matches-plan]` lines `swapped_diffs=2`, so the comparator
  rejects the permuted copy (failure direction) while the real build matches
  (pass direction); `denseKeyClassify{Laplace,CartesianTaylor}` OK 42/20 and
  `LaplaceSolve.m2lFallbackReasonBreakdown` OK 21/10 (SERIAL/HIP);
  `LaplaceSolve.bitForBitArtifacts` OK on the 3 SERIAL np 1–2 processes and
  SKIPPED elsewhere as written. `build-T3a.log` has no warning;
  `build-T3b.log` has only the HIP `-Wpass-failed` occupancy notes on
  `UpwardSweep::run_m2m_at_depth` and `DownwardSweep::run_m2l_fallback_at_depth`.

Checks: the device stage 5 reproduces the host one read side by side — rows
and first slots by scans over shared flags in entry order (the host
`std::sort` was a no-op on (depth, `target_idx`)-ordered entries), offsets
zero-filled for the leading 0 and written once per row, the shared depth
offsets as prefix sums of `clamp(depth + 1, 0, max_depth + 2)` counts (equal
to the host's "depth < d" cursor), and the fallback table entries in order,
pairs in order, depth outside $[0, \text{max\_depth}]$ excluded. Output
Views are fresh per build. O4: the scan writes `d_pair_op_idx` only for
first occurrences in its final pass and reads neither it nor `distinct`;
the remap reads only those entries, which no thread of it writes. O5: one
`RangePolicy` reduction of a `FallbackBreakdown` struct with
`KOKKOS_INLINE_FUNCTION operator+=`, each fallback pair under one reason;
profiling-only. Every stage-5 scope ends with a fence or a host copy. Over
the added `src` lines, no `KOKKOS_CLASS_LAMBDA`, `[=]`, `this->`,
`KOKKOS_ENABLE_` or MPI; the only `[&]` captures are nested
`TeamThreadRange` lambdas inside `KOKKOS_LAMBDA`s, which is correct. No
history wording, TODO or `#if 0` added. `git diff 733de98 5345b61 --
src/Canopy_Profiling.hpp` is empty; `Optimizations.md` and `README.md`
untouched. **Removes** confirmed by `git grep -w` over
`src/Canopy_DownwardSweep.hpp` and `tests`: no `CsrTarget`, `build_csr`,
`upload_int`, `ns_target_entries`/`sh_target_entries`, `sort_by_depth`,
`fb_targets_h`/`fb_sources_h`, `fb_counts` or `"ilist_s3_remap_slots"`; the
dense copy down is gone; `_s3_pair_op_idx_h` stays (the hash-map branch
writes it). The remaining `upload_int` hits are `src/Canopy_P2P.hpp`'s own
(settled in the T3 section) and `"ilist_s3_remap_slots"` remains only in
`Optimizations.md:17`, which is V1's to edit. No prompt file
`tasks/optimizations1_T3.md` remains.

**Affects:** none
