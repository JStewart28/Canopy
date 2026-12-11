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

## T4

**Commits:** this section's `[docs]` commit (design doc and log). No code,
no build, no job.

Read only. Kokkos queried with the environment of
`systems/tuolumne/claude.md` active: `spack find -v kokkos` gives
`kokkos@4.7.01 +rocm +openmp +serial +apu amdgpu_target=gfx942`;
`spack location -i kokkos` gives
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/kokkos-4.7.01-vke5sjie7dbxklf2g5cnpmwodicbs3gk`
(below, `$K/include`). `KokkosCore_config.h:12` `KOKKOS_VERSION 40701`,
`:73` `KOKKOS_ENABLE_ROCTHRUST`, `:21` `KOKKOS_ENABLE_OPENMP`, `:141`
`KOKKOS_ARCH_AMD_GFX942_APU`.

### Answers

**1. Same index space; no emitted target is absent.** `Solver` builds the
plan and sets up `UpwardSweep` from the same vector and the same owner map:
`_comm_plan.build( _builder.cells(), …, _partitioner.cell_owner_map(), … )`
then `_upward.setup( _builder.cells(), _partitioner.cell_owner_map(), … )`
(`src/Canopy_Solver.hpp:1020-1030`, again at `:1068-1077`).
`_key_to_cell_idx[cells[i].key] = i` (`src/Canopy_UpwardSweep.hpp:341-344`)
keeps a duplicated key's last occurrence, as `_key_to_idx` does
(`src/Canopy_CommunicationPlan.hpp:328-330`). The indexed traversal reaches
only the occurrences the key map holds: the root through `_key_to_idx`
(`:1389`), every other cell through `_child_idx`, which links only those
occurrences (`:1182-1191`). So an emitted `t` is the index
`_key_to_cell_idx` gives for `cells[t].key`, and every `cells[t].key` is in
that map: stage 1's `continue` (`src/Canopy_DownwardSweep.hpp:2050`) cannot
fire for a plan built from the sweep's cells. The source half of this is what
stage 1 already relies on: it uses the plan's `int` as the cell index with no
lookup (`:2026-2029`, `:2142-2145`). On the kept-plan path (`setup( …,
TopologyChange::None )`, `_sort_and_setup_kept`, `src/Canopy_Solver.hpp:1151-1165`)
the code's own invariant is that cell indices did not change
(`src/Canopy_DownwardSweep.hpp:1950-1952`); the emissions rest on the same
invariant as the plan's source indices do now.

**2. Each `(t, s)` once; `_m2l_emits` is exactly the lists' pairs; no
emitted pair is one `DownwardSweep` skips.**
- Once: the traversal is a tree of stack entries, each child entry splitting
  exactly one side of its parent (`src/Canopy_CommunicationPlan.hpp:1445-1460`);
  a self entry `(P, P)` pushes each unordered child pair once, `j >= i`
  (`:1418-1429`). For a well-separated pair (disjoint subtrees) with lowest
  common ancestor `L`, only one child pair of `(L, L)` contains it, in one
  orientation, and below that the deterministic split rule fixes the path, so
  the entry `(t, s)` occurs at most once. `emit_m2l_pair_indexed` is called
  once per M2L entry (`:1433-1436`) and emits `(t, s)` and `(s, t)` once each,
  on the compute rank only (`:1307-1333`). This is an inference from the
  traversal's structure, not something the code asserts. It does not matter
  for the count check (next point), and identical duplicate pairs would sort
  as indistinguishable keys.
- Exactly the lists: `build_all_interaction_lists_indexed` clears both the
  lists and `_m2l_emits` (`:1375-1377`); `finalize_m2l_plan_indexed` appends
  every emission to its target's list, one for one (`:1507-1515`), then sorts
  each list (`:1516`). Nothing later in `build()` (`:1631-1650`) or anywhere
  else writes either (the only writers are `:674`, `:749`, `:1062`, `:1314`,
  `:1375-1377`, `:1511`; `m2l_plan()` is `const`, `:249`). The live set is
  applied during the traversal (`:1398-1399`), before the emissions are final.
  So `_m2l_emits.size()` is the sum of the list sizes.
  `tstCommunicationPlan.hpp:647` already checks that the indexed and the
  hash-driven builds give the same plan.
- Nothing skipped: an absent target cannot occur (answer 1). Sharedness is
  computed the same way on both sides: the plan's `_cell_owner[t] =
  owner_of( cells[t].key )`, `OWNER_SHARED` if absent from the owner map
  (`:1181`, `:365-371`); the sweep's `owner_rank`, `OWNER_SHARED` if absent
  from the same map (`src/Canopy_UpwardSweep.hpp:360-361`). The plan emits a
  shared target only when `_rank == 0` (`compute_rank`,
  `src/Canopy_CommunicationPlan.hpp:1311-1312`), which is exactly the sweep's
  filter (`src/Canopy_DownwardSweep.hpp:2053-2055`). The hash-driven build
  uses the same rule (`src/Canopy_CommunicationPlan.hpp:669-674`).
- Stale emissions: the hash-driven build does not clear `_m2l_emits` (its
  only clear is `:1377`, in the indexed traversal). So `m2l_emissions()`
  must test a flag that `build()` records for the build it finished. Testing
  `indexed_build()` would not do: that is the current setting (`:220-221`),
  which can change after the build.

**3. `Kokkos::sort` of packed 64-bit keys.** In Kokkos 4.7.01,
`Kokkos::sort( exec, view )` (`$K/include/sorting/Kokkos_SortPublicAPI.hpp:32-61`)
calls `std::sort` for Serial and OpenMP (`better_off_calling_std_sort`,
`$K/include/sorting/impl/Kokkos_SortImpl.hpp:109-135`; public API `:54-58`)
and otherwise `sort_device_view_without_comparator`, whose HIP overload under
`KOKKOS_ENABLE_ROCTHRUST` is `thrust::sort` on the HIP stream
(`Kokkos_SortImpl.hpp:355-361` → `:222-240`). `sort_via_binsort` is only the
fallback for a backend with neither thrust nor oneDPL (`:390-396`), so on this
installation no BinSort runs. `Kokkos::Experimental::sort_by_key`
(`$K/include/sorting/Kokkos_SortByKeyPublicAPI.hpp:32-66`) goes to
`thrust::sort_by_key` on HIP (`impl/Kokkos_SortByKeyImpl.hpp:141-158`,
`:367-376`) and to `sort_by_key_via_sort` on the host spaces (`:265-310`),
which allocates an internal permutation View per call. Keys that are all
distinct give the same order on every backend whether or not the sort is
stable. `Kokkos_Sort.hpp` is already included in `src`
(`src/Canopy_TreeBuilder.hpp:17`, `src/Canopy_TreePartitioner.hpp:21`), so
there is no new dependency. The BinSort fault (`src/Canopy_TreePartitioner.hpp:1302-1306`)
comes from a 1e8-wide atomic bin-count scatter at 4e8 particles. A radix sort
keeps fixed-width per-block digit histograms and has no such scatter. That is
an inference about rocPRIM; I did not read its headers. Largest pair counts:
`rep_adm_*` 24,247,900 logged, global (`opt-ilist-build-progress-log.md`,
Step 4). The scaling configs log no count. Estimated from T1's
`ilist_s5_device_upload` (8 B/pair) at the ~12 GB/s that Step 4 measured,
`lap_np01` has at most about 51 M pairs per rank. Both counts are far below
BinSort's failing scale, and the sort is not BinSort anyway.
  The alternative, a counting sort by target followed by
`Kokkos::Experimental::sort_team` of each target's source ranks (bitonic,
`$K/include/sorting/Kokkos_NestedSortPublicAPI.hpp:28-41`), needs a
`num_cells`-wide atomic count, a scan, a scatter and a team sort: four kernels
where the global sort needs one. Rejected.

**4. Source key rank: a per-build device `sort_by_key` of the cell keys in
`DownwardSweep`.** Keys `_device_cells(c).key` with values `c`, both
`num_cells` long, go through `Kokkos::Experimental::sort_by_key`. Then
`src_rank(sorted_idx(r)) = r` is a scatter with one writer per slot.
Duplicated keys, if any, get distinct ranks in an unspecified order. Only the
occurrence the key map holds is ever emitted (answer 1), so the emitted
sources of one list have distinct keys and their rank order is their key
order. O1's table (`_sorted_cell_keys`, `_sorted_cell_idx`,
`src/Canopy_TreePartitioner.hpp:1319-1357`) belongs to `TreePartitioner`,
which `DownwardSweep` never sees: `setup` borrows only from `UpwardSweep`
(`src/Canopy_DownwardSweep.hpp:1855-1858`). Reading it would need a new
accessor and new plumbing, which is a public interface beyond
`m2l_emissions()`, so it is not used. Cost: `num_cells` keys is 158 k for
`lap_*`/`ct_*` np01 and 1.44 M for `lap_w16` (cell counts in the
`opt_baseline` scaling logs). Against tens of millions of pairs that is about
1 % of the pair sort, plus the host permutation allocation on Serial/OpenMP
builds only (estimate, not measured).

**5. Hash-map branch: downloads `entry_key`, `entry_depth`, `entry_offset`
and `pair_source_key`.** Its host classify reads `entry_key`, `entry_depth`,
`entry_pair_offset` and `pair_source_key`
(`src/Canopy_DownwardSweep.hpp:2184-2187`, `:2254`, `:2295-2313`); its remap
reads `entry_depth` and `entry_pair_offset` and writes `pair_op_idx`
(`:2583-2592`). `entry_target_idx`, `pair_source` and `h_dc_for_filter` are
read only under `CANOPY_ENABLE_DEBUG` (`:2188-2191`, `:2206-2225`,
`:2289-2292`, `:2383`). After T5 that branch copies down `entry_key` (8 B per
entry), `entry_depth` and `entry_offset` (4 B per entry each) and
`pair_source_key` (8 B per pair), plus `entry_target_idx` and `pair_source`
under `CANOPY_ENABLE_DEBUG` only. Its `ilist_s5_device_upload` keeps only the
`pair_op_idx` upload (`:2646-2647`); the per-target arrays and `pair_source`
are already on the device. The dense branch downloads nothing. The entry
offsets are read before the shard split (`:2253-2264`), so the downloads open
the hash-map branch, ahead of `entry_begin`.

**6. Cost (T1 warmB, slowest-rank median, ms).** Stage 1 + stage 2 now,
against an estimate of the emission upload. The estimate is T1's
`ilist_s5_device_upload`, which moves the same 8 B/pair host to device on the
same build (an upper bound, since that scope also allocates and uploads
per-target arrays):

| config | `s1_collect` | `s2_sort` | s1 + s2 | upload est. |
|---|---:|---:|---:|---:|
| lap_np01 | 123.519 | 5.040 | 128.559 | 34.113 |
| lap_np04 | 30.738 | 1.234 | 31.972 | 9.717 |
| lap_np16 | 29.121 | 0.347 | 29.468 | 3.400 |
| lap_w16 | 90.204 | 4.940 | 95.144 | 23.918 |
| ct_np01 | 115.192 | 5.075 | 120.267 | 32.590 |
| ct_np04 | 26.647 | 1.255 | 27.902 | 9.372 |
| ct_np16 | 7.879 | 0.320 | 8.199 | 2.934 |
| ct_w16 | 77.441 | 3.948 | 81.389 | 21.902 |
| sum | 500.741 | 22.160 | 522.901 | 137.947 |

Device sort, estimated: the upload times at ~12 GB/s imply at most about
1.5 M pairs per ms of upload, or ~207 M pairs summed over the eight configs
(~51 M at `lap_np01`). At an assumed 2–4 G keys/s for a 64-bit radix sort on
MI300A (an assumption, not measured), that is 52–103 ms summed (13–26 ms at
`lap_np01`). Fills, the two `num_cells` sorts and launches add about 10 ms
summed. The device stages 1–2 then cost an estimated 200–250 ms summed,
against 522.9 ms now, and less than now in every config (worst ratio
`ct_np16`, ~4.5–5.6 ms against 8.2 ms). Separately, the dense branch's
`ilist_s3_classify_shard` loses its `pair_source_key` upload (8 B/pair at T1,
~138 ms summed by the same estimate) and T3's `pair_source` and per-entry
uploads. Device stage 1 is viable and cheaper. V1's per-stage table measures
it. rocThrust probably allocates its temporary storage on every call through
thrust's default allocator, so a slow device allocation would show up in
`ilist_s2_sort_by_depth` (inference; rocThrust headers not read).

### Decisions

- **Sort:** one `Kokkos::sort( exec, View<uint64_t*, memory_space> )` over
  the pairs (rocThrust on HIP, `std::sort` on Serial/OpenMP). The two
  per-cell orders use `Kokkos::sort` (target order) and
  `Kokkos::Experimental::sort_by_key` (key order). No BinSort, no team sort.
- **Packing:** pair key `(uint64_t( tgt_rank ) << 31) | src_rank`, where
  `tgt_rank` is the cell's position in (depth, cell index) order and
  `src_rank` its position in ascending `MortonKey` order. Both are in
  $[0, \text{num\_cells})$ and `num_cells` ≤ `INT_MAX` = $2^{31}-1$, because
  cells are indexed by `int` (`src/Canopy_UpwardSweep.hpp:328`; plan indices
  `std::pair<int, int>`, `src/Canopy_CommunicationPlan.hpp:345`). So each
  field fits 31 bits and bits 62–63 are zero. `tgt_rank` comes from
  `Kokkos::sort` of the per-cell keys `(uint64_t( depth ) << 32) | c`, with
  depth ≤ 21 (a 64-bit `MortonKey` with the leading-1 convention,
  `src/Canopy_TreeBuilder.hpp:43-51`; 5 bits at 32–36) and `c` < $2^{31}$,
  then the scatter `tgt_rank( c_of( r ) ) = r`. The pair key is a total order
  with no ties: ranks are unique per cell and `(t, s)` is unique (answer 2).
  It reproduces plan order: (depth, `target_idx`) as stage 2 sorts now
  (`src/Canopy_DownwardSweep.hpp:2066-2072`), then ascending unsigned source
  key as `sort_interaction_lists` sorts (`radix_sort_pairs_by_key` on
  `uint64_t`, `std::sort` on pairs whose keys are distinct within a list,
  `src/Canopy_CommunicationPlan.hpp:1076-1089`). Decoding needs no payload:
  `t` is the low 32 bits of the sorted target-order array at `key >> 31`, and
  `s` is the sorted key-order index array at `key & (2^31 − 1)`.
- **No device filter.** Answer 2 shows the emissions hold only the pairs the
  sweep keeps. The device count is `emissions.size()`, which T5 checks
  against the sum of the list sizes (Conventions, "Fail loudly"). A reduction
  over the entries that finds a shared target on a rank ≠ 0 also throws
  `std::logic_error`, because that invariant is no longer enforced by a
  filter. The hash-driven plan's host flatten looks each target up in
  `_key_to_cell_idx` and throws `std::logic_error` on a miss instead of
  skipping it.
- **Choosing the path:** `DownwardSweep` uses `m2l_emissions()` when
  `comm_plan.indexed_build()` (`src/Canopy_CommunicationPlan.hpp:221`, an
  existing getter) is true, and the host flatten otherwise.
  `m2l_emissions()` throws when the last `build()` was not indexed, through a
  private flag recorded by `build()`. So turning the setting on after a
  hash-driven build, without rebuilding, throws instead of reading stale
  emissions.
- **`h_dc_for_filter`** keeps only `CANOPY_ENABLE_DEBUG` readers, so T5
  moves it under that guard.

### Document corrections (in this commit, through `design-doc-writer`)

T4 **Reference**: `src/Canopy_DownwardSweep.hpp:1990-2101` → `:2015-2150`,
`emit_m2l_pair_indexed` `:1303-1320` → `:1304-1320`, `CommunicationPlan::build`
`:1600-1650` → `:1563-1650`. T4 **Do** question 1: `continue` at `:1997` →
`:2050`. Question 3: BinSort fault `src/Canopy_TreePartitioner.hpp:1289-1293`
→ `:1302-1306`. Approach "Stages 1–2 (T5)": `:1303-1320` → `:1304-1320`.
Current state `(T3)`: stages 1 and 2 at `:2020-2150` → `:2015-2150`. T5
**Do** now carries the decisions above. Its **Fill in**, **Removes** and
**Exit criterion** are unchanged.

**Affects:** T5 — its **Do** is T4's: the sort, the 31+31-bit packing, the
two per-cell orders computed on the device, no device filter (count check and
shared check throw instead), the hash-map branch's four downloads, and the
scope split (S1 upload, S2 orderings and sort, S1 fill). `m2l_emissions()`
needs a private build-time flag because the hash-driven build leaves
`_m2l_emits` stale. V1 — the stage-3 uploads move out of
`ilist_s3_classify_shard`, so read O6's gain over
`ilist_s1_* + ilist_s2_* + ilist_s3_classify_shard` together. The ~200–250 ms
summed estimate for stages 1–2 is what the per-stage table checks.

## T4 review

**Verdict:** Passed
**Reviewed:** `8ac7a6c` (the single `[docs]` commit; it touches only
`tasks/optimizations1.md` and `tasks/optimizations1-progress-log.md`, and
`git diff 5345b61 8ac7a6c -- src tests` is empty, as **Fill in** requires).
**Evidence:** the exit criterion needs no job: it is the content of the log's
`## T4` section and T5's **Do**, checked by reading. Each of questions 1–6 is
answered with a file:line citation or a T1 number. T5's **Do** names the sort
(`Kokkos::sort` of packed `uint64_t`, `sort_by_key` for key order), the
packing (31-bit target rank above a 31-bit source-key rank, bounded by `int`
cell indices; per-cell target key `depth << 32 | c` with depth ≤ 21), and the
hash-map branch's downloads (`entry_key`, `entry_depth`, `entry_offset`,
`pair_source_key`; `entry_target_idx` and `pair_source` under
`CANOPY_ENABLE_DEBUG`).

Checks against the code: `emit_m2l_pair_indexed` pushes `(t, s)` on the
compute rank only (`src/Canopy_CommunicationPlan.hpp:1304-1333`);
`_m2l_emits` is cleared only at `:1377` and written only at `:1314`, so the
hash-driven path (`:1625-1628`) leaves it stale, which supports the
build-time flag. `for_each_target_group` (`:1470-1489`) groups without
de-duplicating, so every emission lands in exactly one list and
`_m2l_emits.size()` equals the sum of the list sizes (the `sort_unique`
calls at `:1518-1519` touch only the send/receive buffers).
`sort_interaction_lists` (`:1053-1108`) orders each list by unsigned
`MortonKey` (radix, or `std::sort` on `(key, idx)` pairs), matching the
source-key rank order. Stage 1's `continue`/shared filter is at
`src/Canopy_DownwardSweep.hpp:2048-2055` and stage 2's (depth,
`target_idx`) sort at `:2061-2072`; `_key_to_cell_idx` is built at
`src/Canopy_UpwardSweep.hpp:341-344`. No history wording in the doc diff;
no prompt file `tasks/optimizations1_T4.md` remains.

1. [nit] The comment at `src/Canopy_CommunicationPlan.hpp:216-218` says the
   indexed build's emissions are "de-duplicated once afterwards"; only the
   send/receive buffers are, not `_m2l_emits` (pre-existing, not T4's; T5
   touches this file and may reword it). The `MortonKey` comment at
   `src/Canopy_TreeBuilder.hpp:48-49` says depth 20 where the log's bound is
   21; either fits the 5 bits the packing reserves.

**Affects:** none

## T5

**Commits:** `[O6]` `ae9f413` (stages 1–2 in `execution_space`,
`m2l_emissions()`, the stage-3 upload changes, the new `csrMatchesPlan` arm,
the `README.md` `indexed_comm_plan` row); `[docs]` this section's commit
(design doc and log).
**Jobs:** Gate `f3qLSajBueY7`, `scripts/tuolumne/run_ctest_optimizations1.flux
t5 'DownwardSweep|LaplaceSolve'` (unchanged, `c760c8b`), job log
`build-tuolumne/canopy-ctest-opt1.f3qLSajBueY7.log`, LastTest copies
`build-tuolumne/ctest-opt1-t5-{serial,hip}.f3qLSajBueY7.LastTest.log` (copied
from the `.nojob.` files right after the job ended). Flux COMPLETED, queue
wait 1 s, run 3.6 min. Provenance HEAD `ae9f413`, `git status --porcelain --
src tests` empty, binaries stamped 09:29:40 (DownwardSweep SERIAL), 09:32:40
(DownwardSweep HIP), 09:34:18 (LaplaceSolve SERIAL), 09:36:53 (LaplaceSolve
HIP), all after the commit (09:27:44). `rc_serial=0 rc_hip=0`, SERIAL 12/12,
HIP 8/8. Both directions, from the LastTest logs:
- Pass direction: `csrMatchesPlan` OK on 21 SERIAL and 10 HIP rank processes,
  none FAILED. Its existing arms (device stages 1–2 against the host
  reference from the plan's lists) match for both bases, both classify
  settings and both caps. The new arm prints 84 SERIAL and 40 HIP
  `[csr-indexed-vs-hash]` lines, all `diffs=0`: the sweep built from the
  hash-driven plan (host flatten) equals the one built from the indexed
  plan (emissions) element for element. `emissions` equals `list_pairs` on
  every line (1416–25060 pairs per rank; np 2 rank 0: 12517 pairs, 657 of
  them shared). `LaplaceSolve.bitForBitArtifacts` OK on the 3 SERIAL np 1–2
  processes, skipped elsewhere as written.
- Failure direction: all 168 SERIAL and 80 HIP `[csr-matches-plan]` lines
  have `swapped_diffs=2`, and all new-arm lines `swapped_diffs=1` (the arm
  swaps sources only), so the comparator still rejects a permuted row;
  every new-arm line has `emissions_throw=1`, so `m2l_emissions()` threw
  `std::logic_error` on the plan built with `set_indexed_build( false )`.

Decisions taken as given (not reopened):
- T5 **Do** as T4 settled it: `Kokkos::sort` of packed `uint64_t` pair keys
  `(tgt_rank << 31) | src_rank`; the target order from `Kokkos::sort` of
  `(uint64_t( depth ) << 32) | c`; the key order from
  `Kokkos::Experimental::sort_by_key`; no BinSort, no team sort; no device
  rank or shared filter, a shared target on a rank ≠ 0 throws; the host
  flatten of a non-indexed plan throws on a target missing from
  `_key_to_cell_idx`.
- `m2l_emissions()` tests the private flag `_m2l_emits_valid`, which `build()`
  clears on entry and sets to `_indexed_build` on completion, not
  `indexed_build()`: the hash-driven build leaves `_m2l_emits` stale
  (`## T4`, answer 2). Clearing it on entry also leaves it false after a
  build that throws.
- The pair-count check runs on both paths: the uploaded vector's size
  (`m2l_emissions().size()` or the flatten's) against the sum of
  `interaction_lists`' sizes, `std::logic_error` on a difference.
- The source-key rank does not use O1's sorted table (`## T4`, answer 4).
- New device Views are labelled members grown with the existing
  `grow_view`/`grow`; the host flatten vector is a member. On host backends
  `sort_by_key` allocates its own permutation View
  (`Kokkos::sort_by_key_via_sort::permute`) on every call; that allocation
  is Kokkos's, not ours.

Signatures and members added:
- `const std::vector<std::pair<int, int>>& CommunicationPlan::m2l_emissions()
  const`; private `bool _m2l_emits_valid`.
- `DownwardSweep` private members: `_s1_pairs`
  (`View<std::pair<int, int>*, memory_space>`, `"ilist_s1_pairs"`),
  `_s1_flat_pairs` (`std::vector<std::pair<int, int>>`), `_s2_cell_order`
  and `_s2_pair_keys` (`View<std::uint64_t*>`), `_s2_tgt_rank`,
  `_s2_key_idx`, `_s2_src_rank` (`View<int*>`), `_s2_cell_keys`
  (`View<MortonKey*>`), labels `"ilist_s2_<name>"`. `_s3_entry_shared_h`
  is deleted: nothing reads it once stage 1 writes `_s3_entry_shared` on the
  device.
- No signature changed.

Implementation choices (mine):
- The emissions go up as a `View<std::pair<int, int>*>` filled by one
  `deep_copy` from an unmanaged host View over the vector's storage, so no
  host repacking; the kernel reads `.first`/`.second` by reference.
- No head-flag scratch View: one `parallel_scan` (`"ilist_s1_fill_entries"`)
  over the sorted pair keys decodes each pair, writes `_s3_pair_source` and
  `_s3_pair_source_key` in its final pass, and on a head writes the entry's
  key, depth, target index, shared flag and offset at the exclusive count.
  So the entry Views are grown before the scan to `min( pairs, cells )`, an
  upper bound on the entry count; the count comes back as the scan's
  result, and `offset( n_entries ) = P` is one scalar `deep_copy`.
- The shared check is a `parallel_reduce` over entries, run only when
  `_rank != 0`.
- Kernels: `"ilist_s2_cell_sort_keys"`, `"ilist_s2_cell_ranks"`,
  `"ilist_s2_pair_keys"`, `"ilist_s1_fill_entries"`,
  `"ilist_s1_shared_check"`; all `KOKKOS_LAMBDA` over local copies inside
  the public `build_interaction_list_device`.
- Scopes: first `ilist_s1_collect_entries` (list-size sum on the host,
  flatten or emissions, count check, upload; ends with the fencing
  `deep_copy`); `ilist_s2_sort_by_depth` (the three sorts and scatters; ends
  with `exec.fence()`); second `ilist_s1_collect_entries` (grow, scan, offset
  `deep_copy`, shared check; ends with the scan's host result and the
  scalar `deep_copy`). The hash-map branch opens with an
  `ilist_s3_classify_shard` scope holding its copies down (`entry_key`,
  `entry_depth`, `entry_offset` to `n_entries + 1`, `pair_source_key`, and
  `entry_target_idx`, `pair_source` under `CANOPY_ENABLE_DEBUG`), ahead of
  `entry_begin`; its `ilist_s5_device_upload` uploads only `pair_op_idx`.
  The dense branch's `ilist_s3_classify_shard` holds only its classify
  kernel and the `key_outside` copy down.
- The new `csrMatchesPlan` arm runs at the default cap after the existing
  default-cap arms and before the cap change, for both classify settings,
  with a second `DownwardSweep` set up from the fixture's `upward` (same
  softening and root half-width) and a second plan with
  `set_indexed_build( false )` on the fixture's cells, ownership and owner
  map. It checks `m2l_emissions().size()` of the fixture's plan against the
  list sizes and that the hash-driven plan's `m2l_emissions()` throws.

Build (from `build-tuolumne/`, spack env active):
`make -j 32 Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_HIP 2>&1 | tee build-T5.log`,
540 s, `make rc=0`, one build. Before it, a `-fsyntax-only` compile of the
HIP DownwardSweep test source with its target's flags (no object written)
was clean. `build-T5.log` has no warning other than the four HIP
`-Wpass-failed` occupancy notes on `UpwardSweep::run_m2m_at_depth` and
`DownwardSweep::run_m2l_fallback_at_depth` (two each). No
`compile_commands.json` or `.clang-tidy`, so clang-tidy was not run.

Checks: `git grep -n 'TargetRecord\|ilist_s1_fill_pairs' src` is empty;
`git grep -w` over `src` and `tests` finds no `TargetRecord` or
`PlanSources`, and `records` only in unrelated comments
(`src/Canopy_CommunicationPlan.hpp:748-749`,
`src/Canopy_CartesianTaylorBasis.hpp`, test data); the stage-2 `std::sort`
is gone (the two left in `src/Canopy_DownwardSweep.hpp`, `:3825` and
`:4300`, sort other lists in other functions); neither stage-3 branch
uploads `pair_source_key` or `pair_source`; every `h_dc_for_filter` line is
under `CANOPY_ENABLE_DEBUG` (`:2049-2052`, readers `:2317`, `:2415`, `:2507`,
the first in the classify-pairs block before the branch split). Over the
added lines of `git diff 436c8d1 -- src`, no `KOKKOS_CLASS_LAMBDA`, `[=]`,
`this->`, `KOKKOS_ENABLE_` or `MPI_`; the history-wording grep over `git diff
436c8d1` hits only this log's earlier text and the Conventions table's own
row. `git diff 733de98 -- src/Canopy_Profiling.hpp` and `git diff 436c8d1 --
Optimizations.md` are empty.

Only running revealed: nothing; the build and the Gate passed first time.

Design-doc corrections (in this section's `[docs]` commit): Current state's
`(T3)` stage-5 bullet cites `:3321-3577` and describes stage 5 only;
new `(T5)` bullets describe the device stages 1–2 (`:2054-2251`) and
`m2l_emissions()` with its flag (replacing "`CommunicationPlan` keeps
`_m2l_emits` private"); the hash-map bullet says `pair_op_idx` is that
branch's only upload. Approach "Stage 5 (T3)" says, in the present tense,
that the dense branch uploads none of stage 5's inputs and the hash-map
branch only `pair_op_idx` (`:2751-2758`). "Pair order" cites
`sort_interaction_lists` at `:1071-1126` and states the rank-0 rule as the
plan's emission rule checked by stage 1. Moved citations: Measurement
`ilist_s3_remap_kernels` `:3008-3067`, O4 `:2945-2960` and `:2303`, O5
`:3029-3058`, T3 **Fill in** `:3321-3577`, "Stages 1–2 (T5)"
`emit_m2l_pair_indexed` `:1322-1338` and the clear `:1395`. In code: the
`set_indexed_build` comment and the `README.md:63` row say that the
emissions are grouped and only the sends, receives and ghosts
de-duplicated (`## T4 review`, nit 1).

Optimization opportunities noticed (recorded here only; `Optimizations.md`
is V1's): on host backends the emission upload is a host-to-host copy of
8 B/pair into `_s1_pairs`, which an unmanaged View over the plan's vector
would avoid; `sort_by_key` allocates its permutation on every build on host
backends, and rocThrust probably its temporary storage on HIP (`## T4`,
answer 6), both visible in `ilist_s2_sort_by_depth`; the host sum of list
sizes for the count check walks every target's list once per build.

**Affects:** V1 — stage 3's uploads leave `ilist_s3_classify_shard` (dense
branch) and the hash-map branch gains its copies down there, so O6's gain
reads over `ilist_s1_* + ilist_s2_* + ilist_s3_classify_shard` together, as
`## T4` said; the new `ilist_s2_*` kernel labels carry no timer key.

## T5 review

**Verdict:** Passed
**Reviewed:** `ae9f413^..ae9f413` (the single `[O6]` code commit; `[docs]`
`8fc3d84` touches only `tasks/`). Code files: `README.md`,
`src/Canopy_CommunicationPlan.hpp`, `src/Canopy_DownwardSweep.hpp`,
`tests/tstDownwardSweep.hpp`, all in **Fill in**.
**Evidence:** implementing session's job, output read (no verification job;
all four checks passed). Gate `f3qLSajBueY7`,
`scripts/tuolumne/run_ctest_optimizations1.flux t5 'DownwardSweep|LaplaceSolve'`,
job log `build-tuolumne/canopy-ctest-opt1.f3qLSajBueY7.log`, LastTest copies
`build-tuolumne/ctest-opt1-t5-{serial,hip}.f3qLSajBueY7.LastTest.log`. Flux:
COMPLETED, return code 0, queue wait 1 s, run 3.5 min. Provenance HEAD
`ae9f413` (the only later commit touches only `tasks/`), `git status
--porcelain -- src tests` empty, the four binaries stamped 09:29–09:36 after
the commit (09:27). `rc_serial=0 rc_hip=0`, SERIAL 12/12, HIP 8/8. From the
LastTest logs: no `FAILED`; the only `SKIPPED` are
`LaplaceSolve.bitForBitArtifacts` outside SERIAL np 1–2 and
`LaplaceSolve.crossRankAgreement`, both as written. Pass direction: the 168
SERIAL and 80 HIP `[csr-matches-plan]` lines (device stages 1–2 against the
host reference from the plan's lists) match, and all 84 SERIAL and 40 HIP
`[csr-indexed-vs-hash]` lines read `diffs=0` with `emissions` equal to
`list_pairs`; `bitForBitArtifacts` OK at SERIAL np 1–2. Failure direction:
no `[csr-matches-plan]` line has `swapped_diffs=0`, every new-arm line has
`swapped_diffs=1` and `emissions_throw=1`. `build-T5.log` has only the HIP
`-Wpass-failed` notes (two "2 warnings generated" blocks).

Checks: the packing and decode match T5 **Do** (target key
`depth << 32 | c`, pair key `tgt_rank << 31 | src_rank`, decode via
`cell_order( key >> 31 )` low 32 bits and `key_idx( key & 0x7FFFFFFF )`);
`MortonKey` is `uint64_t`, so `sort_by_key` gives the unsigned key order
`sort_interaction_lists` uses. The fill scan writes only in its final pass,
at indices no other thread writes; entry Views are grown to
`min( pairs, cells )` and the offsets to one more. Scope ends: first S1 with
the fencing `deep_copy`, S2 with `exec.fence()`, second S1 with the blocking
scan result and the scalar `deep_copy` or the shared-check reduction. The
hash-map branch's copy down precedes every host reader of the mirrors
(`entry_begin` and the classify/remap); the dense branch reads only the
device Views (`src/Canopy_DownwardSweep.hpp:2808-2811`), and no host mirror
of an entry or pair View is read after `:2713`. `m2l_emissions()` throws on
`_m2l_emits_valid == false`, cleared on `build()` entry and set to
`_indexed_build` at its end. Over the added `src` lines, no
`KOKKOS_CLASS_LAMBDA`, `[=]`, `this->`, `KOKKOS_ENABLE_` or `MPI_`; no
history wording, TODO or `#if 0`. `git diff 733de98 HEAD --
src/Canopy_Profiling.hpp` and `git diff 436c8d1 HEAD -- Optimizations.md`
are empty; `README.md` changes only the `indexed_comm_plan` row. **Removes**
by `git grep -w` over `src` and `tests`: no `TargetRecord`, `PlanSources`,
`ilist_s1_fill_pairs`, `_s3_entry_shared_h`, or `records` in
`src/Canopy_DownwardSweep.hpp`; the stage-2 `std::sort` and both stage-3
uploads of `pair_source_key`/`pair_source` are gone; `h_dc_for_filter` is
defined and read only under `CANOPY_ENABLE_DEBUG` (`:2049-2052`, `:2308`,
`:2413`, `:2501`). No prompt file `tasks/optimizations1_T5.md` remains. The
review-script S2 hit (`tests/tstDownwardSweep.hpp:1962`) is prose, not code.

1. [nit] `src/Canopy_DownwardSweep.hpp:2186`, `:2191` — the host mirrors
   `_s3_entry_target_idx_h` and `_s3_pair_source_h` are still grown with
   their Views on every build through `grow`, although after T5 they are read
   only under `CANOPY_ENABLE_DEBUG`. On HIP that keeps a host allocation of
   4 B/entry and 4 B/pair that release builds never touch (Conventions, "No
   `View` construction per call outside a capacity check" is met, since it is
   capacity-grown; the cost is memory only). Growing them with `grow_view`
   outside debug would drop it; for V1 or `Optimizations.md`, not a fix task.
2. [follow-up] `scripts/tuolumne/run_ctest_optimizations1.flux:29` prints
   `jobid: nojob` in its provenance block (also in T3's Gate log), so
   `FLUX_JOB_ID` is not visible where the script reads it and the LastTest
   copies are written under `.nojob.` and renamed by hand. Predates T5
   (T1's script).

**Affects:** none

## V1

**Commits:** no revert commits (every unit KEEP); this section's `[docs]`
commit (`Optimizations.md`, design doc, log).
**Jobs:** suite `f3qLZq5fkxWT`, `scripts/tuolumne/opt_profile/run_opt_profile.flux
$D/stage_0b6d8a3 $D/runs_0b6d8a3` (no extra arguments), staged directory
`$D/stage_0b6d8a3` (`COMMIT` `0b6d8a3e823d…`, `DIRTY` empty), output
`$D/runs_0b6d8a3` (per-launch logs, `provenance.f3qLZq5fkxWT.txt`), job log
`/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qLZq5fkxWT.log`.
Flux COMPLETED, exit 0, queue wait 74 s, run 12 min 43 s. Provenance commit
`0b6d8a3e…` equals `COMMIT`, `uncommitted:` empty; ends `### suite status=0`
with twelve done markers; the four 16-rank launches (`lap_np16`, `lap_w16`,
`ct_np16`, `ct_w16`) `rc=139` after their marker (the known exit segfault;
their core files sit in `$D/runs_0b6d8a3`). Direction: improvement on all
five target metrics, and `drv_call_wall` regressions only in keys no
optimization changed (below). No Gate job: nothing was reverted, so step 6
did not run.

Build (from `build-tuolumne/`, spack env active):
`make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay > build-V1.log 2>&1`,
360 s, `make rc=0`, one build. The log's only warnings are the HIP
`-Wpass-failed` occupancy notes ("2 warnings generated when compiling for
gfx942"). `git status --porcelain -- src examples` was empty and HEAD
`0b6d8a3` (only `tasks/` changed after `ae9f413`).

`compare` (exactly the five metrics, against `$D/baseline/runs`, exit 0):

```
KEEP rep_adm_*:maintain:sort_by_leaf: base 4.158564e-03 s  new 3.497660e-03 s  improvement +15.9% (threshold 0%)
KEEP rep_adm_*:solve:solve_cell_occupancy: base 3.343725e-04 s  new 1.983370e-04 s  improvement +40.7% (threshold 0%)
KEEP rep_adm_*:solve:dn_compact_m2l: base 1.504930e-02 s  new 1.396356e-02 s  improvement +7.2% (threshold 0%)
KEEP lap_*,ct_*:warmB:ilist_s3_remap_kernels: base 1.054107e-02 s  new 6.162501e-03 s  improvement +41.5% (threshold 0%)
KEEP lap_*,ct_*:warmB:dn_build_ilist: base 1.271415e+00 s  new 5.653053e-01 s  improvement +55.5% (threshold 0%)
```

No `ERROR` line. The CSV and this output are
`build-tuolumne/v1-compare_0b6d8a3.{csv,txt}`, not `$D/compare_0b6d8a3.csv`
as step 3 writes: the loop's guard does not list `$D` as writable for this
session, and the staging script's writes there were the suite's own; the
location is the only change (my call; same command otherwise).

Per-unit verdicts:

| Unit | Metric | Base (s) | New (s) | Improvement | Verdict |
|---|---|---|---|---|---|
| O1 | `rep_adm_*:maintain:sort_by_leaf` | 4.158564e-03 | 3.497660e-03 | +15.9 % | KEEP |
| O2 | `rep_adm_*:solve:solve_cell_occupancy` | 3.343725e-04 | 1.983370e-04 | +40.7 % | KEEP |
| O3 | `rep_adm_*:solve:dn_compact_m2l` | 1.504930e-02 | 1.396356e-02 | +7.2 % | KEEP |
| O4+O5 | `lap_*,ct_*:warmB:ilist_s3_remap_kernels` | 1.054107e-02 | 6.162501e-03 | +41.5 % | KEEP |
| O6 | `lap_*,ct_*:warmB:dn_build_ilist` | 1.271415e+00 | 5.653053e-01 | +55.5 % | KEEP |

Per config (`rep_adm_np01` / `rep_adm_np04`): `sort_by_leaf` +12.1 % / +22.3 %,
`solve_cell_occupancy` +40.8 % / +40.5 % (165 → 98 µs, 169 → 101 µs),
`dn_compact_m2l` +5.9 % / +8.6 % (7.73 → 7.28 ms, 7.32 → 6.69 ms). Every
metric is above 10 µs in both runs, so R7's timer-resolution caveat does not
apply. `dn_compact_m2l` moved 7.2 %, not "barely" (R1), so the per-call
`CANOPY_TIMER` lines were not inspected.

`drv_call_wall` rows at or below −5 % (base → new s), with the keys that
carry each and the share of O1's `sort_by_leaf` delta in the row's base
`drv_call_wall`:

| Config, state | Base | New | Δ % | Main keys (Δ s) | O1 share |
|---|---|---|---|---|---|
| `ct_np16` maintain | 0.5233 | 0.5513 | −5.4 | `commplan_finalize_m2l` +0.0215, `repartition` +0.0086 | +0.045 % |
| `ct_np16` setup | 0.5375 | 0.5761 | −7.2 | `commplan_finalize_m2l` +0.0161, `builder_build` +0.0039 | +0.052 % |
| `ct_w16` maintain | 4.0741 | 4.4706 | −9.7 | `repartition` +0.132, `commplan_finalize_m2l` +0.116 | +0.139 % |
| `ct_w16` setup | 3.8878 | 4.0862 | −5.1 | `commplan_finalize_m2l` +0.105, `partition` +0.067 | +0.145 % |
| `ct_w16` warmA | 0.3847 | 0.4603 | −19.7 | `l2l_comm` +0.045, `dn_post_m2l` +0.042, `p2p_ghost_comm` +0.027 | — |
| `lap_np16` maintain | 0.5381 | 0.5756 | −7.0 | `commplan_finalize_m2l` +0.0240, `repartition` +0.0092 | +0.059 % |
| `lap_np16` setup | 0.5393 | 0.6042 | −12.0 | `commplan_finalize_m2l` +0.0351, `partition` +0.0094 | −0.030 % |
| `lap_np16` warmA | 0.1715 | 0.1922 | −12.0 | `m2l_allreduce` +0.0269, `dn_post_m2l` +0.0223 | — |
| `lap_w16` setup | 4.0028 | 4.3330 | −8.2 | `commplan_finalize_m2l` +0.113, `commplan_dtt_traversal` +0.081 | +0.117 % |
| `lap_w16` warmA | 1.8937 | 2.0681 | −9.2 | `dn_post_m2l` +0.254, `m2m_allreduce` +0.050 | — |
| `rep_exact_np01` maintain | 0.6624 | 0.7084 | −6.9 | `commplan_finalize_m2l` +0.0397 | −0.043 % |

Attribution: none is attributable to a kept optimization.
- `setup`/`maintain`: carried by `comm_plan_build` (`commplan_finalize_m2l`,
  `commplan_dtt_traversal`), `partition`/`repartition` (ParMETIS and graph)
  and `builder_build`. `git diff 436c8d1 HEAD -- src/Canopy_CommunicationPlan.hpp`
  adds only `m2l_emissions()` and two assignments of `_m2l_emits_valid` in
  `build()`; `src/Canopy_TreePartitioner.hpp` changes only
  `sort_particles_by_leaf` (O1). The one kept-code key in these rows,
  `sort_by_leaf`, adds at most 5.65 ms (`ct_w16`), 0.15 % of the row; under
  5 % of `drv_call_wall`, it does not reject O1 (R2). R2 did show in the
  scaling configs, where the cell keys change each call: `sort_by_leaf`
  worse by 9–15 % at `ct_np16`, `ct_w16`, `lap_np16` maintain and `lap_w16`
  setup/maintain; `rep_exact_np01` maintain improved 9.6 % and
  `rep_exact_np04` worsened 2.6 %.
- `warmA` (no interaction-list rebuild: `dn_build_ilist` 1–5 µs): carried by
  communication (`l2l_comm`, `m2l_allreduce`, `m2m_allreduce`,
  `p2p_ghost_comm`) and `dn_post_m2l`, which holds
  `allreduce_shared_locals_at_depth`, `run_l2l_at_depth` and
  `exchange_locals_after_l2l_at_depth`; no hunk of `git diff 436c8d1 HEAD --
  src/Canopy_DownwardSweep.hpp` lies in those functions (`:3783-4431` of
  HEAD is unchanged). These are 16-rank comm-dominated phases (README: up to
  15 % between reps).
- The `commplan_finalize_m2l` slowdown of 8–18 % also appears on one rank
  (`rep_exact_np01`), in code that did not change; run-to-run variation of
  the node is the likeliest cause. Not investigated further (no second run:
  R7, one run decides).

O6's per-stage sums (`lap_*,ct_*` warmB, slowest rank's median, s):

| Key | Base | New | Improvement |
|---|---|---|---|
| `dn_build_ilist` | 1.271415e+00 | 5.653053e-01 | +55.5 % |
| `ilist_s1_collect_entries` | 5.007410e-01 | 6.781664e-02 | +86.5 % |
| `ilist_s2_sort_by_depth` | 2.215977e-02 | 1.521599e-01 | −586.6 % |
| `ilist_s3_classify_pairs` | 3.178570e-02 | 2.621930e-02 | +17.5 % |
| `ilist_s3_classify_shard` | 4.848628e-03 | 4.269924e-03 | +11.9 % |
| `ilist_s3_merge` | 1.364617e-02 | 1.343232e-02 | +1.6 % |
| `ilist_s3_remap` | 1.056220e-02 | 6.164551e-03 | +41.6 % |
| `ilist_s3_remap_kernels` | 1.054107e-02 | 6.162501e-03 | +41.5 % |
| `ilist_s5_csr_partition_sort` | 1.016507e-02 | 1.702241e-03 | +83.3 % |
| `ilist_s5_csr_build` | 3.506880e-01 | 4.293203e-03 | +98.8 % |
| `ilist_s5_fallback_table` | 1.519789e-01 | 1.773150e-03 | +98.8 % |
| `ilist_s5_device_upload` | 1.379470e-01 | 8.965843e-02 | +35.0 % |
| `ilist_s1_* + ilist_s2_* + ilist_s3_classify_shard` | 5.277494e-01 | 2.242464e-01 | +57.5 % |

Stages 1–2 alone are 0.2200 s new (0.5229 s base), inside T4's 200–250 ms
estimate (R4): the upload did not dominate, but the device sort did, growing
stage 2 from 22 to 152 ms while stage 1 fell from 501 to 68 ms.
`ilist_s4_op_table_build` (4 configs) 5.540e-02 → 5.453e-02 and
`ilist_s4_op_table_copy` 6.365e-03 → 5.898e-03, outside the optimizations.

Per config, warmB, new, ms (base: `## T1`):

| key | lap_np01 | lap_np04 | lap_np16 | lap_w16 | ct_np01 | ct_np04 | ct_np16 | ct_w16 |
|---|---|---|---|---|---|---|---|---|
| `dn_build_ilist` | 123.951 | 33.084 | 30.526 | 82.750 | 133.603 | 43.079 | 22.226 | 96.087 |
| `ilist_s1_collect_entries` | 13.565 | 4.154 | 11.396 | 9.582 | 13.466 | 4.178 | 1.895 | 9.581 |
| `ilist_s2_sort_by_depth` | 35.413 | 9.677 | 6.818 | 26.672 | 35.003 | 9.450 | 2.974 | 26.153 |
| `ilist_s3_classify_shard` | 0.932 | 0.283 | 0.217 | 0.687 | 0.957 | 0.310 | 0.151 | 0.731 |
| `ilist_s3_merge` | 2.468 | 1.272 | 1.083 | 1.937 | 2.364 | 1.236 | 1.072 | 2.000 |
| `ilist_s3_remap_kernels` | 1.275 | 0.492 | 0.425 | 0.869 | 1.293 | 0.499 | 0.422 | 0.888 |
| `ilist_s5_csr_partition_sort` | 0.257 | 0.239 | 0.260 | 0.206 | 0.255 | 0.144 | 0.124 | 0.218 |
| `ilist_s5_csr_build` | 0.790 | 0.437 | 0.382 | 0.614 | 0.651 | 0.430 | 0.368 | 0.622 |
| `ilist_s5_fallback_table` | 0.418 | 0.132 | 0.078 | 0.273 | 0.416 | 0.125 | 0.071 | 0.261 |
| `ilist_s5_device_upload` | 21.234 | 6.197 | 2.288 | 16.064 | 21.566 | 5.930 | 1.655 | 14.724 |

Base `ilist_s3_classify_shard`: 1.028, 0.349, 0.244, 0.767, 1.060, 0.372,
0.255, 0.774; base `ilist_s3_merge`: 2.409, 1.511, 1.064, 1.962, 2.336,
1.412, 1.060, 1.892 (same column order).

O4+O5 beside its metric: `ilist_s3_remap_kernels` 1.054107e-02 → 6.162501e-03
s (−4.379e-03 s); `ilist_s3_merge` 1.364617e-02 → 1.343232e-02 s (−2.14e-04 s),
so the first-occurrence `d_pair_op_idx` writes O4 moved into the
`"ilist_s3_compact"` scan cost nothing visible in `ilist_s3_merge` (`## T3`
**Affects:**). The remap delta inside O6's metric is −4.4 ms of O6's −706 ms.

Decisions taken as given (not reopened):
- The verdict per unit is decided only by the five metrics and the
  `drv_call_wall` rule; the extra keys above are reported, not judged.
- `ilist_s3_merge` is reported beside O4+O5; O6's table includes
  `ilist_s3_classify_shard` and the `s1 + s2 + s3_classify_shard` row.
- `compare` exiting 1 on a REJECT would not have been a failure (it exited
  0: no REJECT); only an `ERROR` line would.
- Unit → entry mapping as the prompt gave it. All kept, so `Optimizations.md`
  loses "Cache `sort_particles_by_leaf`'s sorted key table on the kept path"
  (O1), "Share one occupancy vector per solve" (O2), "Read the per-depth
  boundaries in one copy" (O3), "Fold the stage-3 slot kernels into their
  neighbours" (O4), "Fuse the stage-3 profiling breakdown reductions" (O5),
  "Move the remaining host stages of the build to the device" and "Drop the
  unused device View on the hash-map branch" (O6). The "Fold" entry goes
  whole although only `"ilist_s3_remap_slots"` was folded: the design's Out
  of scope shows `"ilist_s3_reset_slots"` cannot be folded, so nothing
  actionable remains in it. Both old section headings went with their last
  entries.
- The opportunities T2, T3 and T5 deferred to V1 are added (all units kept,
  so none is dropped): `CellOccupancy::update`'s per-solve walk (`## T2`),
  the stage-5 fallback count pass (`## T3`), the host-backend emission copy,
  the per-build sort allocations and the host list-size sum (`## T5`), and
  the debug-only stage-3 host mirrors (`## T5 review`, nit 1).

Optimization opportunity noticed (added to `Optimizations.md` with the
above): `ilist_s5_device_upload`, which now holds only the fresh allocation
of the ten CSR and fallback output Views (`src/Canopy_DownwardSweep.hpp:3447-3474`)
plus the per-depth table copy (`:3553-3574`), is 90 ms of the 565 ms warmB
`dn_build_ilist` sum, second after stage 2's sorts (152 ms, folded into the
"Reuse stage 2's sort storage" entry with that number).

Design-doc corrections (this section's `[docs]` commit): status line
`IN PROGRESS`; "Ordering, commits and revert units" names O6's commits and
says each unit's revert chain applies cleanly alone onto the final T5 tree
except O1's (test-file conflict); R5 says, in the present tense, that the
O4+O5 and O6 reverts each apply cleanly alone. Current state is unchanged:
nothing was reverted.

Only running revealed: `ilist_s2_sort_by_depth` is now the largest stage of
the build (above); the 16-rank `setup`/`maintain`/`warmA` rows are 5–20 %
slower in code no task changed.

**Affects:** none

## V1 review

**Verdict:** Passed
**Reviewed:** `500357e^..500357e` (V1's single `[docs]` commit: `Optimizations.md`,
design doc, log). No revert commits: every unit KEEP, so V1 changed no code;
`git diff 436c8d1 HEAD --stat -- src` holds only the T1–T5 commits already
reviewed.
**Evidence:** implementing session's job, output read (no verification job;
all four checks passed). Suite `f3qLZq5fkxWT`,
`scripts/tuolumne/opt_profile/run_opt_profile.flux $D/stage_0b6d8a3 $D/runs_0b6d8a3`,
job log `/p/lustre5/stewartj/Canopy/opt_logs/canopy-opt-profile.f3qLZq5fkxWT.log`.
Flux: COMPLETED, return code 0, queue wait 74 s, run 12.7 min. Provenance
`commit: 0b6d8a3e823d…` equals the staged `COMMIT`, `uncommitted:` and
`DIRTY` empty; the only later commit (`500357e`) touches no code. Twelve done
markers and `### suite status=0`; `rc=139` only on `lap_np16`, `lap_w16`,
`ct_np16`, `ct_w16` after their markers (`Known_issues.md`). `compare` re-run
here with exactly the five metrics against `$D/baseline/runs` (CSV
`build-tuolumne/v1-review-compare.csv`) reproduces the log's five KEEP lines
digit for digit, exit 0, no `ERROR`. Both directions: each metric improves
(+7.2 % to +55.5 %, all above 10 µs, so R7 does not apply), and the
`drv_call_wall` filter at ≤ −5 % yields exactly the eleven rows the log lists.

Checks: the attribution of those rows holds. `git diff 436c8d1 HEAD --
src/Canopy_CommunicationPlan.hpp` adds only `m2l_emissions()`, the
`_m2l_emits_valid` flag and its two assignments (plus a comment), so
`commplan_finalize_m2l`/`commplan_dtt_traversal` run unchanged code; no hunk
of `src/Canopy_DownwardSweep.hpp` falls between `:3774` and `:4432`, where
`dn_post_m2l`'s functions live; O1's `sort_by_leaf` share is ≤ 0.15 % of any
row (R2, under 5 %). `Optimizations.md` (`git diff 436c8d1 HEAD`) has lost the
seven entries the six units and "Drop the unused device View on the hash-map
branch" map to, and gained the deferred T2, T3, T5, T5-review and V1
opportunities, each citing its task and log section. `git log` and
`Optimizations.md` agree (kept: commits present, entries absent). Step 6 did
not need to run. The design-doc edits (status, "Ordering", R5) are present
tense. No prompt file `tasks/optimizations1_V1.md` remains.

1. [nit] `tasks/optimizations1-progress-log.md` `## V1` — the compare CSV was
   written to `build-tuolumne/v1-compare_0b6d8a3.csv`, not `$D/compare_0b6d8a3.csv`
   as V1 **Do** step 3 says; the departure and its reason (the loop guard does
   not list `$D` as writable) are recorded, and the command is otherwise
   identical. No action.
2. [follow-up] The 16-rank `setup`/`maintain`/`warmA` rows and
   `rep_exact_np01` `maintain` are 5–20 % slower in code no task changed
   (`commplan_finalize_m2l`, `repartition`, `l2l_comm`, `dn_post_m2l`). The
   acceptance rule does not charge them to any optimization, but one suite run
   cannot separate node variation from a real shift; a second suite run on
   the final tree would settle it if those phases matter.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `733de98^..b05037b` (T1 `[T1-timers]` through the V1 review;
code commits `733de98`, `d71c7e4`, `b491e5b`, `21e887c`, `e7cbdc2`,
`a47f260`, `9fe78fa`, `b8b84aa`, `bf76997`, `16be180`, `5345b61`, `ae9f413`;
no revert commits). Files outside `tasks/`: the seven `src/` headers,
`tests/tstDownwardSweep.hpp`, `tests/tstMultiSolve.hpp`, `README.md`,
`Optimizations.md` and the two Gate scripts.
**Evidence:** full-tier Gate job `f3qLpzXQDAko`, found rather than recorded
in an earlier section, output read (no new job; all four checks passed):
`scripts/tuolumne/run_ctest_optimizations1.flux sweep
'DownwardSweep|MultiSolve|LaplaceSolve'`, job log
`build-tuolumne/canopy-ctest-opt1.f3qLpzXQDAko.log`, LastTest copies
`build-tuolumne/ctest-opt1-sweep-{serial,hip}.f3qLpzXQDAko.LastTest.log`
(copied here from the `.nojob.` files). Flux COMPLETED, return code 0, queue
wait 1 min 51 s, run 6.65 min. Provenance HEAD `b05037b` (every commit after
`ae9f413`, the last code commit, touches only `tasks/`), `git status
--porcelain -- src tests` empty; DownwardSweep and LaplaceSolve binaries
stamped 09:29–09:36 and MultiSolve binaries 10:20–10:26, all after
`ae9f413` (09:27). `rc_serial=0 rc_hip=0`, SERIAL 18/18, HIP 12/12; no
`FAILED`; the only `SKIPPED` are `LaplaceSolve.bitForBitArtifacts` outside
SERIAL np 1–2 and `LaplaceSolve.crossRankAgreement`, as written. Pass
direction: `sortKeyTableCache` builds `1 1 2`, `mismatch 0 0 0` at every
rank count on both backends; `sharedOccupancy` generation unchanged then new
after the flip, `components_on_other 0 0 0`, `field_mismatch 0 0 0` on SERIAL
(HIP printed, not asserted); `csrMatchesPlan`, `denseKeyClassify{Laplace,
CartesianTaylor}`, `occupancyCompaction` OK 21 SERIAL / 10 HIP;
`m2lFallbackReasonBreakdown` OK 21/10; `bitForBitArtifacts` OK at SERIAL
np 1–2; all 84 SERIAL / 40 HIP `[csr-indexed-vs-hash]` lines `diffs=0`.
Failure direction: no `[csr-matches-plan]` line (168 / 80) has
`swapped_diffs=0`, every new-arm line has `swapped_diffs=1` and
`emissions_throw=1`, and `occupancyCompaction`'s bad occupancy gives
`p2_rel` ≈ 0.94–0.97, so its `> 1e-6` check rejects it.

Checks over the whole range: `review_checks.py` candidates read — K2
`src/Canopy_DownwardSweep.hpp:3425`, `:3517` are nested `TeamThreadRange`
lambdas inside `KOKKOS_LAMBDA`s (correct); K4 hits are the designed copies
(capacity-grown mirrors, per-build scalar and per-depth copies, the hash-map
branch's downloads, debug-only `h_dc_for_filter`); S2 hits are prose; S4
`upload_int` is `src/Canopy_P2P.hpp`'s own (settled in `## T3`). Over the
added `src` lines, no `KOKKOS_CLASS_LAMBDA`, `[=]`, `this->`,
`KOKKOS_ENABLE_`, `MPI_`, `#if 0` or TODO; no history wording in `src`,
`tests`, `README.md` or `Optimizations.md`. `git diff 733de98 HEAD --
src/Canopy_Profiling.hpp` is empty. Every **Removes** of T2, T3 and T5 is
still gone (`git grep -w` over `src`, `tests`, `examples`, `README.md`,
`Optimizations.md`: zero hits for all nineteen names). Every symbol a task
added (`CellOccupancy`, `next_cell_occupancy_generation`,
`sorted_key_table_builds`, `cell_occupancy_generation`,
`Solver::cell_occupancy`, `FallbackBreakdown`, `m2l_emissions`,
`_m2l_emits_valid`, the `_s1_*`, `_s2_*`, `_s5_*` and new `_s3_*` members,
the five position mirrors, the O1 table members, the three timer constants)
has a reader. New owning Views are labelled and name `memory_space`; the
unlabelled ones are unmanaged host wrappers. Conventions applied the same
way in each task (scope ends with a fence or host copy, `grow`-based
capacity, rank-0 shared rule). No prompt file `tasks/optimizations1_*.md`
remains. Known risks: R1, R2, R4, R7 measured in `## V1`, R3 covered by the
passing `csrMatchesPlan`/`bitForBitArtifacts`, R5 stated, R6 handled by the
fence in `CellOccupancy::update`.

Doc changes (through `design-doc-writer`): status COMPLETE; the Measurement
row for `dn_compact_m2l` cites `src/Canopy_DownwardSweep.hpp:4432-4436` (the
call's present location).

1. [follow-up] `scripts/tuolumne/run_ctest_optimizations1.flux` still writes
   `jobid: nojob` and `.nojob.` LastTest copies (`## T2 review`,
   `## T5 review`); this sweep's copies were renamed by hand too.
2. [follow-up] The 16-rank `setup`/`maintain`/`warmA` `drv_call_wall` shift
   in unchanged code (`## V1 review`, 2) is unsettled; a second suite run on
   the final tree would separate node variation from a real shift.

**Affects:** none
