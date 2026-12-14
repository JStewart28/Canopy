# Known Issues

Tracked defects to be addressed in a later session. These are not introduced by
current feature work — they reproduce on the pre-existing baseline.

## HIP solves are not bit-reproducible run to run; the cell partition is

`TreePartitioner` partitions cells with ParMETIS on the host
(`docs/design.md`, "Load Balancing"), and that partition reproduces: two
passes of `MultiSolve` at SERIAL np 2-6 and HIP np 2-4 give the identical
ownership-map hash on every partition and every refresh (the profiling-build
`[Canopy diag] partition` and `refresh_ownership` lines; flux jobs
`f3cZDMUWgsYj` and `f3cZDMd8JhWw`, `fix-hang-rebalance` H2). On SERIAL the
`[multisolve-dev]` lines are identical between the passes at every np. On a HIP
`ExecutionSpace` they are not, even at np 1 where nothing is partitioned: at
np 2-4 no case is identical between two passes, differing by relative 6e-12 to
2e-4, because device reductions accumulate in a run-dependent order (H0c
measured the same at np 1-4 under the previous partitioner).
`LaplaceSolve.bitForBitArtifacts` therefore stays on `Kokkos::Serial`, and at
np 1-2 because the committed reference holds only the (1,0), (2,0) and (2,1)
records (`tests/tstLaplaceSolve.hpp:1214-1222`); `crossRankAgreement` and
`matchesDirectSum` carry ranks 3-6.

Reproduce with `scripts/tuolumne/run_ctest_h2.flux prepro hip` and compare the
two passes' `[multisolve-dev]` lines.

## `DownwardSweep.testIdempotentExecution` compares `locals()` with itself on SERIAL

`tests/tstDownwardSweep.hpp:365-379` snapshots `downward.locals()` after each
of two `execute()` calls with `Kokkos::create_mirror_view_and_copy`. On a host
memory space that returns the view itself, so `h_L1` and `h_L2` alias one
buffer and the locals half of the check cannot fail on SERIAL (or OPENMP). The
potential half is sound: it compares two distinct views. Found by
`01_fix-tests` F2, where `UpwardSweep`'s twin test had the same defect: with
the zeroing `deep_copy` removed from `UpwardSweep::execute()`, its SERIAL
entry still passed. Fixed there with `create_mirror` + `deep_copy`; not yet
applied to `DownwardSweep`. Found by reading, not by a run.

## `SolveFusedM2L.FP32_smokeTest` is disabled: it fails at ≥ 2 ranks

**The case is commented out** (`tests/tstMultiSolve.hpp:1643-1700`), not filtered,
so it is absent from the `Canopy_Test_MultiSolve_MPI_SERIAL` binary, pending
the investigation below. Re-enable it as written once the defect is fixed — do
**not** re-enable it by widening its `5e-2` budget, which would retire the only
signal this defect has.

It passes at 1 rank but fails at 2–6 ranks: the FP32 max relative gradient error
is ≈ 0.277 at np=2, rising to ≈ 0.339 at np=3, well over the test's `5e-2`
budget.

This is a **pre-existing** failure, not a regression from the
registration-coalesced migration work (issue #22): checking out the parent
commit and rebuilding reproduces the identical error to FP32 noise on both
Tuolumne (base `0.27730871` vs current `0.27730911`) and Dane (base/current
`0.27730867`). It reproduces on both platforms, so it is not machine-specific.

The magnitude (≈0.277, not marginally over budget) and the rank-count
dependence point at a multi-rank FP32 accuracy problem in the fused-M2L solve
(e.g. order-dependent reductions or a genuinely too-tight FP32 budget for the
multi-rank path), independent of particle migration — which is verified
bit-exact by `TreePartitioner.testCoalescedMigrateIntegrity`. To be triaged in a
separate session: determine whether the fix is a corrected FP32 accumulation or
a re-justified error budget for the multi-rank FP32 case.

## The `P2P` `unit` test target does not compile

A `make -k` over the whole tree fails one target, at every backend:
**`Canopy_Test_P2P_*`** — 3 errors; `tests/tstP2P.hpp:449` constructs a
`TreeBuilder` with a `std::array<double,3>` bounding-box tolerance where the
constructor (`src/Canopy_TreeBuilder.hpp:164-166`) takes
`std::array<double,6>`. The signature drift traces to commit `8b0298e`
"Refactor Solver constructor".

It is **pre-existing** — test-side drift behind a `src/` signature change, not a
defect in the library. (This entry used to list `Canopy_Test_LaplaceKernel_*`
too; canopy0 C11 updated `tests/tstLaplaceKernel.hpp` to the current operator
signatures.)

The consequence is that `ctest -L unit` cannot be run as the diagnostic layer
described under [Run with CTest](#run-with-ctest) until it is fixed. Build
and run the individually-compiling component tests by name in the meantime. To
be fixed in a separate session: update `tests/tstP2P.hpp` to the current
signature.

## `SingleSolve` fails at np=4 and deadlocks the suite when run with other solves

`SingleSolve` is labeled `unit`, **not** `regression`, for two reasons found
when it was re-enabled in the CTest suite:

1. **Accuracy failure at np=4.** `SingleSolve.PotentialNComps3` and
   `SingleSolve.PotentialAndGradientNComps3` fail at exactly 4 ranks with
   `max_pot_rel_err = 0.00196 vs tol 0.001` (~2× over budget; `0.00207`
   before `mac_satisfied` rejected exact ties,
   `tstSingleSolve.hpp:365`). Ranks 1, 2, 3, 5, 6 pass. This is *not* the FP32
   issue above. The np=4-only signature suggests a partition/decomposition edge
   case specific to that rank count.

2. **State leak that hangs a later test.** When `SingleSolve` runs in the same
   `ctest` process as `MultiSolve` (i.e. `ctest -L regression` before
   `SingleSolve` was demoted), the suite deadlocks several tests later at
   `Canopy_Test_MultiSolve_MPI_SERIAL_np_3`, hanging until the scheduler wall
   kills it. The deadlock does **not** occur when `MultiSolve` runs alone, and
   was isolated to the Canopy binaries (bare back-to-back `flux run`
   invocations, with and without `--exclusive`, do not hang — 14/14 clean). The
   working hypothesis is that `SingleSolve`'s crash (the np=4 failure, or its
   MPI/HIP teardown) leaves orphaned MPI ranks or GPU state that stalls a later
   test's `Kokkos::initialize` — the SERIAL test binaries all bring up the HIP
   backend.

Because of (2), `SingleSolve` is kept out of the `regression` label so that
`ctest -L regression` (`MultiSolve` only) does not deadlock. To be triaged in a separate session: fix the
np=4 accuracy bug, and ensure a failed solve tears down its MPI/GPU state so it
cannot poison subsequent tests in the same `ctest` run.

## Multi-node HIP runs of `scaling_breakdown` segfault at exit

On Tuolumne, `examples/05_scaling_breakdown` at HIP np 16, 32 and 64 (4–16
nodes, GPU-aware Cray MPICH, `MPICH_GPU_SUPPORT_ENABLED=1`) finishes every
measured call and prints `### CANOPY_SCALING done`, then flux reports
`task(s) Segmentation fault` (rc 139). This happened in all 18 multi-node
runs of 2026-10-15, for both binaries, e.g. flux jobs f3eL7uK6JYwq and
f3eL7uT4rgsR. One-node runs at np 1 and 4 exit cleanly (f3eL6K1xHnSK,
f3eL7EPRzEbH). The crash is in
teardown (`Kokkos::finalize` / `MPI_Finalize`), after all output, so the timing
data is complete; the job's exit status is not. Not triaged: one suspect is
GPU-aware MPICH still holding IPC/registration state for device buffers that
`Kokkos::finalize` has already freed. It was found while adding the driver.
`examples/06_maintain_replay` at np 16 on 4 nodes does the same: it prints
`REPLAY_DONE` and then exits with rc 139 (flux job f3po4qi1KLiT, 2026-12-08).
It is not known whether other multi-node HIP binaries do.
The optimization profiling suite
(`scripts/tuolumne/opt_profile/run_opt_profile.flux`) hits it in its four
16-rank configs, `lap_np16`, `lap_w16`, `ct_np16` and `ct_w16`: each ends
rc 139 after `### CANOPY_SCALING done` and leaves one `*.core` file per rank
in the run directory, while its 1- and 4-rank configs exit cleanly. The
suite's baseline job f3pyUehLtCaK (commit `5c0363b`) shows it, so it predates
the opt-ilist-build work (`tasks/opt-ilist-build-progress-log.md`, T1).

## `maintain_replay` at np 64 with `HIP_ENABLE_DEFERRED_LOADING=0` intermittently corrupts the heap in its first `setup`

Observed once in task T2 of `tasks/multinode-comm-scaling.md` (log, `## T2`).
In scale-suite job `f3qwTC68KD1q`, the config `rep_exact_np64_hl` (16 nodes,
`env HIP_ENABLE_DEFERRED_LOADING=0 maintain_replay --label exact_np64 <dense>`,
stage commit `627f09f`) aborted with rc 134 and no done marker. It printed
`REPLAY_CONFIG` and no timer. Two ranks reported `double free or corruption
(!prev)` and one `corrupted size vs. prev_size`, and the rest aborted in
`MPI_Barrier(MPI_COMM_WORLD)` with `PTLTE_NOT_FOUND`. The same launch in the
retry job `f3qxAuRVT3VH` completed, and the launch without the variable has
always completed, so the failure is intermittent and seen only with the
variable set. Both jobs ran the same binaries, and no earlier run set the
variable, so whether it predates this work is unknown. Untriaged: no core file was examined. A failing
`_hl` launch is judged by its done marker, as any launch is.

## `Canopy_Test_CartesianTaylor_SERIAL` run directly at 8 OpenMP threads segfaults before any test

Observed in task T4 of `tasks/multinode-comm-scaling.md` (log, `## T4`). On a
tuolumne pdebug node, inside the Gate job `scripts/tuolumne/run_ctest_mncs.flux`
(the binary run directly from the batch script, not through `flux run`, with
the script's `OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE`),
`OMP_NUM_THREADS=8 ./tests/Canopy_Test_CartesianTaylor_SERIAL
--gtest_filter=<any> --kokkos-num-threads=8` exits rc 139 in most runs: 12 of
15 with `index_map_bijection` and 15 of 15 with `m2l_operators_parallel_bitwise`
(job `f3qxiGfRVj6P`), and 0 of 30 at 1 and 2 threads. With `stdbuf -oL` it
prints nothing first, so it crashes before `RUN_ALL_TESTS` prints, i.e. in
start-up (`Kokkos::initialize` or earlier), not in test code. Neither
`OMP_PROC_BIND` (`close`, `spread`, `false`), `OMP_PLACES=threads`,
`OMP_WAIT_POLICY=ACTIVE`, `OMP_STACKSIZE=1G`, `OMP_TOOL=disabled`,
`HSA_XNACK=1`, `setarch -R` nor a single visible GPU avoids it (jobs
`f3qxhTGTBR7u`, `f3qxjrxZWVbu`). Under `gdb -batch -ex run` it passed both
times it was tried (`f3qxgnfeyxjq`, `f3qxhTGTBR7u`). No backtrace was taken.
Under ctest the binary runs at `OMP_NUM_THREADS=1` and passes. The binary was
built at the T4 commit `6bb48e7`; no pre-T4 non-MPI binary exists in
`build-tuolumne/` to show whether the crash predates T4, but the crash
precedes every test body, including tests that do not call T4's code.
`scripts/tuolumne/t4_diag.sh` reproduces it as a Gate extra command.
