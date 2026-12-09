# Per-call basis math: a Cartesian-Taylor ladder term table and one-recurrence spherical harmonics

**Status:** NOT STARTED

## Problem

Both shipped far-field bases redo index or special-function arithmetic on every
call that could be done once.

- **Cartesian-Taylor M2L ladder.** `Canopy::CartesianTaylor::derivative_ladder`
  (`src/Canopy_CartesianTaylorBasis.hpp:193-264`) walks `inverse_slot` once per
  ladder slot and calls `slot` up to seven times per slot to locate the terms of
  the recurrence. `CartesianTaylorBasis::m2l_operator_block` (`:988-1019`) then
  calls `inverse_slot` twice and `slot` once per operator entry to assemble the
  block. Nothing is reused between calls. `m2l_operator_block` runs once per key
  in `build_m2l_operators` (`:1186-1246`, host, the `ilist_s4_op_table_build`
  timer) and once per pair in `m2l_translate` (`:1065-1118`), which
  `DownwardSweep::run_m2l_fallback_at_depth`
  (`src/Canopy_DownwardSweep.hpp:3252-3298`) launches one team per fallback
  pair inside the `m2l_kernel` timer (`:3236`). The replay driver
  (`examples/06_maintain_replay`, `P_ORDER = 3` at
  `maintain_replay.cpp:98`) has about 90k fallback pairs per build (its
  `REPLAY` lines' `m2l_fallback`), and README "Batch the per-pair M2L fallback
  on the device" measures one fallback pair at about $6.3 \times 10^{-7}$ s on
  HIP, so the fallback is most of the replay's `m2l_kernel` (about 92 ms per
  solve at np 1 in `build-tuolumne/maintain_replay/replay_t6_L1_dense_np01.*.log`).
- **Laplace spherical harmonics.** `Canopy::Ynm`
  (`src/Canopy_LaplaceKernel.hpp:77-98`) evaluates one $Y_{n,m}$ per call: two
  `tgamma`, `cos`/`sin` of $m\phi$ and an upward Legendre recurrence from
  $P_m^m$ (`Pnm_impl`, `:43-73`). Every caller wants many entries at one point,
  so it repeats the recurrence per entry. Worst are `m2m_translate`
  (`:447-529`) and `l2l_translate` (`:1221-1311`), which call `Ynm` inside the
  per-output-row loop of a `TeamThreadRange`: every row re-evaluates the same
  harmonics of the same offset. At $P = 6$ the Laplace scaling driver
  (`/p/lustre5/stewartj/Canopy/scaling_shared_np01/driver.*.log`, `tsolve`)
  spends about 27 ms in `m2m`, 67 ms in `l2l_kernel`, 1.1 ms in `p2m` and
  1.2 ms in `l2p` per solve.

The end state: the ladder and the operator-block assembly read a term table
fixed at compile time and produce bit-identical values; every Laplace caller
fills a whole harmonic table at a point with one recurrence. Each change is kept
only if its target metric in the optimization profiling suite improves by at
least 5 % against the shared baseline; otherwise it is reverted.

Out of scope: the shape of the fallback launch (one team per pair, every thread
of the team building the whole operator), which README "Batch the per-pair M2L
fallback on the device" tracks; the fused M2L kernels; `taylor_monomials`,
P2M/M2M/L2L/L2P of the Cartesian-Taylor basis (their `inverse_slot` calls are
per particle or per parent, not per pair); `cartesian_to_spherical`; the
`A_table` and `aux_tables_type` of either basis.

## Approach

Two optimizations, independent of each other, each in its own task and its own
commits so either can be reverted alone. One profiling-suite run on the branch
judges both, because their target metrics touch disjoint code: T1 changes only
the Cartesian-Taylor basis and is judged on the replay configs, which run only
that basis; T2 changes only the Laplace basis and is judged on the `lap_*`
configs, which run only that basis.

### T1: a compile-time term table for the ladder and the operator block

The table is a `constexpr` value computed at compile time from the ladder order,
not a View in `aux_tables_type`. The order is a template constant everywhere the
ladder runs (`m2l_ladder_order = 2 * P_ORDER`, `:905`; the three test callers
pass `constexpr` orders), so no runtime data is needed, no signature gains an
`aux` argument, and host callers (`build_m2l_operators`, the tests) and the
device caller (`m2l_translate`) read the same table. It is the opposite of the
runtime indirection recorded as **R3** of `tasks/cartesian-taylor-basis.md`
(a trait that became a runtime value): every index the table holds is a
compile-time constant the compiler may fold.

- `inverse_slot` becomes `constexpr` (it already is `KOKKOS_INLINE_FUNCTION`
  and loop-only, so this is legal C++17).
- New in namespace `Canopy::CartesianTaylor`, after `inverse_slot`:

  ```cpp
  // Term list of the multi-index recurrence for every slot of degree
  // 1..MaxOrder, in the exact order derivative_ladder accumulates them.
  template <int MaxOrder>
  struct LadderTable
  {
      static constexpr int n_slots = num_slots( MaxOrder );
      static constexpr int max_terms = 6;     // k_i term + 2 per direction
      int lead_dir[n_slots] = {};             // i: the -r_i b_k term
      int lead_slot[n_slots] = {};            // slot(k)
      int n_terms[n_slots] = {};
      int term_slot[n_slots][max_terms] = {};
      int term_r[n_slots][max_terms] = {};    // 0..2: times r[j]; 3: times 1
      double term_w[n_slots][max_terms] = {}; // k_i, 2 k_j, or k_j (k_j - 1)
  };
  template <int MaxOrder>
  KOKKOS_INLINE_FUNCTION constexpr LadderTable<MaxOrder> make_ladder_table();
  ```

  Entry `s = 0` is unused (the base case). The generator is the body of the
  current ladder loop with each `out[...]` access replaced by recording the
  slot, weight and `r` direction.
- `derivative_ladder` becomes `template <int MaxOrder> derivative_ladder(
  const double r[3], double b, double* out )` (the `max_order` argument goes).
  It binds `constexpr LadderTable<MaxOrder> tbl = make_ladder_table<MaxOrder>();`
  as a local and runs, per slot `s` in `[1, n_slots)`:

  $$acc = -r_{i} \, out[lead],\qquad acc \mathrel{-}= (w_t \cdot \hat r_{t}) \cdot out[slot_t] \ \text{for each term } t,\qquad out[s] = acc \cdot w^{-1}$$

  with $\hat r = (r_0, r_1, r_2, 1)$. Multiplying by exactly `1.0` and
  evaluating each product left to right reproduces the current arithmetic bit
  for bit: the current code computes `( 2.0 * k_j ) * r_j * out`, `k_i * out` and
  `k_j ( k_j - 1 ) * out` in the same association, all weights are small exact
  integers in binary64, and the terms are subtracted in the same order (the
  `k_i` term, then for `j = 0, 1, 2` the `2 k_j r_j` term before the
  `k_j (k_j - 1)` term).
- `CartesianTaylorBasis` gains a second compile-time table for
  `m2l_operator_block`: for each `(p_slot, q_slot)` the ladder slot
  `slot(p + q)`, and for each `q_slot` the sign $(-1)^{|q|}$. The block then
  becomes `op[m2l_op_index(p, q)] = sign[q] * bk[pq[p][q]]`, again bit-identical.
  It is part of T1 because it is the same per-pair index arithmetic in the same
  call: at $P = 3$ the block makes 420 `inverse_slot` and 400 `slot` calls per
  pair, against the ladder's 83 `inverse_slot` calls.
- The recompute is deleted from `src/`. A verbatim copy of the current
  `derivative_ladder` moves into `tests/tstCartesianTaylor.hpp` as
  `reference_derivative_ladder`, the oracle of a new bitwise test.

### T2: all spherical harmonics of a point in one recurrence

New in namespace `Canopy`, replacing `Ynm`, `Pnm_impl` and `double_factorial`
in `src/Canopy_LaplaceKernel.hpp`:

```cpp
// Y[coeff_index(n, m)] = Y_{n,m}(theta, phi) for 0 <= m <= n <= MaxN, in this
// file's Greengard convention (Condon-Shortley phase in P_n^m, so
// Y_{n,-m} = conj(Y_{n,m})). theta in [0, pi], phi in radians.
template <class Scalar, int MaxN>
KOKKOS_INLINE_FUNCTION void
Ynm_table( Scalar theta, Scalar phi,
           Kokkos::complex<Scalar> ( &Y )[( MaxN + 1 ) * ( MaxN + 2 ) / 2] );
```

With $x = \cos\theta$, $s = \sin\theta \ge 0$ and the normalized Legendre
function $\tilde P_n^m = \sqrt{(n-m)!/(n+m)!}\,P_n^m(x)$:

$$\tilde P_0^0 = 1,\qquad \tilde P_m^m = -\sqrt{\tfrac{2m-1}{2m}}\; s\, \tilde P_{m-1}^{m-1},\qquad \tilde P_{m+1}^m = \sqrt{2m+1}\; x\, \tilde P_m^m,$$

$$\tilde P_n^m = \frac{(2n-1)\, x\, \tilde P_{n-1}^m - \sqrt{(n-1)^2 - m^2}\; \tilde P_{n-2}^m}{\sqrt{n^2 - m^2}},$$

and $Y_{n,m} = \tilde P_n^m e^{im\phi}$ with $e^{im\phi}$ by repeated complex
multiplication of $e^{i\phi} = (\cos\phi, \sin\phi)$. That is $O(\text{MaxN}^2)$
arithmetic, one `sin`/`cos` pair each for $\theta$ and $\phi$, and no `tgamma`.
The normalization is folded into the recurrence; nothing is added to
`aux_tables_type`. Provenance: the recurrences follow from Greengard eqs. 3.33
and 3.34 (the source `Pnm_impl` cites) by substituting the normalization; cite
that on the declaration.

Callers, each computing the table once per call (per thread, in registers, as
`m2l_translate` already does with its `Y_tbl`), before any `TeamThreadRange`:

| Caller | Now | After |
|---|---|---|
| `p2m_contribution` (`:404-434`) | `Ynm(n, -m)` per entry | `Ynm_table<Scalar, P>`, read `conj(Y[coeff_index(n, m)])` |
| `m2m_translate` (`:447-529`) | `Ynm(n, -m)` per row, per $(n, m)$ | table of degree `P` before the `TeamThreadRange`; $Y_{n,M}$ is `Y[coeff_index(n, M)]` for $M \ge 0$, its conjugate at $-M$ otherwise |
| `m2l_translate` (`:552-664`) | fills `Y_tbl[L*L+L+M]`, $L \le 2P$, one `Ynm` per entry | `Ynm_table<Scalar, 2 * P>` then expand into the same `Y_tbl` layout by conjugation; inner loops unchanged |
| `build_m2l_operators` (`:887-1024`, fill at `:956-961`) | same as `m2l_translate` | same as `m2l_translate` |
| `l2l_translate` (`:1221-1311`) | `Ynm(nmj, mmk)` per row, per $(n, m)$ | table of degree `P` before the `TeamThreadRange`, read as in `m2m_translate` |
| `l2p_evaluate` (`:1345-1455`, fill at `:1357-1366`) | `Ynm(n, m)` per entry into `Y_tbl[coeff_index(n, m)]` | `Ynm_table<Scalar, P>( theta, phi_ang, Y_tbl )` directly |

`Ynm`, `Pnm_impl` and `double_factorial` have no other caller in `src/` or
`examples/`. They move, unchanged in body, into a new test header
`tests/CanopyTest_YnmReference.hpp` (namespace `CanopyTest`, `Ynm` renamed
`Ynm_reference`), which is the per-entry oracle for the new table test and for
the existing host references: `tests/tstLaplaceKernel.hpp:131,137,143,291,367`
and `tests/tstUpwardSweep.hpp:132`.

The values change in the last bits, so the bitwise records of
`tests/data/laplace_solve_P6.txt` (the `locals`, `optab` and `field` records at
least) are regenerated, by the procedure that file's header states, after the
code is final.

### Measurement

The suite and the acceptance rule are `scripts/tuolumne/opt_profile/README.md`.
The baseline is `/p/lustre5/stewartj/Canopy/opt_baseline/runs`, produced from
`5c0363b`. Target metrics, in `opt_profile.py` form:

| Optimization | Task | Metric | Why this one |
|---|---|---|---|
| Ladder term table | T1 | `rep_*:solve:m2l_kernel` | The replay configs (`rep_exact_np01/04`, `rep_adm_np01/04`) are Cartesian-Taylor at $P = 3$ with about 90k fallback pairs per build; `m2l_kernel` encloses `run_m2l_fallback_at_depth`, which calls `m2l_operator_block` per pair. |
| One-recurrence harmonics | T2 | `lap_*:tsolve:p2m+m2m+l2l_kernel+l2p` | The four Laplace kernels that call `Ynm` on the steady-state solve path. `ilist_s4_op_table_build` is absent from `lap_*` `tsolve` (the operator cache hits), so it cannot be in the sum; T3 records its `cold` value. |

All four timers are kernel-only (communication has its own keys), so the
15 % comm-variance rerun rule of the suite README does not apply to either
metric.

### Conventions

| Convention | Why | Check |
|---|---|---|
| Work happens in `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-basis-math` on branch `opt/basis-math`, built in its own `build-tuolumne/`. | Six sibling designs build concurrently in their own clones; a shared tree mixes their binaries. | `git -C <clone> branch --show-current` prints `opt/basis-math`; the log's `**Commits:**` SHAs exist on that branch. |
| Each optimization lands in its own commits; no commit mixes T1 and T2 files. T2's regenerated reference data is its own commit, directly after T2's code commit. Tooling (T0) is separate from both. | Each must be revertible alone with `git revert` (suite README, acceptance rule). | `git show --stat <sha>` for every T1/T2 SHA touches only that task's **Fill in** files. |
| T1 changes only `src/Canopy_CartesianTaylorBasis.hpp` and `tests/tstCartesianTaylor.hpp`. T2 changes only `src/Canopy_LaplaceKernel.hpp`, `tests/tstLaplaceKernel.hpp`, `tests/tstUpwardSweep.hpp`, the new `tests/CanopyTest_YnmReference.hpp` and `tests/data/laplace_solve_P6.txt`. | Sibling designs own the sweeps (`Canopy_DownwardSweep.hpp`, `Canopy_UpwardSweep.hpp`), P2P and the tree code; footprint outside the bases creates merge conflicts. | `git diff 5c0363b --stat` on the branch. |
| The ladder and operator block are bit-identical to the recompute they replace. | `m2l_fused_vs_fallback` asserts exact equality between the table path and the per-pair path, and any value change would hide inside the accuracy tolerances of the solve tests. | `cartesian_taylor.ladder_table_bitwise` (T1) compares with `==`. |
| Index tables are `constexpr`, computed at compile time from a template order; no View, no runtime-sized table, no change to `aux_tables_type` of either basis. | A runtime indirection measured +18 % on the M2L before (R3 of `tasks/cartesian-taylor-basis.md`); a compile-time table lets the compiler fold indices. | grep the diff for `Kokkos::View` and `aux_tables_type`: no new hits. |
| Device-callable functions are `KOKKOS_INLINE_FUNCTION`, call `Kokkos::` math (`Kokkos::sqrt`, `Kokkos::sin`, `Kokkos::cos`), and contain no backend `#ifdef`. | One source for SERIAL and HIP; `std::` math is host-only under HIP. | grep the diff for `std::sqrt\|std::sin\|std::cos\|KOKKOS_ENABLE_` in `src/`: no hits. |
| No allocation and no `Kokkos::fence`, `deep_copy` or mirror on any changed path; tables are fixed-size local arrays sized by `constexpr` expressions. | These run per pair, per parent or per particle on device. | grep the diff for `Kokkos::View\|deep_copy\|create_mirror\|fence\|new \|malloc` in `src/`: no hits. |
| No MPI or communicator change. | Both changes are on-node arithmetic. | grep the diff for `MPI_`: no hits. |
| A changed signature has every caller updated in the same commit, and nothing is left as a wrapper. `derivative_ladder<MaxOrder>` callers: `src/Canopy_CartesianTaylorBasis.hpp:993`, `tests/tstCartesianTaylor.hpp:412,528,1816`. `Ynm` callers are the six in T2's table plus the six test lines named above. | Delete rather than shim. | `grep -rn "derivative_ladder(\|Ynm<\|Pnm_impl\|double_factorial" src examples` after each task: only the new forms. |
| Declarations state units and conventions: `r` in length units, `b` softening squared (length$^2$); `theta` in $[0, \pi]$, `phi` in radians, the Condon–Shortley phase and $Y_{n,-m} = \overline{Y_{n,m}}$; the table layout `coeff_index(n, m)`. Provenance is cited on `Ynm_table` and kept on `derivative_ladder`. | Not recoverable from the arithmetic. | By reading the declarations. |
| Comments describe the code as it is. The `aux_tables_type` comment block (`src/Canopy_CartesianTaylorBasis.hpp:569-582`, "STILL NO TABLE") and `derivative_ladder`'s header are rewritten by T1 to state where the term table lives and why it is compile-time. No "previously", "no longer", "used to". | `CLAUDE.md` general guidelines. | `git diff \| grep -iE "previously\|no longer\|used to\|is gone\|old version"`: no hits. |
| New tests go into the existing test files as `TEST`s, so they inherit the existing ctest registration and `unit` label; no `tests/CMakeLists.txt` change. | The stems already register at SERIAL and HIP. | `git diff 5c0363b -- tests/CMakeLists.txt` is empty. |
| Build only the targets a task names; `make -j <targets>` in the clone's `build-tuolumne/`, never a bare `make`. | `CLAUDE.md` Builds. | The log's build line names its targets. |
| Gates run as anchored ctest regexes inside a flux batch job (T0's script), SERIAL at np 1–6 and HIP at np 1–4, as each task's exit criterion lists. | `CLAUDE.md` Tests; `systems/tuolumne/claude.md` §5. | The log's `**Jobs:**` line names the job and the regex. |
| New code builds warning-free under the project's flags. | `kokkos-mpi-cmake` toolchain rule. | `make` output of the named targets shows no new warning from a changed file. |
| Markdown math uses KaTeX `$...$` / `$$...$$`. | `CLAUDE.md` Math in markdown. | grep README and comments for `\f$`: no new hits. |
| `README.md` changes are limited to this design's two Future Optimizations entries, made only in T3. | Siblings edit README concurrently. | `git diff 5c0363b -- README.md` touches only "A precomputed term table for the Cartesian-Taylor derivative ladder" and "Evaluate all spherical harmonics of a point in one recurrence". |

### Deliberate deviations

- **The ladder table is compile-time, not in `aux_tables_type`.** README's entry
  places it in `aux_tables_type`. That would make the table a runtime View read
  through the kernel argument, would need `m2l_operator_block` to take `aux`
  (changing its host and test callers), and repeats the indirection that R3 of
  `tasks/cartesian-taylor-basis.md` measured as a regression.
- **The operator-block index arithmetic is tabled together with the ladder.** It
  is outside `derivative_ladder` but is the same per-pair index work in the same
  call and is larger at $P = 3$; measuring the ladder alone would leave most of
  the opportunity on the table.
- **`Ynm_table` takes `theta`, `phi`, not the Cartesian offset.** Taking $x$,
  $s$ and $e^{i\phi}$ from the offset directly would also drop the `acos`,
  `atan2` and the `sin`/`cos` round trip, but it changes `cartesian_to_spherical`
  and every caller's setup. It is left for a later measurement.
- **Each thread builds its own harmonic table** in `m2m_translate` and
  `l2l_translate`, rather than one thread into team scratch plus a barrier. That
  is the pattern `m2l_translate` already uses, needs no scratch-size change in
  `UpwardSweep` or `DownwardSweep` (sibling-owned files), and costs
  $O(P^2)$ per thread against one `Ynm` evaluation, each $O(P)$ plus two
  `tgamma`, per $(n, m)$ term of every row it replaces.

### Overlap with sibling designs

Files overlapping with concurrent designs, for the merge after acceptance:
`opt-solve-modes` changes `l2p_evaluate` (gradient-only mode) in
`src/Canopy_LaplaceKernel.hpp`, where T2 changes the `Y_tbl` fill;
`opt-m2l-kernel` changes the `m2l_core` interface and the fallback launch that
calls `m2l_translate` in both bases, where T1 changes what `m2l_operator_block`
does inside. No sibling is expected to touch `derivative_ladder`, `Ynm` or
`m2m_translate`/`l2l_translate`.

## Current state

- The clone does not exist at design time. T0 expects it at
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-basis-math`, branch
  `opt/basis-math`, at `5c0363b`, and does not create it.
- `scripts/tuolumne/opt_profile/` (README, `run_opt_profile.flux`,
  `stage_opt_profile.sh`, `opt_profile.py`) exists only uncommitted in the main
  checkout `/g/g20/stewartj/research-bridges/canopy-dev/Canopy`, so a clone of
  `5c0363b` lacks it. T3j and T3 call it by absolute path in the main checkout;
  the staging script reads the commit from the build directory's own checkout,
  so this is correct.
- The baseline `/p/lustre5/stewartj/Canopy/opt_baseline/runs` is being
  produced; at design time it holds no logs. T3 needs it complete (twelve
  `<config>.log` files and `JOBID`).
- `derivative_ladder` takes a runtime `max_order`; `inverse_slot` is not
  `constexpr`. The tests run the ladder at orders 4 (`max_k`), 6 (`fd_max_k`)
  and `2 * P` with `P = 2` (`tests/tstCartesianTaylor.hpp:40,510,1760`); no test
  instantiates the basis at $P = 3$, which is what the replay runs.
- `scripts/tuolumne/run_laplace_solve_regenerate.flux` and every existing
  `run_ctest_*.flux` hardcode the main checkout's paths, so none runs against
  the clone as written.
- Known pre-existing defects that touch the gate stems (README Known Issues):
  HIP solves are not bit-reproducible, so `LaplaceSolve.bitForBitArtifacts` is
  SERIAL np 1–2 only; `DownwardSweep.testIdempotentExecution` cannot fail on
  SERIAL; `SingleSolve` fails at np 4 and is not in any gate here.

## Progress log

Consult [opt-basis-math-progress-log.md](opt-basis-math-progress-log.md) before
implementing a task, changing a signature, or reopening a question this design
treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

Gate regexes used below:

- **SERIAL-T1:** `^Canopy_Test_CartesianTaylor_SERIAL$|^Canopy_Test_(CartesianTaylorSolve|DownwardSweep)_MPI_SERIAL_np_[1-6]$`
- **HIP-T1:** `^Canopy_Test_CartesianTaylor_HIP$|^Canopy_Test_(CartesianTaylorSolve|DownwardSweep)_MPI_HIP_np_[1-4]$`
- **SERIAL-T2:** `^Canopy_Test_LaplaceKernel_SERIAL$|^Canopy_Test_(UpwardSweep|DownwardSweep|LaplaceSolve|MultiSolve)_MPI_SERIAL_np_[1-6]$`
- **HIP-T2:** `^Canopy_Test_LaplaceKernel_HIP$|^Canopy_Test_(UpwardSweep|DownwardSweep|LaplaceSolve|MultiSolve)_MPI_HIP_np_[1-4]$`

### T0 — Configure the clone's build, add the gate script, and record the pre-change gate — **NOT STARTED**
**Depends on:** none
**Fill in:** new `scripts/tuolumne/run_ctest_opt_basis_math.flux`;
  `scripts/tuolumne/run_laplace_solve_regenerate.flux` (path lines only).
**Removes:** nothing.
**Reference:** `scripts/tuolumne/run_ctest_cheap_t5_hip.flux` (provenance block,
  HIP environment, `--bank=unm`, `--time-limit`); `run_cmake_tuolumne.sh`;
  `systems/tuolumne/claude.md` §1, §5.
**Do:**
1. In the clone: `mkdir build-tuolumne && cd build-tuolumne`, activate the spack
   environment (`systems/tuolumne/claude.md` §1), run `bash ../run_cmake_tuolumne.sh`.
2. Write `run_ctest_opt_basis_math.flux <regex> <serial|hip>`: 1 node,
   `--exclusive`, `--time-limit=20m`, `-q pdebug`, `--bank=unm`, output to the
   clone's `build-tuolumne/{{name}}.{{jobid}}.log`;
   `CANOPY_SRC=${CANOPY_SRC:-/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-basis-math}`;
   exports the static-TLS workaround always and the GPU-aware MPI variables only
   for `hip`; prints the provenance block of the reference script (HEAD,
   porcelain status of `src tests examples`); runs
   `ctest --output-on-failure -R "$1"` in `${CANOPY_SRC}/build-tuolumne`.
3. In `run_laplace_solve_regenerate.flux` replace the two path assignments with
   `CANOPY_SRC=${CANOPY_SRC:-/g/g20/stewartj/research-bridges/canopy-dev/Canopy}`
   and `CANOPY_BUILD=${CANOPY_BUILD:-${CANOPY_SRC}/build-tuolumne}`, and say in
   its header comment that `flux batch` passes the submitting environment, so
   exporting `CANOPY_SRC` selects the checkout.
4. Build the union of the gate targets:
   `make -j 32 Canopy_Test_CartesianTaylor_SERIAL Canopy_Test_CartesianTaylor_HIP Canopy_Test_LaplaceKernel_SERIAL Canopy_Test_LaplaceKernel_HIP Canopy_Test_CartesianTaylorSolve_MPI_SERIAL Canopy_Test_CartesianTaylorSolve_MPI_HIP Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP Canopy_Test_UpwardSweep_MPI_SERIAL Canopy_Test_UpwardSweep_MPI_HIP Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_LaplaceSolve_MPI_HIP Canopy_Test_MultiSolve_MPI_SERIAL Canopy_Test_MultiSolve_MPI_HIP`.
5. Submit the union of SERIAL-T1 and SERIAL-T2, and of HIP-T1 and HIP-T2, on
   the unchanged code; record each entry's outcome in the log as the pre-change
   gate. Commit the two scripts (one commit).
**Exit criterion:** in the clone's `build-tuolumne/`, `ctest -N -R` with the
  SERIAL union lists 32 entries and with the HIP union 22 (no `_valgrind`
  entry, no other stem); both gate jobs completed and every entry's outcome is
  in the log. A script given an unanchored stem does not count: the listing
  counts are what show the anchors exclude `_valgrind` and neighbouring stems.

### T1 — Compile-time term table for the Cartesian-Taylor ladder and operator block — **NOT STARTED**
**Depends on:** T0
**Fill in:** `src/Canopy_CartesianTaylorBasis.hpp`: `inverse_slot` (`:133-152`,
  add `constexpr`), new `LadderTable`/`make_ladder_table` after it,
  `derivative_ladder` (`:154-264`, template on the order, table-driven),
  the operator-block index table and `m2l_operator_block` (`:932-1019`), the
  `aux_tables_type` comment (`:543-598`) and the `build_m2l_operators` /
  `m2l_translate` comments that describe the recompute.
  `tests/tstCartesianTaylor.hpp`: the three `derivative_ladder` callers
  (`:412`, `:528`, `:1816`), new `reference_derivative_ladder`, new test
  `cartesian_taylor.ladder_table_bitwise`.
**Removes:** the runtime-order `derivative_ladder( r, b, max_order, out )` and its
  per-slot `inverse_slot`/`slot` arithmetic; the per-entry `inverse_slot`/`slot`
  calls in `m2l_operator_block`; the "STILL NO TABLE" paragraph and every comment
  that says the ladder recomputes its indices per call.
**Reference:** the current `derivative_ladder` (`:193-264`), whose term order the
  table reproduces; `m2l_operator_block` (`:988-1019`); Approach, T1.
**Do:**
1. Add the tables and switch both functions to them (Approach, T1).
2. Move the current ladder body verbatim into the test file as
   `reference_derivative_ladder( r, b, max_order, out )`, with a comment naming
   it as the oracle for the table.
3. `ladder_table_bitwise`: over `buildSamples()` (76 samples), for orders 4 and 6,
   `derivative_ladder<Order>` equals `reference_derivative_ladder` with `==` at
   every slot; and for `CartesianTaylorBasis<double, 2, 1>` and
   `CartesianTaylorBasis<double, 3, 1>`, `m2l_operator_block` equals an operator
   assembled in the test from the reference ladder by the current formula
   ($(-1)^{|q|}\, b_{p+q}$). The failure message names the order, sample, slot
   and both values in `%a`.
4. Failure direction, in a scratch edit that is not committed: swap the order of
   two terms of one slot in `make_ladder_table`; the new test fails naming that
   slot. Record the message in the log and restore.
5. Build `Canopy_Test_CartesianTaylor_SERIAL Canopy_Test_CartesianTaylor_HIP
   Canopy_Test_CartesianTaylorSolve_MPI_SERIAL Canopy_Test_CartesianTaylorSolve_MPI_HIP
   Canopy_Test_DownwardSweep_MPI_SERIAL Canopy_Test_DownwardSweep_MPI_HIP`, and
   additionally `scaling_breakdown_ct maintain_replay`, which instantiate the
   ladder on device at $P = 2$ and $P = 3$.
6. Commit (one or more commits, T1 files only).
**Exit criterion:** `run_ctest_opt_basis_math.flux` with SERIAL-T1 (`serial`) and
  with HIP-T1 (`hip`) passes every entry, including
  `cartesian_taylor.ladder_table_bitwise` and `m2l_fused_vs_fallback`; the
  scratch term swap of Do 4 makes `ladder_table_bitwise` fail naming the swapped
  slot; neither `derivative_ladder` nor `m2l_operator_block` calls
  `inverse_slot` or `slot` (by reading the diff).

### T2 — One-recurrence spherical-harmonic table for the Laplace basis — **NOT STARTED**
**Depends on:** T0
**Fill in:** `src/Canopy_LaplaceKernel.hpp`: new `Ynm_table`; the six callers in
  the Approach T2 table. New `tests/CanopyTest_YnmReference.hpp`.
  `tests/tstLaplaceKernel.hpp` (`:131,137,143,291,367`; new test
  `LaplaceKernel.testYnmTableVsReference`), `tests/tstUpwardSweep.hpp:132`.
  `tests/data/laplace_solve_P6.txt` (records and provenance block).
**Removes:** `Ynm`, `Pnm_impl` and `double_factorial` from
  `src/Canopy_LaplaceKernel.hpp` (moved to the test header as the reference);
  every per-entry `Ynm` call in `src/`; the superseded records of
  `laplace_solve_P6.txt`.
**Reference:** `Ynm`/`Pnm_impl` (`src/Canopy_LaplaceKernel.hpp:43-98`) for the
  convention; the convention note at `:337-348`; Approach, T2;
  the regeneration procedure in the header of `tests/data/laplace_solve_P6.txt`
  and in `scripts/tuolumne/run_laplace_solve_regenerate.flux`; the last
  regeneration, `tasks/canopy0-progress-log.md` (C11, job `f3cvgaNGZL3H`).
**Do:**
1. Implement `Ynm_table` and switch the six callers. In `m2m_translate` and
   `l2l_translate`, build the table above the `TeamThreadRange`.
2. Create the reference header and point the six test lines at
   `CanopyTest::Ynm_reference`.
3. `testYnmTableVsReference`: `Ynm_table<double, 12>` against `Ynm_reference` for
   every $0 \le m \le n \le 12$ at $\theta \in \{0, \pi\}$, the equator, and a
   fixed set of 64 random $(\theta, \phi)$ (seeded), absolute tolerance
   $10^{-13}$ on real and imaginary parts; the failure names $(n, m, \theta,
   \phi)$. Record the measured worst difference in the log.
4. Failure direction, scratch edit not committed: drop the minus sign of the
   $\tilde P_m^m$ step; the new test fails at odd $m$. Record and restore.
5. Build the T2 gate targets (T0 Do 4, the `LaplaceKernel`, `UpwardSweep`,
   `DownwardSweep`, `LaplaceSolve` and `MultiSolve` SERIAL and HIP targets) and
   `scaling_breakdown`. Commit the code (T2 code commit).
6. Run SERIAL-T2 against the old data. `LaplaceSolve.bitForBitArtifacts` is
   expected to fail at np 1–2 on hash records; record which records and that
   `crossRankAgreement` and `matchesDirectSum` passed. Any other failure stops
   the task.
7. Regenerate: from the clone, `export CANOPY_SRC=$PWD; flux batch
   scripts/tuolumne/run_laplace_solve_regenerate.flux`; merge the three parts
   in the order (1,0), (2,0), (2,1) under the existing header; rewrite the
   header's provenance paragraph to name the code commit, the job, and which
   records changed. Commit the data alone (T2 data commit).
**Exit criterion:** `run_ctest_opt_basis_math.flux` with SERIAL-T2 and HIP-T2
  passes every entry with the regenerated data; Do 6 shows
  `bitForBitArtifacts` failing against the old data, and Do 4 shows the table
  test failing on the sign drop; `grep -rn "Ynm<\|Pnm_impl\|double_factorial" src
  examples` returns nothing.

### T3j — Build, stage and submit the profiling suite on the branch — **NOT STARTED**
**Depends on:** T1, T2
**Fill in:** nothing in the tree. Uses the main checkout's
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/`.
**Submits:** `run_opt_profile.flux` (main checkout path), 4 nodes × 60 min,
  `-q pdebug`, `--bank=unm` (both declared in the script). Expected run time
  35–45 min, from the suite README. Staged directory
  `/p/lustre5/stewartj/Canopy/opt_basis-math/stage_<sha>`; output
  `/p/lustre5/stewartj/Canopy/opt_basis-math/runs_<sha>`, where `<sha>` is
  `git rev-parse --short HEAD` of the clone.
**Removes:** nothing.
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Running it on a branch".
**Do:**
1. In the clone, check the tree is clean (`git status --porcelain -- src
   examples` empty) and HEAD contains T1's and T2's commits.
2. If `build-tuolumne/` is absent, configure it as T0 Do 1.
   `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay` in it.
3. `D=/p/lustre5/stewartj/Canopy/opt_basis-math; SHA=$(git rev-parse --short HEAD)`;
   `<main>/scripts/tuolumne/opt_profile/stage_opt_profile.sh build-tuolumne $D/stage_$SHA`.
4. `flux batch <main>/scripts/tuolumne/opt_profile/run_opt_profile.flux
   $D/stage_$SHA $D/runs_$SHA` with no extra arguments. Put the job ID, SHA and
   paths on the log's `**Jobs:**` line.
**Exit criterion:** the three drivers built without new warnings from the
  changed files; `$D/stage_$SHA/COMMIT` names HEAD and `$D/stage_$SHA/DIRTY` is
  empty; `flux job info <id>` (or `flux jobs`) shows the job accepted, and its
  ID is on the log's `**Jobs:**` line.

### T3 — Compare against the baseline and apply the acceptance rule — **NOT STARTED**
**Depends on:** T3j
**Fill in:** `README.md` (the two Future Optimizations entries only); reverts of
  T1's and/or T2's commits when rejected.
**Removes:** for each KEEP, its README Future Optimizations entry ("A precomputed
  term table for the Cartesian-Taylor derivative ladder", "Evaluate all
  spherical harmonics of a point in one recurrence"); for each REJECT, its
  commits (by `git revert`, data commit included).
**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and
  "The acceptance rule".
**Do:**
1. Check the suite log in `/p/lustre5/stewartj/Canopy/opt_logs/` ends with
   `### suite status=0`, and that the baseline `runs/` is complete. A failed
   launch is diagnosed and resubmitted (T3j Do 3–4) before anything is judged.
2. ```bash
   P=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/opt_profile.py
   B=/p/lustre5/stewartj/Canopy/opt_baseline/runs
   python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv \
       --metric 'rep_*:solve:m2l_kernel' \
       --metric 'lap_*:tsolve:p2m+m2m+l2l_kernel+l2p'
   ```
3. From the CSV, list every `drv_call_wall` row with improvement at or below
   −5 %. A regression in a config that runs a kept optimization's basis
   (`rep_*` and `ct_*` for T1, `lap_*` for T2) is explained in the log, and the
   optimization is rejected unless the regression is outside the code it
   changed.
4. Per optimization: KEEP ⇒ delete its README entry. REJECT ⇒ `git revert` its
   commits (T2: data commit then code commit), and append to its README entry
   one sentence giving the measured improvement of its metric and the job ID.
   Commit the README change.
5. Record in the log: both metric lines as printed, the per-config values of
   each metric's keys, `lap_*:cold:ilist_s4_op_table_build` and
   `ct_*:cold:ilist_s4_op_table_build` base and new, and the `drv_call_wall`
   list from Do 3.
**Exit criterion:** the `compare` command of Do 2 ran against a complete baseline
  and a `status=0` suite and its two verdict lines are in the log; for each KEEP
  the README entry is gone and `git log` still holds its commits; for each
  REJECT `git diff 5c0363b -- <that task's Fill in files>` is empty and its
  README entry ends with the measured sentence and job ID; the `drv_call_wall`
  check of Do 3 is in the log with every regression of 5 % or more explained.

## Known risks

**R1 — the term table is slower than the recompute.** A table read with a
runtime index can be materialized in GPU private memory per call, or defeat the
unrolling that let the recompute's integer arithmetic overlap the loads.
**Presents as:** T1's tests pass and `rep_*:solve:m2l_kernel` improves by less
than 5 % or regresses. A regression with every replay config moving
together points at the fallback (the only `m2l_kernel` code T1 changes); one
config moving alone is noise (R5). **Do:** accept the verdict; the rule reverts
it. Do not switch to a View-in-aux design without a design change.

**R2 — amdclang rejects the `constexpr` table in device code.** A
`constexpr` local of class type is the form chosen because a `static constexpr`
member referenced from a device function can fail with "reference to `__host__`
variable". **Presents as:** a HIP compile error naming `make_ladder_table` or
`LadderTable`. **Do:** if the local form also fails, stop T1 and record the
error; the alternative (`__constant__`-qualified storage) is backend-specific and
needs a design decision.

**R3 — the harmonic recurrence disagrees with `Ynm` beyond the last bits.** A
wrong sign at odd $m$, a missing normalization at $m = n$, or $s$ taken from
$\sqrt{1 - x^2}$ near the poles. **Presents as:** `LaplaceKernel` tests or
`LaplaceSolve.crossRankAgreement`/`matchesDirectSum` failing. `bitForBitArtifacts`
failing alone is expected before regeneration and is not this risk. **Do:**
`testYnmTableVsReference` localizes it to $(n, m, \theta)$; fix the recurrence,
never the tolerances of the solve tests.

**R4 — reference data regenerated from code that later changes.** Any change to
T2's code after Do 7 invalidates the records. **Presents as:**
`bitForBitArtifacts` failing at np 1–2 on SERIAL only, with `crossRankAgreement`
passing. **Do:** regenerate again and record why; the provenance paragraph must
name the commit the data came from.

**R5 — the metric sees noise, not the change.** `rep_*` `m2l_kernel` holds the
fused kernel too, and multi-rank configs vary. **Presents as:** a verdict within
a few points of 5 %. Both metrics are kernel-only, so the suite's second-run
rule for comm-dominated metrics does not apply; but where a verdict is within
2 points of the threshold, record per-config values so a reader can see whether
one config carries it.

**R6 — merge conflicts with siblings.** `opt-solve-modes` rewrites
`l2p_evaluate`, `opt-m2l-kernel` the fallback launch and `m2l_core`. **Presents
as:** conflicts when the branches are merged, not as test failures here. **Do:**
nothing in this design; keep T1's and T2's diffs confined to their files so the
conflicts stay small and local.
