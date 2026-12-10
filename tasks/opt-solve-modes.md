# Solve modes: a gradient-only solve and a particle-extent MAC

**Status:** NOT STARTED

## Problem

Two opt-in solve options that cut the work a solve does, each measured
against the fixed optimization baseline of
[scripts/tuolumne/opt_profile/README.md](../scripts/tuolumne/opt_profile/README.md)
and kept only if it pays.

1. **Which outputs a solve produces.** `Solver::solve(particles, bool
   compute_gradient)` (`src/Canopy_Solver.hpp:435-475`) always resizes and
   zeroes `_potential`, and P2P accumulates `phi[c] += qj * inv_r` in every
   pair loop whether or not anyone reads it (`src/Canopy_P2P.hpp:891`, `:999`,
   `:1033`; the level-3 rerun at `:1166`, `:1205`). `DownwardSweep::run_l2p`
   adds the basis's potential into `potential_out` unconditionally
   (`src/Canopy_DownwardSweep.hpp:3623-3625`). Every driver that measures
   performance needs only the gradient: `scaling_breakdown` integrates on
   `solver.gradient()` (`examples/05_scaling_breakdown/scaling_breakdown.cpp:436-446`)
   and `maintain_replay` gathers only `solver.gradient()`
   (`examples/06_maintain_replay/maintain_replay.cpp:305-318`), yet both call
   `solve(particles, true)` (`:416`, `:672`), which is the only way to get a
   gradient today and computes both. The end state: `solve` takes a
   `SolveOutput` enum (`Potential`, `Gradient`, `Both`), and each phase skips
   the output nobody asked for. This is `tasks/canopy0.md` C8.
2. **Which radius the MAC uses.** `CommunicationPlan::mac_satisfied`
   (`src/Canopy_CommunicationPlan.hpp:411-457`) accepts a pair iff
   $R\theta > \sqrt{3}(h_A + h_B)$, the cubes' circumradii. On a sheet the
   particles of a cell occupy far less than its cube, so pairs that the true
   extent $\max_j |y_j - c|$ would accept go to P2P or are refined. The end
   state: `FmmConfig::mac_radius = MacRadius::ParticleExtent` builds the plan
   with a per-cell bound on the particle extent, keeps the plan valid under
   reuse, and is measured for accuracy as well as speed. This is
   `tasks/canopy0.md` F4 and C5 step 5.

Both are off by default; the default solve does exactly the arithmetic it does
now.

**Out of scope.** Skipping the potential sums *inside* the bases'
`l2p_evaluate` (see Deliberate deviations); a per-particle exact radius for
internal cells (the internal-cell radius is a bound from the children);
editing `tasks/canopy0.md`; fixing the `tests/tstP2P.hpp` build (README Known
Issues, "The `P2P` `unit` test target does not compile").

## Approach

### Outputs (T1, T2)

`enum class SolveOutput { Potential, Gradient, Both };` in a new header
`src/Canopy_SolveOutput.hpp`, with two `constexpr` helpers
`wants_potential(SolveOutput)` and `wants_gradient(SolveOutput)`. A new header,
because the enum is shared by `P2P`, `DownwardSweep` and `Solver`, and the one
header they all include (`Canopy_CommunicationPlan.hpp`) is about the plan.

The `bool compute_gradient` parameter is **replaced** (same position, no
overload kept) in:

| Signature | Declared | Callers |
|---|---|---|
| `Solver::solve<PositionIdx, ChargeIdx>(AoSoA&, SolveOutput)` | `src/Canopy_Solver.hpp:439` | `tests/tstCartesianTaylorSolve.hpp:615`, `:785`; `tests/tstMultiSolve.hpp:526`, `:879`, `:1287`, `:1288`, `:1444`, `:1930`, `:2191`, `:2471`, `:2473`, `:2475`; `tests/tstLaplaceSolve.hpp:947`, `:2448`; `tests/tstRebalanceDiag.hpp:245` (not registered with ctest, updated anyway); `examples/02_full_fmm/example_full_fmm.cpp:201,255`; `examples/03_gravity_solve/gravity_solve.cpp:176,270`; `examples/04_nan_replay/nan_replay.cpp:15,258`; `examples/05_scaling_breakdown/scaling_breakdown.cpp:416`; `examples/06_maintain_replay/maintain_replay.cpp:672`; `README.md:116-121`, `:219` |
| `DownwardSweep::execute(multipoles, positions, potential_out, gradient_out, SolveOutput, comm_plan)` | `src/Canopy_DownwardSweep.hpp:286-292`, impl `:3647-3730` | `src/Canopy_Solver.hpp:465`; `tests/tstDownwardSweep.hpp:181`, `:273`, `:374`, `:386`, `:515`, `:684`, `:1036`, `:1262`, `:1272`, `:1299`, `:1321`, `:1387`, `:2056`; `tests/tstFarFieldContract.hpp:357`, `:1036`; `tests/tstSingleSolve.hpp:184` |
| `DownwardSweep::run_l2p(positions, potential_out, gradient_out, SolveOutput)` (private) | `:1486-1489`, impl `:3575-3628` | `:3725` |
| `P2P::execute(positions, charges, potential_out, gradient_out, SolveOutput)` | `src/Canopy_P2P.hpp:150-153`, impl `:788-1060` | `src/Canopy_Solver.hpp:470`; `tests/tstP2P.hpp:136`, `:211`, `:283`, `:291`, `:366`, `:470`, `:585`, `:736`; `tests/tstSingleSolve.hpp:189` |
| `testFullSolve(SolveOutput, ...)` (test helper) | `tests/tstSingleSolve.hpp:80` | its `TEST` bodies in the same file |

Behavior per phase:

- **`Solver::solve`**: a requested output is sized to `_num_local` and zeroed;
  an unrequested one becomes a zero-extent view, as `_gradient` already does
  (`src/Canopy_Solver.hpp:449-458`). So `potential()` is zero-extent after a
  `Gradient` solve and `gradient()` after a `Potential` solve.
- **P2P**: the pair loops of the intra kernel (`:837-915`), the inter kernel
  (`:944-1058`) and the level-3 rerun (`:1109-1225`) take the two choices as
  **compile-time** booleans. `execute` switches on the enum once and calls a
  private member template `run_kernels<bool WantPot, bool WantGrad>(...)`
  holding the three launches; inside, `if constexpr` removes the `phi`
  accumulators and stores. A runtime branch in the innermost loop is what
  costs today, so the dispatch is the optimization. The arithmetic of each
  kept term is unchanged, so a `Both` solve is bit-identical to the current
  `true` solve on SERIAL.
- **`DownwardSweep::run_l2p`**: calls `l2p_evaluate(..., wants_gradient(outputs))`
  as now and skips `potential_out(p, c) += phi[c]` when the potential is not
  requested (the view is zero-extent then; writing it would be out of bounds).
- **Preconditions (loud).** `DownwardSweep::execute` and `P2P::execute` throw
  `std::invalid_argument` naming the view when a requested output's extent 0
  is smaller than the local particle count. The check is host-side and costs
  nothing.

### Particle-extent MAC (T3, T4)

New in `src/Canopy_CommunicationPlan.hpp`, beside `EmptyLeafPairs` (`:147`):

```cpp
enum class MacRadius
{
    CellCircumradius, // sqrt(3) * half_width: the current predicate
    ParticleExtent    // a replicated per-cell bound on max_j |y_j - center|
};
```

New `FmmConfig` fields (`src/Canopy_Solver.hpp:73-200`):
`MacRadius mac_radius = MacRadius::CellCircumradius;` and
`double mac_radius_slack = 0.25;` (dimensionless, a fraction of each cell's
half-width added to its measured extent when a plan is built; `>= 0`, else the
`Solver` constructor throws `std::invalid_argument`). T3 adds it at 0.25; T4
replaces 0.25 with the value its slack sweep selects.

**The radius.** `TreeBuilder::source_radii(positions, num_local_particles,
slack)` (new, collective, `const`) returns `std::vector<double>` indexed like
`cells()`, in length units, identical on every rank:

- an occupied leaf: $\min(\sqrt{3}h,\ r + s\,h)$, with $r$ the largest distance
  from the leaf centre to any particle in it over all ranks and $s$ = `slack`;
- an empty cell (`global_count == 0`): $\sqrt{3}h$, so a particle that later
  moves into an empty leaf of a kept tree never invalidates the plan;
- an internal cell: $\min\big(\sqrt{3}h,\ \max_{k}(|c_k - c| + r_k)\big)$ over
  its existing children $k$, a valid bound because every particle of the
  cell is in a child.

The leaf pass runs on the device: the root-to-leaf descent of `rebin`
(`src/Canopy_TreeBuilder.hpp:1186-1230`) over the device cell mirrors that
`build()` leaves valid (`:286-299`, `:1118`), then `Kokkos::atomic_max` of the
distance into a per-cell `View<double*>` allocated once and kept as a member.
The descent is factored into one `KOKKOS_INLINE_FUNCTION` that `rebin` and
`source_radii` both call. Then one `MPI_Allreduce(MPI_MAX)` over the cells, and
the internal-cell pass on the host in reverse cell order (cells are in
ascending key order, so children follow parents, as `rebin` relies on at
`:1253-1261`). Without valid mirrors it throws `std::logic_error`, as `rebin`
does (`:1170-1174`). The radius is computed in `TreeBuilder`, not the upward
sweep: the plan is built before `UpwardSweep::setup` in every path
(`src/Canopy_Solver.hpp:997-1012`, `:1047-1061`), and every rank must hold the
same value for every cell, which the cell list's `MPI_Allreduce` machinery
already gives.

**The plan.** `CommunicationPlan` gains `set_mac_radius(MacRadius)`,
`set_cell_radii(std::vector<double>)` (the radii for the next `build()`, indexed
like its `cells`), and `cell_radii()` (the radii of the last build). Under
`ParticleExtent`, `build()` throws `std::logic_error` when the radii's size is
not `cells.size()` or when the indexed build is off. `mac_satisfied` takes the
radius sum as a third argument:
`mac_satisfied(const CellInfo& a, const CellInfo& b, double r_sum)`; the tie
margin and the near-softening floor are unchanged. The legacy traversal
(`:821`) passes `SQRT3 * (a.half_width + b.half_width)`; the indexed traversal
(`:1433`) passes that same expression under `CellCircumradius` (so the default
plan is bit-identical) and `_cell_radii[t] + _cell_radii[s]` under
`ParticleExtent`. The predicate stays symmetric in the pair because the radii
are replicated.

**The near-softening floor.** The floor rejects any pair with
$R \le k\,\varepsilon$ (`:449-456`), on the centre distance alone, and is not
changed. Under either radius an accepted pair has every source–target particle
separation at least $R - (r_A + r_B) > R(1-\theta) > (1-\theta)k\varepsilon$,
because $r_A + r_B$ bounds the true extents in both modes. So the floor's
guarantee carries over unchanged. Whether the error it leaves is the same is a
measurement (T3's `LaplaceKernel` arm).

**Keeping the plan valid.** A plan built from particle positions is valid for
later positions only while every cell's particles stay inside the radius the
plan was built with. Every path that reuses a plan checks this, with the
current radii at `slack = 0`:

| Path | Where | On violation |
|---|---|---|
| `auto_maintain`, `ExactTopology`, Migrate branch | after `outside` (`src/Canopy_Solver.hpp:694-697`) | Rebalance, reason `SourceRadiusGrew` |
| `auto_maintain`, `AdmissibleTopology` | a new `else if` after the `OutsideLiveSet` test (`:875-877`) | Rebalance, reason `SourceRadiusGrew` |
| `migrate()` | after `outside` (`:513-516`) | `_finish_topology_change`, reason `SourceRadiusGrew` |

The count is `cells where current > plan`, from replicated values, so every
rank takes the same branch. Under `CellCircumradius` no radius is computed and
no check runs. Every plan build (`_full_setup`, `_finish_topology_change`)
calls `source_radii(..., mac_radius_slack)` and `set_cell_radii` first, under
`ParticleExtent` only. `MaintenanceReport::Reason` gains `SourceRadiusGrew`.
Slack trades plan rebuilds against a looser MAC: at a small slack, particles
that drift past the radius the plan was built with force a Rebalance
(`SourceRadiusGrew`); at a large one, each radius approaches $\sqrt{3}h$ and
few extra pairs are accepted. T4 sweeps $s \in \{0, 0.25, 0.5\}$ on the replay
and makes the fastest value that passes the accuracy gate the default, in
`FmmConfig` and in `maintain_replay`, before T5j measures the mode.

One new level-1 timer, `TIMER_MAC_RADII = "mac_radii"` in
`src/Canopy_Profiling.hpp`, wraps every `source_radii` call, so its cost shows
in the `setup` and `maintain` states.

### Measurement

The suite and its acceptance rule are those of
[scripts/tuolumne/opt_profile/README.md](../scripts/tuolumne/opt_profile/README.md).
The baseline is `/p/lustre5/stewartj/Canopy/opt_baseline/runs` (commit
`5c0363b`). Both drivers gain flags (T2, T4), default off, so a run with no
extra arguments does the baseline's work:

| Driver | Outputs flag | MAC flags |
|---|---|---|
| `scaling_breakdown[_ct]` | `-o gradient\|both` (default `both`; `potential` is refused because the driver integrates on the gradient) | `-m cell\|particle` (default `cell`) |
| `maintain_replay` | `--outputs potential\|gradient\|both` (default `both`; `--gradient-out-level` with `potential` is refused) | `--mac-radius cell\|particle` (default `cell`), `--mac-radius-slack X` (default `FmmConfig`'s) |

The like-for-like question is "what does a gradient-only caller pay". Today
such a caller can only ask for `Both`, which is what the baseline ran; the
gradient run asks for `Gradient`. The particle-extent run keeps outputs at
`Both`, so its difference from the baseline is the MAC alone.

Three suite runs from one staged build (T5j): default mode (the
`drv_call_wall` no-regression check for both optimizations), gradient mode
(`"-o gradient" "--outputs gradient"`), and particle-extent mode
(`"-m particle" "--mac-radius particle"`).

| Optimization | Target metric | Why this key |
|---|---|---|
| Gradient-only (T1, T2) | `rep_*:solve:p2p_total` | P2P holds every per-pair potential accumulation; on the replay it is 0.37 s of a 0.86 s np 1 solve (`build-tuolumne/maintain_replay/replay_t6_L1_dense_np01.*.log`), with three components per pair. `l2p` is 0.4 ms there and the potential zeroing is untimed. |
| Particle-extent MAC (T3, T4) | `rep_*:solve:drv_call_wall` | The mode moves work between P2P, M2L and the interaction-list build, so only the whole fenced solve answers it. The replay is the anisotropic (sheet) case the mode exists for; the scaling configs are uniform volumes. |

The particle-extent MAC is also gated on accuracy (T4), before any speed run.

### Overlapping siblings

Implemented in its own clone (`../Canopy-opt-solve-modes`, branch
`opt/solve-modes`) while six other designs proceed. Expect merge conflicts in:
`opt-exact-maintain` (`src/Canopy_CommunicationPlan.hpp` build rework; this
design touches only `mac_satisfied`, its two call sites, the radii setters and
a `build()` precondition), `opt-admissible-maintain` (P2P kernels and empty
cells; this design templates the P2P pair loops), `opt-basis-math`
(`l2p_evaluate`, which this design leaves alone), `opt-ilist-build` and
`opt-m2l-kernel` (`src/Canopy_DownwardSweep.hpp`; this design touches only
`execute`'s signature and `run_l2p`), and `opt-sweep-comm`. `README.md` is
edited only in the two Future Optimizations entries, the `FmmConfig` and
`MaintenanceReport` tables, the solve examples and the two driver usage blocks.

### Conventions

| Convention | Why | Check |
|---|---|---|
| The bool is replaced, not overloaded: no `solve`, `DownwardSweep::execute`, `P2P::execute` or `run_l2p` takes a `bool` output selector | One API; a bool overload would keep a second spelling of the same call | `grep -rn "compute_gradient" src examples tests README.md` finds only the bases' `l2p_evaluate` parameter and its test callers (`tests/tstCartesianTaylor.hpp`, `tests/tstLaplaceKernel.hpp`, `tests/CanopyTest_MonopoleBasis.hpp`) |
| Enums are `enum class` with PascalCase enumerators, defined at namespace scope beside their nearest relative (`SolveOutput` in `Canopy_SolveOutput.hpp`, `MacRadius` beside `EmptyLeafPairs`) | Matches `MaintainPolicy`, `EmptyLeafPairs`, `TopologyChange` | by reading |
| New `FmmConfig` fields have default initializers and a comment stating units and range; the `Solver` constructor validates them with `std::invalid_argument` naming the field | Matches `max_leaf_occupancy_factor` (`src/Canopy_Solver.hpp:357-362`) | by reading; `MultiSolve.Refuse*` tests |
| The default (`Both`, `CellCircumradius`) does bit-identical arithmetic on SERIAL | The default is the baseline; any change there is an unmeasured behavior change | `LaplaceSolve.bitForBitArtifacts` passes unchanged at SERIAL np 1-2 |
| Output choice reaches P2P kernels as template booleans, never as a captured runtime bool in the pair loop | The runtime branch is the cost being removed | `grep -n "compute_gradient\|outputs" src/Canopy_P2P.hpp` shows no use inside a `KOKKOS_LAMBDA` |
| Kernels capture by value; `run_kernels` and `source_radii` copy members into locals before `KOKKOS_LAMBDA`; no implicit `this` | `this` is a host pointer on HIP | by reading; no `KOKKOS_CLASS_LAMBDA` added |
| No allocation per solve or per maintenance call: `source_radii`'s per-cell device view is a member, reallocated only when the cell count changes; the P2P path adds no View | Hot paths | by reading; `grep -n "View<.*>(\s*\"" ` in the diff of `source_radii` / `run_kernels` |
| Host reads device data only after a fence or a `deep_copy` (the radii D2H precedes the `MPI_Allreduce`) | APU unified memory makes a missing fence silently stale | by reading |
| Library code uses the class's communicator (`_comm`), never `MPI_COMM_WORLD` | Library convention | `grep -n MPI_COMM_WORLD` in the diff of `src/` is empty |
| Every collective is reached by every rank: `source_radii` and the reuse check sit only in branches decided by replicated values | A rank-dependent branch deadlocks | by reading the three reuse paths |
| Loud failure: an unrequested output is a zero-extent view, never stale data; a requested output too small throws; missing radii or mirrors throw `std::logic_error` | Defined-but-wrong results are the dangerous kind | the T1 and T3 tests |
| Comments state units and conventions on declarations (radii in length units, slack a fraction of half-width, `+grad(phi)` unchanged) and describe the code as it is | `CLAUDE.md` | by reading; `grep -nE "used to\|previously\|no longer\|now "` in the diff is empty |
| Tests: new cases go in the existing stems (`MultiSolve`, `CartesianTaylorSolve`, `CommunicationPlan`, `TreeBuilder`); run on SERIAL np 1-6 and HIP np 1-4 with anchored regexes | `tests/CMakeLists.txt` registration; `CLAUDE.md` | the ctest commands in the exit criteria |
| Build only named targets; never a bare `make -j` | `CLAUDE.md` | the task logs' `make` lines |
| Each optimization lands in its own commits (T1-T2 outputs, T3-T4 MAC), with a checkpoint commit per task | The acceptance rule reverts a rejected optimization with `git revert` | `git log --oneline` per task, recorded on the log's `**Commits:**` line |
| `README.md` describes the API and driver flags in the same commit that changes them | `CLAUDE.md` | by reading the commit |

### Deliberate deviations

- **The bases' `l2p_evaluate` still computes the potential in a `Gradient`
  solve.** Its signature (`src/Canopy_LaplaceKernel.hpp:1346-1348`,
  `src/Canopy_CartesianTaylorBasis.hpp:1490-1492`,
  `tests/CanopyTest_MonopoleBasis.hpp:886-888`) is part of the far-field
  contract and is being reworked by `opt-basis-math`, and `l2p` is 0.07 ms of a
  98 ms warm `ct_np01` solve and 0.45 ms of the replay's 856 ms. Only the
  accumulation into `potential_out` is skipped. Both bases already compute the
  gradient analytically, not from potential values
  (`src/Canopy_LaplaceKernel.hpp:1396-1451`,
  `src/Canopy_CartesianTaylorBasis.hpp:1508-1544`), so a basis-level skip needs
  no other change when it is wanted.
- **The internal-cell radius is a bound from the children, not the exact
  particle extent.** An exact value needs every particle to update every
  ancestor, an `atomic_max` on the root from every particle; the child bound
  is one host pass over the cells.
- **`ParticleExtent` requires `indexed_comm_plan`.** Only the indexed traversal
  knows cell indices; the legacy hash traversal stays geometric. The `Solver`
  constructor throws `std::invalid_argument` for `ParticleExtent` with
  `indexed_comm_plan = false`.

## Current state

- `SolveOutput`, `MacRadius`, `source_radii`, `set_cell_radii`, the
  `SourceRadiusGrew` reason, `mac_radii` and every driver flag above do not
  exist.
- `Solver::solve`, `DownwardSweep::execute` and `P2P::execute` take
  `bool compute_gradient`; P2P branches on it at run time inside each pair
  loop.
- `mac_satisfied` computes `SQRT3 * (a.half_width + b.half_width)` itself
  (`src/Canopy_CommunicationPlan.hpp:434-435`); its only callers are
  `:821` (legacy) and `:1433` (indexed).
- `tests/tstP2P.hpp` does not compile (README Known Issues), so its call sites
  are updated in T1 but not built; P2P's `Potential` and `Gradient` paths are
  covered through `Solver` by T1's `MultiSolve` test and through
  `tests/tstSingleSolve.hpp`.
- `SingleSolve` fails two cases at exactly np 4 and can deadlock later tests in
  the same `ctest` run (README Known Issues); the exit criteria run it alone and
  skip np 4.
- `scripts/tuolumne/opt_profile/` exists in the main checkout
  (`/g/g20/stewartj/research-bridges/canopy-dev/Canopy`), uncommitted; the
  clone may not have it. T5j and T5 call it by that absolute path.
- The baseline at `/p/lustre5/stewartj/Canopy/opt_baseline/runs` may still be
  in production; T5 checks that it holds twelve finished logs before comparing.

## Progress log

Session record: [opt-solve-modes-progress-log.md](opt-solve-modes-progress-log.md).
Consult it before implementing a task, changing a signature, or reopening a
question this document treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

All work is in the clone `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-solve-modes`
on branch `opt/solve-modes`. Build in its `build-tuolumne/`: if absent,
`mkdir build-tuolumne && cd build-tuolumne && ../run_cmake_tuolumne.sh` after
activating the spack environment of `systems/tuolumne/claude.md` §1. Test job
scripts go in `scripts/tuolumne/opt_solve_modes/`, modelled on
`scripts/tuolumne/run_ctest_cheap_t5b_hip.flux` (1 node, `--time-limit=20m`,
`-q pdebug`, `--bank=unm`, provenance block, the HIP environment exports only in
the HIP script, `CANOPY_SRC` pointing at the clone). Each ctest batch is
expected to take under 15 minutes (the `DownwardSweep|MultiSolve|CartesianTaylorSolve`
SERIAL np 1-6 sweep took 428 s, `build-tuolumne/canopy-ctest-cheap-t3-serial.f3pkyTarG96w.log`),
so it is waited on within the task.

### T1 — `SolveOutput` replaces the bool in the solve path — **NOT STARTED**

**Depends on:** none.

**Fill in:** new `src/Canopy_SolveOutput.hpp` (and its entry in
`src/CMakeLists.txt` `HEADERS_PUBLIC`); `src/Canopy_Solver.hpp` (`solve`);
`src/Canopy_DownwardSweep.hpp` (`execute`, `run_l2p`, the header comment at
`:100-106`); `src/Canopy_P2P.hpp` (`execute`, new private `run_kernels`); every
caller in the table under Approach; `README.md` (`:113-123` "2. Solve", the
minimal example at `:219`); a new test `SolveFusedM2L.outputsSelectSubset` in
`tests/tstMultiSolve.hpp`.

**Removes:** the `bool compute_gradient` parameter of `Solver::solve`,
`DownwardSweep::execute`, `DownwardSweep::run_l2p`, `P2P::execute` and
`testFullSolve`; the `compute_gradient` locals in
`examples/02_full_fmm/example_full_fmm.cpp:201` and
`examples/03_gravity_solve/gravity_solve.cpp:176`; the `/*compute_gradient=*/`
comments at the call sites; the commented-out `compute_gradient` lines in
`examples/02_full_fmm/example_full_fmm.cpp:262-349` are rewritten to the enum.

**Reference:** Approach, "Outputs"; `src/Canopy_Solver.hpp:449-458` (the
zero-extent pattern to copy); `tests/tstMultiSolve.hpp:2407-2527` (the
idempotence test whose snapshot, drift and `IDEM_TOL` the new test reuses).

**Do:**
1. Add the header and the enum; thread it through `Solver::solve`,
   `DownwardSweep::execute`/`run_l2p`, `P2P::execute`. Add the two
   `std::invalid_argument` preconditions.
2. In P2P, move the three kernel launches into
   `template <bool WantPot, bool WantGrad, class PositionSlice, class ChargeSlice> void run_kernels(...)`
   and switch on the enum in `execute`. Keep the timer scopes where they are.
3. Update every caller in the table. Tests and examples that read only the
   gradient keep `Both` (they are not measured; changing their outputs is not
   this task); `example_full_fmm` and `gravity_solve` use `Both`; README's
   minimal example uses `Potential` (it reads only `potential()`).
4. Add `SolveFusedM2L.outputsSelectSubset`: the `multipleSolvesIdempotent`
   setup; solve with `Both` and snapshot; solve with `Gradient`, assert
   `solver.potential().extent(0) == 0` and the gradient drift against `Both`
   below `IDEM_TOL`; solve with `Potential`, assert
   `solver.gradient().extent(0) == 0` and the potential drift below `IDEM_TOL`;
   then `Both` again and assert both extents equal `num_local_particles()`.
   Print one `[outputs-subset]` line per rank count with both drifts.
5. Build the named targets only:
   `Canopy_Test_{DownwardSweep,FarFieldContract,LaplaceSolve,CartesianTaylorSolve,MultiSolve,SingleSolve}_MPI_{SERIAL,HIP}`
   and `example_fmm gravity_solve nan_replay scaling_breakdown scaling_breakdown_ct maintain_replay`.
6. Write `scripts/tuolumne/opt_solve_modes/run_ctest_t1_serial.flux` and
   `run_ctest_t1_hip.flux` and run them with `flux batch`.

**Exit criterion:** all of, from the two batch logs:
- `ctest --output-on-failure -R '^Canopy_Test_(DownwardSweep|FarFieldContract|LaplaceSolve|CartesianTaylorSolve|MultiSolve)_MPI_SERIAL_np_[1-6]$'`
  and the same stems with `_MPI_HIP_np_[1-4]$` pass (the HIP line with the
  GPU-aware MPI exports of `systems/tuolumne/claude.md` §4);
- `ctest --output-on-failure -R '^Canopy_Test_SingleSolve_MPI_SERIAL_np_[12356]$'`
  and `'^Canopy_Test_SingleSolve_MPI_HIP_np_[123]$'`, each in its own `ctest`
  invocation after the others, pass;
- `outputsSelectSubset` prints drift exactly 0 on SERIAL and below `1e-11` on
  HIP, and its extent assertions hold — and it is shown to fail for the
  intended reason: with `run_l2p`'s `wants_potential` guard removed in a
  scratch build, the `Gradient` solve aborts or the test fails on the
  zero-extent potential (record which in the log, then restore);
- `LaplaceSolve.bitForBitArtifacts` passes unchanged (the `Both` path is
  bit-identical);
- the six example targets build warning-free, and
  `grep -rn "compute_gradient" src examples tests README.md` lists only the
  `l2p_evaluate` parameter and its direct test callers.

### T2 — Outputs flag in both profiling drivers — **NOT STARTED**

**Depends on:** T1.

**Fill in:** `examples/05_scaling_breakdown/scaling_breakdown.cpp` (`getopt`
string at `:306`, `print_usage` at `:272-287`, the config line at `:354-366`,
the `solve` lambda at `:415-418`); `examples/06_maintain_replay/maintain_replay.cpp`
(`long_opts` at `:470-496`, the option switch, `print_usage` at `:384-419`,
`REPLAY_CONFIG` at `:595-622`, the `solve` lambda at `:671-673`, the header
comment); `README.md` driver usage blocks (`:361-364`, `:396-407`) and their
prose; new `scripts/tuolumne/opt_solve_modes/run_outputs_check.flux`.

**Removes:** the hard-coded `true` at both drivers' `solve` calls.

**Reference:** Approach, "Measurement"; the existing option handling of each
driver (`--empty-leaf-pairs` at `maintain_replay.cpp:529-536` is the pattern for
an enum-valued long option).

**Do:**
1. `scaling_breakdown`: `-o gradient|both` (default `both`; any other value,
   including `potential`, prints usage and exits 1). Print `outputs=<v>` on the
   `### CANOPY_SCALING config` line.
2. `maintain_replay`: `--outputs potential|gradient|both` (default `both`);
   `--gradient-out-level` together with `--outputs potential` is a usage error.
   Print `outputs=<v>` on `REPLAY_CONFIG`.
3. `run_outputs_check.flux` (1 node, np 4, `--time-limit=20m`): on
   `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense`, run
   `maintain_replay --gradient-out-level 2013 --gradient-out $C/both.f64`, then
   `maintain_replay --outputs gradient --gradient-out-level 2013 --gradient-ref $C/both.f64`,
   then the failure direction `maintain_replay --outputs potential --gradient-out-level 2013 --gradient-ref $C/both.f64`,
   with `C=/p/lustre5/stewartj/Canopy/opt_solve-modes/check_$(git rev-parse --short HEAD)`.
   Expected run time under 10 minutes (a replay at np 1 is about 13 × 1.6 s,
   `replay_t6_L1_dense_np01.*.log`).

**Exit criterion:** `make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay`
is warning-free; the check job's second launch prints
`REPLAY_FIELD level=2013 ... rel=<r>` with $r \le 10^{-10}$ (HIP round-off;
the gradient arithmetic is unchanged) and `REPLAY_DONE`; the third launch exits
1 with the usage text and no `REPLAY_CONFIG` line; `scaling_breakdown_ct -N 1000 -o potential`
run on one rank exits 1 with the usage text; and `README.md`'s two usage blocks
show the new flags.

### T3 — Particle-extent MAC in the library — **NOT STARTED**

**Depends on:** T2 (history order only, so each optimization's commits stay
contiguous for `git revert`).

**Fill in:** `src/Canopy_TreeBuilder.hpp` (`source_radii`, the factored descent
used by it and by `rebin`, a member `View<double*>` for the per-cell maxima);
`src/Canopy_CommunicationPlan.hpp` (`MacRadius`, `set_mac_radius`,
`set_cell_radii`, `cell_radii`, the `build()` preconditions, `mac_satisfied`'s
third argument and its two call sites); `src/Canopy_Solver.hpp` (`FmmConfig`
fields and comments, constructor validation and routing, radii before both
`_comm_plan.build` calls, the reuse check in the three paths of the table under
Approach, `Reason::SourceRadiusGrew`); `src/Canopy_Profiling.hpp`
(`TIMER_MAC_RADII`); `README.md` (the `FmmConfig` table at `:44-70` gains
`mac_radius` and `mac_radius_slack`; the `reason` row at `:188` gains
`SourceRadiusGrew`); tests below.

**Removes:** `mac_satisfied`'s internal `r_sum` computation (moved to its
callers); the duplicated root-to-leaf descent (one helper serves `rebin` and
`source_radii`).

**Reference:** Approach, "Particle-extent MAC"; `src/Canopy_TreeBuilder.hpp:1164-1263`
(`rebin`: mirrors, descent, per-cell `MPI_Allreduce`, reverse pass);
`src/Canopy_Solver.hpp:590-760`, `:855-930`, `:476-540` (the three reuse
paths); `tests/tstMultiSolve.hpp:1868-2060` (`OutsideLiveSet_Rebalances`, the
pattern for a reason test that shows both directions);
`tests/tstCartesianTaylorSolve.hpp:1013-1056` (`direct_softened_sum`) and
`:419-438` (`solver_type`, `GatheredState`).

**Do:**
1. `TreeBuilder::source_radii` and the shared descent. `rebin`'s results must be
   unchanged (`MultiSolve.AutoAdmissible*` cover it).
2. `CommunicationPlan` radii and `mac_satisfied(a, b, r_sum)`.
3. `Solver`: config, validation (`mac_radius_slack < 0`; `ParticleExtent` with
   `indexed_comm_plan = false`), radii at both plan builds, the reuse check,
   the reason, the timer.
4. Tests:
   - `TreeBuilder.sourceRadii`: particles on a jittered plane in a
     `complete_octants` tree at np 1-6; gather positions to every rank and
     assert for every cell that the returned radius (slack 0) is at least the
     true extent of its particles and at most $\sqrt{3}h$, that every empty
     cell gets $\sqrt{3}h$, that slack 0.25 adds $0.25h$ to an occupied leaf
     below the cap, and that the vector is identical on every rank.
   - `CommunicationPlan.particleExtentRadii`: on an existing test tree,
     `ParticleExtent` with every radius $\sqrt{3}h$ gives the same M2L
     interaction lists and P2P neighbour lists as `CellCircumradius`; with every
     radius $0.5\sqrt{3}h$ the total P2P neighbour-list size is strictly smaller;
     a radii vector of the wrong size makes `build()` throw `std::logic_error`.
   - `MultiSolve.SourceRadiusGrew_Rebalances`: `AdmissibleTopology`,
     `complete_octants`, `ParticleExtent`, slack 0; move one particle of an
     occupied leaf outward inside that leaf → `auto_maintain` returns Rebalance
     with reason `SourceRadiusGrew`; from the rebalanced state move it back
     toward the leaf centre → Migrate with reason `None`; the same outward move
     under `CellCircumradius` → Migrate with reason `None`. Plus
     `MultiSolve.RefuseNegativeMacRadiusSlack` and
     `MultiSolve.RefuseParticleExtentWithoutIndexedPlan`.
   - `CartesianTaylorSolve.particleExtentMacOnSheet`: 8640 particles with
     $x, y \sim U[0.5 \pm 0.1155]$ and $z = 0.5 + U[\pm 0.002]$, the file's
     charges, softening and order (`CTS_P_THETA_REF` = 3), `ncrit` 8,
     `max_depth` 6, one setup + `Both` solve per arm, gathered and compared
     with `direct_softened_sum` by the file's global-scale rule. Arms:
     (a) `CartesianTaylorBasis`, `near_softening_factor` 0, θ 0.3,
     `CellCircumradius` and `ParticleExtent`: assert `ParticleExtent`'s
     gradient error $\le$ `CTS_REFERENCE_BAR` (1e-3) and its global P2P
     neighbour-list total strictly below `CellCircumradius`'s;
     (b) the failure direction, `ParticleExtent` at θ 0.6: assert its gradient
     error exceeds 1e-3 (if the measurement does not, use the smallest θ in
     0.7, 0.8 that does and log why);
     (c) `LaplaceKernel`, P 6, `near_softening_factor` 4 (the floor engaged),
     θ 0.5, both radii: assert `ParticleExtent`'s gradient error
     $\le 1.5\times$ `CellCircumradius`'s. Print one `[mac-radius]` line per
     arm with both errors and both pair totals. Factor the gather of
     `with_cartesian_taylor_solve` into a helper if the test needs it, without
     changing that function's output.
5. Build `Canopy_Test_{TreeBuilder,CommunicationPlan,MultiSolve,CartesianTaylorSolve,LaplaceSolve}_MPI_{SERIAL,HIP}`;
   write and run `scripts/tuolumne/opt_solve_modes/run_ctest_t3_{serial,hip}.flux`.

**Exit criterion:**
`ctest --output-on-failure -R '^Canopy_Test_(TreeBuilder|CommunicationPlan|MultiSolve|CartesianTaylorSolve|LaplaceSolve)_MPI_SERIAL_np_[1-6]$'`
and the same stems with `_MPI_HIP_np_[1-4]$` pass, which covers both directions
of each new test above (the `SourceRadiusGrew` Rebalance and the Migrate when
the radius shrinks or the mode is off; the sheet error under the bar and above
it at the doubled θ); `LaplaceSolve.bitForBitArtifacts` passes unchanged (the
default plan is bit-identical); and the log records every `[mac-radius]` line.

### T4 — MAC flags in both drivers, and the replay accuracy gate — **NOT STARTED**

**Depends on:** T3.

**Fill in:** `examples/05_scaling_breakdown/scaling_breakdown.cpp` (`-m`, the
config line prints `mac_radius=`); `examples/06_maintain_replay/maintain_replay.cpp`
(`--mac-radius`, `--mac-radius-slack`, `REPLAY_CONFIG` prints both,
`reason_name` at `:130-142` gains `SourceRadiusGrew`); `README.md` usage blocks;
new `scripts/tuolumne/opt_solve_modes/run_mac_radius_accuracy.flux`; the
`mac_radius_slack` default in `FmmConfig` (`src/Canopy_Solver.hpp`) and the
`--mac-radius-slack` default of `maintain_replay`, both set to the selected
slack $s^*$ in one commit of their own.

**Removes:** nothing.

**Reference:** Approach, "Measurement"; the replay's `--gradient-out` /
`--gradient-ref` / `REPLAY_FIELD` machinery (`maintain_replay.cpp:51-59`,
README `:408-418`); `tasks/cheap-maintain-progress-log.md:1892-1898` (the
`ExactTopology` vs `AdmissibleTopology` field difference, `rel` 6.0e-3, the
scale of tree-to-tree differences at θ 0.3).

**Do:**
1. Add the flags; invalid values print usage and exit 1.
2. `run_mac_radius_accuracy.flux`: 1 node, np 4, `--time-limit=30m`, on
   `dense/`, all at `--gradient-out-level 2013`, outputs into
   `C=/p/lustre5/stewartj/Canopy/opt_solve-modes/accuracy_<sha>`:
   1. reference: `--mac-theta 0.15 --gradient-out $C/ref.f64`
      ($0.15^4 = 5\times10^{-4}$, ten times below the θ 0.3 truncation scale);
   2. `cell`: defaults, `--gradient-ref $C/ref.f64` → $e_{cell}$;
   3. `particle_s`, once for each slack $s \in \{0, 0.25, 0.5\}$:
      `--mac-radius particle --mac-radius-slack <s> --gradient-ref $C/ref.f64`
      → $e_{part}(s)$;
   4. `cell_adm`: as 2 with
      `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied`
      (the plan-reuse path, 12 Migrates before level 2013) → $e_{cell,adm}$;
   5. `particle_adm_s`, once for each $s$: as 3 with the admissible flags of 4
      → $e_{part,adm}(s)$;
   6. failure direction: `--mac-radius particle --mac-radius-slack 0.25 --mac-theta 0.6 --gradient-ref $C/ref.f64`.
   Eleven launches. Expected run time 15-25 minutes: launch 1 has about
   $8\times$ the pairs of a θ 0.3 replay, and each θ 0.3 replay at np 4 takes
   about 20-30 s (`rep_*_np04` in the baseline job `f3pyUehLtCaK`). Above 20
   minutes it is still waited on, and the log says so.
3. Record every `REPLAY_FIELD`; per launch, the `REPLAY` lines' `m2l_pairs`,
   `p2p_pairs`, `m2l_fallback` and `reason` at each level; per slack, how many
   levels rebalanced with `SourceRadiusGrew` in `particle_s` and
   `particle_adm_s`; and per slack the cost
   $T(s)$ = the sum over `particle_s` and `particle_adm_s` of the
   `REPLAY_MEDIAN` `drv_call_wall` `median_max_s` of the `solve` and
   `maintain` states (four numbers).
4. Select $s^*$: among the slacks that pass the accuracy gate (both
   $e_{part}(s) \le 8.1\times10^{-3}$ and $e_{part}(s) \le 2\,e_{cell}$, and
   both $e_{part,adm}(s) \le 8.1\times10^{-3}$ and
   $e_{part,adm}(s) \le 2\,e_{cell,adm}$), the one with the smallest $T(s)$;
   when two are within 2 % of each other, the smaller slack. Set the two
   defaults to $s^*$ and commit that alone, as `[T4] mac_radius_slack default
   <s*> (sweep)`. If $s^*$ is 0.5, the largest value swept, record that a
   larger slack might be faster; testing one is a follow-up, not part of
   this task.

**Exit criterion:** the three drivers build warning-free; every launch prints
`REPLAY_DONE`; launch 6's `rel` exceeds $8.1\times10^{-3}$ (the gate can
fail); at least one slack passes the accuracy gate of step 4
($8.1\times10^{-3} = 0.3^{p+1}$, $p = 3$); the log's `## T4` holds the table
of $e_{part}(s)$, $e_{part,adm}(s)$, the `SourceRadiusGrew` counts and $T(s)$
for all three slacks, and names $s^*$; `git show` of the `[T4] ...
(sweep)` commit sets both defaults to $s^*$; and `README.md`'s usage blocks show
the new flags with $s^*$ as the slack default. If no slack passes the accuracy
gate, the task is not met: record the numbers in the log and stop, because a
mode that loses accuracy is not a speed question.

### T5j — Build, stage and submit the three suite runs — **NOT STARTED**

**Depends on:** T2, T4.

**Fill in:** nothing in the tree; the log's `## T5j` section.

**Submits:** `/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile/run_opt_profile.flux`,
three jobs, each 4 nodes × 60 min, `-q pdebug`, `--bank=unm` (the script's own
directives). Expected run time 35-45 minutes each, from the suite README. Staged
directory `/p/lustre5/stewartj/Canopy/opt_solve-modes/stage_<sha>` (one, read by
all three). Outputs `/p/lustre5/stewartj/Canopy/opt_solve-modes/runs_<sha>_default`,
`runs_<sha>_gradient`, `runs_<sha>_particle`; job logs in
`/p/lustre5/stewartj/Canopy/opt_logs/`.

**Removes:** nothing.

**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Running it on a
branch" (in the main checkout).

**Do:** from the clone, with the spack environment active and
`O=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/scripts/tuolumne/opt_profile`
(or the clone's copy if it has one):

```bash
cd build-tuolumne && make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay && cd ..
D=/p/lustre5/stewartj/Canopy/opt_solve-modes
SHA=$(git rev-parse --short HEAD)
$O/stage_opt_profile.sh build-tuolumne $D/stage_$SHA
flux batch $O/run_opt_profile.flux $D/stage_$SHA $D/runs_${SHA}_default
flux batch $O/run_opt_profile.flux $D/stage_$SHA $D/runs_${SHA}_gradient "-o gradient" "--outputs gradient"
flux batch $O/run_opt_profile.flux $D/stage_$SHA $D/runs_${SHA}_particle "-m particle" "--mac-radius particle"
```

The working tree must be clean (`stage_opt_profile.sh` prints a `WARNING` for a
dirty `src/` or `examples/`; commit first).

**Exit criterion:** the build is warning-free; `$D/stage_$SHA/COMMIT` holds the
branch HEAD and `$D/stage_$SHA/DIRTY` is empty; flux accepted all three jobs,
whose IDs are on the log's `**Jobs:**` line with their output paths.

### T5 — Compare, accept or revert, and record — **NOT STARTED**

**Depends on:** T5j.

**Fill in:** `README.md` Future Optimizations entries "A gradient-only solve"
(`:893-900`) and "Per-cell source radius in the MAC" (`:902-913`); `git revert`
of a rejected optimization's commits; the log's `## T5` section.

**Removes:** the README entry of each kept optimization; the commits of each
rejected one (T1+T2, or T3+T4).

**Reference:** `scripts/tuolumne/opt_profile/README.md`, "Comparing" and "The
acceptance rule".

**Do:**
1. Check `/p/lustre5/stewartj/Canopy/opt_baseline/runs` holds twelve
   `<config>.log` with their done markers, and each of the three runs ends
   `### suite status=0` in its job log (a `FAILED` launch is resubmitted, as a
   submit, before judging).
2. With `P=$O/opt_profile.py`, `B=/p/lustre5/stewartj/Canopy/opt_baseline/runs`:
   ```bash
   python3 $P compare $B $D/runs_${SHA}_gradient --csv $D/compare_${SHA}_gradient.csv --metric 'rep_*:solve:p2p_total'
   python3 $P compare $B $D/runs_${SHA}_particle --csv $D/compare_${SHA}_particle.csv --metric 'rep_*:solve:drv_call_wall'
   python3 $P compare $B $D/runs_${SHA}_default  --csv $D/compare_${SHA}_default.csv
   ```
3. No-regression check: in `compare_${SHA}_default.csv` no `drv_call_wall` row
   has `improvement_pct <= -5`; for each optimization, the same holds in its own
   mode's CSV. A violating row is explained in the log, and rejects the
   optimization unless it is outside the code that optimization changed.
4. A metric within 5 points of the threshold whose communication keys
   (`p2p_ghost_comm`, `m2l_comm`, `l2l_comm`, `m2l_allreduce`, `m2m_allreduce`)
   are more than half of it needs a second run of that mode, resubmitted as a
   submit, before the verdict is final.
5. Per optimization: **KEEP** (≥ 5 % and no regression) deletes its README
   Future Optimizations entry; **REJECT** runs `git revert` on its commits,
   newest first (resolve any conflict by removing only that optimization's
   lines), and leaves its README entry with one added sentence giving the
   measured improvement and the job ID. Commit the README change.
6. Record every metric line, the regression rows, the slack $s^*$ the particle
   run used (T4), the replay's `SourceRadiusGrew` count in `rep_adm_*` of the
   particle run, and the decisions in the log. A REJECT of the particle-extent
   MAC reverts T4's `(sweep)` commit with T3's and T4's other commits.

**Exit criterion:** the log's `## T5` holds the three `compare` outputs and the
drv_call_wall check; for each optimization exactly one of: its metric is KEEP,
no regression row is unexplained, and its README entry is gone; or its metric is
REJECT (or a regression rejects it), `git log` shows the reverts of its commits,
and its README entry carries the measured sentence and job ID.

## Known risks

**R1 — The gradient-only saving is below 5 %.** On the replay each pair does
three `phi` FMAs next to nine gradient FMAs, a square root and a division, so
the saving is bounded near 20 % of the pair arithmetic and less if the kernel is
bound by loads of source positions and charges. It presents as a REJECT with a
small positive improvement. It is not a defect: the API change is still reverted
by the rule. Distinguish it from a template-dispatch mistake (the `Gradient`
instantiation still accumulating) by `p2p_inter_kernel` in the default run
versus the gradient run: equal times with an equal `Both` path point at the
dispatch.

**R2 — `SourceRadiusGrew` fires every level on `rep_adm_*`.** A deforming sheet
moves particles outward in many leaves; with a small slack the kept plan may be
rebuilt at most levels, so `maintain` gains a `comm_plan_build` (0.53 s at np 1)
that the baseline's Migrate does not pay. It presents as a `drv_call_wall`
regression in `rep_adm_*:maintain` of the particle run and a REJECT by step 3
of T5. T4's sweep counts the rebalances at each slack and its $T(s)$ includes
their cost, so $s^*$ already trades them against the looser MAC; T5 does not
change the slack. If every swept slack rebalances at most levels, T4 records
it, and a slack above 0.5 is a follow-up measured as its own run.

**R3 — More M2L pairs fall back.** Accepting closer or more unequal pairs can
create translation keys outside the range guards or beyond
`m2l_op_count_cap`, and a fallback pair costs 12-109× a table pair
(README, `tree_balance_max_level_delta`). It presents as a larger
`m2l_fallback`/`fb_range`/`fb_cap` in the particle run's `REPLAY` lines and an
`m2l_kernel` increase that cancels the P2P saving. T4 records the counts; the
two causes are told apart by `fb_range` versus `fb_cap`.

**R4 — Accuracy on the replay depends on the reference.** The θ 0.15 reference
has its own truncation error, about $5\times10^{-4}$ by the $\theta^{p+1}$
scale. If $e_{cell}$ comes out near that value the comparison cannot resolve
the two modes; that presents as $e_{cell} \approx e_{part} \approx 5\times10^{-4}$.
Rerun the reference at θ 0.1 before reading anything into it.

**R5 — HIP round-off is mistaken for an output-selection defect.** HIP solves
are not bit-reproducible (README Known Issues), so `Gradient` against `Both`
differs at the $10^{-13}$ level on HIP (the idempotence test measured
6.4e-14 to 5.4e-13, `tests/tstMultiSolve.hpp:2519-2523`). A defect in
the skip is $O(1)$; a drift between $10^{-11}$ and $10^{-6}$ means the
`Gradient` path changed arithmetic order and is a defect, not noise.

**R6 — Merge conflicts with sibling designs.** See "Overlapping siblings". A
conflict in `mac_satisfied`, the P2P pair loops or `DownwardSweep::execute`
presents at merge time, not in this design's tests. Resolve by keeping both
changes; neither design changes the other's arithmetic.
