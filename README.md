# Canopy

## Using Canopy for a Far-Field Solve

Canopy provides a parallel Fast Multipole Method (FMM) solver built on top of Kokkos and Cabana. The primary entry point is `Canopy::Solver`, defined in `src/Canopy_Solver.hpp`.

For detailed descriptions of the algorithms used in Canopy — including the
load-balancing approach, a ParMETIS graph partition of the octree's cells — see
the [Algorithm
and Design Documentation](#algorithm-and-design-documentation) section below.

### Template Parameters

```cpp
Canopy::Solver<MemorySpace, ExecutionSpace, Scalar, P_ORDER, NComps, FarField>
```

| Parameter | Description | Default |
|---|---|---|
| `MemorySpace` | Kokkos memory space (e.g. `Kokkos::HostSpace`, `Kokkos::CudaSpace`) | — |
| `ExecutionSpace` | Kokkos execution space (e.g. `Kokkos::OpenMP`, `Kokkos::Cuda`) | — |
| `Scalar` | Floating-point type for field values | `double` |
| `P_ORDER` | The far field's order knob (higher = more accurate, more expensive). $P$ for a solid-harmonic basis, $p$ for Taylor, $n$ for Chebyshev — different quantities, same slot | `8` |
| `NComps` | Number of simultaneous charge components | `1` |
| `FarField` | Far-field basis, as a template taking `<Scalar, Order, NComps>` | `LaplaceKernel` |

`FarField` selects a **basis-plus-kernel composition**, not a bare kernel: the
type named there owns both the expansion the tree carries and the potential
those coefficients represent, and supplies every far-field operator (P2M, M2M,
M2L, L2L, L2P) together with the auxiliary tables they need. The default,
`Canopy::LaplaceKernel`, is the solid-harmonic $1/r$ composition; omitting the
argument is exactly today's solver. `createSolver` takes the same parameter in
the same position.

### Constructor

The solver takes an `MPI_Comm` plus an `FmmConfig` struct that holds every
FMM-pipeline knob. The communicator stays a positional argument because it
is program context, not FMM behavior.

```cpp
Canopy::Solver<...> solver( MPI_Comm comm, const Canopy::FmmConfig& cfg );
```

`FmmConfig` is defined in `src/Canopy_Solver.hpp`:

| Field | Description | Default |
|---|---|---|
| `ncrit` | Max particles per leaf cell | — |
| `max_depth` | Maximum octree depth, at most 19 (the Morton key's limit; 20 or more throws). Each `build()` whose depth limit, rather than `ncrit`, ended a leaf prints one rank-0 `[Canopy] WARNING` line with the count of `max_depth` leaves holding more than `ncrit` particles | — |
| `xmin_tol`, `xmax_tol` | Padding fractions on the low / high `x` face of the root bounding box | `0.0` |
| `ymin_tol`, `ymax_tol` | Padding fractions on the low / high `y` face | `0.0` |
| `zmin_tol`, `zmax_tol` | Padding fractions on the low / high `z` face | `0.0` |
| `ncrit_tol` | Coarsening hysteresis of `TreeBuilder::update()`; not read by `Solver` | `0.1` |
| `replication_depth` | Depth to which ghost cells are replicated | `1` |
| `imbalance_tolerance` | Load-balance threshold | `0.05` |
| `mac_theta` | Multipole acceptance criterion | `0.5` |
| `softening` | Plummer softening length; `< 0` selects auto-softening from the inter-particle spacing | `-1.0` |
| `near_softening_factor` | Near-field softening floor: pairs closer than `factor · softening` use the softened near-field (P2P) instead of the unsoftened multipole far-field (M2L). `0` disables. | `4.0` |
| `m2l_op_table_byte_budget` | Per-rank memory budget, in bytes, for the hashed M2L operator table. Pairs beyond the cap it implies fall back to the per-pair M2L translation | `2 GB` |
| `quantize_root_half_width` | Round the root cell's half-width up to the next power of two at every tree build, keeping its centre. A rebuild whose bounding box drifts within one octave then keeps the M2L operator cache of a level-keyed basis (`CartesianTaylorBasis`) instead of rebuilding it; one whose box crosses an octave keeps every column whose width the new root's levels still have. Without the knob, a drift by a non-power-of-two factor rebuilds the whole cache. Moves the cell set for every basis: the root cell is up to 2x wider than the bounding box, which can add one level at the top of the tree. | `false` |
| `device_op_table_assembly` | Assemble each tree's M2L operator table on the device: the operator cache keeps a device copy, only newly built columns are uploaded, and the table is gathered by column index. Off copies every column into a host mirror and uploads the whole table at every interaction-list build. The table is bit-identical either way, so this selects cost only. On a host backend "on" gathers straight from the host cache. | `true` |
| `indexed_comm_plan` | Build the communication plan through per-cell index arrays (children, owner, subtree relevance) instead of a hash lookup at every step of its dual-tree traversal, and group and de-duplicate the traversal's emissions once afterwards instead of inserting each send, receive and ghost into a `std::set`. The plan is identical either way, so this selects cost only. The plan is rebuilt at every rebalance, which `auto_maintain` under `ExactTopology` chooses whenever any cell key changed. | `true` |
| `dense_key_classify` | De-duplicate the interaction list's canonical M2L keys (stage 3 of `build_interaction_list_device`) through one dense table with a slot per key the range guards admit, claimed by each pair in first-occurrence order, instead of a `std::unordered_map` per host thread merged afterwards. The table lives in the sweep's memory space and the classify runs in its execution space; on a host backend that is the sweep's host execution space. Both admit keys in the same order, so the operator columns, every pair's `op_idx` and the fallback pairs are identical either way; this selects cost only. The table has $(L \cdot D) \cdot 65^3$ four-byte slots, where $L$ is `max_depth + 1` if the basis keeps the level (`key_needs_level`) and 1 otherwise, and $D$ is $2 \cdot$ `m2l_key_dd_max` $+ 1$ if it keeps `dd` and 1 otherwise: 3.0 M slots for `CartesianTaylorBasis` at `max_depth` 10, 3.6 M for `LaplaceKernel`. | `true` |
| `tree_balance_max_level_delta` | Balance the tree at the end of every tree build: refine any leaf more than this many levels shallower than a leaf it touches (by a face, an edge or a corner), to a fixed point. In levels, `>= 1`; `1` is the 2:1 balance, and a value below `1` throws. Refinement creates only occupied children, so every cell stays occupied, unless `complete_octants` is set; balancing then keeps complete octants, and every leaf it refines gets all eight children, an empty one as a leaf with zero particles. Moves the cell set for every basis, at a cost in cells that depends on the distribution (1.10-1.28x on the two-scale test fixture at `1`). Off by default because it does not pay there: at `1` it also raises the M2L pairs refused to the per-pair fallback 1.6-3.5x (362-556 more per run), each about 12x a table pair's cost on SERIAL and 52-109x on HIP. `TreeBuilder::update()` does not balance. | `TREE_BALANCE_OFF` (off) |
| `complete_octants` | Emit all eight children of every split cell at every tree build. An empty child is a leaf with zero particles, and is never split further. A particle that moves anywhere inside the root box then still lands in an existing leaf. Empty leaves have zero multipoles, so they change no field value; they only add M2L and P2P pairs (1.75x the leaves on the recorded deforming-sheet trajectory); `empty_leaf_pairs` drops most of those pairs. Required by `maintain_policy = AdmissibleTopology` and by `empty_leaf_pairs = NearOccupied`. | `false` |
| `maintain_policy` | How `auto_maintain()` decides whether the current tree can be kept: `MaintainPolicy::ExactTopology` (keep it only if a fresh build gives the same cell keys) or `MaintainPolicy::AdmissibleTopology` (keep it while it is admissible; see "Between timesteps" under Typical Usage Pattern). `AdmissibleTopology` without `complete_octants` throws `std::invalid_argument` from the `Solver` constructor. | `ExactTopology` |
| `max_leaf_occupancy_factor` | `AdmissibleTopology`: a kept tree is rebalanced once its largest leaf holds more than this times `ncrit` particles. Dimensionless, `> 1`; otherwise the `Solver` constructor throws `std::invalid_argument`. | `2.0` |
| `rebalance_imbalance_tolerance` | `AdmissibleTopology`: a kept tree is rebalanced once, after particles are redistributed to the current owners, max over ranks of local particle count ÷ mean − 1 exceeds this. Dimensionless, `>= 0`; a negative value throws `std::invalid_argument` from the `Solver` constructor. | `0.10` |
| `empty_leaf_pairs` | Which pairs naming an empty leaf the communication plan keeps. `EmptyLeafPairs::All` keeps every pair. `EmptyLeafPairs::NearOccupied` computes a live set at each plan build: the occupied leaves, the empty leaves touching an occupied leaf (by a face, an edge or a corner), and every internal cell with a live child. No M2L or P2P pair names a cell outside it, so those pairs are never classified, evaluated or exchanged; the field is unchanged, since an empty leaf contributes zero. The plan then depends on which leaves were occupied at its build: every path that reuses it (`migrate()` and `auto_maintain`'s Migrate under either policy) first checks that no occupied leaf is outside the live set, and otherwise rebalances with reason `OutsideLiveSet`. `NearOccupied` without `complete_octants` throws `std::invalid_argument` from the `Solver` constructor. | `All` |

The multipole far-field is built from the **unsoftened** `1/r` Laplace kernel, so
it is only accurate where the Plummer `softening` is negligible (separation
`R ≫ eps`). `near_softening_factor` widens the near field to cover everything
within `factor · eps`, so any pair where softening matters is handled by the
softened P2P kernel. Without it, a clustering system whose cells shrink below the
softening length (e.g. a vortex sheet at full roll-up) gets a spurious, far too
large far-field and blows up. Larger `factor` is more accurate (far-field
relative softening error `~ 1/(2·factor²)`, ≈3% at the default `4`) but widens
the near field, putting more pairs in the (more expensive) P2P path. Set `0` to
recover the pure geometric MAC (correct only when `softening` is small relative
to all M2L separations).

`m2l_op_table_byte_budget` bounds the hashed M2L operator table, which holds one
dense operator column per distinct translation key. The cap that actually binds
is the smaller of this budget's worth of columns and the sweep's internal count
cap of 32768, so at the 2 GB default the count cap binds at every supported
order and lowering the budget is the only way to make it the binding constraint.
A column costs `num_coeffs_per_cell · m2l_num_src_coeffs · sizeof(coeff_type)` —
21952 B at `P_ORDER = 6` and 58320 B at `P_ORDER = 8` in double precision. Pairs
beyond the cap are refused a column and evaluated by the per-pair M2L
translation instead, which is the same mathematics evaluated pair by pair; they
are counted by `DownwardSweep::total_fallback_pair_count()`.

The six bounding-box tolerances are per-face and may be set independently,
e.g. to pad only the outflow boundary of an asymmetric domain. For an
isotropic domain set all six to the same value.

### Typical Usage Pattern

Particles are stored in a Cabana `AoSoA`. Two slices are required: one for 3D positions and one for scalar charges. The template integer arguments `PositionIdx` and `ChargeIdx` identify which AoSoA field holds each quantity.

**1. One-time setup** (call once before the first solve):

```cpp
// particles: Cabana AoSoA with positions at field 0, charges at field 1
// num_local: number of locally-owned particles before any migration
solver.setup<0, 1>(particles, num_local);
```

`setup()` builds the octree, partitions it across MPI ranks, migrates particles to their owning ranks, and prepares all FMM communication structures. After this call, `solver.num_local_particles()` reflects the post-migration local count.

**2. Solve** (call once per timestep):

```cpp
bool compute_gradient = true; // also evaluate gradient of the potential
solver.solve<0, 1>(particles, compute_gradient);

// Retrieve results (Kokkos views, indexed by local particle)
auto phi  = solver.potential(); // shape: (num_local,)
auto grad = solver.gradient();  // shape: (num_local, 3) — only valid if compute_gradient == true
```

`solve()` runs the full FMM pipeline: P2M → M2M → M2L → L2L → L2P → P2P. Output views are zeroed before each call, so results are not accumulated across timesteps.

**3. Between timesteps — maintaining the solver**

After particles move, the solver must be updated before the next `solve()`. Three options are available, in increasing cost:

| Method | When to use |
|---|---|
| `solver.migrate<0>(particles)` | Particles moved but the global octree cell structure is unchanged |
| `solver.rebalance<0>(particles)` | Tree topology changed (cells refined/coarsened) but all particles remain inside the original bounding box |
| `solver.rebuild<0, 1>(particles)` | Particles escaped the bounding box — full reconstruction required |

If you are unsure which applies, use `auto_maintain()`, which selects the cheapest valid path automatically and returns a `MaintenanceAction` enum indicating which path was taken:

```cpp
auto action = solver.auto_maintain<0, 1>(particles);
// action is one of: MaintenanceAction::Migrate, Rebalance, or Rebuild
```

Under either `FmmConfig::maintain_policy`, a particle outside the bounding box
gives `Rebuild`. Then:

- `MaintainPolicy::ExactTopology` (default) builds a fresh tree from the
  current positions. If its cell-key set differs from the current one, or an
  occupied leaf is outside the communication plan's live set
  (`empty_leaf_pairs`), the result is `Rebalance` (repartition, communication
  plan, sweep setups); otherwise `Migrate` (redistribute; the communication plan and the device
  interaction list are reused).
- `MaintainPolicy::AdmissibleTopology` keeps the current tree and builds
  nothing while the tree stays admissible. It bins every particle into the
  existing cells on the device (`TreeBuilder::rebin`). A particle that
  reaches no leaf (a stray), or a leaf holding more than
  `max_leaf_occupancy_factor × ncrit` particles, gives `Rebalance`, as does
  an occupied leaf outside the communication plan's live set
  (`empty_leaf_pairs`). Otherwise it redistributes the particles to the leaves' current owners; a per-rank
  imbalance above `rebalance_imbalance_tolerance` gives `Rebalance`.
  Otherwise the result is `Migrate`: sort by leaf and the sweep setups, with
  the communication plan and the device interaction list kept. A `Rebalance`
  here is a fresh build followed by ExactTopology's `Rebalance` path. With
  `complete_octants`, which this policy requires, a particle inside the root
  box always reaches a leaf, so `ncrit` is a build-time target: a kept leaf
  may hold up to `max_leaf_occupancy_factor × ncrit` particles.

The defaults are `ExactTopology`, `complete_octants = false` and
`EmptyLeafPairs::All`, chosen by measurement on a recorded deforming-sheet
trajectory (483,074 particles, 12 evaluations, `examples/06_maintain_replay`).
There, `AdmissibleTopology` with `complete_octants` and `NearOccupied` keeps
the tree at all 12 evaluations, where `ExactTopology` rebalances at every
one, and its gradient is within 6.0e-3 of `ExactTopology`'s (largest
per-particle difference over largest per-particle magnitude). But the empty
leaves of the complete tree add M2L and P2P pairs and sweep-setup work to
every evaluation. The median evaluation (maintain + solve) is 1735 ms
against 1578 ms on one rank, and 689 ms against 706 ms on four ranks of one
node. Admissible maintenance therefore pays off only at the higher rank
count, so it is opt-in.

`solver.last_maintenance()` returns a `MaintenanceReport` describing the last
`setup()`, `migrate()`, `rebalance()`, `rebuild()` or `auto_maintain()`. It is
identical on every rank. Building it costs one `MPI_Allreduce` of the local
particle count per call.

| Field | Meaning |
|---|---|
| `action` | The path taken (`setup()` and `rebuild()` report `Rebuild`) |
| `reason` | `MaintenanceReport::Reason`: `KeysChanged` (a fresh build's cell keys differ; `ExactTopology`), `Escaped` (a particle left the root box), `Strays`, `LeafOccupancy` or `RankImbalance` (the admissibility check a kept tree failed; `AdmissibleTopology`), `OutsideLiveSet` (an occupied leaf is outside the live set of the communication plan the call would reuse; `migrate()` and either policy, with `empty_leaf_pairs = NearOccupied`), or `None` (the caller chose the path, or `auto_maintain` took Migrate) |
| `keys_changed` | Size of the symmetric difference of the cell-key sets before and after a fresh build, from `auto_maintain` under `ExactTopology` and from `migrate()`; −1 from paths that compare no key sets, including every `AdmissibleTopology` path |
| `strays` | Particles that reached no leaf of the kept tree, from `auto_maintain` under `AdmissibleTopology` (except on `Rebuild`); −1 elsewhere (not computed) |
| `max_leaf_count` | Largest leaf global particle count in the resulting tree |
| `rank_imbalance` | max over ranks of local particle count ÷ mean − 1, after the call |
| `num_cells`, `num_leaves`, `num_empty_leaves` | Cell and leaf counts of the resulting tree; `num_empty_leaves` is 0 unless `complete_octants` is set |
| `occupied_outside_live` | Occupied leaves outside the live set of the communication plan the call would reuse, from `migrate()` and `auto_maintain` when they check a plan for reuse; −1 when the call checked none. 0 under `EmptyLeafPairs::All` |
| `num_pruned_leaves` | Leaves outside the live set of the communication plan in force after the call; 0 under `EmptyLeafPairs::All` |

### Minimal End-to-End Example

```cpp
using MemSpace = Kokkos::HostSpace;
using ExecSpace = Kokkos::Serial;

Canopy::FmmConfig cfg;
cfg.ncrit = 32;
cfg.max_depth = 10;
cfg.xmin_tol = cfg.xmax_tol = 0.4;
cfg.ymin_tol = cfg.ymax_tol = 0.4;
cfg.zmin_tol = cfg.zmax_tol = 0.4;
cfg.replication_depth = 1;

Canopy::Solver<MemSpace, ExecSpace> solver(MPI_COMM_WORLD, cfg);

// ... populate particles AoSoA ...

solver.setup<0, 1>(particles, num_local);

for (int step = 0; step < nsteps; ++step)
{
    solver.solve<0, 1>(particles, /*compute_gradient=*/false);

    auto phi = solver.potential(); // use phi in your time integrator

    // ... advance particle positions ...

    solver.auto_maintain<0, 1>(particles);
}
```

---

## Building and Running Tests

The unit tests live in [`tests/`](tests/) and are driven entirely by **CTest** —
there is no need to launch individual test binaries by hand.

### Configure and build

Enable the test build at configure time:

```bash
cmake -DCanopy_ENABLE_TESTING=ON [other args] ..
make -j                      # build everything, or
make -j Canopy_Test_MultiSolve_MPI_SERIAL   # build one target
```

Each test source is a header (`tests/tst<Name>.hpp`) compiled once per enabled
Kokkos backend, producing targets named `Canopy_Test_<Name>_[MPI_]<DEVICE>`
(e.g. `Canopy_Test_MultiSolve_MPI_SERIAL`, `Canopy_Test_Helpers_OPENMP`).

System-specific configure flags (compilers, the spack environment, and on some
machines the test launcher) are documented per system under
[`systems/<system>/claude.md`](systems/). Use the matching `run_cmake_<system>.sh`
wrapper as the canonical configure command.

**Faster iteration: build fewer backend variants.** Each test header is
recompiled once per enabled Kokkos backend, so on a multi-backend build (e.g.
SERIAL + OpenMP + HIP) every test compiles three times. While iterating on a
single backend, restrict the test build with `Canopy_TEST_DEVICES`:

```bash
cmake -DCanopy_ENABLE_TESTING=ON -DCanopy_TEST_DEVICES=SERIAL [other args] ..
```

This builds only the SERIAL test variants, a roughly N-fold reduction in
test-compile time for N enabled backends. Leave it empty (the default) to build
every enabled backend.
Incremental rebuilds are already accelerated by `ccache` (enabled via
`-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` in the `run_cmake_<system>.sh` wrappers),
which caches unchanged translation units across rebuilds.

### Run with CTest

From the build directory:

```bash
ctest -N                                          # list registered tests, run nothing
ctest --output-on-failure                         # run the whole suite
ctest --output-on-failure -L regression          # the full-pipeline solve (MultiSolve)
ctest --output-on-failure -L unit                 # the diagnostic/component suite
ctest --output-on-failure -R MultiSolve           # run tests matching a regex
ctest -j 4 --output-on-failure                    # run up to 4 tests concurrently
```

Tests carry a CTest **label** describing their tier (`ctest -L <label>`):

- **`regression`** — the full-pipeline FMM solve (`MultiSolve`), which
  composes the entire pipeline end-to-end.
- **`unit`** — utilities, math kernels, and individual FMM-phase/component
  tests (tree build, partition, up/down sweeps, P2P, communication plan, and
  the single-tree `SingleSolve`). The diagnostic layer: run these to localize
  *which* phase a regression came from, and when changing a specific component.

Labels combine with `-R` (backend/name regex) by AND, so
`-L regression -R MPI_SERIAL` selects only the SERIAL-backend regression tests.

MPI tests are registered at several rank counts. The rank list is controlled by
the `Canopy_TEST_MPI_RANKS` cache variable (default `1;2;3;4;5;6`); ranks
exceeding `MPIEXEC_MAX_NUMPROCS` are skipped at configure time. Two optional
per-backend overrides, unset by default, apply to one backend's MPI tests:
`Canopy_TEST_MPI_RANKS_<DEVICE>` replaces the rank list and
`Canopy_TEST_MPIEXEC_PREFLAGS_<DEVICE>` replaces `MPIEXEC_PREFLAGS`. On
Tuolumne, `run_cmake_tuolumne.sh` sets both for `HIP`, so HIP MPI tests register
at np 1-4 with one APU per rank (`--gpus-per-task=1`); a node has four APUs. Non-MPI tests
(`Helpers`, `LaplaceKernel`) exercise no MPI functionality and run once,
serially.
CTest launches each MPI test through CMake's `MPIEXEC_EXECUTABLE` — on a
scheduler-managed machine, run `ctest` from inside an allocation (the per-system
docs provide ready-made batch wrappers, e.g.
[`scripts/tuolumne/run_ctest_minset.flux`](scripts/tuolumne/run_ctest_minset.flux)
and [`scripts/dane/run_ctest_minset.slurm`](scripts/dane/run_ctest_minset.slurm)).

### Profiling

`-DCanopy_ENABLE_PROFILING=ON` compiles the phase timers in;
`-DCanopy_PROFILING_LEVEL` picks their detail (1 = top-level phases, the default
when only the option is given; 2 adds the interaction-list, operator-table
build and comm-plan sub-phases; 3 is reserved). The spack package exposes the
same pair as `+profiling` and `profiling_level=`. Both reach consumers through
the exported `Canopy` target, so a downstream build compiles the level Canopy
was configured with.

`auto_maintain()` runs `_finish_topology_{change,stable}` directly, not
`migrate()` or `rebalance()`, so `migrate_total` and `rebalance_total` stay 0
under it. Its work is timed at level 1 by `builder_build`, `repartition`,
`sort_by_leaf`, `comm_plan_build` and `redistribute` (the Migrate path), plus
its own keys: `maint_rebuild_check` (the pre-positions fence and the
bounding-box escape test), `maint_key_snapshot`, `maint_compare_build` and
`maint_key_diff` (the comparison tree build that picks the action), and
`maint_sweep_setup` (the upward, downward and P2P setups that close either
path).

Timers accumulate into `Canopy::Profiling::timer_registry()`, which each sweep
resets, and `timer_totals()`, which only `reset_timer_totals()` clears. By
default a profiling build also prints, on every `setup()`, `solve()`,
`migrate()` and `rebalance()`, Min/Max/Mean tables each behind an `MPI_Reduce`,
plus the `[Canopy diag]` maintenance and partition lines and one per-rank
`[Canopy Diagnostics] M2L operator table` line per tree build. A caller that
reads the timers itself can turn that output off at run time:

```c++
Canopy::Profiling::set_reporting( false ); // every rank, identically
// ... setup / solve / auto_maintain ...
const auto& t = Canopy::Profiling::timer_totals(); // still accumulated
```

`set_reporting` must be called identically on every rank: the tables are
collectives, and a rank that skips one while the others print deadlocks. In a
build without profiling both `set_reporting` and `reporting_enabled` exist and
do nothing (`reporting_enabled()` returns `false`), so callers need no `#ifdef`.

[examples/05_scaling_breakdown](examples/05_scaling_breakdown/scaling_breakdown.cpp)
(built only in a profiling build) is such a caller: it runs the `tstLaplaceSolve`
configuration at scale and prints every `timer_totals()` key, min/max/mean over
ranks, for setup, the cold solve, a back-to-back warm solve, and each
`auto_maintain()` + solve of a short time loop. It builds two executables from
one source: `scaling_breakdown` (`LaplaceKernel`, P = 6) and
`scaling_breakdown_ct` (`CartesianTaylorBasis`, p = 2, with
`near_softening_factor = 0` because that basis expands the softened kernel).

```
scaling_breakdown[_ct] -N n_total [-l label] [-s steps=5] [-r reps=3] [-w warmups=1]
                       [-d max_depth=12] [-e softening=-1 (auto)] [-q]
                       [-L warmup|all|none]
```

`-q` sets `quantize_root_half_width`.

`-L` picks which repetitions also print the library's own tables (default: the
warm-ups only). Job scripts and the log parser are in
[scripts/tuolumne/scaling/](scripts/tuolumne/scaling/); the plotting scripts and
the phase-breakdown figures are in [figures/](figures/README.md).

[examples/06_maintain_replay](examples/06_maintain_replay/maintain_replay.cpp)
(built only in a profiling build) replays a recorded particle trajectory, a
directory of `positions_<level>.f64` files (little-endian float64, row-major
N × 3, row i the same particle in every file), through `auto_maintain()` +
`solve()`. The first level is `setup()` + `solve()`; each later level sets the
positions from its file by global row and runs one `auto_maintain()` + `solve()`.
The basis is `CartesianTaylorBasis`, order 3 (a compile-time constant), three
charge components fixed by row from `mt19937(1234)`, U[−1, 1]. Per evaluation
rank 0 prints a `REPLAY level=… action=… reason=… keys_changed=… strays=…
max_leaf=… imbalance=… cells=… leaves=… empty_leaves=… ilist_builds=…
m2l_pairs=… p2p_pairs=… m2l_fallback=… fb_range=… fb_cap=… outside_live=…
pruned_leaves=…` line from `last_maintenance()` (the pair counts are the
communication plan's directed M2L interaction-list and P2P neighbour-list
entries, self pairs included, summed over ranks; `m2l_fallback` is the M2L
pairs the last interaction-list build sent to the per-pair fallback, split by
reason into `fb_range` (range guard) and `fb_cap` (count cap), summed over
ranks; `outside_live` and `pruned_leaves` are the report's
`occupied_outside_live` and `num_pruned_leaves`), and `CANOPY_TIMER` lines as `scaling_breakdown` does;
at the end, `REPLAY_MEDIAN` lines give each key's median over the evaluations.
The defaults are the configuration the recorded deforming-sheet trajectory
was measured with:

```
maintain_replay [--ncrit 64] [--max-depth 10] [--mac-theta 0.3] [--bbox-tol 0.1]
                [--quantize-root 0|1 (1)] [--complete-octants 0|1 (0)]
                [--maintain-policy exact|admissible (exact)]
                [--max-leaf-occupancy-factor 2.0]
                [--rebalance-imbalance-tolerance 0.10]
                [--empty-leaf-pairs all|near-occupied (all)]
                [--replication-depth 3]
                [--imbalance-tolerance 0.10] [--softening 0.04]
                [--near-softening-factor 0] [--m2l-op-count-cap 262144]
                [--label run]
                [--gradient-out-level L [--gradient-out FILE]
                                        [--gradient-ref FILE]] <dir>
```

`--bbox-tol` sets all six bounding-box tolerances. Tree balancing is off.
`--gradient-out-level L` names a level; after its solve, outside the timed
calls, rank 0 gathers `gradient()` by row. `--gradient-out FILE` writes it to
`FILE`: N rows, each the particle's 9 (component, dimension) entries as
float64, rows in file-row order, and prints `REPLAY_GRADIENT_OUT`.
`--gradient-ref FILE` compares it with such a file and prints `REPLAY_FIELD
level=… max_abs_diff=… field_scale=… rel=…`: `field_scale` is the largest
per-particle 2-norm of `FILE`'s entries, `max_abs_diff` the largest
per-particle 2-norm of the difference, and `rel` their ratio. The job script is
[scripts/tuolumne/run_maintain_replay.flux](scripts/tuolumne/run_maintain_replay.flux);
[scripts/tuolumne/run_maintain_replay_live.flux](scripts/tuolumne/run_maintain_replay_live.flux)
runs `dense/` with and without `--empty-leaf-pairs near-occupied`;
[scripts/tuolumne/run_maintain_replay_t6.flux](scripts/tuolumne/run_maintain_replay_t6.flux)
runs the default and the admissible configuration at np 1 and 4 with the
level-2013 gradient comparison, and
[scripts/tuolumne/run_maintain_replay_t6_np16.flux](scripts/tuolumne/run_maintain_replay_t6_np16.flux)
the admissible one at np 16 on 4 nodes.

[scripts/tuolumne/opt_profile/](scripts/tuolumne/opt_profile/README.md) runs
both drivers as one fixed suite and compares a run with the stored baseline;
the `tasks/opt-*.md` designs judge their optimizations with it.

## Algorithm and Design Documentation

The algorithms used in Canopy — for example the load-balancing approach, a
ParMETIS graph partition of the octree's cells — are described in detail in
[`docs/design.md`](docs/design.md). That document is the authoritative record of
the library's algorithmic design decisions; consult it when you need to
understand *why* a component works the way it does rather than just its API.

## Dependencies and Build Notes

### Particle migration is 64-bit-safe (patched Cabana no longer required)

`TreePartitioner::migrate_particles` performs its own coalesced,
registration-bounded particle exchange (a `RegisteredBufferPool`-backed
pack/`MPI_Isend`/`MPI_Irecv`/unpack, mirroring the M2L/L2L
`coalesced_view_exchange` and the P2P ghost gather) rather than
`Cabana::migrate`. The MPI element type is one whole particle tuple
(`MPI_Type_contiguous` over `sizeof(tuple_type)` bytes) and the message count
is the **tuple count**, so a single peer's payload may exceed **2 GiB**
without overflowing MPI's signed-`int` count.

This sidesteps the historical issue where upstream `Cabana::Distributor`
computed the per-peer MPI message size with a signed 32-bit `int` byte count:
at ~10⁸ particles/rank a 56–60 byte tuple crossed `INT_MAX` (≈4.6 GB to a
single peer), the count silently overflowed, and migrated particle data was
truncated to garbage (correct count, corrupt positions; the next tree build
then collapsed). Because Canopy no longer routes migration through
`Cabana::migrate`, **the patched Cabana fork is no longer required** —
upstream `cabana@master` is sufficient.

The same change bounds peak concurrent NIC memory registrations to O(1) per
direction during a `Rebalance`, fixing the GTL `dreg_evict NO_SPACE` deadlock
seen on many-way migrations at scale.

### P2P intra-leaf kernel: particle-centric, no atomics (MI300A APU)

The intra-leaf phase of P2P (interactions between particles in the same
leaf) is implemented as a flat, particle-centric kernel: each thread `pi`
iterates over the other particles in its own leaf and writes its own
`potential_out(pi, …)` / `gradient_out(pi, …)` slots directly. This costs
**2× the FLOPs** of a Newton's-3rd-law pair scheme (we compute `(i, j)`
and `(j, i)` separately) but does **no atomic writes**.

This design is a deliberate workaround for an APU-specific hang
observed during bring-up on AMD MI300A (CDNA3, unified CPU/GPU memory).

**Symptom.** With the previous TeamPolicy(num_leaves, 256) +
`Kokkos::atomic_add` pair-based kernel on MI300A:
- `Kokkos::parallel_for` returned to the host successfully.
- The trailing `Kokkos::fence()` never returned.
- I.e., the kernel was launched but some wavefronts on the device were
  stuck indefinitely, with no progress on the fence.

**Why.** Multiple wavefronts in a team racing `atomic_add` on adjacent
slots of `potential_out` / `gradient_out` — both managed-memory views
on a unified CPU/GPU coherence fabric — can fail to make forward
progress under heavy contention. AMD HSA has documented hangs in this
pattern; the failure does not reproduce on discrete-memory GPUs
(verified on an NVIDIA RTX 3500 Ti with the same code).

**Fix.** Restructure the intra-leaf kernel to mirror the inter-leaf
kernel: one thread per local particle, single-writer per output slot,
zero atomics. The cost is the 2× FLOP factor noted above; the win is
that the kernel completes deterministically on MI300A and the device
fence returns immediately after the kernel.

If you port Canopy to a hardware target where atomic contention on
unified memory is not a hazard (e.g. any discrete-memory GPU), the
prior Newton's-3rd-law pair kernel would be ~2× faster for the
intra-leaf phase and is preserved in the git history for reference.

### Known limitation: bounding box is not outlier-resistant (low priority)

`TreeBuilder::compute_global_bounding_box` takes a raw global min/max over all
particle positions. If a handful of particles escape far from the bulk (e.g.
close encounters under very small softening, or many integration steps), the
root box inflates and the finest octree cell (`width / 2^max_depth`) can become
large enough that a dense cluster collapses into a single max-depth leaf (each
such build prints a `[Canopy] WARNING` line counting those leaves). Because
the near-field P2P kernel is O(N_leaf²) per particle, one oversized leaf makes a
solve effectively hang. This is not currently triggered at the tested parameters
(softening `0.001`), but a more robust / outlier-resistant bounding box (or
explicit handling of escaped particles) would harden the solver against it.

---

## Future Optimizations

Tracked optimization opportunities that are not yet implemented. None of these
are correctness issues — they are performance/scalability refinements.

### Nonblocking-consensus peer discovery in particle migration

`TreePartitioner::migrate_particles` discovers, for each rank, which sources
will send it particles via a single `MPI_Alltoall` of `comm_size` ints (each
rank's per-destination send counts). This is simple and bounded, but it is an
`O(comm_size)` collective on every `Rebalance`. At very high rank counts the
Alltoall metadata cost grows with the job size even though the actual migration
is sparse (each rank exchanges with only a handful of peers).

Replace it with a sparse nonblocking-consensus exchange (the standard
`MPI_Issend` + `MPI_Ibarrier` "NBX" dynamic-sparse-data-exchange algorithm):
each rank posts non-blocking synchronous sends to only its real destination
peers, then enters an `MPI_Ibarrier` once all its sends have completed locally,
probing for incoming count messages until the barrier completes. This makes
peer discovery cost scale with the number of *actual* peers rather than
`comm_size`. Not needed at the current target scale (≈256 ranks); revisit if
Canopy runs at many thousands of ranks.

### A precomputed term table for the Cartesian-Taylor derivative ladder

`Canopy::CartesianTaylor::derivative_ladder`
(`src/Canopy_CartesianTaylorBasis.hpp`) re-derives its entire index arithmetic
on every call. For each slot it walks `inverse_slot` once to recover the
multi-index, and then calls `slot` up to seven times — once for the leading
`-r_i b_k` term and once for each surviving term of the two three-way sums — so
nothing about the traversal is reused between invocations. In the M2L that call
is per box pair, which is where the cost would actually be paid.

A table of `(m, i, k, term slots)` — the target slot, the direction the
recurrence steps in, the base multi-index, and the flat slots of the terms —
built once on host and carried in the basis's `aux_tables_type` would remove
all of it, leaving the ladder a straight-line weighted sum over a precomputed
index list.

This is not a correctness issue: the recomputed indices are exact and the
values are the same either way. **As of T3 the call site exists** —
`CartesianTaylorBasis::m2l_operator_block` evaluates one ladder per key in
`build_m2l_operators` and one per pair in `m2l_translate` — so the opportunity
is live rather than hypothetical, and it was still left unbuilt because
nothing has measured it. Note that a table here is an *indirection*, and
**R3** in
[tasks/cartesian-taylor-basis.md](tasks/cartesian-taylor-basis.md) records a
measured +18% M2L regression from a comparable one, with two candidate
micro-causes tested and excluded. So the table must be measured against the
recompute it replaces rather than assumed faster.

### The M2L operator cache empties on every build for a level-keyed basis

**Addressed, opt-in, by `FmmConfig::quantize_root_half_width`** (B2 of
[tasks/tree-opt.md](tasks/tree-opt.md)). With it on, the root half-width is a
power of two, bit-identical across every rebuild whose box stays inside one
octave, so `set_root_half_width` does nothing and the cache survives. On the
`CartesianTaylorSolve` drift trajectory below, summed over np 1-6, builds 2-4
rebuilt 5.3 % (θ 0.5) and 7.1 % (θ 0.3) of the admitted columns, only the keys
the moving tree realized for the first time, against 100 % with it off
([tasks/tree-opt-progress-log.md](tasks/tree-opt-progress-log.md) §B2). It
stays off by default because it moves the cell set for every basis. The
measurement that motivated it follows.

`DownwardSweep::set_root_half_width` clears the **entire** persistent M2L
operator cache whenever the root half-width changes, and does so only for a
basis declaring `key_needs_level = true`
(`src/Canopy_DownwardSweep.hpp:406-416`). `Solver::_push_root_half_width`
(`src/Canopy_Solver.hpp:756-770`) pushes the current box in before every
`_downward.setup()`, and the comparison is an exact double. On any moving
particle distribution the bounding box is recomputed from the particles and so
drifts at every rebuild — which means the cache empties at every rebuild, for
exactly the workload it exists to serve.

**Measured, and it is total.** T5 of
[tasks/cartesian-taylor-basis.md](tasks/cartesian-taylor-basis.md) ran a
four-solve `CartesianTaylorBasis` solve at np 1-6 and two admissibilities: at
every one of 336 builds the per-step increment in
`m2l_op_keys_built_count()` equalled `m2l_op_cache_size()` after that build
*exactly*, so **zero** cached operators survived a rebuild and each rank
constructed $3.9\times$ its cached key count over the run (per-rank figures in
[tasks/cartesian-taylor-basis-progress-log.md](tasks/cartesian-taylor-basis-progress-log.md)
§T5). The same counters on `LaplaceKernel`, which is level-blind, measure zero
keys rebuilt across a topology change (§T9 of
[tasks/abstract-solver-backend-progress-log.md](tasks/abstract-solver-backend-progress-log.md)).

Two candidate fixes, and one of them is already ruled out by measurement:

- **Key the cache on the physical operator scale** rather than on the level —
  i.e. on the width the operator was actually built at, so a box that returns
  to a previous width hits the cache. Untested.
- **Tolerate a root-width change that is an exact power of two**, which would
  leave the level-indexed widths unchanged. **Measured not to fire:** the
  realized drift is a smooth monotone contraction of 0.18% to 0.40% per build,
  which is what recomputing a bounding box from moving particles produces, and
  nowhere near a power of two.

This is not a correctness issue, and the clearing is not gratuitous — it is
what stops a level-keyed basis from evaluating operators built at a width it no
longer has. Any fix has to preserve that (risk **R5** in the same document) and
has $3.9\times$ to beat, which is to say it must turn four operator
constructions into one.

**Timed since** (`ilist_s4_op_table_build`, Tuolumne HIP, p = 2,
[figures/](figures/README.md)): a full rebuild costs 9–16 ms per solve at
5.1k–8.8k keys, 500k–32M particles and 1–64 ranks, against 115 ms to 3 s of
pair classification in the same interaction-list build. Turning on
`quantize_root_half_width` drops it to about 0, but the deeper quantized tree
cost more elsewhere: Warm B was slower than without it at 6 of 7 points. The
cache is not where this basis's solve time goes.

### Keep the M2L operator cache across an octave crossing of the root width

With `quantize_root_half_width` on, a box that crosses an octave changes the
quantized root half-width by a factor of two and the cache of a level-keyed
basis is emptied exactly as before. It need not be: the column for depth $d$
at root width $W$ is the column for depth $d + 1$ at root width $2W$, so shifting
every cached key's `max_d` by the change in the quantized exponent, instead of
clearing, would keep the whole cache across the crossing too. Not done in B2
of [tasks/tree-opt.md](tasks/tree-opt.md) because a wrong shift reuses every
column at the wrong width and presents as a plausible but wrong field (risk
**R4** there). A key shifted past depth 0 or `max_depth` has no counterpart and
would have to be dropped. Whoever implements it should rerun B2's failure
direction, which is the check that catches a column used at the wrong width.

### Partition cost on small trees

`TreePartitioner::partition_cells` sorts the full vertex list on every rank
and builds its ParMETIS graph with `unordered_map` lookups (27 per local
vertex), then runs a distributed ParMETIS solve. On `MultiSolve`'s trees of a
few hundred cells the mean `TIMER_PARTITION` is 3-20 ms at SERIAL np 2-6,
against 0.5-1.0 ms for the multijagged partitioner it replaced; on HIP it is
within 2x of multijagged-on-HIP (flux jobs `f3cZDMUWgsYj`, `f3cZDMd8JhWw`;
`tasks/fix-hang-rebalance-progress-log.md`, H2 partitioner arm). Candidates: a
size threshold below which one rank partitions serially with METIS (the vertex
list is already replicated, so no data moves), and a sorted-key lookup in
place of the per-edge hash map. Not measured at production scale, where the
solve rather than the setup is expected to dominate.

### Particle balance on near-degenerate trees

About 40% of `MultiSolve`'s partitions miss the particle-balance tolerance,
with max/mean up to 5.8 at np 6 and up to four ranks owning no leaf
(`[Canopy diag] partition` lines, flux job `f3cZDMUWgsYj`). Every such
partition is an 11-29-vertex graph with no band constraint; max/mean of exactly
2.0 at np 2 and 4.0 at np 4 puts every particle on one rank, which fits one
leaf holding nearly all of them (the ejected-particle boxes of
`LargeMotion_Rebuild` and `AutoRebalance`). No partition of cells can split
such a leaf, so the remedy is in the tree (e.g. bounding the box against an
outlier, or a deeper `max_depth` where one leaf is crowded), not in the
partitioner. Measure the largest leaf's share of the particles first: that
has not been done, so the single-leaf cause is unverified.

---

### Device-side neighbour search in the tree-balancing pass

With `tree_balance_max_level_delta` set, `TreeBuilder::balance` finds each
leaf's touching neighbours on the host, every pass. For each leaf it looks at
the 26 cells beside it at the leaf's depth. Each lookup walks up to `depth`
ancestors through `_cell_lookup`, so a pass costs `O(leaves · 26 · max_depth)`
hash lookups. This is the same on every rank, because the cell list is
replicated. It is negligible on the test fixtures (about 300 cells, 2-3
passes), but it grows with the global leaf count and runs serially on every
rank. Options: move the search to the device (a sorted key array with a binary
search per neighbour), or restrict later passes to the neighbourhoods of the
leaves the previous pass refined. Only a refined leaf's surroundings can
become newly unbalanced. Not needed while balancing is off by default;
revisit if A3 turns it on for large trees.

### Batch the per-pair M2L fallback on the device

Pairs refused an operator column (range guard or column cap) go through
`DownwardSweep::run_m2l_fallback_at_depth`, which launches one team per pair
running `m2l_translate`. Per pair, `CartesianTaylorBasis<double, 3>` at θ 0.3
measured (tree-opt C1, `[c1-m2l]`):

- HIP: 52-109x the fused GEMM path (about 6.3e-7 s against 5.8e-9 to 1.2e-8 s).
  The ratio is largest at np 1, where the GEMM batch is biggest.
- SERIAL: 10.4-12.2x.

So every refused pair costs about 55 GEMM pairs at HIP np 4. Two options:

- Group fallback pairs that share a canonical key, or a depth difference, and
  build their operators into a transient table evaluated by the fused kernel.
- Have one team process many pairs of a target, accumulating into the
  target's local once.

Either would shrink the cost of every refusal that chain A of
`tasks/tree-opt.md` does not remove. A2 measured that balancing raises the
number of refusals.

### Evaluate all spherical harmonics of a point in one recurrence

`Canopy::Ynm` (`src/Canopy_LaplaceKernel.hpp`) evaluates one $Y_{n,m}$ per
call: two `tgamma` calls for the normalization, `cos`/`sin` of $m\phi$, and an
upward Legendre recurrence from $P_m^m$ to $P_n^m$. A caller that needs every
$(n, m)$ at one point therefore repeats the same recurrence once per entry,
which is $O(P^3)$ work and $(P+1)(P+2)/2$ `tgamma` pairs where $O(P^2)$
arithmetic would do. The per-particle callers pay this for every particle:
`p2m_contribution` and `l2p_evaluate`, which canopy0 C11 already reduced to one
table per particle (28 calls at $P = 6$, from 196 under the finite-difference
gradient). The per-pair translation operators (`m2m_translate`,
`m2l_translate`, `l2l_translate` and the operator-table build) also call it
per entry.

Replace it with a routine that fills a whole table at once: the
$P_n^m(\cos\theta)$ by the standard two-term recurrence in $n$ for each $m$,
the normalization folded into the recurrence (or read from a table in
`aux_tables_type`), and $e^{im\phi}$ by repeated multiplication. The values
change only in the last bits, so `tests/data/laplace_solve_P6.txt` would need
regenerating. Not measured.

### A column-wise operator-table gather on host backends

With `FmmConfig::device_op_table_assembly` on (the default), stage 4b of
`DownwardSweep::build_interaction_list_device` gathers the per-tree M2L
operator table with `M2LOpTableGather`, one work item per element over a flat
index, decoded with a 64-bit div/mod per element. That suits the device. On a
host backend the same functor reads the host cache directly, and there it is
slower than the host loop it replaced. Beatnik's canopy_profiling O8 measured
`ilist_s4_op_table_copy` 3-5 % slower per evaluation at SERIAL np 1 (+11 %
summed over the run with outlier windows, about 0.45 % of the step), and
unchanged at np 4. The step wall did not move measurably.

On host backends, give the gather one work item per column with nested loops
over the column, `t` innermost to follow LayoutLeft. That removes the per-element
division and is cache-friendlier than the old host loop, which ran `t` outermost.
The table stays bitwise equal, so
`DownwardSweepCaching.deviceOpTableAssemblyBitwise` remains the guard.

### Read the demanded-key count off the dense merge (profiling builds)

In a profiling build (`CANOPY_ENABLE_PROFILING`), stage 3 of
`DownwardSweep::build_interaction_list_device` fills a `std::unordered_set` of
every canonical M2L key it sees, only to report its size as
`m2l_n_demanded_ops()`. With `FmmConfig::dense_key_classify` on, the merge
already holds the distinct keys, each exactly once, sorted by first
occurrence, so the count is that list's length capped at
`M2L_DEMAND_COUNT_CAP`. Building the set anyway is 11–33 % of the dense
stage 3 on Beatnik's measurement set (`ilist_s3_instrumentation`; Beatnik
`tasks/canopy_profiling-progress-log.md` `## O9`), so a profiling build
overstates production's stage 3 by about that much. A production build does
not pay it. The hash-map path (`dense_key_classify` off) would keep the set,
since its merge sees each key once per thread.

### Host-side pair classification dominates the interaction-list build

Stage 3 of the interaction-list build (`ilist_s3_classify_pairs`, host) is the
largest single cost of every cold solve and every solve after maintenance in
the Tuolumne scaling runs ([figures/](figures/README.md)), for both bases:
about 2.4 s at 500k particles on 1 rank, 115 ms at 64 ranks (strong), and
1.3–3 s per rank at 500k particles per rank (weak, 16–64 ranks). The GPU
kernels of the same solve take tens of ms. It is basis-independent and runs on
every rebuild, whether or not the operator cache is warm. Moving the
classification to the device, or updating the pair lists incrementally across
a `rebalance` instead of reclassifying them, would hit the dominant term
directly. Not designed yet: start from where S3 spends its time in
`DownwardSweep::build_interaction_list*`.

### A timer for the upward multipole exchange

`UpwardSweep::exchange_multipoles_at_depth` (`src/Canopy_UpwardSweep.hpp`) has
only `m2m_allreduce` around its Allreduce. Its shared-key host loops, the
Allreduce pack/unpack and the coalesced point-to-point M2M exchange are
untimed. In the Cartesian-Taylor scaling runs that untimed remainder was
16–23 % of a warm solve. The figures now recover it by subtraction
(`upward_total` − `p2m` − `m2m` − `m2m_allreduce`), which mixes host work and
communication. Add an `m2m_comm` timer around the coalesced exchange, matching
`m2l_comm`, so the comm and host parts can be told apart and optimized
separately.

### Skip empty live cells in the M2L and P2P kernels

With `complete_octants` on, the empty leaves stay in the M2L and P2P pair
lists unless `empty_leaf_pairs = NearOccupied` drops them, and `NearOccupied`
keeps every empty leaf touching an occupied one. On the recorded
deforming-sheet trajectory (`examples/06_maintain_replay`, `dense/`) it drops
the pairs of only 163 of about 14,180 empty leaves. The rest contribute exact
zeros but cost kernel time: under `AdmissibleTopology` the median
`m2l_kernel` is 704 ms against 92 ms on the tree without empty leaves at np 1
(179 ms against 26 ms at np 4), and `p2p_total` 475 ms against 371 ms
(`tasks/cheap-maintain-progress-log.md`, `## T6`). Filtering empty sources out
of the device CSR, or an occupancy mask the kernels test before a pair's work,
would remove that cost without changing the plan. With the next entry, this
is what keeps `AdmissibleTopology` slower than `ExactTopology` at np 1 and so
off by default.

### Cheaper sweep setups on a kept complete-octant tree

On `AdmissibleTopology`'s kept path, the upward, downward and P2P setups
(`maint_sweep_setup`) run over the complete tree at every evaluation. They are
the largest maintenance cost there: 537 ms at np 1 and 126 ms at np 4, against
130 ms and 38 ms under `ExactTopology` on the tree without empty leaves
(same measurement as above). The kept path keeps the communication plan and
the device interaction list, so most of what the setups derive from the tree
is unchanged; only the particle-dependent parts need redoing. Restricting the
setups to those parts, or skipping work for empty cells, would cut the cost of
every kept evaluation.

### Build the rebin mirrors only when `rebin` needs them

`TreeBuilder::build()` ends with `build_rebin_mirrors()`
(`src/Canopy_TreeBuilder.hpp`) under every `maintain_policy`: five device View
allocations and a host child lookup over all cells. Only `AdmissibleTopology`
calls `rebin`, yet `ExactTopology` pays it twice per evaluation (the
comparison build and the rebuild). Building the mirrors on the first `rebin`
after a `build()` removes the cost from the default path. Not measured. If the
next entry is done, the default path calls `rebin` too and this one is moot.

### Replace the second tree build of a maintenance call with `rebin`

Every `ExactTopology` maintenance call builds the tree twice: the comparison
build (`maint_compare_build`), then `_builder.build()` again after
`repartition` (`Solver::_finish_topology_change`) or `redistribute`
(`Solver::_finish_topology_stable`), only to recompute the keys of particles
that changed rank. Moving particles between ranks changes neither the global
particle set nor the bounding box, so the second build reproduces the cell list
it already has, at one `MPI_Allreduce` per octree level plus host cell-list
assembly. `TreeBuilder::rebin` bins particles into the existing cells with one
count reduction, and `rebinUnmoved` checks that it gives the build's keys.
`builder_build` is 19.5 / 11.2 / 10.4 / 11.5 / 11.9 ms per evaluation at np
1 / 4 / 16 / 32 / 64 on the recorded deforming-sheet trajectory
(`tasks/cheap-maintain.md`, Background), every evaluation a Rebalance.

### Rebuild the communication plan incrementally, or into flat arrays

Under `ExactTopology` any change of cell keys rebuilds the communication plan
in full, on the host, on every rank (`CommunicationPlan::build`, called from
`Solver::_finish_topology_change`). It is the largest term of
`auto_maintain`: on the same trajectory `comm_plan_build` is 483 / 150 / 42 /
24 / 14 ms per evaluation at np 1 / 4 / 16 / 32 / 64, of 653 ms for the whole
call at np 1. Its largest part is `commplan_finalize_m2l` (256 ms at np 1),
which pushes each target's sources into a
`std::unordered_map<MortonKey, std::vector<…>>` and sorts every list; the
dual-tree traversal is 126 ms and `commplan_finalize_p2p` 97 ms. Options:
emit flat index arrays in place of the key-hashed lists, build in parallel or
on the device, or update the plan for only the cells whose keys changed.
`AdmissibleTopology` avoids the build on a kept tree, but is off by default.

### Copy only the shared cells' locals around the M2L Allreduce

`DownwardSweep::snapshot_shared_locals_at_depth` and
`allreduce_shared_locals_at_depth` run at every depth. The snapshot mirrors
all of `_device_cells` to the host, even when no shared cell sits at that
depth. Where one does, the snapshot mirrors all of `_locals`, and the
Allreduce mirrors `_locals` again and copies it back to the device whole, to
read and write a handful of shared cells. Gathering and scattering the shared
cells' slices on the device, with the per-depth shared-cell list built once
per setup, removes $O(n_{cells} \cdot N_t \cdot N_{comps})$ transfers from
every solve. These are the "Shared-locals snapshot" (`dn_pre_m2l`) and
"Shared-locals Allreduce host copies" bars that
[figures/README.md](figures/README.md) finds dominant in weak scaling at
np 64.

### Recover the M2L kernel time lost behind the basis interface

Moving the fused M2L contraction into `LaplaceKernel::m2l_core` /
`m2l_post_cell`, with raw-byte team scratch zero-filled byte by byte in
`DownwardSweep::run_m2l_fused`, made `m2l_kernel` about 18 % slower: summed
over one np 1 `LaplaceSolve` run, 0.053–0.055 s before against
0.062–0.068 s after (`tasks/abstract-solver-backend-progress-log.md`, T3,
"R3"), and 0.070 s at T5. That is about 0.5 % of `solve()`. A word-granular
zero-fill and raw pointers in place of the unmanaged accumulator views were
each tried and did not recover it. Finding the cause needs a kernel-level
profile rather than the 1 ms timers.

### Per-pair launch cost of the HIP M2L kernel

On HIP the fused M2L costs 5.8e-9 s per pair at np 1 and 1.1–1.2e-8 s at
np 4 (`CartesianTaylorBasis<double, 3>`, θ 0.3, 8640-particle cube, warm
solve; `tasks/tree-opt-progress-log.md`, C1, `[c1-m2l]`). Each rank's pair
batch shrinks with np while the fixed cost per launch does not:
`DownwardSweep::execute()` runs, per depth, a fused launch, the fallback
launch and a `Kokkos::fence()`, and the warm `m2l_kernel` is only 5.5–12 ms
per rank. That launch overhead is the cause is inferred, not timed. Fusing
the depths that need no shared-cell Allreduce between them into one launch,
or dropping fences between independent launches, would cut it.

### A gradient-only solve

`Solver::solve(particles, bool compute_gradient)` always allocates and zeroes
the potential, and P2P (`phi[c] += qj * inv_r` in `src/Canopy_P2P.hpp`) and
both bases' `l2p_evaluate` always accumulate it. A caller that needs only the
gradient pays for it anyway. Replacing the `bool` with an enum (potential,
gradient, both) lets each phase skip what is not asked for. This is task C8
of `tasks/canopy0.md`, not yet implemented. Not measured.

### Per-cell source radius in the MAC

`CommunicationPlan`'s `mac_satisfied` bounds each cell by its cube's
circumradius, $\sqrt{3}(h_A + h_B)$. On a sheet or another anisotropic
distribution the particles occupy far less, so pairs that would meet the
MAC with the true extent $\max_j |y_j - c|$ go to P2P or are refined. A
per-cell radius computed in the upward sweep accepts more M2L pairs at the
same accuracy (`tasks/canopy0.md`, F4 and C5 step 5, not yet implemented).
It interacts with the near-softening floor, should be a `FmmConfig` mode and
must be measured. A radius that depends on particle positions also makes the
communication plan depend on them, which works against keeping the plan under
Migrate and `AdmissibleTopology`.

### Store `m2l_pre_cell`'s result per source cell

`DownwardSweep::run_m2l_fused` calls `KernelType::m2l_pre_cell` once per
(target, source) pair, inside the target's team, with only team scratch to
hold the result. The hook exists for a compressed (form $V_\ell^\top M^B$) or
FFT (forward transform) M2L, whose advantage comes from doing that once per
source cell. As placed, every target that sees a source redoes it. A
per-source-cell buffer filled before the pair loop gives such a basis its flop
advantage. Every shipped basis's `m2l_pre_cell` is a no-op, so nothing pays
this today (`tasks/abstract-solver-backend-progress-log.md`, T3 and T6).

## Known Issues

Tracked defects to be addressed in a later session. These are not introduced by
current feature work — they reproduce on the pre-existing baseline.

### HIP solves are not bit-reproducible run to run; the cell partition is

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

### `DownwardSweep.testIdempotentExecution` compares `locals()` with itself on SERIAL

`tests/tstDownwardSweep.hpp:365-379` snapshots `downward.locals()` after each
of two `execute()` calls with `Kokkos::create_mirror_view_and_copy`. On a host
memory space that returns the view itself, so `h_L1` and `h_L2` alias one
buffer and the locals half of the check cannot fail on SERIAL (or OPENMP). The
potential half is sound: it compares two distinct views. Found by
`01_fix-tests` F2, where `UpwardSweep`'s twin test had the same defect: with
the zeroing `deep_copy` removed from `UpwardSweep::execute()`, its SERIAL
entry still passed. Fixed there with `create_mirror` + `deep_copy`; not yet
applied to `DownwardSweep`. Found by reading, not by a run.

### `SolveFusedM2L.FP32_smokeTest` is disabled: it fails at ≥ 2 ranks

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

### The `P2P` `unit` test target does not compile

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

### `SingleSolve` fails at np=4 and deadlocks the suite when run with other solves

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

### Multi-node HIP runs of `scaling_breakdown` segfault at exit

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

---

### Resources used:
1. [Fast multipole info](https://amath.colorado.edu/faculty/martinss/2014_CBMS/Refs/2012_fmm_encyclopedia.pdf)

2. [Lecture 2](https://amath.colorado.edu/faculty/martinss/2014_CBMS/Lectures/lecture02.pdf)

3. [FMM for Vortical Flows](https://repositorio.unesp.br/server/api/core/bitstreams/0e824479-3128-41f7-8cd2-462e9a242c42/content)

4. [1987_greengard_dissertation](https://amath.colorado.edu/faculty/martinss/2014_CBMS/Refs/1987_greengard_dissertation.pdf)

5. [CSCAMM Lecture](https://home.cscamm.umd.edu/programs/fam04/dg_lecture6.pdf)

6. [1999_cheng](https://www.sciencedirect.com/science/article/pii/S0021999199963556)

7. [Rankin, WT: Efficient parallel implementations of multipole based N-body algorithms](https://www.proquest.com/dissertations-theses/efficient-parallel-implementations-multipole/docview/304504480/se-2?accountid=14613)

8. [ExaFmm] (https://github.com/exafmm/exafmm)
