/****************************************************************************
 * Copyright (c) 2025 by the Canopy authors                                 *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Canopy library. Canopy is distributed under a   *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#ifndef CANOPY_SOLVER_HPP
#define CANOPY_SOLVER_HPP

#include "Canopy_CommunicationPlan.hpp"
#include "Canopy_Profiling.hpp"
#include "Canopy_DownwardSweep.hpp"
#include "Canopy_LaplaceKernel.hpp"
#include "Canopy_P2P.hpp"
#include "Canopy_TreeBuilder.hpp"
#include "Canopy_TreePartitioner.hpp"
#include "Canopy_UpwardSweep.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace Canopy
{

// ============================================================================
// MaintainPolicy — how Solver::auto_maintain decides whether the current tree
// can be kept.
//
//   ExactTopology       Rebuild the tree from the current positions and keep
//                       the topology only if the cell-key set is unchanged.
//   AdmissibleTopology  Keep the existing tree while it is admissible: every
//                       particle re-bins into an existing leaf, no leaf holds
//                       more than max_leaf_occupancy_factor * ncrit, and the
//                       per-rank imbalance after redistribution is within
//                       rebalance_imbalance_tolerance. Requires
//                       complete_octants.
// ============================================================================
enum class MaintainPolicy
{
    ExactTopology,
    AdmissibleTopology
};

// ============================================================================
// FmmConfig
//
// All FMM-pipeline configuration knobs in a single struct. The MPI
// communicator is kept out — it is program context, not FMM behavior — so
// the Solver constructor reads as `Solver(comm, cfg)`.
//
// The six bounding-box tolerances are per-face padding factors applied to
// the global root box: `*min_tol` pads the low side of each axis, `*max_tol`
// the high side. Each is a fraction of the axis width. A value of 0.0 means
// "no padding on this face". Asymmetric values let workloads with different
// boundary behavior (e.g. fixed wall at -x, free outflow at +x) match the
// physical layout without inflating the opposite face.
// ============================================================================

struct FmmConfig
{
    int ncrit;
    int max_depth;

    double xmin_tol = 0.0;
    double xmax_tol = 0.0;
    double ymin_tol = 0.0;
    double ymax_tol = 0.0;
    double zmin_tol = 0.0;
    double zmax_tol = 0.0;

    double ncrit_tol = 0.1;
    int replication_depth = 1;
    double imbalance_tolerance = 0.05;
    double mac_theta = 0.5;
    // Negative selects distribution-based auto-softening at first setup().
    double softening = -1.0;
    // Near-field softening floor: the multipole far-field uses the UNSOFTENED
    // 1/r kernel, so it is only accurate where the Plummer softening is
    // negligible (R >> eps). Any pair closer than near_softening_factor * eps
    // is forced to the softened near-field (P2P) instead of M2L. A larger value
    // is more accurate (far-field relative softening error ~ 1/(2*factor^2)) but
    // widens the near field (more P2P pairs). 0 disables the floor. Only has an
    // effect when softening > 0.
    double near_softening_factor = 4.0;

    // Per-rank memory budget for the hashed M2L operator table, in bytes.
    // The downward sweep builds one dense operator column per distinct
    // translation key; this bounds how much memory that table may occupy.
    // The cap that actually binds is the smaller of this budget's worth of
    // columns and m2l_op_count_cap below — see
    // DownwardSweep::m2l_effective_op_cap(). Pairs beyond the cap are refused
    // a column and fall back to the per-pair M2L translation, which is the
    // same mathematics evaluated pair by pair; they are counted by
    // DownwardSweep::total_fallback_pair_count().
    //
    // A column costs the basis's bytes_per_key: num_coeffs_per_cell *
    // m2l_num_src_coeffs * sizeof(coeff_type), which is 21952 B at P = 6 and
    // 58320 B at P = 8 in double precision. At the 2 GB default and the
    // default count cap the count cap binds first at every order this solver
    // supports, so lowering this is the only way to make the budget the
    // binding constraint.
    std::size_t m2l_op_table_byte_budget = 2ull * 1024ull * 1024ull * 1024ull;

    // Per-rank cap on the NUMBER of M2L operator columns: the companion of
    // the byte budget above, and the constraint that actually binds. The cap
    // in force is the smaller of the two — see
    // DownwardSweep::m2l_effective_op_cap() — and pairs beyond it are refused
    // a column and fall back to the per-pair M2L translation exactly as a
    // byte-budget overflow does.
    //
    // The default is the sweep's M2L_OP_COUNT_CAP, so a configuration that
    // leaves this alone gets the sweep's own overflow set. Raise it for a level-keyed basis on a
    // deep tree: such a basis's keys carry the absolute level, so every
    // occupied depth multiplies the COUNT while the per-key byte cost is
    // unchanged, and at the CartesianTaylor basis's 3200 B per key the 2 GB
    // budget is worth 671088 columns — twenty times this cap, which is
    // therefore the only constraint that ever binds there.
    //
    // 0 is legal and builds no column at all; a negative value is rejected
    // by DownwardSweep::set_m2l_op_count_cap() rather than clamped.
    int m2l_op_count_cap = 32768;

    // Round the root cell's half-width UP to the next power of two at every
    // tree build (TreeBuilder::quantized_half_width), keeping its centre.
    // A rebuild whose bounding box drifts within one octave then hands the
    // downward sweep a bit-identical width, so a key_needs_level basis
    // (CartesianTaylorBasis) keeps its whole M2L operator cache instead of
    // rebuilding it. Off by default because it moves the cell set for EVERY
    // basis: the root cell becomes up to 2x wider than the bounding box,
    // which can add one level at the top of the tree.
    bool quantize_root_half_width = false;

    // Assemble each tree's M2L operator table on the device: keep a device
    // copy of the operator cache, upload only newly built columns, and gather
    // the table there by column index. Off copies every column into a host
    // mirror and uploads the whole table at every interaction-list build.
    // The table is bit-identical either way; this selects cost only. See
    // DownwardSweep::set_device_op_table_assembly().
    bool device_op_table_assembly = true;

    // Build the communication plan through per-cell index arrays rather than
    // a hash lookup at every step of its dual-tree traversal, and group and
    // de-duplicate the traversal's emissions once afterwards. The plan is
    // identical either way; this selects cost only. Off is the hash-driven
    // build. See CommunicationPlan::set_indexed_build().
    bool indexed_comm_plan = true;

    // De-duplicate the interaction list's canonical M2L keys through one
    // dense table indexed by the key, claimed in first-occurrence order,
    // instead of a std::unordered_map per host thread merged afterwards. The
    // table lives in the sweep's memory space and the classify runs in its
    // execution space. The operator columns, every pair's op_idx and the
    // fallback pairs are identical either way; this selects cost only. Off is
    // the hash-map classify. See DownwardSweep::set_dense_key_classify().
    bool dense_key_classify = true;

    // Balance the tree at the end of every tree build: refine any leaf more
    // than this many levels shallower than a leaf it touches (by a face, an
    // edge or a corner), to a fixed point. In levels, >= 1; 1 is the 2:1
    // balance. Refinement creates only occupied children, so every cell
    // stays occupied, unless complete_octants is set, in which case a refined
    // leaf gets all eight children. A value below 1 is rejected by
    // TreeBuilder's constructor. The default, TREE_BALANCE_OFF, never
    // refines. Not applied by TreeBuilder::update().
    int tree_balance_max_level_delta = TREE_BALANCE_OFF;

    // Emit all eight children of every split cell at every tree build: an
    // empty child is a leaf with zero particles (zero multipole), never split
    // further. A particle that moves anywhere inside the root box then still
    // lands in an existing leaf. Empty leaves add M2L and P2P pairs (work,
    // not accuracy). Off by default, which keeps the tree without empty
    // leaves. The balancing pass above keeps complete octants.
    bool complete_octants = false;

    // auto_maintain's decision rule; see MaintainPolicy. AdmissibleTopology
    // without complete_octants is rejected by the Solver constructor.
    MaintainPolicy maintain_policy = MaintainPolicy::ExactTopology;

    // AdmissibleTopology: a kept tree is rebalanced once its largest leaf
    // holds more than this many times ncrit particles. Dimensionless, > 1.
    double max_leaf_occupancy_factor = 2.0;

    // AdmissibleTopology: a kept tree is rebalanced once, after particles
    // are redistributed to the current owners, the rank imbalance of the
    // active partition_weight exceeds this: max over ranks of (local
    // particle count / mean) - 1 under ParticleCount, of (local near-field
    // pair work / mean) - 1 under NearFieldWork. Dimensionless, >= 0.
    double rebalance_imbalance_tolerance = 0.10;

    // Which pairs naming an empty leaf the communication plan keeps; see
    // EmptyLeafPairs. NearOccupied drops every pair that names an empty leaf
    // touching no occupied leaf, and requires complete_octants.
    EmptyLeafPairs empty_leaf_pairs = EmptyLeafPairs::All;

    // ParMETIS constraint 0 of a leaf at every repartition; see
    // PartitionWeight. ParticleCount: its particle count. NearFieldWork: its
    // P2P pair work from the communication plan in force
    // (CommunicationPlan::p2p_leaf_work), an estimate for leaves that plan
    // does not list. setup() and rebuild() partition by particle count and,
    // under NearFieldWork on more than one rank, then run one work
    // repartition, migration and plan build. Also selects the rank
    // imbalance that rebalance_imbalance_tolerance bounds.
    PartitionWeight partition_weight = PartitionWeight::ParticleCount;
};

// ============================================================================
// Solver
//
// Facade that owns the full FMM pipeline (TreeBuilder, TreePartitioner,
// CommunicationPlan, UpwardSweep, DownwardSweep, P2P) and exposes the
// minimal API a time-stepping application needs:
//
//   setup()          — one-time initialization
//   solve()          — one timestep evaluation (P2M → M2M → M2L → L2L
//                      → L2P → P2P), zeroing internal output views first
//   migrate()        — cheapest inter-step maintenance; particles moved
//                      but tree topology unchanged
//   rebalance()      — moderate maintenance; topology changed but
//                      bounding box still valid
//   rebuild()        — heavy maintenance; full do-over
//   auto_maintain()  — picks the cheapest valid path automatically
//
// Template parameters:
//   MemorySpace, ExecutionSpace - Kokkos spaces
//   Scalar   - field scalar type (default double)
//   P_ORDER  - the basis's order knob: P for a solid-harmonic basis, p for
//              Taylor, n for Chebyshev. Different quantities, same slot.
//   NComps   - number of simultaneous solves (charge components)
//   FarField - basis-plus-kernel composition supplying the far-field
//              operators (default LaplaceKernel)
// ============================================================================

template <class MemorySpace, class ExecutionSpace, class Scalar = double,
          int P_ORDER = 8, int NComps = 1,
          template <class, int, int> class FarField = LaplaceKernel>
class Solver
{
  public:
    using memory_space = MemorySpace;
    using execution_space = ExecutionSpace;

    using kernel_type = FarField<Scalar, P_ORDER, NComps>;
    using builder_type = TreeBuilder<MemorySpace, ExecutionSpace>;
    using partitioner_type = TreePartitioner<MemorySpace, ExecutionSpace>;
    using comm_plan_type = CommunicationPlan<MemorySpace, ExecutionSpace>;
    using upward_type = UpwardSweep<MemorySpace, ExecutionSpace, kernel_type>;
    using downward_type =
        DownwardSweep<MemorySpace, ExecutionSpace, kernel_type>;
    using p2p_type = P2P<MemorySpace, ExecutionSpace, kernel_type>;

    using potential_view_type = typename downward_type::potential_view_type;
    using gradient_view_type = typename downward_type::gradient_view_type;

    enum class MaintenanceAction
    {
        Migrate,
        Rebalance,
        Rebuild
    };

    // What the last setup() or maintenance call did and why, and the tree it
    // left. Filled by setup(), migrate(), rebalance(), rebuild() and
    // auto_maintain(); read through last_maintenance().
    struct MaintenanceReport
    {
        // Why `action` was taken. None: the caller asked for it (setup,
        // migrate, rebalance, rebuild), or auto_maintain found nothing that
        // forces more than a Migrate. KeysChanged comes from ExactTopology;
        // Strays, LeafOccupancy and RankImbalance from AdmissibleTopology,
        // naming the admissibility check the kept tree failed.
        // OutsideLiveSet: an occupied leaf is outside the live set of the
        // communication plan that would be reused (EmptyLeafPairs), from
        // migrate() and either policy of auto_maintain.
        enum class Reason
        {
            None,
            KeysChanged,
            Escaped,
            Strays,
            LeafOccupancy,
            RankImbalance,
            OutsideLiveSet
        };

        MaintenanceAction action = MaintenanceAction::Rebuild;
        Reason reason = Reason::None;
        // Size of the symmetric difference between the cell-key sets before
        // and after a fresh build; -1 when the path compares no key sets
        // (always under AdmissibleTopology).
        long long keys_changed = -1;
        // Particles that reach no existing leaf of the kept tree, from
        // TreeBuilder::rebin under AdmissibleTopology; -1 when not computed.
        long long strays = -1;
        // Largest leaf global particle count in the final tree.
        int max_leaf_count = 0;
        // Rank imbalance of the active partition_weight after the call: max
        // over ranks of (local particle count / mean) - 1 under
        // ParticleCount, of (owned leaves' P2P pair work / mean) - 1 under
        // NearFieldWork.
        double rank_imbalance = 0.0;
        int num_cells = 0;
        int num_leaves = 0;
        int num_empty_leaves = 0;
        // Occupied leaves outside the live set of the communication plan the
        // call would reuse; -1 when the call checked no plan for reuse.
        long long occupied_outside_live = -1;
        // Leaves outside the live set of the communication plan in force
        // after the call; 0 under EmptyLeafPairs::All.
        int num_pruned_leaves = 0;
    };

    // -----------------------------------------------------------------------
    // Constructor
    // -----------------------------------------------------------------------
    // softening: near-field Plummer softening length. Bounds the pairwise
    //   force for close encounters so a divergent acceleration cannot fling a
    //   particle out of the domain and degenerate the next tree build (an
    //   unsoftened run on a clustering system escapes the bounding box, forces
    //   a rebuild into a pathological tree, and corrupts the M2L exchange).
    //
    //   Pass softening >= 0 to set it explicitly (0 = unsoftened, opt-in).
    //   Pass softening < 0 (the DEFAULT) to auto-derive it from the particle
    //   distribution at setup() time as
    //       eps = SOFTENING_FACTOR * (V / N)^(1/3)
    //   i.e. a fraction of the mean inter-particle spacing, where V is the
    //   global bounding-box volume and N the total particle count. Computed
    //   once at the first setup() and held fixed thereafter (see README for
    //   the rationale and the future option to recompute per rebuild).
    Solver( MPI_Comm comm, const FmmConfig& cfg )
        : _comm( comm )
        , _replication_depth( cfg.replication_depth )
        , _builder( comm, cfg.ncrit, cfg.max_depth,
                    std::array<double, 6>{ cfg.xmin_tol, cfg.xmax_tol,
                                           cfg.ymin_tol, cfg.ymax_tol,
                                           cfg.zmin_tol, cfg.zmax_tol },
                    cfg.ncrit_tol, cfg.quantize_root_half_width,
                    cfg.tree_balance_max_level_delta, cfg.complete_octants )
        , _partitioner( comm, cfg.replication_depth, cfg.imbalance_tolerance )
        , _comm_plan( comm, cfg.mac_theta )
        , _upward( comm )
        , _downward( comm )
        , _p2p( comm )
        , _num_local( 0 )
        , _softening_input( cfg.softening )
        , _near_softening_factor( cfg.near_softening_factor )
        , _softening_initialized( false )
        , _ncrit( cfg.ncrit )
        , _maintain_policy( cfg.maintain_policy )
        , _max_leaf_occupancy_factor( cfg.max_leaf_occupancy_factor )
        , _rebalance_imbalance_tolerance( cfg.rebalance_imbalance_tolerance )
        , _partition_weight( cfg.partition_weight )
    {
        // Without complete octants a kept tree strays on about the first
        // evaluation, and the policy would silently rebalance every time.
        if ( cfg.maintain_policy == MaintainPolicy::AdmissibleTopology &&
             !cfg.complete_octants )
            throw std::invalid_argument(
                "Canopy::Solver: FmmConfig::maintain_policy "
                "AdmissibleTopology requires FmmConfig::complete_octants" );
        if ( !( cfg.max_leaf_occupancy_factor > 1.0 ) )
            throw std::invalid_argument(
                "Canopy::Solver: FmmConfig::max_leaf_occupancy_factor must be "
                "> 1, got " +
                std::to_string( cfg.max_leaf_occupancy_factor ) );
        if ( !( cfg.rebalance_imbalance_tolerance >= 0.0 ) )
            throw std::invalid_argument(
                "Canopy::Solver: FmmConfig::rebalance_imbalance_tolerance "
                "must be >= 0, got " +
                std::to_string( cfg.rebalance_imbalance_tolerance ) );
        // Without empty leaves there is nothing to prune.
        if ( cfg.empty_leaf_pairs == EmptyLeafPairs::NearOccupied &&
             !cfg.complete_octants )
            throw std::invalid_argument(
                "Canopy::Solver: FmmConfig::empty_leaf_pairs NearOccupied "
                "requires FmmConfig::complete_octants" );

        // Memory budget for the M2L operator table. Routed to the downward
        // sweep here rather than through setup(), beside the other two config
        // knobs a subsystem has to be told about; the sweep's own default
        // applies to a sweep driven directly by a test.
        _downward.set_m2l_op_table_byte_budget( cfg.m2l_op_table_byte_budget );

        // Column-count cap for the same table, routed here for the same
        // reason. Throws on a negative value rather than clamping it.
        _downward.set_m2l_op_count_cap( cfg.m2l_op_count_cap );

        // How the per-tree operator table is assembled; routed the same way.
        _downward.set_device_op_table_assembly( cfg.device_op_table_assembly );

        // How the communication plan is built; routed the same way.
        _comm_plan.set_indexed_build( cfg.indexed_comm_plan );
        _comm_plan.set_empty_leaf_pairs( cfg.empty_leaf_pairs );

        // How stage 3 of the interaction-list build de-duplicates M2L keys.
        _downward.set_dense_key_classify( cfg.dense_key_classify );

        // Explicit softening (including an explicit 0 for an unsoftened run):
        // apply it now. A negative value defers to the distribution-based
        // auto-softening computed in _full_setup().
        if ( cfg.softening >= 0.0 )
        {
            _p2p.set_softening( static_cast<Scalar>( cfg.softening ) );
            // Widen the near-field so the unsoftened multipole far-field stays
            // accurate (M2L only beyond factor*eps; closer pairs use softened
            // P2P).
            _comm_plan.set_near_softening( cfg.softening,
                                           _near_softening_factor );
            // ...and tell the sweeps, so a basis whose M2L operators or
            // auxiliary tables depend on the kernel builds them for THIS
            // softening. One number reaches all four subsystems, as a LENGTH
            // (P2P squares it into eps^2 itself), so they cannot disagree
            // about the convention. See _push_m2l_kernel_params.
            _push_m2l_kernel_params( cfg.softening );
            _softening_initialized = true;
        }
    }

    // -----------------------------------------------------------------------
    // setup(): one-time pipeline initialization.
    //
    //   build → partition → build → sort_by_leaf → comm_plan.build
    //   → upward.setup → downward.setup → p2p.setup
    //
    // After setup() the AoSoA has been permuted (particles grouped by leaf)
    // and migrated to its owning rank. The caller's num_local_particles is
    // the count BEFORE migration.
    // -----------------------------------------------------------------------
    template <int PositionIdx, int ChargeIdx, class AoSoA>
    void setup( AoSoA& particles, int num_local_particles_before )
    {
        _full_setup<PositionIdx, ChargeIdx>( particles,
                                             num_local_particles_before );
        _fill_report( MaintenanceAction::Rebuild,
                      MaintenanceReport::Reason::None, -1 );
    }

    // -----------------------------------------------------------------------
    // solve(): one FMM + P2P evaluation against the current particle state.
    // Outputs are accumulated into internally-owned views (zeroed first).
    // -----------------------------------------------------------------------
    template <int PositionIdx, int ChargeIdx, class AoSoA>
    void solve( AoSoA& particles, bool compute_gradient )
    {
        auto positions = Cabana::slice<PositionIdx>( particles );
        auto charges = Cabana::slice<ChargeIdx>( particles );

        // Resize/zero output views to current local count
        if ( static_cast<int>( _potential.extent( 0 ) ) != _num_local )
            _potential = potential_view_type( "fmm_potential", _num_local );
        Kokkos::deep_copy( _potential, Scalar( 0 ) );

        if ( compute_gradient )
        {
            if ( static_cast<int>( _gradient.extent( 0 ) ) != _num_local )
                _gradient = gradient_view_type( "fmm_gradient", _num_local );
            Kokkos::deep_copy( _gradient, Scalar( 0 ) );
        }
        else if ( _gradient.extent( 0 ) != 0 )
        {
            _gradient = gradient_view_type( "fmm_gradient", 0 );
        }

        // Only complete-octant trees have empty cells to skip.
        if ( _builder.complete_octants() )
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_SOLVE_CELL_OCCUPANCY );
            _occupancy.update( _builder.cells() );
            _downward.set_cell_occupancy( _occupancy );
            _p2p.set_cell_occupancy( _occupancy );
        }

        double _t0 = CANOPY_WTIME();
        _upward.execute( charges, positions, _comm_plan );
        double _t_up = CANOPY_WTIME() - _t0;

        _t0 = CANOPY_WTIME();
        _downward.execute( _upward.multipoles(), positions, _potential,
                           _gradient, compute_gradient, _comm_plan );
        double _t_dn = CANOPY_WTIME() - _t0;

        _t0 = CANOPY_WTIME();
        _p2p.execute( positions, charges, _potential, _gradient,
                      compute_gradient );
        double _t_p2p = CANOPY_WTIME() - _t0;

        CANOPY_PRINT_SOLVE_BREAKDOWN( _comm, _t_up, _t_dn, _t_p2p );
    }

    // -----------------------------------------------------------------------
    // migrate(): cheapest maintenance. Tree topology assumed unchanged;
    // only particle positions shifted (possibly across ranks).
    //
    //   build → redistribute → rebin → sort_by_leaf
    //   → upward.setup → downward.setup → p2p.setup
    //
    // comm_plan is reused when topology is confirmed stable. If build()
    // detects a topology change (bounding-box drift can shift cell
    // boundaries past nearby particles), falls back to
    // _finish_topology_change so the comm_plan is rebuilt before the
    // next solve.
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    RedistributeResult migrate( AoSoA& particles )
    {
        CANOPY_RESET_TIMERS();
        RedistributeResult result{};
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MIGRATE_TOTAL );

            // Snapshot the current cell-key set before rebuilding the tree.
            std::unordered_set<MortonKey> old_keys;
            old_keys.reserve( _builder.cells().size() );
            for ( const auto& c : _builder.cells() )
                old_keys.insert( c.key );

            // Rebuild tree from current positions (also recomputes bounding box).
            { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
              auto positions = Cabana::slice<PositionIdx>( particles );
              _builder.build( positions, _num_local ); }

            // If the topology changed the existing comm_plan is invalid.
            // Fall back to the full topology-change path so it is rebuilt.
            // So it is too when an occupied leaf is outside its live set.
            const long long k_changed = _count_key_changes( old_keys );
            const long long outside =
                k_changed > 0
                    ? -1
                    : _comm_plan.occupied_leaves_outside_live( _builder.cells() );

            if ( k_changed > 0 || outside > 0 )
            {
                _finish_topology_change<PositionIdx>( particles );
                result = RedistributeResult{ 0, 0, _num_local };
                _fill_report( MaintenanceAction::Rebalance,
                              k_changed > 0
                                  ? MaintenanceReport::Reason::KeysChanged
                                  : MaintenanceReport::Reason::OutsideLiveSet,
                              k_changed, -1, outside );
            }
            else
            {
                { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REDISTRIBUTE );
                  result = _partitioner.redistribute( _builder, particles,
                                                      _num_local ); }
                _num_local = _partitioner.num_local_particles();
                _finish_topology_stable<PositionIdx>( particles );
                _fill_report( MaintenanceAction::Migrate,
                              MaintenanceReport::Reason::None, 0, -1,
                              outside );
            }
        } // TIMER_MIGRATE_TOTAL destructs here
        CANOPY_PRINT_MIGRATE_TIMERS( _comm );
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
        return result;
    }

    // -----------------------------------------------------------------------
    // rebalance(): moderate maintenance. Tree topology may change
    // (refine / coarsen) but bounding box still valid.
    //
    //   build → repartition → rebin → sort_by_leaf
    //   → comm_plan.build → upward.setup → downward.setup → p2p.setup
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void rebalance( AoSoA& particles )
    {
        // Full rebuild of the global tree from current positions.
        // Cheaper paths (TreeBuilder::update) can be substituted later
        // once stable — rebalance still saves work over rebuild() because
        // the partition step is a re-partition (ParMETIS AdaptiveRepart from
        // the current owners) rather than the initial partition.
        CANOPY_RESET_TIMERS();
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REBALANCE_TOTAL );
            { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
              auto positions = Cabana::slice<PositionIdx>( particles );
              _builder.build( positions, _num_local ); }
            _finish_topology_change<PositionIdx>( particles );
        } // TIMER_REBALANCE_TOTAL destructs here
        _fill_report( MaintenanceAction::Rebalance,
                      MaintenanceReport::Reason::None, -1 );
        CANOPY_PRINT_REBALANCE_TIMERS( _comm );
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
    }

    // -----------------------------------------------------------------------
    // rebuild(): heavy maintenance. Full do-over (e.g. particles escaped
    // the bounding box).
    //
    //   build → partition → build → sort_by_leaf → comm_plan.build
    //   → upward.setup → downward.setup → p2p.setup
    // -----------------------------------------------------------------------
    template <int PositionIdx, int ChargeIdx, class AoSoA>
    void rebuild( AoSoA& particles )
    {
        _full_setup<PositionIdx, ChargeIdx>( particles, _num_local );
        _fill_report( MaintenanceAction::Rebuild,
                      MaintenanceReport::Reason::None, -1 );
    }

    // -----------------------------------------------------------------------
    // auto_maintain(): pick the cheapest valid maintenance flow based on
    // the current particle state, and run it.
    //
    // Both policies first check for escape: any particle outside the
    // bounding box → Rebuild (full setup).
    //
    // MaintainPolicy::ExactTopology:
    //   - the cell-key set of a fresh build differs from the current one
    //     → Rebalance (repartition, communication plan, setups);
    //   - an occupied leaf of the fresh build is outside the communication
    //     plan's live set → Rebalance (OutsideLiveSet);
    //   - otherwise → Migrate (redistribute, communication plan and device
    //     interaction list reused).
    //
    // MaintainPolicy::AdmissibleTopology keeps the current tree and does no
    // build() unless it rebalances:
    //   - TreeBuilder::rebin bins the particles into the current cells;
    //     strays > 0 → Rebalance (Strays), or a leaf holding more than
    //     max_leaf_occupancy_factor * ncrit → Rebalance (LeafOccupancy), or
    //     an occupied leaf outside the communication plan's live set
    //     → Rebalance (OutsideLiveSet);
    //   - redistribute to the current owners and rebin again; a rank
    //     imbalance of the active partition_weight (particle count, or
    //     near-field pair work) above rebalance_imbalance_tolerance
    //     → Rebalance (RankImbalance);
    //   - otherwise → Migrate: sort by leaf and the sweep setups, with the
    //     communication plan and the device interaction list kept.
    //   A Rebalance here is a fresh build() followed by the same path as
    //   ExactTopology's Rebalance.
    //
    // Every decision is made from replicated or all-reduced values (the cell
    // list is identical on every rank; rebin's results and the imbalance are
    // all-reduced), so every rank takes the same branch and makes the same
    // collectives.
    // -----------------------------------------------------------------------
    template <int PositionIdx, int ChargeIdx, class AoSoA>
    MaintenanceAction auto_maintain( AoSoA& particles )
    {
        // Ensure any pending device writes to particle positions
        // (e.g. from integrate_particles) are visible before we read
        // them on the host or feed them back into the builder. On
        // unified-memory APUs (MI300A) this fence is required for
        // correctness, not just timing.
        bool escaped = false;
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_REBUILD_CHECK );
            Kokkos::fence( "auto_maintain: pre-positions" );
            auto positions = Cabana::slice<PositionIdx>( particles );
            escaped = _builder.needs_rebuild( positions, _num_local );
        }

        // 1) Bounding-box escape ⇒ full rebuild.
        {
            if ( escaped )
            {
                _full_setup<PositionIdx, ChargeIdx>( particles, _num_local );
                _fill_report( MaintenanceAction::Rebuild,
                              MaintenanceReport::Reason::Escaped, -1 );
#if defined( CANOPY_ENABLE_PROFILING )
                {
                    int _diag_rank = 0;
                    MPI_Comm_rank( MPI_COMM_WORLD, &_diag_rank );
                    if ( _diag_rank == 0 &&
                         Profiling::reporting_enabled() )
                        std::fprintf(
                            stderr,
                            "[Canopy diag] auto_maintain k_changed=NA "
                            "N_total=%zu action=Rebuild\n",
                            _builder.cells().size() );
                }
#endif
                return MaintenanceAction::Rebuild;
            }
        }

        if ( _maintain_policy == MaintainPolicy::AdmissibleTopology )
            return _auto_maintain_admissible<PositionIdx>( particles );

        // Snapshot the current global cell-key set, then rebuild the tree
        // from current positions and compare. The cell list is identical on
        // every rank, so the comparison is deterministic.
        std::unordered_set<MortonKey> old_keys;
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_KEY_SNAPSHOT );
            old_keys.reserve( _builder.cells().size() );
            for ( const auto& c : _builder.cells() )
                old_keys.insert( c.key );
        }

        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_COMPARE_BUILD );
            auto positions = Cabana::slice<PositionIdx>( particles );
            _builder.build( positions, _num_local );
        }

        // Size of the symmetric difference of the two key sets; N_total, the
        // larger set's size, is for the diagnostic line.
        long long k_changed_ll = 0;
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_KEY_DIFF );
            k_changed_ll = _count_key_changes( old_keys );
        }
        const size_t k_changed = static_cast<size_t>( k_changed_ll );
        const bool topology_changed = ( k_changed > 0 );
        // The reused plan must keep every occupied leaf's pairs.
        const long long outside =
            topology_changed
                ? -1
                : _comm_plan.occupied_leaves_outside_live( _builder.cells() );
#if defined( CANOPY_ENABLE_PROFILING )
        const size_t n_new = _builder.cells().size();
        const size_t n_old = old_keys.size();
        const size_t N_total = ( n_new > n_old ) ? n_new : n_old;
#endif

        if ( topology_changed || outside > 0 )
        {
            // 2) Topology changed, or the plan has no pairs for an occupied
            //    leaf ⇒ full rebalance (repartition + comm_plan rebuild +
            //    setups). _builder.build() already happened above.
            _finish_topology_change<PositionIdx>( particles );
            _fill_report( MaintenanceAction::Rebalance,
                          topology_changed
                              ? MaintenanceReport::Reason::KeysChanged
                              : MaintenanceReport::Reason::OutsideLiveSet,
                          k_changed_ll, -1, outside );
#if defined( CANOPY_ENABLE_PROFILING )
            {
                int _diag_rank = 0;
                MPI_Comm_rank( MPI_COMM_WORLD, &_diag_rank );
                if ( _diag_rank == 0 && Profiling::reporting_enabled() )
                    std::fprintf(
                        stderr,
                        "[Canopy diag] auto_maintain k_changed=%zu "
                        "N_total=%zu action=Rebalance\n",
                        k_changed, N_total );
            }
#endif
            return MaintenanceAction::Rebalance;
        }

        // 3) Topology stable ⇒ cheap migrate path (reuse comm_plan).
        //    _builder is already freshly built; redistribute uses its keys.
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REDISTRIBUTE );
            RedistributeResult rr =
                _partitioner.redistribute( _builder, particles, _num_local );
            (void)rr;
        }
        _num_local = _partitioner.num_local_particles();
        _finish_topology_stable<PositionIdx>( particles );
        _fill_report( MaintenanceAction::Migrate,
                      MaintenanceReport::Reason::None, 0, -1, outside );
#if defined( CANOPY_ENABLE_PROFILING )
        {
            int _diag_rank = 0;
            MPI_Comm_rank( MPI_COMM_WORLD, &_diag_rank );
            if ( _diag_rank == 0 && Profiling::reporting_enabled() )
                std::fprintf(
                    stderr,
                    "[Canopy diag] auto_maintain k_changed=%zu "
                    "N_total=%zu action=Migrate\n",
                    k_changed, N_total );
        }
#endif
        return MaintenanceAction::Migrate;
    }


    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------
    int num_local_particles() const { return _num_local; }

    // Report of the last setup(), migrate(), rebalance(), rebuild() or
    // auto_maintain(). Identical on every rank.
    const MaintenanceReport& last_maintenance() const { return _report; }

    const potential_view_type& potential() const { return _potential; }
    const gradient_view_type& gradient() const { return _gradient; }

    // Read-only access to internal sweep stages, primarily for tests and
    // diagnostics (e.g. asserting that the M2L bin-edge fallback path was
    // exercised). Not part of the supported runtime API.
    const upward_type& upward() const { return _upward; }
    const downward_type& downward() const { return _downward; }
    const p2p_type& p2p() const { return _p2p; }

    const builder_type& builder() const { return _builder; }
    const partitioner_type& partitioner() const { return _partitioner; }
    const comm_plan_type& comm_plan() const { return _comm_plan; }
    // The occupancy solve() hands to DownwardSweep and P2P (complete-octant
    // trees only; generation 0 until the first such solve).
    const CellOccupancy<memory_space>& cell_occupancy() const
    {
        return _occupancy;
    }

  private:
    // Size of the symmetric difference between `old_keys` and the current
    // cell-key set. One hash lookup per current cell.
    long long
    _count_key_changes( const std::unordered_set<MortonKey>& old_keys ) const
    {
        const long long n_new =
            static_cast<long long>( _builder.cells().size() );
        const long long n_old = static_cast<long long>( old_keys.size() );
        long long in_new_not_old = 0;
        for ( const auto& c : _builder.cells() )
            if ( old_keys.find( c.key ) == old_keys.end() )
                ++in_new_not_old;
        const long long matched = n_new - in_new_not_old;
        return ( n_new - matched ) + ( n_old - matched );
    }

    // Rank imbalance of the active partition_weight. ParticleCount: max over
    // ranks of (local particle count / mean) - 1, the global count being the
    // sum of the leaves' global_count; one MPI_Allreduce. NearFieldWork: max
    // over ranks of (local work / mean) - 1, the local work being the sum of
    // the non-negative p2p_leaf_work entries (the owned leaves of the plan in
    // force, at the current counts); one MPI_Allgather. 0 when the global
    // total is 0. Collective.
    double _rank_imbalance() const
    {
        int nprocs = 1;
        if ( _partition_weight == PartitionWeight::NearFieldWork )
        {
            long long local = 0;
            for ( const std::int64_t w :
                  _comm_plan.p2p_leaf_work( _builder.cells() ) )
                if ( w > 0 )
                    local += w;
            MPI_Comm_size( _comm, &nprocs );
            std::vector<long long> all( nprocs, 0 );
            MPI_Allgather( &local, 1, MPI_LONG_LONG, all.data(), 1,
                           MPI_LONG_LONG, _comm );
            long long max_w = 0;
            long long sum_w = 0;
            for ( const long long w : all )
            {
                max_w = std::max( max_w, w );
                sum_w += w;
            }
            return sum_w > 0 ? static_cast<double>( max_w ) * nprocs /
                                       static_cast<double>( sum_w ) -
                                   1.0
                             : 0.0;
        }
        long long n_global = 0;
        for ( const auto& c : _builder.cells() )
            if ( c.is_leaf )
                n_global += c.global_count;
        MPI_Comm_size( _comm, &nprocs );
        int max_local = 0;
        MPI_Allreduce( &_num_local, &max_local, 1, MPI_INT, MPI_MAX, _comm );
        return n_global > 0 ? static_cast<double>( max_local ) * nprocs /
                                      static_cast<double>( n_global ) -
                                  1.0
                            : 0.0;
    }

    // Fill _report from the current tree, communication plan and particle
    // counts. Collective: _rank_imbalance's one collective.
    void _fill_report( MaintenanceAction action,
                       typename MaintenanceReport::Reason reason,
                       long long keys_changed, long long strays = -1,
                       long long occupied_outside_live = -1 )
    {
        MaintenanceReport r;
        r.action = action;
        r.reason = reason;
        r.keys_changed = keys_changed;
        r.strays = strays;
        r.occupied_outside_live = occupied_outside_live;
        r.num_pruned_leaves = _comm_plan.num_pruned_leaves();
        for ( const auto& c : _builder.cells() )
        {
            ++r.num_cells;
            if ( !c.is_leaf )
                continue;
            ++r.num_leaves;
            if ( c.global_count == 0 )
                ++r.num_empty_leaves;
            if ( c.global_count > r.max_leaf_count )
                r.max_leaf_count = c.global_count;
        }
        r.rank_imbalance = _rank_imbalance();
        _report = r;
    }

    // TreeBuilder::rebin of the local particles into the current cells.
    // Collective.
    template <int PositionIdx, class AoSoA>
    RebinResult _rebin( AoSoA& particles )
    {
        CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_REBIN );
        auto positions = Cabana::slice<PositionIdx>( particles );
        return _builder.rebin( positions, _num_local );
    }

    // -----------------------------------------------------------------------
    // _auto_maintain_admissible: auto_maintain under
    // MaintainPolicy::AdmissibleTopology, after the escape check. See
    // auto_maintain's comment for the decision rule.
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    MaintenanceAction _auto_maintain_admissible( AoSoA& particles )
    {
        using Reason = typename MaintenanceReport::Reason;
        Reason reason = Reason::None;
        RebinResult rebinned{};
        double imbalance = 0.0;
        long long outside = -1;
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_ADMISSIBILITY );
            rebinned = _rebin<PositionIdx>( particles );
            if ( rebinned.strays > 0 )
                reason = Reason::Strays;
            else if ( rebinned.max_leaf_count >
                      _max_leaf_occupancy_factor * _ncrit )
                reason = Reason::LeafOccupancy;
            else if ( ( outside = _comm_plan.occupied_leaves_outside_live(
                            _builder.cells() ) ) > 0 )
                reason = Reason::OutsideLiveSet;
            else
            {
                { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REDISTRIBUTE );
                  _partitioner.redistribute( _builder, particles,
                                             _num_local ); }
                _num_local = _partitioner.num_local_particles();
                // Positions are unchanged, so this re-bin finds what the
                // first did; it re-keys the redistributed local particles.
                _rebin<PositionIdx>( particles );
                imbalance = _rank_imbalance();
                if ( imbalance > _rebalance_imbalance_tolerance )
                    reason = Reason::RankImbalance;
            }
        }

        const MaintenanceAction action = reason == Reason::None
                                             ? MaintenanceAction::Migrate
                                             : MaintenanceAction::Rebalance;
        if ( action == MaintenanceAction::Rebalance )
        {
            // rebin has overwritten global_count and particle_keys(), so the
            // rejected tree is replaced before anything reads it.
            { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
              auto positions = Cabana::slice<PositionIdx>( particles );
              _builder.build( positions, _num_local ); }
            _finish_topology_change<PositionIdx>( particles );
        }
        else
        {
            _sort_and_refresh_kept<PositionIdx>( particles );
        }
        _fill_report( action, reason, -1, rebinned.strays, outside );
#if defined( CANOPY_ENABLE_PROFILING )
        {
            int _diag_rank = 0;
            MPI_Comm_rank( _comm, &_diag_rank );
            if ( _diag_rank == 0 && Profiling::reporting_enabled() )
                std::fprintf(
                    stderr,
                    "[Canopy diag] auto_maintain policy=Admissible "
                    "strays=%lld max_leaf=%d outside_live=%lld imbalance=%g "
                    "action=%s\n",
                    rebinned.strays, rebinned.max_leaf_count, outside,
                    imbalance,
                    action == MaintenanceAction::Migrate ? "Migrate"
                                                         : "Rebalance" );
        }
#endif
        return action;
    }

    // -----------------------------------------------------------------------
    // _full_setup: shared body for setup() and rebuild()
    // -----------------------------------------------------------------------
    template <int PositionIdx, int ChargeIdx, class AoSoA>
    void _full_setup( AoSoA& particles, int num_local_before )
    {
        CANOPY_RESET_TIMERS();
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SETUP_TOTAL );

            // Step 1: initial tree build on caller-provided distribution
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
                auto positions = Cabana::slice<PositionIdx>( particles );
                _builder.build( positions, num_local_before );
            }

            // Step 2: partition (migrates particles across ranks)
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_PARTITION );
                _partitioner.partition( _builder, particles, num_local_before );
            }
            _num_local = _partitioner.num_local_particles();

            // Step 3: rebuild for migrated particles (accumulated into
            // TIMER_BUILDER_BUILD via += in the registry)
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
                auto positions = Cabana::slice<PositionIdx>( particles );
                _builder.build( positions, _num_local );
            }

            // Step 4: sort AoSoA by leaf. The partitioner also permutes
            // builder.particle_keys() in place to match the new AoSoA order,
            // so no follow-up _builder.build() is needed.
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SORT_BY_LEAF );
                _partitioner.sort_particles_by_leaf( _builder, particles );
            }

            // Step 5b: refresh ownership against the FINAL tree using the
            // cell assignment cached from step 2's partition_cells. At scale
            // (~4e8 particles) the post-migration build can produce a tree
            // with substantially fewer cells than the pre-partition build
            // (see MI300A investigation: 4.2M -> 867k). Without this
            // refresh, cell_owner_map (populated against the larger
            // pre-partition tree) is stale relative to the final cells
            // passed to comm_plan.build, which silently produces a
            // phantom-send M2M plan and an MPI_ERR_TRUNCATE later in the
            // upward sweep.
            //
            // This refresh does not re-partition: cells of step 2's tree
            // keep their partitioned owners; a leaf that wasn't in it is
            // voted on by local particle keys, and an internal cell that
            // wasn't by the vote rule. Setup re-partitions only in step 6b
            // (NearFieldWork, more than one rank).
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_PARTITION );
                _partitioner.refresh_ownership_for_current_tree(
                    _builder, particles );
            }

            // Distribution-based default softening (no-op if the caller passed
            // an explicit softening, or after the first auto computation). The
            // global bounding box and total particle count are available now
            // that the tree is built.
            _init_auto_softening();

            // Step 6: communication plan
            {
                CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_COMM_PLAN_BUILD );
                _comm_plan.build( _builder.cells(), _partitioner.ownership(),
                                  _partitioner.cell_owner_map(),
                                  _replication_depth );
            }
            // Tree topology and comm plan just changed; the cached M2L
            // interaction list must be rebuilt on the next solve.
            _downward.invalidate_interaction_list();

            // Step 6b: under NearFieldWork on more than one rank, one work
            // repartition from the plan just built, which describes this
            // tree. Step 2 cannot weight by work: there is no plan for its
            // tree, and on rebuild() the plan in force belongs to another
            // root box. The cost is a second partition, migration and plan
            // build per setup()/rebuild(); without it a kept tree
            // (AdmissibleTopology) stays balanced by particle count until its
            // first topology change. The rank count is the same on every
            // rank, so every rank takes the same branch.
            int nprocs = 1;
            MPI_Comm_size( _comm, &nprocs );
            if ( _partition_weight == PartitionWeight::NearFieldWork &&
                 nprocs > 1 )
            {
                {
                    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_PARTITION );
                    _partitioner.repartition(
                        _builder, particles, _num_local,
                        _comm_plan.p2p_leaf_work( _builder.cells() ) );
                }
                _num_local = _partitioner.num_local_particles();
                {
                    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
                    _rekey_migrated<PositionIdx>( particles );
                }
                {
                    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SORT_BY_LEAF );
                    _partitioner.sort_particles_by_leaf( _builder, particles );
                }
                {
                    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_PARTITION );
                    _partitioner.refresh_ownership_for_current_tree(
                        _builder, particles );
                }
                {
                    CANOPY_SCOPED_TIMER(
                        Canopy::Profiling::TIMER_COMM_PLAN_BUILD );
                    _comm_plan.build( _builder.cells(),
                                      _partitioner.ownership(),
                                      _partitioner.cell_owner_map(),
                                      _replication_depth );
                }
                _downward.invalidate_interaction_list();
            }

            // Step 7: setup sweeps and P2P (not individually timed)
            _upward.setup( _builder.cells(), _partitioner.cell_owner_map(),
                           _builder.particle_keys(), _num_local );
            _push_root_half_width();
            _downward.setup( _upward, _num_local, TopologyChange::Changed );
            _p2p.setup( _builder, _partitioner, _comm_plan );

        } // TIMER_SETUP_TOTAL destructs here
        CANOPY_PRINT_SETUP_TIMERS( _comm );
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
    }

    // -----------------------------------------------------------------------
    // _finish_topology_change: complete a maintenance flow that has
    // already changed (or rebuilt) the tree topology. Picks up at the
    // repartition step and runs through all setups including a fresh
    // comm_plan build.
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void _finish_topology_change( AoSoA& particles )
    {
        // Under NearFieldWork the plan in force is the previous tree's; its
        // neighbour lists give the surviving leaves' work (p2p_leaf_work).
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REPARTITION );
          if ( _partition_weight == PartitionWeight::NearFieldWork )
              _partitioner.repartition(
                  _builder, particles, _num_local,
                  _comm_plan.p2p_leaf_work( _builder.cells() ) );
          else
              _partitioner.repartition( _builder, particles, _num_local ); }
        _num_local = _partitioner.num_local_particles();

        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
          _rekey_migrated<PositionIdx>( particles ); }

        // sort_particles_by_leaf permutes builder.particle_keys() in place,
        // so a follow-up _builder.build() is unnecessary here.
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SORT_BY_LEAF );
          _partitioner.sort_particles_by_leaf( _builder, particles ); }

        // Refresh ownership against the FINAL tree using cached leaf
        // assignment. See bug 1 note in _full_setup.
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_REPARTITION );
          _partitioner.refresh_ownership_for_current_tree(
              _builder, particles ); }

        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_COMM_PLAN_BUILD );
          _comm_plan.build( _builder.cells(), _partitioner.ownership(),
                            _partitioner.cell_owner_map(), _replication_depth ); }
        // Tree topology and comm plan just changed; invalidate the cache.
        _downward.invalidate_interaction_list();

        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_SWEEP_SETUP );
            Kokkos::fence( "_finish_topology_change: pre-setup" );
            _upward.setup( _builder.cells(), _partitioner.cell_owner_map(),
                           _builder.particle_keys(), _num_local );
            _push_root_half_width();
            _downward.setup( _upward, _num_local, TopologyChange::Changed );
            _p2p.setup( _builder, _partitioner, _comm_plan );
        }
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
    }

    // -----------------------------------------------------------------------
    // _finish_topology_stable: complete a migrate flow. Tree topology is
    // assumed unchanged so comm_plan and the device interaction list are
    // reused; callers first check occupied_leaves_outside_live. _num_local
    // must already reflect the post-migration particle count.
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void _finish_topology_stable( AoSoA& particles )
    {
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_BUILDER_BUILD );
          _rekey_migrated<PositionIdx>( particles ); }

        _sort_and_setup_kept<PositionIdx>( particles );
    }

    // -----------------------------------------------------------------------
    // _rekey_migrated: recompute the leaf key of every local particle after
    // repartition or redistribute. Precondition: the cell list was built from
    // the same global particle set, and only rank ownership changed since.
    // build() pads the root box, so rebin finds no strays here; if it ever
    // does, build() re-keys instead. Collective: both branches are decided by
    // global values. Throws std::logic_error if the leaf total plus strays differs
    // from the total before.
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void _rekey_migrated( AoSoA& particles )
    {
        auto leaf_total = [this]() {
            long long n = 0;
            for ( const auto& c : _builder.cells() )
                if ( c.is_leaf )
                    n += c.global_count;
            return n;
        };
        const long long before = leaf_total();
        auto positions = Cabana::slice<PositionIdx>( particles );
        const RebinResult r = _builder.rebin( positions, _num_local );
        const long long after = leaf_total();
        if ( after + r.strays != before )
            throw std::logic_error(
                "Canopy::Solver::_rekey_migrated: leaf total before=" +
                std::to_string( before ) + " after=" + std::to_string( after ) +
                " strays=" + std::to_string( r.strays ) +
                "; the migration lost or duplicated particles" );
        if ( r.strays > 0 )
        {
            _builder.build( positions, _num_local );
#if defined( CANOPY_ENABLE_PROFILING )
            int _diag_rank = 0;
            MPI_Comm_rank( _comm, &_diag_rank );
            if ( _diag_rank == 0 && Profiling::reporting_enabled() )
                std::fprintf( stderr,
                              "[Canopy diag] rekey fallback strays=%lld\n",
                              r.strays );
#endif
        }
    }

    // -----------------------------------------------------------------------
    // _sort_and_setup_kept: sort by leaf and set up the sweeps and P2P on a
    // cell list, ownership and communication plan that are those the device
    // interaction list was built against; the list is kept. The particle
    // keys must match the current cells (from build() or rebin()).
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void _sort_and_setup_kept( AoSoA& particles )
    {
        // sort_particles_by_leaf permutes builder.particle_keys() in place,
        // so a follow-up _builder.build() is unnecessary here.
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SORT_BY_LEAF );
          _partitioner.sort_particles_by_leaf( _builder, particles ); }

        // Reuse existing comm_plan (topology unchanged).
        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_SWEEP_SETUP );
            Kokkos::fence( "_sort_and_setup_kept: pre-setup" );
            _upward.setup( _builder.cells(), _partitioner.cell_owner_map(),
                           _builder.particle_keys(), _num_local );
            _push_root_half_width();
            _downward.setup( _upward, _num_local, TopologyChange::None );
            _p2p.setup( _builder, _partitioner, _comm_plan );
        }
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
    }

    // -----------------------------------------------------------------------
    // _sort_and_refresh_kept: sort by leaf and refresh only the particle-
    // dependent state of the sweeps and P2P. Precondition: no build() since
    // the last full setup, so the cells, centres, ownership, communication
    // plan and root are those the setups saw, and the particle keys come
    // from a rebin() with no stray (every key names a leaf).
    // -----------------------------------------------------------------------
    template <int PositionIdx, class AoSoA>
    void _sort_and_refresh_kept( AoSoA& particles )
    {
        { CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_SORT_BY_LEAF );
          _partitioner.sort_particles_by_leaf( _builder, particles ); }

        {
            CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_MAINT_SWEEP_SETUP );
            Kokkos::fence( "_sort_and_refresh_kept: pre-refresh" );
            _upward.refresh_particles( _partitioner.particle_leaf_cell_idx(),
                                       _num_local );
            _downward.refresh_particles( _upward, _num_local );
            _p2p.refresh_particles( _partitioner );
        }
        CANOPY_PRINT_COMMPLAN_TIMERS( _comm );
    }

    // -----------------------------------------------------------------------
    // Members
    // -----------------------------------------------------------------------
    MPI_Comm _comm;
    int _replication_depth;

    builder_type _builder;
    partitioner_type _partitioner;
    comm_plan_type _comm_plan;
    upward_type _upward;
    downward_type _downward;
    p2p_type _p2p;

    // Cell occupancy of the current tree, shared by _downward and _p2p.
    CellOccupancy<memory_space> _occupancy;

    int _num_local;

    MaintenanceReport _report;

    // Softening configuration. _softening_input < 0 selects distribution-based
    // auto-softening (computed once in _full_setup); >= 0 is an explicit value.
    // _softening_initialized guards the one-shot auto computation so it is
    // fixed at the first setup() and not recomputed on later rebuilds.
    double _softening_input;
    // Multiple of the softening length below which pairs use softened P2P
    // instead of the unsoftened multipole M2L. From FmmConfig.
    double _near_softening_factor;
    bool _softening_initialized;

    // auto_maintain policy and its AdmissibleTopology thresholds; FmmConfig.
    int _ncrit;
    MaintainPolicy _maintain_policy;
    double _max_leaf_occupancy_factor;
    double _rebalance_imbalance_tolerance;
    // Constraint 0 of every repartition and the measure of _rank_imbalance;
    // FmmConfig::partition_weight.
    PartitionWeight _partition_weight;
    // Fraction of the mean inter-particle spacing used as the auto-softening
    // length. 0.1 is a standard collisionless-N-body choice and matches the
    // smallest softening empirically observed to keep the clustering test
    // stable on MI300A.
    static constexpr double SOFTENING_FACTOR = 0.1;

    // Hand the effective softening to both sweeps as M2LKernelParams.
    //
    // `eps` is a LENGTH and the kernel's Plummer parameter is eps^2; the whole
    // units statement is on M2LKernelParams (Canopy_FarFieldContract.hpp).
    // This is the same number _p2p and _comm_plan are given, deliberately: a
    // basis that squares it gets exactly the b the near field uses.
    //
    // BOTH SWEEPS, because UpwardSweep builds the device auxiliary tables that
    // DownwardSweep then borrows, while DownwardSweep builds its own host ones
    // for the operator table. For a basis whose tables depend on the kernel,
    // setting one and not the other would put two different tables in one
    // solve.
    //
    // Called at the two places the softening is decided and nowhere else: the
    // constructor's explicit branch, and _init_auto_softening for the deferred
    // one. Both precede every _upward.setup / _downward.setup, and therefore
    // every table build. The downward setter is a no-op on an unchanged value,
    // so nothing here dirties the interaction list or empties the operator
    // cache twice.
    void _push_m2l_kernel_params( double eps )
    {
        M2LKernelParams params;
        params.softening = eps;
        _upward.set_m2l_kernel_params( params );
        _downward.set_m2l_kernel_params( params );
    }

    // Hand the current root half-width to the downward sweep, which turns it
    // into the per-level unit lengths its operator builder is given
    // (unit_w[d] = w_root / 2^d).
    //
    // The width the root cell was BUILT at, read from the builder and never
    // re-derived from root_box(): with quantize_root_half_width the root cell
    // is wider than the box, and a sweep told the box's width would build
    // every column at the wrong scale (tree-opt.md R4).
    //
    // Called immediately before each _downward.setup(), because the width is
    // recomputed by every _builder.build() and so can move on any of the three
    // setup flows. The setter is a no-op on an unchanged value and empties the
    // operator cache only for a basis that declares key_needs_level, so a
    // drifting box does not defeat the cache for a basis whose operators are
    // scale-normalized, and a quantized width that stays in one octave does
    // not defeat it for any basis.
    void _push_root_half_width()
    {
        _downward.set_root_half_width( _builder.root_half_width() );
    }

    // Derive and apply the auto-softening length from the current global
    // bounding box and total particle count. No-op once softening has been
    // set (explicit value, or a prior auto computation).
    void _init_auto_softening()
    {
        if ( _softening_initialized )
            return;

        const auto& box = _builder.root_box();
        double volume = 1.0;
        for ( int d = 0; d < 3; d++ )
            volume *= ( box.max[d] - box.min[d] );

        long long n_total = 0;
        for ( const auto& c : _builder.cells() )
            if ( c.key == ROOT_KEY )
            {
                n_total = static_cast<long long>( c.global_count );
                break;
            }

        double eps = 0.0;
        if ( n_total > 0 && volume > 0.0 )
            eps = SOFTENING_FACTOR *
                  std::cbrt( volume / static_cast<double>( n_total ) );

        _p2p.set_softening( static_cast<Scalar>( eps ) );
        _comm_plan.set_near_softening( eps, _near_softening_factor );
        // The EFFECTIVE softening, which is what the operator builder must
        // see: the configured value was negative and this is the length
        // actually in force. _full_setup calls this before _upward.setup and
        // _downward.setup, so it precedes every table build.
        _push_m2l_kernel_params( eps );
        _softening_initialized = true;

        int rank = 0;
        MPI_Comm_rank( _comm, &rank );
        if ( rank == 0 )
            std::printf( "[Canopy] auto softening eps=%.6g "
                         "(factor=%.3g, N=%lld, bbox_volume=%.6g)\n",
                         eps, SOFTENING_FACTOR, n_total, volume );
    }

    potential_view_type _potential;
    gradient_view_type _gradient;
};

template <class MemorySpace, class ExecutionSpace, class Scalar = double,
          int P_ORDER = 8, int NComps = 1,
          template <class, int, int> class FarField = LaplaceKernel>
std::shared_ptr<
    Solver<MemorySpace, ExecutionSpace, Scalar, P_ORDER, NComps, FarField>>
createSolver( MPI_Comm comm, const FmmConfig& cfg )
{
    return std::make_shared<Solver<MemorySpace, ExecutionSpace, Scalar, P_ORDER,
                                   NComps, FarField>>( comm, cfg );
}

} // namespace Canopy

#endif // CANOPY_SOLVER_HPP
