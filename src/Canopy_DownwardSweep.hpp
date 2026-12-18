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

#ifndef CANOPY_DOWNWARD_SWEEP_HPP
#define CANOPY_DOWNWARD_SWEEP_HPP

#include "Canopy_CommunicationPlan.hpp"
#include "Canopy_FarFieldContract.hpp"
#include "Canopy_MpiCoalescedExchange.hpp"
#include "Canopy_Profiling.hpp"
#include "Canopy_LaplaceKernel.hpp"
#include "Canopy_SphericalCoefficients.hpp"
#include "Canopy_TreeBuilder.hpp"
#include "Canopy_TreePartitioner.hpp"
#include "Canopy_UpwardSweep.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Canopy
{


// Decode a MortonKey into (depth, ix, iy, iz) where (ix, iy, iz) are the
// per-axis integer cell coordinates at that depth, in [0, 2^depth). The key
// layout is leading-1 sentinel at bit 3*depth, followed by `depth` 3-bit
// octant groups (bit 0 = x, bit 1 = y, bit 2 = z). See Canopy_TreeBuilder.hpp.
KOKKOS_INLINE_FUNCTION void
decode_morton( MortonKey k, int& d, int& ix, int& iy, int& iz )
{
    d = key_depth( k );
    ix = 0;
    iy = 0;
    iz = 0;
    // The octant chosen at level l (root l=0) lives in bits
    // [3*(d-l), 3*(d-l)+2] of k.
    for ( int l = 1; l <= d; ++l )
    {
        const int shift = 3 * ( d - l );
        const int oct = static_cast<int>( ( k >> shift ) & 0x7 );
        const int weight = 1 << ( d - l );
        ix += ( oct & 1 ) ? weight : 0;
        iy += ( oct & 2 ) ? weight : 0;
        iz += ( oct & 4 ) ? weight : 0;
    }
}

// ============================================================================
// DownwardSweep
//
// Performs the FMM downward sweep:
//   1. Pre-sweep exchange: gather remote multipoles needed for M2L.
//   2. For depth d = 0 to max_depth:
//        a. M2L: sum over interaction list into this cell's local.
//        b. Allreduce partial locals at shared cells at this depth.
//        c. L2L: translate parent locals to their children.
//        d. Point-to-point exchange of local coefficients for children
//           whose parents are on remote ranks.
//   3. L2P: evaluate local expansion at each particle, producing
//           potential and (optionally) gradient.
//
// Storage is (num_cells, coeffs_per_cell, NComps * sets_per_component).
// The first two extents match UpwardSweep; the third does not, because a
// set is a downward-pass quantity and the multipole view has no set axis.
// At sets_per_component == 1 the two views have the same shape.
//
// Output:
//   potential(particle_idx, comp_idx)
//   gradient(particle_idx, comp_idx, dim_idx)  — only if compute_gradient
//
// Both views are caller-owned. Pass an empty/zero-extent gradient view
// and set compute_gradient=false to skip gradient evaluation.
//
// Template Parameters:
//   MemorySpace, ExecutionSpace - Kokkos device type
//   KernelType - e.g. LaplaceKernel<double, P, NComps>
// ============================================================================

// Whether the tree's cell list, ownership or communication plan changed
// since the previous DownwardSweep::setup(). See setup().
enum class TopologyChange
{
    None,
    Changed
};

template <class MemorySpace, class ExecutionSpace, class KernelType>
class DownwardSweep
{
  public:
    using execution_space = ExecutionSpace;
    using memory_space = MemorySpace;

    using scalar_type = typename KernelType::scalar_type;

    // The basis's coefficient contract. This sweep stores, exchanges and
    // reduces coefficients without knowing anything about them beyond these
    // three: coeff_type is the storage element, and MPI is handed
    // scalars_per_coeff component_scalar_type per coefficient.
    using coeff_type = typename KernelType::coeff_type;
    using component_scalar_type = typename KernelType::component_scalar_type;
    static constexpr int scalars_per_coeff = KernelType::scalars_per_coeff;

    static_assert( sizeof( coeff_type ) ==
                       scalars_per_coeff * sizeof( component_scalar_type ),
                   "DownwardSweep: the basis's coeff_type is not "
                   "scalars_per_coeff contiguous component_scalar_type, so "
                   "the shared-cell Allreduce would transfer the wrong byte "
                   "count" );

    // coalesced_view_exchange is handed a View and never a basis, so it
    // recovers the same two facts from detail::coeff_traits. This is the one
    // place a basis and that function meet, so it is where the two sources
    // are checked against each other.
    static_assert(
        std::is_same<
            typename detail::coeff_traits<coeff_type>::component_scalar_type,
            component_scalar_type>::value &&
            detail::coeff_traits<coeff_type>::scalars_per_coeff ==
                scalars_per_coeff,
        "DownwardSweep: the basis's coefficient traits disagree with "
        "detail::coeff_traits for its coeff_type; the M2L and L2L exchanges "
        "and the shared-cell Allreduce would pack differently" );

    static constexpr int coeffs_per_cell = KernelType::num_coeffs_per_cell;
    static constexpr int NComps = KernelType::num_components;

    // How many independent coefficient sets the basis keeps per component in
    // the locals view. See KernelType::sets_per_component for what a set is;
    // see shared_slot below for the (component, set) flattening, which this
    // sweep and every basis slot expression must spell the same way.
    static constexpr int sets_per_component = KernelType::sets_per_component;

    static_assert( sets_per_component >= 1,
                   "DownwardSweep: the basis declares sets_per_component < 1, "
                   "so its locals view would have a degenerate third extent "
                   "and every local coefficient read would be out of bounds" );

    // The locals view's third extent: one slot per (component, set) pair.
    // Collapses to NComps at sets_per_component == 1.
    static constexpr int NCompSlots = NComps * sets_per_component;

    // Slots one shared cell contributes to the snapshot / Allreduce buffers.
    static constexpr int shared_slots_per_cell = coeffs_per_cell * NCompSlots;

    // Local coefficient storage. LayoutRight so a single thread can scan
    // within-cell coefficients contiguously and a warp writing different
    // out_idx values for one target writes consecutive bytes.
    using coeff_view_type =
        Kokkos::View<coeff_type***, Kokkos::LayoutRight, memory_space>;

    using potential_view_type =
        Kokkos::View<scalar_type* [NComps], memory_space>;

    using gradient_view_type =
        Kokkos::View<scalar_type* [NComps][3], memory_space>;

    // The basis's auxiliary tables — precomputed, order-dependent data the
    // basis's own operators need. Opaque here: this sweep borrows one from
    // the UpwardSweep at setup(), hands it to m2l_translate and
    // l2l_translate, and never looks inside. May be an empty struct.
    using aux_tables_type =
        typename KernelType::template aux_tables_type<memory_space>;

    // Gradient accessor passed to l2p_evaluate — avoids nested device lambdas
    // (CUDA does not allow extended __host__ __device__ lambdas nested inside
    // another extended lambda).
    struct GradWriter
    {
        gradient_view_type grad;
        int p;
        KOKKOS_INLINE_FUNCTION scalar_type& operator()( int c, int d ) const
        {
            return grad( p, c, d );
        }
    };

    // Match UpwardSweep's cell metadata layout
    using cell_view_type = typename UpwardSweep<MemorySpace, ExecutionSpace,
                                                KernelType>::cell_view_type;
    using particle_cell_idx_view_type =
        typename UpwardSweep<MemorySpace, ExecutionSpace,
                             KernelType>::particle_cell_idx_view_type;

    DownwardSweep( MPI_Comm comm )
        : _comm( comm )
    {
        MPI_Comm_rank( _comm, &_rank );
        MPI_Comm_size( _comm, &_nprocs );
    }

    // -----------------------------------------------------------------------
    // setup()
    //
    // Allocates local-coefficient storage and borrows the UpwardSweep's cell
    // view, key lookup, particle-cell index and aux tables. Call after
    // UpwardSweep::setup() and before execute().
    //
    // topology: Changed drops the device interaction list and marks it
    // dirty, so the next execute() rebuilds it. None keeps the list and its
    // dirty flag as they are; pass it only when the cell list (keys and
    // order), every cell's owner and the communication plan are those the
    // list was built against. Both refresh the per-depth cell lists, the
    // particle-cell index and the local-coefficient storage.
    // -----------------------------------------------------------------------
    void setup( const UpwardSweep<MemorySpace, ExecutionSpace, KernelType>&
                    upward_sweep,
                int num_local_particles, TopologyChange topology );

    // -----------------------------------------------------------------------
    // refresh_particles()
    //
    // Take the particle-cell index of `upward_sweep` after its
    // refresh_particles(), keeping everything else setup() built. Valid only
    // when the last setup() ran against `upward_sweep`'s current cells.
    //
    // Throws std::logic_error if setup() never ran or ran against other
    // cells.
    // -----------------------------------------------------------------------
    void refresh_particles(
        const UpwardSweep<MemorySpace, ExecutionSpace, KernelType>&
            upward_sweep,
        int num_local_particles )
    {
        if ( _device_cells.data() == nullptr ||
             _device_cells.data() != upward_sweep.device_cells().data() )
            throw std::logic_error(
                "DownwardSweep::refresh_particles: setup() did not run "
                "against this UpwardSweep's current cells" );
        _num_local_particles = num_local_particles;
        _particle_cell_idx = upward_sweep.particle_cell_idx();
    }

    // -----------------------------------------------------------------------
    // allocate_potential / allocate_gradient — helper to size outputs.
    // Callers can use these or allocate their own.
    // -----------------------------------------------------------------------
    potential_view_type allocate_potential( int num_local_particles ) const
    {
        return potential_view_type( "fmm_potential", num_local_particles );
    }

    gradient_view_type allocate_gradient( int num_local_particles ) const
    {
        return gradient_view_type( "fmm_gradient", num_local_particles );
    }

    // -----------------------------------------------------------------------
    // execute()
    //
    // Runs M2L, L2L, L2P with MPI exchange.
    //
    // Parameters:
    //   multipoles         - from UpwardSweep after its execute()
    //   particle_positions - Cabana slice of positions
    //   potential_out      - (num_particles, NComps); caller-zeroed
    //   gradient_out       - (num_particles, NComps, 3); ignored if
    //                        compute_gradient is false. May be a
    //                        zero-extent view in that case.
    //   compute_gradient   - if true, populate gradient_out
    //   comm_plan          - precomputed plan
    //
    // Local coefficients are stored internally and can be inspected
    // via locals() after execute().
    // -----------------------------------------------------------------------
    template <class PositionType>
    void execute(
        const typename UpwardSweep<MemorySpace, ExecutionSpace,
                                   KernelType>::coeff_view_type& multipoles,
        const PositionType& particle_positions,
        const potential_view_type& potential_out,
        const gradient_view_type& gradient_out, bool compute_gradient,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Access the computed local coefficients after execute()
    const coeff_view_type& locals() const { return _locals; }

    // -----------------------------------------------------------------------
    // invalidate_interaction_list()
    //
    // Marks the cached M2L interaction list (everything
    // build_interaction_list_device populates) stale, so the next execute()
    // rebuilds it. Must be called whenever the tree topology or communication
    // plan changes. setup( ..., TopologyChange::Changed ) does this too.
    // -----------------------------------------------------------------------
    void invalidate_interaction_list() { _interaction_list_dirty = true; }

    // -----------------------------------------------------------------------
    // set_m2l_op_table_byte_budget()
    //
    // Cap the hashed M2L operator table at `bytes` per rank. The cap that
    // actually binds is m2l_effective_op_cap(), the smaller of this budget's
    // worth of columns and the configured count cap (see
    // set_m2l_op_count_cap()); pairs beyond it are refused a
    // column and take the basis's overflow path (for
    // M2LOverflow::PerPairTranslate, the per-pair m2l_translate fallback,
    // counted by total_fallback_pair_count()).
    //
    // Solver sets this from FmmConfig::m2l_op_table_byte_budget. Changing the
    // budget invalidates the interaction list, which builds the table. A
    // budget smaller than one column builds no column; every pair overflows.
    // -----------------------------------------------------------------------
    void set_m2l_op_table_byte_budget( std::size_t bytes )
    {
        _m2l_op_table_byte_budget = bytes;
        _interaction_list_dirty = true;
    }

    std::size_t m2l_op_table_byte_budget() const
    {
        return _m2l_op_table_byte_budget;
    }

    // -----------------------------------------------------------------------
    // set_m2l_op_count_cap()
    //
    // Cap the hashed M2L operator table at `cap` columns per rank; the other
    // half of m2l_effective_op_cap(). Pairs beyond it take the basis's
    // overflow path. This is the cap a level-keyed basis on a deep tree hits:
    // its keys carry the absolute level, so every occupied depth multiplies
    // the key count at unchanged per-key byte cost.
    //
    // Solver sets this from FmmConfig::m2l_op_count_cap (default
    // M2L_OP_COUNT_CAP). Changing the cap invalidates the interaction list.
    // 0 builds no column; every pair overflows. Throws std::runtime_error on
    // a negative cap.
    // -----------------------------------------------------------------------
    void set_m2l_op_count_cap( int cap )
    {
        if ( cap < 0 )
            throw std::runtime_error(
                "Canopy::DownwardSweep::set_m2l_op_count_cap: the M2L "
                "operator column cap must be >= 0 (0 means no column is "
                "built and every pair takes the overflow path)" );
        _m2l_op_count_cap = cap;
        _interaction_list_dirty = true;
    }

    int m2l_op_count_cap() const { return _m2l_op_count_cap; }

    // The operator-column cap actually in force: the byte budget's worth of
    // columns, floored by the configured count cap (M2L_OP_COUNT_CAP unless
    // set_m2l_op_count_cap() moved it). bytes_per_key is the basis's.
    int m2l_effective_op_cap() const
    {
        const std::size_t from_bytes =
            _m2l_op_table_byte_budget / KernelType::bytes_per_key;
        const std::size_t cap = static_cast<std::size_t>( _m2l_op_count_cap );
        return static_cast<int>( from_bytes < cap ? from_bytes : cap );
    }

    // -----------------------------------------------------------------------
    // set_m2l_kernel_params()
    //
    // The kernel's physical parameters, handed to the basis's
    // build_m2l_operators and build_aux_tables. Units are documented on
    // M2LKernelParams in Canopy_FarFieldContract.hpp.
    //
    // A change empties the operator cache, which is valid only because a
    // canonical key plus these parameters determines the operator. A no-op
    // when the value is unchanged, so it is safe to call on every setup().
    //
    // UpwardSweep has the same setter and must be given the same value: it
    // builds the device aux tables this sweep borrows.
    // -----------------------------------------------------------------------
    void set_m2l_kernel_params( const M2LKernelParams& params )
    {
        if ( params == _m2l_kernel_params )
            return;
        _m2l_kernel_params = params;
        clear_m2l_op_cache();
        _interaction_list_dirty = true;
    }

    const M2LKernelParams& m2l_kernel_params() const
    {
        return _m2l_kernel_params;
    }

    // -----------------------------------------------------------------------
    // set_root_half_width()
    //
    // The half-width (not the full width) of the root cell, in particle
    // coordinate units. The sweep derives unit_w[d] = w_root / 2^d and hands
    // it to build_m2l_operators; a key's max_d indexes it. One scalar
    // suffices because every cell is a cube (TreeBuilder::root_half_width()).
    //
    // A setter because setup() has no builder to ask, and the classify pass
    // is pure-integer so its keys are bit-identical; only the operator
    // builder sees lengths.
    //
    // Empties the cache only for a key_needs_level basis: a scale-normalized
    // basis never reads unit_w, and clearing on every bounding-box drift
    // would defeat its cache. A no-op when the value is unchanged. Left at
    // zero if never called, which is harmless for a key_needs_level = false
    // basis.
    // -----------------------------------------------------------------------
    void set_root_half_width( double w_root )
    {
        if ( w_root == _root_half_width )
            return;
        _root_half_width = w_root;
        if ( KernelType::key_needs_level )
        {
            clear_m2l_op_cache();
            _interaction_list_dirty = true;
        }
    }

    double root_half_width() const { return _root_half_width; }

    // -----------------------------------------------------------------------
    // The persistent operator cache: its size, its miss counter, and how to
    // empty it.
    //
    // m2l_op_keys_built_count() is the cumulative number of keys handed to
    // KernelType::build_m2l_operators. After a topology change that realizes
    // no new key, interaction_list_build_count() increments and this does not.
    // -----------------------------------------------------------------------
    int m2l_op_cache_size() const { return _m2l_op_cache_size; }

    long long m2l_op_keys_built_count() const { return _m2l_op_keys_built; }

    // Drop every cached operator. Public so a caller can report a change the
    // sweep cannot see, e.g. a basis parameter outside M2LKernelParams.
    void clear_m2l_op_cache()
    {
        _m2l_op_cache_index.clear();
        _m2l_op_cache_size = 0;
        _m2l_op_cache = m2l_host_operators_type();
        // The device copy goes with it: its columns are positions in the
        // cache just dropped, and the refill reuses those positions for
        // other keys.
        _m2l_op_cache_device = m2l_operators_type();
        _m2l_op_cache_device_size = 0;
    }

    // Number of times build_interaction_list_device actually rebuilt.
    int interaction_list_build_count() const
    {
        return _interaction_list_build_count;
    }

  private:
    MPI_Comm _comm;
    int _rank;
    int _nprocs;

    coeff_view_type _locals;

    // Persistent staging buffers for the M2L (multipole) and L2L (locals)
    // exchanges. Reused every solve so the CXI NIC registration cache stays
    // bounded. Sharing is safe because each coalesced_view_exchange completes
    // its MPI_Waitall + fence before returning.
    mutable detail::CoalescedExchangeBuffers<coeff_type, memory_space>
        _exch_bufs;

    // References borrowed from UpwardSweep — only valid while the
    // upward sweep is alive and setup() has been called.
    cell_view_type _device_cells;
    const std::unordered_map<MortonKey, int>* _key_to_cell_idx;
    using children_view_type = typename UpwardSweep<
        MemorySpace, ExecutionSpace, KernelType>::children_view_type;
    const children_view_type* _d_cell_children;
    particle_cell_idx_view_type _particle_cell_idx;
    aux_tables_type _aux;

    // Per-depth cell-index lists of the cells this rank processes. Built by
    // setup().
    std::vector<std::vector<int>> _leaves_at_depth_local;
    std::vector<std::vector<int>>
        _internals_at_depth_local; // non-leaf cells this rank processes
    std::vector<std::vector<int>> _all_at_depth_local; // leaves + internals

    std::vector<Kokkos::View<int*, memory_space>> _d_leaves_at_depth;
    std::vector<Kokkos::View<int*, memory_space>> _d_internals_at_depth;
    std::vector<Kokkos::View<int*, memory_space>> _d_all_at_depth;

    int _num_local_particles;
    int _max_depth;

    // Hashed cross-depth M2L operator table.
    //
    // The M2L operator T is a function of the physical translation vector
    // only. Two pairs sharing a vector share the operator regardless of
    // the depths involved. We canonicalize each pair to an integer key
    //   key = (max_d, dd, ii, jj, kk)
    //   max_d = max(d_t, d_s)        // deeper of target/source depths
    //   dd    = d_s - d_t            // depth difference (signed)
    //   unit_w = w0 / 2^max_d        // smaller cell width
    //   (ii,jj,kk) = round((c_s - c_t) / unit_w)
    // and reuse one T(Nt, Ns) per unique key.
    //
    // The full key is reduced by KernelType::canonicalize_key before it is
    // hashed: a scale-normalized basis zeroes max_d and collapses every depth
    // onto one column; a physical basis keeps one column per (level, offset).
    // Everything downstream sees only canonical keys.
    //
    // Range guards (|dd| <= KernelType::m2l_key_dd_max, |offset| <= 32) route
    // pathological pairs to the per-pair m2l_translate fallback. The |dd|
    // bound is the basis's; its rationale lives on KernelType::m2l_key_dd_max.
    static constexpr int M2L_KEY_DD_MAX = KernelType::m2l_key_dd_max;
    static constexpr int M2L_KEY_OFFSET_MAX = 32;

    // -----------------------------------------------------------------------
    // Default operator-column count cap; the effective cap is the smaller of
    // this count and the byte budget's worth of columns (see
    // m2l_effective_op_cap()). FmmConfig::m2l_op_count_cap has the same
    // default.
    //
    // The cap matters for results, not only memory: overflowing pairs take
    // the per-pair fallback, which is the same math reassociated. With the
    // 2 GB default budget and 58320 B per key at P = 8, the count cap binds
    // first (32768 columns is 1.9 GB).
    //
    // Both caps guard against pathological trees; a healthy MAC traversal at
    // theta = 0.5 realizes hundreds of keys per rank.
    // -----------------------------------------------------------------------
    static constexpr int M2L_OP_COUNT_CAP = 32768;

    // Bound on the diagnostic demanded-key count (CANOPY_ENABLE_PROFILING
    // only). It exceeds what the 2 GB default budget buys at 3200 B per key
    // (671088 columns), so saturating it means no admissible table could hold
    // the demand. Saturation is reported through _m2l_demand_saturated; the
    // count is then a lower bound.
    static constexpr int M2L_DEMAND_COUNT_CAP = 1048576;

    // Default per-rank byte budget for the operator table: 2 GB.
    static constexpr std::size_t DEFAULT_M2L_OP_TABLE_BYTE_BUDGET =
        2ull * 1024ull * 1024ull * 1024ull;

    // EscalateToP2P is unsupported (the message says why). The
    // negative-compile block in tests/tstFarFieldContract.hpp has its own
    // basis for this assert because clang reports only the first failing
    // class-scope assert per instantiation.
    static_assert(
        KernelType::m2l_overflow_policy == M2LOverflow::PerPairTranslate,
        "DownwardSweep: this basis selects M2LOverflow::EscalateToP2P, and "
        "the escalation path is unimplemented — the downward sweep cannot "
        "hand an M2L pair to the direct sum, because P2P's pair set is fixed "
        "by the MAC in CommunicationPlan before the operator table is sized. "
        "A basis that can neither evaluate its own operator per pair "
        "(M2LOverflow::PerPairTranslate, which requires m2l_translate) nor "
        "escalate has no correct answer available for an overflowing pair, "
        "and must not silently produce a partial far field." );

    struct M2LKey
    {
        int max_d;
        int dd;
        int ii;
        int jj;
        int kk;
        bool operator==( const M2LKey& o ) const noexcept
        {
            return max_d == o.max_d && dd == o.dd && ii == o.ii &&
                   jj == o.jj && kk == o.kk;
        }
    };
    struct M2LKeyHash
    {
        std::size_t operator()( const M2LKey& k ) const noexcept
        {
            std::uint64_t h = 1469598103934665603ull;
            auto mix = [&]( int v )
            {
                h ^= static_cast<std::uint32_t>( v );
                h *= 1099511628211ull;
            };
            mix( k.max_d );
            mix( k.dd );
            mix( k.ii );
            mix( k.jj );
            mix( k.kk );
            return static_cast<std::size_t>( h );
        }
    };

    // The M2L operator set. Its type, shape and layout belong to the basis
    // (see KernelType::m2l_operators_type); the sweep never indexes it beyond
    // the integer op_idx its CSR carries.
    using m2l_operators_type =
        typename KernelType::template m2l_operators_type<memory_space>;

    // The same operator set in Kokkos::HostSpace, where the persistent cache
    // lives because KernelType::build_m2l_operators is a host function.
    using m2l_host_operators_type =
        typename KernelType::template m2l_operators_type<Kokkos::HostSpace>;

    // The operator set built by the last build_interaction_list_device().
    // Entry op_idx corresponds to _m2l_realized_keys[op_idx].
    m2l_operators_type _m2l_op_table;

    // -----------------------------------------------------------------------
    // The persistent operator cache.
    //
    // _m2l_op_table is per tree: op_idx column order, sized to this build's
    // realized keys, rebuilt whenever the interaction list is dirty. The
    // cache is per geometry: a canonical key keeps its operator across
    // topology changes, and the per-tree table is assembled from it by
    // copying columns, so a rebuild builds only never-seen keys.
    //
    // Sound only because a canonical key plus M2LKernelParams (plus unit_w
    // for a key_needs_level basis) determines the operator; the setters that
    // move those empty the cache. A basis whose operator depends on anything
    // else must not use this class.
    //
    // Held to m2l_effective_op_cap() columns and grown geometrically, never
    // preallocated to the cap. On overflow it is emptied and refilled from
    // this tree's keys, which always fits because stage 3 refuses keys beyond
    // the cap.
    // -----------------------------------------------------------------------
    m2l_host_operators_type _m2l_op_cache;

    // Canonical key -> its column in _m2l_op_cache. Size equals
    // _m2l_op_cache_size; columns are assigned in first-seen order and never
    // move while the cache lives.
    std::unordered_map<M2LKey, int, M2LKeyHash> _m2l_op_cache_index;

    // Columns of _m2l_op_cache actually in use. Its allocated extent(2) may
    // be larger (geometric growth) and is never smaller.
    int _m2l_op_cache_size = 0;

    // The cache's copy in memory_space, with _m2l_op_cache's extents once
    // allocated; its first _m2l_op_cache_device_size columns equal the host
    // cache's bit for bit, so keeping it current means uploading
    // [_m2l_op_cache_device_size, _m2l_op_cache_size). Cleared and grown with
    // the host cache; never allocated when the execution space reads
    // HostSpace.
    m2l_operators_type _m2l_op_cache_device;
    int _m2l_op_cache_device_size = 0;

    // Stage 3's dense key table, in memory_space. One slot per canonical key
    // the range guards admit, indexed by (level, dd, ii, jj, kk) with the
    // level and dd axes present only where the basis keeps them. INT_MAX
    // means empty. Between the classify and the "ilist_s3_reset_slots" kernel
    // a claimed slot holds the smallest pair index that saw it; the reset
    // returns it to INT_MAX. Allocated once and kept, so a build touches only
    // its own keys' slots. _s3_slot_table_dirty is true from before the
    // classify until after the reset, so a build interrupted by an exception
    // has its table refilled next time.
    Kokkos::View<int*, memory_space> _s3_slot_table;
    bool _s3_slot_table_dirty = false;

    // Dense-classify scratch in memory_space, kept across builds for its
    // capacity and grown by doubling. _s3_pair_slot(p) is pair p's slot, or
    // -1 where the range guards refused it. _s3_distinct holds the claimed
    // slots in first-occurrence order. _s3_key_outside is set by a pair
    // whose canonical key falls outside the table.
    Kokkos::View<int*, memory_space> _s3_pair_slot;
    Kokkos::View<int*, memory_space> _s3_distinct;
    typename Kokkos::View<int*, memory_space>::host_mirror_type _s3_distinct_h;
    Kokkos::View<int, memory_space> _s3_key_outside;
    typename Kokkos::View<int, memory_space>::host_mirror_type
        _s3_key_outside_h;

    // Per pair, the global op index or -1, read by stage 5. Grown by
    // doubling.
    Kokkos::View<int*, memory_space> _s3_pair_op_idx;

    // Stages 1-2 scratch, kept across builds for its capacity and grown by
    // doubling. _s1_pairs (memory_space) holds the build's M2L pairs as
    // (target, source) cell indices. Per cell, in memory_space: _s2_cell_order
    // the keys ( depth << 32 ) | c, sorted, so their low 32 bits list the
    // cells in (depth, index) order, and _s2_tgt_rank(c) the cell's position
    // in that order; _s2_cell_keys the cells' MortonKeys sorted with
    // _s2_key_idx, their cell indices, and _s2_src_rank(c) the cell's
    // position in ascending key order. Per pair: _s2_pair_keys,
    // ( tgt_rank << 31 ) | src_rank, sorted into plan order.
    Kokkos::View<std::pair<int, int>*, memory_space> _s1_pairs;
    Kokkos::View<std::uint64_t*, memory_space> _s2_cell_order;
    Kokkos::View<int*, memory_space> _s2_tgt_rank;
    Kokkos::View<MortonKey*, memory_space> _s2_cell_keys;
    Kokkos::View<int*, memory_space> _s2_key_idx;
    Kokkos::View<int*, memory_space> _s2_src_rank;
    Kokkos::View<std::uint64_t*, memory_space> _s2_pair_keys;

    // The interaction list flattened by build_interaction_list_device stages
    // 1-2, one entry per kept target in (depth, target_idx) order. Entry e
    // owns pairs [_s3_entry_offset(e), _s3_entry_offset(e + 1)), its sources
    // in plan order: _s3_pair_source(p) is the source's index into the
    // cells, _s3_entry_target_idx(e) the target's, and _s3_entry_shared(e) is
    // 1 for a shared target. Scratch kept across builds for its capacity,
    // grown by doubling; only the first n_entries (+1 for the offsets) and
    // n_pairs elements of a build are meaningful. Stage 1 fills the Views in
    // memory_space.
    Kokkos::View<MortonKey*, memory_space> _s3_entry_key;
    Kokkos::View<int*, memory_space> _s3_entry_depth;
    Kokkos::View<int*, memory_space> _s3_entry_offset;
    Kokkos::View<int*, memory_space> _s3_entry_target_idx;
    Kokkos::View<unsigned char*, memory_space> _s3_entry_shared;
    Kokkos::View<MortonKey*, memory_space> _s3_pair_source_key;
    Kokkos::View<int*, memory_space> _s3_pair_source;

    // Stage-5 scratch in memory_space, kept across builds for its capacity
    // and grown by doubling. Per entry: _s5_entry_row its row in its CSR
    // (non-shared or shared), _s5_entry_first its first slot in that CSR's
    // sources, _s5_entry_fb its fallback pair count and _s5_entry_fb_first
    // its first fallback-table slot. _s5_depth_hist holds max_depth + 3
    // shared-target counts by depth + 1 (clamped), then max_depth + 1
    // fallback counts by depth; its mirror brings them to the host.
    Kokkos::View<int*, memory_space> _s5_entry_row;
    Kokkos::View<int*, memory_space> _s5_entry_first;
    Kokkos::View<int*, memory_space> _s5_entry_fb;
    Kokkos::View<int*, memory_space> _s5_entry_fb_first;
    Kokkos::View<int*, memory_space> _s5_depth_hist;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s5_depth_hist_h;

    // Cumulative cache misses; never reset by clear_m2l_op_cache().
    long long _m2l_op_keys_built = 0;

    double _root_half_width = 0.0;

    // Default: unsoftened.
    M2LKernelParams _m2l_kernel_params;

    // The realized key set in operator-table column order: entry i is the key
    // of _m2l_op_table(:, :, i). Diagnostic only; nothing in the solve reads it.
    std::vector<M2LKey> _m2l_realized_keys;

    // The demanded key count from the last build: distinct canonical keys
    // stage 3 saw, admitted or not. It differs from _m2l_realized_keys.size()
    // by the keys routed to the per-pair fallback. -1 means not compiled with
    // CANOPY_ENABLE_PROFILING (0 is a legal count).
    int _m2l_demanded_op_count = -1;

    // Whether the demanded-key count hit M2L_DEMAND_COUNT_CAP; the count is
    // then a lower bound.
    bool _m2l_demand_saturated = false;

    // Per-reason fallback pair counts from the last build, per rank:
    //
    //   range guard   no key was hashed: max_d outside [0, _max_depth] or one
    //                 of dd, ii, jj, kk out of bound. Raising the cap cannot
    //                 move it.
    //
    //   count cap     the key was hashed but refused a column at
    //                 m2l_effective_op_cap().
    //
    // Their sum equals total_fallback_pair_count() except for depth_dropped:
    // refused pairs whose target depth is outside [0, _max_depth], placed in
    // neither the table nor the fallback. That count must be zero; nonzero
    // means a dropped pair, i.e. a wrong answer.
    //
    // -1 means not compiled with CANOPY_ENABLE_PROFILING (0 is a legal count).
    long long _m2l_fallback_pairs_range_guard = -1;
    long long _m2l_fallback_pairs_count_cap = -1;
    long long _m2l_fallback_pairs_depth_dropped = -1;

    // Fused-kernel layout: target-major CSRs partitioned by target
    // sharedness (see run_m2l_fused).
    //
    //   nonshared: targets with owner_rank != OWNER_SHARED. Run once per
    //              solve in run_m2l_all() before the per-depth loop.
    //
    //   shared:    targets with owner_rank == OWNER_SHARED (rank 0 only).
    //              Targets are sorted by depth; _m2l_sh_csr_depth_offsets[d]
    //              gives the first target index at depth >= d so that
    //              run_m2l_at_depth(d) runs on the contiguous depth-d slice,
    //              preserving snapshot/allreduce semantics.
    //
    // Pairs with op_idx == -1 are kept in the CSR and skipped by the fused
    // kernel; the per-depth fallback path (_m2l_fallback_*) handles them.
    Kokkos::View<int*, memory_space> _m2l_ns_csr_targets;
    Kokkos::View<int*, memory_space> _m2l_ns_csr_offsets; // size N_ns_t + 1
    Kokkos::View<int*, memory_space> _m2l_ns_csr_sources;
    Kokkos::View<int*, memory_space> _m2l_ns_csr_op_idx;

    Kokkos::View<int*, memory_space> _m2l_sh_csr_targets;
    Kokkos::View<int*, memory_space> _m2l_sh_csr_offsets; // size N_sh_t + 1
    Kokkos::View<int*, memory_space> _m2l_sh_csr_sources;
    Kokkos::View<int*, memory_space> _m2l_sh_csr_op_idx;
    std::vector<int> _m2l_sh_csr_depth_offsets;           // size max_depth + 2

    // Fallback (per-pair m2l_translate) for pairs hitting the M2L_KEY_*
    // guards or the effective column cap. Sliced per depth so
    // run_m2l_at_depth(d) handles the depth-d slice.
    Kokkos::View<int*, memory_space> _m2l_fallback_targets;
    Kokkos::View<int*, memory_space> _m2l_fallback_sources;
    std::vector<int> _m2l_fallback_offsets_host;  // length max_depth + 2

    // Per-depth fallback pair counts, summed by total_fallback_pair_count().
    std::vector<long long> _m2l_fallback_count_per_active_depth;

    // The multipoles view of the current execute(), captured by the M2L
    // kernels.
    typename UpwardSweep<MemorySpace, ExecutionSpace,
                         KernelType>::coeff_view_type _m2l_multipoles_view;

    // build_interaction_list_device early-returns when this is false. The
    // builder clears it at the end of a successful rebuild.
    bool _interaction_list_dirty = true;

    std::size_t _m2l_op_table_byte_budget = DEFAULT_M2L_OP_TABLE_BYTE_BUDGET;

    int _m2l_op_count_cap = M2L_OP_COUNT_CAP;

    int _interaction_list_build_count = 0;

    // Per-depth snapshot of shared-cell locals taken before M2L at that
    // depth. Used by allreduce_shared_locals_at_depth to isolate the
    // M2L delta from L2L contributions inherited from prior depths.
    std::vector<int>
        _shared_snapshot_indices; // shared cell indices at current depth
    std::vector<coeff_type> _shared_snapshot_buf;

    // Shared-cell slot coverage for one execute(); see shared_slot_expected().
    long long _shared_slot_expected = 0;
    long long _shared_snapshot_writes = 0;
    long long _shared_pack_writes = 0;
    long long _shared_unpack_writes = 0;
    long long _shared_slot_aliased = 0;
    long long _shared_slot_unwritten = 0;

    // One pass of the shared-cell nest marks its writes here, one byte per
    // slot of the current depth's buffer. A member so the three loops of one
    // depth do not each allocate.
    std::vector<unsigned char> _shared_slot_marks;

    // Record that a shared-cell loop wrote buffer slot `k`, and count the
    // two ways shared_slot can be wrong: out of range, and already written
    // by this same pass (aliasing). `writes` is the per-loop write counter.
    void note_shared_slot( int k, long long& writes )
    {
        writes++;
        const std::size_t n = _shared_slot_marks.size();
        if ( k < 0 || static_cast<std::size_t>( k ) >= n )
        {
            _shared_slot_aliased++; // out of range: counted with aliasing,
            return;                 // both mean "not a bijection onto [0,n)"
        }
        if ( _shared_slot_marks[k] )
            _shared_slot_aliased++;
        _shared_slot_marks[k] = 1;
    }

    // Close out one pass: count the slots it left unwritten and clear the
    // marks for the next pass.
    void tally_shared_slots()
    {
        for ( unsigned char& m : _shared_slot_marks )
        {
            if ( !m )
                _shared_slot_unwritten++;
            m = 0;
        }
    }

    // -----------------------------------------------------------------------
    // _grow_m2l_op_cache(): make sure the operator cache can hold `needed`
    // columns, preserving the ones it holds bit for bit. Grows geometrically
    // so a few new keys per rebuild do not copy the whole cache. The caller
    // guarantees `needed` is within the cap.
    // -----------------------------------------------------------------------
    void _grow_m2l_op_cache( int Nt, int Ns, int needed )
    {
        if ( static_cast<int>( _m2l_op_cache.extent( 2 ) ) >= needed &&
             static_cast<int>( _m2l_op_cache.extent( 0 ) ) == Nt )
            return;

        int new_cap = static_cast<int>( _m2l_op_cache.extent( 2 ) ) * 2;
        if ( new_cap < needed )
            new_cap = needed;

        m2l_host_operators_type grown(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "m2l_op_cache" ),
            Nt, Ns, new_cap );
        if ( _m2l_op_cache_size > 0 )
        {
            auto src = Kokkos::subview(
                _m2l_op_cache, Kokkos::ALL, Kokkos::ALL,
                Kokkos::make_pair( 0, _m2l_op_cache_size ) );
            auto dst = Kokkos::subview(
                grown, Kokkos::ALL, Kokkos::ALL,
                Kokkos::make_pair( 0, _m2l_op_cache_size ) );
            Kokkos::deep_copy( dst, src );
        }
        _m2l_op_cache = grown;

        // The device copy, if any, grows with it, keeping its uploaded prefix.
        if ( _m2l_op_cache_device.extent( 2 ) > 0 )
        {
            m2l_operators_type grown_d(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "m2l_op_cache_device" ),
                Nt, Ns, new_cap );
            if ( _m2l_op_cache_device_size > 0 )
            {
                const auto prefix =
                    Kokkos::make_pair( 0, _m2l_op_cache_device_size );
                Kokkos::deep_copy(
                    Kokkos::subview( grown_d, Kokkos::ALL, Kokkos::ALL,
                                     prefix ),
                    Kokkos::subview( _m2l_op_cache_device, Kokkos::ALL,
                                     Kokkos::ALL, prefix ) );
            }
            _m2l_op_cache_device = grown_d;
        }
    }

    // Upload the host cache's columns that the device copy lacks, allocating
    // the copy if there is none. Throws std::logic_error if the copy's extents
    // or size disagree with the host cache (it missed a clear or a growth).
    void _sync_m2l_op_cache_device()
    {
        if ( _m2l_op_cache_device.extent( 2 ) == 0 )
        {
            _m2l_op_cache_device = m2l_operators_type(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "m2l_op_cache_device" ),
                _m2l_op_cache.extent( 0 ), _m2l_op_cache.extent( 1 ),
                _m2l_op_cache.extent( 2 ) );
            _m2l_op_cache_device_size = 0;
        }
        else if ( _m2l_op_cache_device.extent( 0 ) !=
                      _m2l_op_cache.extent( 0 ) ||
                  _m2l_op_cache_device.extent( 1 ) !=
                      _m2l_op_cache.extent( 1 ) ||
                  _m2l_op_cache_device.extent( 2 ) !=
                      _m2l_op_cache.extent( 2 ) ||
                  _m2l_op_cache_device_size > _m2l_op_cache_size )
            throw std::logic_error(
                "Canopy::DownwardSweep: the device copy of the M2L operator "
                "cache is out of step with the host cache (a clear or a "
                "growth did not reach it)" );
        if ( _m2l_op_cache_device_size < _m2l_op_cache_size )
        {
            // Contiguous LayoutLeft column range: one host-to-device copy.
            const auto fresh = Kokkos::make_pair( _m2l_op_cache_device_size,
                                                  _m2l_op_cache_size );
            Kokkos::deep_copy(
                Kokkos::subview( _m2l_op_cache_device, Kokkos::ALL,
                                 Kokkos::ALL, fresh ),
                Kokkos::subview( _m2l_op_cache, Kokkos::ALL, Kokkos::ALL,
                                 fresh ) );
            _m2l_op_cache_device_size = _m2l_op_cache_size;
        }
    }

#ifdef CANOPY_ENABLE_PROFILING
    // The dense remap's per-reason fallback pair counts, the value type of
    // its one breakdown reduction.
    struct FallbackBreakdown
    {
        long long dropped = 0;
        long long range_guard = 0;
        long long count_cap = 0;

        KOKKOS_INLINE_FUNCTION
        FallbackBreakdown& operator+=( const FallbackBreakdown& o )
        {
            dropped += o.dropped;
            range_guard += o.range_guard;
            count_cap += o.count_cap;
            return *this;
        }
    };
#endif

    // Stage 4b's gather: table(:, :, op_idx) = cache(:, :, src_col(op_idx)),
    // t fastest to match LayoutLeft. A functor so one definition serves the
    // host cache and its device copy.
    template <class CacheView>
    struct M2LOpTableGather
    {
        CacheView cache;
        m2l_operators_type table;
        Kokkos::View<const int*, memory_space> src_col;
        long Nt;
        long Ns;

        KOKKOS_INLINE_FUNCTION void operator()( const long i ) const
        {
            const long rest = i / Nt;
            table( i % Nt, rest % Ns, rest / Ns ) =
                cache( i % Nt, rest % Ns, src_col( rest / Ns ) );
        }
    };

  public:
    void build_interaction_list_device(
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Process all M2L pairs whose target is non-shared, batched across
    // every depth. Called once per solve, before the per-depth loop.
    void run_m2l_all();

    void run_m2l_at_depth( int depth );
    void run_l2l_at_depth( int depth );

    // Total number of M2L pairs this rank carries through the per-pair
    // m2l_translate fallback (range guards or the effective column cap).
    long long total_fallback_pair_count() const
    {
        long long s = 0;
        for ( long long x : _m2l_fallback_count_per_active_depth )
            s += x;
        return s;
    }

    // Total M2L pair count carried by this rank in the built list,
    // m2l_interaction_list(). Fallback pairs also appear in the CSRs (with
    // op_idx == -1), so only CSR sources are counted.
    long long total_m2l_pair_count() const
    {
        const auto built = m2l_interaction_list();
        return static_cast<long long>( built.ns_sources.extent( 0 ) ) +
               static_cast<long long>( built.sh_sources.extent( 0 ) );
    }

    // CSR pair count the M2L kernels run: total_m2l_pair_count() less the
    // pairs compact_m2l_lists() dropped for an empty source or target.
    long long active_m2l_pair_count() const
    {
        return static_cast<long long>(
                   _m2l_ns_csr_sources.extent( 0 ) ) +
               static_cast<long long>( _m2l_sh_csr_sources.extent( 0 ) );
    }

    // -----------------------------------------------------------------------
    // Golden-harness diagnostic surface.
    //
    // Read-only views of internal state for bit-for-bit tests. Not part of
    // the supported runtime API.
    // -----------------------------------------------------------------------

    // Type of the hashed M2L operator table, as the basis defines it. For the
    // solid-harmonic basis, (Nt, Ns, n_unique_ops) and LayoutLeft.
    using m2l_op_table_view_type = m2l_operators_type;

    // The canonicalized M2L key, {max_d, dd, ii, jj, kk}; see M2LKey.
    using m2l_key_type = M2LKey;

    // The hashed M2L operator table built by the last
    // build_interaction_list_device(). Column op_idx holds the operator for
    // m2l_realized_keys()[op_idx]. Default-constructed (rank-0 extents)
    // before the first build.
    const m2l_op_table_view_type& m2l_op_table() const { return _m2l_op_table; }

    // The realized M2L key set from the last build_interaction_list_device(),
    // in operator-table column order. Empty before the first build.
    const std::vector<m2l_key_type>& m2l_realized_keys() const
    {
        return _m2l_realized_keys;
    }

    // The per-target CSRs and the per-depth fallback tables built by the last
    // build_interaction_list_device(), for a test that compares two builds
    // pair by pair. op_idx indexes m2l_realized_keys(); -1 is a fallback
    // pair. Views share the sweep's storage; empty before the first build.
    // Always the built lists, never the compacted ones the kernels run.
    struct m2l_interaction_list_type
    {
        Kokkos::View<int*, memory_space> ns_targets;
        Kokkos::View<int*, memory_space> ns_offsets;
        Kokkos::View<int*, memory_space> ns_sources;
        Kokkos::View<int*, memory_space> ns_op_idx;
        Kokkos::View<int*, memory_space> sh_targets;
        Kokkos::View<int*, memory_space> sh_offsets;
        Kokkos::View<int*, memory_space> sh_sources;
        Kokkos::View<int*, memory_space> sh_op_idx;
        std::vector<int> sh_depth_offsets;
        Kokkos::View<int*, memory_space> fallback_targets;
        Kokkos::View<int*, memory_space> fallback_sources;
        std::vector<int> fallback_offsets;
    };

    m2l_interaction_list_type m2l_interaction_list() const
    {
        if ( _m2l_compacted_build_count == _interaction_list_build_count )
            return _m2l_built;
        return { _m2l_ns_csr_targets,  _m2l_ns_csr_offsets,
                 _m2l_ns_csr_sources,  _m2l_ns_csr_op_idx,
                 _m2l_sh_csr_targets,  _m2l_sh_csr_offsets,
                 _m2l_sh_csr_sources,  _m2l_sh_csr_op_idx,
                 _m2l_sh_csr_depth_offsets,
                 _m2l_fallback_targets, _m2l_fallback_sources,
                 _m2l_fallback_offsets_host };
    }

    // -----------------------------------------------------------------------
    // set_cell_occupancy()
    //
    // Record which cells hold particles (global_count > 0; only that field
    // is read). From then on compact_m2l_lists() drops every M2L pair whose
    // target or source is empty from the lists the kernels run. An empty
    // cell has a zero multipole and its local expansion reaches no particle,
    // so the potentials are unchanged; locals() of an empty cell is not its
    // far field. A call with the stored occupancy changes nothing.
    //
    // Throws std::logic_error if setup() never ran and std::invalid_argument
    // if cells.size() differs from the cell count of the last setup().
    // -----------------------------------------------------------------------
    void set_cell_occupancy( const std::vector<CellInfo>& cells )
    {
        if ( _device_cells.data() == nullptr )
            throw std::logic_error(
                "DownwardSweep::set_cell_occupancy: setup() never ran" );
        if ( cells.size() != _device_cells.extent( 0 ) )
            throw std::invalid_argument(
                "DownwardSweep::set_cell_occupancy: cells.size() differs "
                "from the cell count of the last setup()" );
        _own_cell_occupancy.update( cells );
        set_cell_occupancy( _own_cell_occupancy );
    }

    // Same, from an occupancy the caller owns (Solver shares one with P2P).
    // Stores a handle to occ.occupied, so occ must outlive its use here or be
    // replaced by another set_cell_occupancy() first. A call with the stored
    // generation changes nothing. Throws as above; std::invalid_argument if
    // occ.occupied's extent differs from the cell count of the last setup().
    void set_cell_occupancy( const CellOccupancy<memory_space>& occ )
    {
        if ( _device_cells.data() == nullptr )
            throw std::logic_error(
                "DownwardSweep::set_cell_occupancy: setup() never ran" );
        if ( occ.occupied.extent( 0 ) != _device_cells.extent( 0 ) )
            throw std::invalid_argument(
                "DownwardSweep::set_cell_occupancy: the occupancy's extent "
                "differs from the cell count of the last setup()" );
        if ( occ.generation == _cell_occupancy.generation )
            return;
        _cell_occupancy.occupied = occ.occupied;
        _cell_occupancy.num_empty = occ.num_empty;
        _cell_occupancy.generation = occ.generation;
        _m2l_active_stale = true;
    }

    // Number of cells with global_count == 0 in the stored occupancy.
    int num_empty_cells() const { return _cell_occupancy.num_empty; }

    // Generation of the stored occupancy (0 if none); diagnostic.
    std::uint64_t cell_occupancy_generation() const
    {
        return _cell_occupancy.generation;
    }

    // -----------------------------------------------------------------------
    // compact_m2l_lists()
    //
    // With no occupancy set, returns at once and the kernels run the built
    // lists. Otherwise keeps a copy of the built lists (m2l_interaction_list())
    // and points the M2L members at compacted copies: target rows and
    // fallback pairs with an empty target, and entries with an empty source,
    // are removed, entry order within a row is kept, and the per-depth
    // offsets are recomputed. Recomputed only when the build count or the
    // occupancy changed.
    //
    // Throws std::logic_error if the occupancy is for another cell count
    // (setup() changed the cells and no set_cell_occupancy() followed), or
    // if a build reused the compaction's output buffers.
    // Public because CUDA forbids extended lambdas in private member
    // functions.
    // -----------------------------------------------------------------------
    void compact_m2l_lists();

    // Number of unique M2L operators realized by the last
    // build_interaction_list_device(); equals m2l_realized_keys().size(), and
    // equals m2l_op_table().extent( 2 ) whenever that count is non-zero.
    int m2l_n_unique_ops() const
    {
        return static_cast<int>( _m2l_realized_keys.size() );
    }

    // Number of distinct canonical M2L keys the last build demanded, per
    // rank and unreduced; always >= m2l_n_unique_ops(). Returns -1 without
    // CANOPY_ENABLE_PROFILING or before the first build (0 is a legal
    // count). A lower bound when m2l_demand_saturated() is true.
    int m2l_n_demanded_ops() const { return _m2l_demanded_op_count; }

    // Whether m2l_n_demanded_ops() stopped at M2L_DEMAND_COUNT_CAP. Always
    // false without CANOPY_ENABLE_PROFILING.
    bool m2l_demand_saturated() const { return _m2l_demand_saturated; }

    // Per-reason breakdown, in pairs, of the last build's per-pair fallback;
    // the first two sum to total_fallback_pair_count(). See the
    // _m2l_fallback_pairs_* declarations. All three return -1 without
    // CANOPY_ENABLE_PROFILING or before the first build.

    // Pairs refused a key by the classify pass's range guard
    // (KernelType::m2l_key_dd_max and M2L_KEY_OFFSET_MAX).
    long long m2l_n_fallback_pairs_range_guard() const
    {
        return _m2l_fallback_pairs_range_guard;
    }

    // Pairs whose key was hashed and then refused a column by the cap.
    long long m2l_n_fallback_pairs_count_cap() const
    {
        return _m2l_fallback_pairs_count_cap;
    }

    // Refused pairs dropped because their target depth is outside
    // [0, max_depth]. Must be zero: such a pair is never evaluated.
    long long m2l_n_fallback_pairs_depth_dropped() const
    {
        return _m2l_fallback_pairs_depth_dropped;
    }

    // Occupied-cell counts per depth for the cells this rank processes:
    // entry d is the number of cells at depth d, one entry per depth from 0
    // to max_depth. Empty before setup(). For a key_needs_level basis every
    // occupied depth multiplies the realized key count.
    std::vector<int> m2l_cells_at_depth() const
    {
        std::vector<int> counts( _all_at_depth_local.size() );
        for ( std::size_t d = 0; d < _all_at_depth_local.size(); ++d )
            counts[d] = static_cast<int>( _all_at_depth_local[d].size() );
        return counts;
    }

    // -----------------------------------------------------------------------
    // shared_slot — the slot map of the shared-cell exchange buffers.
    //
    //     shared_slot(i, ci, c, s)
    //         = i * shared_slots_per_cell
    //           + ci * NCompSlots
    //           + c * sets_per_component + s
    //
    // Flattening order, which all three shared-cell loops must agree on:
    //   i  - index into _shared_snapshot_indices, i.e. the i-th shared cell
    //        at the current depth, NOT a cell index. 0 <= i < nshared.
    //   ci - coefficient index within the cell. 0 <= ci < coeffs_per_cell.
    //        Major over (c, s), as the locals view's LayoutRight second
    //        extent is.
    //   c  - component. 0 <= c < NComps. Major over s.
    //   s  - set. 0 <= s < sets_per_component. Minor, so
    //        `c * sets_per_component + s` is exactly the locals view's third
    //        index.
    //
    // The map is a bijection onto [0, nshared * shared_slots_per_cell),
    // checked at run time by the counters under "Shared-cell slot coverage".
    // Called by the snapshot pack, the Allreduce pack and the Allreduce
    // unpack, all on host.
    // -----------------------------------------------------------------------
    static int shared_slot( int i, int ci, int c, int s )
    {
        return i * shared_slots_per_cell + ci * NCompSlots +
               c * sets_per_component + s;
    }

    // -----------------------------------------------------------------------
    // Shared-cell slot coverage.
    //
    // Reset at the top of every execute() and accumulated over its shared
    // depths. Together they state that shared_slot is a bijection onto
    // [0, nshared * shared_slots_per_cell) and every loop covers it:
    //
    //   shared_slot_expected()  > 0                       non-vacuous
    //   shared_snapshot_writes() == shared_slot_expected()
    //   shared_pack_writes()     == shared_slot_expected()
    //   shared_unpack_writes()   == shared_slot_expected()
    //   shared_slot_aliased()   == 0    no slot written twice by one loop
    //   shared_slot_unwritten() == 0    no slot left unwritten by a loop
    //
    // Asserted by tests/tstFarFieldContract.hpp.
    // -----------------------------------------------------------------------
    long long shared_slot_expected() const { return _shared_slot_expected; }
    long long shared_snapshot_writes() const
    {
        return _shared_snapshot_writes;
    }
    long long shared_pack_writes() const { return _shared_pack_writes; }
    long long shared_unpack_writes() const { return _shared_unpack_writes; }
    long long shared_slot_aliased() const { return _shared_slot_aliased; }
    long long shared_slot_unwritten() const { return _shared_slot_unwritten; }

    // The basis's auxiliary tables, borrowed from the UpwardSweep at
    // setup(). Empty before setup(). Shared code must not name a member of
    // this struct — a basis whose aux_tables_type is empty has none.
    const aux_tables_type& aux() const { return _aux; }

    // Per-pair fallback for the depth-`depth` slice of the fallback table.
    void run_m2l_fallback_at_depth( int depth );

    // Fused team-per-target M2L kernel over targets
    // [target_index_lo, target_index_hi) of `csr_targets`; see the definition.
    // Public because CUDA forbids extended lambdas in private member
    // functions.
    void run_m2l_fused(
        const Kokkos::View<int*, memory_space>& csr_targets,
        const Kokkos::View<int*, memory_space>& csr_offsets,
        const Kokkos::View<int*, memory_space>& csr_sources,
        const Kokkos::View<int*, memory_space>& csr_op_idx,
        int target_index_lo, int target_index_hi );


    template <class PositionType>
    void run_l2p( const PositionType& particle_positions,
                  const potential_view_type& potential_out,
                  const gradient_view_type& gradient_out,
                  bool compute_gradient );

    // Receive the source multipoles M2L needs from remote ranks.
    void exchange_multipoles_for_m2l(
        const typename UpwardSweep<MemorySpace, ExecutionSpace,
                                   KernelType>::coeff_view_type& multipoles,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Snapshot shared-cell locals at a given depth into _shared_snapshot_buf.
    // Must be called immediately before run_m2l_at_depth(depth) so the
    // allreduce sums only the M2L delta; summing cumulative locals would
    // count the inherited L2L contribution nprocs times.
    void snapshot_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Allreduce the M2L deltas at shared cells at a given depth.
    void allreduce_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Point-to-point exchange of local coefficients after L2L at a depth:
    // children owners receive from parent owners.
    void exchange_locals_after_l2l_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

  private:
    // Occupancy compaction state (set_cell_occupancy, compact_m2l_lists).
    // _cell_occupancy holds only the public fields of the occupancy last
    // handed in (generation 0: none); _own_cell_occupancy backs the
    // std::vector<CellInfo> overload.
    CellOccupancy<memory_space> _cell_occupancy;
    CellOccupancy<memory_space> _own_cell_occupancy;
    bool _m2l_active_stale = true;

    // Handle copy of the built lists, valid when _m2l_compacted_build_count
    // equals _interaction_list_build_count.
    m2l_interaction_list_type _m2l_built;
    int _m2l_compacted_build_count = -1;

    // Output buffers sized to the built lists; the M2L members are
    // subviews of them once compacted. *_row_pos and *_entry_pos are scan
    // scratch, one entry per built row (or fallback pair) plus one.
    Kokkos::View<int*, memory_space> _m2l_active_ns_targets;
    Kokkos::View<int*, memory_space> _m2l_active_ns_offsets;
    Kokkos::View<int*, memory_space> _m2l_active_ns_sources;
    Kokkos::View<int*, memory_space> _m2l_active_ns_op_idx;
    Kokkos::View<int*, memory_space> _m2l_active_ns_row_pos;
    Kokkos::View<int*, memory_space> _m2l_active_ns_entry_pos;
    Kokkos::View<int*, memory_space> _m2l_active_sh_targets;
    Kokkos::View<int*, memory_space> _m2l_active_sh_offsets;
    Kokkos::View<int*, memory_space> _m2l_active_sh_sources;
    Kokkos::View<int*, memory_space> _m2l_active_sh_op_idx;
    Kokkos::View<int*, memory_space> _m2l_active_sh_row_pos;
    Kokkos::View<int*, memory_space> _m2l_active_sh_entry_pos;
    Kokkos::View<int*, memory_space> _m2l_active_fb_targets;
    Kokkos::View<int*, memory_space> _m2l_active_fb_sources;
    Kokkos::View<int*, memory_space> _m2l_active_fb_pos;
    // Host mirrors of the five *_pos Views, allocated with them;
    // compact_m2l_lists copies each whole View down once after its scan and
    // reads the boundaries from the mirror.
    using int_host_mirror_type =
        typename Kokkos::View<int*, memory_space>::host_mirror_type;
    int_host_mirror_type _m2l_active_ns_row_pos_h;
    int_host_mirror_type _m2l_active_ns_entry_pos_h;
    int_host_mirror_type _m2l_active_sh_row_pos_h;
    int_host_mirror_type _m2l_active_sh_entry_pos_h;
    int_host_mirror_type _m2l_active_fb_pos_h;
};

namespace detail
{

// Copy into out_* the rows of a target-major CSR whose target is occupied,
// keeping in each such row only the entries whose source is occupied, in
// their order; rows left with no entry are dropped. On return row_pos(k) is
// the number of kept rows before built row k (k in [0, n_rows]) and
// entry_pos(n_rows) the number of kept entries. All views have the extents
// of the built CSR; row_pos and entry_pos have n_rows + 1 entries.
template <class ExecutionSpace, class OccView, class IntView>
void compact_csr_by_occupancy( const OccView& occ, const IntView& targets,
                               const IntView& offsets, const IntView& sources,
                               const IntView& op_idx, const IntView& out_targets,
                               const IntView& out_offsets,
                               const IntView& out_sources,
                               const IntView& out_op_idx, const IntView& row_pos,
                               const IntView& entry_pos )
{
    using policy = Kokkos::RangePolicy<ExecutionSpace>;
    const int n_rows = static_cast<int>( targets.extent( 0 ) );

    // out_offsets holds the per-row kept-entry count until the scatter.
    Kokkos::parallel_for(
        "m2l_active_count", policy( 0, n_rows ), KOKKOS_LAMBDA( const int k ) {
            int cnt = 0;
            if ( occ( targets( k ) ) )
                for ( int s = offsets( k ); s < offsets( k + 1 ); ++s )
                    cnt += occ( sources( s ) ) ? 1 : 0;
            out_offsets( k ) = cnt;
        } );
    Kokkos::parallel_scan(
        "m2l_active_entry_scan", policy( 0, n_rows + 1 ),
        KOKKOS_LAMBDA( const int k, int& update, const bool final ) {
            const int v = k < n_rows ? out_offsets( k ) : 0;
            if ( final )
                entry_pos( k ) = update;
            update += v;
        } );
    Kokkos::parallel_scan(
        "m2l_active_row_scan", policy( 0, n_rows + 1 ),
        KOKKOS_LAMBDA( const int k, int& update, const bool final ) {
            const int v = ( k < n_rows && out_offsets( k ) > 0 ) ? 1 : 0;
            if ( final )
                row_pos( k ) = update;
            update += v;
        } );
    Kokkos::parallel_for(
        "m2l_active_scatter", policy( 0, n_rows + 1 ),
        KOKKOS_LAMBDA( const int k ) {
            if ( k == n_rows )
            {
                out_offsets( row_pos( n_rows ) ) = entry_pos( n_rows );
                return;
            }
            const int e0 = entry_pos( k );
            if ( entry_pos( k + 1 ) == e0 )
                return;
            const int r = row_pos( k );
            out_targets( r ) = targets( k );
            out_offsets( r ) = e0;
            int j = e0;
            for ( int s = offsets( k ); s < offsets( k + 1 ); ++s )
            {
                if ( !occ( sources( s ) ) )
                    continue;
                out_sources( j ) = sources( s );
                out_op_idx( j ) = op_idx( s );
                ++j;
            }
        } );
    Kokkos::fence();
}

} // namespace detail

// ============================================================================
// Implementation
// ============================================================================

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::setup(
    const UpwardSweep<MemorySpace, ExecutionSpace, KernelType>& upward_sweep,
    int num_local_particles, TopologyChange topology )
{
    _num_local_particles = num_local_particles;

    _device_cells = upward_sweep.device_cells();
    _key_to_cell_idx = &upward_sweep.key_to_cell_idx();
    _d_cell_children = &upward_sweep.cell_children();
    _aux = upward_sweep.aux();
    _max_depth = upward_sweep.max_depth();

    const int num_cells = _device_cells.extent( 0 );

    // Third extent is NCompSlots = NComps * sets_per_component, flattened
    // as c * sets_per_component + s. See shared_slot.
    _locals =
        coeff_view_type( "locals", num_cells, coeffs_per_cell, NCompSlots );

    // Per-depth lists of cells this rank owns or shares, as in UpwardSweep.
    _leaves_at_depth_local.assign( _max_depth + 1, {} );
    _internals_at_depth_local.assign( _max_depth + 1, {} );
    _all_at_depth_local.assign( _max_depth + 1, {} );

    auto h_dc = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                     _device_cells );
    for ( int i = 0; i < num_cells; i++ )
    {
        const auto& dci = h_dc( i );
        bool processes =
            ( dci.owner_rank == _rank || dci.owner_rank == OWNER_SHARED );
        if ( !processes )
            continue;

        _all_at_depth_local[dci.depth].push_back( i );
        if ( dci.is_leaf )
            _leaves_at_depth_local[dci.depth].push_back( i );
        else
            _internals_at_depth_local[dci.depth].push_back( i );
    }

    _d_leaves_at_depth.clear();
    _d_internals_at_depth.clear();
    _d_all_at_depth.clear();
    _d_leaves_at_depth.resize( _max_depth + 1 );
    _d_internals_at_depth.resize( _max_depth + 1 );
    _d_all_at_depth.resize( _max_depth + 1 );

    for ( int d = 0; d <= _max_depth; d++ )
    {
        auto vec_to_view = [&]( const std::vector<int>& src,
                                Kokkos::View<int*, memory_space>& dest,
                                const char* label )
        {
            const size_t n = src.size();
            dest = Kokkos::View<int*, memory_space>( std::string( label ), n );
            if ( n > 0 )
            {
                auto h = Kokkos::create_mirror_view( dest );
                for ( size_t i = 0; i < n; i++ )
                    h( i ) = src[i];
                Kokkos::deep_copy( dest, h );
            }
        };

        vec_to_view( _leaves_at_depth_local[d], _d_leaves_at_depth[d],
                     "leaves_at_depth" );
        vec_to_view( _internals_at_depth_local[d], _d_internals_at_depth[d],
                     "internals_at_depth" );
        vec_to_view( _all_at_depth_local[d], _d_all_at_depth[d],
                     "all_at_depth" );
    }

    _particle_cell_idx = upward_sweep.particle_cell_idx();

    // TopologyChange::None keeps the device interaction list: it is built
    // from cell indices, depths, owners and the communication plan, none of
    // which changed, and reads no particle data.
    if ( topology == TopologyChange::None )
        return;

    // Drop everything indexed by cell or by this tree's op_idx. The operator
    // cache is keyed by canonical geometry and deliberately survives.
    _m2l_op_table = m2l_operators_type();
    _m2l_ns_csr_targets = Kokkos::View<int*, memory_space>();
    _m2l_ns_csr_offsets = Kokkos::View<int*, memory_space>();
    _m2l_ns_csr_sources = Kokkos::View<int*, memory_space>();
    _m2l_ns_csr_op_idx = Kokkos::View<int*, memory_space>();
    _m2l_sh_csr_targets = Kokkos::View<int*, memory_space>();
    _m2l_sh_csr_offsets = Kokkos::View<int*, memory_space>();
    _m2l_sh_csr_sources = Kokkos::View<int*, memory_space>();
    _m2l_sh_csr_op_idx = Kokkos::View<int*, memory_space>();
    _m2l_sh_csr_depth_offsets.clear();
    _m2l_fallback_targets = Kokkos::View<int*, memory_space>();
    _m2l_fallback_sources = Kokkos::View<int*, memory_space>();
    _m2l_fallback_offsets_host.clear();
    _m2l_fallback_count_per_active_depth.clear();
    _m2l_built = m2l_interaction_list_type();
    _m2l_compacted_build_count = -1;
    _m2l_active_ns_targets = Kokkos::View<int*, memory_space>();
    _m2l_active_ns_offsets = Kokkos::View<int*, memory_space>();
    _m2l_active_ns_sources = Kokkos::View<int*, memory_space>();
    _m2l_active_ns_op_idx = Kokkos::View<int*, memory_space>();
    _m2l_active_ns_row_pos = Kokkos::View<int*, memory_space>();
    _m2l_active_ns_entry_pos = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_targets = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_offsets = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_sources = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_op_idx = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_row_pos = Kokkos::View<int*, memory_space>();
    _m2l_active_sh_entry_pos = Kokkos::View<int*, memory_space>();
    _m2l_active_fb_targets = Kokkos::View<int*, memory_space>();
    _m2l_active_fb_sources = Kokkos::View<int*, memory_space>();
    _m2l_active_fb_pos = Kokkos::View<int*, memory_space>();
    _interaction_list_dirty = true;
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    build_interaction_list_device(
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    if ( !_interaction_list_dirty )
        return;

    // Scratch growth: reallocate only when a build needs more than the
    // extent, to max( n, 2 * extent ).
    auto grow_view = []( auto& view, const std::size_t n, const char* label )
    {
        if ( view.extent( 0 ) >= n )
            return false;
        using view_type = std::decay_t<decltype( view )>;
        view = view_type(
            Kokkos::view_alloc( std::string( label ),
                                Kokkos::WithoutInitializing ),
            std::max( n, 2 * view.extent( 0 ) ) );
        return true;
    };
    auto grow = [&grow_view]( auto& view, auto& mirror, const std::size_t n,
                              const char* label )
    {
        if ( grow_view( view, n, label ) )
            mirror = Kokkos::create_mirror_view( view );
    };

    // Stages 1-2 order the plan's M2L pairs by (target depth, target_idx),
    // then ascending unsigned source MortonKey (the plan's own list order,
    // CommunicationPlan::sort_interaction_lists), and flatten them into one
    // entry per target. Operator columns are admitted in first-occurrence
    // pair order, so the CSR, every op_idx and the fallback table depend on
    // this order.
    //
    // A shared target is computed on rank 0 only: its sources are at shared
    // depths, so every rank would compute the same M2L delta and the
    // allreduce would multiply it by nprocs. The plan emits a shared target's
    // pairs on rank 0 only, and stage 1 throws if one reaches another rank.
    using range_policy_s12 = Kokkos::RangePolicy<execution_space>;
    const int num_cells = static_cast<int>( _device_cells.extent( 0 ) );
    const std::size_t num_cells_sz = static_cast<std::size_t>( num_cells );
    const auto cells = _device_cells;
    const std::vector<std::pair<int, int>>& plan_pairs =
        comm_plan.m2l_emissions();
    const std::size_t n_list_pairs = plan_pairs.size();
    const int total_pairs_count = static_cast<int>( n_list_pairs );

    // S1: the pairs as (target, source) cell indices, uploaded.
    {
    CANOPY_SCOPED_TIMER_DETAILED(
        Canopy::Profiling::TIMER_ILIST_S1_COLLECT_ENTRIES );
    if ( comm_plan.built_m2l_list_storage() == M2LListStorage::Materialized )
    {
        // A Materialized plan holds both; they must agree.
        std::size_t n_in_lists = 0;
        for ( const auto& kv : comm_plan.m2l_interaction_lists() )
            n_in_lists += kv.second.size();
        if ( n_in_lists != n_list_pairs )
            throw std::logic_error(
                "Canopy::DownwardSweep: the communication plan's M2L pair "
                "count differs from the sum of its interaction-list sizes" );
    }
    grow_view( _s1_pairs, n_list_pairs, "ilist_s1_pairs" );
    if ( n_list_pairs > 0 )
    {
        const Kokkos::View<const std::pair<int, int>*, Kokkos::HostSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            h_pairs( plan_pairs.data(), n_list_pairs );
        Kokkos::deep_copy(
            Kokkos::subview( _s1_pairs,
                             Kokkos::make_pair( std::size_t( 0 ),
                                                n_list_pairs ) ),
            h_pairs );
    }
    } // S1

    // S2: per-cell ranks in (depth, cell index) order and in ascending key
    // order, then the pairs sorted by (target rank << 31) | source rank.
    // Both ranks are in [0, num_cells) and cells are indexed by int, so each
    // fits 31 bits; the keys are distinct, so the order is the same on every
    // backend.
    {
    CANOPY_SCOPED_TIMER_DETAILED(
        Canopy::Profiling::TIMER_ILIST_S2_SORT_BY_DEPTH );
    grow_view( _s2_cell_order, num_cells_sz, "ilist_s2_cell_order" );
    grow_view( _s2_tgt_rank, num_cells_sz, "ilist_s2_tgt_rank" );
    grow_view( _s2_cell_keys, num_cells_sz, "ilist_s2_cell_keys" );
    grow_view( _s2_key_idx, num_cells_sz, "ilist_s2_key_idx" );
    grow_view( _s2_src_rank, num_cells_sz, "ilist_s2_src_rank" );
    grow_view( _s2_pair_keys, n_list_pairs, "ilist_s2_pair_keys" );
    const auto cell_range = Kokkos::make_pair( 0, num_cells );
    const auto cell_order = Kokkos::subview( _s2_cell_order, cell_range );
    const auto cell_keys = Kokkos::subview( _s2_cell_keys, cell_range );
    const auto key_idx = Kokkos::subview( _s2_key_idx, cell_range );
    const auto pair_keys = Kokkos::subview(
        _s2_pair_keys, Kokkos::make_pair( 0, total_pairs_count ) );
    const auto tgt_rank = _s2_tgt_rank;
    const auto src_rank = _s2_src_rank;
    const auto d_pairs = _s1_pairs;
    const execution_space exec{};

    Kokkos::parallel_for(
        "ilist_s2_cell_sort_keys", range_policy_s12( 0, num_cells ),
        KOKKOS_LAMBDA( const int c ) {
            cell_order( c ) =
                ( static_cast<std::uint64_t>( cells( c ).depth ) << 32 ) |
                static_cast<std::uint64_t>( c );
            cell_keys( c ) = cells( c ).key;
            key_idx( c ) = c;
        } );
    Kokkos::sort( exec, cell_order );
    Kokkos::Experimental::sort_by_key( exec, cell_keys, key_idx );
    Kokkos::parallel_for(
        "ilist_s2_cell_ranks", range_policy_s12( 0, num_cells ),
        KOKKOS_LAMBDA( const int r ) {
            tgt_rank( static_cast<int>( cell_order( r ) & 0xFFFFFFFFu ) ) = r;
            src_rank( key_idx( r ) ) = r;
        } );
    Kokkos::parallel_for(
        "ilist_s2_pair_keys", range_policy_s12( 0, total_pairs_count ),
        KOKKOS_LAMBDA( const int p ) {
            const auto& pr = d_pairs( p );
            pair_keys( p ) =
                ( static_cast<std::uint64_t>( tgt_rank( pr.first ) ) << 31 ) |
                static_cast<std::uint64_t>( src_rank( pr.second ) );
        } );
    Kokkos::sort( exec, pair_keys );
    exec.fence();
    } // S2

    // S1: decode the sorted keys into the entry and pair Views. A pair opens
    // an entry where its target rank differs from the previous pair's; the
    // scan numbers the entries. An entry count is at most min( pairs, cells ),
    // so the entry Views are grown to that before the scan.
    int n_entries = 0;
    {
    CANOPY_SCOPED_TIMER_DETAILED(
        Canopy::Profiling::TIMER_ILIST_S1_COLLECT_ENTRIES );
    const std::size_t entry_cap = std::min( n_list_pairs, num_cells_sz );
    grow_view( _s3_entry_key, entry_cap, "ilist_s3_entry_key" );
    grow_view( _s3_entry_depth, entry_cap, "ilist_s3_entry_depth" );
    grow_view( _s3_entry_offset, entry_cap + 1, "ilist_s3_entry_offset" );
    grow_view( _s3_entry_target_idx, entry_cap, "ilist_s3_entry_target_idx" );
    grow_view( _s3_entry_shared, entry_cap, "ilist_s3_entry_shared" );
    grow_view( _s3_pair_source_key, n_list_pairs, "ilist_s3_pair_source_key" );
    grow_view( _s3_pair_source, n_list_pairs, "ilist_s3_pair_source" );

    const auto pair_keys = _s2_pair_keys;
    const auto cell_order = _s2_cell_order;
    const auto key_idx = _s2_key_idx;
    const auto e_key = _s3_entry_key;
    const auto e_depth = _s3_entry_depth;
    const auto e_offset = _s3_entry_offset;
    const auto e_target = _s3_entry_target_idx;
    const auto e_shared = _s3_entry_shared;
    const auto p_source = _s3_pair_source;
    const auto p_source_key = _s3_pair_source_key;
    const int owner_shared = OWNER_SHARED;

    if ( total_pairs_count > 0 )
        Kokkos::parallel_scan(
            "ilist_s1_fill_entries", range_policy_s12( 0, total_pairs_count ),
            KOKKOS_LAMBDA( const int p, int& update, const bool final ) {
                const std::uint64_t key = pair_keys( p );
                const std::uint64_t t_rank = key >> 31;
                const bool head =
                    ( p == 0 ) || ( ( pair_keys( p - 1 ) >> 31 ) != t_rank );
                if ( final )
                {
                    const int s =
                        key_idx( static_cast<int>( key & 0x7FFFFFFFu ) );
                    p_source( p ) = s;
                    p_source_key( p ) = cells( s ).key;
                    if ( head )
                    {
                        const int t = static_cast<int>(
                            cell_order( t_rank ) & 0xFFFFFFFFu );
                        e_key( update ) = cells( t ).key;
                        e_depth( update ) = cells( t ).depth;
                        e_target( update ) = t;
                        e_shared( update ) =
                            ( cells( t ).owner_rank == owner_shared ) ? 1 : 0;
                        e_offset( update ) = p;
                    }
                }
                if ( head )
                    ++update;
            },
            n_entries );
    Kokkos::deep_copy( Kokkos::subview( _s3_entry_offset, n_entries ),
                       total_pairs_count );

    if ( _rank != 0 && n_entries > 0 )
    {
        int n_shared = 0;
        Kokkos::parallel_reduce(
            "ilist_s1_shared_check", range_policy_s12( 0, n_entries ),
            KOKKOS_LAMBDA( const int e, int& n ) { n += e_shared( e ); },
            n_shared );
        if ( n_shared > 0 )
            throw std::logic_error(
                "Canopy::DownwardSweep: the communication plan has M2L pairs "
                "of a shared target on a rank other than 0" );
    }
    } // S1

    // -----------------------------------------------------------------------
    // Stage 3: map every (target, source) pair to a canonical M2L operator
    // key (max_d, dd, ii, jj, kk); pairs sharing a key share an operator.
    //
    // Unit grid: cell at depth d, index i has center (2i+1) * half_w_d, so
    // the difference of any two centers is an integer multiple of
    // half_w_max_d, where max_d = max(d_t, d_s), which is the unit length.
    // -----------------------------------------------------------------------
    const int total_pairs = total_pairs_count;
    grow_view( _s3_pair_op_idx, static_cast<std::size_t>( total_pairs ),
               "ilist_s3_pair_op_idx" );
    std::vector<M2LKey> ops;
    bool overflow_warned = false;

    // Read once so every key in stage 3 is tested against the same cap.
    const int effective_op_cap = m2l_effective_op_cap();

    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_PAIRS );
        // S3 classify: pure-integer pipeline, in execution_space. For each
        // pair (target, source) decode (d, ix, iy, iz) from both MortonKeys:
        //   dd    = d_s - d_t
        //   max_d = max(d_t, d_s)
        //   ii    = (2*ix_s+1 - 2^d_s) * 2^(max_d - d_s)
        //         - (2*ix_t+1 - 2^d_t) * 2^(max_d - d_t)   (jj, kk analogous)
        // which is the center difference in units of half_w_max_d, exactly,
        // then canonicalized.
        //
        // Each pair lowers its key's slot in _s3_slot_table to its own pair
        // index with atomic_min, a scan compacts the slots in first-occurrence
        // order, and the distinct keys are admitted in that order. The kernels
        // capture local copies of the member Views and constants, never this.
        constexpr int n_off = 2 * M2L_KEY_OFFSET_MAX + 1;
        constexpr int key_offset_max = M2L_KEY_OFFSET_MAX;
        constexpr int key_dd_max = M2L_KEY_DD_MAX;
        constexpr bool needs_dd = KernelType::key_needs_dd;
        const int max_depth = _max_depth;
        const int n_lvl = KernelType::key_needs_level ? _max_depth + 1 : 1;
        const int n_dd = needs_dd ? 2 * M2L_KEY_DD_MAX + 1 : 1;
        const std::size_t n_slots = static_cast<std::size_t>( n_lvl ) *
                                    static_cast<std::size_t>( n_dd ) *
                                    n_off * n_off * n_off;
        if ( n_slots > static_cast<std::size_t>( INT_MAX ) )
            throw std::runtime_error(
                "Canopy::DownwardSweep: the dense M2L key table would need "
                "more than INT_MAX slots" );
        if ( _s3_slot_table.extent( 0 ) != n_slots )
        {
            _s3_slot_table = Kokkos::View<int*, memory_space>(
                Kokkos::view_alloc( std::string( "ilist_s3_slot_table" ),
                                    Kokkos::WithoutInitializing ),
                n_slots );
            _s3_slot_table_dirty = true;
        }
        if ( _s3_slot_table_dirty )
            Kokkos::deep_copy( _s3_slot_table, INT_MAX );

        const std::size_t n_pairs_sz = static_cast<std::size_t>( total_pairs );
        grow_view( _s3_pair_slot, n_pairs_sz, "ilist_s3_pair_slot" );
        grow( _s3_distinct, _s3_distinct_h, std::min( n_pairs_sz, n_slots ),
              "ilist_s3_distinct" );
        if ( !_s3_key_outside.is_allocated() )
        {
            _s3_key_outside =
                Kokkos::View<int, memory_space>( "ilist_s3_key_outside" );
            _s3_key_outside_h = Kokkos::create_mirror_view( _s3_key_outside );
        }
        Kokkos::deep_copy( _s3_key_outside, 0 );

        const auto table = _s3_slot_table;
        const auto pair_slot = _s3_pair_slot;
        const auto distinct = _s3_distinct;
        const auto key_outside = _s3_key_outside;
        const auto d_pair_op_idx = _s3_pair_op_idx;
        const auto d_entry_key = _s3_entry_key;
        const auto d_entry_depth = _s3_entry_depth;
        const auto d_entry_offset = _s3_entry_offset;
        const auto d_pair_source_key = _s3_pair_source_key;
        using team_policy = Kokkos::TeamPolicy<execution_space>;
        using team_member = typename team_policy::member_type;

        // Slot -> canonical key, the inverse of the encoding in the classify.
        auto slot_key = [&]( int slot )
        {
            M2LKey k;
            k.kk = slot % n_off - M2L_KEY_OFFSET_MAX;
            slot /= n_off;
            k.jj = slot % n_off - M2L_KEY_OFFSET_MAX;
            slot /= n_off;
            k.ii = slot % n_off - M2L_KEY_OFFSET_MAX;
            slot /= n_off;
            k.dd = needs_dd ? slot % n_dd - M2L_KEY_DD_MAX : 0;
            k.max_d = slot / n_dd;
            return k;
        };

        _s3_slot_table_dirty = true;

        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_SHARD );
        // One team per target, its pairs over the team's threads. The plain
        // load skips the atomic for a pair later than the slot's holder.
        Kokkos::parallel_for(
            "ilist_s3_classify_device",
            team_policy( n_entries, Kokkos::AUTO ),
            KOKKOS_LAMBDA( const team_member& member ) {
                const int ei = member.league_rank();
                const int d_t = d_entry_depth( ei );
                int ix_t, iy_t, iz_t;
                int d_t_decoded;
                decode_morton( d_entry_key( ei ), d_t_decoded, ix_t, iy_t,
                               iz_t );
                (void)d_t_decoded;
                const int pow2_dt = 1 << d_t;
                const int two_ix_t_off = 2 * ix_t + 1 - pow2_dt;
                const int two_iy_t_off = 2 * iy_t + 1 - pow2_dt;
                const int two_iz_t_off = 2 * iz_t + 1 - pow2_dt;

                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange( member, d_entry_offset( ei ),
                                             d_entry_offset( ei + 1 ) ),
                    [&]( const int p ) {
                        int d_s, ix_s, iy_s, iz_s;
                        decode_morton( d_pair_source_key( p ), d_s, ix_s,
                                       iy_s, iz_s );

                        const int dd = d_s - d_t;
                        const int max_d = ( d_s > d_t ) ? d_s : d_t;
                        const int shift_s = max_d - d_s;
                        const int shift_t = max_d - d_t;
                        const int pow2_ds = 1 << d_s;
                        const long long ii64 =
                            static_cast<long long>( 2 * ix_s + 1 - pow2_ds )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_ix_t_off )
                                * ( 1LL << shift_t );
                        const long long jj64 =
                            static_cast<long long>( 2 * iy_s + 1 - pow2_ds )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_iy_t_off )
                                * ( 1LL << shift_t );
                        const long long kk64 =
                            static_cast<long long>( 2 * iz_s + 1 - pow2_ds )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_iz_t_off )
                                * ( 1LL << shift_t );
                        const int ii = static_cast<int>( ii64 );
                        const int jj = static_cast<int>( jj64 );
                        const int kk = static_cast<int>( kk64 );

                        int slot = -1;
                        if ( max_d >= 0 && max_d <= max_depth &&
                             Kokkos::abs( dd ) <= key_dd_max &&
                             Kokkos::abs( ii ) <= key_offset_max &&
                             Kokkos::abs( jj ) <= key_offset_max &&
                             Kokkos::abs( kk ) <= key_offset_max )
                        {
                            const M2LKey key = KernelType::canonicalize_key(
                                M2LKey{ max_d, dd, ii, jj, kk } );
                            const int lv = key.max_d;
                            const int dv =
                                needs_dd ? key.dd + key_dd_max : key.dd;
                            if ( lv < 0 || lv >= n_lvl || dv < 0 ||
                                 dv >= n_dd ||
                                 Kokkos::abs( key.ii ) > key_offset_max ||
                                 Kokkos::abs( key.jj ) > key_offset_max ||
                                 Kokkos::abs( key.kk ) > key_offset_max )
                            {
                                key_outside() = 1;
                            }
                            else
                            {
                                slot = ( ( ( lv * n_dd + dv ) * n_off +
                                           key.ii + key_offset_max ) *
                                             n_off +
                                         key.jj + key_offset_max ) *
                                           n_off +
                                       key.kk + key_offset_max;
                                if ( table( slot ) > p )
                                    Kokkos::atomic_min( &table( slot ), p );
                            }
                        }
                        pair_slot( p ) = slot;
                    } );
            } );
        Kokkos::deep_copy( _s3_key_outside_h, key_outside );
        } // S3a

        // Set by a pair whose canonical key fell outside the table, which a
        // basis whose canonicalize_key disagrees with key_needs_level or
        // key_needs_dd would cause.
        if ( _s3_key_outside_h() )
            throw std::logic_error(
                "Canopy::DownwardSweep: canonicalize_key produced a key "
                "outside the dense M2L key table; the basis's "
                "key_needs_level / key_needs_dd disagree with it" );

        int n_distinct = 0;
        {
        CANOPY_SCOPED_TIMER_DETAILED( Canopy::Profiling::TIMER_ILIST_S3_MERGE );
        // The pairs that hold their slot are the first occurrences; the scan
        // writes their slots in first-occurrence order and gives each its
        // key's column (-1 past the cap).
        const int op_cap = effective_op_cap;
        Kokkos::parallel_scan(
            "ilist_s3_compact",
            Kokkos::RangePolicy<execution_space>( 0, total_pairs ),
            KOKKOS_LAMBDA( const int p, int& update, const bool final ) {
                const int s = pair_slot( p );
                if ( s >= 0 && table( s ) == p )
                {
                    if ( final )
                    {
                        distinct( update ) = s;
                        d_pair_op_idx( p ) = ( update < op_cap ) ? update : -1;
                    }
                    ++update;
                }
            },
            n_distinct );
        Kokkos::deep_copy(
            Kokkos::subview( _s3_distinct_h,
                             Kokkos::make_pair( 0, n_distinct ) ),
            Kokkos::subview( distinct, Kokkos::make_pair( 0, n_distinct ) ) );
        const std::size_t n_distinct_sz =
            static_cast<std::size_t>( n_distinct );

#ifdef CANOPY_ENABLE_PROFILING
        {
        // The distinct list holds every key once, before the op-count cap,
        // so its length is the demanded count.
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_INSTRUMENTATION );
        const std::size_t demand_cap =
            static_cast<std::size_t>( M2L_DEMAND_COUNT_CAP );
        _m2l_demand_saturated = n_distinct_sz > demand_cap;
        _m2l_demanded_op_count =
            static_cast<int>( std::min( n_distinct_sz, demand_cap ) );
        }
#endif

        // Admission in first-occurrence order: key i gets column i while
        // i < effective_op_cap, and the rest route to fallback.
        const int n_admitted =
            std::max( 0, std::min( n_distinct, effective_op_cap ) );
        ops.reserve( static_cast<std::size_t>( n_admitted ) );
        for ( int i = 0; i < n_admitted; ++i )
            ops.push_back( slot_key( _s3_distinct_h( i ) ) );
        if ( n_distinct > n_admitted && !overflow_warned )
        {
            std::fprintf(
                stderr,
                "[Canopy] M2L op count exceeded cap %d "
                "(configured count cap %d, byte budget %zu B "
                "at %zu B per key); remaining pairs route to "
                "fallback path.\n",
                effective_op_cap, _m2l_op_count_cap,
                _m2l_op_table_byte_budget, KernelType::bytes_per_key );
            overflow_warned = true;
        }
        execution_space().fence();
        } // S3b

        {
        CANOPY_SCOPED_TIMER_DETAILED( Canopy::Profiling::TIMER_ILIST_S3_REMAP );
        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_REMAP_KERNELS );
        // Every other pair copies its key's first occurrence p0, whose entry
        // the compaction scan wrote and no thread here writes.
        Kokkos::parallel_for(
            "ilist_s3_remap_pairs",
            Kokkos::RangePolicy<execution_space>( 0, total_pairs ),
            KOKKOS_LAMBDA( const int p ) {
                const int s = pair_slot( p );
                if ( s < 0 )
                {
                    d_pair_op_idx( p ) = -1;
                    return;
                }
                const int p0 = table( s );
                if ( p0 != p )
                    d_pair_op_idx( p ) = d_pair_op_idx( p0 );
            } );

#ifdef CANOPY_ENABLE_PROFILING
        // The per-reason fallback breakdown, each fallback pair under exactly
        // one reason. The depth test comes first, with the bounds the
        // fallback-table assembly uses; a pair's slot is -1 exactly when the
        // range guards refused it.
        FallbackBreakdown fb;
        Kokkos::parallel_reduce(
            "ilist_s3_remap_breakdown",
            Kokkos::RangePolicy<execution_space>( 0, n_entries ),
            KOKKOS_LAMBDA( const int ei, FallbackBreakdown& update ) {
                const int d = d_entry_depth( ei );
                const bool dropped = ( d < 0 || d > max_depth );
                const int pend = d_entry_offset( ei + 1 );
                for ( int p = d_entry_offset( ei ); p < pend; ++p )
                {
                    if ( d_pair_op_idx( p ) >= 0 )
                        continue;
                    if ( dropped )
                        ++update.dropped;
                    else if ( pair_slot( p ) < 0 )
                        ++update.range_guard;
                    else
                        ++update.count_cap;
                }
            },
            fb );
        _m2l_fallback_pairs_depth_dropped = fb.dropped;
        _m2l_fallback_pairs_range_guard = fb.range_guard;
        _m2l_fallback_pairs_count_cap = fb.count_cap;
#endif

        // Return every slot this build claimed to the empty sentinel.
        Kokkos::parallel_for(
            "ilist_s3_reset_slots",
            Kokkos::RangePolicy<execution_space>( 0, n_distinct ),
            KOKKOS_LAMBDA( const int i ) { table( distinct( i ) ) = INT_MAX; } );
        execution_space().fence();
        } // S3c kernels
        } // S3c
        _s3_slot_table_dirty = false;
    }

    const int n_unique_ops = static_cast<int>( ops.size() );

#ifdef CANOPY_ENABLE_PROFILING
    // Per-rank operator-table diagnostics, unreduced so the rank that runs
    // out of memory stays visible. n_demanded_ops equals n_unique_ops exactly
    // when nothing overflowed; otherwise n_unique_ops is pinned at
    // effective_cap. key_needs_level is printed because a level-carrying
    // basis realizes more keys on the same tree.
    if ( Profiling::reporting_enabled() )
    {
        std::printf( "[Canopy Diagnostics] M2L operator table: rank %d "
                     "n_unique_ops=%d n_demanded_ops=%d demand_saturated=%d "
                     "fb_range_guard=%lld fb_count_cap=%lld fb_dropped=%lld "
                     "bytes_per_key=%zu table_bytes=%zu "
                     "effective_cap=%d count_cap=%d byte_budget=%zu "
                     "key_needs_level=%d\n",
                     _rank, n_unique_ops, _m2l_demanded_op_count,
                     _m2l_demand_saturated ? 1 : 0,
                     _m2l_fallback_pairs_range_guard,
                     _m2l_fallback_pairs_count_cap,
                     _m2l_fallback_pairs_depth_dropped,
                     static_cast<std::size_t>( KernelType::bytes_per_key ),
                     static_cast<std::size_t>( n_unique_ops ) *
                         KernelType::bytes_per_key,
                     effective_op_cap, _m2l_op_count_cap,
                     _m2l_op_table_byte_budget,
                     KernelType::key_needs_level ? 1 : 0 );
        std::fflush( stdout );
    }
#endif

    // Copy, not move: stage 4 still reads `ops`.
    _m2l_realized_keys = ops;

    // -----------------------------------------------------------------------
    // Stage 4: fill the persistent operator cache with the canonical keys it
    // lacks, then assemble this tree's (Nt, Ns, n_unique_ops) table out of it
    // in memory_space by column index (see the _m2l_op_cache comment).
    //
    // The builder gets lengths; the keys stay integer. unit_w[d] is the
    // half-width at depth d, w_root / 2^d, exact in binary floating point. A
    // basis with key_needs_level = false must not read it.
    // -----------------------------------------------------------------------
    {
        const int Nt = KernelType::num_coeffs_per_cell;
        const int Ns = KernelType::m2l_num_src_coeffs;

        // The cache can exceed the cap when the budget or count cap was
        // lowered under it; those setters do not empty the cache.
        if ( _m2l_op_cache_size > effective_op_cap )
            clear_m2l_op_cache();

        // ---- 4a: build the operators the cache does not already hold. ----
        if ( n_unique_ops > 0 )
        {
            // The keys this tree realized that are not in the cache, in this
            // build's column order. `ops` is already distinct.
            std::vector<M2LKey> missing;
            for ( int op_idx = 0; op_idx < n_unique_ops; op_idx++ )
                if ( _m2l_op_cache_index.find( ops[op_idx] ) ==
                     _m2l_op_cache_index.end() )
                    missing.push_back( ops[op_idx] );

            if ( !missing.empty() )
            {
                // Overflow: emptying and refilling from this tree's keys
                // always fits, because stage 3 refused every
                // key past effective_op_cap.
                if ( static_cast<long long>( _m2l_op_cache_size ) +
                         static_cast<long long>( missing.size() ) >
                     static_cast<long long>( effective_op_cap ) )
                {
                    clear_m2l_op_cache();
                    missing = ops;
                }

                const int n_missing = static_cast<int>( missing.size() );
                const int first_col = _m2l_op_cache_size;
                _grow_m2l_op_cache( Nt, Ns, first_col + n_missing );

                CANOPY_SCOPED_TIMER_DETAILED(
                    Canopy::Profiling::TIMER_ILIST_S4_OP_TABLE_BUILD );

                std::vector<double> unit_w( _max_depth + 1, 0.0 );
                if ( _max_depth >= 0 )
                {
                    unit_w[0] = _root_half_width;
                    for ( int d = 1; d <= _max_depth; d++ )
                        unit_w[d] = unit_w[d - 1] * 0.5;
                }

                // build_m2l_operators runs on host, so it needs a HostSpace
                // aux. Built rather than mirrored because the sweep cannot
                // look inside the struct; build_aux_tables is deterministic,
                // so the bytes are identical to the device aux.
                const auto h_aux =
                    KernelType::template build_aux_tables<Kokkos::HostSpace>(
                        KernelType::max_order, _m2l_kernel_params );

                // Columns [first_col, first_col + n_missing) are contiguous
                // in a LayoutLeft view, so this subview is the operator set
                // the basis expects: column j is the operator for missing[j].
                auto dst = Kokkos::subview(
                    _m2l_op_cache, Kokkos::ALL, Kokkos::ALL,
                    Kokkos::make_pair( first_col, first_col + n_missing ) );

                // One call for the whole missing set, so a basis can share a
                // factorization across keys.
                KernelType::build_m2l_operators(
                    missing.data(), n_missing, unit_w.data(),
                    static_cast<int>( unit_w.size() ), _m2l_kernel_params,
                    h_aux, dst );

                for ( int j = 0; j < n_missing; j++ )
                    _m2l_op_cache_index.emplace( missing[j], first_col + j );
                _m2l_op_cache_size = first_col + n_missing;
                _m2l_op_keys_built += n_missing;
            }
        }

        // ---- 4b: assemble this tree's table from the cache. ----
        m2l_operators_type op_table(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "m2l_op_table" ),
            Nt, Ns, n_unique_ops > 0 ? n_unique_ops : 1 );

        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S4_OP_TABLE_COPY );
        if ( n_unique_ops > 0 )
        {
            // Each column's cache position, looked up by key every build:
            // ops[] is stage 3's first-occurrence order, which can
            // differ between builds of the same key set.
            Kokkos::View<int*, memory_space> src_col(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "m2l_op_src_col" ),
                n_unique_ops );
            auto h_src_col = Kokkos::create_mirror_view( src_col );
            for ( int op_idx = 0; op_idx < n_unique_ops; op_idx++ )
                h_src_col( op_idx ) =
                    _m2l_op_cache_index.at( ops[op_idx] );
            Kokkos::deep_copy( src_col, h_src_col );

            const long n_elem = static_cast<long>( Nt ) * Ns *
                                static_cast<long>( n_unique_ops );
            const Kokkos::RangePolicy<execution_space,
                                      Kokkos::IndexType<long>>
                policy( 0, n_elem );
            if constexpr ( Kokkos::SpaceAccessibility<
                               execution_space,
                               Kokkos::HostSpace>::accessible )
            {
                Kokkos::parallel_for(
                    "m2l_op_table_gather", policy,
                    M2LOpTableGather<m2l_host_operators_type>{
                        _m2l_op_cache, op_table, src_col, Nt, Ns } );
            }
            else
            {
                _sync_m2l_op_cache_device();
                Kokkos::parallel_for(
                    "m2l_op_table_gather", policy,
                    M2LOpTableGather<m2l_operators_type>{
                        _m2l_op_cache_device, op_table, src_col, Nt,
                        Ns } );
            }
            execution_space().fence();
        }
        }
        _m2l_op_table = op_table;
    }

    // -----------------------------------------------------------------------
    // Stage 5: build target-major CSRs, partitioned by target sharedness, in
    // execution_space. Pairs with op_idx == -1 stay in the CSR (skipped by
    // the fused kernel) and are also entered into the per-depth fallback
    // tables, so each pair is processed by exactly one path.
    //
    // Entries are in (depth, target_idx) order, so each partition keeps that
    // order and run_m2l_at_depth(d) operates on the contiguous depth-d slice
    // of the shared CSR given by _m2l_sh_csr_depth_offsets. The fallback
    // table holds the op_idx < 0 pairs of entries whose depth is in
    // [0, max_depth], in entry and pair order. The output Views are allocated
    // fresh on every build: compact_m2l_lists's alias check relies on it.
    // -----------------------------------------------------------------------
    {
        using team_policy = Kokkos::TeamPolicy<execution_space>;
        using team_member = typename team_policy::member_type;
        using range_policy = Kokkos::RangePolicy<execution_space>;
        const int max_depth = _max_depth;
        // Shared-target counts by clamp( depth + 1, 0, max_depth + 2 ), then
        // fallback counts by depth.
        const int n_hist_sh = _max_depth + 3;
        const int n_hist = n_hist_sh + _max_depth + 1;

        const auto e_target = _s3_entry_target_idx;
        const auto e_depth = _s3_entry_depth;
        const auto e_shared = _s3_entry_shared;
        const auto e_offset = _s3_entry_offset;
        const auto p_source = _s3_pair_source;
        const auto p_op_idx = _s3_pair_op_idx;

        int n_sh = 0;
        int n_sh_pairs = 0;
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_CSR_PARTITION_SORT );
            const std::size_t n_entries_sz =
                static_cast<std::size_t>( n_entries );
            grow_view( _s5_entry_row, n_entries_sz, "ilist_s5_entry_row" );
            grow_view( _s5_entry_first, n_entries_sz, "ilist_s5_entry_first" );
            grow_view( _s5_entry_fb, n_entries_sz, "ilist_s5_entry_fb" );
            grow_view( _s5_entry_fb_first, n_entries_sz,
                       "ilist_s5_entry_fb_first" );
            grow( _s5_depth_hist, _s5_depth_hist_h,
                  static_cast<std::size_t>( n_hist ), "ilist_s5_depth_hist" );
            Kokkos::deep_copy(
                Kokkos::subview( _s5_depth_hist, Kokkos::make_pair( 0, n_hist ) ),
                0 );

            // Each entry's row in its CSR and first slot in its sources: the
            // shared counts before it, or the non-shared ones (its index or
            // pair offset less the shared counts).
            const auto e_row = _s5_entry_row;
            const auto e_first = _s5_entry_first;
            Kokkos::parallel_scan(
                "ilist_s5_partition_rows", range_policy( 0, n_entries ),
                KOKKOS_LAMBDA( const int e, int& update, const bool final ) {
                    const bool sh = e_shared( e ) != 0;
                    if ( final )
                        e_row( e ) = sh ? update : e - update;
                    if ( sh )
                        ++update;
                },
                n_sh );
            Kokkos::parallel_scan(
                "ilist_s5_partition_first", range_policy( 0, n_entries ),
                KOKKOS_LAMBDA( const int e, int& update, const bool final ) {
                    const bool sh = e_shared( e ) != 0;
                    if ( final )
                        e_first( e ) = sh ? update : e_offset( e ) - update;
                    if ( sh )
                        update += e_offset( e + 1 ) - e_offset( e );
                },
                n_sh_pairs );
            execution_space().fence();
        }
        const int n_ns = n_entries - n_sh;
        const int n_ns_pairs = total_pairs - n_sh_pairs;

        int total_fallback = 0;
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_FALLBACK_TABLE );
            // Each entry's fallback pair count (zero outside [0, max_depth])
            // and its first slot in the table.
            const auto e_fb = _s5_entry_fb;
            const auto e_fb_first = _s5_entry_fb_first;
            const auto hist = _s5_depth_hist;
            Kokkos::parallel_for(
                "ilist_s5_fallback_count",
                team_policy( n_entries, Kokkos::AUTO ),
                KOKKOS_LAMBDA( const team_member& member ) {
                    const int e = member.league_rank();
                    const int d = e_depth( e );
                    int n = 0;
                    if ( d >= 0 && d <= max_depth )
                        Kokkos::parallel_reduce(
                            Kokkos::TeamThreadRange( member, e_offset( e ),
                                                     e_offset( e + 1 ) ),
                            [&]( const int p, int& count ) {
                                if ( p_op_idx( p ) < 0 )
                                    ++count;
                            },
                            n );
                    Kokkos::single( Kokkos::PerTeam( member ), [&]() {
                        e_fb( e ) = n;
                        if ( n > 0 )
                            Kokkos::atomic_add( &hist( n_hist_sh + d ), n );
                    } );
                } );
            Kokkos::parallel_scan(
                "ilist_s5_fallback_first", range_policy( 0, n_entries ),
                KOKKOS_LAMBDA( const int e, int& update, const bool final ) {
                    if ( final )
                        e_fb_first( e ) = update;
                    update += e_fb( e );
                },
                total_fallback );
            execution_space().fence();
        }

        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_DEVICE_UPLOAD );
            auto alloc = []( const char* label, const int n )
            {
                return Kokkos::View<int*, memory_space>(
                    Kokkos::view_alloc( std::string( label ),
                                        Kokkos::WithoutInitializing ),
                    n );
            };
            // The offsets are zero-filled for their leading 0.
            _m2l_ns_csr_targets = alloc( "m2l_ns_csr_targets", n_ns );
            _m2l_ns_csr_offsets =
                Kokkos::View<int*, memory_space>( "m2l_ns_csr_offsets",
                                                  n_ns + 1 );
            _m2l_ns_csr_sources = alloc( "m2l_ns_csr_sources", n_ns_pairs );
            _m2l_ns_csr_op_idx = alloc( "m2l_ns_csr_op_idx", n_ns_pairs );
            _m2l_sh_csr_targets = alloc( "m2l_sh_csr_targets", n_sh );
            _m2l_sh_csr_offsets =
                Kokkos::View<int*, memory_space>( "m2l_sh_csr_offsets",
                                                  n_sh + 1 );
            _m2l_sh_csr_sources = alloc( "m2l_sh_csr_sources", n_sh_pairs );
            _m2l_sh_csr_op_idx = alloc( "m2l_sh_csr_op_idx", n_sh_pairs );
            _m2l_fallback_targets =
                alloc( "m2l_fallback_targets", total_fallback );
            _m2l_fallback_sources =
                alloc( "m2l_fallback_sources", total_fallback );
            execution_space().fence();
        }

        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_CSR_BUILD );
            int* const ns_targets = _m2l_ns_csr_targets.data();
            int* const ns_offsets = _m2l_ns_csr_offsets.data();
            int* const ns_sources = _m2l_ns_csr_sources.data();
            int* const ns_op_idx = _m2l_ns_csr_op_idx.data();
            int* const sh_targets = _m2l_sh_csr_targets.data();
            int* const sh_offsets = _m2l_sh_csr_offsets.data();
            int* const sh_sources = _m2l_sh_csr_sources.data();
            int* const sh_op_idx = _m2l_sh_csr_op_idx.data();
            const auto e_row = _s5_entry_row;
            const auto e_first = _s5_entry_first;
            const auto hist = _s5_depth_hist;
            Kokkos::parallel_for(
                "ilist_s5_csr_gather", team_policy( n_entries, Kokkos::AUTO ),
                KOKKOS_LAMBDA( const team_member& member ) {
                    const int e = member.league_rank();
                    const bool sh = e_shared( e ) != 0;
                    int* const targets = sh ? sh_targets : ns_targets;
                    int* const offsets = sh ? sh_offsets : ns_offsets;
                    int* const sources = sh ? sh_sources : ns_sources;
                    int* const op_idx = sh ? sh_op_idx : ns_op_idx;
                    const int row = e_row( e );
                    const int first = e_first( e );
                    const int pbeg = e_offset( e );
                    const int n = e_offset( e + 1 ) - pbeg;
                    Kokkos::single( Kokkos::PerTeam( member ), [&]() {
                        targets[row] = e_target( e );
                        offsets[row + 1] = first + n;
                        if ( sh )
                        {
                            int b = e_depth( e ) + 1;
                            b = b < 0 ? 0 : b;
                            b = b > max_depth + 2 ? max_depth + 2 : b;
                            Kokkos::atomic_add( &hist( b ), 1 );
                        }
                    } );
                    Kokkos::parallel_for(
                        Kokkos::TeamThreadRange( member, n ),
                        [&]( const int i ) {
                            sources[first + i] = p_source( pbeg + i );
                            op_idx[first + i] = p_op_idx( pbeg + i );
                        } );
                } );
            execution_space().fence();
        }

        if ( total_fallback > 0 )
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_FALLBACK_TABLE );
            const auto e_fb = _s5_entry_fb;
            const auto e_fb_first = _s5_entry_fb_first;
            const auto fb_targets = _m2l_fallback_targets;
            const auto fb_sources = _m2l_fallback_sources;
            Kokkos::parallel_for(
                "ilist_s5_fallback_fill", range_policy( 0, n_entries ),
                KOKKOS_LAMBDA( const int e ) {
                    if ( e_fb( e ) == 0 )
                        return;
                    int slot = e_fb_first( e );
                    const int t = e_target( e );
                    const int pend = e_offset( e + 1 );
                    for ( int p = e_offset( e ); p < pend; ++p )
                    {
                        if ( p_op_idx( p ) >= 0 )
                            continue;
                        fb_targets( slot ) = t;
                        fb_sources( slot ) = p_source( p );
                        ++slot;
                    }
                } );
            execution_space().fence();
        }

        // The O(max_depth) per-depth tables come to the host.
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S5_DEVICE_UPLOAD );
            const auto hist_range = Kokkos::make_pair( 0, n_hist );
            Kokkos::deep_copy( Kokkos::subview( _s5_depth_hist_h, hist_range ),
                               Kokkos::subview( _s5_depth_hist, hist_range ) );
            _m2l_sh_csr_depth_offsets.assign( _max_depth + 2, 0 );
            int below = 0;
            for ( int d = 0; d <= _max_depth + 1; d++ )
            {
                below += _s5_depth_hist_h( d );
                _m2l_sh_csr_depth_offsets[d] = below;
            }
            _m2l_fallback_offsets_host.assign( _max_depth + 2, 0 );
            _m2l_fallback_count_per_active_depth.assign( _max_depth + 1, 0 );
            for ( int d = 0; d <= _max_depth; d++ )
            {
                const int c = _s5_depth_hist_h( n_hist_sh + d );
                _m2l_fallback_count_per_active_depth[d] = c;
                _m2l_fallback_offsets_host[d + 1] =
                    _m2l_fallback_offsets_host[d] + c;
            }
        }
    }

    _interaction_list_dirty = false;
    _interaction_list_build_count++;
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    compact_m2l_lists()
{
    using int_view = Kokkos::View<int*, memory_space>;

    if ( _cell_occupancy.generation == 0 )
        return;
    if ( _cell_occupancy.occupied.extent( 0 ) != _device_cells.extent( 0 ) )
        throw std::logic_error(
            "DownwardSweep::compact_m2l_lists: the cell occupancy is for "
            "another cell count; call set_cell_occupancy() after setup()" );

    if ( _m2l_compacted_build_count != _interaction_list_build_count )
    {
        m2l_interaction_list_type built{
            _m2l_ns_csr_targets,  _m2l_ns_csr_offsets,
            _m2l_ns_csr_sources,  _m2l_ns_csr_op_idx,
            _m2l_sh_csr_targets,  _m2l_sh_csr_offsets,
            _m2l_sh_csr_sources,  _m2l_sh_csr_op_idx,
            _m2l_sh_csr_depth_offsets,
            _m2l_fallback_targets, _m2l_fallback_sources,
            _m2l_fallback_offsets_host };

        const int_view* buffers[] = {
            &_m2l_active_ns_targets, &_m2l_active_ns_offsets,
            &_m2l_active_ns_sources, &_m2l_active_ns_op_idx,
            &_m2l_active_sh_targets, &_m2l_active_sh_offsets,
            &_m2l_active_sh_sources, &_m2l_active_sh_op_idx,
            &_m2l_active_fb_targets, &_m2l_active_fb_sources };
        const int_view* built_views[] = {
            &built.ns_targets, &built.ns_offsets, &built.ns_sources,
            &built.ns_op_idx,  &built.sh_targets, &built.sh_offsets,
            &built.sh_sources, &built.sh_op_idx,  &built.fallback_targets,
            &built.fallback_sources };
        for ( const int_view* b : built_views )
            for ( const int_view* o : buffers )
                if ( b->data() != nullptr && b->data() == o->data() )
                    throw std::logic_error(
                        "DownwardSweep::compact_m2l_lists: the interaction "
                        "list build wrote into the compaction's output "
                        "buffers" );

        auto alloc = []( const char* label, std::size_t n )
        {
            return int_view(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    std::string( label ) ),
                n );
        };
        const std::size_t n_ns = built.ns_targets.extent( 0 );
        const std::size_t n_sh = built.sh_targets.extent( 0 );
        const std::size_t n_fb = built.fallback_targets.extent( 0 );
        _m2l_active_ns_targets = alloc( "m2l_active_ns_targets", n_ns );
        _m2l_active_ns_offsets =
            alloc( "m2l_active_ns_offsets", built.ns_offsets.extent( 0 ) );
        _m2l_active_ns_sources =
            alloc( "m2l_active_ns_sources", built.ns_sources.extent( 0 ) );
        _m2l_active_ns_op_idx =
            alloc( "m2l_active_ns_op_idx", built.ns_op_idx.extent( 0 ) );
        _m2l_active_ns_row_pos = alloc( "m2l_active_ns_row_pos", n_ns + 1 );
        _m2l_active_ns_entry_pos =
            alloc( "m2l_active_ns_entry_pos", n_ns + 1 );
        _m2l_active_sh_targets = alloc( "m2l_active_sh_targets", n_sh );
        _m2l_active_sh_offsets =
            alloc( "m2l_active_sh_offsets", built.sh_offsets.extent( 0 ) );
        _m2l_active_sh_sources =
            alloc( "m2l_active_sh_sources", built.sh_sources.extent( 0 ) );
        _m2l_active_sh_op_idx =
            alloc( "m2l_active_sh_op_idx", built.sh_op_idx.extent( 0 ) );
        _m2l_active_sh_row_pos = alloc( "m2l_active_sh_row_pos", n_sh + 1 );
        _m2l_active_sh_entry_pos =
            alloc( "m2l_active_sh_entry_pos", n_sh + 1 );
        _m2l_active_fb_targets = alloc( "m2l_active_fb_targets", n_fb );
        _m2l_active_fb_sources = alloc( "m2l_active_fb_sources", n_fb );
        _m2l_active_fb_pos = alloc( "m2l_active_fb_pos", n_fb + 1 );
        _m2l_active_ns_row_pos_h =
            Kokkos::create_mirror_view( _m2l_active_ns_row_pos );
        _m2l_active_ns_entry_pos_h =
            Kokkos::create_mirror_view( _m2l_active_ns_entry_pos );
        _m2l_active_sh_row_pos_h =
            Kokkos::create_mirror_view( _m2l_active_sh_row_pos );
        _m2l_active_sh_entry_pos_h =
            Kokkos::create_mirror_view( _m2l_active_sh_entry_pos );
        _m2l_active_fb_pos_h = Kokkos::create_mirror_view( _m2l_active_fb_pos );

        _m2l_built = std::move( built );
        _m2l_compacted_build_count = _interaction_list_build_count;
        _m2l_active_stale = true;
    }

    if ( !_m2l_active_stale )
        return;
    _m2l_active_stale = false;

    const auto& b = _m2l_built;
    _m2l_ns_csr_targets = b.ns_targets;
    _m2l_ns_csr_offsets = b.ns_offsets;
    _m2l_ns_csr_sources = b.ns_sources;
    _m2l_ns_csr_op_idx = b.ns_op_idx;
    _m2l_sh_csr_targets = b.sh_targets;
    _m2l_sh_csr_offsets = b.sh_offsets;
    _m2l_sh_csr_sources = b.sh_sources;
    _m2l_sh_csr_op_idx = b.sh_op_idx;
    _m2l_sh_csr_depth_offsets = b.sh_depth_offsets;
    _m2l_fallback_targets = b.fallback_targets;
    _m2l_fallback_sources = b.fallback_sources;
    _m2l_fallback_offsets_host = b.fallback_offsets;
    if ( _cell_occupancy.num_empty == 0 )
        return;

    const auto occ = _cell_occupancy.occupied;
    const auto range = []( int n ) { return Kokkos::make_pair( 0, n ); };

    const int n_ns = static_cast<int>( b.ns_targets.extent( 0 ) );
    if ( n_ns > 0 )
    {
        detail::compact_csr_by_occupancy<execution_space>(
            occ, b.ns_targets, b.ns_offsets, b.ns_sources, b.ns_op_idx,
            _m2l_active_ns_targets, _m2l_active_ns_offsets,
            _m2l_active_ns_sources, _m2l_active_ns_op_idx,
            _m2l_active_ns_row_pos, _m2l_active_ns_entry_pos );
        Kokkos::deep_copy( _m2l_active_ns_row_pos_h, _m2l_active_ns_row_pos );
        Kokkos::deep_copy( _m2l_active_ns_entry_pos_h,
                           _m2l_active_ns_entry_pos );
        const int rows = _m2l_active_ns_row_pos_h( n_ns );
        const int entries = _m2l_active_ns_entry_pos_h( n_ns );
        _m2l_ns_csr_targets = int_view( _m2l_active_ns_targets, range( rows ) );
        _m2l_ns_csr_offsets =
            int_view( _m2l_active_ns_offsets, range( rows + 1 ) );
        _m2l_ns_csr_sources =
            int_view( _m2l_active_ns_sources, range( entries ) );
        _m2l_ns_csr_op_idx = int_view( _m2l_active_ns_op_idx, range( entries ) );
    }

    const int n_sh = static_cast<int>( b.sh_targets.extent( 0 ) );
    if ( n_sh > 0 )
    {
        detail::compact_csr_by_occupancy<execution_space>(
            occ, b.sh_targets, b.sh_offsets, b.sh_sources, b.sh_op_idx,
            _m2l_active_sh_targets, _m2l_active_sh_offsets,
            _m2l_active_sh_sources, _m2l_active_sh_op_idx,
            _m2l_active_sh_row_pos, _m2l_active_sh_entry_pos );
        Kokkos::deep_copy( _m2l_active_sh_row_pos_h, _m2l_active_sh_row_pos );
        Kokkos::deep_copy( _m2l_active_sh_entry_pos_h,
                           _m2l_active_sh_entry_pos );
        for ( std::size_t d = 0; d < b.sh_depth_offsets.size(); ++d )
            _m2l_sh_csr_depth_offsets[d] =
                _m2l_active_sh_row_pos_h( b.sh_depth_offsets[d] );
        const int rows = _m2l_active_sh_row_pos_h( n_sh );
        const int entries = _m2l_active_sh_entry_pos_h( n_sh );
        _m2l_sh_csr_targets = int_view( _m2l_active_sh_targets, range( rows ) );
        _m2l_sh_csr_offsets =
            int_view( _m2l_active_sh_offsets, range( rows + 1 ) );
        _m2l_sh_csr_sources =
            int_view( _m2l_active_sh_sources, range( entries ) );
        _m2l_sh_csr_op_idx = int_view( _m2l_active_sh_op_idx, range( entries ) );
    }

    const int n_fb = static_cast<int>( b.fallback_targets.extent( 0 ) );
    if ( n_fb > 0 && !b.fallback_offsets.empty() )
    {
        using policy = Kokkos::RangePolicy<execution_space>;
        const auto fb_t = b.fallback_targets;
        const auto fb_s = b.fallback_sources;
        const auto out_t = _m2l_active_fb_targets;
        const auto out_s = _m2l_active_fb_sources;
        const auto pos = _m2l_active_fb_pos;
        Kokkos::parallel_scan(
            "m2l_active_fb_scan", policy( 0, n_fb + 1 ),
            KOKKOS_LAMBDA( const int p, int& update, const bool final ) {
                const int v =
                    ( p < n_fb && occ( fb_t( p ) ) && occ( fb_s( p ) ) ) ? 1
                                                                         : 0;
                if ( final )
                    pos( p ) = update;
                update += v;
            } );
        Kokkos::parallel_for(
            "m2l_active_fb_scatter", policy( 0, n_fb ),
            KOKKOS_LAMBDA( const int p ) {
                const int j = pos( p );
                if ( pos( p + 1 ) == j )
                    return;
                out_t( j ) = fb_t( p );
                out_s( j ) = fb_s( p );
            } );
        Kokkos::fence();
        Kokkos::deep_copy( _m2l_active_fb_pos_h, pos );
        for ( std::size_t d = 0; d < b.fallback_offsets.size(); ++d )
            _m2l_fallback_offsets_host[d] =
                _m2l_active_fb_pos_h( b.fallback_offsets[d] );
        const int kept = _m2l_fallback_offsets_host.back();
        _m2l_fallback_targets = int_view( out_t, range( kept ) );
        _m2l_fallback_sources = int_view( out_s, range( kept ) );
    }
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    exchange_multipoles_for_m2l(
        const typename UpwardSweep<MemorySpace, ExecutionSpace,
                                   KernelType>::coeff_view_type& multipoles,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_M2L_COMM );
    // Send our multipoles that other ranks' interaction lists need and
    // overwrite the remote cells' entries in our view with theirs.
    const auto& m2l = comm_plan.m2l_plan();

    // Group transfers by peer rank so we issue O(#peers) messages instead
    // of O(#cells). On Tuolumne the per-cell pattern exhausts Cray-MPICH's
    // internal request freelist at O(1e5) in-flight Isends.
    //
    // Both sender and receiver sort each peer's cell list by MortonKey so
    // pack/unpack order matches without an extra metadata exchange.
    std::map<int, std::vector<std::pair<MortonKey, int>>> send_by_peer_kv;
    for ( const auto& ct : m2l.sends )
    {
        auto it = _key_to_cell_idx->find( ct.cell_key );
        if ( it == _key_to_cell_idx->end() )
            continue;
        send_by_peer_kv[ct.remote_rank].emplace_back( ct.cell_key, it->second );
    }

    std::map<int, std::vector<std::pair<MortonKey, int>>> recv_by_peer_kv;
    for ( const auto& ct : m2l.receives )
    {
        auto it = _key_to_cell_idx->find( ct.cell_key );
        if ( it == _key_to_cell_idx->end() )
            continue;
        recv_by_peer_kv[ct.remote_rank].emplace_back( ct.cell_key, it->second );
    }

    auto sort_and_flatten =
        []( std::map<int, std::vector<std::pair<MortonKey, int>>>& in )
    {
        std::map<int, std::vector<int>> out;
        for ( auto& kv : in )
        {
            std::sort( kv.second.begin(), kv.second.end(),
                       []( const std::pair<MortonKey, int>& a,
                           const std::pair<MortonKey, int>& b )
                       { return a.first < b.first; } );
            auto& dst = out[kv.first];
            dst.reserve( kv.second.size() );
            for ( const auto& p : kv.second )
                dst.push_back( p.second );
        }
        return out;
    };

    auto sends_by_peer = sort_and_flatten( send_by_peer_kv );
    auto recvs_by_peer = sort_and_flatten( recv_by_peer_kv );

    detail::coalesced_view_exchange( multipoles, _comm, sends_by_peer,
                                     recvs_by_peer,
                                     /*accumulate_on_recv=*/false,
                                     _exch_bufs );
}

// -------------------------------------------------------------------------
// Fused team-per-target M2L kernel. Each team owns one target cell and walks
// its CSR source slice, driving the basis's three M2L stages:
//
//   KernelType::m2l_pre_cell   once per source cell in the slice,
//   KernelType::m2l_core       once per (target, source) pair,
//   KernelType::m2l_post_cell  once, after the slice, to write _locals.
//
// The sweep owns the traversal, team launch and scratch; the arithmetic and
// the operator set are the basis's, selected only by op_idx. Pairs with
// op_idx == -1 are skipped.
//
// The scratch is KernelType::m2l_scratch_bytes(NComps) raw bytes, zero-filled
// once per team and shared by all three stages; its layout is the basis's.
// A basis whose accumulator identity is not all-zero bytes must establish it
// itself.
//
// m2l_post_cell adds into _locals (no atomics), so it composes with the
// L2L-inherited state on shared targets.
// -------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::run_m2l_fused(
    const Kokkos::View<int*, memory_space>& csr_targets,
    const Kokkos::View<int*, memory_space>& csr_offsets,
    const Kokkos::View<int*, memory_space>& csr_sources,
    const Kokkos::View<int*, memory_space>& csr_op_idx,
    int target_index_lo, int target_index_hi )
{
    const int n_teams = target_index_hi - target_index_lo;
    if ( n_teams <= 0 )
        return;

    auto multipoles = _m2l_multipoles_view;
    auto locals = _locals;
    auto ops = _m2l_op_table;

    using team_policy = Kokkos::TeamPolicy<execution_space>;
    using member_t = typename team_policy::member_type;
    using scratch_space = typename execution_space::scratch_memory_space;

    using ScratchBytes = Kokkos::View<char*, scratch_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    // constexpr so the stages' internal extents stay compile-time and the
    // fused kernel unrolls.
    constexpr size_t scratch_bytes = KernelType::m2l_scratch_bytes( NComps );
    constexpr int scratch_bytes_int = static_cast<int>( scratch_bytes );

    team_policy policy( n_teams, Kokkos::AUTO );
    policy.set_scratch_size(
        0, Kokkos::PerTeam( ScratchBytes::shmem_size( scratch_bytes ) ) );

    Kokkos::parallel_for(
        "M2L_fused", policy, KOKKOS_LAMBDA( const member_t& team ) {
            const int k = target_index_lo + team.league_rank();
            const int target_cell = csr_targets( k );
            const int off_lo = csr_offsets( k );
            const int off_hi = csr_offsets( k + 1 );

            ScratchBytes scratch( team.team_scratch( 0 ), scratch_bytes );

            // Byte fill because the layout is the basis's; IEEE-754 zero is
            // all-zero bytes.
            Kokkos::parallel_for(
                Kokkos::TeamVectorRange( team, scratch_bytes_int ),
                [&]( int i ) { scratch( i ) = char( 0 ); } );
            team.team_barrier();

            for ( int s = off_lo; s < off_hi; s++ )
            {
                const int op_idx = csr_op_idx( s );
                if ( op_idx < 0 )
                    continue;
                const int src_cell = csr_sources( s );

                KernelType::m2l_pre_cell( team, multipoles, src_cell, ops,
                                          scratch );
                KernelType::m2l_core( team, multipoles, src_cell, ops, op_idx,
                                      scratch );
            }

            KernelType::m2l_post_cell( team, scratch, locals, target_cell,
                                       ops );
        } );
}

// -------------------------------------------------------------------------
// run_m2l_all: M2L for every nonshared target, all depths in one launch.
// Safe before the per-depth loop because the snapshot/allreduce touches only
// shared cells.
// -------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::run_m2l_all()
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_M2L_KERNEL );
    const int n_targets =
        static_cast<int>( _m2l_ns_csr_targets.extent( 0 ) );
    if ( n_targets == 0 )
        return;
    run_m2l_fused( _m2l_ns_csr_targets, _m2l_ns_csr_offsets,
                   _m2l_ns_csr_sources, _m2l_ns_csr_op_idx,
                   /*target_index_lo=*/0,
                   /*target_index_hi=*/n_targets );
    Kokkos::fence();
}

// -------------------------------------------------------------------------
// run_m2l_at_depth: M2L for shared targets at the given depth, plus the
// depth's fallback slice.
// -------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::run_m2l_at_depth(
    int depth )
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_M2L_KERNEL );
    if ( depth < 0 || depth > _max_depth )
        return;
    if ( !_m2l_sh_csr_depth_offsets.empty() )
    {
        const int lo = _m2l_sh_csr_depth_offsets[depth];
        const int hi = _m2l_sh_csr_depth_offsets[depth + 1];
        if ( hi > lo )
            run_m2l_fused( _m2l_sh_csr_targets, _m2l_sh_csr_offsets,
                           _m2l_sh_csr_sources, _m2l_sh_csr_op_idx, lo, hi );
    }
    run_m2l_fallback_at_depth( depth );
    Kokkos::fence();
}

// -------------------------------------------------------------------------
// Per-pair m2l_translate fallback at one depth, one team per pair, over
//   [_m2l_fallback_offsets_host[depth], _m2l_fallback_offsets_host[depth+1]).
// -------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    run_m2l_fallback_at_depth( int depth )
{
    if ( depth < 0 || depth > _max_depth ||
         _m2l_fallback_offsets_host.empty() )
        return;
    const int fb_begin = _m2l_fallback_offsets_host[depth];
    const int fb_end = _m2l_fallback_offsets_host[depth + 1];
    const int n_fb = fb_end - fb_begin;
    if ( n_fb == 0 )
        return;

    auto device_cells = _device_cells;
    auto fb_targets = _m2l_fallback_targets;
    auto fb_sources = _m2l_fallback_sources;
    auto locals = _locals;
    auto aux = _aux;
    auto multipoles = _m2l_multipoles_view;

    using team_policy = Kokkos::TeamPolicy<execution_space>;
    using member_t = typename team_policy::member_type;
    team_policy policy( n_fb, Kokkos::AUTO );

    Kokkos::parallel_for(
        "M2L_fallback", policy, KOKKOS_LAMBDA( const member_t& team ) {
            const int slot = fb_begin + team.league_rank();
            const int target_cell = fb_targets( slot );
            const int source_cell = fb_sources( slot );
            const auto& target_ci = device_cells( target_cell );
            const auto& src_ci = device_cells( source_cell );
            const scalar_type dx = src_ci.center[0] - target_ci.center[0];
            const scalar_type dy = src_ci.center[1] - target_ci.center[1];
            const scalar_type dz = src_ci.center[2] - target_ci.center[2];

            auto L_target = Kokkos::subview( locals, target_cell, Kokkos::ALL,
                                             Kokkos::ALL );
            KernelType::m2l_translate( team, multipoles, source_cell, dx, dy,
                                       dz, src_ci.half_width,
                                       target_ci.half_width, aux, L_target );
        } );
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::run_l2l_at_depth(
    int depth )
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_L2L_KERNEL );
    // Parents at `depth` translate to their children at `depth+1`, one team
    // per parent. Each child has one parent, so no atomics are needed.
    const int nparents =
        static_cast<int>( _internals_at_depth_local[depth].size() );
    if ( nparents == 0 )
        return;

    auto locals = _locals;
    auto device_cells = _device_cells;
    auto aux = _aux;
    auto& d_parents = _d_internals_at_depth[depth];
    auto children = *_d_cell_children;

    using team_policy = Kokkos::TeamPolicy<execution_space>;
    using team_member_type = typename team_policy::member_type;

    team_policy policy( nparents, Kokkos::AUTO );

    Kokkos::parallel_for(
        "L2L", policy, KOKKOS_LAMBDA( const team_member_type& team ) {
            const int league = team.league_rank();
            const int parent_cell = d_parents( league );
            const auto& parent_ci = device_cells( parent_cell );

            for ( int k = 0; k < 8; k++ )
            {
                const int ci = children( parent_cell, k );
                if ( ci < 0 )
                    break;
                const auto& ccell = device_cells( ci );

                const scalar_type dx = ccell.center[0] - parent_ci.center[0];
                const scalar_type dy = ccell.center[1] - parent_ci.center[1];
                const scalar_type dz = ccell.center[2] - parent_ci.center[2];

                auto L_child =
                    Kokkos::subview( locals, ci, Kokkos::ALL, Kokkos::ALL );
                KernelType::l2l_translate( team, locals, parent_cell, dx, dy,
                                           dz, ccell.half_width,
                                           parent_ci.half_width, aux, L_child );
            }
        } );

    Kokkos::fence();
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    snapshot_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    const auto& m2m = comm_plan.m2m_plan();
    _shared_snapshot_indices.clear();

    auto h_dc = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                     _device_cells );
    for ( MortonKey k : m2m.shared_cells )
    {
        auto it = _key_to_cell_idx->find( k );
        if ( it == _key_to_cell_idx->end() )
            continue;
        if ( h_dc( it->second ).depth == depth )
            _shared_snapshot_indices.push_back( it->second );
    }

    const int nshared = static_cast<int>( _shared_snapshot_indices.size() );
    const int total_slots = nshared * shared_slots_per_cell;
    // coeff_type() is the basis's coefficient identity element.
    _shared_snapshot_buf.assign( total_slots, coeff_type() );
    if ( nshared == 0 )
        return;

    _shared_slot_expected += total_slots;
    _shared_slot_marks.assign( total_slots, 0 );

    auto h_locals =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, _locals );
    for ( int i = 0; i < nshared; i++ )
    {
        const int cidx = _shared_snapshot_indices[i];
        for ( int ci = 0; ci < coeffs_per_cell; ci++ )
            for ( int c = 0; c < NComps; c++ )
                for ( int st = 0; st < sets_per_component; st++ )
                {
                    const int k = shared_slot( i, ci, c, st );
                    note_shared_slot( k, _shared_snapshot_writes );
                    _shared_snapshot_buf[k] =
                        h_locals( cidx, ci, c * sets_per_component + st );
                }
    }
    tally_shared_slots();
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    allreduce_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    (void)comm_plan; // shared_cell_indices already cached in snapshot
    const int nshared = static_cast<int>( _shared_snapshot_indices.size() );
    if ( nshared == 0 )
        return;

    const int total_slots = nshared * shared_slots_per_cell;

    std::vector<coeff_type> sendbuf( total_slots );
    std::vector<coeff_type> recvbuf( total_slots );

    _shared_slot_marks.assign( total_slots, 0 );

    auto h_locals =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, _locals );

    // sendbuf = current - snapshot (M2L delta on this rank)
    for ( int i = 0; i < nshared; i++ )
    {
        const int cidx = _shared_snapshot_indices[i];
        for ( int ci = 0; ci < coeffs_per_cell; ci++ )
            for ( int c = 0; c < NComps; c++ )
                for ( int st = 0; st < sets_per_component; st++ )
                {
                    const int k = shared_slot( i, ci, c, st );
                    note_shared_slot( k, _shared_pack_writes );
                    sendbuf[k] =
                        h_locals( cidx, ci, c * sets_per_component + st ) -
                        _shared_snapshot_buf[k];
                }
    }
    tally_shared_slots();

    MPI_Datatype mpi_scalar =
        ( sizeof( component_scalar_type ) == 8 ) ? MPI_DOUBLE : MPI_FLOAT;
    {
        CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_M2L_ALLREDUCE );
        MPI_Allreduce(
            reinterpret_cast<component_scalar_type*>( sendbuf.data() ),
            reinterpret_cast<component_scalar_type*>( recvbuf.data() ),
            scalars_per_coeff * total_slots, mpi_scalar, MPI_SUM, _comm );
    }

    // _locals[shared] = snapshot + summed delta
    for ( int i = 0; i < nshared; i++ )
    {
        const int cidx = _shared_snapshot_indices[i];
        for ( int ci = 0; ci < coeffs_per_cell; ci++ )
            for ( int c = 0; c < NComps; c++ )
                for ( int st = 0; st < sets_per_component; st++ )
                {
                    const int k = shared_slot( i, ci, c, st );
                    note_shared_slot( k, _shared_unpack_writes );
                    h_locals( cidx, ci, c * sets_per_component + st ) =
                        _shared_snapshot_buf[k] + recvbuf[k];
                }
    }
    tally_shared_slots();

    Kokkos::deep_copy( _locals, h_locals );
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::
    exchange_locals_after_l2l_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_L2L_COMM );
    // After L2L at `depth`, the parent's owner sends each child's updated
    // local to the child's owner.
    const auto& l2l = comm_plan.l2l_plan();

    auto h_dc = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                     _device_cells );

    // Each L2L plan entry's cell_key is the child's key. Keep children at
    // depth+1, group by peer and sort by MortonKey so pack and unpack align.
    std::map<int, std::vector<std::pair<MortonKey, int>>> send_by_peer_kv;
    for ( const auto& ct : l2l.sends )
    {
        auto it = _key_to_cell_idx->find( ct.cell_key );
        if ( it == _key_to_cell_idx->end() )
            continue;
        const int cidx = it->second;
        if ( h_dc( cidx ).depth != depth + 1 )
            continue;
        send_by_peer_kv[ct.remote_rank].emplace_back( ct.cell_key, cidx );
    }

    std::map<int, std::vector<std::pair<MortonKey, int>>> recv_by_peer_kv;
    for ( const auto& ct : l2l.receives )
    {
        auto it = _key_to_cell_idx->find( ct.cell_key );
        if ( it == _key_to_cell_idx->end() )
            continue;
        const int cidx = it->second;
        if ( h_dc( cidx ).depth != depth + 1 )
            continue;
        recv_by_peer_kv[ct.remote_rank].emplace_back( ct.cell_key, cidx );
    }

    if ( send_by_peer_kv.empty() && recv_by_peer_kv.empty() )
        return;

    auto sort_and_flatten =
        []( std::map<int, std::vector<std::pair<MortonKey, int>>>& in )
    {
        std::map<int, std::vector<int>> out;
        for ( auto& kv : in )
        {
            std::sort( kv.second.begin(), kv.second.end(),
                       []( const std::pair<MortonKey, int>& a,
                           const std::pair<MortonKey, int>& b )
                       { return a.first < b.first; } );
            auto& dst = out[kv.first];
            dst.reserve( kv.second.size() );
            for ( const auto& p : kv.second )
                dst.push_back( p.second );
        }
        return out;
    };

    auto sends_by_peer = sort_and_flatten( send_by_peer_kv );
    auto recvs_by_peer = sort_and_flatten( recv_by_peer_kv );

    // Received locals accumulate into the child's local (child owner may
    // already have M2L contributions in place).
    detail::coalesced_view_exchange( _locals, _comm, sends_by_peer,
                                     recvs_by_peer,
                                     /*accumulate_on_recv=*/true,
                                     _exch_bufs );
}

template <class MemorySpace, class ExecutionSpace, class KernelType>
template <class PositionType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::run_l2p(
    const PositionType& particle_positions,
    const potential_view_type& potential_out,
    const gradient_view_type& gradient_out, bool compute_gradient )
{
    CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_L2P );
    auto locals = _locals;
    auto device_cells = _device_cells;
    auto particle_cell_idx = _particle_cell_idx;
    const int N = _num_local_particles;

    Kokkos::parallel_for(
        "L2P", Kokkos::RangePolicy<execution_space>( 0, N ),
        KOKKOS_LAMBDA( int p ) {
            const int cidx = particle_cell_idx( p );
            if ( cidx < 0 )
                return;

            const auto& dci = device_cells( cidx );
            if ( !dci.is_leaf )
                return; // should not happen, but be safe

            const scalar_type px =
                static_cast<scalar_type>( particle_positions( p, 0 ) );
            const scalar_type py =
                static_cast<scalar_type>( particle_positions( p, 1 ) );
            const scalar_type pz =
                static_cast<scalar_type>( particle_positions( p, 2 ) );

            const scalar_type dx = px - dci.center[0];
            const scalar_type dy = py - dci.center[1];
            const scalar_type dz = pz - dci.center[2];

            scalar_type phi[NComps];

            GradWriter writer{ gradient_out, p };
            KernelType::l2p_evaluate( locals, cidx, dx, dy, dz,
                                      dci.half_width, phi, writer,
                                      compute_gradient );

            // Accumulate potential (caller has zeroed or initialized)
            for ( int c = 0; c < NComps; c++ )
                potential_out( p, c ) += phi[c];
        } );

    Kokkos::fence();

}

template <class MemorySpace, class ExecutionSpace, class KernelType>
template <class PositionType>
void DownwardSweep<MemorySpace, ExecutionSpace, KernelType>::execute(
    const typename UpwardSweep<MemorySpace, ExecutionSpace,
                               KernelType>::coeff_view_type& multipoles,
    const PositionType& particle_positions,
    const potential_view_type& potential_out,
    const gradient_view_type& gradient_out, bool compute_gradient,
    const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan )
{
    CANOPY_RESET_TIMERS();
    {
        CANOPY_SCOPED_TIMER( Canopy::Profiling::TIMER_DOWNWARD_TOTAL );
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_DN_ZERO_LOCALS );
            // coeff_type() is the basis's coefficient identity element.
            Kokkos::deep_copy( _locals, coeff_type() );
            Kokkos::fence();
        }

        _m2l_multipoles_view = multipoles;

        // Shared-cell slot coverage is per solve.
        _shared_slot_expected = 0;
        _shared_snapshot_writes = 0;
        _shared_pack_writes = 0;
        _shared_unpack_writes = 0;
        _shared_slot_aliased = 0;
        _shared_slot_unwritten = 0;

        // Rebuilds only if dirty.
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_DN_BUILD_ILIST );
            build_interaction_list_device( comm_plan );
            {
                CANOPY_SCOPED_TIMER_DETAILED(
                    Canopy::Profiling::TIMER_DN_COMPACT_M2L );
                compact_m2l_lists();
            }
        }

        exchange_multipoles_for_m2l( multipoles, comm_plan );

        run_m2l_all();

        // Layer-by-layer: snapshot shared, M2L (shared targets only),
        // allreduce shared M2L delta, L2L, exchange children.
        for ( int d = 0; d <= _max_depth; d++ )
        {
            {
                CANOPY_SCOPED_TIMER_DETAILED(
                    Canopy::Profiling::TIMER_DN_PRE_M2L );
                snapshot_shared_locals_at_depth( d, comm_plan );
            }
            {
                CANOPY_SCOPED_TIMER_DETAILED(
                    Canopy::Profiling::TIMER_DN_M2L_CALL );
                run_m2l_at_depth( d );
            }
            {
                CANOPY_SCOPED_TIMER_DETAILED(
                    Canopy::Profiling::TIMER_DN_POST_M2L );
                allreduce_shared_locals_at_depth( d, comm_plan );
                run_l2l_at_depth( d );
                if ( d < _max_depth )
                    exchange_locals_after_l2l_at_depth( d, comm_plan );
            }
        }

        run_l2p( particle_positions, potential_out, gradient_out,
                 compute_gradient );
    }
    CANOPY_PRINT_DOWNWARD_TIMERS( _comm );
    CANOPY_PRINT_ILIST_TIMERS( _comm );
}

} // namespace Canopy

#endif // CANOPY_DOWNWARD_SWEEP_HPP
