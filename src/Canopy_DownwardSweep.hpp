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

// Tunable: initial bucket reservation for each per-thread M2L key->op map
// used by the sharded S3 classify-pairs pass in
// DownwardSweep::build_interaction_list_device. Sized to mostly absorb the
// expected per-shard distinct-key count (globally ~16 k under MAC=0.5,
// shared across ~24 threads) without forcing a rehash, while keeping per-
// thread memory bounded. Promote to a CMake option if tuning becomes needed.
static constexpr int S3_PER_THREAD_KEYMAP_RESERVE = 4096;

// Decode a MortonKey into (depth, ix, iy, iz) where (ix, iy, iz) are the
// per-axis integer cell coordinates at that depth, in [0, 2^depth). The key
// layout is leading-1 sentinel at bit 3*depth, followed by `depth` 3-bit
// octant groups (bit 0 = x, bit 1 = y, bit 2 = z). See Canopy_TreeBuilder.hpp.
//
// Used by S3 classify to compute (dd, ii, jj, kk) directly from MortonKeys,
// avoiding the per-pair h_dc_for_filter gather on cell centers. The dense
// classify calls it on the device.
KOKKOS_INLINE_FUNCTION void
decode_morton( MortonKey k, int& d, int& ix, int& iy, int& iz )
{
    d = key_depth( k );
    ix = 0;
    iy = 0;
    iz = 0;
    // Octant for level l (root is l=0; the chosen octant at level l lives in
    // bits [3*(d-l), 3*(d-l)+2] of k). Iterate from the deepest level (l=d,
    // bit positions 0..2) upward, accumulating axis bits as the integer index.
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
// At sets_per_component == 1 — every basis in src/ — the third extent is
// NComps and the two views have the same shape, as they always did.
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

    // Potential output: (num_particles, NComps)
    using potential_view_type =
        Kokkos::View<scalar_type* [NComps], memory_space>;

    // Gradient output: (num_particles, NComps, 3)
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

    // -----------------------------------------------------------------------
    // Constructor
    // -----------------------------------------------------------------------
    DownwardSweep( MPI_Comm comm )
        : _comm( comm )
    {
        MPI_Comm_rank( _comm, &_rank );
        MPI_Comm_size( _comm, &_nprocs );
    }

    // -----------------------------------------------------------------------
    // setup()
    //
    // Allocates local-coefficient storage and references shared cell
    // metadata from the UpwardSweep. Call after UpwardSweep::setup()
    // and before execute().
    //
    // We take the UpwardSweep by reference so we can reuse its cell
    // view, key lookup, particle-cell index, and A-table. This avoids
    // duplicating host metadata.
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
    // Marks the cached M2L interaction list (all per-tree / per-comm-plan
    // device structures populated by build_interaction_list_device) as
    // stale, so the next execute() rebuilds it. Must be called whenever
    // the tree topology or communication plan changes — e.g. after
    // TreeBuilder::build() that adds/removes cells, after
    // TreePartitioner::repartition(), or after CommunicationPlan::build().
    // setup( ..., TopologyChange::Changed ) does this too;
    // setup( ..., TopologyChange::None ) leaves the flag as it is.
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
    // Solver calls this from its constructor with
    // FmmConfig::m2l_op_table_byte_budget. It has a default here so a test
    // that drives the sweeps directly is unaffected. Changing the budget
    // invalidates the interaction list, since the table it sizes is built
    // there; in the Solver path that is redundant with setup().
    //
    // A budget smaller than one column is legal and means what it says: no
    // operator column is built at all and every pair takes the overflow path.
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
    // Cap the hashed M2L operator table at `cap` COLUMNS per rank. The
    // companion of the byte budget above and the other half of
    // m2l_effective_op_cap(), which takes the smaller of the two; pairs
    // beyond it are refused a column and take the basis's overflow path
    // exactly as a byte-budget overflow does.
    //
    // This is the constraint a level-keyed basis on a deep tree actually runs
    // out of: its keys carry the absolute level, so every occupied depth
    // multiplies the key count while the per-key BYTE cost is unchanged.
    //
    // Solver calls this from its constructor with FmmConfig::m2l_op_count_cap,
    // whose default is M2L_OP_COUNT_CAP — the cap this sweep has always
    // had — so a configuration that sets nothing keeps today's overflow set.
    // Changing the cap invalidates the interaction list, since the table it
    // sizes is built there; in the Solver path that is redundant with
    // setup().
    //
    // 0 is legal and means what it says: no operator column is built at all
    // and every pair takes the overflow path, matching the byte budget's
    // "smaller than one column" behaviour. A NEGATIVE cap is rejected rather
    // than clamped — it is not a smaller cap, it is a caller mistake, and
    // silently reading it as 0 would turn a typo into a full-fallback run
    // that merely looks slow.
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

    // -----------------------------------------------------------------------
    // set_device_op_table_assembly()
    //
    // How stage 4b assembles each tree's operator table from the persistent
    // cache. On (the default): the cache keeps a copy in memory_space, only
    // the columns built since the last assembly are uploaded to it, and the
    // table is gathered there by column index. Off: every column is copied
    // into a host mirror and the whole table is uploaded, on every build.
    //
    // Both produce the same table bit for bit — each is a copy of the basis's
    // own element type — so this selects cost, not answers. Changing it
    // neither dirties the interaction list nor empties the cache.
    //
    // Where execution_space can read HostSpace (a host backend), "on"
    // gathers straight from the host cache and keeps no second copy.
    // -----------------------------------------------------------------------
    void set_device_op_table_assembly( bool on )
    {
        _device_op_table_assembly = on;
    }

    bool device_op_table_assembly() const { return _device_op_table_assembly; }

    // -----------------------------------------------------------------------
    // set_dense_key_classify()
    //
    // How stage 3 of build_interaction_list_device() de-duplicates the
    // canonical M2L keys. On (the default): stage 3 runs in execution_space
    // against a dense table in memory_space that holds a slot for every key
    // the range guards admit. Each pair lowers its key's slot to its own pair
    // index with atomic_min, a scan compacts the slots in first-occurrence
    // order, and the distinct keys are admitted in that order. Off: a
    // std::unordered_map per host thread, merged serially in thread order.
    //
    // Both admit the keys in the same order — the thread slices are
    // contiguous in pair order, so the merge meets each key at its first
    // occurrence — so the operator columns, the op_idx of every pair and the
    // fallback pairs are the same either way, and this selects cost only.
    // Changing it neither dirties the interaction list nor empties the
    // operator cache. Off releases the dense table and its device scratch.
    // -----------------------------------------------------------------------
    void set_dense_key_classify( bool on )
    {
        _dense_key_classify = on;
        if ( !on )
        {
            _s3_slot_table = Kokkos::View<int*, memory_space>();
            _s3_slot_table_dirty = false;
            _s3_pair_slot = Kokkos::View<int*, memory_space>();
            _s3_distinct = Kokkos::View<int*, memory_space>();
            _s3_distinct_h = decltype( _s3_distinct_h )();
            _s3_key_outside = Kokkos::View<int, memory_space>();
            _s3_key_outside_h = decltype( _s3_key_outside_h )();
        }
    }

    bool dense_key_classify() const { return _dense_key_classify; }

    // The operator-column cap actually in force: the byte budget's worth of
    // columns, floored by the configured count cap (M2L_OP_COUNT_CAP unless
    // set_m2l_op_count_cap() moved it). bytes_per_key is the basis's and is
    // derived from its coeff_type, so a basis running in single precision
    // gets twice as many columns out of the same budget, as it should.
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
    // build_m2l_operators and build_aux_tables. softening is a LENGTH
    // epsilon and the kernel's b is epsilon^2; the whole units statement is
    // on M2LKernelParams in Canopy_FarFieldContract.hpp.
    //
    // CHANGING THIS EMPTIES THE OPERATOR CACHE, and that is the point. The
    // cache below persists across topology changes on the premise that a
    // canonicalized key PLUS these parameters determines the operator (risk
    // R5 in tasks/abstract-solver-backend.md). Keep the cache across a
    // parameter change and a solve whose softening was re-derived would reuse
    // operators built for the old b — correct on the first solve and wrong
    // after, which no single-solve gate would catch.
    //
    // A no-op when the value is unchanged, so a caller that sets it on every
    // setup() neither dirties the list nor throws the cache away. That is
    // what makes it safe for Solver to call unconditionally.
    //
    // UpwardSweep has the same setter and must be given the same value: it
    // builds the device aux tables this sweep then borrows. Solver sets both.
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
    // The HALF-WIDTH (not the full width) of the root cell, in the same units
    // as the particle coordinates. From it the sweep derives the unit length
    // at every level, unit_w[d] = w_root / 2^d, and hands that array to
    // build_m2l_operators; a key's max_d indexes it.
    //
    // It is a single scalar because every cell is a cube: TreeBuilder takes
    // the LARGEST of the three half extents of the root bounding box as the
    // root half-width, optionally rounded up to a power of two
    // (Canopy_TreeBuilder.hpp, root_half_width()), so there is one length per
    // level rather than three.
    //
    // WHY A SETTER RATHER THAN A setup() ARGUMENT: setup() is handed the
    // upward sweep and a particle count and has no builder to ask. The
    // alternative — recovering a physical width inside the interaction-list
    // build — is deliberately unavailable: the classify pass is a pure-integer
    // pipeline precisely so its M2LKey output is bit-identical by
    // construction, with no per-source center gather and no FP rounding, and
    // half_width_at_depth exists there only under CANOPY_ENABLE_DEBUG.
    // Integer keys stay integer; only the operator builder sees lengths.
    //
    // THE CACHE IS EMPTIED ONLY WHEN THE BASIS CAN SEE THE CHANGE. A basis
    // with key_needs_level = false has had max_d canonicalized away and its
    // operators are scale-normalized, so by contract no operator it builds
    // depends on any entry of unit_w; throwing its cache away because the
    // bounding box drifted would empty the cache on every rebuild of a
    // moving particle distribution and leave the cache doing nothing. A basis
    // with key_needs_level = true does index unit_w, so for it a changed width
    // invalidates every cached operator.
    //
    // A no-op when the value is unchanged.
    //
    // Left at zero when nobody calls this — a sweep driven directly by a test
    // — which is harmless for a key_needs_level = false basis and is stated
    // on build_m2l_operators.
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
    // The persistent operator cache: its size, how many operators have ever
    // been built into it, and how to empty it.
    //
    // m2l_op_keys_built_count() is the cache's miss counter — the cumulative
    // number of keys handed to KernelType::build_m2l_operators over the life
    // of this sweep. It is the measurement that separates a cache from a
    // rebuild: after a topology change that realizes no new key,
    // interaction_list_build_count() increments and this one does not.
    // A cache that silently rebuilt everything would be invisible in every
    // other number this class exposes, including a bit-for-bit comparison of
    // the operator table.
    // -----------------------------------------------------------------------
    int m2l_op_cache_size() const { return _m2l_op_cache_size; }

    long long m2l_op_keys_built_count() const { return _m2l_op_keys_built; }

    // Drop every cached operator. The next interaction-list build rebuilds
    // the keys it needs. Public because a caller that changes something the
    // sweep cannot see — a basis with a mutable parameter outside
    // M2LKernelParams — has no other way to say so, and because the two
    // setters above call it.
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

    // Number of times build_interaction_list_device has actually performed
    // a rebuild (i.e. did not early-return because dirty was false). Used
    // by tests to verify caching.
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
    // bounded. Shared between the two calls — they run sequentially within a
    // solve (each coalesced_view_exchange completes its MPI_Waitall + fence
    // before returning), so reusing one region is safe.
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

    // Per-depth cell-index lists (this rank processes these cells).
    // Reconstructed during setup().
    std::vector<std::vector<int>> _leaves_at_depth_local;
    std::vector<std::vector<int>>
        _internals_at_depth_local; // non-leaf cells this rank processes
    std::vector<std::vector<int>> _all_at_depth_local; // leaves + internals

    std::vector<Kokkos::View<int*, memory_space>> _d_leaves_at_depth;
    std::vector<Kokkos::View<int*, memory_space>> _d_internals_at_depth;
    std::vector<Kokkos::View<int*, memory_space>> _d_all_at_depth;

    int _num_local_particles;
    int _max_depth;

    // Stage 3: hashed cross-depth M2L operator table.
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
    // The key is built in full — max_d is always emitted, with no branch —
    // and then reduced by KernelType::canonicalize_key before it is hashed.
    // That call is what decides whether the level survives into the key: a
    // basis whose operators are scale-normalized (the solid-harmonic one)
    // zeroes max_d there and collapses every depth onto one column, while a
    // basis carrying physical operators returns the key unchanged and gets
    // one column per (level, offset). The sweep does not know or care which;
    // it canonicalizes once, at construction, and everything downstream —
    // the per-thread key maps, the global key_to_op, the realized key list
    // and the operator table's column order — sees only canonical keys.
    //
    // Range guards (|dd| <= KernelType::m2l_key_dd_max, |offset| <= 32) catch
    // pathological pairs and route them to the per-pair m2l_translate
    // fallback. Healthy MAC traversals never trip these. The |dd| bound is
    // the basis's, not the sweep's: what makes a large depth difference
    // unsafe is the basis's own width normalization, so the rationale and the
    // FP32 valve live on KernelType::m2l_key_dd_max.
    static constexpr int M2L_KEY_DD_MAX = KernelType::m2l_key_dd_max;
    static constexpr int M2L_KEY_OFFSET_MAX = 32;

    // -----------------------------------------------------------------------
    // How many operator columns this sweep will build, and what happens to the
    // pairs it refuses.
    //
    // TWO CAPS, AND THE SMALLER BINDS. _m2l_op_count_cap is a bound on the
    // column COUNT; _m2l_op_table_byte_budget is a bound on the table's SIZE,
    // converted to a count by dividing by the basis's bytes_per_key. The
    // effective cap is the minimum of the two — see m2l_effective_op_cap().
    //
    // THE COUNT CAP IS CONFIGURABLE, AND M2L_OP_COUNT_CAP IS ITS DEFAULT.
    // Both _m2l_op_count_cap and FmmConfig::m2l_op_count_cap initialize to
    // this constant, so a configuration that sets nothing gets the cap this
    // sweep has always had. Set it through set_m2l_op_count_cap(), which
    // Solver routes FmmConfig::m2l_op_count_cap to.
    //
    // The count cap stays a COUNT, and is still a floor under the byte
    // budget rather than a replacement for it, deliberately; removing it is
    // not a simplification. Which pairs overflow decides which pairs take the
    // per-pair fallback path, and that path is DIFFERENT ARITHMETIC from the
    // table path (the same mathematics, reassociated). A pure byte budget
    // would move that boundary for every existing configuration and change
    // answers that have nothing to do with memory. The default preserves that
    // property exactly: with the 2 GB default budget and 58 KB per key at
    // P = 8 the count cap binds first, so today's overflow set is provably
    // unchanged (32768 * 58320 B is 1.9 GB, under the budget), and it moves
    // only for a configuration that explicitly asks for a different cap.
    //
    // Both caps are a defense against a pathological tree, not a tuning knob
    // for a healthy one. A healthy MAC traversal at theta = 0.5 realizes
    // hundreds of keys per rank, not tens of thousands — but a level-keyed
    // basis on a deep tree realizes strictly more keys on the same tree (the
    // key carries the absolute level), and the column COUNT, not the byte
    // budget, is what it runs out of. That is the configuration the knob
    // exists for.
    // -----------------------------------------------------------------------
    static constexpr int M2L_OP_COUNT_CAP = 32768;

    // Bound on the DIAGNOSTIC demanded-key count, which exists only under
    // CANOPY_ENABLE_PROFILING and feeds nothing in the solve. The hash-map
    // path counts in an unordered_set that holds up to 2^20 keys (about
    // 56 MB); the dense path reads the count off its merge list. The bound is
    // chosen to exceed what the 2 GB
    // default byte budget could ever buy: at the CartesianTaylor basis's
    // 3200 B per key that budget is 671088 columns, so a demanded count that
    // SATURATES this bound is already an answer — it says the tree wants more
    // keys than any admissible table could hold, without needing the exact
    // figure. Saturation is reported through _m2l_demand_saturated and is
    // never folded into the count, which stays a lower bound in that case.
    static constexpr int M2L_DEMAND_COUNT_CAP = 1048576;

    // Default per-rank byte budget for the operator table: 2 GB. Overridden
    // through FmmConfig::m2l_op_table_byte_budget, which Solver routes to
    // set_m2l_op_table_byte_budget().
    static constexpr std::size_t DEFAULT_M2L_OP_TABLE_BYTE_BUDGET =
        2ull * 1024ull * 1024ull * 1024ull;

    // The basis's overflow policy. EscalateToP2P asks for a pair to be handed
    // to the direct sum, and NO PATH EXISTS HERE TO DO THAT: P2P's pair set is
    // fixed by the MAC in CommunicationPlan before the operator table is even
    // sized, and nothing downstream of it can add a pair. Refusing at compile
    // time is the whole point — a lenient fallback would drop the pair from
    // both the far field and the near field and return a partial answer that
    // no assertion in this repository would catch. See
    // Canopy_FarFieldContract.hpp.
    //
    // CLASS-SCOPE static_assert, and the negative-compile block in
    // tests/tstFarFieldContract.hpp carries its own basis for it: clang
    // reports only the FIRST failing class-scope assert per instantiation, so
    // a case folded into one of the existing inconsistent bases there would
    // never be reached.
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
    // (see KernelType::m2l_operators_type, which documents the
    // solid-harmonic one); the sweep stores it, hands it to the basis's
    // three M2L stages and never indexes it. The only thing the sweep says
    // about an operator is the integer op_idx its CSR carries.
    using m2l_operators_type =
        typename KernelType::template m2l_operators_type<memory_space>;

    // The same operator set in Kokkos::HostSpace. The persistent cache below
    // lives here rather than in memory_space: it is filled by
    // KernelType::build_m2l_operators, which is a host function by contract
    // (it may call LAPACK). The per-tree table is gathered from its copy in
    // memory_space, or from the host cache itself on a host backend, or with
    // set_device_op_table_assembly( false ) assembled in the table's host
    // mirror and uploaded whole.
    using m2l_host_operators_type =
        typename KernelType::template m2l_operators_type<Kokkos::HostSpace>;

    // The operator set built by the last build_interaction_list_device().
    // Entry op_idx corresponds to _m2l_realized_keys[op_idx].
    m2l_operators_type _m2l_op_table;

    // -----------------------------------------------------------------------
    // THE PERSISTENT OPERATOR CACHE, and what separates it from the table
    // above.
    //
    // _m2l_op_table is PER TREE: its column order is this build's op_idx
    // order, it is sized to this build's realized key count, and it is thrown
    // away and rebuilt whenever the interaction list is dirty. The cache is
    // PER GEOMETRY: a canonical key that has ever been built keeps its
    // operator across every topology change, and the per-tree table is
    // assembled from it by copying columns. So a rebuild after a repartition
    // re-derives the key->op_idx map and the CSRs, and builds only the
    // operators for keys never seen before — which, on a tree that moved but
    // did not change shape, is none.
    //
    // WHAT MAKES THAT SOUND is the contract that a canonicalized key plus
    // M2LKernelParams (plus, for a key_needs_level basis, unit_w) determines
    // the operator. Both setters that can move any of those empty the cache.
    // A basis whose operator depends on anything else — particle positions,
    // say — must not use this class, and this is the assumption it would
    // break (risk R5 in tasks/abstract-solver-backend.md).
    //
    // BOUNDED IN THE UNIT THE TABLE IS ALREADY ACCOUNTED IN. How many columns
    // may exist at all is m2l_effective_op_cap() — the byte budget's worth of
    // KernelType::bytes_per_key columns, floored by the count cap — and the
    // cache is held to the same number rather than deriving a second one. It
    // is grown geometrically to what is actually needed and never preallocated
    // to the cap: at the default budget the cap is 32768 columns, which is
    // 719 MB at P = 6 for a tree that realizes a few hundred keys.
    //
    // ON OVERFLOW THE CACHE IS EMPTIED AND REFILLED FROM THIS TREE'S KEYS.
    // That always fits: the serial merge above refuses a key beyond
    // effective_op_cap, so a build's realized key count never exceeds the cap.
    // The alternative — an eviction policy — would need a usage order the
    // sweep does not have and would buy nothing at the sizes measured here.
    // -----------------------------------------------------------------------
    m2l_host_operators_type _m2l_op_cache;

    // Canonical key -> its column in _m2l_op_cache. Size equals
    // _m2l_op_cache_size; columns are assigned in first-seen order and never
    // move while the cache lives.
    std::unordered_map<M2LKey, int, M2LKeyHash> _m2l_op_cache_index;

    // Columns of _m2l_op_cache actually in use. Its allocated extent(2) may
    // be larger (geometric growth) and is never smaller.
    int _m2l_op_cache_size = 0;

    // The cache's copy in memory_space, for set_device_op_table_assembly().
    // Same extents as _m2l_op_cache once allocated; its first
    // _m2l_op_cache_device_size columns equal the host cache's bit for bit.
    // Cached columns never move or change while the cache lives, so keeping
    // it current means uploading [_m2l_op_cache_device_size,
    // _m2l_op_cache_size). Emptied by clear_m2l_op_cache() and grown by
    // _grow_m2l_op_cache() with the host cache; never allocated on a backend
    // whose execution space reads HostSpace.
    m2l_operators_type _m2l_op_cache_device;
    int _m2l_op_cache_device_size = 0;

    // set_device_op_table_assembly(). FmmConfig::device_op_table_assembly
    // has the same default.
    bool _device_op_table_assembly = true;

    // set_dense_key_classify(). FmmConfig::dense_key_classify has the same
    // default.
    bool _dense_key_classify = true;

    // Stage 3's dense key table, for set_dense_key_classify(), in
    // memory_space. One slot per canonical key the range guards admit,
    // indexed by (level, dd, ii, jj, kk) with the level and dd axes present
    // only where the basis keeps them (key_needs_level, key_needs_dd): 3.0 M
    // slots for CartesianTaylorBasis at max_depth 10, 3.6 M for
    // LaplaceKernel. INT_MAX means empty. From the classify until the
    // remap's "ilist_s3_reset_slots" kernel a claimed slot holds the smallest
    // pair index that saw it, the key's first occurrence; the reset returns
    // every claimed slot to INT_MAX. Allocated on the first dense
    // build and kept, so a build touches only its own keys' slots.
    // _s3_slot_table_dirty is true from before the classify until after the
    // reset, so a build interrupted by an exception has its table refilled
    // next time.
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

    // Per pair, the global op index or -1, read by stage 5 from the View.
    // The hash-map branch writes the host mirror and uploads it; the dense
    // branch writes the View. Grown by doubling.
    Kokkos::View<int*, memory_space> _s3_pair_op_idx;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s3_pair_op_idx_h;

    // Stages 1-2 scratch, kept across builds for its capacity and grown by
    // doubling. _s1_pairs (memory_space) holds the build's M2L pairs as
    // (target, source) cell indices; _s1_flat_pairs is the host flatten of
    // a plan not built indexed. Per cell, in memory_space: _s2_cell_order
    // the keys ( depth << 32 ) | c, sorted, so their low 32 bits list the
    // cells in (depth, index) order, and _s2_tgt_rank(c) the cell's position
    // in that order; _s2_cell_keys the cells' MortonKeys sorted with
    // _s2_key_idx, their cell indices, and _s2_src_rank(c) the cell's
    // position in ascending key order. Per pair: _s2_pair_keys,
    // ( tgt_rank << 31 ) | src_rank, sorted into plan order.
    Kokkos::View<std::pair<int, int>*, memory_space> _s1_pairs;
    std::vector<std::pair<int, int>> _s1_flat_pairs;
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
    // memory_space; the hash-map branch of stage 3 copies what its host
    // classify reads down to the mirrors.
    Kokkos::View<MortonKey*, memory_space> _s3_entry_key;
    Kokkos::View<int*, memory_space> _s3_entry_depth;
    Kokkos::View<int*, memory_space> _s3_entry_offset;
    Kokkos::View<int*, memory_space> _s3_entry_target_idx;
    Kokkos::View<unsigned char*, memory_space> _s3_entry_shared;
    Kokkos::View<MortonKey*, memory_space> _s3_pair_source_key;
    Kokkos::View<int*, memory_space> _s3_pair_source;
    typename Kokkos::View<MortonKey*, memory_space>::host_mirror_type
        _s3_entry_key_h;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s3_entry_depth_h;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s3_entry_offset_h;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s3_entry_target_idx_h;
    typename Kokkos::View<MortonKey*, memory_space>::host_mirror_type
        _s3_pair_source_key_h;
    typename Kokkos::View<int*, memory_space>::host_mirror_type
        _s3_pair_source_h;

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

    // Cumulative count of keys handed to KernelType::build_m2l_operators over
    // the life of this sweep, i.e. cache misses. Surfaced by
    // m2l_op_keys_built_count(); never reset by clear_m2l_op_cache(), because
    // it is a measurement of work done and not a measurement of cache state.
    long long _m2l_op_keys_built = 0;

    // The half-width of the root cell, from set_root_half_width(). Zero means
    // nobody supplied it; see that setter and build_m2l_operators.
    double _root_half_width = 0.0;

    // The kernel's physical parameters, from set_m2l_kernel_params(). Handed
    // to build_m2l_operators and to build_aux_tables. Default: unsoftened.
    M2LKernelParams _m2l_kernel_params;

    // The realized key set, in operator-table column order: entry i is the
    // key of _m2l_op_table(:, :, i). Retained past the end of
    // build_interaction_list_device purely as a read-only diagnostic
    // surface (see m2l_realized_keys()); nothing in the solve reads it.
    std::vector<M2LKey> _m2l_realized_keys;

    // The DEMANDED key count from the last build_interaction_list_device():
    // the number of distinct canonical keys the serial merge SAW, independent
    // of how many it ADMITTED. This is what the column cap would have to be
    // to give every key its own operator; _m2l_realized_keys.size() is what
    // the cap actually allowed, and the two differ by exactly the keys routed
    // to the per-pair fallback.
    //
    // -1 MEANS "NOT COMPILED WITH PROFILING", never "no keys". Zero is a
    // legal demand: a tree with no M2L pairs realizes and demands no keys, so
    // a sentinel of 0 would read as a measurement. Counted only under
    // CANOPY_ENABLE_PROFILING; outside it this member is never written and
    // stays -1 for the life of the sweep.
    int _m2l_demanded_op_count = -1;

    // Whether the demanded-key set hit M2L_DEMAND_COUNT_CAP and stopped
    // counting. When true, _m2l_demanded_op_count is a LOWER BOUND equal to
    // that cap and not the peak. Kept separate from the count on purpose:
    // conflating them would make a saturated measurement indistinguishable
    // from a tree that happens to want exactly 2^20 keys.
    bool _m2l_demand_saturated = false;

    // THE PER-REASON FALLBACK PAIR BREAKDOWN from the last
    // build_interaction_list_device(). Every pair that reaches the per-pair
    // m2l_translate path does so for exactly one of two reasons, and the two
    // are only distinguishable at the local->global remap, where a pair's
    // local op index is still visible beside the global one it maps to:
    //
    //   RANGE GUARD   the classify pass never hashed a key for the pair at
    //                 all, because max_d fell outside [0, _max_depth] or one
    //                 of dd, ii, jj, kk exceeded its bound. A
    //                 REPRESENTABILITY limit of the key encoding, not a
    //                 budget: raising the count cap cannot move it.
    //
    //   COUNT CAP     the pair's key WAS hashed and the merge then refused it
    //                 a column because ops.size() had reached
    //                 m2l_effective_op_cap(). A budget, and the one the cap
    //                 moves.
    //
    // The two together are exactly total_fallback_pair_count(), EXCEPT for
    // pairs the fallback-table assembly drops: a refused pair whose
    // target depth is outside [0, _max_depth] is placed in neither an
    // operator column nor the fallback table, so it is invisible to that
    // total. Those are counted separately and must be zero -- a non-zero
    // reading there is a DROPPED pair, a wrong velocity rather than a slow
    // one, and the sum identity above is what catches it.
    //
    // -1 MEANS "NOT COMPILED WITH PROFILING", never "no such pairs". Zero is
    // a legal count for all three, so a caller must test for -1 before
    // reading any of them as a count. Counted only under
    // CANOPY_ENABLE_PROFILING; outside it these members are never written.
    //
    // PER RANK AND UNREDUCED here, as every other figure on this sweep is.
    // (Beatnik's adapter reduces them, because the identity it checks is
    // against a globally reduced fallback total.)
    long long _m2l_fallback_pairs_range_guard = -1;
    long long _m2l_fallback_pairs_count_cap = -1;
    long long _m2l_fallback_pairs_depth_dropped = -1;

    // Tier 2 fused-kernel layout: target-major CSRs partitioned by target
    // sharedness. One Kokkos team per target walks its source slice and
    // accumulates T(:, :, op_idx) @ M(source) into a scratch local, then
    // writes it into _locals(target, :, :) once. No per-target atomics.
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
    // Pairs with op_idx == -1 (range-guard violations) are kept in the CSR
    // and skipped by the fused kernel; they are processed by the existing
    // per-depth fallback path (_m2l_fallback_*) which has its own tables.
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
    // guardrails or the M2L_OP_COUNT_CAP overflow valve. Sliced per depth
    // so run_m2l_at_depth(d) handles the depth-d slice (snapshot/allreduce
    // for shared targets at d works the same as the GEMM-path scatter).
    Kokkos::View<int*, memory_space> _m2l_fallback_targets;
    Kokkos::View<int*, memory_space> _m2l_fallback_sources;
    std::vector<int> _m2l_fallback_offsets_host;  // length max_depth + 2

    // Per-depth fallback pair counts (= consecutive differences of
    // _m2l_fallback_offsets_host). Surfaced via total_fallback_pair_count()
    // so the bin-edge regression test can assert the fallback path fires.
    std::vector<long long> _m2l_fallback_count_per_active_depth;

    // Scratch: reference to the multipoles view during execute().
    // The M2L kernels capture this. Set at the start of execute()
    // and used by run_m2l_at_depth().
    typename UpwardSweep<MemorySpace, ExecutionSpace,
                         KernelType>::coeff_view_type _m2l_multipoles_view;

    // Caching: build_interaction_list_device early-returns when this is
    // false. setup( ..., TopologyChange::Changed ),
    // invalidate_interaction_list() and the setters of operator inputs set it
    // to true; the
    // builder clears it at the end of a successful rebuild.
    bool _interaction_list_dirty = true;

    // Per-rank memory budget for the hashed M2L operator table, in bytes.
    // Converted to a column count by m2l_effective_op_cap(). Set through
    // set_m2l_op_table_byte_budget(); a sweep driven directly by a test and
    // never handed a budget runs at the default.
    std::size_t _m2l_op_table_byte_budget = DEFAULT_M2L_OP_TABLE_BYTE_BUDGET;

    // Per-rank cap on the NUMBER of operator columns, the companion of the
    // budget above. Converted to the binding cap by m2l_effective_op_cap(),
    // which takes the smaller of the two. Set through
    // set_m2l_op_count_cap(); a sweep driven directly by a test and never
    // handed a cap runs at M2L_OP_COUNT_CAP, which is also
    // FmmConfig::m2l_op_count_cap's default, so nothing moves by omission.
    int _m2l_op_count_cap = M2L_OP_COUNT_CAP;

    // Count of actual rebuilds done by build_interaction_list_device (does
    // not increment on the early-return path). Surfaced by
    // interaction_list_build_count() for the caching tests.
    int _interaction_list_build_count = 0;

    // Per-depth snapshot of shared-cell locals taken before M2L at that
    // depth. Used by allreduce_shared_locals_at_depth to isolate the
    // M2L delta from L2L contributions inherited from prior depths.
    std::vector<int>
        _shared_snapshot_indices; // shared cell indices at current depth
    std::vector<coeff_type> _shared_snapshot_buf;

    // Shared-cell slot coverage, accumulated over the shared depths of one
    // execute() and reset at its top. Surfaced by shared_slot_expected() and
    // the five counters beside it; see the comment there for the property
    // they state.
    long long _shared_slot_expected = 0;
    long long _shared_snapshot_writes = 0;
    long long _shared_pack_writes = 0;
    long long _shared_unpack_writes = 0;
    long long _shared_slot_aliased = 0;
    long long _shared_slot_unwritten = 0;

    // One pass of the shared-cell nest marks its writes here, one byte per
    // slot of the current depth's buffer; note_shared_slot() sets a byte and
    // tally_shared_slots() reads the marks back. Kept as a member so the
    // three loops of one depth do not each allocate.
    std::vector<unsigned char> _shared_slot_marks;

    // Record that a shared-cell loop wrote buffer slot `k`, and count the
    // two ways shared_slot can be wrong: out of range, and already written
    // by this same pass (aliasing). `writes` is the per-loop write counter.
    // The bounds test also keeps the marking itself memory-safe when the
    // slot expression is broken.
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
    // columns, preserving the ones it already holds.
    //
    // GEOMETRIC, so a distribution that keeps realizing a few new keys per
    // rebuild does not copy the whole cache each time. Never preallocated to
    // m2l_effective_op_cap(): that is 32768 columns at the default budget,
    // 719 MB at P = 6, against the few hundred keys a healthy MAC traversal
    // actually realizes. The caller has already established that `needed` is
    // within the cap.
    //
    // The copy of the retained columns is a deep_copy of the basis's own
    // element type into the same LayoutLeft shape, so a cached operator's
    // bits survive a growth unchanged.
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

        // The device copy, if there is one, grows with it so the two keep the
        // same extents and its uploaded prefix survives.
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
    // the copy if there is none (first use, or after a clear). A copy whose
    // extents or size disagree with the host cache missed a clear or a
    // growth, and its columns are stale: refuse rather than re-upload, so a
    // lifecycle slip fails loudly instead of being masked.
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
            // Contiguous column ranges of two LayoutLeft views of one shape,
            // so this is a single host-to-device copy.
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
    // one element per index with t fastest, matching LayoutLeft. A functor
    // rather than a lambda so one definition serves the host cache and its
    // device copy.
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
    // m2l_translate fallback path (only pairs hitting the M2L_KEY_*
    // guardrails or the M2L_OP_COUNT_CAP overflow valve). Used by the
    // bin-edge regression test to assert that a configuration intended to
    // exercise the fallback actually does.
    long long total_fallback_pair_count() const
    {
        long long s = 0;
        for ( long long x : _m2l_fallback_count_per_active_depth )
            s += x;
        return s;
    }

    // Total M2L pair count carried by this rank: GEMM path (nonshared +
    // shared) plus fallback path. Used alongside total_fallback_pair_count()
    // to compute the fraction of pairs missing the GEMM fast path.
    // Total M2L pair count carried by this rank. Pairs with op_idx == -1
    // appear in both the per-target CSR (skipped by the fused kernel) and
    // the fallback table — they represent a single physical pair, so we
    // count CSR sources only and do not add the fallback total again.
    // Counts the built list, m2l_interaction_list().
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
    // Read-only views of internal state, exposed so a bit-for-bit test can
    // compare the artifacts of a solve across a refactor. Additive and
    // side-effect free. Like Solver::downward(), this is a diagnostic
    // surface and not part of the supported runtime API.
    // -----------------------------------------------------------------------

    // Type of the hashed M2L operator table: whatever the basis says an
    // M2L operator set is (see the _m2l_op_table declaration). For the
    // solid-harmonic basis, (Nt, Ns, n_unique_ops) and LayoutLeft.
    using m2l_op_table_view_type = m2l_operators_type;

    // The canonicalized M2L key, {dd, ii, jj, kk} — a signed depth
    // difference and an integer offset in units of the smaller cell width.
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
    // Once compact_m2l_lists() has run on this build, this is its copy of
    // the built lists, not the compacted lists the kernels run.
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
    // occupancy changed. execute() calls it after the build.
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

    // Number of distinct M2L operator keys the last
    // build_interaction_list_device() DEMANDED — the count the column cap
    // would have to be to admit every key, as opposed to
    // m2l_n_unique_ops(), which is the count the cap actually admitted. The
    // difference is the keys whose pairs went to the per-pair fallback.
    //
    // RANK-LOCAL AND UNREDUCED. The key set is per rank, so a figure without
    // its rank count is unreadable, and a mean over ranks would hide the rank
    // that overflows.
    //
    // COUNTED OVER CANONICAL KEYS, the same keys m2l_realized_keys() holds,
    // so the two are directly comparable and demand >= realized always.
    //
    // RETURNS -1 WHEN UNAVAILABLE, i.e. when Canopy was built without
    // CANOPY_ENABLE_PROFILING, and never 0 for that reason: zero demand is a
    // legal measurement (a tree with no M2L pairs), so a caller must test for
    // -1 before reading this as a count. Also -1 before the first build.
    //
    // A LOWER BOUND when m2l_demand_saturated() is true.
    int m2l_n_demanded_ops() const { return _m2l_demanded_op_count; }

    // Whether the demanded-key count above stopped at M2L_DEMAND_COUNT_CAP.
    // True means m2l_n_demanded_ops() is a lower bound equal to that cap and
    // not the tree's actual demand. Always false in a build without
    // CANOPY_ENABLE_PROFILING, where the count is -1 and means nothing.
    bool m2l_demand_saturated() const { return _m2l_demand_saturated; }

    // The per-reason breakdown of the pairs that took the per-pair
    // m2l_translate fallback in the last build, in PAIRS and not in keys, so
    // that the first two sum to total_fallback_pair_count() exactly. See the
    // _m2l_fallback_pairs_* declarations for what each reason tests and why
    // the two are only separable at the remap.
    //
    // ALL THREE RETURN -1 WHEN UNAVAILABLE (Canopy built without
    // CANOPY_ENABLE_PROFILING), and never 0 for that reason: zero is a legal
    // count for each of them. Also -1 before the first build.

    // Pairs refused a key by the classify pass's RANGE GUARD -- a
    // representability limit of the key encoding (KernelType::m2l_key_dd_max
    // and M2L_KEY_OFFSET_MAX), which no cap can raise.
    long long m2l_n_fallback_pairs_range_guard() const
    {
        return _m2l_fallback_pairs_range_guard;
    }

    // Pairs whose key was hashed and then refused a column by the merge's
    // COUNT CAP -- a budget, and the one m2l_op_count_cap() moves.
    long long m2l_n_fallback_pairs_count_cap() const
    {
        return _m2l_fallback_pairs_count_cap;
    }

    // Refused pairs the fallback-table assembly DROPPED, because their target
    // depth is outside [0, max_depth]. Placed in neither an operator column
    // nor the fallback table, so invisible to total_fallback_pair_count().
    // MUST BE ZERO: a non-zero reading is a pair whose contribution is never
    // evaluated at all.
    long long m2l_n_fallback_pairs_depth_dropped() const
    {
        return _m2l_fallback_pairs_depth_dropped;
    }

    // Occupied-cell counts per depth for the cells this rank processes:
    // entry d is the number of cells at depth d, one entry per depth from 0
    // to max_depth. Empty before setup().
    //
    // Exposed because the OCCUPIED-DEPTH COUNT is what explains a
    // level-keyed basis's key total: a basis whose canonicalize_key retains
    // the absolute level (KernelType::key_needs_level) gives two pairs with
    // the same integer offset at different levels different operators, so
    // every occupied depth multiplies the realized key count. A demand
    // figure read without this is a number with no mechanism behind it.
    //
    // UNGATED — it reads state the sweep maintains for the solve itself, so
    // there is nothing to compile out. Returned BY VALUE:
    // _all_at_depth_local holds per-depth cell-index LISTS, and the per-depth
    // count vector exists nowhere as state, so there is nothing to hand back
    // by const reference.
    std::vector<int> m2l_cells_at_depth() const
    {
        std::vector<int> counts( _all_at_depth_local.size() );
        for ( std::size_t d = 0; d < _all_at_depth_local.size(); ++d )
            counts[d] = static_cast<int>( _all_at_depth_local[d].size() );
        return counts;
    }

    // -----------------------------------------------------------------------
    // shared_slot — THE slot map of the shared-cell exchange buffers.
    //
    //     shared_slot(i, ci, c, s)
    //         = i * shared_slots_per_cell
    //           + ci * NCompSlots
    //           + c * sets_per_component + s
    //
    // FLATTENING ORDER, stated here because it is not recoverable from the
    // call sites and because three loops have to agree on it:
    //   i  - index into _shared_snapshot_indices, i.e. the i-th shared cell
    //        at the current depth, NOT a cell index. 0 <= i < nshared.
    //   ci - coefficient index within the cell. 0 <= ci < coeffs_per_cell.
    //        Major over (c, s), as the locals view's LayoutRight second
    //        extent is.
    //   c  - component. 0 <= c < NComps. Major over s.
    //   s  - set. 0 <= s < sets_per_component. Minor, so
    //        `c * sets_per_component + s` is exactly the locals view's third
    //        index and the two agree by construction rather than by comment.
    //
    // The image is [0, nshared * shared_slots_per_cell), and the map is a
    // bijection onto it. That is asserted at run time rather than argued:
    // the three loops below mark what they write and the four counters under
    // "Shared-cell slot coverage" report the result.
    //
    // ALL THREE shared-cell loops call this — the snapshot pack, the
    // Allreduce pack and the Allreduce unpack. Each used to carry its own
    // `idx++` running counter over the same nest, which is the R6 failure
    // class "pack and unpack disagree"; one expression removes it by
    // construction. Host-only: all three loops run on host.
    // -----------------------------------------------------------------------
    static int shared_slot( int i, int ci, int c, int s )
    {
        return i * shared_slots_per_cell + ci * NCompSlots +
               c * sets_per_component + s;
    }

    // -----------------------------------------------------------------------
    // Shared-cell slot coverage (R6).
    //
    // Reset at the top of every execute() and accumulated over that solve's
    // shared depths. The property they state together is that shared_slot is
    // a BIJECTION onto [0, nshared * shared_slots_per_cell) and that all
    // three loops realize it over the full range:
    //
    //   shared_slot_expected()  > 0                       non-vacuous
    //   shared_snapshot_writes() == shared_slot_expected()
    //   shared_pack_writes()     == shared_slot_expected()
    //   shared_unpack_writes()   == shared_slot_expected()
    //   shared_slot_aliased()   == 0    no slot written twice by one loop
    //   shared_slot_unwritten() == 0    no slot left unwritten by a loop
    //
    // Aliasing and truncation are the two R6 classes that corrupt an answer;
    // these separate them from an inert relabeling, which nothing needs to
    // catch. Asserted by tests/tstFarFieldContract.hpp at every rank count.
    // Counting is host-side and O(slots) against an MPI_Allreduce and a
    // whole-view device-to-host copy, so it is not a measurable cost.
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

    // Per-pair fallback for out-of-range pairs at depth `depth`.
    void run_m2l_fallback_at_depth( int depth );

    // Tier 2 fused team-per-target M2L kernel. For each target in
    // [target_index_lo, target_index_hi) of `csr_targets`, walks that
    // target's source slice in csr_sources/csr_op_idx and drives the
    // basis's three M2L stages over it, so that _locals(target, :, :)
    // is written once. Each target is owned by exactly one team, so no
    // atomics on _locals. Pairs with op_idx == -1 are skipped (handled
    // by the fallback path). Public because CUDA forbids extended
    // __host__ __device__ lambdas inside private member functions.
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

    // Multipole exchange for M2L: receive source multipoles from
    // remote ranks so we can run M2L locally.
    void exchange_multipoles_for_m2l(
        const typename UpwardSweep<MemorySpace, ExecutionSpace,
                                   KernelType>::coeff_view_type& multipoles,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Snapshot shared-cell locals at a given depth into _shared_snapshot_buf.
    // Must be called immediately before run_m2l_at_depth(depth) so that
    // allreduce_shared_locals_at_depth can compute the per-rank M2L *delta*
    // (current - snapshot) instead of summing the cumulative locals — which
    // would over-count the L2L contribution from prior depths by nprocs.
    void snapshot_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Allreduce partial M2L contributions at shared cells at a given depth.
    // Uses the snapshot from snapshot_shared_locals_at_depth(depth) to
    // isolate the M2L delta before the MPI_Allreduce.
    void allreduce_shared_locals_at_depth(
        int depth,
        const CommunicationPlan<MemorySpace, ExecutionSpace>& comm_plan );

    // Point-to-point exchange of local coefficients after L2L at a depth:
    // children owners receive from parent owners. Direction is the
    // reverse of M2M exchange.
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

    // Borrow metadata from UpwardSweep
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

    // We need particle_cell_idx too. It's private in UpwardSweep, but
    // we can rebuild it from the key-to-idx map and particle keys. A
    // cleaner option is to expose an accessor in UpwardSweep; for now,
    // require the caller to build it via our own helper.
    // --> We add a public getter on UpwardSweep for _particle_cell_idx
    //     if that's acceptable. See note in UpwardSweep.
    // For now we rebuild via the same pattern. We need the particle
    // key view to do that; we'll require the caller to pass it via
    // a setter, or we defer the L2P particle-cell index build to
    // execute() time.
    //
    // Decision: expect UpwardSweep's setup() and DownwardSweep's setup()
    // to be called with the same particle keys. We rebuild locally.
    // For now, placeholder empty; user must re-run setup after any
    // particle redistribution.

    // Build per-depth cell lists (same filter as UpwardSweep:
    // cells we own OR share)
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

    // We still need particle_cell_idx for L2P. Borrow via a friend-like
    // backdoor: re-derive from UpwardSweep. Since UpwardSweep exposes
    // its key_to_cell_idx() and the caller must pass its particle_keys,
    // we provide our own setup that accepts the same particle keys.
    //
    // Simpler approach: add an accessor on UpwardSweep to return its
    // particle_cell_idx. Doing that now:
    // (Caller sees: upward_sweep.particle_cell_idx() → we copy reference.)
    // See UpwardSweep modification below.
    _particle_cell_idx = upward_sweep.particle_cell_idx();

    // TopologyChange::None keeps the device interaction list: it is built
    // from cell indices, depths, owners and the communication plan, none of
    // which changed, and reads no particle data.
    if ( topology == TopologyChange::None )
        return;

    // TopologyChange::Changed drops the device interaction list and marks it
    // dirty, so the next execute() rebuilds it against the current tree.
    //
    // _m2l_op_cache IS DELIBERATELY NOT CLEARED HERE. Everything dropped
    // below is indexed by cell index or by this tree's op_idx and is
    // meaningless against a different tree; the operator cache is keyed by
    // canonical geometry instead, so the tree changing is precisely the case
    // it exists to survive. What does empty it is a change to the inputs an
    // operator is a function of — see set_m2l_kernel_params and
    // set_root_half_width.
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

#if defined( CANOPY_ENABLE_DEBUG )
    auto h_dc_for_filter = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, _device_cells );
#endif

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
    // An indexed plan hands its emissions over as they are; a hash-driven
    // plan's lists are flattened on the host in S1.
    const bool indexed_plan = comm_plan.indexed_build();
    const std::vector<std::pair<int, int>>* plan_pairs =
        indexed_plan ? &comm_plan.m2l_emissions() : &_s1_flat_pairs;
    std::size_t n_list_pairs = 0;
    if ( indexed_plan )
        n_list_pairs = plan_pairs->size();
    else
        for ( const auto& kv : comm_plan.m2l_interaction_lists() )
            n_list_pairs += kv.second.size();
    const int total_pairs_count = static_cast<int>( n_list_pairs );

    // S1: the pairs as (target, source) cell indices, uploaded.
    {
    CANOPY_SCOPED_TIMER_DETAILED(
        Canopy::Profiling::TIMER_ILIST_S1_COLLECT_ENTRIES );
    if ( !indexed_plan )
    {
        _s1_flat_pairs.clear();
        _s1_flat_pairs.reserve( n_list_pairs );
        for ( const auto& [target_key, sources] :
              comm_plan.m2l_interaction_lists() )
        {
            const auto it = _key_to_cell_idx->find( target_key );
            if ( it == _key_to_cell_idx->end() )
                throw std::logic_error(
                    "Canopy::DownwardSweep: an M2L target of the "
                    "communication plan is not a cell of the sweep's tree" );
            for ( const auto& source : sources )
                _s1_flat_pairs.emplace_back( it->second, source.second );
        }
    }
    else if ( comm_plan.built_m2l_list_storage() ==
              M2LListStorage::Materialized )
    {
        // A Materialized indexed plan holds both; they must agree.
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
            h_pairs( plan_pairs->data(), n_list_pairs );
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
    grow( _s3_entry_key, _s3_entry_key_h, entry_cap, "ilist_s3_entry_key" );
    grow( _s3_entry_depth, _s3_entry_depth_h, entry_cap,
          "ilist_s3_entry_depth" );
    grow( _s3_entry_offset, _s3_entry_offset_h, entry_cap + 1,
          "ilist_s3_entry_offset" );
    grow( _s3_entry_target_idx, _s3_entry_target_idx_h, entry_cap,
          "ilist_s3_entry_target_idx" );
    grow_view( _s3_entry_shared, entry_cap, "ilist_s3_entry_shared" );
    grow( _s3_pair_source_key, _s3_pair_source_key_h, n_list_pairs,
          "ilist_s3_pair_source_key" );
    grow( _s3_pair_source, _s3_pair_source_h, n_list_pairs,
          "ilist_s3_pair_source" );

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
    // Stage 3: hash-map every (target, source) pair to a unique M2L operator
    // key (max_d, dd, ii, jj, kk), reduced by KernelType::canonicalize_key.
    // Pairs sharing a canonical key share an operator T.
    //
    // Whether pairs at different depths can share one is the basis's call,
    // not the sweep's: the key is built with max_d always present, and
    // canonicalize_key either keeps it (physical operators — one column per
    // level) or zeroes it (scale-normalized operators — every level collapsed
    // onto one column, which is what the solid-harmonic basis does and what
    // keeps its table at the realized-offset count).
    //
    // Unit grid: cell at depth d, index i has center (2i+1) * half_w_d, so
    // the difference of any two centers (at any depths) is an integer
    // multiple of half_w_max_d, where max_d = max(d_t, d_s). We use that as
    // the unit length.
    //
    // Range guards: pairs with |dd| > M2L_KEY_DD_MAX (the basis's
    // m2l_key_dd_max) or |offset| component > M2L_KEY_OFFSET_MAX route to
    // per-pair m2l_translate fallback. These guards exist purely to defend
    // against pathological tree state; a healthy MAC traversal does not
    // produce out-of-range pairs.
    // -----------------------------------------------------------------------
#if defined( CANOPY_ENABLE_DEBUG )
    std::vector<double> half_width_at_depth( _max_depth + 1, 0.0 );
#endif
    const int total_pairs = total_pairs_count;
    // Both branches write every pair's entry of the View: the hash-map
    // branch through the mirror and one upload, the dense branch directly.
    grow( _s3_pair_op_idx, _s3_pair_op_idx_h,
          static_cast<std::size_t>( total_pairs ), "ilist_s3_pair_op_idx" );
    // Host mirrors, filled by the hash-map branch's copy down only.
    const auto pair_op_idx = _s3_pair_op_idx_h;
    const auto entry_key = _s3_entry_key_h;
    const auto entry_depth = _s3_entry_depth_h;
    const auto entry_pair_offset = _s3_entry_offset_h;
    const auto pair_source_key = _s3_pair_source_key_h;
#if defined( CANOPY_ENABLE_DEBUG )
    const auto entry_target_idx = _s3_entry_target_idx_h;
    const auto pair_source = _s3_pair_source_h;
#endif
    const auto entries = Kokkos::make_pair( 0, n_entries );
    const auto pairs = Kokkos::make_pair( 0, total_pairs );
    std::unordered_map<M2LKey, int, M2LKeyHash> key_to_op;
    std::vector<M2LKey> ops;
    bool overflow_warned = false;

    // The column cap in force for this build: the byte budget's worth of
    // columns, floored by the configured count cap. Read once here so every
    // key in the serial merge below is tested against the same number.
    const int effective_op_cap = m2l_effective_op_cap();

    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_PAIRS );
#if defined( CANOPY_ENABLE_DEBUG )
        // Debug-only: precompute inv_half_width_at_depth so the
        // CANOPY_ENABLE_DEBUG side-by-side check below can run the original
        // FP/gather path for comparison. Stripped in release builds.
        std::vector<double> inv_half_width_at_depth( _max_depth + 1, 0.0 );
        {
            const int num_cells = _device_cells.extent( 0 );
            for ( int i = 0; i < num_cells; i++ )
            {
                const auto& dci = h_dc_for_filter( i );
                if ( dci.depth >= 0 && dci.depth <= _max_depth )
                    half_width_at_depth[dci.depth] = dci.half_width;
            }
            for ( int d = 0; d <= _max_depth; d++ )
                inv_half_width_at_depth[d] =
                    ( half_width_at_depth[d] > 0.0 )
                        ? ( 1.0 / half_width_at_depth[d] )
                        : 0.0;
        }
#endif
        // S3 classify: pure-integer pipeline. For each pair (target, source)
        // we decode (d, ix, iy, iz) from both MortonKeys and compute:
        //   dd    = d_s - d_t
        //   max_d = max(d_t, d_s)
        //   ii    = (2*ix_s+1 - 2^d_s) * 2^(max_d - d_s)
        //         - (2*ix_t+1 - 2^d_t) * 2^(max_d - d_t)   (jj, kk analogous)
        // This is what the original FP path
        //   lround( (sci.center[x] - tci.center[x]) * inv_half_width_at_depth[max_d] )
        // computes in exact arithmetic, with no per-source h_dc_for_filter
        // gather and no FP rounding. Bit-identical M2LKey output by construction.
        //
        // max_d is emitted into the key unconditionally and the key is then
        // handed to KernelType::canonicalize_key, exactly once, before any
        // hash or map lookup sees it. Applying it here and nowhere else is
        // what lets the serial merge below stay unchanged: the keys in
        // local_ops[t] are already canonical.
        //
        // Sharded: per-thread hashmap dedup (O(N) cache-resident),
        // then a tiny serial merge over distinct keys (globally bounded by
        // M2L_OP_COUNT_CAP), then a parallel local->global op-idx remap.
        // With set_dense_key_classify( true ) (the default) the same three
        // parts run in execution_space against one dense key table instead;
        // see the else branch.
        if ( !_dense_key_classify )
        {
        // The host classify and remap read the flattened list from the
        // mirrors; entry_begin below reads the offsets.
        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_SHARD );
        const auto entries_p1 = Kokkos::make_pair( 0, n_entries + 1 );
        Kokkos::deep_copy( Kokkos::subview( entry_key, entries ),
                           Kokkos::subview( _s3_entry_key, entries ) );
        Kokkos::deep_copy( Kokkos::subview( entry_depth, entries ),
                           Kokkos::subview( _s3_entry_depth, entries ) );
        Kokkos::deep_copy( Kokkos::subview( entry_pair_offset, entries_p1 ),
                           Kokkos::subview( _s3_entry_offset, entries_p1 ) );
        Kokkos::deep_copy( Kokkos::subview( pair_source_key, pairs ),
                           Kokkos::subview( _s3_pair_source_key, pairs ) );
#if defined( CANOPY_ENABLE_DEBUG )
        Kokkos::deep_copy( Kokkos::subview( entry_target_idx, entries ),
                           Kokkos::subview( _s3_entry_target_idx, entries ) );
        Kokkos::deep_copy( Kokkos::subview( pair_source, pairs ),
                           Kokkos::subview( _s3_pair_source, pairs ) );
#endif
        }

        const int nthreads = std::max(
            1, Kokkos::DefaultHostExecutionSpace().concurrency() );
        std::vector<int> entry_begin( nthreads + 1, 0 );
        const int* const offsets_begin = entry_pair_offset.data();
        const int* const offsets_end = offsets_begin + n_entries + 1;
        for ( int t = 1; t < nthreads; ++t )
        {
            const long long target =
                static_cast<long long>( t ) * total_pairs / nthreads;
            const int* it = std::lower_bound(
                offsets_begin, offsets_end, static_cast<int>( target ) );
            entry_begin[t] = static_cast<int>( it - offsets_begin );
        }
        entry_begin[nthreads] = n_entries;

        std::vector<std::unordered_map<M2LKey, int, M2LKeyHash>>
            local_k2o( nthreads );
        std::vector<std::vector<M2LKey>> local_ops( nthreads );
        for ( int t = 0; t < nthreads; ++t )
        {
            local_k2o[t].reserve( S3_PER_THREAD_KEYMAP_RESERVE );
            local_ops[t].reserve( S3_PER_THREAD_KEYMAP_RESERVE );
        }

        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_SHARD );
        Kokkos::parallel_for(
            "ilist_s3_classify_shard",
            Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(
                0, nthreads ),
            [&]( const int t ) {
                auto& kmap = local_k2o[t];
                auto& ops_t = local_ops[t];
                const int ebeg = entry_begin[t];
                const int eend = entry_begin[t + 1];
                for ( int ei = ebeg; ei < eend; ++ei )
                {
#if defined( CANOPY_ENABLE_DEBUG )
                    const auto& tci =
                        h_dc_for_filter( entry_target_idx( ei ) );
#endif

                    // Decode target geometry from MortonKey (once per entry).
                    const int d_t = entry_depth( ei );
                    int ix_t, iy_t, iz_t;
                    int d_t_decoded;
                    decode_morton( entry_key( ei ), d_t_decoded,
                                   ix_t, iy_t, iz_t );
                    // d_t_decoded matches entry_depth by construction (both
                    // derive from the same tree); used only as a debug-mode
                    // self-check below.
                    (void)d_t_decoded;
                    const int pow2_dt = 1 << d_t;
                    const int two_ix_t_off = 2 * ix_t + 1 - pow2_dt;
                    const int two_iy_t_off = 2 * iy_t + 1 - pow2_dt;
                    const int two_iz_t_off = 2 * iz_t + 1 - pow2_dt;

                    const int pbeg = entry_pair_offset( ei );
                    const int pend = entry_pair_offset( ei + 1 );
                    for ( int p = pbeg; p < pend; ++p )
                    {
                        const MortonKey s_key = pair_source_key( p );

                        // Decode source geometry from MortonKey — no gather.
                        int d_s, ix_s, iy_s, iz_s;
                        decode_morton( s_key, d_s, ix_s, iy_s, iz_s );

                        const int dd = d_s - d_t;
                        const int max_d = ( d_s > d_t ) ? d_s : d_t;
                        const int shift_s = max_d - d_s;
                        const int shift_t = max_d - d_t;
                        const int pow2_ds = 1 << d_s;
                        const int two_ix_s_off = 2 * ix_s + 1 - pow2_ds;
                        const int two_iy_s_off = 2 * iy_s + 1 - pow2_ds;
                        const int two_iz_s_off = 2 * iz_s + 1 - pow2_ds;
                        // Use 64-bit accumulators to be safe; the magnitudes
                        // are bounded by 2^(max_d+1) which fits in int32 for
                        // max_d <= 30, but max_d is bounded by tree depth
                        // (<= 20) so this is mostly defensive.
                        const long long ii64 =
                            static_cast<long long>( two_ix_s_off )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_ix_t_off )
                                * ( 1LL << shift_t );
                        const long long jj64 =
                            static_cast<long long>( two_iy_s_off )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_iy_t_off )
                                * ( 1LL << shift_t );
                        const long long kk64 =
                            static_cast<long long>( two_iz_s_off )
                                * ( 1LL << shift_s )
                            - static_cast<long long>( two_iz_t_off )
                                * ( 1LL << shift_t );
                        const int ii = static_cast<int>( ii64 );
                        const int jj = static_cast<int>( jj64 );
                        const int kk = static_cast<int>( kk64 );

                        int local_op = -1;
                        if ( max_d >= 0 && max_d <= _max_depth &&
                             std::abs( dd ) <= M2L_KEY_DD_MAX &&
                             std::abs( ii ) <= M2L_KEY_OFFSET_MAX &&
                             std::abs( jj ) <= M2L_KEY_OFFSET_MAX &&
                             std::abs( kk ) <= M2L_KEY_OFFSET_MAX )
                        {
                            // Canonicalize once, here, before the key is
                            // hashed. Both hash sites downstream (this
                            // per-thread kmap and the serial merge's
                            // key_to_op) therefore see canonical keys only;
                            // do not apply it a second time.
                            const M2LKey key = KernelType::canonicalize_key(
                                M2LKey{ max_d, dd, ii, jj, kk } );
                            auto it = kmap.find( key );
                            if ( it != kmap.end() )
                            {
                                local_op = it->second;
                            }
                            else
                            {
                                local_op = static_cast<int>( ops_t.size() );
                                kmap.emplace( key, local_op );
                                ops_t.push_back( key );
                            }
                        }

#if defined( CANOPY_ENABLE_DEBUG )
                        // Side-by-side correctness check: run the original
                        // FP/gather path and assert the M2LKey + fallback
                        // routing match. Stripped in release builds.
                        {
                            const auto& sci_dbg =
                                h_dc_for_filter( pair_source( p ) );
                            const int max_d_dbg =
                                std::max( d_t, sci_dbg.depth );
                            const double inv_unit_w_dbg =
                                ( max_d_dbg >= 0 &&
                                  max_d_dbg <= _max_depth )
                                    ? inv_half_width_at_depth[max_d_dbg]
                                    : 0.0;
                            const double dx_dbg =
                                sci_dbg.center[0] - tci.center[0];
                            const double dy_dbg =
                                sci_dbg.center[1] - tci.center[1];
                            const double dz_dbg =
                                sci_dbg.center[2] - tci.center[2];
                            const int ii_dbg = static_cast<int>(
                                std::lround( dx_dbg * inv_unit_w_dbg ) );
                            const int jj_dbg = static_cast<int>(
                                std::lround( dy_dbg * inv_unit_w_dbg ) );
                            const int kk_dbg = static_cast<int>(
                                std::lround( dz_dbg * inv_unit_w_dbg ) );
                            const int dd_dbg =
                                sci_dbg.depth - d_t;
                            const bool in_range_dbg =
                                ( inv_unit_w_dbg > 0.0 &&
                                  std::abs( dd_dbg ) <= M2L_KEY_DD_MAX &&
                                  std::abs( ii_dbg ) <=
                                      M2L_KEY_OFFSET_MAX &&
                                  std::abs( jj_dbg ) <=
                                      M2L_KEY_OFFSET_MAX &&
                                  std::abs( kk_dbg ) <=
                                      M2L_KEY_OFFSET_MAX );
                            const bool in_range_new =
                                ( max_d >= 0 && max_d <= _max_depth &&
                                  std::abs( dd ) <= M2L_KEY_DD_MAX &&
                                  std::abs( ii ) <=
                                      M2L_KEY_OFFSET_MAX &&
                                  std::abs( jj ) <=
                                      M2L_KEY_OFFSET_MAX &&
                                  std::abs( kk ) <=
                                      M2L_KEY_OFFSET_MAX );
                            const bool ok =
                                ( d_t == d_t_decoded ) &&
                                ( d_s == sci_dbg.depth ) &&
                                ( dd == dd_dbg ) &&
                                ( in_range_dbg == in_range_new ) &&
                                ( !in_range_new ||
                                  ( ii == ii_dbg && jj == jj_dbg &&
                                    kk == kk_dbg ) );
                            if ( !ok )
                            {
                                std::fprintf(
                                    stderr,
                                    "[Canopy DEBUG] S3 decode mismatch "
                                    "ei=%d si=%d p=%d: "
                                    "new(d_t=%d d_s=%d dd=%d ii=%d jj=%d "
                                    "kk=%d in=%d) "
                                    "old(d_t=%d d_s=%d dd=%d ii=%d jj=%d "
                                    "kk=%d in=%d) "
                                    "tkey=%llu skey=%llu\n",
                                    ei, p - pbeg, p,
                                    d_t, d_s, dd, ii, jj, kk,
                                    in_range_new ? 1 : 0,
                                    d_t, sci_dbg.depth, dd_dbg,
                                    ii_dbg, jj_dbg, kk_dbg,
                                    in_range_dbg ? 1 : 0,
                                    static_cast<unsigned long long>(
                                        entry_key( ei ) ),
                                    static_cast<unsigned long long>(
                                        s_key ) );
                                std::abort();
                            }
                        }
#endif

                        pair_op_idx( p ) = local_op;
                    }
                }
            } );
        } // S3a

        // Serial merge of per-thread local op tables into global ops/key_to_op,
        // building a local->global remap per thread. Total work is bounded by
        // sum of distinct keys per thread (in practice ~16 k globally), so
        // this is tiny relative to the 550 M-pair classify pass.
        std::vector<std::vector<int>> local_to_global( nthreads );

        {
        CANOPY_SCOPED_TIMER_DETAILED( Canopy::Profiling::TIMER_ILIST_S3_MERGE );
#ifdef CANOPY_ENABLE_PROFILING
        // THE DEMANDED KEY SET. Read-only instrumentation: it is inserted
        // into below BEFORE the cap test, so it sees every distinct canonical
        // key this merge sees whether or not the key gets a column, and it is
        // read by nothing — not ops, not key_to_op, not local_to_global, not
        // pair_op_idx, not _m2l_realized_keys, not the operator cache and not
        // the fallback tables. Its only consumer is _m2l_demanded_op_count
        // after the loop. A write from here into any of those would move the
        // overflow set and present as a tolerance failure in unrelated code
        // (risk R1 in tasks/add-canopy-t6.md in the Beatnik repo), which is
        // why the two builds' realized output is compared rather than
        // inspected.
        //
        // The keys in local_ops[t] are ALREADY CANONICAL — canonicalization
        // happens once at the classify pass's single hash site and is
        // guaranteed there — so this inserts them as they are and does not
        // apply canonicalize_key a second time.
        std::unordered_set<M2LKey, M2LKeyHash> demanded;
        demanded.reserve( S3_PER_THREAD_KEYMAP_RESERVE );

        // Both figures are PER BUILD, so clear the flag here rather than
        // letting one saturating build make every later one look saturated.
        _m2l_demand_saturated = false;
#endif

        for ( int t = 0; t < nthreads; ++t )
        {
            local_to_global[t].resize( local_ops[t].size() );
            for ( int lo = 0;
                  lo < static_cast<int>( local_ops[t].size() ); ++lo )
            {
                const M2LKey& key = local_ops[t][lo];

#ifdef CANOPY_ENABLE_PROFILING
                // Before the cap test, deliberately: the demand is what the
                // tree asks for, not what the table grants. Stop inserting at
                // M2L_DEMAND_COUNT_CAP rather than letting an adversarial
                // tree exhaust memory in a diagnostic (risk R2), and say so
                // through the flag so the count reads as a lower bound.
                if ( static_cast<int>( demanded.size() ) <
                     M2L_DEMAND_COUNT_CAP )
                    demanded.insert( key );
                else
                    _m2l_demand_saturated = true;
#endif

                auto it = key_to_op.find( key );
                int g;
                if ( it != key_to_op.end() )
                {
                    g = it->second;
                }
                else if ( static_cast<int>( ops.size() ) <
                          effective_op_cap )
                {
                    g = static_cast<int>( ops.size() );
                    key_to_op.emplace( key, g );
                    ops.push_back( key );
                }
                else
                {
                    g = -1;
                    if ( !overflow_warned )
                    {
                        std::fprintf(
                            stderr,
                            "[Canopy] M2L op count exceeded cap %d "
                            "(configured count cap %d, byte budget %zu B "
                            "at %zu B per key); remaining pairs route to "
                            "fallback path.\n",
                            effective_op_cap, _m2l_op_count_cap,
                            _m2l_op_table_byte_budget,
                            KernelType::bytes_per_key );
                        overflow_warned = true;
                    }
                }
                local_to_global[t][lo] = g;
            }
        }

#ifdef CANOPY_ENABLE_PROFILING
        _m2l_demanded_op_count = static_cast<int>( demanded.size() );
#endif
        } // S3b

        {
        CANOPY_SCOPED_TIMER_DETAILED( Canopy::Profiling::TIMER_ILIST_S3_REMAP );

#ifdef CANOPY_ENABLE_PROFILING
        // THE PER-REASON FALLBACK BREAKDOWN, accumulated in the remap below
        // because THIS IS THE ONLY PLACE THE TWO REASONS ARE STILL
        // DISTINGUISHABLE: a pair's local op index `lo` is visible here
        // beside the global index it maps to, and after this loop both
        // refusals are the same -1 in pair_op_idx. Read-only instrumentation
        // in the same sense as the demanded set above -- it reads pair_op_idx
        // and entry_depth and writes neither, and touches none of ops,
        // key_to_op, local_to_global, _m2l_realized_keys, the operator cache
        // or the fallback tables (risk R1 in tasks/add-canopy-t6.md in the
        // Beatnik repo). One slot per thread rather than an atomic, since the
        // pair slices are disjoint by construction; summed after the fence.
        std::vector<long long> fb_range_guard_per_thread( nthreads, 0 );
        std::vector<long long> fb_count_cap_per_thread( nthreads, 0 );
        std::vector<long long> fb_dropped_per_thread( nthreads, 0 );
#endif

        // Parallel local->global op-idx remap over the disjoint pair slices.
        Kokkos::parallel_for(
            "ilist_s3_remap",
            Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(
                0, nthreads ),
            [&]( const int t ) {
                const auto& l2g = local_to_global[t];
                for ( int ei = entry_begin[t]; ei < entry_begin[t + 1]; ++ei )
                {
#ifdef CANOPY_ENABLE_PROFILING
                    const int d = entry_depth( ei );
#endif
                    const int pend = entry_pair_offset( ei + 1 );
                    for ( int p = entry_pair_offset( ei ); p < pend; ++p )
                    {
                        const int lo = pair_op_idx( p );
                        pair_op_idx( p ) = ( lo >= 0 ) ? l2g[lo] : -1;
#ifdef CANOPY_ENABLE_PROFILING
                        if ( pair_op_idx( p ) < 0 )
                        {
                            // The depth test FIRST, and with the same bounds
                            // the fallback-table assembly below uses, so that
                            // the two reason counters hold exactly the pairs
                            // that table will place and their sum is
                            // total_fallback_pair_count() with nothing left
                            // over.
                            if ( d < 0 || d > _max_depth )
                                ++fb_dropped_per_thread[t];
                            else if ( lo < 0 )
                                ++fb_range_guard_per_thread[t];
                            else
                                ++fb_count_cap_per_thread[t];
                        }
#endif
                    }
                }
            } );

#ifdef CANOPY_ENABLE_PROFILING
        _m2l_fallback_pairs_range_guard = 0;
        _m2l_fallback_pairs_count_cap = 0;
        _m2l_fallback_pairs_depth_dropped = 0;
        for ( int t = 0; t < nthreads; ++t )
        {
            _m2l_fallback_pairs_range_guard += fb_range_guard_per_thread[t];
            _m2l_fallback_pairs_count_cap += fb_count_cap_per_thread[t];
            _m2l_fallback_pairs_depth_dropped += fb_dropped_per_thread[t];
        }
#endif
        } // S3c

        // Stage 5 reads pair_op_idx from the device; its other inputs are
        // there from stage 1.
        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S5_DEVICE_UPLOAD );
        Kokkos::deep_copy( Kokkos::subview( _s3_pair_op_idx, pairs ),
                           Kokkos::subview( pair_op_idx, pairs ) );
        }
        }
        else
        {
        // Dense-key classify (set_dense_key_classify), in execution_space.
        // The same per-pair arithmetic and range guards as above; the key's
        // slot in _s3_slot_table replaces both hash maps. The kernels capture
        // local copies of the member Views and constants, never this.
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
                "more than INT_MAX slots; use set_dense_key_classify( false )" );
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

        // Marked dirty before the classify claims a slot; cleared after the
        // reset, so a throw in between has the next build refill the table.
        _s3_slot_table_dirty = true;

        {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_ILIST_S3_CLASSIFY_SHARD );
        // One team per target, its pairs over the team's threads. Each pair
        // lowers its key's slot to its own index, so the slot ends holding
        // the key's first occurrence. The plain load skips the atomic for a
        // pair later than the slot's current holder.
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
        // writes their slots in increasing pair index, which is
        // first-occurrence order, and gives each first occurrence its key's
        // column (-1 past the cap). It writes only distinct and
        // d_pair_op_idx, which it never reads.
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
        // The demanded-key count, read off the distinct list: every distinct
        // key appears there once, before the op-count cap, so its length is
        // the count the hash-map merge's set reaches, capped at
        // M2L_DEMAND_COUNT_CAP. Timed on its own, as profiling-only cost.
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
        // THE PER-REASON FALLBACK BREAKDOWN, as in the hash-map remap above:
        // one reduction over targets of all three counts, each fallback pair
        // under exactly one reason. The depth test comes first, with the
        // bounds the fallback-table assembly uses; a pair's slot is -1
        // exactly when the range guards refused it. A RangePolicy reduction
        // of one struct, not a TeamPolicy one with combined reducers.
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
    }

    const int n_unique_ops = static_cast<int>( ops.size() );

#ifdef CANOPY_ENABLE_PROFILING
    // The realized key count, instrumented. Before this line the only figure
    // on record was a tuning comment's "globally ~16 k under MAC=0.5" —
    // a claim, never a measurement, and 50x the textbook 316-offset figure
    // (risk R7 in tasks/abstract-solver-backend.md). The table's size follows
    // from it and the basis's bytes_per_key, and it is the product that
    // decides whether a compressed-operator basis is buildable at all, so
    // both are printed. Per rank and unreduced: the key set is per rank, and
    // a mean over ranks would hide the rank that actually runs out of memory.
    //
    // key_needs_level says whether this basis's keys carry the absolute level
    // (canonicalize_key keeps max_d) or collapse every level onto one column
    // (it zeroes max_d). A level-carrying basis realizes strictly more keys on
    // the same tree — measured at 4628 against 2572, a factor of 1.8, on one
    // 694-cell tree (T7) — so it is printed beside the count that it explains.
    //
    // n_demanded_ops is the count the merge SAW against the n_unique_ops it
    // ADMITTED. They are equal exactly when nothing overflowed; when they
    // differ, n_demanded_ops is the cap the tree actually wants and
    // n_unique_ops is pinned at effective_cap by construction, which is why
    // the realized figure alone cannot size the cap. demand_saturated=1 makes
    // n_demanded_ops a lower bound of M2L_DEMAND_COUNT_CAP.
    //
    // fb_range_guard and fb_count_cap are the per-reason breakdown of the
    // pairs that took the per-pair fallback, in PAIRS; they sum to
    // total_fallback_pair_count() exactly, and fb_dropped (which must be 0)
    // is the refused pairs that reached neither table.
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

    // Retain the realized key list past the end of this function as a
    // read-only diagnostic surface (see m2l_realized_keys()). Copy rather
    // than move: `ops` is still consumed by the stage-4 table build below.
    _m2l_realized_keys = ops;

    // -----------------------------------------------------------------------
    // Stage 4: fill the persistent operator cache with the canonical keys it
    // lacks, then assemble this tree's (Nt, Ns, n_unique_ops) table out of it
    // in memory_space (see set_device_op_table_assembly).
    //
    // TWO STRUCTURES, TWO LIFETIMES, and keeping them apart is the whole of
    // this stage. The cache (_m2l_op_cache, keyed by canonical M2LKey) is
    // geometry-keyed and persists: a key built once is never built again. The
    // table is per tree — its columns are this build's op_idx order, which is
    // the order the CSRs below index — and is rebuilt on the dirty flag
    // exactly as before. A repartition that moves particles without realizing
    // a new key therefore re-derives the map and copies columns, and calls
    // KernelType::build_m2l_operators zero times. m2l_op_keys_built_count()
    // is what says so; interaction_list_build_count() cannot, since it
    // increments either way.
    //
    // THE BUILDER GETS LENGTHS, THE KEYS STAY INTEGER. unit_w[d] is the
    // half-width at depth d, w_root / 2^d, exact in binary floating point
    // because the divisor is a power of two. A basis reads it at the key's
    // max_d. The solid-harmonic basis has had max_d canonicalized to 0 and
    // must not read it at all — see build_m2l_operators on LaplaceKernel —
    // so for it this array exists and is ignored, which is exactly the
    // property key_needs_level declares.
    // -----------------------------------------------------------------------
    {
        const int Nt = KernelType::num_coeffs_per_cell;
        const int Ns = KernelType::m2l_num_src_coeffs;

        // The cache is held to the same column cap as the table. It can be
        // over it without any key being missing: set_m2l_op_table_byte_budget
        // can lower the budget under a cache that is already larger, and that
        // setter deliberately does not empty the cache (the budget does not
        // change what an operator IS, only how many may be held). Enforce the
        // bound here, where the cap is read, rather than there.
        if ( _m2l_op_cache_size > effective_op_cap )
            clear_m2l_op_cache();

        // ---- 4a: build the operators the cache does not already hold. ----
        if ( n_unique_ops > 0 )
        {
            // The keys this tree realized that are not in the cache, in this
            // build's column order. `ops` is already distinct, so no dedup is
            // needed here.
            std::vector<M2LKey> missing;
            for ( int op_idx = 0; op_idx < n_unique_ops; op_idx++ )
                if ( _m2l_op_cache_index.find( ops[op_idx] ) ==
                     _m2l_op_cache_index.end() )
                    missing.push_back( ops[op_idx] );

            if ( !missing.empty() )
            {
                // Overflow: emptying and refilling from this tree's keys
                // always fits, because the serial merge above refused every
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

                // The unit length at each level, handed to the builder. See
                // set_root_half_width for why this is a stored scalar rather
                // than something recovered from the cells here.
                std::vector<double> unit_w( _max_depth + 1, 0.0 );
                if ( _max_depth >= 0 )
                {
                    unit_w[0] = _root_half_width;
                    for ( int d = 1; d <= _max_depth; d++ )
                        unit_w[d] = unit_w[d - 1] * 0.5;
                }

                // build_m2l_operators runs on host, so it needs a HostSpace
                // aux. Build one rather than mirroring the device aux: the
                // sweep cannot mirror a struct it is not allowed to look
                // inside. This is bit-identical, not merely equal —
                // build_aux_tables fills every entry on a host mirror from a
                // pure function of (n, m) before deep-copying, so the host
                // build and a mirror of the device build produce the same
                // bytes. Built only when there are keys to build, so a
                // rebuild that hits the cache entirely costs nothing here.
                const auto h_aux =
                    KernelType::template build_aux_tables<Kokkos::HostSpace>(
                        KernelType::max_order, _m2l_kernel_params );

                // Columns [first_col, first_col + n_missing) are contiguous
                // in a LayoutLeft view, so this subview is the operator set
                // the basis expects: column j is the operator for missing[j].
                auto dst = Kokkos::subview(
                    _m2l_op_cache, Kokkos::ALL, Kokkos::ALL,
                    Kokkos::make_pair( first_col, first_col + n_missing ) );

                // ONE CALL FOR THE WHOLE MISSING SET, deliberately: a basis
                // that can share a factorization across keys has nowhere else
                // to do it.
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

        if ( _device_op_table_assembly )
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S4_OP_TABLE_COPY );
            if ( n_unique_ops > 0 )
            {
                // Each column's cache position, looked up by key every build:
                // ops[] is stage 3's hash-map merge order, which can differ
                // between builds of the same key set.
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
        else
        {
            auto h_op = Kokkos::create_mirror_view( op_table );

            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_ILIST_S4_OP_TABLE_COPY );
            for ( int op_idx = 0; op_idx < n_unique_ops; op_idx++ )
            {
                const int src_col = _m2l_op_cache_index.at( ops[op_idx] );
                // A column-to-column copy of the basis's own element type.
                // Bitwise, not merely numerically, equal to what the builder
                // wrote — which is what lets this task move WHERE the table is
                // built without moving WHAT is in it.
                auto src = Kokkos::subview( _m2l_op_cache, Kokkos::ALL,
                                            Kokkos::ALL, src_col );
                auto dst = Kokkos::subview( h_op, Kokkos::ALL, Kokkos::ALL,
                                            op_idx );
                for ( int t = 0; t < Nt; t++ )
                    for ( int sidx = 0; sidx < Ns; sidx++ )
                        dst( t, sidx ) = src( t, sidx );
            }
            Kokkos::deep_copy( op_table, h_op );
        }
        _m2l_op_table = op_table;
    }

    // -----------------------------------------------------------------------
    // Stage 5 (Tier 2): build target-major CSRs, partitioned by target
    // sharedness, in execution_space. The fused team-per-target kernel walks
    // each target's source slice and writes its local once; no atomics on
    // _locals. Pairs with op_idx == -1 stay in the CSR (skipped at runtime)
    // and are also entered into the per-depth fallback tables. Each physical
    // pair is therefore processed by exactly one path: fast pairs by the
    // fused kernel, fallback pairs by run_m2l_fallback_at_depth.
    //
    // Entries are in (depth, target_idx) order, so each partition keeps that
    // order and run_m2l_at_depth(d) operates on the contiguous depth-d slice
    // of the shared CSR given by _m2l_sh_csr_depth_offsets. Entry e's pairs
    // [entry_offset(e), entry_offset(e + 1)) of pair_source and pair_op_idx
    // are copied in order. The fallback table holds the pairs with
    // op_idx < 0 of the entries whose depth is in [0, max_depth], entries in
    // order and each entry's pairs in order, which is ascending depth. The
    // output Views are allocated fresh on every build: compact_m2l_lists's
    // alias check relies on it.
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
    // Pre-sweep bulk exchange: we send each of our cells whose multipole
    // is in another rank's interaction list, and receive remote source
    // multipoles we need. This overwrites multipoles at the remote
    // cell indices in our view.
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
// Tier 2 fused team-per-target M2L kernel. Each team owns one target cell
// and walks its CSR source slice, driving the basis's three M2L stages:
//
//   KernelType::m2l_pre_cell   once per source cell in the slice,
//   KernelType::m2l_core       once per (target, source) pair,
//   KernelType::m2l_post_cell  once, after the slice, to write _locals.
//
// The sweep owns the traversal, the CSR walk, the team launch, the scratch
// allocation and its zero-fill; it owns nothing about the arithmetic. The
// operator set is opaque here — it is carried into the stages untouched and
// selected only by the integer op_idx the CSR holds. Pairs with
// op_idx == -1 are skipped; they are processed by the per-depth fallback
// path.
//
// The scratch is KernelType::m2l_scratch_bytes(NComps) raw bytes of team
// scratch, zero-filled once per team before the pair loop and shared by all
// three stages. The layout inside is the basis's: the solid-harmonic basis
// splits it into separate real and imaginary scalar arrays, a choice that
// halves shared-memory bank conflicts and is arithmetic-visible, and that
// is why the sweep hands over bytes rather than a typed accumulator view.
// A basis whose accumulator identity element is not all-zero bytes must
// establish it itself.
//
// m2l_post_cell uses += into _locals (read-modify-write, no atomics) so the
// kernel is composable with both the L2L-pre-existing state on shared
// targets at per-depth time and the (zero-initialized) state on nonshared
// targets.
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

    // Raw bytes: the basis owns the layout inside (see
    // KernelType::m2l_scratch_bytes), the sweep only sizes it, zero-fills
    // it and passes it to the stages.
    using ScratchBytes = Kokkos::View<char*, scratch_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    // constexpr, not a runtime size: NComps is a compile-time constant and
    // m2l_scratch_bytes is constexpr, so the stages' internal extents stay
    // compile-time and the fused kernel keeps unrolling as it did before
    // the arithmetic moved into the basis.
    constexpr size_t scratch_bytes = KernelType::m2l_scratch_bytes( NComps );
    constexpr int scratch_bytes_int = static_cast<int>( scratch_bytes );

    // Kokkos::AUTO picks a sensible team_size per backend (e.g. 32-128 on
    // CUDA, 1 on Serial). Nt=28 at P=6 fits inside a warp; AUTO has been
    // observed to choose ~32 there, which gives good occupancy.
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

            // Zero-fill is a byte fill because the layout is the basis's.
            // Every floating-point accumulator this can hold has an
            // all-zero-bytes representation under IEEE-754.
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
// run_m2l_all: process M2L for every nonshared target, batched across all
// depths in one kernel launch. Safe to do before the per-depth loop
// because the snapshot/allreduce barrier only operates on shared cells,
// which run_m2l_all does not touch.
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
// run_m2l_at_depth: process M2L contributions whose target sits at the
// given depth and is shared (i.e., needs the snapshot/allreduce barrier),
// plus the per-depth fallback slice. Nonshared targets are handled in
// one batch by run_m2l_all() before the per-depth loop.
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
// Per-pair m2l_translate fallback for guard-rail-violating pairs at one
// depth. Reads the (target, source) slice
//   [_m2l_fallback_offsets_host[depth], _m2l_fallback_offsets_host[depth+1])
// and applies the existing m2l_translate kernel one team per pair. In
// healthy MAC traversals this list is empty.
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
    // Parents at `depth` translate to their children at `depth+1`.
    // For each parent this rank processes, iterate over its children
    // and call l2l_translate. One team per parent. Each team writes
    // to its (up to 8) children; since each child has only one parent,
    // no atomics are needed.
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
    // Capture the value of _locals at all shared cells at this depth
    // BEFORE M2L runs. After M2L, allreduce_shared_locals_at_depth will
    // use the snapshot to isolate the M2L contribution (which differs
    // between ranks and must be summed) from the L2L-inherited part
    // (which is identical on all ranks and must NOT be summed).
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
    // Shared cells at this depth had M2L run by every rank with each
    // rank using the multipoles it has locally. We need to sum the
    // partial M2L contributions across ranks. The snapshot captured
    // before M2L lets us subtract out the L2L-inherited value (which
    // is the same on every rank) so the allreduce only sums the
    // genuinely-disjoint M2L deltas.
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
    // L2L plan: parent-owner sends L to child-owner. The cell_key in
    // the L2L plan is the PARENT's key. We filter entries where the
    // parent is at `depth` — meaning this exchange happens after L2L
    // has completed at depth d and populated children at d+1 on the
    // parent's rank. The children on child-owner rank are at d+1 too,
    // so we send the children's resulting local coefficients.
    //
    // Wait — the L2L plan as built in CommunicationPlan encodes what
    // we need to send and receive for the parent->child transfer. The
    // cell_key is the PARENT, and remote_rank is the CHILD's owner.
    // We send the parent's local, but actually what we want to transmit
    // is the result of applying L2L to each child — which is the child's
    // local coefficients AFTER this rank (the parent owner) has added
    // the L2L contribution.
    //
    // Reconsidering: after L2L runs on the parent's rank, it writes
    // into the CHILD'S storage on the parent's rank. We then send the
    // CHILD'S updated local to the CHILD'S owner. The child's owner
    // adds the received values to its own child-local storage (which
    // may have additional M2L contributions that arrived from elsewhere).
    //
    // To implement this cleanly, we should send the children's locals,
    // not the parent's. We iterate the plan and use the parent key to
    // discover which children need to be sent.

    const auto& l2l = comm_plan.l2l_plan();

    auto h_dc = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                     _device_cells );

    // The cell_key in each L2L plan entry is the CHILD's key. Filter to
    // entries whose child is at depth+1 (i.e. whose parent is at the depth
    // we just finished L2L'ing on), then group by peer rank and sort each
    // peer's list by MortonKey for deterministic pack/unpack alignment.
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

            // GradWriter is a class-level struct (not a nested lambda) so
            // CUDA can use it inside a device lambda without the
            // "nested extended lambda" restriction firing.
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

// -------------------------------------------------------------------------
// Private member for multipoles pointer used by M2L kernels.
// We store it at the start of execute() and reference inside
// run_m2l_at_depth. Declared here as a trailing private data member.
// -------------------------------------------------------------------------
// (Declared in a separate section below in the class to keep the
// implementation above readable. For this single-file header, we
// add the member as an 'mutable' so we can set it from execute(),
// which is a non-const method anyway.)

// Forward-declared storage for the multipoles view during execute().
// We add this member to the class.
// (Implemented by adding _m2l_multipoles_view as a member.)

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
        // Zero local coefficients
        {
            CANOPY_SCOPED_TIMER_DETAILED(
                Canopy::Profiling::TIMER_DN_ZERO_LOCALS );
            // coeff_type() is the basis's coefficient identity element.
            Kokkos::deep_copy( _locals, coeff_type() );
            Kokkos::fence();
        }

        // Stash the multipoles for the M2L kernel
        _m2l_multipoles_view = multipoles;

        // Shared-cell slot coverage is per-solve, so a caller re-executing
        // reads this solve's numbers and not the sum over every solve.
        _shared_slot_expected = 0;
        _shared_snapshot_writes = 0;
        _shared_pack_writes = 0;
        _shared_unpack_writes = 0;
        _shared_slot_aliased = 0;
        _shared_slot_unwritten = 0;

        // Build device-side interaction list if dirty. The function
        // early-returns when clean, so the timer just measures the
        // dirty-flag check on the cached path.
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

        // Pre-sweep: exchange remote multipoles needed for M2L
        exchange_multipoles_for_m2l( multipoles, comm_plan );

        // Process all M2L pairs whose target is non-shared in one batch,
        // pooling across depths for maximum GEMM size. Safe because the
        // snapshot/allreduce barrier in the per-depth loop only operates
        // on shared cells, which run_m2l_all does not touch.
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

        // L2P: evaluate local expansion at each particle. After step 5
        // every multipole/local in the pipeline is in scale-normalized
        // form, so l2p_evaluate consumes L̄ directly.
        run_l2p( particle_positions, potential_out, gradient_out,
                 compute_gradient );
    }
    CANOPY_PRINT_DOWNWARD_TIMERS( _comm );
    CANOPY_PRINT_ILIST_TIMERS( _comm );
}

} // namespace Canopy

#endif // CANOPY_DOWNWARD_SWEEP_HPP
