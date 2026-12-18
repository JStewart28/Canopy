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

#ifndef CANOPY_COMMUNICATIONPLAN_HPP
#define CANOPY_COMMUNICATIONPLAN_HPP

#include <Canopy_Profiling.hpp>
#include <Canopy_TreeBuilder.hpp>
#include <Canopy_TreePartitioner.hpp>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Canopy
{

// ============================================================================
// CellTransfer — a single cell-data send or receive between ranks
// ============================================================================

struct CellTransfer
{
    MortonKey cell_key; // which cell's data is being transferred
    int remote_rank;    // the other rank involved
};

// ============================================================================
// VerticalPlan — communication plan for M2M (upward) or L2L (downward)
//
// During the upward sweep, a child cell's multipole coefficients must
// reach the parent cell's owner. During the downward sweep, a parent
// cell's local expansion must reach each child cell's owner.
//
// For shared (replicated) cells at or above the replication depth,
// no point-to-point communication is needed — all ranks compute
// partial contributions and use MPI_Allreduce instead.
// ============================================================================

struct VerticalPlan
{
    // Point-to-point transfers for cells below the replication depth.
    // Sends: cells whose data this rank must send to another rank.
    // Receives: cells whose data this rank expects from another rank.
    std::vector<CellTransfer> sends;
    std::vector<CellTransfer> receives;

    // Shared cells at or above replication depth that need allreduce
    // during the upward sweep (M2M). During the downward sweep (L2L),
    // shared cells don't need allreduce — all ranks already have
    // the complete local expansion from the parent.
    std::vector<MortonKey> shared_cells;

    // Maximum tree depth (for iterating layers in order)
    int max_depth;
};

// ============================================================================
// M2LPlan — communication plan for the M2L interaction phase
//
// Each cell needs multipole coefficients from cells in its interaction
// list. If a source cell is owned by a different rank (or is shared),
// the data must be communicated.
//
// We precompute the full interaction list for every cell this rank
// processes, then extract the cross-rank subset as sends/receives.
// ============================================================================

struct M2LPlan
{
    // Cross-rank transfers: source cells this rank needs from others
    std::vector<CellTransfer> receives;

    // Source cells other ranks need from this rank
    std::vector<CellTransfer> sends;
};

// ============================================================================
// P2PPlan — communication plan for direct near-field particle interactions
//
// Each leaf cell needs particle data from neighboring leaf cells for
// direct (P2P) evaluation. If a neighbor is on a different rank,
// those particles must be halo-exchanged.
//
// The plan stores which neighbor leaves are remote (for building a
// Cabana::Halo) and the neighbor list for each local leaf.
// ============================================================================

// P2P neighbour lists of a build as a CSR over the `cells` passed to
// build() (host memory, owned by the CommunicationPlan). Target t's sources
// are sources[offsets[t], offsets[t + 1]), cell indices into `cells`, sorted
// by key, so they are P2PPlan::neighbor_lists of cells[t].key in order (self
// included). offsets has cells.size() + 1 entries; a target that is not an
// owned leaf has an empty group.
struct P2PNeighborCSR
{
    std::vector<int> offsets;
    std::vector<int> sources;
};

struct P2PPlan
{
    // For each locally-owned leaf, the set of leaf cell keys that are
    // its P2P neighbors (same level or different level in adaptive case).
    // Includes the leaf itself (self-interaction).
    std::unordered_map<MortonKey, std::vector<MortonKey>> neighbor_lists;

    // Remote leaf keys whose particles this rank needs (ghost leaves)
    std::vector<MortonKey> ghost_leaf_keys;

    // Which rank owns each ghost leaf
    std::vector<int> ghost_leaf_owners;

    // Locally-owned leaves that this rank must send to other ranks, because
    // a remote rank has this leaf in its P2P neighbor list.
    // cell_key is the local leaf; remote_rank is the destination rank.
    // A single leaf may appear multiple times (once per destination rank).
    std::vector<CellTransfer> send_leaves;
};

// ============================================================================
// EmptyLeafPairs — which pairs naming an empty leaf the plan's traversal keeps.
//
//   All           Every cell is live; the plan has every pair.
//   NearOccupied  Live cells are the occupied leaves, the empty leaves that
//                 touch an occupied leaf (face, edge or corner), and every
//                 internal cell with a live child. No pair names a cell
//                 outside that set.
// ============================================================================
enum class EmptyLeafPairs
{
    All,
    NearOccupied
};

// ============================================================================
// M2LListStorage — whether build() materializes the per-target M2L
// interaction lists (m2l_interaction_lists()).
//
//   Materialized   The lists and m2l_emissions().
//   EmissionsOnly  m2l_emissions() only.
// ============================================================================
enum class M2LListStorage
{
    Materialized,
    EmissionsOnly
};

// ============================================================================
// CommunicationPlan
//
// Precomputes and stores persistent communication plans for all four
// FMM phases. Call build() after tree construction and partitioning.
// If the tree topology or ownership changes, call build() again.
//
// The plans are independent of the expansion coefficients and particle
// data — they describe WHAT needs to be communicated and between WHICH
// ranks, not the data itself. The actual data exchange is performed by
// the FMM solver using these plans.
//
// Template Parameters:
//   DeviceType - Kokkos device type
// ============================================================================

template <class MemorySpace, class ExecutionSpace>
class CommunicationPlan
{
  public:
    using memory_space = MemorySpace;
    using execution_space = ExecutionSpace;

    // -----------------------------------------------------------------------
    // Constructor
    //
    // mac_theta selects the multipole acceptance criterion used by the
    // dual-tree traversal in build_all_interaction_lists. The MAC is the
    // exafmm-style spherical test R*theta > r_T + r_S where r is the
    // circumradius of a cube cell (sqrt(3)*half_width). Smaller theta is
    // more conservative (more pairs, deeper expansions converge); larger
    // theta is less conservative (fewer pairs, requires larger P for
    // equivalent accuracy). Default 0.5 is the closest single-knob match
    // to the legacy 4*max(half_width) Chebyshev rule. exafmm's default
    // is 0.4. Must satisfy 0 < theta < 1.
    // -----------------------------------------------------------------------
    CommunicationPlan( MPI_Comm comm, double mac_theta = 0.5 )
        : _comm( comm )
        , _valid( false )
        , _theta( mac_theta )
    {
        MPI_Comm_rank( _comm, &_rank );
        MPI_Comm_size( _comm, &_nprocs );
    }

    double mac_theta() const { return _theta; }

    // Plummer softening length (eps) and the multiple of it below which pairs
    // are forced to the softened near-field (P2P) instead of M2L, so the
    // unsoftened multipole far-field stays accurate (see mac_satisfied). eps=0
    // disables the floor.
    void set_near_softening( double eps, double factor )
    {
        _near_softening = eps;
        _near_softening_k = factor;
    }

    // Which pairs naming an empty leaf the next build() keeps; see
    // EmptyLeafPairs.
    void set_empty_leaf_pairs( EmptyLeafPairs mode ) { _empty_leaf_pairs = mode; }
    EmptyLeafPairs empty_leaf_pairs() const { return _empty_leaf_pairs; }

    // Whether the next build() materializes the M2L interaction lists; see
    // M2LListStorage.
    void set_m2l_list_storage( M2LListStorage s ) { _m2l_list_storage = s; }
    // The storage the last build() used.
    M2LListStorage built_m2l_list_storage() const
    {
        return _built_m2l_list_storage;
    }

    // -----------------------------------------------------------------------
    // build()
    //
    // Constructs all communication plans from the tree topology and
    // ownership. Call after TopDownTreeBuilder::build() and
    // TreePartitioner::partition().
    //
    // Parameters:
    //   cells      - the global cell list from TopDownTreeBuilder::cells()
    //   ownership  - the ownership list from TreePartitioner::ownership()
    //   cell_owner_fn - function to look up a cell's owner by key
    //   replication_depth - depth at or below which cells are shared
    // -----------------------------------------------------------------------
    void build( const std::vector<CellInfo>& cells,
                const std::vector<CellOwnership>& ownership,
                const std::unordered_map<MortonKey, int>& cell_owner_map,
                int replication_depth );

    // Accessors (valid after build())
    const VerticalPlan& m2m_plan() const { return _m2m_plan; }
    const VerticalPlan& l2l_plan() const { return _l2l_plan; }
    const M2LPlan& m2l_plan() const { return _m2l_plan; }
    const P2PPlan& p2p_plan() const { return _p2p_plan; }
    bool valid() const { return _valid; }

    // The M2L interaction list of each target cell this rank computes M2L
    // for (its owned cells, and on rank 0 the shared ones): target key to
    // (source key, source index into the `cells` of the last build()),
    // sorted by source key. Throws std::logic_error when the last build()
    // used M2LListStorage::EmissionsOnly.
    const std::unordered_map<MortonKey, std::vector<std::pair<MortonKey, int>>>&
    m2l_interaction_lists() const
    {
        if ( _built_m2l_list_storage != M2LListStorage::Materialized )
            throw std::logic_error(
                "Canopy::CommunicationPlan::m2l_interaction_lists: the last "
                "build() kept the M2L emissions only" );
        return _m2l_lists;
    }

    // The M2L pairs of the last build() as (target, source) indices into its
    // `cells`, in traversal order: each pair once, on its compute rank only
    // (rank 0 for a shared target), exactly the pairs of
    // m2l_interaction_lists().
    const std::vector<std::pair<int, int>>& m2l_emissions() const
    {
        return _m2l_emits;
    }

    // The P2P neighbour lists of the last build() as a CSR of cell indices
    // (P2PNeighborCSR).
    const P2PNeighborCSR& p2p_neighbor_csr() const { return _p2p_csr; }

    // Live set of the last build(), indexed like its `cells`: 1 for a cell
    // the traversal visits (EmptyLeafPairs). Every entry is 1 under All.
    const std::vector<char>& live_cells() const { return _live; }

    // Leaves outside the live set of the last build().
    int num_pruned_leaves() const { return _num_pruned_leaves; }

    // Leaves of `cells` with global_count > 0 that are outside the live set
    // of the last build(). The plan is valid for those counts only when this
    // is 0. `cells` must be the cell list of that build (same keys and order)
    // with current counts; a list of another size throws std::logic_error.
    // Reads replicated data only, so needs no collective.
    long long occupied_leaves_outside_live( const std::vector<CellInfo>& cells ) const
    {
        if ( cells.size() != _live.size() )
            throw std::logic_error(
                "Canopy::CommunicationPlan::occupied_leaves_outside_live: "
                "cell list has " +
                std::to_string( cells.size() ) + " cells, the live set " +
                std::to_string( _live.size() ) );
        long long n = 0;
        for ( std::size_t i = 0; i < cells.size(); i++ )
            n += cells[i].is_leaf && cells[i].global_count > 0 && !_live[i];
        return n;
    }

    // Invalidate — call when tree changes
    void invalidate() { _valid = false; }

  private:
    MPI_Comm _comm;
    int _rank;
    int _nprocs;
    bool _valid;

    VerticalPlan _m2m_plan;
    VerticalPlan _l2l_plan;
    M2LPlan _m2l_plan;
    P2PPlan _p2p_plan;
    // m2l_interaction_lists(); empty after an EmissionsOnly build.
    std::unordered_map<MortonKey, std::vector<std::pair<MortonKey, int>>>
        _m2l_lists;
    M2LListStorage _m2l_list_storage = M2LListStorage::Materialized;
    M2LListStorage _built_m2l_list_storage = M2LListStorage::Materialized;

    // MAC theta used by the dual-tree traversal. See constructor.
    double _theta;

    // Plummer softening length for the near-field-widening floor in
    // mac_satisfied. 0 disables the floor (pure geometric MAC).
    double _near_softening = 0.0;
    // Multiple of the softening length below which pairs are forced to P2P.
    // factor=4 => far-field relative softening error ~1/(2*factor^2) ~ 3%.
    double _near_softening_k = 4.0;

    // -----------------------------------------------------------------------
    // Cell lookup helpers built during build()
    // -----------------------------------------------------------------------
    const std::unordered_map<MortonKey, int>* _owner_map;
    int _replication_depth;

    EmptyLeafPairs _empty_leaf_pairs = EmptyLeafPairs::All;
    // Live set per cell of the last build() (live_cells()), and its count of
    // pruned leaves. The traversals push no pair naming a cell with 0.
    std::vector<char> _live;
    int _num_pruned_leaves = 0;
    // Indices into the `cells` passed to build(); a key that appears more
    // than once maps to its last occurrence.
    std::unordered_map<MortonKey, int> _key_to_idx;
    std::vector<int> _child_idx;   // 8 per cell, -1 where absent
    std::vector<int> _parent_idx;  // -1 for the root and unreachable cells
    std::vector<int> _cell_owner;  // owner_of() per cell
    std::vector<char> _relevant;   // subtree relevance per cell (nprocs > 1)

    // Emission buffers for the DTT, consumed by the finalizers. Kept as members so their capacity survives across builds.
    std::vector<std::pair<int, int>> _m2l_emits;           // (target, source)
    std::vector<std::pair<MortonKey, int>> _m2l_recv_buf;  // (source, rank)
    std::vector<std::pair<MortonKey, int>> _m2l_send_buf;  // (source, rank)
    std::vector<std::pair<int, int>> _p2p_emits;           // (target, source)
    P2PNeighborCSR _p2p_csr; // p2p_neighbor_csr(), from _p2p_emits
    std::vector<MortonKey> _p2p_ghost_buf;
    std::vector<std::pair<MortonKey, int>> _p2p_send_buf;  // (target, rank)

    // First-emission marks, so each send, receive and ghost enters its buffer
    // once: the traversal repeats the same one many times (one receive per
    // M2L pair that names a remote source). A receive or a ghost is fixed by
    // its cell, since the remote rank is the cell's owner; a send is keyed by
    // (cell, rank), so those marks hold cells x nprocs bytes.
    std::vector<char> _m2l_recv_mark;
    std::vector<char> _m2l_send_mark;
    std::vector<char> _p2p_ghost_mark;
    std::vector<char> _p2p_send_mark;

    // -----------------------------------------------------------------------
    // Internal: look up owner of a cell, defaulting to OWNER_SHARED
    // -----------------------------------------------------------------------
    int owner_of( MortonKey key ) const
    {
        auto it = _owner_map->find( key );
        if ( it != _owner_map->end() )
            return it->second;
        return OWNER_SHARED;
    }

    // -----------------------------------------------------------------------
    // Internal: does this rank own or share a cell?
    // -----------------------------------------------------------------------
    bool rank_processes( MortonKey key ) const
    {
        int o = owner_of( key );
        return ( o == _rank || o == OWNER_SHARED );
    }

    // -----------------------------------------------------------------------
    // mac_satisfied — exafmm-style spherical multipole acceptance criterion.
    //
    // Two cells A, B are accepted as well-separated for M2L iff
    //     R * theta > r_A + r_B
    // where R = ||center_A - center_B||_2 and r = sqrt(3) * half_width is
    // the circumradius of a cube cell. The squared form below avoids the
    // sqrt. The predicate is symmetric in A, B, which is required by the
    // symmetric pair emission in emit_m2l_pair: both ranks (target owner,
    // source owner) must independently reach the same accept/reject
    // conclusion or send/receive sets diverge.
    //
    // Selecting theta is a knob: smaller theta is more conservative (more
    // pairs, M2L converges at lower P); larger theta is less conservative
    // (fewer pairs, requires larger P for the same accuracy). exafmm's
    // default is 0.4; Canopy's default 0.5 is the closest single-knob
    // match to the legacy 4*max(hw) Chebyshev rule for same-depth pairs.
    // -----------------------------------------------------------------------
    bool mac_satisfied( const CellInfo& a, const CellInfo& b ) const
    {
        const double dx = a.center[0] - b.center[0];
        const double dy = a.center[1] - b.center[1];
        const double dz = a.center[2] - b.center[2];
        const double R2 = dx * dx + dy * dy + dz * dz;
        constexpr double SQRT3 = 1.7320508075688772;
        const double r_sum = SQRT3 * ( a.half_width + b.half_width );
        // Octree geometry puts some pairs exactly on the threshold (at
        // theta = 0.5, same-depth cells offset by (2,2,2) cells), where
        // last-bit noise in the cell centers would decide acceptance run to
        // run. Require a relative margin so ties are always rejected; a
        // pair that is not tied clears the threshold by O(1) relative.
        constexpr double MAC_TIE_REL = 1.0e-10;
        if ( !( R2 * _theta * _theta > r_sum * r_sum * ( 1.0 + MAC_TIE_REL ) ) )
            return false;
        // Softening floor: the multipole far-field uses the UNSOFTENED 1/r
        // kernel, so it is only accurate where the Plummer softening is
        // negligible, i.e. R >> eps. Reject (force to softened P2P) any pair
        // closer than K*eps. Without this, a rolled-up cluster whose cells
        // shrink below eps gets a spurious unsoftened far field (the premature
        // full-rollup NaN). No-op when _near_softening == 0.
        if ( _near_softening > 0.0 && _near_softening_k > 0.0 )
        {
            const double floor = _near_softening_k * _near_softening;
            if ( R2 <= floor * floor )
                return false;
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Internal plan builders
    // -----------------------------------------------------------------------
    // Fill _key_to_idx, _child_idx, _parent_idx and _cell_owner.
    void build_index_tables( const std::vector<CellInfo>& cells );

    // Fill _live and _num_pruned_leaves (EmptyLeafPairs).
    void compute_live_set( const std::vector<CellInfo>& cells );

    void build_vertical_plans( const std::vector<CellInfo>& cells );
    void compute_subtree_relevance( const std::vector<CellInfo>& cells );
    void build_all_interaction_lists( const std::vector<CellInfo>& cells );
    void finalize_m2l_plan( const std::vector<CellInfo>& cells );
    void finalize_p2p_plan( const std::vector<CellInfo>& cells );
    void emit_m2l_pair( const std::vector<CellInfo>& cells, int a, int b );
    void emit_p2p_pair( const std::vector<CellInfo>& cells, int a, int b );

    // Sort each per-target M2L source list by source key.
    void sort_interaction_lists();
};

// ============================================================================
// Implementation
// ============================================================================

// --------------------------------------------------------------------------
// compute_live_set
//
// Under NearOccupied a cell is live if it is an occupied leaf, an empty leaf
// touching an occupied leaf (for_each_touching_leaf, marked from both sides
// so each touching pair counts whichever side the walk starts from), or an
// internal cell with a live child. Computed from the replicated cell list
// and global counts, so every rank gets the same set.
// --------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::compute_live_set(
    const std::vector<CellInfo>& cells )
{
    const int n = static_cast<int>( cells.size() );
    _num_pruned_leaves = 0;
    if ( _empty_leaf_pairs == EmptyLeafPairs::All )
    {
        _live.assign( n, 1 );
        return;
    }

    auto lookup = [&]( MortonKey k ) -> const CellInfo*
    {
        auto it = _key_to_idx.find( k );
        return it == _key_to_idx.end() ? nullptr : &cells[it->second];
    };

    _live.assign( n, 0 );
    int max_d = 0;
    for ( int i = 0; i < n; i++ )
    {
        const CellInfo& c = cells[i];
        max_d = std::max( max_d, c.depth );
        if ( c.is_leaf && c.global_count > 0 )
            _live[i] = 1;
    }
    for ( int i = 0; i < n; i++ )
    {
        const CellInfo& x = cells[i];
        if ( !x.is_leaf )
            continue;
        const bool x_occupied = x.global_count > 0;
        for_each_touching_leaf( x, lookup,
                                [&]( const CellInfo& nb )
                                {
                                    const bool nb_occupied = nb.global_count > 0;
                                    if ( x_occupied && !nb_occupied )
                                        _live[&nb - cells.data()] = 1;
                                    else if ( nb_occupied && !x_occupied )
                                        _live[i] = 1;
                                } );
    }

    // Deepest first, so a cell is final before it marks its parent.
    std::vector<std::vector<int>> by_depth( max_d + 1 );
    for ( int i = 0; i < n; i++ )
        if ( cells[i].key != ROOT_KEY )
            by_depth[cells[i].depth].push_back( i );
    for ( int d = max_d; d >= 1; d-- )
        for ( int i : by_depth[d] )
        {
            if ( !_live[i] )
                continue;
            if ( const CellInfo* p = lookup( parent_key( cells[i].key ) ) )
                _live[p - cells.data()] = 1;
        }

    for ( int i = 0; i < n; i++ )
        _num_pruned_leaves += cells[i].is_leaf && !_live[i];
}

// --------------------------------------------------------------------------
// sort_interaction_lists
//
// Each interaction list is sorted before being exposed so that downstream
// CSR construction is deterministic across runs; the DTT visit order would
// otherwise shuffle entries.
// --------------------------------------------------------------------------
namespace impl
{
// Stable LSD radix sort by .first (uint64 MortonKey). Equal keys preserve
// input order. n >= 1; scratch must hold n elements.
//
// Why: std::sort on vector<pair<MortonKey,int>> moves 12/16-byte payloads
// with branchy partition; radix-256 with parallel-array layout is
// sequential-access and branch-free, ~1.5-2x faster on uniform u64 keys
// for the list sizes we see here (~thousands per target).
//
// Determinism: stable LSD over u64 is order-deterministic for any input,
// satisfying the run-to-run reproducibility the previous std::sort was
// there to provide (tiebreak-by-int is dropped — equal source MortonKey
// within a target should not occur from DTT, and even if it did, any
// deterministic order would suffice).
inline void radix_sort_pairs_by_key(
    std::pair<MortonKey, int>* data, int n,
    std::pair<MortonKey, int>* scratch )
{
    constexpr int BITS = 8;
    constexpr int RADIX = 1 << BITS;
    int hist[RADIX];
    auto* src = data;
    auto* dst = scratch;
    for ( int pass = 0; pass < 8; ++pass )
    {
        const int shift = pass * BITS;
        for ( int b = 0; b < RADIX; ++b )
            hist[b] = 0;
        for ( int i = 0; i < n; ++i )
            ++hist[( static_cast<uint64_t>( src[i].first ) >> shift )
                   & 0xFFu];
        int sum = 0;
        for ( int b = 0; b < RADIX; ++b )
        {
            const int c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for ( int i = 0; i < n; ++i )
        {
            const int b = ( static_cast<uint64_t>( src[i].first ) >> shift )
                          & 0xFFu;
            dst[hist[b]++] = src[i];
        }
        std::swap( src, dst );
    }
    // 8 (even) passes => src == data on exit; result already in `data`.
}
} // namespace impl

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::sort_interaction_lists()
{
    // Sort each per-target source list for downstream determinism.
    // The sorts are independent across targets — parallelize over a
    // materialized pointer array so the host execution space (OpenMP if
    // enabled, else Serial) can sort lists concurrently.
    {
        std::vector<std::vector<std::pair<MortonKey, int>>*> list_ptrs;
        list_ptrs.reserve( _m2l_lists.size() );
        for ( auto& kv : _m2l_lists )
            list_ptrs.push_back( &kv.second );
        const int n_lists = static_cast<int>( list_ptrs.size() );
        Kokkos::parallel_for(
            "finalize_m2l_sort_lists",
            Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(
                0, n_lists ),
            [&]( int i )
            {
                auto& list = *list_ptrs[i];
                const int n = static_cast<int>( list.size() );
                // Small lists: introsort wins on tiny n (radix's 8-pass
                // overhead dominates).
                constexpr int RADIX_THRESHOLD = 64;
                if ( n < RADIX_THRESHOLD )
                {
                    std::sort( list.begin(), list.end() );
                }
                else
                {
                    // Per-thread reusable scratch — one alloc per OS
                    // thread amortized over all lists, no per-list malloc.
                    thread_local std::vector<std::pair<MortonKey, int>>
                        scratch;
                    if ( static_cast<int>( scratch.size() ) < n )
                        scratch.resize( n );
                    impl::radix_sort_pairs_by_key(
                        list.data(), n, scratch.data() );
#if defined( CANOPY_ENABLE_DEBUG )
                    for ( int j = 1; j < n; ++j )
                    {
                        if ( static_cast<uint64_t>( list[j - 1].first ) >
                             static_cast<uint64_t>( list[j].first ) )
                        {
                            std::fprintf(
                                stderr,
                                "[CANOPY_DEBUG] finalize_m2l radix sort: "
                                "out of order at idx %d (list size %d)\n",
                                j, n );
                            std::abort();
                        }
                    }
#endif
                }
            } );
    }
}

// --------------------------------------------------------------------------
// Plan construction
//
// Children, parent and owner of every cell are resolved once, by index
// (build_index_tables). A single dual-tree traversal (DTT) then enumerates
// every unordered (T, S) cell pair exactly once and either records an M2L
// pair (mac_satisfied, both directions), records a P2P pair (both leaves,
// near), or splits the larger cell and recurses. This is correct on
// unbalanced adaptive trees, where it produces the X- and W-lists.
//
// Self-pairs on internal cells split into (Tc_i, Tc_j) for i <= j only;
// otherwise (ROOT, ROOT) would emit every descendant pair twice.
//
// Subtree-relevance pruning skips any (T, S) where neither side touches
// this rank's processed cells. A child outside the live set
// (compute_live_set) is never pushed.
//
// M2L pairs are emitted symmetrically so each rank infers its own sends and
// receives locally. Receives and sends are skipped for shared targets: their
// sources are also shared, handled by DownwardSweep's allreduce.
//
// Emissions go to flat buffers; a send, receive or ghost enters its buffer
// only on first emission, through a per-cell mark. The finalizers group the
// pair buffers by target and sort the send/receive/ghost buffers.
// --------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::build_index_tables(
    const std::vector<CellInfo>& cells )
{
    const int n = static_cast<int>( cells.size() );
    _key_to_idx.clear();
    _key_to_idx.reserve( n );
    for ( int i = 0; i < n; i++ )
        _key_to_idx[cells[i].key] = i;

    _child_idx.assign( static_cast<std::size_t>( n ) * 8, -1 );
    _parent_idx.assign( n, -1 );
    _cell_owner.resize( n );
    for ( int i = 0; i < n; i++ )
    {
        const MortonKey k = cells[i].key;
        _cell_owner[i] = owner_of( k );
        // Only the occurrence the key map holds is linked into the tree.
        if ( k <= ROOT_KEY || _key_to_idx.find( k )->second != i )
            continue;
        auto p_it = _key_to_idx.find( parent_key( k ) );
        if ( p_it == _key_to_idx.end() )
            continue;
        _parent_idx[i] = p_it->second;
        _child_idx[static_cast<std::size_t>( p_it->second ) * 8 +
                   static_cast<int>( k & 7 )] = i;
    }
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::
    build_vertical_plans( const std::vector<CellInfo>& cells )
{
    _m2m_plan.sends.clear();
    _m2m_plan.receives.clear();
    _m2m_plan.shared_cells.clear();
    _m2m_plan.max_depth = 0;

    _l2l_plan.sends.clear();
    _l2l_plan.receives.clear();
    _l2l_plan.shared_cells.clear();
    _l2l_plan.max_depth = 0;

    const int n = static_cast<int>( cells.size() );
    for ( int i = 0; i < n; i++ )
    {
        const CellInfo& ci = cells[i];
        if ( ci.depth > _m2m_plan.max_depth )
            _m2m_plan.max_depth = ci.depth;

        if ( ci.depth <= _replication_depth && !ci.is_leaf )
        {
            _m2m_plan.shared_cells.push_back( ci.key );
            _l2l_plan.shared_cells.push_back( ci.key );
        }

        if ( ci.is_leaf )
            continue;

        // A duplicated key resolves its children through the occurrence the
        // key map holds.
        const int pi = _key_to_idx.find( ci.key )->second;
        const int parent_owner = _cell_owner[i];

        for ( int oct = 0; oct < 8; oct++ )
        {
            const int c = _child_idx[static_cast<std::size_t>( pi ) * 8 + oct];
            if ( c < 0 )
                continue;
            const MortonKey ck = child_key( ci.key, oct );
            const int child_owner = _cell_owner[c];

            if ( parent_owner == OWNER_SHARED && child_owner == OWNER_SHARED )
                continue;
            if ( parent_owner == child_owner )
                continue;

            if ( parent_owner != OWNER_SHARED )
            {
                if ( child_owner == _rank || child_owner == OWNER_SHARED )
                    _m2m_plan.sends.push_back( { ck, parent_owner } );

                if ( parent_owner == _rank )
                {
                    int source =
                        ( child_owner == OWNER_SHARED ) ? _rank : child_owner;
                    if ( source != _rank )
                        _m2m_plan.receives.push_back( { ck, source } );
                }
            }

            if ( child_owner != OWNER_SHARED )
            {
                if ( parent_owner == _rank && child_owner != _rank )
                    _l2l_plan.sends.push_back( { ck, child_owner } );

                if ( child_owner == _rank && parent_owner != _rank &&
                     parent_owner != OWNER_SHARED )
                    _l2l_plan.receives.push_back( { ck, parent_owner } );
            }
        }
    }

    _l2l_plan.max_depth = _m2m_plan.max_depth;
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::
    compute_subtree_relevance( const std::vector<CellInfo>& cells )
{
    if ( _nprocs == 1 )
        return;

    const int n = static_cast<int>( cells.size() );
    _relevant.assign( n, 0 );
    int max_d = 0;
    for ( int i = 0; i < n; i++ )
    {
        _relevant[i] = ( _cell_owner[i] == _rank ||
                         _cell_owner[i] == OWNER_SHARED );
        const int d = key_depth( cells[i].key );
        if ( d > max_d )
            max_d = d;
    }

    // Deepest first, so a cell's flag is final before it is OR'd upward.
    // Only parent links exist for occurrences the key map holds.
    std::vector<std::vector<int>> by_depth( max_d + 1 );
    for ( int i = 0; i < n; i++ )
        if ( _parent_idx[i] >= 0 )
            by_depth[key_depth( cells[i].key )].push_back( i );
    for ( int d = max_d; d >= 1; d-- )
        for ( int i : by_depth[d] )
            if ( _relevant[i] )
                _relevant[_parent_idx[i]] = 1;
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::emit_m2l_pair(
    const std::vector<CellInfo>& cells, int a, int b )
{
    auto handle = [&]( int t, int s )
    {
        const int ot = _cell_owner[t];
        const int os = _cell_owner[s];
        const int compute_rank = ( ot == OWNER_SHARED ) ? 0 : ot;
        if ( compute_rank == _rank )
        {
            _m2l_emits.push_back( { t, s } );
            if ( os != OWNER_SHARED && os != _rank && !_m2l_recv_mark[s] )
            {
                _m2l_recv_mark[s] = 1;
                _m2l_recv_buf.push_back( { cells[s].key, os } );
            }
        }
        else if ( os == _rank )
        {
            char& mark = _m2l_send_mark[static_cast<std::size_t>( s ) * _nprocs +
                                        compute_rank];
            if ( !mark )
            {
                mark = 1;
                _m2l_send_buf.push_back( { cells[s].key, compute_rank } );
            }
        }
    };
    handle( a, b );
    handle( b, a );
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::emit_p2p_pair(
    const std::vector<CellInfo>& cells, int a, int b )
{
    const int oa = _cell_owner[a];
    const int ob = _cell_owner[b];

    auto handle = [&]( int t, int s, int os, bool t_owned )
    {
        if ( !t_owned )
            return;
        _p2p_emits.push_back( { t, s } );
        if ( t == s )
            return;
        if ( os != _rank && os != OWNER_SHARED )
        {
            if ( !_p2p_ghost_mark[s] )
            {
                _p2p_ghost_mark[s] = 1;
                _p2p_ghost_buf.push_back( cells[s].key );
            }
            char& mark =
                _p2p_send_mark[static_cast<std::size_t>( t ) * _nprocs + os];
            if ( !mark )
            {
                mark = 1;
                _p2p_send_buf.push_back( { cells[t].key, os } );
            }
        }
    };
    handle( a, b, ob, oa == _rank );
    if ( a != b )
        handle( b, a, oa, ob == _rank );
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::
    build_all_interaction_lists( const std::vector<CellInfo>& cells )
{
    _m2l_lists.clear();
    _p2p_plan.neighbor_lists.clear();
    _m2l_emits.clear();
    _m2l_recv_buf.clear();
    _m2l_send_buf.clear();
    _p2p_emits.clear();
    _p2p_ghost_buf.clear();
    _p2p_send_buf.clear();
    const std::size_t n = cells.size();
    _m2l_recv_mark.assign( n, 0 );
    _m2l_send_mark.assign( n * _nprocs, 0 );
    _p2p_ghost_mark.assign( n, 0 );
    _p2p_send_mark.assign( n * _nprocs, 0 );

    auto root_it = _key_to_idx.find( ROOT_KEY );
    if ( root_it == _key_to_idx.end() )
        return;

    std::vector<std::pair<int, int>> stack;
    stack.reserve( 1024 );
    stack.push_back( { root_it->second, root_it->second } );

    const int* child = _child_idx.data();
    // No pair naming a cell outside the live set is pushed.
    const char* live = _live.data();
    while ( !stack.empty() )
    {
        const auto [t, s] = stack.back();
        stack.pop_back();

        if ( _nprocs > 1 && !_relevant[t] && !_relevant[s] )
            continue;

        const CellInfo& T = cells[t];
        const CellInfo& S = cells[s];

        if ( t == s )
        {
            if ( T.is_leaf )
            {
                emit_p2p_pair( cells, t, t );
                continue;
            }
            const int* ch = child + static_cast<std::size_t>( t ) * 8;
            for ( int i = 0; i < 8; i++ )
            {
                if ( ch[i] < 0 || !live[ch[i]] )
                    continue;
                for ( int j = i; j < 8; j++ )
                {
                    if ( ch[j] < 0 || !live[ch[j]] )
                        continue;
                    stack.push_back( { ch[i], ch[j] } );
                }
            }
            continue;
        }

        if ( mac_satisfied( T, S ) )
        {
            emit_m2l_pair( cells, t, s );
            continue;
        }

        if ( T.is_leaf && S.is_leaf )
        {
            emit_p2p_pair( cells, t, s );
            continue;
        }

        const bool split_t =
            S.is_leaf || ( !T.is_leaf && T.half_width >= S.half_width );
        if ( split_t )
        {
            const int* ch = child + static_cast<std::size_t>( t ) * 8;
            for ( int oct = 0; oct < 8; oct++ )
                if ( ch[oct] >= 0 && live[ch[oct]] )
                    stack.push_back( { ch[oct], s } );
        }
        else
        {
            const int* ch = child + static_cast<std::size_t>( s ) * 8;
            for ( int oct = 0; oct < 8; oct++ )
                if ( ch[oct] >= 0 && live[ch[oct]] )
                    stack.push_back( { t, ch[oct] } );
        }
    }
}

namespace impl
{
// Group (target, payload) pairs by target with a stable counting sort and
// call emit( target, first, last ) once per target that has entries, in
// ascending target order. Stable, so each group keeps emission order.
template <class Emit>
void for_each_target_group( const std::vector<std::pair<int, int>>& pairs,
                            int n_targets, std::vector<int>& offsets,
                            std::vector<int>& payload, Emit&& emit )
{
    offsets.assign( n_targets + 1, 0 );
    for ( const auto& p : pairs )
        ++offsets[p.first + 1];
    for ( int t = 0; t < n_targets; t++ )
        offsets[t + 1] += offsets[t];
    payload.resize( pairs.size() );
    {
        std::vector<int> cursor( offsets.begin(), offsets.end() - 1 );
        for ( const auto& p : pairs )
            payload[cursor[p.first]++] = p.second;
    }
    for ( int t = 0; t < n_targets; t++ )
        if ( offsets[t + 1] > offsets[t] )
            emit( t, payload.data() + offsets[t],
                  payload.data() + offsets[t + 1] );
}

template <class T>
void sort_unique( std::vector<T>& v )
{
    std::sort( v.begin(), v.end() );
    v.erase( std::unique( v.begin(), v.end() ), v.end() );
}
} // namespace impl

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::finalize_m2l_plan(
    const std::vector<CellInfo>& cells )
{
    _m2l_plan.sends.clear();
    _m2l_plan.receives.clear();

    // Under EmissionsOnly the lists stay empty and the two scopes below time
    // nothing.
    const bool materialize =
        _m2l_list_storage == M2LListStorage::Materialized;
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_M2L_GROUP );
        if ( materialize )
        {
            std::vector<int> offsets, payload;
            impl::for_each_target_group(
                _m2l_emits, static_cast<int>( cells.size() ), offsets,
                payload,
                [&]( int t, const int* first, const int* last )
                {
                    auto& list = _m2l_lists[cells[t].key];
                    list.reserve( list.size() + ( last - first ) );
                    for ( const int* s = first; s != last; ++s )
                        list.push_back( { cells[*s].key, *s } );
                } );
        }
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_M2L_SORT );
        if ( materialize )
            sort_interaction_lists();
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_M2L_XFER );
        impl::sort_unique( _m2l_recv_buf );
        impl::sort_unique( _m2l_send_buf );
        _m2l_plan.receives.reserve( _m2l_recv_buf.size() );
        for ( const auto& [key, from_rank] : _m2l_recv_buf )
            _m2l_plan.receives.push_back( { key, from_rank } );
        _m2l_plan.sends.reserve( _m2l_send_buf.size() );
        for ( const auto& [key, to_rank] : _m2l_send_buf )
            _m2l_plan.sends.push_back( { key, to_rank } );
    }
}

template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::finalize_p2p_plan(
    const std::vector<CellInfo>& cells )
{
    _p2p_plan.ghost_leaf_keys.clear();
    _p2p_plan.ghost_leaf_owners.clear();
    _p2p_plan.send_leaves.clear();

    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_P2P_LISTS );
        // The traversal names each key by one cell index, so each group
        // sorted by source key gives its target's list in order.
        impl::for_each_target_group(
            _p2p_emits, static_cast<int>( cells.size() ), _p2p_csr.offsets,
            _p2p_csr.sources,
            [&]( int t, int* first, int* last )
            {
                std::sort( first, last, [&]( int a, int b )
                           { return cells[a].key < cells[b].key; } );
                auto& list = _p2p_plan.neighbor_lists[cells[t].key];
                list.reserve( list.size() + ( last - first ) );
                for ( const int* s = first; s != last; ++s )
                    list.push_back( cells[*s].key );
            } );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_P2P_XFER );
        impl::sort_unique( _p2p_ghost_buf );
        impl::sort_unique( _p2p_send_buf );
        _p2p_plan.ghost_leaf_keys.reserve( _p2p_ghost_buf.size() );
        _p2p_plan.ghost_leaf_owners.reserve( _p2p_ghost_buf.size() );
        for ( MortonKey gk : _p2p_ghost_buf )
        {
            _p2p_plan.ghost_leaf_keys.push_back( gk );
            _p2p_plan.ghost_leaf_owners.push_back( owner_of( gk ) );
        }
        _p2p_plan.send_leaves.reserve( _p2p_send_buf.size() );
        for ( const auto& [k, r] : _p2p_send_buf )
            _p2p_plan.send_leaves.push_back( { k, r } );
    }
}

// --------------------------------------------------------------------------
// build() — main entry point
// --------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace>
void CommunicationPlan<MemorySpace, ExecutionSpace>::build(
    const std::vector<CellInfo>& cells,
    const std::vector<CellOwnership>& ownership,
    const std::unordered_map<MortonKey, int>& cell_owner_map,
    int replication_depth )
{
    _owner_map = &cell_owner_map;
    _replication_depth = replication_depth;
    _built_m2l_list_storage = _m2l_list_storage;

    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_CELL_MAP_FILL );
        build_index_tables( cells );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_LIVE_SET );
        compute_live_set( cells );
    }
    // Vertical plans (M2M / L2L) follow the parent-child topology and are
    // independent of the M2L/P2P pair set.
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_VERTICAL_PLANS );
        build_vertical_plans( cells );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_SUBTREE_RELEVANCE );
        compute_subtree_relevance( cells );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_DTT_TRAVERSAL );
        build_all_interaction_lists( cells );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_FINALIZE_M2L );
        finalize_m2l_plan( cells );
    }
    {
        CANOPY_SCOPED_TIMER_DETAILED(
            Canopy::Profiling::TIMER_COMMPLAN_FINALIZE_P2P );
        finalize_p2p_plan( cells );
    }

    _valid = true;
}

} // namespace Canopy

#endif // CANOPY_COMMUNICATIONPLAN_HPP
