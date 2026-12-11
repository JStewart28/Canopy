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

#ifndef CANOPY_TREE_BUILDER_HPP
#define CANOPY_TREE_BUILDER_HPP

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <Kokkos_UnorderedMap.hpp>

#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Canopy
{

// https://repositorio.unesp.br/server/api/core/bitstreams/0e824479-3128-41f7-8cd2-462e9a242c42/content

// ============================================================================
// Morton key type and helpers
// ============================================================================

// 64-bit Morton key. Convention:
//   root key = 1
//   children of key k = 8*k + 0 .. 8*k + 7
//   parent of key k   = k / 8   (integer division, k > 1)
//   depth of key k    = floor(log8(k))
//
// This supports trees up to depth 20 (8^20 fits in 63 bits with the
// leading-1 convention), which is far more than any practical FMM needs.
using MortonKey = uint64_t;

static constexpr MortonKey ROOT_KEY = 1;
static constexpr int MAX_CHILDREN = 8;

KOKKOS_INLINE_FUNCTION
MortonKey parent_key( MortonKey k )
{
    return k >> 3; // equivalent to k / 8
}

KOKKOS_INLINE_FUNCTION
MortonKey child_key( MortonKey k, int octant )
{
    return ( k << 3 ) | static_cast<MortonKey>( octant );
}

KOKKOS_INLINE_FUNCTION
int key_depth( MortonKey k )
{
    int d = 0;
    while ( k > 1 )
    {
        k >>= 3;
        ++d;
    }
    return d;
}

KOKKOS_INLINE_FUNCTION
int key_octant( MortonKey k )
{
    return static_cast<int>( k & 7 ); // last 3 bits
}

// Lattice coordinates of a cell at its own depth, in [0, 2^depth) per axis.
// Octant bit 0 is x, bit 1 is y, bit 2 is z (TreeBuilder::which_octant).
inline void key_to_lattice( MortonKey k, int depth, uint64_t ijk[3] )
{
    ijk[0] = ijk[1] = ijk[2] = 0;
    for ( int l = depth - 1; l >= 0; --l )
    {
        const int oct = static_cast<int>( ( k >> ( 3 * l ) ) & 7 );
        for ( int a = 0; a < 3; ++a )
            ijk[a] = ( ijk[a] << 1 ) | static_cast<uint64_t>( ( oct >> a ) & 1 );
    }
}

inline MortonKey lattice_to_key( const uint64_t ijk[3], int depth )
{
    MortonKey k = ROOT_KEY;
    for ( int l = depth - 1; l >= 0; --l )
    {
        int oct = 0;
        for ( int a = 0; a < 3; ++a )
            oct |= static_cast<int>( ( ijk[a] >> l ) & 1 ) << a;
        k = child_key( k, oct );
    }
    return k;
}

// The off value of the tree-balance knob (FmmConfig::tree_balance_max_level_delta):
// no two depths differ by this much, so build() never balances.
static constexpr int TREE_BALANCE_OFF = std::numeric_limits<int>::max();

// ============================================================================
// Cell data (global tree topology)
// ============================================================================
struct CellInfo
{
    MortonKey key;
    int depth;
    double center[3];
    double half_width; // half the side length of this cell's cube
    int global_count; // total particles across all ranks that live in this cell
    bool is_leaf;
};

namespace detail
{
// Process-wide source of CellOccupancy generations; never returns 0.
inline std::uint64_t next_cell_occupancy_generation()
{
    static std::atomic<std::uint64_t> counter{ 0 };
    return ++counter;
}
} // namespace detail

// Which cells hold particles (global_count > 0). occupied(i) is 1 or 0, in
// MemorySpace, one entry per cell. generation is 0 before the first update()
// and otherwise unique per content across all instances (process-wide
// counter), so a consumer holding a generation knows the content is
// unchanged while the generation is.
template <class MemorySpace>
struct CellOccupancy
{
    Kokkos::View<const int*, MemorySpace> occupied;
    int num_empty = 0;
    std::uint64_t generation = 0;

    // Recompute from cells; uploads and takes a new generation only when the
    // occupancy differs from the stored one. Returns whether it did.
    bool update( const std::vector<CellInfo>& cells )
    {
        const std::size_t n = cells.size();
        if ( generation != 0 && _host.size() == n )
        {
            bool same = true;
            for ( std::size_t i = 0; i < n && same; ++i )
                same = _host[i] == ( cells[i].global_count > 0 ? 1 : 0 );
            if ( same )
                return false;
        }

        std::vector<int> occ_int( n );
        num_empty = 0;
        for ( std::size_t i = 0; i < n; ++i )
        {
            occ_int[i] = cells[i].global_count > 0 ? 1 : 0;
            num_empty += occ_int[i] ? 0 : 1;
        }
        _host.assign( occ_int.begin(), occ_int.end() );
        if ( _device.extent( 0 ) != n )
            _device = Kokkos::View<int*, MemorySpace>(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "cell_occupied" ),
                n );
        else
            // In-place overwrite: a kernel launched earlier may still read
            // _device, so wait for all of them first.
            Kokkos::fence( "CellOccupancy::update" );
        Kokkos::View<const int*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            h_occ( occ_int.data(), n );
        Kokkos::deep_copy( _device, h_occ );
        occupied = _device;
        generation = detail::next_cell_occupancy_generation();
        return true;
    }

  private:
    std::vector<char> _host;
    Kokkos::View<int*, MemorySpace> _device;
};

// Calls f( neighbour ) for every leaf at the same or a shallower depth than
// `leaf` that touches it by a face, an edge or a corner (closed cubes), on
// the integer lattice of key_to_lattice. `lookup( key )` returns the cell
// with that key, or nullptr. A neighbour reached through more than one of
// the 26 offsets is passed once per offset, so f must be idempotent.
// Touching leaves deeper than `leaf` are found from their side.
template <class Lookup, class F>
void for_each_touching_leaf( const CellInfo& leaf, Lookup&& lookup, F&& f )
{
    uint64_t a[3];
    key_to_lattice( leaf.key, leaf.depth, a );
    const int64_t side = int64_t( 1 ) << leaf.depth;
    for ( int dx = -1; dx <= 1; ++dx )
        for ( int dy = -1; dy <= 1; ++dy )
            for ( int dz = -1; dz <= 1; ++dz )
            {
                if ( dx == 0 && dy == 0 && dz == 0 )
                    continue;
                const int64_t n[3] = { int64_t( a[0] ) + dx,
                                       int64_t( a[1] ) + dy,
                                       int64_t( a[2] ) + dz };
                if ( n[0] < 0 || n[1] < 0 || n[2] < 0 || n[0] >= side ||
                     n[1] >= side || n[2] >= side )
                    continue;
                // The first existing cell up the touching cell's ancestry: a
                // leaf is the neighbour; an internal cell means deeper
                // neighbours (found from their side) or empty space.
                for ( int d = leaf.depth; d >= 0; --d )
                {
                    const int s = leaf.depth - d;
                    const uint64_t up[3] = { uint64_t( n[0] ) >> s,
                                             uint64_t( n[1] ) >> s,
                                             uint64_t( n[2] ) >> s };
                    const CellInfo* nb = lookup( lattice_to_key( up, d ) );
                    if ( !nb )
                        continue;
                    if ( nb->is_leaf )
                        f( *nb );
                    break;
                }
            }
}

// ============================================================================
// RebinResult — returned by TreeBuilder::rebin(); both values are global
// ============================================================================
struct RebinResult
{
    long long strays;   // particles outside the root cube or in a missing child
    int max_leaf_count; // largest leaf global_count after the re-bin
};

// ============================================================================
// Axis-aligned bounding box
// ============================================================================
struct BoundingBox
{
    double min[3];
    double max[3];
};

// ============================================================================
// TreeBalanceStats — what the balancing pass at the end of build() did
// ============================================================================
struct TreeBalanceStats
{
    long long cells_before = 0; // cell count before the pass
    long long cells_added = 0;  // cells the pass created
    int passes = 0;             // passes that refined at least one leaf
    long long stuck = 0;        // leaves left unbalanced at the depth limit
};

// ============================================================================
// UpdateResult — returned by update() to report what happened
// ============================================================================
struct UpdateResult
{
    int particles_migrated; // particles that moved to a different leaf
    int cells_refined;      // leaf cells that were split
    int cells_coarsened;    // groups of siblings collapsed to parent
    bool full_rebuild_done; // true if the bounding box changed and a
                            // full rebuild was triggered instead
};

template <class MemorySpace, class ExecutionSpace>
class TreeBuilder
{
  public:
    using memory_space = MemorySpace;
    using execution_space = ExecutionSpace;

    // Host mirror types for tree data
    using host_execution_space = Kokkos::DefaultHostExecutionSpace;
    using host_memory_space = typename host_execution_space::memory_space;

    // The particle-to-leaf mapping lives on device for fast particle kernels
    using key_view_type = Kokkos::View<MortonKey*, memory_space>;
    using key_host_view_type = Kokkos::View<MortonKey*, host_memory_space>;

  private:
    // MPI
    MPI_Comm _comm;
    int _rank;
    int _comm_size;

    //! Max number of particles per cell
    int _ncrit;
    //! Maximum tree depth
    int _max_depth;
    //! Per-face bounding-box padding factors, ordered
    //! {xmin, xmax, ymin, ymax, zmin, zmax}. Each is a fraction of the
    //! axis width applied to that face of the root box in build().
    std::array<double, 6> _bb_tf;
    //! Tolerance factor on gncrit
    double _ncrit_tf;

    // Tree state
    bool _tree_valid;

    //! Global tree topology (identical on every rank)
    std::vector<CellInfo> _cells;

    // Fast lookup: MortonKey -> index into _cells
    std::unordered_map<MortonKey, int> _cell_lookup;

    //! Particle -> leaf key mapping (device view)
    key_view_type _particle_keys;

    //! Global bounding box, after the _bb_tf expansion. Not cubic, and not
    //! the root cell: see _root_half_width.
    BoundingBox _root_box;

    //! Round the root half-width up to a power of two in build(); see
    //! quantized_half_width(). FmmConfig::quantize_root_half_width.
    bool _quantize_root_hw;

    //! Half-width of the root cell, domain units: the value build() stamped
    //! on it, and the one source every reader of the root width uses. The
    //! largest half extent of _root_box, rounded up to a power of two when
    //! _quantize_root_hw is set. Quantized, the root cell is deliberately up
    //! to 2x wider than _root_box (same centre), which can cost one extra,
    //! possibly empty, level at the top of the tree (tree-opt.md R5).
    double _root_half_width = 0.0;

    //! Balance: largest level difference, in levels (>= 1), allowed between
    //! touching leaves after build(); TREE_BALANCE_OFF disables the pass.
    //! FmmConfig::tree_balance_max_level_delta.
    int _balance_max_level_delta;
    //! Refining passes the balance may take before it throws, >= 0.
    int _balance_max_passes;
    //! Deepest depth the balance may refine into, in [0, _max_depth].
    int _balance_depth_limit;
    TreeBalanceStats _balance_stats;

    //! Emit all eight children of every split cell in build(), an empty one
    //! as a leaf with global_count 0. FmmConfig::complete_octants.
    bool _complete_octants;

    //! Device mirrors of _cells for rebin(), indexed like _cells and rebuilt
    //! at the end of build(). _d_cell_children(c, oct) is the index of the
    //! child in octant oct, or -1 where that child does not exist.
    Kokkos::View<double* [3], memory_space> _d_cell_center;
    Kokkos::View<double*, memory_space> _d_cell_half_width;
    Kokkos::View<int*, memory_space> _d_cell_is_leaf;
    Kokkos::View<int* [8], memory_space> _d_cell_children;
    //! Per-cell local particle counts, rebin()'s scratch.
    Kokkos::View<int*, memory_space> _d_cell_count;
    //! The mirrors match _cells: set by build(), cleared by update().
    bool _rebin_mirrors_valid = false;

    // Rebuild the rebin() mirrors from _cells and _cell_lookup.
    void build_rebin_mirrors();

  public:
    // Constructor. tree_balance_max_level_delta: see
    // FmmConfig::tree_balance_max_level_delta; below 1 throws.
    // complete_octants: see FmmConfig::complete_octants.
    TreeBuilder( MPI_Comm comm, const int ncrit, const int max_depth,
                 const std::array<double, 6> bb_tolerance_factor,
                 const double ncrit_tolerance_factor = 0.1,
                 const bool quantize_root_half_width = false,
                 const int tree_balance_max_level_delta = TREE_BALANCE_OFF,
                 const bool complete_octants = false )
        : _ncrit( ncrit )
        , _max_depth( max_depth )
        , _comm( comm )
        , _bb_tf( bb_tolerance_factor )
        , _ncrit_tf( ncrit_tolerance_factor )
        , _quantize_root_hw( quantize_root_half_width )
        , _balance_max_level_delta( tree_balance_max_level_delta )
        , _balance_max_passes( 8 * ( max_depth + 1 ) )
        , _balance_depth_limit( max_depth )
        , _complete_octants( complete_octants )
    {
        MPI_Comm_rank( _comm, &_rank );
        MPI_Comm_size( _comm, &_comm_size );

        // Check that max depth is not greater than Morton key storage size
        if ( _max_depth > 19 )
        {
            throw std::runtime_error(
                "Canopy::TreeBuilder only supports depths up to 20!" );
        }

        // 0 would mean every leaf at one depth: abandoning adaptivity, and
        // far more likely a typo than a request.
        if ( _balance_max_level_delta < 1 )
            throw std::runtime_error(
                "Canopy::TreeBuilder: tree_balance_max_level_delta must be "
                ">= 1 (1 is the 2:1 balance; TREE_BALANCE_OFF disables it), "
                "got " +
                std::to_string( _balance_max_level_delta ) );
    }

    // -----------------------------------------------------------------------
    // Getters
    // -----------------------------------------------------------------------
    const std::vector<CellInfo>& cells() const { return _cells; }
    const key_view_type& particle_keys() const { return _particle_keys; }
    const BoundingBox& root_box() const { return _root_box; }
    // Half-width of the root cell as built, domain units. Read this, never a
    // re-derivation from root_box(), which differs once quantized.
    double root_half_width() const { return _root_half_width; }
    bool tree_valid() const { return _tree_valid; }
    int balance_max_level_delta() const { return _balance_max_level_delta; }
    bool complete_octants() const { return _complete_octants; }
    // What the balancing pass of the most recent build() did.
    const TreeBalanceStats& balance_stats() const { return _balance_stats; }

    // Test hooks for the balancing pass. The pass bound is in refining passes
    // (default 8 * (max_depth + 1)); exceeding it throws. The depth limit is
    // the deepest depth the pass refines into (default max_depth); a leaf
    // that must be refined but sits at it is reported, not refined. Through
    // build() alone a leaf at max_depth is never the shallower side of a
    // pair, so a lower limit is the only way to exercise that report.
    void set_balance_max_passes( int passes )
    {
        if ( passes < 0 )
            throw std::runtime_error(
                "Canopy::TreeBuilder::set_balance_max_passes: must be >= 0" );
        _balance_max_passes = passes;
    }
    void set_balance_depth_limit( int depth )
    {
        if ( depth < 0 || depth > _max_depth )
            throw std::runtime_error(
                "Canopy::TreeBuilder::set_balance_depth_limit: must be in "
                "[0, max_depth]" );
        _balance_depth_limit = depth;
    }

    // The smallest power of two >= hw, domain units; hw itself when it is
    // already a power of two, or is not positive and finite. Exact: frexp
    // gives hw = m 2^e with m in [0.5, 1), and m == 0.5 only for a power of
    // two. Up, never down: a smaller root cell would not hold the particles.
    static double quantized_half_width( const double hw )
    {
        if ( !( hw > 0.0 ) || !std::isfinite( hw ) )
            return hw;
        int e = 0;
        const double m = std::frexp( hw, &e );
        return m == 0.5 ? hw : std::ldexp( 1.0, e );
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    // Determine which octant of a cell a point falls in based on point
    // position relative to cell center.
    KOKKOS_INLINE_FUNCTION
    static int which_octant( double px, double py, double pz, double cx,
                             double cy, double cz );

    // Compute child cell center given parent center, half_width, and octant
    KOKKOS_INLINE_FUNCTION
    static void child_center( double parent_cx, double parent_cy,
                              double parent_cz, double parent_hw, int octant,
                              double& cx, double& cy, double& cz );

    // Compute global bounding box from distributed particles
    template <class PositionType>
    BoundingBox compute_global_bounding_box( PositionType positions,
                                             int num_local_particles );

    // Rebuild cell_lookup map of cell morton key to index into cells vector.
    void rebuild_cell_lookup();

    // Walk each particle from the root of the tree down to its correct leaf.
    // This runs on host because the tree structure is in _cells and
    // _cell_lookup which are on the host. The resulting leaf keys are then
    // copied back to the device view.
    template <class PositionType>
    void reassign_all_particle_keys( PositionType positions,
                                     int num_local_particles );

    // Merge 8 sibling leaves back into their parent only if the parent will
    // have at least than ncrit*(1 - nc_tf) particles after merge.
    // Return true if coarsened.
    bool try_coarsen( MortonKey parent_key_val );

    // Split a leaf cell into an internal cell + 8 children
    void refine_leaf( MortonKey leaf_key );

    // The balancing pass at the end of build(): refine every leaf more than
    // _balance_max_level_delta levels shallower than a leaf it touches (face,
    // edge or corner), all such leaves at once per pass, to a fixed point.
    // Requires _cell_lookup current; leaves _cells in ascending key order,
    // which is build()'s own order.
    template <class PositionType>
    void balance( PositionType positions, int num_local_particles );

    // Split each leaf in `leaves`, counted over all ranks as build() counts
    // them, and move its particles' keys to its children. Emits the occupied
    // children only, or with complete_octants all eight, an empty one as a
    // leaf with global_count 0.
    template <class PositionType>
    void refine_leaves_occupied( const std::vector<MortonKey>& leaves,
                                 PositionType positions,
                                 int num_local_particles );

    // -----------------------------------------------------------------------
    // Main functions
    // -----------------------------------------------------------------------

    // build()
    //
    // Main entry point. Takes particle positions (a Cabana slice) and the
    // number of local particles. Returns after all ranks agree on the tree
    // topology and each rank's particles are tagged with their leaf cell key.
    //
    // After calling build():
    //   - cells()           returns the global tree (vector of CellInfo)
    //   - particle_keys()   returns a device view mapping particle index
    //                       to the Morton key of its enclosing leaf cell
    //   - root_box()        returns the global bounding box
    //   - root_half_width() returns the root cell's half-width
    //   - balance_stats()   reports the balancing pass, which runs last
    //                       unless tree_balance_max_level_delta is off
    //
    // With complete_octants, every internal cell has all eight children; an
    // empty child is a leaf with global_count 0 and is never split by the
    // build. The balancing pass keeps complete octants: a leaf it refines
    // gets all eight children.
    template <class PositionType>
    void build( PositionType positions, int num_local_particles );

    // Check if particles have left the root bounding box
    template <class PositionType>
    bool needs_rebuild( PositionType positions, int num_local_particles ) const;

    // rebin() — bin the particles into the tree of the last build(), on the
    // execution space, without changing the cell list. Each particle descends
    // from the root by which_octant, as in build(). A particle outside the
    // closed root cube, or one that reaches a missing child, is a stray: its
    // key is ROOT_KEY and it counts in no cell. Every cell's global_count is
    // set to its particle total over all ranks. Collective; both results are
    // global. Throws std::logic_error if no build() has run, or if update()
    // has run since the last build().
    template <class PositionType>
    RebinResult rebin( PositionType positions, int num_local_particles );

    // update() — incremental tree adaptation. Does NOT balance: a tree that
    // build() balanced can leave balance here. Solver changes the tree only
    // through build().
    template <class PositionType>
    UpdateResult update( PositionType positions, int num_local_particles );

    // Permute _particle_keys by an externally-supplied permutation:
    //   new_keys(i) = old_keys(perm(i)).
    // Used by TreePartitioner::sort_particles_by_leaf to keep particle_keys
    // consistent with the AoSoA reorder without re-running a full build()
    // (the tree topology is unchanged across the sort).
    void apply_particle_permutation(
        Kokkos::View<int*, memory_space> perm );
};

// ============================================================================
// Implementation
// ============================================================================

template <class MemorySpace, class ExecutionSpace>
KOKKOS_INLINE_FUNCTION int
TreeBuilder<MemorySpace, ExecutionSpace>::which_octant( double px, double py,
                                                        double pz, double cx,
                                                        double cy, double cz )
{
    int octant = 0;
    if ( px >= cx )
        octant |= 1;
    if ( py >= cy )
        octant |= 2;
    if ( pz >= cz )
        octant |= 4;
    return octant;
}

template <class MemorySpace, class ExecutionSpace>
KOKKOS_INLINE_FUNCTION void
TreeBuilder<MemorySpace, ExecutionSpace>::child_center(
    double parent_cx, double parent_cy, double parent_cz, double parent_hw,
    int octant, double& cx, double& cy, double& cz )
{
    double quarter = parent_hw * 0.5;
    cx = parent_cx + ( ( octant & 1 ) ? quarter : -quarter );
    cy = parent_cy + ( ( octant & 2 ) ? quarter : -quarter );
    cz = parent_cz + ( ( octant & 4 ) ? quarter : -quarter );
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
BoundingBox
TreeBuilder<MemorySpace, ExecutionSpace>::compute_global_bounding_box(
    PositionType positions, int num_local_particles )
{
    Kokkos::Array<double, 3> local_min, local_max;
    double inf = std::numeric_limits<double>::max();

    Kokkos::parallel_reduce(
        "ComputeLocalBBox",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i, double& lmin_x, double& lmin_y, double& lmin_z,
                       double& lmax_x, double& lmax_y, double& lmax_z ) {
            double px = positions( i, 0 );
            double py = positions( i, 1 );
            double pz = positions( i, 2 );
            if ( px < lmin_x )
                lmin_x = px;
            if ( py < lmin_y )
                lmin_y = py;
            if ( pz < lmin_z )
                lmin_z = pz;
            if ( px > lmax_x )
                lmax_x = px;
            if ( py > lmax_y )
                lmax_y = py;
            if ( pz > lmax_z )
                lmax_z = pz;
        },
        Kokkos::Min<double>( local_min[0] ),
        Kokkos::Min<double>( local_min[1] ),
        Kokkos::Min<double>( local_min[2] ),
        Kokkos::Max<double>( local_max[0] ),
        Kokkos::Max<double>( local_max[1] ),
        Kokkos::Max<double>( local_max[2] ) );

    // Copy Kokkos arrays into c-style arrays
    double lmin[3], lmax[3];
    for ( int i = 0; i < 3; i++ )
    {
        lmin[i] = local_min[i];
        lmax[i] = local_max[i];
    }

    BoundingBox box;
    MPI_Allreduce( lmin, box.min, 3, MPI_DOUBLE, MPI_MIN, _comm );
    MPI_Allreduce( lmax, box.max, 3, MPI_DOUBLE, MPI_MAX, _comm );

    // Guard against non-finite particle coordinates (e.g. a divergent
    // gravitational acceleration producing Inf/NaN positions). A non-finite
    // bounding box silently degenerates the Morton-key / cell geometry and
    // surfaces later as an opaque out-of-bounds GPU memory fault, so fail
    // loudly here with an actionable message instead.
    for ( int d = 0; d < 3; ++d )
    {
        if ( !std::isfinite( box.min[d] ) || !std::isfinite( box.max[d] ) )
        {
            std::fprintf(
                stderr,
                "[Canopy] FATAL: non-finite bounding box on axis %d "
                "(min=%g, max=%g). A particle coordinate is Inf/NaN — "
                "check force softening and timestep.\n",
                d, box.min[d], box.max[d] );
            std::fflush( stderr );
            MPI_Abort( _comm, 1 );
        }
    }

    double pad = 1.0e-10;
    for ( int d = 0; d < 3; ++d )
    {
        double width = box.max[d] - box.min[d];
        if ( width < pad )
            width = pad;
        box.min[d] -= pad * width;
        box.max[d] += pad * width;
    }

    return box;
}

template <class MemorySpace, class ExecutionSpace>
void TreeBuilder<MemorySpace, ExecutionSpace>::rebuild_cell_lookup()
{
    _cell_lookup.clear();
    _cell_lookup.reserve( _cells.size() );
    for ( int i = 0; i < static_cast<int>( _cells.size() ); ++i )
        _cell_lookup[_cells[i].key] = i;
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
void TreeBuilder<MemorySpace, ExecutionSpace>::reassign_all_particle_keys(
    PositionType positions, int num_local_particles )
{
    // Workaround to copy a device-side slice into a host-side view
    using value_type = typename decltype( positions )::value_type;
    Kokkos::View<value_type* [3], memory_space> d_pos( "d_pos",
                                                       num_local_particles );
    Kokkos::parallel_for(
        "SliceToView",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i ) {
            d_pos( i, 0 ) = positions( i, 0 );
            d_pos( i, 1 ) = positions( i, 1 );
            d_pos( i, 2 ) = positions( i, 2 );
        } );
    Kokkos::fence();
    auto h_positions =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_pos );

    // Allocate host keys
    key_host_view_type h_keys( "h_particle_keys", num_local_particles );

    // Find the root cell info
    auto root_it = _cell_lookup.find( ROOT_KEY );
    if ( root_it == _cell_lookup.end() )
    {
        // Tree has no root — shouldn't happen after build()
        Kokkos::deep_copy( _particle_keys, ROOT_KEY );
        return;
    }

    for ( int i = 0; i < num_local_particles; ++i )
    {
        double px = h_positions( i, 0 );
        double py = h_positions( i, 1 );
        double pz = h_positions( i, 2 );

        // Walk down from root
        MortonKey current = ROOT_KEY;
        while ( true )
        {
            auto it = _cell_lookup.find( current );
            if ( it == _cell_lookup.end() )
            {
                // Cell doesn't exist in the tree — walk back to parent.
                // This shouldn't happen after the fix below, but is a
                // safety fallback.
                current = parent_key( current );
                break;
            }

            const CellInfo& ci = _cells[it->second];
            if ( ci.is_leaf )
                break; // found the leaf

            // Determine which child octant this particle falls into
            int oct = which_octant( px, py, pz, ci.center[0], ci.center[1],
                                    ci.center[2] );
            MortonKey child = child_key( current, oct );

            // Check if this child exists
            auto child_it = _cell_lookup.find( child );
            if ( child_it == _cell_lookup.end() )
            {
                // Child was pruned (empty at build time) but a particle
                // has now moved into this octant. Create a new leaf cell
                // for it so the particle has a proper leaf assignment.
                CellInfo new_leaf;
                new_leaf.key = child;
                new_leaf.depth = ci.depth + 1;
                child_center( ci.center[0], ci.center[1], ci.center[2],
                              ci.half_width, oct, new_leaf.center[0],
                              new_leaf.center[1], new_leaf.center[2] );
                new_leaf.half_width = ci.half_width * 0.5;
                new_leaf.global_count = 0; // will be filled by recount
                new_leaf.is_leaf = true;

                _cell_lookup[child] = static_cast<int>( _cells.size() );
                _cells.push_back( new_leaf );

                current = child;
                break; // new leaf — particle goes here
            }

            current = child;
        }

        h_keys( i ) = current;
    }

    // Copy back to device
    if ( static_cast<int>( _particle_keys.extent( 0 ) ) != num_local_particles )
    {
        _particle_keys = key_view_type( "particle_keys", num_local_particles );
    }
    Kokkos::deep_copy( _particle_keys, h_keys );
}

template <class MemorySpace, class ExecutionSpace>
bool TreeBuilder<MemorySpace, ExecutionSpace>::try_coarsen(
    MortonKey parent_key_val )
{
    // Can't coarsen root cell
    if ( parent_key_val < ROOT_KEY )
        return false;

    // Cell not in _cells
    auto parent_it = _cell_lookup.find( parent_key_val );
    if ( parent_it == _cell_lookup.end() )
        return false;

    CellInfo& parent_ci = _cells[parent_it->second];

    // Parent must currently be a non-leaf cell
    if ( parent_ci.is_leaf )
        return false;

    // All 8 children must exist and be leaves
    int total_count = 0;
    std::vector<MortonKey> child_keys_to_remove;

    for ( int oct = 0; oct < 8; oct++ )
    {
        MortonKey ck = child_key( parent_key_val, oct );
        auto child_it = _cell_lookup.find( ck );
        if ( child_it == _cell_lookup.end() )
        {
            // Child doesn't exist (was pruned). It had 0
            // particles. We can still coarsen if we want.
            continue;
        }

        const CellInfo& child_ci = _cells[child_it->second];
        if ( !child_ci.is_leaf )
            return false; // can't coarsen if any child is internal

        total_count += child_ci.global_count;
        child_keys_to_remove.push_back( ck );
    }

    // Only coarsen if the combined count falls below the lower
    // hysteresis threshold. This prevents thrashing: a cell that was
    // just split won't immediately re-merge if a few particles leave.
    int coarsen_threshold = static_cast<int>( _ncrit * ( 1.0 - _ncrit_tf ) );
    if ( total_count > coarsen_threshold )
        return false;

    // Remove children from lookup (mark for lazy cleanup)
    // Don't actually erase from _cells to avoid invalidating indices.
    // Instead mark them with key=0 and rebuild the lookup later.
    for ( auto ck : child_keys_to_remove )
    {
        auto child_it = _cell_lookup.find( ck );
        if ( child_it != _cell_lookup.end() )
        {
            _cells[child_it->second].key = 0;
            _cell_lookup.erase( child_it );
        }
    }

    // Convert parent back to leaf
    parent_ci.is_leaf = true;
    parent_ci.global_count = total_count;

    return true;
}

template <class MemorySpace, class ExecutionSpace>
void TreeBuilder<MemorySpace, ExecutionSpace>::refine_leaf( MortonKey leaf_key )
{
    auto it = _cell_lookup.find( leaf_key );
    if ( it == _cell_lookup.end() )
        return;

    int idx = it->second;
    CellInfo& ci = _cells[idx];

    if ( !ci.is_leaf )
        return; // already internal

    if ( ci.depth >= _max_depth )
        return; // can't refine further

    // Convert to internal cell
    ci.is_leaf = false;

    // Create 8 children
    double parent_cx = ci.center[0];
    double parent_cy = ci.center[1];
    double parent_cz = ci.center[2];
    double parent_hw = ci.half_width;
    double ch_hw = parent_hw * 0.5;

    for ( int oct = 0; oct < 8; oct++ )
    {
        CellInfo child_ci;
        child_ci.key = child_key( leaf_key, oct );
        child_ci.depth = ci.depth + 1;
        child_center( parent_cx, parent_cy, parent_cz, parent_hw, oct,
                      child_ci.center[0], child_ci.center[1],
                      child_ci.center[2] );
        child_ci.half_width = ch_hw;
        child_ci.global_count = 0; // will be filled by recount
        child_ci.is_leaf = true;

        _cell_lookup[child_ci.key] = static_cast<int>( _cells.size() );
        _cells.push_back( child_ci );
    }
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
void TreeBuilder<MemorySpace, ExecutionSpace>::build( PositionType positions,
                                                      int num_local_particles )
{
    // Compute global bounding box
    _root_box = compute_global_bounding_box( positions, num_local_particles );

    // Expand the root box by per-face tolerance factors so particles have
    // room to move before leaving the domain. _bb_tf is ordered
    // {xmin, xmax, ymin, ymax, zmin, zmax}.
    for ( int d = 0; d < 3; ++d )
    {
        double width = _root_box.max[d] - _root_box.min[d];
        double tmin = _bb_tf[2 * d + 0];
        double tmax = _bb_tf[2 * d + 1];
        if ( tmin > 0.0 )
            _root_box.min[d] -= tmin * width;
        if ( tmax > 0.0 )
            _root_box.max[d] += tmax * width;
    }

    // Coordinates of root box center
    double root_cx = 0.5 * ( _root_box.min[0] + _root_box.max[0] );
    double root_cy = 0.5 * ( _root_box.min[1] + _root_box.max[1] );
    double root_cz = 0.5 * ( _root_box.min[2] + _root_box.max[2] );

    // Use the max dimension to compute the half-width of the root box
    double root_hw = 0.0;
    for ( int d = 0; d < 3; ++d )
    {
        double hw = 0.5 * ( _root_box.max[d] - _root_box.min[d] );
        if ( hw > root_hw )
            root_hw = hw;
    }
    if ( _quantize_root_hw )
        root_hw = quantized_half_width( root_hw );
    _root_half_width = root_hw;

    // Initialize particle-to-cell mapping on device
    _particle_keys = key_view_type( "particle_keys", num_local_particles );
    // All particles initially live in root box
    Kokkos::deep_copy( _particle_keys, ROOT_KEY );

    // Clear existing topology
    _cells.clear();

    struct Cell
    {
        MortonKey key;
        double center[3];
        double half_width;
    };

    std::vector<Cell> cells_to_refine;
    cells_to_refine.push_back(
        { ROOT_KEY, { root_cx, root_cy, root_cz }, root_hw } );

    // Leaves at _max_depth holding more than _ncrit particles: made leaves
    // by the depth limit, not by ncrit.
    long long n_depth_limited = 0;

    // Iteratively refine the root box until all cells have less than ncrit
    // particles
    for ( int depth = 0; depth <= _max_depth; depth++ )
    {
        if ( cells_to_refine.empty() )
            break;

        int num_candidates = static_cast<int>( cells_to_refine.size() );

        // Move candidate cells into views
        Kokkos::View<MortonKey*, memory_space> cand_keys( "cand_keys",
                                                          num_candidates );
        Kokkos::View<double* [3], memory_space> cand_centers( "cand_centers",
                                                              num_candidates );
        Kokkos::View<double*, memory_space> cand_hw( "cand_hw",
                                                     num_candidates );

        auto h_cand_keys = Kokkos::create_mirror_view( cand_keys );
        auto h_cand_centers = Kokkos::create_mirror_view( cand_centers );
        auto h_cand_hw = Kokkos::create_mirror_view( cand_hw );

        for ( int c = 0; c < num_candidates; ++c )
        {
            h_cand_keys( c ) = cells_to_refine[c].key;
            for ( int d = 0; d < 3; ++d )
                h_cand_centers( c, d ) = cells_to_refine[c].center[d];
            h_cand_hw( c ) = cells_to_refine[c].half_width;
        }

        Kokkos::deep_copy( cand_keys, h_cand_keys );
        Kokkos::deep_copy( cand_centers, h_cand_centers );
        Kokkos::deep_copy( cand_hw, h_cand_hw );

        Kokkos::View<int*, memory_space> local_counts( "local_counts",
                                                       num_candidates );
        Kokkos::View<int* [8], memory_space> local_octant_counts(
            "local_octant_counts", num_candidates );

        Kokkos::UnorderedMap<MortonKey, int, memory_space> key_to_cand_idx(
            num_candidates * 2 );

        Kokkos::parallel_for(
            "PopulateKeyMap",
            Kokkos::RangePolicy<execution_space>( 0, num_candidates ),
            KOKKOS_LAMBDA( int c ) {
                key_to_cand_idx.insert( cand_keys( c ), c );
            } );
        Kokkos::fence();

        auto particle_keys = _particle_keys;

        Kokkos::View<int*, memory_space> particle_octant( "particle_octant",
                                                          num_local_particles );
        Kokkos::deep_copy( particle_octant, -1 );

        Kokkos::parallel_for(
            "CountParticlesPerCandidate",
            Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
            KOKKOS_LAMBDA( int i ) {
                MortonKey my_key = particle_keys( i );

                auto idx = key_to_cand_idx.find( my_key );
                if ( !key_to_cand_idx.valid_at( idx ) )
                    return;

                int c = key_to_cand_idx.value_at( idx );
                Kokkos::atomic_inc( &local_counts( c ) );

                double cx = cand_centers( c, 0 );
                double cy = cand_centers( c, 1 );
                double cz = cand_centers( c, 2 );
                double px = positions( i, 0 );
                double py = positions( i, 1 );
                double pz = positions( i, 2 );

                int oct = which_octant( px, py, pz, cx, cy, cz );
                particle_octant( i ) = oct;
                Kokkos::atomic_inc( &local_octant_counts( c, oct ) );
            } );
        Kokkos::fence();

        auto h_local_counts = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), local_counts );
        std::vector<int> global_counts( num_candidates );

        // All reduce the number of particles in each cell.
        MPI_Allreduce( h_local_counts.data(), global_counts.data(),
                       num_candidates, MPI_INT, MPI_SUM, _comm );

        std::vector<int> should_split( num_candidates, 0 );
        std::vector<Cell> next_cells_to_refine;

        // Loop over candidate cells. If there are globally greater than
        // 'ncrit' particles in a candidate cell, refine the cell.
        for ( int c = 0; c < num_candidates; ++c )
        {
            // An empty cell is dropped, or with complete octants kept as an
            // empty leaf. Only the root can be an empty candidate that is
            // not the child of a split cell; it is always dropped.
            if ( global_counts[c] == 0 )
            {
                if ( _complete_octants && depth > 0 )
                {
                    CellInfo empty;
                    empty.key = cells_to_refine[c].key;
                    empty.depth = depth;
                    empty.center[0] = cells_to_refine[c].center[0];
                    empty.center[1] = cells_to_refine[c].center[1];
                    empty.center[2] = cells_to_refine[c].center[2];
                    empty.half_width = cells_to_refine[c].half_width;
                    empty.global_count = 0;
                    empty.is_leaf = true;
                    _cells.push_back( empty );
                }
                continue;
            }

            // Get info for this cell
            CellInfo ci;
            ci.key = cells_to_refine[c].key;
            ci.depth = depth;
            ci.center[0] = cells_to_refine[c].center[0];
            ci.center[1] = cells_to_refine[c].center[1];
            ci.center[2] = cells_to_refine[c].center[2];
            ci.half_width = cells_to_refine[c].half_width;
            ci.global_count = global_counts[c];

            // Check if the cell should be refined, and add it to
            // the list of cells.
            if ( global_counts[c] <= _ncrit || depth == _max_depth )
            {
                if ( global_counts[c] > _ncrit )
                    ++n_depth_limited;
                ci.is_leaf = true;
                _cells.push_back( ci );
            }
            else
            {
                ci.is_leaf = false;
                _cells.push_back( ci );
                should_split[c] = 1;

                double parent_cx = cells_to_refine[c].center[0];
                double parent_cy = cells_to_refine[c].center[1];
                double parent_cz = cells_to_refine[c].center[2];
                double parent_hw = cells_to_refine[c].half_width;
                double ch_hw = parent_hw * 0.5;

                // Split cell into its 8 children and add them to
                // next_cells_to_refine vector as refinement candidates.
                for ( int oct = 0; oct < 8; oct++ )
                {
                    Cell cell;
                    cell.key = child_key( cells_to_refine[c].key, oct );
                    child_center( parent_cx, parent_cy, parent_cz, parent_hw,
                                  oct, cell.center[0], cell.center[1],
                                  cell.center[2] );
                    cell.half_width = ch_hw;
                    next_cells_to_refine.push_back( cell );
                }
            }
        }

        // Update particle keys to be in a child cell if the cell was split.
        Kokkos::View<int*, memory_space> splits( "splits", num_candidates );
        auto h_splits = Kokkos::create_mirror_view( splits );
        for ( int c = 0; c < num_candidates; ++c )
            h_splits( c ) = should_split[c];
        Kokkos::deep_copy( splits, h_splits );

        Kokkos::parallel_for(
            "UpdateParticleKeys",
            Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
            KOKKOS_LAMBDA( int i ) {
                int oct = particle_octant( i );
                if ( oct < 0 )
                    return;

                MortonKey my_key = particle_keys( i );
                auto idx = key_to_cand_idx.find( my_key );
                if ( !key_to_cand_idx.valid_at( idx ) )
                    return;

                int c = key_to_cand_idx.value_at( idx );

                if ( splits( c ) )
                    particle_keys( i ) = child_key( my_key, oct );
            } );
        Kokkos::fence();

        // Move next_cells_to_refine into cells_to_refine for next
        // iteration.
        cells_to_refine = std::move( next_cells_to_refine );

    } // end tree build loop

    // Not an error, but a silent accuracy change: those leaves' P2P and
    // multipoles cover more particles than ncrit promises.
    if ( n_depth_limited > 0 && _rank == 0 )
    {
        std::fprintf( stderr,
                      "[Canopy] WARNING: TreeBuilder::build: %lld leaves at "
                      "max_depth %d hold more than ncrit = %d particles; "
                      "refinement stopped at the depth limit, not at "
                      "ncrit\n",
                      n_depth_limited, _max_depth, _ncrit );
        std::fflush( stderr );
    }

    // Build the host-side lookup map
    rebuild_cell_lookup();

    balance( positions, num_local_particles );

    _tree_valid = true;

    build_rebin_mirrors();
}

template <class MemorySpace, class ExecutionSpace>
void TreeBuilder<MemorySpace, ExecutionSpace>::build_rebin_mirrors()
{
    const int num_cells = static_cast<int>( _cells.size() );
    _d_cell_center = Kokkos::View<double* [3], memory_space>(
        "TreeBuilder::rebin_cell_center", num_cells );
    _d_cell_half_width = Kokkos::View<double*, memory_space>(
        "TreeBuilder::rebin_cell_half_width", num_cells );
    _d_cell_is_leaf = Kokkos::View<int*, memory_space>(
        "TreeBuilder::rebin_cell_is_leaf", num_cells );
    _d_cell_children = Kokkos::View<int* [8], memory_space>(
        "TreeBuilder::rebin_cell_children", num_cells );
    _d_cell_count = Kokkos::View<int*, memory_space>(
        "TreeBuilder::rebin_cell_count", num_cells );

    auto h_center = Kokkos::create_mirror_view( _d_cell_center );
    auto h_hw = Kokkos::create_mirror_view( _d_cell_half_width );
    auto h_leaf = Kokkos::create_mirror_view( _d_cell_is_leaf );
    auto h_children = Kokkos::create_mirror_view( _d_cell_children );
    for ( int c = 0; c < num_cells; ++c )
    {
        const CellInfo& ci = _cells[c];
        for ( int d = 0; d < 3; ++d )
            h_center( c, d ) = ci.center[d];
        h_hw( c ) = ci.half_width;
        h_leaf( c ) = ci.is_leaf ? 1 : 0;
        for ( int oct = 0; oct < 8; ++oct )
        {
            h_children( c, oct ) = -1;
            if ( ci.is_leaf )
                continue;
            auto it = _cell_lookup.find( child_key( ci.key, oct ) );
            if ( it != _cell_lookup.end() )
                h_children( c, oct ) = it->second;
        }
    }
    Kokkos::deep_copy( _d_cell_center, h_center );
    Kokkos::deep_copy( _d_cell_half_width, h_hw );
    Kokkos::deep_copy( _d_cell_is_leaf, h_leaf );
    Kokkos::deep_copy( _d_cell_children, h_children );
    _rebin_mirrors_valid = true;
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
RebinResult
TreeBuilder<MemorySpace, ExecutionSpace>::rebin( PositionType positions,
                                                 int num_local_particles )
{
    if ( !_rebin_mirrors_valid )
        throw std::logic_error(
            "Canopy::TreeBuilder::rebin: no build() since the cell list was "
            "last changed (rebin needs a build(), and update() invalidates "
            "it)" );

    const int num_cells = static_cast<int>( _cells.size() );
    auto it_root = _cell_lookup.find( ROOT_KEY );
    const int root = it_root == _cell_lookup.end() ? -1 : it_root->second;

    if ( static_cast<int>( _particle_keys.extent( 0 ) ) != num_local_particles )
        _particle_keys = key_view_type( "particle_keys", num_local_particles );

    auto particle_keys = _particle_keys;
    auto center = _d_cell_center;
    auto half_width = _d_cell_half_width;
    auto is_leaf = _d_cell_is_leaf;
    auto children = _d_cell_children;
    auto counts = _d_cell_count;
    Kokkos::deep_copy( counts, 0 );

    long long local_strays = 0;
    Kokkos::parallel_reduce(
        "TreeBuilder::rebin",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i, long long& strays ) {
            const double px = positions( i, 0 );
            const double py = positions( i, 1 );
            const double pz = positions( i, 2 );
            int c = root;
            bool stray = c < 0;
            if ( !stray )
            {
                const double hw = half_width( c );
                stray = px < center( c, 0 ) - hw || px > center( c, 0 ) + hw ||
                        py < center( c, 1 ) - hw || py > center( c, 1 ) + hw ||
                        pz < center( c, 2 ) - hw || pz > center( c, 2 ) + hw;
            }
            MortonKey key = ROOT_KEY;
            while ( !stray && !is_leaf( c ) )
            {
                const int oct = which_octant( px, py, pz, center( c, 0 ),
                                              center( c, 1 ), center( c, 2 ) );
                const int child = children( c, oct );
                if ( child < 0 )
                    stray = true;
                else
                {
                    c = child;
                    key = child_key( key, oct );
                }
            }
            if ( stray )
            {
                particle_keys( i ) = ROOT_KEY;
                ++strays;
                return;
            }
            particle_keys( i ) = key;
            Kokkos::atomic_add( &counts( c ), 1 );
        },
        local_strays );
    Kokkos::fence();

    // Per-cell reduction: the cell list is replicated, so a dense array
    // indexed by it needs no key exchange.
    auto h_counts =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), counts );
    std::vector<int> global_counts( static_cast<std::size_t>( num_cells ) );
    MPI_Allreduce( h_counts.data(), global_counts.data(), num_cells, MPI_INT,
                   MPI_SUM, _comm );

    RebinResult result{ 0, 0 };
    MPI_Allreduce( &local_strays, &result.strays, 1, MPI_LONG_LONG, MPI_SUM,
                   _comm );

    // Particles are counted only in leaves. _cells is in ascending key order,
    // so every child follows its parent, and one reverse pass gives each
    // internal cell the sum of its children.
    for ( int c = 0; c < num_cells; ++c )
    {
        _cells[c].global_count = global_counts[c];
        if ( _cells[c].is_leaf )
            result.max_leaf_count =
                std::max( result.max_leaf_count, global_counts[c] );
    }
    for ( int c = num_cells - 1; c >= 0; --c )
    {
        if ( _cells[c].key == ROOT_KEY )
            continue;
        _cells[_cell_lookup.at( parent_key( _cells[c].key ) )].global_count +=
            _cells[c].global_count;
    }
    return result;
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
void TreeBuilder<MemorySpace, ExecutionSpace>::balance(
    PositionType positions, int num_local_particles )
{
    _balance_stats = TreeBalanceStats{};
    _balance_stats.cells_before = static_cast<long long>( _cells.size() );

    // No two depths in [0, max_depth] differ by more than max_depth.
    if ( _balance_max_level_delta >= _max_depth )
        return;

    for ( int pass = 0;; ++pass )
    {
        // The cell list is identical on every rank, so is this set, and
        // every rank refines, stops or throws together.
        std::unordered_set<MortonKey> marked;
        auto lookup = [&]( MortonKey k ) -> const CellInfo*
        {
            auto it = _cell_lookup.find( k );
            return it == _cell_lookup.end() ? nullptr : &_cells[it->second];
        };
        for ( const auto& ci : _cells )
        {
            if ( !ci.is_leaf )
                continue;
            for_each_touching_leaf(
                ci, lookup,
                [&]( const CellInfo& nb )
                {
                    if ( ci.depth - nb.depth > _balance_max_level_delta )
                        marked.insert( nb.key );
                } );
        }

        std::vector<MortonKey> to_refine;
        long long stuck = 0;
        for ( MortonKey k : marked )
        {
            if ( key_depth( k ) >= _balance_depth_limit )
                ++stuck;
            else
                to_refine.push_back( k );
        }
        _balance_stats.stuck = stuck;
        if ( to_refine.empty() )
            break;
        if ( pass == _balance_max_passes )
            throw std::runtime_error(
                "Canopy::TreeBuilder::balance: " +
                std::to_string( to_refine.size() ) +
                " leaves still need refining after the pass bound of " +
                std::to_string( _balance_max_passes ) +
                " passes (max_level_delta " +
                std::to_string( _balance_max_level_delta ) + ")" );
        std::sort( to_refine.begin(), to_refine.end() );

        const std::size_t before = _cells.size();
        refine_leaves_occupied( to_refine, positions, num_local_particles );
        _balance_stats.cells_added +=
            static_cast<long long>( _cells.size() - before );
        ++_balance_stats.passes;
    }

    // Every downstream claim about a bounded depth difference rests on the
    // balance, so a leaf left out of it is reported, not passed over.
    if ( _balance_stats.stuck > 0 && _rank == 0 )
    {
        std::fprintf( stderr,
                      "[Canopy] WARNING: TreeBuilder::balance: %lld leaves "
                      "at depth limit %d are still more than %d levels "
                      "shallower than a touching leaf; the tree is NOT "
                      "balanced\n",
                      _balance_stats.stuck, _balance_depth_limit,
                      _balance_max_level_delta );
        std::fflush( stderr );
    }

    if ( _balance_stats.cells_added > 0 )
    {
        std::sort( _cells.begin(), _cells.end(),
                   []( const CellInfo& x, const CellInfo& y )
                   { return x.key < y.key; } );
        rebuild_cell_lookup();
    }
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
void TreeBuilder<MemorySpace, ExecutionSpace>::refine_leaves_occupied(
    const std::vector<MortonKey>& leaves, PositionType positions,
    int num_local_particles )
{
    const int num_candidates = static_cast<int>( leaves.size() );

    Kokkos::View<MortonKey*, memory_space> cand_keys( "bal_cand_keys",
                                                      num_candidates );
    Kokkos::View<double* [3], memory_space> cand_centers( "bal_cand_centers",
                                                          num_candidates );
    auto h_cand_keys = Kokkos::create_mirror_view( cand_keys );
    auto h_cand_centers = Kokkos::create_mirror_view( cand_centers );
    for ( int c = 0; c < num_candidates; ++c )
    {
        const CellInfo& ci = _cells[_cell_lookup.at( leaves[c] )];
        h_cand_keys( c ) = ci.key;
        for ( int d = 0; d < 3; ++d )
            h_cand_centers( c, d ) = ci.center[d];
    }
    Kokkos::deep_copy( cand_keys, h_cand_keys );
    Kokkos::deep_copy( cand_centers, h_cand_centers );

    Kokkos::UnorderedMap<MortonKey, int, memory_space> key_to_cand_idx(
        num_candidates * 2 );
    Kokkos::parallel_for(
        "BalancePopulateKeyMap",
        Kokkos::RangePolicy<execution_space>( 0, num_candidates ),
        KOKKOS_LAMBDA( int c ) {
            key_to_cand_idx.insert( cand_keys( c ), c );
        } );
    Kokkos::fence();

    Kokkos::View<int* [8], memory_space> local_octant_counts(
        "bal_local_octant_counts", num_candidates );
    Kokkos::View<int*, memory_space> particle_octant( "bal_particle_octant",
                                                      num_local_particles );
    Kokkos::deep_copy( particle_octant, -1 );
    auto particle_keys = _particle_keys;

    // Same octant arithmetic as build()'s refinement loop.
    Kokkos::parallel_for(
        "BalanceCountOctants",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i ) {
            auto idx = key_to_cand_idx.find( particle_keys( i ) );
            if ( !key_to_cand_idx.valid_at( idx ) )
                return;
            const int c = key_to_cand_idx.value_at( idx );
            const int oct = which_octant(
                positions( i, 0 ), positions( i, 1 ), positions( i, 2 ),
                cand_centers( c, 0 ), cand_centers( c, 1 ),
                cand_centers( c, 2 ) );
            particle_octant( i ) = oct;
            Kokkos::atomic_inc( &local_octant_counts( c, oct ) );
        } );
    Kokkos::fence();

    auto h_local = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        local_octant_counts );
    std::vector<int> local_counts( static_cast<std::size_t>( num_candidates ) *
                                   8 );
    for ( int c = 0; c < num_candidates; ++c )
        for ( int oct = 0; oct < 8; ++oct )
            local_counts[8 * c + oct] = h_local( c, oct );
    std::vector<int> global_counts( local_counts.size() );
    MPI_Allreduce( local_counts.data(), global_counts.data(),
                   num_candidates * 8, MPI_INT, MPI_SUM, _comm );

    for ( int c = 0; c < num_candidates; ++c )
    {
        const int idx = _cell_lookup.at( leaves[c] );
        _cells[idx].is_leaf = false;
        const CellInfo parent = _cells[idx];
        for ( int oct = 0; oct < 8; ++oct )
        {
            const int g = global_counts[8 * c + oct];
            if ( g == 0 && !_complete_octants )
                continue;
            CellInfo child;
            child.key = child_key( parent.key, oct );
            child.depth = parent.depth + 1;
            child_center( parent.center[0], parent.center[1],
                          parent.center[2], parent.half_width, oct,
                          child.center[0], child.center[1], child.center[2] );
            child.half_width = parent.half_width * 0.5;
            child.global_count = g;
            child.is_leaf = true;
            _cell_lookup[child.key] = static_cast<int>( _cells.size() );
            _cells.push_back( child );
        }
    }

    Kokkos::parallel_for(
        "BalanceUpdateParticleKeys",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i ) {
            const int oct = particle_octant( i );
            if ( oct >= 0 )
                particle_keys( i ) = child_key( particle_keys( i ), oct );
        } );
    Kokkos::fence();
}

template <class MemorySpace, class ExecutionSpace>
void TreeBuilder<MemorySpace, ExecutionSpace>::apply_particle_permutation(
    Kokkos::View<int*, memory_space> perm )
{
    const int N = static_cast<int>( _particle_keys.extent( 0 ) );
    key_view_type new_keys(
        Kokkos::view_alloc( Kokkos::WithoutInitializing,
                            "particle_keys_permuted" ),
        static_cast<size_t>( N ) );
    auto old_keys = _particle_keys;
    Kokkos::parallel_for(
        "apply_particle_permutation",
        Kokkos::RangePolicy<execution_space>( 0, N ),
        KOKKOS_LAMBDA( int i ) { new_keys( i ) = old_keys( perm( i ) ); } );
    Kokkos::fence();
    _particle_keys = new_keys;
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
bool TreeBuilder<MemorySpace, ExecutionSpace>::needs_rebuild(
    PositionType positions, int num_local_particles ) const
{
    // Check against the root box
    double bmin0 = _root_box.min[0], bmin1 = _root_box.min[1],
           bmin2 = _root_box.min[2];
    double bmax0 = _root_box.max[0], bmax1 = _root_box.max[1],
           bmax2 = _root_box.max[2];

    int local_escaped = 0;
    Kokkos::parallel_reduce(
        "CheckBounds",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i, int& count ) {
            double px = positions( i, 0 );
            double py = positions( i, 1 );
            double pz = positions( i, 2 );
            if ( px < bmin0 || px > bmax0 || py < bmin1 || py > bmax1 ||
                 pz < bmin2 || pz > bmax2 )
            {
                count++;
            }
        },
        local_escaped );

    int global_escaped = 0;
    MPI_Allreduce( &local_escaped, &global_escaped, 1, MPI_INT, MPI_SUM,
                   _comm );

    return global_escaped > 0;
}

template <class MemorySpace, class ExecutionSpace>
template <class PositionType>
UpdateResult
TreeBuilder<MemorySpace, ExecutionSpace>::update( PositionType positions,
                                                  int num_local_particles )
{
    // Particles moved to different leaf
    // Leaf cells split
    // Cells coarsened
    // Full rebuild due to bounding box change
    UpdateResult result = { 0, 0, 0, false };

    // Step 0: If the tree was never built, do a full build
    if ( !_tree_valid )
    {
        build( positions, num_local_particles );
        result.full_rebuild_done = true;
        return result;
    }

    // Step 1: Check if any particles escaped the root bounding box, which
    // also requires a full rebuild
    if ( needs_rebuild( positions, num_local_particles ) )
    {
        build( positions, num_local_particles );
        result.full_rebuild_done = true;
        return result;
    }

    // --------------------------------------------------------------------------
    // Step 2: Detect which particles have left their current leaf cell.
    // If so, it needs reassignment.
    // --------------------------------------------------------------------------

    // Build a device-side lookup for leaf cells.
    // We need center and half_width for each leaf on the device.

    // Collect leaf cells
    std::vector<MortonKey> leaf_keys_vec;
    std::vector<double> leaf_cx, leaf_cy, leaf_cz, leaf_hw;
    for ( const auto& ci : _cells )
    {
        if ( ci.is_leaf )
        {
            leaf_keys_vec.push_back( ci.key );
            leaf_cx.push_back( ci.center[0] );
            leaf_cy.push_back( ci.center[1] );
            leaf_cz.push_back( ci.center[2] );
            leaf_hw.push_back( ci.half_width );
        }
    }

    int num_leaves = static_cast<int>( leaf_keys_vec.size() );

    // Build a device version of _particle_keys hash map
    // for leaf cells only: leaf key -> index into leaf arrays
    Kokkos::UnorderedMap<MortonKey, int, memory_space> leaf_map( num_leaves *
                                                                 2 );

    Kokkos::View<MortonKey*, memory_space> d_leaf_keys( "d_leaf_keys",
                                                        num_leaves );
    Kokkos::View<double*, memory_space> d_leaf_cx( "d_leaf_cx", num_leaves );
    Kokkos::View<double*, memory_space> d_leaf_cy( "d_leaf_cy", num_leaves );
    Kokkos::View<double*, memory_space> d_leaf_cz( "d_leaf_cz", num_leaves );
    Kokkos::View<double*, memory_space> d_leaf_hw( "d_leaf_hw", num_leaves );

    // Create host mirrors, copy data, move to device.
    {
        auto h_lk = Kokkos::create_mirror_view( d_leaf_keys );
        auto h_cx = Kokkos::create_mirror_view( d_leaf_cx );
        auto h_cy = Kokkos::create_mirror_view( d_leaf_cy );
        auto h_cz = Kokkos::create_mirror_view( d_leaf_cz );
        auto h_hw = Kokkos::create_mirror_view( d_leaf_hw );

        for ( int j = 0; j < num_leaves; ++j )
        {
            h_lk( j ) = leaf_keys_vec[j];
            h_cx( j ) = leaf_cx[j];
            h_cy( j ) = leaf_cy[j];
            h_cz( j ) = leaf_cz[j];
            h_hw( j ) = leaf_hw[j];
        }
        Kokkos::deep_copy( d_leaf_keys, h_lk );
        Kokkos::deep_copy( d_leaf_cx, h_cx );
        Kokkos::deep_copy( d_leaf_cy, h_cy );
        Kokkos::deep_copy( d_leaf_cz, h_cz );
        Kokkos::deep_copy( d_leaf_hw, h_hw );
    }

    Kokkos::parallel_for(
        "PopulateLeafMap",
        Kokkos::RangePolicy<execution_space>( 0, num_leaves ),
        KOKKOS_LAMBDA( int j ) { leaf_map.insert( d_leaf_keys( j ), j ); } );
    Kokkos::fence();

    // Check for each particle if it has moved into a new cell.
    // Flag these and count them.
    Kokkos::View<int*, memory_space> escaped_flag( "escaped_flag",
                                                   num_local_particles );
    auto particle_keys = _particle_keys;

    int local_migrated = 0;
    Kokkos::parallel_reduce(
        "DetectEscaped",
        Kokkos::RangePolicy<execution_space>( 0, num_local_particles ),
        KOKKOS_LAMBDA( int i, int& count ) {
            MortonKey my_key = particle_keys( i );
            auto idx = leaf_map.find( my_key );
            if ( !leaf_map.valid_at( idx ) )
            {
                // Particle's key doesn't correspond to a current leaf
                // (tree structure changed). Mark as needing reassignment.
                escaped_flag( i ) = 1;
                count++;
                return;
            }

            int j = leaf_map.value_at( idx );
            double cx = d_leaf_cx( j );
            double cy = d_leaf_cy( j );
            double cz = d_leaf_cz( j );
            double hw = d_leaf_hw( j );

            double px = positions( i, 0 );
            double py = positions( i, 1 );
            double pz = positions( i, 2 );

            // Check if outside its cell
            if ( px < cx - hw || px > cx + hw || py < cy - hw || py > cy + hw ||
                 pz < cz - hw || pz > cz + hw )
            {
                escaped_flag( i ) = 1;
                count++;
            }
        },
        local_migrated );
    Kokkos::fence();

    // Global count of migrated particles (for reporting)
    int global_migrated = 0;
    MPI_Allreduce( &local_migrated, &global_migrated, 1, MPI_INT, MPI_SUM,
                   _comm );
    result.particles_migrated = global_migrated;

    // Step 3: If no particles migrated, return. The tree is unchanged.
    if ( global_migrated == 0 )
        return result;

    // Step 4: Otherwise, reassign all particle keys by walking the tree.
    // The cost is O(N * tree_depth). From here on the cell list may change.
    _rebin_mirrors_valid = false;
    reassign_all_particle_keys( positions, num_local_particles );

    // ==================================================================
    // Step 5: Recount particles per leaf cell (global)
    //
    // Since reassign_all_particle_keys may have created new leaf cells
    // (for previously empty octants that now have particles), do the
    // recount on the host side using the authoritative _cell_lookup.
    // ==================================================================

    // Reset all leaf counts
    for ( auto& ci : _cells )
    {
        if ( ci.is_leaf )
            ci.global_count = 0;
    }

    auto h_pkeys = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        _particle_keys );

    // Local counts per cell key
    std::unordered_map<MortonKey, int> local_counts_map;
    for ( int i = 0; i < num_local_particles; ++i )
        local_counts_map[h_pkeys( i )]++;

    // Gather all unique keys and their local counts for allreduce.
    // Use allgather + merge since the number of unique keys is
    // bounded by the (modest) number of leaf cells.
    std::vector<MortonKey> count_keys;
    std::vector<int> count_vals;
    for ( auto& [k, v] : local_counts_map )
    {
        count_keys.push_back( k );
        count_vals.push_back( v );
    }

    int num_local_keys = static_cast<int>( count_keys.size() );
    int num_max_keys = 0;
    MPI_Allreduce( &num_local_keys, &num_max_keys, 1, MPI_INT, MPI_MAX, _comm );

    std::vector<MortonKey> pk_padded( num_max_keys, 0 );
    std::vector<int> pv_padded( num_max_keys, 0 );
    for ( int j = 0; j < num_local_keys; ++j )
    {
        pk_padded[j] = count_keys[j];
        pv_padded[j] = count_vals[j];
    }

    std::vector<MortonKey> all_pk( num_max_keys * _comm_size );
    std::vector<int> all_pv( num_max_keys * _comm_size );

    MPI_Allgather( pk_padded.data(), num_max_keys, MPI_UINT64_T, all_pk.data(),
                   num_max_keys, MPI_UINT64_T, _comm );
    MPI_Allgather( pv_padded.data(), num_max_keys, MPI_INT, all_pv.data(),
                   num_max_keys, MPI_INT, _comm );

    std::unordered_map<MortonKey, int> global_counts_map;
    for ( int j = 0; j < num_max_keys * _comm_size; ++j )
    {
        if ( all_pk[j] != 0 )
            global_counts_map[all_pk[j]] += all_pv[j];
    }

    for ( auto& [k, cnt] : global_counts_map )
    {
        auto it = _cell_lookup.find( k );
        if ( it != _cell_lookup.end() )
            _cells[it->second].global_count = cnt;
    }

    // ==================================================================
    // Step 6: Refine leaves that now exceed ncrit
    // ==================================================================
    bool changed = true;
    while ( changed )
    {
        changed = false;

        // Collect leaves that need refinement
        std::vector<MortonKey> to_refine;
        for ( const auto& ci : _cells )
        {
            if ( ci.is_leaf && ci.global_count > _ncrit &&
                 ci.depth < _max_depth )
            {
                to_refine.push_back( ci.key );
            }
        }

        for ( auto k : to_refine )
        {
            refine_leaf( k );
            result.cells_refined++;
            changed = true;
        }

        if ( !changed )
            break;

        // After refinement, reassign particles and recount to see if
        // new children also need splitting
        rebuild_cell_lookup();
        reassign_all_particle_keys( positions, num_local_particles );

        // Recount for newly created leaves
        // Reset all leaf counts to 0
        for ( auto& ci : _cells )
        {
            if ( ci.is_leaf )
                ci.global_count = 0;
        }

        auto h_pk = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                         _particle_keys );

        // Local counts
        std::unordered_map<MortonKey, int> local_leaf_counts;
        for ( int i = 0; i < num_local_particles; ++i )
            local_leaf_counts[h_pk( i )]++;

        // Allreduce — gather all unique keys across ranks
        std::vector<MortonKey> count_keys;
        std::vector<int> count_vals;
        for ( auto& [k, v] : local_leaf_counts )
        {
            count_keys.push_back( k );
            count_vals.push_back( v );
        }

        // Use allgather + merge (same small-set approach)
        int num_local_keys = static_cast<int>( count_keys.size() );
        int num_max_keys = 0;
        MPI_Allreduce( &num_local_keys, &num_max_keys, 1, MPI_INT, MPI_MAX,
                       _comm );

        std::vector<MortonKey> pk_padded( num_max_keys, 0 );
        std::vector<int> pv_padded( num_max_keys, 0 );
        for ( int j = 0; j < num_local_keys; ++j )
        {
            pk_padded[j] = count_keys[j];
            pv_padded[j] = count_vals[j];
        }

        std::vector<MortonKey> all_pk( num_max_keys * _comm_size );
        std::vector<int> all_pv( num_max_keys * _comm_size );

        MPI_Allgather( pk_padded.data(), num_max_keys, MPI_UINT64_T,
                       all_pk.data(), num_max_keys, MPI_UINT64_T, _comm );
        MPI_Allgather( pv_padded.data(), num_max_keys, MPI_INT, all_pv.data(),
                       num_max_keys, MPI_INT, _comm );

        std::unordered_map<MortonKey, int> global_leaf_counts;
        for ( int j = 0; j < num_max_keys * _comm_size; ++j )
        {
            if ( all_pk[j] != 0 )
                global_leaf_counts[all_pk[j]] += all_pv[j];
        }

        for ( auto& [k, cnt] : global_leaf_counts )
        {
            auto it = _cell_lookup.find( k );
            if ( it != _cell_lookup.end() )
                _cells[it->second].global_count = cnt;
        }
    }

    // ==================================================================
    // Coarsen — check if sibling groups can be merged into a
    // single parent cell
    // ==================================================================

    // Collect unique parent keys of all leaves
    std::unordered_set<MortonKey> candidate_parents;
    for ( const auto& ci : _cells )
    {
        if ( ci.is_leaf && ci.key != ROOT_KEY )
            candidate_parents.insert( parent_key( ci.key ) );
    }

    for ( auto pk_val : candidate_parents )
    {
        if ( try_coarsen( pk_val ) )
            result.cells_coarsened++;
    }

    if ( result.cells_coarsened > 0 )
    {
        // Remove zero-particle cells and rebuild lookup
        _cells.erase( std::remove_if( _cells.begin(), _cells.end(),
                                      []( const CellInfo& ci )
                                      { return ci.key == 0; } ),
                      _cells.end() );
        rebuild_cell_lookup();

        // Reassign particle keys one final time after coarsening
        reassign_all_particle_keys( positions, num_local_particles );
    }

    return result;
}

} // end namespace Canopy

#endif // CANOPY_TREE_BUILDER_HPP
