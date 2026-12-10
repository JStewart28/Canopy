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

#include <Canopy_Solver.hpp>
#include <Canopy_TreeBuilder.hpp>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace TreeBuilderTest
{

enum FieldIdx
{
    Position = 0
};

using DataTypes = Cabana::MemberTypes<double[3]>;
using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;

// Generate test particles with a non-uniform (partially clustered) distribution
void generate_test_particles( AoSoA_t& particles, int num_particles, int rank )
{
    AoSoA_ht particles_h( "particles_h", num_particles );
    auto h_positions = Cabana::slice<Position>( particles_h );

    std::mt19937 gen( 42 + rank );
    std::uniform_real_distribution<double> uniform( 0.0, 1.0 );
    std::normal_distribution<double> clustered( 0.1, 0.02 );

    for ( int i = 0; i < num_particles; ++i )
    {
        if ( uniform( gen ) < 0.3 )
        {
            h_positions( i, 0 ) = std::clamp( clustered( gen ), 0.0, 1.0 );
            h_positions( i, 1 ) = std::clamp( clustered( gen ), 0.0, 1.0 );
            h_positions( i, 2 ) = std::clamp( clustered( gen ), 0.0, 1.0 );
        }
        else
        {
            h_positions( i, 0 ) = uniform( gen );
            h_positions( i, 1 ) = uniform( gen );
            h_positions( i, 2 ) = uniform( gen );
        }
    }

    particles.resize( num_particles );
    Cabana::deep_copy( particles, particles_h );
}

// Displace particles by a given magnitude (simulating a timestep). Particles
// are not clamped, so large displacements can push them outside the initial
// bounding box and trigger a full rebuild.
void displace_particles( AoSoA_t& particles, int num_particles,
                         double displacement_magnitude, int seed )
{
    AoSoA_ht particles_h( "particles_h", num_particles );
    Cabana::deep_copy( particles_h, particles );
    auto h_positions = Cabana::slice<Position>( particles_h );

    std::mt19937 gen( seed );
    std::normal_distribution<double> disp( 0.0, displacement_magnitude );

    for ( int i = 0; i < num_particles; ++i )
    {
        for ( int d = 0; d < 3; ++d )
            h_positions( i, d ) += disp( gen );
    }

    Cabana::deep_copy( particles, particles_h );
}

// Count how many particles map to a key that is actually a leaf cell.
int count_particles_in_leaves(
    const std::vector<CellInfo>& cells,
    const Kokkos::View<const MortonKey*, Kokkos::HostSpace>& h_keys,
    int num_particles )
{
    std::set<MortonKey> leaf_keys;
    for ( const auto& c : cells )
    {
        if ( c.is_leaf )
            leaf_keys.insert( c.key );
    }

    int bad_count = 0;
    for ( int i = 0; i < num_particles; ++i )
    {
        if ( leaf_keys.find( h_keys( i ) ) == leaf_keys.end() )
            bad_count++;
    }
    return bad_count;
}

// T1's two-scale draw (tests/tstDownwardSweep.hpp,
// generate_two_scale_particles), positions only, over num_global particles
// in total. At the default 1200 it is the same stream, so the same tree,
// which A1 measured to have touching leaves 3-4 levels apart at every np.
// The charge draw is kept so the stream matches.
int generate_two_scale_positions( AoSoA_t& particles, int rank, int nprocs,
                                  int num_global = 1200 )
{
    const int n = num_global / nprocs + ( rank < num_global % nprocs );
    AoSoA_ht particles_h( "particles_h", n );
    auto h_pos = Cabana::slice<Position>( particles_h );

    const double blob_c = 0.15, blob_hw = 0.01, skirt_hw = 0.04;
    std::mt19937 gen( 42 + rank * 7919 );
    std::uniform_real_distribution<double> halo_dist( 0.0, 1.0 );
    std::uniform_real_distribution<double> blob_dist( blob_c - blob_hw,
                                                      blob_c + blob_hw );
    std::uniform_real_distribution<double> skirt_dist( blob_c - skirt_hw,
                                                       blob_c + skirt_hw );
    std::uniform_real_distribution<double> q_dist( 0.1, 1.0 );
    const int num_blob = static_cast<int>( 0.875 * n );
    const int num_skirt = static_cast<int>( 0.05 * n );
    for ( int i = 0; i < n; i++ )
    {
        auto& dist = i < num_blob               ? blob_dist
                     : i < num_blob + num_skirt ? skirt_dist
                                                : halo_dist;
        for ( int d = 0; d < 3; d++ )
            h_pos( i, d ) = dist( gen );
        q_dist( gen );
    }
    particles.resize( n );
    Cabana::deep_copy( particles, particles_h );
    return n;
}

} // namespace TreeBuilderTest

//---------------------------------------------------------------------------//
/**
 * Test incremental adaptive octree construction across several timesteps.
 * Particles are displaced by increasing magnitudes to exercise the
 * no-op/refine/coarsen/full-rebuild code paths in TreeBuilder::update().
 * After every step, every particle must map to a leaf cell of the tree.
 */
void testTreeBuilder( int num_particles_per_rank, int ncrit, int max_depth,
                      std::array<double, 6> bb_tol, double ncrit_tol, int num_timesteps )
{
    using namespace TreeBuilderTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", num_particles_per_rank );
    generate_test_particles( particles, num_particles_per_rank, rank );

    auto positions = Cabana::slice<Position>( particles );

    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, bb_tol, ncrit_tol );

    // Initial full build
    builder.build( positions, num_particles_per_rank );

    // Every particle must be in a leaf after the initial build.
    {
        auto h_keys = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), builder.particle_keys() );
        int bad = count_particles_in_leaves( builder.cells(), h_keys,
                                             num_particles_per_rank );
        ASSERT_EQ( bad, 0 )
            << "After initial build, " << bad
            << " particles are not in leaf cells (rank " << rank << ")";
    }

    // Verify at least one leaf exists and all leaves collectively cover
    // every particle on this rank.
    {
        int num_leaves = 0;
        for ( const auto& c : builder.cells() )
            if ( c.is_leaf )
                ++num_leaves;
        ASSERT_GT( num_leaves, 0 ) << "Initial tree has no leaves";
    }

    // Simulate timesteps with increasing displacement magnitudes:
    //   steps 1-5  : tiny    (well within tolerance, typically no change)
    //   steps 6-12 : moderate (some local refine/coarsen)
    //   steps 13-N : large   (may trigger a full rebuild)
    for ( int step = 1; step <= num_timesteps; ++step )
    {
        double disp;
        if ( step <= 5 )
            disp = 0.0001;
        else if ( step <= 12 )
            disp = 0.005;
        else
            disp = 0.05;

        displace_particles( particles, num_particles_per_rank, disp,
                            step * 137 + rank );

        positions = Cabana::slice<Position>( particles );

        auto result = builder.update( positions, num_particles_per_rank );

        // Update counters should be non-negative.
        EXPECT_GE( result.particles_migrated, 0 );
        EXPECT_GE( result.cells_refined, 0 );
        EXPECT_GE( result.cells_coarsened, 0 );

        auto h_keys = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), builder.particle_keys() );
        int bad = count_particles_in_leaves( builder.cells(), h_keys,
                                             num_particles_per_rank );
        ASSERT_EQ( bad, 0 )
            << "After step " << step << " (disp=" << disp << ", rank " << rank
            << "), " << bad << " particles are not in leaf cells";
    }
}

//---------------------------------------------------------------------------//
// B2 of tasks/tree-opt.md: TreeBuilder::quantized_half_width is exact. Over a
// sweep of inputs the result is a power of two, >= the input, < 2x the input,
// and the input itself when that is already a power of two. Then one build per
// knob state: root_half_width() is what build() stamped on the root cell, it
// is today's max half extent of root_box() knob off and that value quantized
// knob on, the centre is unchanged, and every particle is still in a leaf.
//---------------------------------------------------------------------------//
void testQuantizedRootHalfWidth()
{
    using namespace TreeBuilderTest;
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;

    const auto is_pow2 = []( double x )
    {
        int e = 0;
        return std::frexp( x, &e ) == 0.5;
    };

    // Inputs: every power of two in [2^-40, 2^40], its two neighbours, and
    // random mantissas at each exponent.
    std::vector<double> inputs;
    std::mt19937 gen( 4242 );
    std::uniform_real_distribution<double> mant( 0.5, 1.0 );
    for ( int e = -40; e <= 40; ++e )
    {
        const double p = std::ldexp( 1.0, e );
        inputs.push_back( p );
        inputs.push_back( std::nextafter( p, 0.0 ) );
        inputs.push_back( std::nextafter( p, 2.0 * p ) );
        for ( int k = 0; k < 16; ++k )
            inputs.push_back( std::ldexp( mant( gen ), e ) );
    }
    for ( const double hw : inputs )
    {
        const double q = builder_type::quantized_half_width( hw );
        EXPECT_TRUE( is_pow2( q ) ) << "hw " << hw << " -> " << q;
        EXPECT_GE( q, hw ) << "rounded down: hw " << hw << " -> " << q;
        EXPECT_LT( q, 2.0 * hw ) << "hw " << hw << " -> " << q;
        if ( is_pow2( hw ) )
            EXPECT_EQ( q, hw ) << "a power of two moved: " << hw;
    }
    EXPECT_EQ( builder_type::quantized_half_width( 0.0 ), 0.0 );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const int n = 500;
    AoSoA_t particles( "particles", n );
    generate_test_particles( particles, n, rank );
    auto positions = Cabana::slice<Position>( particles );
    const std::array<double, 6> tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };

    for ( const bool quantize : { false, true } )
    {
        builder_type builder( MPI_COMM_WORLD, 32, 10, tol, 0.1, quantize );
        builder.build( positions, n );

        const auto& box = builder.root_box();
        double box_hw = 0.0;
        for ( int d = 0; d < 3; ++d )
            box_hw = std::max( box_hw, 0.5 * ( box.max[d] - box.min[d] ) );
        const double expect =
            quantize ? builder_type::quantized_half_width( box_hw ) : box_hw;
        EXPECT_EQ( builder.root_half_width(), expect )
            << "quantize " << quantize;
        if ( quantize )
            EXPECT_TRUE( is_pow2( builder.root_half_width() ) );

        bool found = false;
        for ( const auto& c : builder.cells() )
        {
            if ( c.key != ROOT_KEY )
                continue;
            found = true;
            EXPECT_EQ( c.half_width, builder.root_half_width() )
                << "quantize " << quantize;
            for ( int d = 0; d < 3; ++d )
                EXPECT_EQ( c.center[d], 0.5 * ( box.min[d] + box.max[d] ) )
                    << "quantize " << quantize << " axis " << d;
        }
        EXPECT_TRUE( found );

        auto h_keys = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), builder.particle_keys() );
        EXPECT_EQ( count_particles_in_leaves( builder.cells(), h_keys, n ), 0 )
            << "quantize " << quantize;
    }
}

//---------------------------------------------------------------------------//
// A2 of tasks/tree-opt.md: the balancing pass's failure directions.
//---------------------------------------------------------------------------//

// A balance knob below 1 is rejected through FmmConfig's route into the
// builder, and by the builder itself; the default is off.
void testBalanceKnobRejectsBelowOne()
{
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
    using solver_type =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, /*P_ORDER=*/1, 1>;
    const std::array<double, 6> tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };

    FmmConfig cfg;
    cfg.ncrit = 8;
    cfg.max_depth = 8;
    EXPECT_EQ( cfg.tree_balance_max_level_delta, TREE_BALANCE_OFF );
    EXPECT_EQ( builder_type( MPI_COMM_WORLD, 8, 8, tol ).balance_max_level_delta(),
               TREE_BALANCE_OFF );

    for ( const int bad : { 0, -1 } )
    {
        cfg.tree_balance_max_level_delta = bad;
        try
        {
            solver_type solver( MPI_COMM_WORLD, cfg );
            ADD_FAILURE() << "FmmConfig::tree_balance_max_level_delta = "
                          << bad << " did not throw";
        }
        catch ( const std::runtime_error& e )
        {
            std::printf( "[a2-fail] knob %d: %s\n", bad, e.what() );
        }
        EXPECT_THROW( builder_type( MPI_COMM_WORLD, 8, 8, tol, 0.1, false,
                                    bad ),
                      std::runtime_error );
    }
    std::fflush( stdout );
}

// On T1's draw at knob 1: a pass bound one below the passes the balance
// takes throws; the bound equal to it does not. A depth limit below the
// shallow leaves the balance must refine leaves them unbalanced, reports
// them, and does not refine them.
void testBalancePassBoundAndDepthReport()
{
    using namespace TreeBuilderTest;
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", 0 );
    const int n = generate_two_scale_positions( particles, rank, nprocs );
    auto positions = Cabana::slice<Position>( particles );
    const std::array<double, 6> tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
    const int ncrit = 8, max_depth = 8;

    builder_type off( MPI_COMM_WORLD, ncrit, max_depth, tol, 0.1 );
    off.build( positions, n );
    EXPECT_EQ( off.balance_stats().passes, 0 );
    EXPECT_EQ( off.balance_stats().cells_added, 0 );

    builder_type full( MPI_COMM_WORLD, ncrit, max_depth, tol, 0.1, false, 1 );
    full.build( positions, n );
    const TreeBalanceStats st = full.balance_stats();
    ASSERT_GE( st.passes, 1 ) << "T1's draw needed no balancing";
    EXPECT_EQ( st.stuck, 0 );
    EXPECT_EQ( st.cells_before,
               static_cast<long long>( off.cells().size() ) );
    {
        auto h_keys = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), full.particle_keys() );
        EXPECT_EQ( count_particles_in_leaves( full.cells(), h_keys, n ), 0 );
    }

    builder_type exact( MPI_COMM_WORLD, ncrit, max_depth, tol, 0.1, false, 1 );
    exact.set_balance_max_passes( st.passes );
    EXPECT_NO_THROW( exact.build( positions, n ) );
    EXPECT_EQ( exact.cells().size(), full.cells().size() );

    builder_type short_bound( MPI_COMM_WORLD, ncrit, max_depth, tol, 0.1,
                              false, 1 );
    short_bound.set_balance_max_passes( st.passes - 1 );
    try
    {
        short_bound.build( positions, n );
        ADD_FAILURE() << "a pass bound of " << st.passes - 1
                      << " did not throw";
    }
    catch ( const std::runtime_error& e )
    {
        std::printf( "[a2-fail] pass bound %d of %d: %s\n", st.passes - 1,
                     st.passes, e.what() );
    }

    // Every leaf the balance must refine is at depth >= 1, so a limit of 1
    // strands them all: the report fires and nothing is refined.
    builder_type limited( MPI_COMM_WORLD, ncrit, max_depth, tol, 0.1, false,
                          1 );
    limited.set_balance_depth_limit( 1 );
    std::fflush( stdout );
    limited.build( positions, n );
    const TreeBalanceStats ls = limited.balance_stats();
    std::printf( "[a2-fail] depth limit 1: nprocs %d rank %d stuck %lld "
                 "passes %d added %lld (unlimited: passes %d added %lld)\n",
                 nprocs, rank, ls.stuck, ls.passes, ls.cells_added, st.passes,
                 st.cells_added );
    std::fflush( stdout );
    EXPECT_GT( ls.stuck, 0 ) << "no leaf left unbalanced at depth limit 1";
    EXPECT_EQ( ls.cells_added, 0 );
    EXPECT_EQ( limited.cells().size(), off.cells().size() );
}

//---------------------------------------------------------------------------//
// C1 of tasks/tree-opt.md: depth headroom against problem size, and the
// Morton depth limit.
//---------------------------------------------------------------------------//

// Global particle counts of the sweep: 1200 * 2^(k/2), k in
// [0, C1_SWEEP_STEPS], half an octave apart (1200 to 1228800).
constexpr int C1_SWEEP_STEPS = 20;
// The Morton key's depth limit, in levels; TreeBuilder throws above it.
constexpr int C1_MORTON_MAX_DEPTH = 19;
// T1's own max_depth, in levels.
constexpr int C1_FIXTURE_MAX_DEPTH = 8;

// T1's draw at each sweep count, built at max_depth 19 (so the depth is the
// draw's, not a cap's) and at T1's max_depth 8. Reports the deepest occupied
// depth, the occupied-depth count, and the leaves the depth limit made (at
// max_depth, global count > ncrit), then fits occupied depths against
// log2(N) and extrapolates to depth 19.
void testDepthHeadroom()
{
    using namespace TreeBuilderTest;
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const std::array<double, 6> tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
    const int ncrit = 8;

    auto limited_leaves = [ncrit]( const builder_type& b, int depth )
    {
        long long n = 0;
        for ( const auto& c : b.cells() )
            n += c.is_leaf && c.depth == depth && c.global_count > ncrit;
        return n;
    };

    std::vector<double> x, y; // log2(N), occupied depths
    long long limited8_last = 0;
    for ( int k = 0; k <= C1_SWEEP_STEPS; ++k )
    {
        const int num_global =
            static_cast<int>( std::lround( 1200.0 * std::pow( 2.0, 0.5 * k ) ) );
        AoSoA_t particles( "particles", 0 );
        const int n =
            generate_two_scale_positions( particles, rank, nprocs, num_global );
        auto positions = Cabana::slice<Position>( particles );

        builder_type deep( MPI_COMM_WORLD, ncrit, C1_MORTON_MAX_DEPTH, tol,
                           0.1 );
        double t0 = MPI_Wtime();
        EXPECT_NO_THROW( deep.build( positions, n ) );
        const double t_deep = MPI_Wtime() - t0; // s

        int deepest = 0;
        long long leaves = 0, predicted8 = 0;
        std::set<int> occupied;
        for ( const auto& c : deep.cells() )
        {
            deepest = std::max( deepest, c.depth );
            occupied.insert( c.depth );
            leaves += c.is_leaf;
            // Refinement to depth 8 does not depend on max_depth, so these
            // are exactly the capped tree's depth-limited leaves.
            predicted8 += !c.is_leaf && c.depth == C1_FIXTURE_MAX_DEPTH &&
                          c.global_count > ncrit;
        }
        const int n_occupied = static_cast<int>( occupied.size() );
        const long long limited19 =
            limited_leaves( deep, C1_MORTON_MAX_DEPTH );

        builder_type capped( MPI_COMM_WORLD, ncrit, C1_FIXTURE_MAX_DEPTH, tol,
                             0.1 );
        t0 = MPI_Wtime();
        capped.build( positions, n );
        const double t_capped = MPI_Wtime() - t0; // s
        const long long limited8 =
            limited_leaves( capped, C1_FIXTURE_MAX_DEPTH );
        limited8_last = limited8;

        std::printf( "[c1-depth] nprocs %d rank %d n_global %d n_local %d "
                     "cells %zu leaves %lld deepest %d occupied_depths %d "
                     "limited_at_19 %lld limited_at_8 %lld "
                     "build_s_19 %.3f build_s_8 %.3f\n",
                     nprocs, rank, num_global, n, deep.cells().size(), leaves,
                     deepest, n_occupied, limited19, limited8, t_deep,
                     t_capped );
        std::fflush( stdout );

        // The cell list is global, so every rank must read the same tree.
        int mm[2] = { deepest, -deepest };
        MPI_Allreduce( MPI_IN_PLACE, mm, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
        EXPECT_EQ( mm[0], -mm[1] ) << "deepest depth differs across ranks";
        // A parent is occupied wherever a child is, so depths are contiguous.
        EXPECT_EQ( n_occupied, deepest + 1 );
        EXPECT_LT( deepest, C1_MORTON_MAX_DEPTH )
            << "the sweep reached the Morton limit at N = " << num_global;
        EXPECT_EQ( limited19, 0 );
        EXPECT_EQ( limited8, predicted8 ) << "N = " << num_global;

        x.push_back( std::log2( static_cast<double>( num_global ) ) );
        y.push_back( n_occupied );
    }
    EXPECT_GT( limited8_last, 0 )
        << "no leaf was depth-limited at max_depth 8, so that count is vacuous";

    // Least squares: occupied = a + b log2(N), so N grows as base^depth with
    // base = 2^(1/b), and depth 19 (20 occupied depths) is reached at
    // log2(N) = (20 - a) / b.
    const double m = static_cast<double>( x.size() );
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for ( std::size_t i = 0; i < x.size(); ++i )
    {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    const double b = ( m * sxy - sx * sy ) / ( m * sxx - sx * sx );
    const double a = ( sy - b * sx ) / m;
    ASSERT_GT( b, 0.0 ) << "occupied depths did not grow with N";
    const double log2_n19 = ( C1_MORTON_MAX_DEPTH + 1 - a ) / b;
    std::printf( "[c1-depth-fit] nprocs %d rank %d points %d "
                 "occupied_depths = %.4f + %.4f log2(N) "
                 "base_per_level %.3f log2_N_at_depth_19 %.2f "
                 "N_at_depth_19 %.4e\n",
                 nprocs, rank, static_cast<int>( m ), a, b,
                 std::pow( 2.0, 1.0 / b ), log2_n19,
                 std::pow( 2.0, log2_n19 ) );
    std::fflush( stdout );
}

// The Morton limit: max_depth 19 constructs and builds; 20 throws from the
// constructor.
void testMortonDepthLimit()
{
    using namespace TreeBuilderTest;
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    const std::array<double, 6> tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };

    AoSoA_t particles( "particles", 0 );
    const int n = generate_two_scale_positions( particles, rank, nprocs );
    auto positions = Cabana::slice<Position>( particles );
    EXPECT_NO_THROW( {
        builder_type b( MPI_COMM_WORLD, 8, C1_MORTON_MAX_DEPTH, tol, 0.1 );
        b.build( positions, n );
    } );

    try
    {
        builder_type b( MPI_COMM_WORLD, 8, C1_MORTON_MAX_DEPTH + 1, tol, 0.1 );
        ADD_FAILURE() << "max_depth " << C1_MORTON_MAX_DEPTH + 1
                      << " did not throw";
    }
    catch ( const std::runtime_error& e )
    {
        std::printf( "[c1-fail] max_depth %d: %s\n", C1_MORTON_MAX_DEPTH + 1,
                     e.what() );
        std::fflush( stdout );
    }
}

//---------------------------------------------------------------------------//
// T2 of tasks/cheap-maintain.md: complete octants.
//---------------------------------------------------------------------------//
namespace CompleteOctantsTest
{
using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
using TreeBuilderTest::AoSoA_t;

// The two draws both tests build on: the clustered uniform draw at 2000 per
// rank, ncrit 32, and T1's two-scale draw (1200 in total), ncrit 8. Each
// returns the local particle count.
int draw( int which, AoSoA_t& particles, int rank, int nprocs )
{
    using namespace TreeBuilderTest;
    if ( which == 0 )
    {
        generate_test_particles( particles, 2000, rank );
        return 2000;
    }
    return generate_two_scale_positions( particles, rank, nprocs );
}
int draw_ncrit( int which ) { return which == 0 ? 32 : 8; }
const std::array<double, 6> draw_tol{ 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
} // namespace CompleteOctantsTest

// With complete_octants: every internal cell has exactly its 8 children,
// every non-root cell's parent is internal, the leaves' cubes tile the root
// cube (volumes sum to it, and a root descent reaches a containing leaf for
// 1e4 random points in the root cube), leaf counts sum to the global
// particle count, every particle sits in a leaf, and empty leaves exist.
void testCompleteOctantsTile()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    for ( int which = 0; which < 2; ++which )
    {
        AoSoA_t particles( "particles", 0 );
        const int n = draw( which, particles, rank, nprocs );
        auto positions = Cabana::slice<Position>( particles );

        builder_type builder( MPI_COMM_WORLD, draw_ncrit( which ), 10,
                              draw_tol, 0.1, false, TREE_BALANCE_OFF, true );
        EXPECT_TRUE( builder.complete_octants() );
        builder.build( positions, n );
        const auto& cells = builder.cells();

        std::unordered_map<MortonKey, int> lookup;
        for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
            lookup[cells[i].key] = i;
        ASSERT_EQ( lookup.size(), cells.size() ) << "draw " << which;
        ASSERT_EQ( lookup.count( ROOT_KEY ), 1u ) << "draw " << which;

        int max_d = 0;
        for ( const auto& c : cells )
            max_d = std::max( max_d, c.depth );

        long long n_global = 0;
        int n_empty = 0, n_internal = 0, bad_children = 0, bad_parent = 0;
        uint64_t vol_units = 0; // leaf volumes in units of a depth-max_d cube
        double vol = 0.0;
        for ( const auto& c : cells )
        {
            if ( c.key != ROOT_KEY )
            {
                auto p = lookup.find( parent_key( c.key ) );
                if ( p == lookup.end() || cells[p->second].is_leaf )
                    ++bad_parent;
            }
            if ( c.is_leaf )
            {
                n_global += c.global_count;
                n_empty += ( c.global_count == 0 );
                vol_units += uint64_t( 1 ) << ( 3 * ( max_d - c.depth ) );
                vol += 8.0 * c.half_width * c.half_width * c.half_width;
            }
            else
            {
                ++n_internal;
                int nchild = 0;
                for ( int oct = 0; oct < 8; ++oct )
                    nchild += static_cast<int>(
                        lookup.count( child_key( c.key, oct ) ) );
                bad_children += ( nchild != 8 );
            }
        }
        const double root_hw = builder.root_half_width();
        const double root_vol = 8.0 * root_hw * root_hw * root_hw;

        long long n_local = n, n_expect = 0;
        MPI_Allreduce( &n_local, &n_expect, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );

        EXPECT_GT( n_internal, 0 ) << "draw " << which;
        EXPECT_EQ( bad_children, 0 ) << "draw " << which;
        EXPECT_EQ( bad_parent, 0 ) << "draw " << which;
        EXPECT_EQ( vol_units, uint64_t( 1 ) << ( 3 * max_d ) )
            << "draw " << which;
        EXPECT_NEAR( vol / root_vol, 1.0, 1e-12 ) << "draw " << which;
        EXPECT_EQ( n_global, n_expect ) << "draw " << which;
        EXPECT_GT( n_empty, 0 ) << "draw " << which;

        auto h_keys = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), builder.particle_keys() );
        EXPECT_EQ( count_particles_in_leaves( cells, h_keys, n ), 0 )
            << "draw " << which;

        // Descent from the root, by build()'s octant rule, for points drawn
        // the same on every rank.
        const auto& root = cells[lookup.at( ROOT_KEY )];
        std::mt19937 gen( 2024 + which );
        std::uniform_real_distribution<double> u( -1.0, 1.0 );
        int missing = 0, outside = 0;
        for ( int s = 0; s < 10000; ++s )
        {
            double p[3];
            for ( int d = 0; d < 3; ++d )
                p[d] = root.center[d] + u( gen ) * root_hw;
            int idx = lookup.at( ROOT_KEY );
            while ( !cells[idx].is_leaf )
            {
                const auto& c = cells[idx];
                const int oct = builder_type::which_octant(
                    p[0], p[1], p[2], c.center[0], c.center[1], c.center[2] );
                auto it = lookup.find( child_key( c.key, oct ) );
                if ( it == lookup.end() )
                {
                    idx = -1;
                    break;
                }
                idx = it->second;
            }
            if ( idx < 0 )
            {
                ++missing;
                continue;
            }
            const auto& leaf = cells[idx];
            for ( int d = 0; d < 3; ++d )
                if ( std::abs( p[d] - leaf.center[d] ) > leaf.half_width )
                {
                    ++outside;
                    break;
                }
        }
        EXPECT_EQ( missing, 0 ) << "draw " << which;
        EXPECT_EQ( outside, 0 ) << "draw " << which;

        if ( rank == 0 )
            std::printf( "[t2-tile] draw %d np %d: cells %zu internal %d "
                         "leaves %d empty %d max_depth %d\n",
                         which, nprocs, cells.size(), n_internal,
                         static_cast<int>( cells.size() ) - n_internal,
                         n_empty, max_d );
    }
    std::fflush( stdout );
}

// The off direction. Without complete_octants the cell list has no empty
// cell: a builder with the parameter omitted gives a list identical (key, order,
// every field) to one with explicit false, and the same particle keys. The
// complete tree's occupied cells are the incomplete tree's cells key for
// key with identical fields; each of its other cells is an empty leaf whose
// parent is internal in the incomplete tree. Particles sit in the same
// leaves in both.
void testCompleteOctantsOffDirection()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const auto same_cell = []( const CellInfo& a, const CellInfo& b )
    {
        return a.key == b.key && a.depth == b.depth &&
               a.is_leaf == b.is_leaf && a.global_count == b.global_count &&
               a.half_width == b.half_width && a.center[0] == b.center[0] &&
               a.center[1] == b.center[1] && a.center[2] == b.center[2];
    };

    for ( int which = 0; which < 2; ++which )
    {
        AoSoA_t particles( "particles", 0 );
        const int n = draw( which, particles, rank, nprocs );
        auto positions = Cabana::slice<Position>( particles );
        const int ncrit = draw_ncrit( which );

        builder_type omitted( MPI_COMM_WORLD, ncrit, 10, draw_tol, 0.1 );
        builder_type off( MPI_COMM_WORLD, ncrit, 10, draw_tol, 0.1, false,
                          TREE_BALANCE_OFF, false );
        builder_type on( MPI_COMM_WORLD, ncrit, 10, draw_tol, 0.1, false,
                         TREE_BALANCE_OFF, true );
        EXPECT_FALSE( omitted.complete_octants() );
        omitted.build( positions, n );
        off.build( positions, n );
        on.build( positions, n );

        const auto& co = omitted.cells();
        const auto& cf = off.cells();
        const auto& cn = on.cells();

        ASSERT_EQ( co.size(), cf.size() ) << "draw " << which;
        int differ = 0;
        for ( std::size_t i = 0; i < co.size(); ++i )
            differ += !same_cell( co[i], cf[i] );
        EXPECT_EQ( differ, 0 ) << "draw " << which;

        std::unordered_map<MortonKey, int> off_lookup;
        for ( int i = 0; i < static_cast<int>( cf.size() ); ++i )
        {
            off_lookup[cf[i].key] = i;
            EXPECT_GT( cf[i].global_count, 0 )
                << "draw " << which << ": empty cell without complete_octants";
        }

        int occupied = 0, occupied_differ = 0, bad_empty = 0;
        for ( const auto& c : cn )
        {
            if ( c.global_count > 0 )
            {
                ++occupied;
                auto it = off_lookup.find( c.key );
                if ( it == off_lookup.end() || !same_cell( c, cf[it->second] ) )
                    ++occupied_differ;
                continue;
            }
            auto p = off_lookup.find( parent_key( c.key ) );
            if ( !c.is_leaf || c.key == ROOT_KEY || p == off_lookup.end() ||
                 cf[p->second].is_leaf || off_lookup.count( c.key ) )
                ++bad_empty;
        }
        EXPECT_EQ( occupied, static_cast<int>( cf.size() ) ) << "draw " << which;
        EXPECT_EQ( occupied_differ, 0 ) << "draw " << which;
        EXPECT_EQ( bad_empty, 0 ) << "draw " << which;
        EXPECT_GT( cn.size(), cf.size() ) << "draw " << which;

        auto k_omitted = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), omitted.particle_keys() );
        auto k_off = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), off.particle_keys() );
        auto k_on = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), on.particle_keys() );
        int key_differ_off = 0, key_differ_on = 0;
        for ( int i = 0; i < n; ++i )
        {
            key_differ_off += ( k_omitted( i ) != k_off( i ) );
            key_differ_on += ( k_off( i ) != k_on( i ) );
        }
        EXPECT_EQ( key_differ_off, 0 ) << "draw " << which;
        EXPECT_EQ( key_differ_on, 0 ) << "draw " << which;

        if ( rank == 0 )
            std::printf( "[t2-off] draw %d np %d: cells off %zu on %zu "
                         "(occupied %d)\n",
                         which, nprocs, cf.size(), cn.size(), occupied );
    }
    std::fflush( stdout );
}

// Balancing with complete octants, tree_balance_max_level_delta 1, on both
// draws (draw 1 at max_depth 8, where the balance is known to refine).
// On: the balance refines at least one leaf on draw 1, leaves none stuck,
// every internal cell has exactly its 8 children, every non-root cell's
// parent is internal, the leaves tile the root cube (volumes in units of
// the deepest cube, and a root descent for 1e4 random points), leaf counts
// sum to the global particle count, every particle sits in a leaf, and an
// unmoved rebin finds no stray. Off: a builder with complete_octants
// omitted and one with explicit false give the same balanced list (key,
// order, every field) and particle keys, and no cell of it is empty.
void testCompleteOctantsBalance()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const auto same_cell = []( const CellInfo& a, const CellInfo& b )
    {
        return a.key == b.key && a.depth == b.depth &&
               a.is_leaf == b.is_leaf && a.global_count == b.global_count &&
               a.half_width == b.half_width && a.center[0] == b.center[0] &&
               a.center[1] == b.center[1] && a.center[2] == b.center[2];
    };

    for ( int which = 0; which < 2; ++which )
    {
        AoSoA_t particles( "particles", 0 );
        const int n = draw( which, particles, rank, nprocs );
        auto positions = Cabana::slice<Position>( particles );
        const int ncrit = draw_ncrit( which );
        const int max_depth = which == 0 ? 10 : 8;

        // ---- On ----
        builder_type on( MPI_COMM_WORLD, ncrit, max_depth, draw_tol, 0.1,
                         false, 1, true );
        on.build( positions, n );
        const TreeBalanceStats st = on.balance_stats();
        if ( which == 1 )
            EXPECT_GT( st.cells_added, 0 ) << "draw 1: balance refined nothing";
        EXPECT_EQ( st.stuck, 0 ) << "draw " << which;
        const auto& cells = on.cells();

        std::unordered_map<MortonKey, int> lookup;
        for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
            lookup[cells[i].key] = i;
        ASSERT_EQ( lookup.size(), cells.size() ) << "draw " << which;
        ASSERT_EQ( lookup.count( ROOT_KEY ), 1u ) << "draw " << which;

        int max_d = 0;
        for ( const auto& c : cells )
            max_d = std::max( max_d, c.depth );

        long long n_global = 0;
        int n_empty = 0, n_internal = 0, bad_children = 0, bad_parent = 0;
        uint64_t vol_units = 0;
        for ( const auto& c : cells )
        {
            if ( c.key != ROOT_KEY )
            {
                auto p = lookup.find( parent_key( c.key ) );
                if ( p == lookup.end() || cells[p->second].is_leaf )
                    ++bad_parent;
            }
            if ( c.is_leaf )
            {
                n_global += c.global_count;
                n_empty += ( c.global_count == 0 );
                vol_units += uint64_t( 1 ) << ( 3 * ( max_d - c.depth ) );
            }
            else
            {
                ++n_internal;
                int nchild = 0;
                for ( int oct = 0; oct < 8; ++oct )
                    nchild += static_cast<int>(
                        lookup.count( child_key( c.key, oct ) ) );
                bad_children += ( nchild != 8 );
            }
        }
        long long n_local = n, n_expect = 0;
        MPI_Allreduce( &n_local, &n_expect, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        EXPECT_EQ( bad_children, 0 ) << "draw " << which;
        EXPECT_EQ( bad_parent, 0 ) << "draw " << which;
        EXPECT_EQ( vol_units, uint64_t( 1 ) << ( 3 * max_d ) )
            << "draw " << which;
        EXPECT_EQ( n_global, n_expect ) << "draw " << which;
        {
            auto h_keys = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), on.particle_keys() );
            EXPECT_EQ( count_particles_in_leaves( cells, h_keys, n ), 0 )
                << "draw " << which;
        }

        const double root_hw = on.root_half_width();
        const auto& root = cells[lookup.at( ROOT_KEY )];
        std::mt19937 gen( 2024 + which );
        std::uniform_real_distribution<double> u( -1.0, 1.0 );
        int missing = 0, outside = 0;
        for ( int s = 0; s < 10000; ++s )
        {
            double p[3];
            for ( int d = 0; d < 3; ++d )
                p[d] = root.center[d] + u( gen ) * root_hw;
            int idx = lookup.at( ROOT_KEY );
            while ( idx >= 0 && !cells[idx].is_leaf )
            {
                const auto& c = cells[idx];
                const int oct = builder_type::which_octant(
                    p[0], p[1], p[2], c.center[0], c.center[1], c.center[2] );
                auto it = lookup.find( child_key( c.key, oct ) );
                idx = it == lookup.end() ? -1 : it->second;
            }
            if ( idx < 0 )
            {
                ++missing;
                continue;
            }
            for ( int d = 0; d < 3; ++d )
                if ( std::abs( p[d] - cells[idx].center[d] ) >
                     cells[idx].half_width )
                {
                    ++outside;
                    break;
                }
        }
        EXPECT_EQ( missing, 0 ) << "draw " << which;
        EXPECT_EQ( outside, 0 ) << "draw " << which;

        const RebinResult rb = on.rebin( positions, n );
        EXPECT_EQ( rb.strays, 0 ) << "draw " << which;

        // ---- Off ----
        builder_type omitted( MPI_COMM_WORLD, ncrit, max_depth, draw_tol, 0.1,
                              false, 1 );
        builder_type off( MPI_COMM_WORLD, ncrit, max_depth, draw_tol, 0.1,
                          false, 1, false );
        omitted.build( positions, n );
        off.build( positions, n );
        const auto& co = omitted.cells();
        const auto& cf = off.cells();
        ASSERT_EQ( co.size(), cf.size() ) << "draw " << which;
        int differ = 0, off_empty = 0;
        for ( std::size_t i = 0; i < co.size(); ++i )
        {
            differ += !same_cell( co[i], cf[i] );
            off_empty += ( cf[i].global_count == 0 );
        }
        EXPECT_EQ( differ, 0 ) << "draw " << which;
        EXPECT_EQ( off_empty, 0 ) << "draw " << which;
        if ( which == 1 )
            EXPECT_GT( off.balance_stats().cells_added, 0 )
                << "draw 1: balance refined nothing without complete_octants";
        auto k_omitted = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), omitted.particle_keys() );
        auto k_off = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), off.particle_keys() );
        int key_differ = 0;
        for ( int i = 0; i < n; ++i )
            key_differ += ( k_omitted( i ) != k_off( i ) );
        EXPECT_EQ( key_differ, 0 ) << "draw " << which;

        if ( rank == 0 )
            std::printf( "[t5-balance] draw %d np %d: on cells %zu internal %d "
                         "empty %d added %lld passes %d max_depth %d | off "
                         "cells %zu added %lld\n",
                         which, nprocs, cells.size(), n_internal, n_empty,
                         st.cells_added, st.passes, max_d, cf.size(),
                         off.balance_stats().cells_added );
    }
    std::fflush( stdout );
}

//---------------------------------------------------------------------------//
// T4 of tasks/cheap-maintain.md: TreeBuilder::rebin.
//---------------------------------------------------------------------------//
namespace RebinTest
{
using CompleteOctantsTest::builder_type;
using TreeBuilderTest::AoSoA_ht;
using TreeBuilderTest::AoSoA_t;

// A host descent of every local particle over the cell list by
// which_octant, independent of rebin()'s device tables. keys holds each
// particle's leaf key (ROOT_KEY for a stray); counts and strays are
// all-reduced; max_leaf is the largest leaf count.
struct BruteForce
{
    std::vector<MortonKey> keys;
    std::vector<int> counts;
    long long strays = 0;
    int max_leaf = 0;
};

BruteForce brute_force( const std::vector<CellInfo>& cells,
                        const AoSoA_t& particles, int n )
{
    std::unordered_map<MortonKey, int> lookup;
    for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
        lookup[cells[i].key] = i;
    AoSoA_ht h( "h_particles", n );
    Cabana::deep_copy( h, particles );
    auto p = Cabana::slice<TreeBuilderTest::Position>( h );

    BruteForce bf;
    bf.keys.assign( n, ROOT_KEY );
    std::vector<int> local( cells.size(), 0 );
    long long local_strays = 0;
    const auto root_it = lookup.find( ROOT_KEY );
    for ( int i = 0; i < n; ++i )
    {
        const double x[3] = { p( i, 0 ), p( i, 1 ), p( i, 2 ) };
        int idx = root_it == lookup.end() ? -1 : root_it->second;
        if ( idx >= 0 )
        {
            const auto& r = cells[idx];
            for ( int d = 0; d < 3; ++d )
                if ( x[d] < r.center[d] - r.half_width ||
                     x[d] > r.center[d] + r.half_width )
                    idx = -1;
        }
        while ( idx >= 0 && !cells[idx].is_leaf )
        {
            const auto& c = cells[idx];
            const int oct = builder_type::which_octant(
                x[0], x[1], x[2], c.center[0], c.center[1], c.center[2] );
            auto it = lookup.find( child_key( c.key, oct ) );
            idx = it == lookup.end() ? -1 : it->second;
        }
        if ( idx < 0 )
        {
            ++local_strays;
            continue;
        }
        bf.keys[i] = cells[idx].key;
        ++local[idx];
    }
    bf.counts.resize( cells.size() );
    MPI_Allreduce( local.data(), bf.counts.data(),
                   static_cast<int>( cells.size() ), MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local_strays, &bf.strays, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    for ( std::size_t c = 0; c < cells.size(); ++c )
        if ( cells[c].is_leaf )
            bf.max_leaf = std::max( bf.max_leaf, bf.counts[c] );
    return bf;
}

// Leaves whose global_count differs from the brute-force count, and local
// particles whose key differs from the brute-force key.
void compare_to_brute_force( const builder_type& b, const BruteForce& bf,
                             int n, int& count_differ, int& key_differ )
{
    const auto& cells = b.cells();
    count_differ = 0;
    for ( std::size_t c = 0; c < cells.size(); ++c )
        if ( cells[c].is_leaf )
            count_differ += ( cells[c].global_count != bf.counts[c] );
    Kokkos::View<MortonKey*, Kokkos::HostSpace> keys( "rebin_keys", n );
    Kokkos::deep_copy( keys, b.particle_keys() );
    key_differ = 0;
    for ( int i = 0; i < n; ++i )
        key_differ += ( keys( i ) != bf.keys[i] );
}

// Move every local particle by dist in a direction drawn per particle.
void displace_by( AoSoA_t& particles, int n, double dist, unsigned seed )
{
    AoSoA_ht h( "h_particles", n );
    Cabana::deep_copy( h, particles );
    auto p = Cabana::slice<TreeBuilderTest::Position>( h );
    std::mt19937 gen( seed );
    std::normal_distribution<double> g( 0.0, 1.0 );
    for ( int i = 0; i < n; ++i )
    {
        double v[3] = { g( gen ), g( gen ), g( gen ) };
        const double norm =
            std::sqrt( v[0] * v[0] + v[1] * v[1] + v[2] * v[2] );
        for ( int d = 0; d < 3; ++d )
            p( i, d ) += dist * v[d] / norm;
    }
    Cabana::deep_copy( particles, h );
}

int sum_over_ranks( int v )
{
    int s = 0;
    MPI_Allreduce( &v, &s, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    return s;
}
} // namespace RebinTest

// Unmoved: rebin() on the positions build() saw reproduces build()'s
// particle keys element for element and every cell's global_count, with no
// strays and build()'s largest leaf count, with and without complete octants.
void testRebinUnmoved()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;
    using namespace RebinTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    for ( int which = 0; which < 2; ++which )
        for ( int complete = 0; complete < 2; ++complete )
        {
            AoSoA_t particles( "particles", 0 );
            const int n = draw( which, particles, rank, nprocs );
            auto positions = Cabana::slice<Position>( particles );

            builder_type b( MPI_COMM_WORLD, draw_ncrit( which ), 10, draw_tol,
                            0.1, false, TREE_BALANCE_OFF, complete == 1 );
            b.build( positions, n );
            const std::vector<CellInfo> built = b.cells();
            Kokkos::View<MortonKey*, Kokkos::HostSpace> built_keys(
                "built_keys", n );
            Kokkos::deep_copy( built_keys, b.particle_keys() );
            int build_max = 0;
            for ( const auto& c : built )
                if ( c.is_leaf )
                    build_max = std::max( build_max, c.global_count );

            const RebinResult r = b.rebin( positions, n );

            const auto& cells = b.cells();
            ASSERT_EQ( cells.size(), built.size() );
            int cell_differ = 0;
            for ( std::size_t c = 0; c < cells.size(); ++c )
                cell_differ += cells[c].key != built[c].key ||
                               cells[c].global_count != built[c].global_count;
            ASSERT_EQ( static_cast<int>( b.particle_keys().extent( 0 ) ), n );
            Kokkos::View<MortonKey*, Kokkos::HostSpace> keys( "keys", n );
            Kokkos::deep_copy( keys, b.particle_keys() );
            int key_differ = 0;
            for ( int i = 0; i < n; ++i )
                key_differ += ( keys( i ) != built_keys( i ) );

            const BruteForce bf = brute_force( cells, particles, n );

            EXPECT_EQ( key_differ, 0 ) << "draw " << which << " complete "
                                       << complete;
            EXPECT_EQ( cell_differ, 0 ) << "draw " << which << " complete "
                                        << complete;
            EXPECT_EQ( r.strays, 0 ) << "draw " << which << " complete "
                                     << complete;
            EXPECT_EQ( r.max_leaf_count, build_max )
                << "draw " << which << " complete " << complete;
            EXPECT_EQ( r.max_leaf_count, bf.max_leaf )
                << "draw " << which << " complete " << complete;

            const int key_differ_g = sum_over_ranks( key_differ );
            const int cell_differ_g = sum_over_ranks( cell_differ );
            if ( rank == 0 )
                std::printf( "[t4-rebin] unmoved draw %d complete %d np %d: "
                             "cells %zu strays %lld max_leaf_count %d "
                             "build_max %d brute_max %d key_differ %d "
                             "cell_differ %d\n",
                             which, complete, nprocs, cells.size(), r.strays,
                             r.max_leaf_count, build_max, bf.max_leaf,
                             key_differ_g, cell_differ_g );
        }
    std::fflush( stdout );
}

// Root rounding: with zero bounding-box tolerance, x spanning
// [lo, hi] = [0.49543508709194095, 0.9449261518806791] gives c - h > lo in
// bare double, but compute_global_bounding_box pads each face by 1e-10 of the
// width, so rebin() on the positions build() saw bins both extremes: no
// strays, and no particle keeps ROOT_KEY.
void testRebinRootRounding()
{
    using namespace TreeBuilderTest;
    using builder_type = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    const double lo = 0.49543508709194095;
    const double hi = 0.9449261518806791;
    ASSERT_GT( 0.5 * ( lo + hi ) - 0.5 * ( hi - lo ), lo );

    const int n = rank == 0 ? 64 : 0;
    AoSoA_ht particles_h( "particles_h", n );
    auto h_pos = Cabana::slice<Position>( particles_h );
    for ( int i = 0; i < n; ++i )
    {
        const double t = static_cast<double>( i ) / ( n - 1 );
        h_pos( i, 0 ) = i == n - 1 ? hi : lo + t * ( hi - lo );
        h_pos( i, 1 ) = 0.6 + 0.2 * t;
        h_pos( i, 2 ) = 0.8 - 0.2 * t;
    }
    AoSoA_t particles( "particles", n );
    Cabana::deep_copy( particles, particles_h );
    auto positions = Cabana::slice<Position>( particles );

    const std::array<double, 6> zero_tol{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    builder_type b( MPI_COMM_WORLD, 8, 10, zero_tol );
    b.build( positions, n );
    const RebinResult r = b.rebin( positions, n );

    EXPECT_EQ( r.strays, 0 );
    if ( n > 0 )
    {
        Kokkos::View<MortonKey*, Kokkos::HostSpace> keys( "keys", n );
        Kokkos::deep_copy( keys, b.particle_keys() );
        EXPECT_NE( keys( 0 ), ROOT_KEY );
        EXPECT_NE( keys( n - 1 ), ROOT_KEY );
        int root_keyed = 0;
        for ( int i = 0; i < n; ++i )
            root_keyed += keys( i ) == ROOT_KEY;
        EXPECT_EQ( root_keyed, 0 );
    }
}

// Displaced, with complete octants: every particle moves by 0.1 of the
// finest leaf's width in a per-particle direction. No particle strays, and
// rebin() agrees with a host brute-force descent on every key, every leaf
// count and the largest leaf count.
void testRebinDisplaced()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;
    using namespace RebinTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    for ( int which = 0; which < 2; ++which )
    {
        AoSoA_t particles( "particles", 0 );
        const int n = draw( which, particles, rank, nprocs );
        auto positions = Cabana::slice<Position>( particles );

        builder_type b( MPI_COMM_WORLD, draw_ncrit( which ), 10, draw_tol, 0.1,
                        false, TREE_BALANCE_OFF, true );
        b.build( positions, n );
        Kokkos::View<MortonKey*, Kokkos::HostSpace> built_keys( "built_keys",
                                                                n );
        Kokkos::deep_copy( built_keys, b.particle_keys() );
        double finest = b.root_half_width() * 2.0;
        for ( const auto& c : b.cells() )
            if ( c.is_leaf )
                finest = std::min( finest, 2.0 * c.half_width );

        displace_by( particles, n, 0.1 * finest,
                     4242u + 7919u * static_cast<unsigned>( rank ) +
                         static_cast<unsigned>( which ) );
        positions = Cabana::slice<Position>( particles );

        const RebinResult r = b.rebin( positions, n );
        const BruteForce bf = brute_force( b.cells(), particles, n );
        int count_differ = 0, key_differ = 0;
        compare_to_brute_force( b, bf, n, count_differ, key_differ );

        Kokkos::View<MortonKey*, Kokkos::HostSpace> keys( "keys", n );
        Kokkos::deep_copy( keys, b.particle_keys() );
        int changed_leaf = 0;
        for ( int i = 0; i < n; ++i )
            changed_leaf += ( keys( i ) != built_keys( i ) );

        long long n_local = n, n_global = 0;
        MPI_Allreduce( &n_local, &n_global, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        const auto& root = b.cells().front();

        EXPECT_EQ( r.strays, 0 ) << "draw " << which;
        EXPECT_EQ( bf.strays, 0 ) << "draw " << which;
        EXPECT_EQ( r.max_leaf_count, bf.max_leaf ) << "draw " << which;
        EXPECT_EQ( count_differ, 0 ) << "draw " << which;
        EXPECT_EQ( key_differ, 0 ) << "draw " << which;
        EXPECT_EQ( root.key, ROOT_KEY );
        EXPECT_EQ( static_cast<long long>( root.global_count ), n_global )
            << "draw " << which;

        const int changed_leaf_g = sum_over_ranks( changed_leaf );
        if ( rank == 0 )
            std::printf( "[t4-rebin] displaced draw %d complete 1 np %d: "
                         "dist %.3e changed_leaf %d strays %lld "
                         "max_leaf_count %d brute_max %d\n",
                         which, nprocs, 0.1 * finest, changed_leaf_g, r.strays,
                         r.max_leaf_count, bf.max_leaf );
    }
    std::fflush( stdout );
}

// The failure direction, without complete octants: every rank moves its
// local particle 0 to the centre of the missing child of the first internal
// cell (in key order) that has one. Exactly those nprocs particles stray,
// their keys are ROOT_KEY, and the rest match the brute-force descent.
void testRebinStrays()
{
    using namespace TreeBuilderTest;
    using namespace CompleteOctantsTest;
    using namespace RebinTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    for ( int which = 0; which < 2; ++which )
    {
        AoSoA_t particles( "particles", 0 );
        const int n = draw( which, particles, rank, nprocs );
        ASSERT_GT( n, 0 );
        auto positions = Cabana::slice<Position>( particles );

        builder_type b( MPI_COMM_WORLD, draw_ncrit( which ), 10, draw_tol, 0.1,
                        false, TREE_BALANCE_OFF, false );
        b.build( positions, n );
        const auto& cells = b.cells();

        std::unordered_map<MortonKey, int> lookup;
        for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
            lookup[cells[i].key] = i;
        int parent = -1, missing_oct = -1;
        for ( int i = 0; i < static_cast<int>( cells.size() ) && parent < 0;
              ++i )
        {
            if ( cells[i].is_leaf )
                continue;
            for ( int oct = 0; oct < 8; ++oct )
                if ( !lookup.count( child_key( cells[i].key, oct ) ) )
                {
                    parent = i;
                    missing_oct = oct;
                    break;
                }
        }
        ASSERT_GE( parent, 0 ) << "draw " << which << ": no pruned octant";

        double target[3];
        const auto& pc = cells[parent];
        builder_type::child_center( pc.center[0], pc.center[1], pc.center[2],
                                    pc.half_width, missing_oct, target[0],
                                    target[1], target[2] );
        {
            AoSoA_ht h( "h_particles", n );
            Cabana::deep_copy( h, particles );
            auto p = Cabana::slice<Position>( h );
            for ( int d = 0; d < 3; ++d )
                p( 0, d ) = target[d];
            Cabana::deep_copy( particles, h );
        }
        positions = Cabana::slice<Position>( particles );

        const RebinResult r = b.rebin( positions, n );
        const BruteForce bf = brute_force( b.cells(), particles, n );
        int count_differ = 0, key_differ = 0;
        compare_to_brute_force( b, bf, n, count_differ, key_differ );
        Kokkos::View<MortonKey*, Kokkos::HostSpace> keys( "keys", n );
        Kokkos::deep_copy( keys, b.particle_keys() );

        EXPECT_EQ( r.strays, static_cast<long long>( nprocs ) )
            << "draw " << which;
        EXPECT_EQ( bf.strays, static_cast<long long>( nprocs ) )
            << "draw " << which;
        EXPECT_EQ( keys( 0 ), ROOT_KEY ) << "draw " << which;
        EXPECT_EQ( r.max_leaf_count, bf.max_leaf ) << "draw " << which;
        EXPECT_EQ( count_differ, 0 ) << "draw " << which;
        EXPECT_EQ( key_differ, 0 ) << "draw " << which;

        if ( rank == 0 )
            std::printf( "[t4-rebin] strays draw %d complete 0 np %d: "
                         "pruned child %llu strays %lld max_leaf_count %d "
                         "brute_max %d\n",
                         which, nprocs,
                         static_cast<unsigned long long>(
                             child_key( pc.key, missing_oct ) ),
                         r.strays, r.max_leaf_count, bf.max_leaf );
    }
    std::fflush( stdout );
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( TreeBuilder, testIncrementalUpdates )
{
    testTreeBuilder( 10000, 128, 15, std::array<double, 6>{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, 0.1, 20 );
}

TEST( TreeBuilder, testSmallTree ) { testTreeBuilder( 500, 32, 10, std::array<double, 6>{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, 0.1, 10 ); }

TEST( TreeBuilder, quantizedRootHalfWidth ) { testQuantizedRootHalfWidth(); }

TEST( TreeBuilder, balanceKnobRejectsBelowOne ) { testBalanceKnobRejectsBelowOne(); }

TEST( TreeBuilder, balancePassBoundAndDepthReport ) { testBalancePassBoundAndDepthReport(); }

TEST( TreeBuilder, depthHeadroom ) { testDepthHeadroom(); }

TEST( TreeBuilder, mortonDepthLimit ) { testMortonDepthLimit(); }

TEST( TreeBuilder, completeOctantsTile ) { testCompleteOctantsTile(); }

TEST( TreeBuilder, completeOctantsOffDirection ) { testCompleteOctantsOffDirection(); }

TEST( TreeBuilder, completeOctantsBalance ) { testCompleteOctantsBalance(); }

TEST( TreeBuilder, rebinUnmoved ) { testRebinUnmoved(); }

TEST( TreeBuilder, rebinRootRounding ) { testRebinRootRounding(); }

TEST( TreeBuilder, rebinDisplaced ) { testRebinDisplaced(); }

TEST( TreeBuilder, rebinStrays ) { testRebinStrays(); }

//---------------------------------------------------------------------------//

} // end namespace Test
