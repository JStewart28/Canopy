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

#include "Canopy_CommunicationPlan.hpp"
#include "Canopy_LaplaceKernel.hpp"
#include "Canopy_P2P.hpp"
#include "Canopy_TreeBuilder.hpp"
#include "Canopy_TreePartitioner.hpp"

#include "CanopyTest_Common.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace P2PTest
{

enum FieldIdx
{
    Position = 0,
    Charge = 1
};

static constexpr int P_ORDER = 4;

// Charges are double[N]; with N = 1 the charge slice has shape (n, 1).
template <int N>
using AoSoA_t =
    Cabana::AoSoA<Cabana::MemberTypes<double[3], double[N]>, TEST_MEMSPACE>;

// The P2P setup pipeline on `particles`: build, partition and migrate,
// rebuild on the migrated particles, sort by leaf, build the communication
// plan and set up P2P. execute() zeroes the outputs and runs P2P.
template <int N>
struct Pipeline
{
    using P2P_t = P2P<TEST_MEMSPACE, TEST_EXECSPACE,
                      LaplaceKernel<double, P_ORDER, N>>;

    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder;
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner;
    CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE> comm_plan;
    P2P_t p2p;
    AoSoA_t<N>& particles;
    int num_local;
    typename P2P_t::potential_view_type potential;
    typename P2P_t::gradient_view_type gradient;

    Pipeline( AoSoA_t<N>& particles_in, int n_initial, int ncrit,
              int max_depth, double tolerance, int replication_depth )
        : builder( MPI_COMM_WORLD, ncrit, max_depth,
                   std::array<double, 6>{ tolerance, tolerance, tolerance,
                                          tolerance, tolerance, tolerance },
                   tolerance )
        , partitioner( MPI_COMM_WORLD, replication_depth )
        , comm_plan( MPI_COMM_WORLD )
        , p2p( MPI_COMM_WORLD )
        , particles( particles_in )
    {
        builder.build( Cabana::slice<Position>( particles ), n_initial );
        partitioner.partition( builder, particles, n_initial );
        num_local = partitioner.num_local_particles();
        builder.build( Cabana::slice<Position>( particles ), num_local );
        partitioner.sort_particles_by_leaf( builder, particles );
        comm_plan.build( builder.cells(), partitioner.cell_owner_map(),
                         replication_depth );
        p2p.setup( builder, partitioner, comm_plan );
        potential = typename P2P_t::potential_view_type( "pot", num_local );
        gradient = typename P2P_t::gradient_view_type( "grad", num_local );
    }

    void execute( bool compute_gradient )
    {
        Kokkos::deep_copy( potential, 0.0 );
        Kokkos::deep_copy( gradient, 0.0 );
        p2p.execute( Cabana::slice<Position>( particles ),
                     Cabana::slice<Charge>( particles ), potential, gradient,
                     compute_gradient );
    }
};

} // namespace P2PTest

//---------------------------------------------------------------------------//
/**
 * Verify that all-zero particle charges produce all-zero potential and
 * gradient across every local particle.
 */
void testP2PZeroChargesGiveZeroPotential( int num_particles_per_rank, int ncrit,
                                          int max_depth, double tolerance,
                                          int replication_depth )
{
    using namespace P2PTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    std::mt19937 gen( 42 + rank );
    std::uniform_real_distribution<double> pos_dist( 0.0, 1.0 );
    AoSoA_t<1> particles( "particles", num_particles_per_rank );
    CanopyTest::fill_particles( particles, num_particles_per_rank,
                                [&]( auto& h, int i )
                                {
                                    auto hp = Cabana::slice<Position>( h );
                                    for ( int d = 0; d < 3; ++d )
                                        hp( i, d ) = pos_dist( gen );
                                    Cabana::slice<Charge>( h )( i, 0 ) = 0.0;
                                } );

    Pipeline<1> pipe( particles, num_particles_per_rank, ncrit, max_depth,
                      tolerance, replication_depth );
    pipe.execute( true );

    auto h_pot = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      pipe.potential );
    auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       pipe.gradient );

    for ( int i = 0; i < pipe.num_local; i++ )
    {
        EXPECT_EQ( h_pot( i, 0 ), 0.0 ) << "Non-zero potential at particle "
                                        << i << " with all-zero charges";
        EXPECT_EQ( h_grad( i, 0, 0 ), 0.0 )
            << "Non-zero gradient x at particle " << i;
        EXPECT_EQ( h_grad( i, 0, 1 ), 0.0 )
            << "Non-zero gradient y at particle " << i;
        EXPECT_EQ( h_grad( i, 0, 2 ), 0.0 )
            << "Non-zero gradient z at particle " << i;
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify that strictly positive charges produce at least one non-zero
 * potential value after execute().
 */
void testP2PPotentialNonzeroAfterExecution( int num_particles_per_rank,
                                            int ncrit, int max_depth,
                                            double tolerance,
                                            int replication_depth )
{
    using namespace P2PTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t<1> particles( "particles", num_particles_per_rank );
    CanopyTest::generate_uniform_charged<Position, Charge, 1>(
        particles, num_particles_per_rank, 7 + rank, 0.1, 1.0 );

    Pipeline<1> pipe( particles, num_particles_per_rank, ncrit, max_depth,
                      tolerance, replication_depth );
    pipe.execute( false );

    auto h_pot = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      pipe.potential );

    double max_abs = 0.0;
    for ( int i = 0; i < pipe.num_local; i++ )
        if ( std::abs( h_pot( i, 0 ) ) > max_abs )
            max_abs = std::abs( h_pot( i, 0 ) );

    double global_max = 0.0;
    MPI_Allreduce( &max_abs, &global_max, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );

    EXPECT_GT( global_max, 0.0 )
        << "All potentials are zero after P2P with non-zero charges";
}

//---------------------------------------------------------------------------//
/**
 * Verify that calling execute() twice with outputs zeroed before each call
 * produces bit-identical results.
 */
void testP2PIdempotentExecution( int num_particles_per_rank, int ncrit,
                                 int max_depth, double tolerance,
                                 int replication_depth )
{
    using namespace P2PTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t<1> particles( "particles", num_particles_per_rank );
    CanopyTest::generate_uniform_charged<Position, Charge, 1>(
        particles, num_particles_per_rank, 13 + rank, -1.0, 1.0 );

    Pipeline<1> pipe( particles, num_particles_per_rank, ncrit, max_depth,
                      tolerance, replication_depth );

    // create_mirror always allocates; create_mirror_view would alias the
    // outputs on a host memory space, and the comparison would be against
    // itself.
    pipe.execute( true );
    auto h_pot_first =
        Kokkos::create_mirror( Kokkos::HostSpace(), pipe.potential );
    auto h_grad_first =
        Kokkos::create_mirror( Kokkos::HostSpace(), pipe.gradient );
    Kokkos::deep_copy( h_pot_first, pipe.potential );
    Kokkos::deep_copy( h_grad_first, pipe.gradient );

    pipe.execute( true );
    auto h_pot_second = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), pipe.potential );
    auto h_grad_second = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), pipe.gradient );

    for ( int i = 0; i < pipe.num_local; i++ )
    {
        EXPECT_EQ( h_pot_first( i, 0 ), h_pot_second( i, 0 ) )
            << "Potential mismatch at particle " << i
            << " between first and second execute()";
        for ( int d = 0; d < 3; d++ )
            EXPECT_EQ( h_grad_first( i, 0, d ), h_grad_second( i, 0, d ) )
                << "Gradient[" << d << "] mismatch at particle " << i
                << " between first and second execute()";
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify exact potential and gradient values for a two-particle system.
 */
void testP2PTwoParticleExact()
{
    using namespace P2PTest;

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    if ( nprocs != 1 )
        return;

    const double d = 1.5;
    const double q0 = 2.0;
    const double q1 = -0.5;

    AoSoA_t<1> particles( "particles", 2 );
    CanopyTest::fill_particles( particles, 2,
                                [&]( auto& h, int i )
                                {
                                    auto hp = Cabana::slice<Position>( h );
                                    hp( i, 0 ) = i == 0 ? 0.0 : d;
                                    hp( i, 1 ) = 0.0;
                                    hp( i, 2 ) = 0.0;
                                    Cabana::slice<Charge>( h )( i, 0 ) =
                                        i == 0 ? q0 : q1;
                                } );

    Pipeline<1> pipe( particles, 2, 100, 6, 0.1, 2 );

    ASSERT_EQ( pipe.num_local, 2 )
        << "Expected 2 local particles on single rank";

    pipe.execute( true );

    auto h_pot = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      pipe.potential );
    auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       pipe.gradient );

    int idx0 = -1, idx1 = -1;
    const auto hp =
        CanopyTest::to_host_vector( Cabana::slice<Position>( particles ), 2 );
    for ( int i = 0; i < 2; i++ )
    {
        if ( hp[3 * i] < d * 0.5 )
            idx0 = i;
        else
            idx1 = i;
    }

    ASSERT_GE( idx0, 0 ) << "Could not locate particle 0 by position";
    ASSERT_GE( idx1, 0 ) << "Could not locate particle 1 by position";

    const double phi0_exact = q1 / d;
    const double phi1_exact = q0 / d;
    const double gx0_exact = q1 / ( d * d );
    const double gx1_exact = -q0 / ( d * d );

    EXPECT_NEAR( h_pot( idx0, 0 ), phi0_exact, 1.0e-14 )
        << "Potential at particle 0 incorrect";
    EXPECT_NEAR( h_pot( idx1, 0 ), phi1_exact, 1.0e-14 )
        << "Potential at particle 1 incorrect";

    EXPECT_NEAR( h_grad( idx0, 0, 0 ), gx0_exact, 1.0e-14 )
        << "Gradient x at particle 0 incorrect";
    EXPECT_NEAR( h_grad( idx0, 0, 1 ), 0.0, 1.0e-14 )
        << "Gradient y at particle 0 should be zero";
    EXPECT_NEAR( h_grad( idx0, 0, 2 ), 0.0, 1.0e-14 )
        << "Gradient z at particle 0 should be zero";

    EXPECT_NEAR( h_grad( idx1, 0, 0 ), gx1_exact, 1.0e-14 )
        << "Gradient x at particle 1 incorrect";
    EXPECT_NEAR( h_grad( idx1, 0, 1 ), 0.0, 1.0e-14 )
        << "Gradient y at particle 1 should be zero";
    EXPECT_NEAR( h_grad( idx1, 0, 2 ), 0.0, 1.0e-14 )
        << "Gradient z at particle 1 should be zero";
}

//---------------------------------------------------------------------------//
/**
 * Verify that one execute() call with N charge components produces, for
 * each component independently, the brute-force O(N^2) potential and
 * gradient. Particles are drawn in [0.45, 0.55)^3 with charges in [-1, 1)
 * and the tree is a single leaf (ncrit 200, max depth 1), so the intra-leaf
 * kernel handles every pair. For N > 1 this checks that P2P
 *   - reads charges(p, c) with the correct c for each component,
 *   - writes to potential(p, c) and gradient(p, c, d) without crosstalk,
 *   - shares one halo / one kernel launch across the components.
 *
 * Restricted to one MPI rank to avoid partitioning complexity in the
 * brute-force reference.
 */
template <int N>
void testP2PDirectSum( int num_particles, unsigned seed )
{
    using namespace P2PTest;

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    if ( nprocs != 1 )
        return;

    std::mt19937 gen( seed );
    std::uniform_real_distribution<double> pos_dist( 0.45, 0.55 );
    std::uniform_real_distribution<double> q_dist( -1.0, 1.0 );
    AoSoA_t<N> particles( "particles", num_particles );
    CanopyTest::fill_particles( particles, num_particles,
                                [&]( auto& h, int i )
                                {
                                    auto hp = Cabana::slice<Position>( h );
                                    auto hq = Cabana::slice<Charge>( h );
                                    for ( int d = 0; d < 3; ++d )
                                        hp( i, d ) = pos_dist( gen );
                                    for ( int c = 0; c < N; c++ )
                                        hq( i, c ) = q_dist( gen );
                                } );

    Pipeline<N> pipe( particles, num_particles, 200, 1, 0.1, 1 );
    const int num_local = pipe.num_local;

    // Single execute() call covers all components.
    pipe.execute( true );

    auto h_pot = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      pipe.potential );
    auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       pipe.gradient );

    // Sorted positions and per-component charges for the reference.
    const auto h_pos = CanopyTest::to_host_vector(
        Cabana::slice<Position>( particles ), num_local );
    const auto h_chg = CanopyTest::to_host_vector(
        Cabana::slice<Charge>( particles ), num_local );

    double max_pot_err = 0.0;
    double max_grad_err = 0.0;
    for ( int i = 0; i < num_local; i++ )
    {
        for ( int c = 0; c < N; c++ )
        {
            double phi_ref = 0.0;
            double gx_ref = 0.0, gy_ref = 0.0, gz_ref = 0.0;
            for ( int j = 0; j < num_local; j++ )
            {
                if ( j == i )
                    continue;
                const double dx = h_pos[3 * i + 0] - h_pos[3 * j + 0];
                const double dy = h_pos[3 * i + 1] - h_pos[3 * j + 1];
                const double dz = h_pos[3 * i + 2] - h_pos[3 * j + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double inv_r = 1.0 / std::sqrt( r2 );
                const double inv_r3 = inv_r * inv_r * inv_r;
                const double qjc = h_chg[N * j + c];
                phi_ref += qjc * inv_r;
                gx_ref -= qjc * dx * inv_r3;
                gy_ref -= qjc * dy * inv_r3;
                gz_ref -= qjc * dz * inv_r3;
            }
            const double pot_err = std::abs( h_pot( i, c ) - phi_ref );
            if ( pot_err > max_pot_err )
                max_pot_err = pot_err;

            const double gex = std::abs( h_grad( i, c, 0 ) - gx_ref );
            const double gey = std::abs( h_grad( i, c, 1 ) - gy_ref );
            const double gez = std::abs( h_grad( i, c, 2 ) - gz_ref );
            const double gerr = std::max( { gex, gey, gez } );
            if ( gerr > max_grad_err )
                max_grad_err = gerr;
        }
    }

    EXPECT_LT( max_pot_err, 1.0e-12 )
        << "P2P potential (" << N << " components) deviates from "
           "per-component brute-force direct sum; max absolute error = "
        << max_pot_err;
    EXPECT_LT( max_grad_err, 1.0e-12 )
        << "P2P gradient (" << N << " components) deviates from "
           "per-component brute-force direct sum; max absolute error = "
        << max_grad_err;
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( P2P, testZeroChargesGiveZeroPotentialBasic )
{
    testP2PZeroChargesGiveZeroPotential( 1000, 32, 6, 0.1, 2 );
}

TEST( P2P, testZeroChargesGiveZeroPotentialSmall )
{
    testP2PZeroChargesGiveZeroPotential( 200, 16, 4, 0.1, 1 );
}

TEST( P2P, testPotentialNonzeroAfterExecutionBasic )
{
    testP2PPotentialNonzeroAfterExecution( 1000, 32, 6, 0.1, 2 );
}

TEST( P2P, testPotentialNonzeroAfterExecutionSmall )
{
    testP2PPotentialNonzeroAfterExecution( 200, 16, 4, 0.1, 1 );
}

TEST( P2P, testIdempotentExecutionBasic )
{
    testP2PIdempotentExecution( 1000, 32, 6, 0.1, 2 );
}

TEST( P2P, testIdempotentExecutionSmall )
{
    testP2PIdempotentExecution( 200, 16, 4, 0.1, 1 );
}

TEST( P2P, testDirectSumSingleLeaf ) { testP2PDirectSum<1>( 8, 55 ); }

TEST( P2P, testTwoParticleExact ) { testP2PTwoParticleExact(); }

TEST( P2P, testMultiComponentDirectSum ) { testP2PDirectSum<3>( 12, 91 ); }

//---------------------------------------------------------------------------//

} // end namespace Test
