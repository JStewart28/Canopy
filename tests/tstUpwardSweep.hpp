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
#include "Canopy_SphericalCoefficients.hpp"
#include "Canopy_TreeBuilder.hpp"
#include "Canopy_TreePartitioner.hpp"
#include "Canopy_UpwardSweep.hpp"

#include "CanopyTest_Common.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <type_traits>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace UpwardSweepTest
{

enum FieldIdx
{
    Position = 0,
    Charge = 1
};

static constexpr int P_ORDER = 6;
using Kernel = LaplaceKernel<double, P_ORDER>;

// testIdempotentExecution on a backend without a fixed accumulation order.
// Field-scale relative: max |M1 - M2| over all cells and coefficients, divided
// by max |M1| over the same set. Worst measured on HIP np 1-4, two runs:
// 3.7e-16 (tasks/01_fix-tests-progress-log.md, F2), a margin of ~2700x. A
// leaked partial sum is O(1).
static constexpr double LS_IDEMPOTENT_TOL = 1.0e-12;

// Charges are stored as double[NComps] so the AoSoA layout matches what
// UpwardSweep expects: particle_charges(p, comp_idx).
using DataTypes =
    Cabana::MemberTypes<double[3], double[Kernel::num_components]>;
using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;

// Positions in [0, 1)^3 and charges in [-1, 1), seeded 42 + rank.
void generate_test_particles( AoSoA_t& particles, int num_particles, int rank )
{
    CanopyTest::generate_uniform_charged<Position, Charge, 1>(
        particles, num_particles, 42 + rank, -1.0, 1.0 );
}

// Builds the tree, partitions and migrates `particles`, rebuilds the tree on
// the migrated particles, then builds the communication plan and sets up the
// sweep.
struct Pipeline
{
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder;
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner;
    CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE> comm_plan;
    UpwardSweep<TEST_MEMSPACE, TEST_EXECSPACE, Kernel> sweep;
    AoSoA_t& particles;
    int num_local;

    Pipeline( AoSoA_t& particles_in, int num_particles_per_rank, int ncrit,
              int max_depth, double tolerance, int replication_depth )
        : builder( MPI_COMM_WORLD, ncrit, max_depth,
                   std::array<double, 6>{ tolerance, tolerance, tolerance,
                                          tolerance, tolerance, tolerance },
                   tolerance )
        , partitioner( MPI_COMM_WORLD, replication_depth )
        , comm_plan( MPI_COMM_WORLD )
        , sweep( MPI_COMM_WORLD )
        , particles( particles_in )
    {
        builder.build( Cabana::slice<Position>( particles ),
                       num_particles_per_rank );
        partitioner.partition( builder, particles, num_particles_per_rank );
        num_local = partitioner.num_local_particles();
        builder.build( Cabana::slice<Position>( particles ), num_local );
        comm_plan.build( builder.cells(), partitioner.cell_owner_map(),
                         replication_depth );
        sweep.setup( builder.cells(), partitioner.cell_owner_map(),
                     builder.particle_keys(), num_local );
    }

    void execute()
    {
        sweep.execute( Cabana::slice<Charge>( particles ),
                       Cabana::slice<Position>( particles ), comm_plan );
    }
};

// Half-width of the ROOT_KEY cell in cells, or -1 if it is absent.
double root_half_width( const std::vector<CellInfo>& cells )
{
    for ( const auto& c : cells )
        if ( c.key == ROOT_KEY )
            return c.half_width;
    return -1.0;
}

// Direct P2M: accumulate multipole coefficients from all particles in
// particles_h to the expansion center (cx, cy, cz).  Returns the result
// in M_ref, sized to Kernel::num_coeffs_per_cell, in the kernel's
// scale-normalized convention M_{n,m} / w^{n+1} (w the root half-width; see
// LaplaceKernel::p2m_contribution).
// Only component 0 is used (single Laplace solve).
void direct_p2m_to_center( const AoSoA_ht& particles_h, int num_particles,
                           double cx, double cy, double cz, double w,
                           std::vector<Kokkos::complex<double>>& M_ref )
{
    using complex = Kokkos::complex<double>;
    M_ref.assign( Kernel::num_coeffs_per_cell, complex( 0.0, 0.0 ) );

    auto h_pos = Cabana::slice<Position>( particles_h );
    auto h_q = Cabana::slice<Charge>( particles_h );

    for ( int p = 0; p < num_particles; p++ )
    {
        const double dx = h_pos( p, 0 ) - cx;
        const double dy = h_pos( p, 1 ) - cy;
        const double dz = h_pos( p, 2 ) - cz;

        const double rho = std::sqrt( dx * dx + dy * dy + dz * dz );
        const double theta = ( rho > 0 ) ? std::acos( dz / rho ) : 0.0;
        const double phi = std::atan2( dy, dx );
        // Component 0 only for a single Laplace solve.
        const double q = h_q( p, 0 );

        // term = rho^n / w^{n+1}
        double term = 1.0 / w;
        for ( int n = 0; n <= P_ORDER; n++ )
        {
            for ( int m = 0; m <= n; m++ )
            {
                const complex Y = Ynm<double>( n, -m, theta, phi );
                const int idx = coeff_index( n, m );
                M_ref[idx] += q * term * Y;
            }
            term *= rho / w;
        }
    }
}

} // namespace UpwardSweepTest
//---------------------------------------------------------------------------//
/**
 * Verify that calling execute() a second time on the same sweep object and
 * inputs reproduces the first call's multipole coefficients.
 *
 * execute() must zero the coefficient storage at the start of each call and
 * keep no state across calls. A leaked partial sum is O(1) relative to the
 * coefficients; reassociation of the device's atomic P2M accumulation is
 * O(N eps). So the check is exact on Kokkos::Serial, the only execution space
 * with a fixed accumulation order, and elsewhere a tolerance between the two.
 *
 * Checks:
 *   1. d = max |M1 - M2| / max |M1| over every coefficient of every cell on
 *      every rank (field-scale relative) is 0 on Kokkos::Serial and below
 *      LS_IDEMPOTENT_TOL elsewhere. One EXPECT, reporting d and the
 *      (rank, cell, coeff, comp) of the largest difference.
 */
void testIdempotentExecution( int num_particles_per_rank, int ncrit,
                              int max_depth, double tolerance,
                              int replication_depth )
{
    using namespace UpwardSweepTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    generate_test_particles( particles, num_particles_per_rank, rank );
    Pipeline pipe( particles, num_particles_per_rank, ncrit, max_depth,
                   tolerance, replication_depth );
    auto& sweep = pipe.sweep;

    // First execute — snapshot the multipoles. create_mirror always
    // allocates; create_mirror_view would alias sweep.multipoles() on a host
    // memory space, and the comparison would be against itself.
    pipe.execute();
    auto h_M_first =
        Kokkos::create_mirror( Kokkos::HostSpace(), sweep.multipoles() );
    Kokkos::deep_copy( h_M_first, sweep.multipoles() );

    // Second execute — must reproduce the first
    pipe.execute();
    auto h_M_second = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           sweep.multipoles() );

    double max_diff = 0.0, max_mag = 0.0;
    int loc[3] = { -1, -1, -1 }; // cell, coeff, comp of max_diff
    for ( std::size_t c = 0; c < h_M_first.extent( 0 ); c++ )
        for ( std::size_t i = 0; i < h_M_first.extent( 1 ); i++ )
            for ( std::size_t k = 0; k < h_M_first.extent( 2 ); k++ )
            {
                const auto m1 = h_M_first( c, i, k );
                const double diff = Kokkos::abs( m1 - h_M_second( c, i, k ) );
                max_mag = std::max( max_mag, Kokkos::abs( m1 ) );
                if ( diff > max_diff )
                {
                    max_diff = diff;
                    loc[0] = static_cast<int>( c );
                    loc[1] = static_cast<int>( i );
                    loc[2] = static_cast<int>( k );
                }
            }

    struct
    {
        double value;
        int rank;
    } local_diff{ max_diff, rank }, global_diff;
    MPI_Allreduce( &local_diff, &global_diff, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                   MPI_COMM_WORLD );
    double global_mag = 0.0;
    MPI_Allreduce( &max_mag, &global_mag, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    MPI_Bcast( loc, 3, MPI_INT, global_diff.rank, MPI_COMM_WORLD );

    const double rel = global_diff.value / global_mag;
    const bool exact = std::is_same_v<TEST_EXECSPACE, Kokkos::Serial>;
    EXPECT_TRUE( exact ? rel == 0.0 : rel < LS_IDEMPOTENT_TOL )
        << "execute() is not idempotent on " << TEST_EXECSPACE::name()
        << ": max |M1 - M2| / max |M1| = " << rel << " (limit "
        << ( exact ? 0.0 : LS_IDEMPOTENT_TOL ) << ") at rank "
        << global_diff.rank << ", cell " << loc[0] << ", coeff " << loc[1]
        << ", comp " << loc[2];
}

//---------------------------------------------------------------------------//
/**
 * Verify that zero-valued particle charges produce all-zero multipole
 * coefficients across the entire tree.
 *
 * If every particle carries charge 0, P2M contributes nothing to any leaf.
 * The subsequent M2M translations of all-zero leaf multipoles must remain
 * zero at every level up to the root. Any non-zero entry indicates that
 * the implementation is reading uninitialized memory or failing to zero
 * the coefficient storage at the start of execute().
 *
 * Checks:
 *   1. Every coefficient in every cell is exactly zero after execute().
 */
void testZeroChargesGiveZeroMultipoles( int num_particles_per_rank, int ncrit,
                                        int max_depth, double tolerance,
                                        int replication_depth )
{
    using namespace UpwardSweepTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    // Random positions but all charges set to zero
    std::mt19937 gen( 42 + rank );
    std::uniform_real_distribution<double> pos_dist( 0.0, 1.0 );
    AoSoA_t particles( "particles", num_particles_per_rank );
    CanopyTest::fill_particles( particles, num_particles_per_rank,
                                [&]( auto& h, int i )
                                {
                                    auto h_pos = Cabana::slice<Position>( h );
                                    for ( int d = 0; d < 3; ++d )
                                        h_pos( i, d ) = pos_dist( gen );
                                    Cabana::slice<Charge>( h )( i, 0 ) = 0.0;
                                } );

    Pipeline pipe( particles, num_particles_per_rank, ncrit, max_depth,
                   tolerance, replication_depth );
    pipe.execute();

    auto h_M = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    pipe.sweep.multipoles() );

    const int num_cells = static_cast<int>( h_M.extent( 0 ) );
    for ( int c = 0; c < num_cells; c++ )
    {
        for ( int idx = 0; idx < Kernel::num_coeffs_per_cell; idx++ )
        {
            EXPECT_EQ( h_M( c, idx, 0 ).real(), 0.0 )
                << "Non-zero real part at cell " << c << ", coeff " << idx
                << " with all-zero charges";
            EXPECT_EQ( h_M( c, idx, 0 ).imag(), 0.0 )
                << "Non-zero imaginary part at cell " << c << ", coeff " << idx
                << " with all-zero charges";
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify that the FMM root multipole produced by the full upward sweep
 * matches the reference multipole computed by direct P2M from every
 * particle on every rank to the root center. Both are scale-normalized,
 * M_{n,m} / w_root^{n+1}, with w_root the root cell's half-width.
 *
 * The equality is exact up to round-off for any tree depth, ncrit and
 * particle distribution, because M2M is an exact translation of the
 * multipole expansion. On several ranks each rank owns a subset of the
 * particles; the sweep exchanges multipoles at layer boundaries and
 * allreduces shared cells (depth <= replication_depth), so the root, always
 * shared, must still equal the global direct P2M. The post-migration
 * positions and charges are gathered to rank 0, which forms the reference.
 * An all-zero root fails check 2, since the reference monopole is nonzero.
 *
 * Checks (on rank 0):
 *   1. The root cell is present in the sweep (cell_index() >= 0).
 *   2. Max relative error between FMM and the gathered direct P2M over all
 *      coefficients is below 1e-10.
 */
void testRootMultipoleMatchesDirectP2MMultiRank( int num_particles_per_rank,
                                                 int ncrit, int max_depth,
                                                 double tolerance,
                                                 int replication_depth )
{
    using namespace UpwardSweepTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    generate_test_particles( particles, num_particles_per_rank, rank );
    Pipeline pipe( particles, num_particles_per_rank, ncrit, max_depth,
                   tolerance, replication_depth );
    pipe.execute();
    const int num_local = pipe.num_local;

    const auto gathered_pos = CanopyTest::gatherv_to_root(
        CanopyTest::to_host_vector( Cabana::slice<Position>( particles ),
                                    num_local ) );
    const auto gathered_q = CanopyTest::gatherv_to_root(
        CanopyTest::to_host_vector( Cabana::slice<Charge>( particles ),
                                    num_local ) );

    if ( rank == 0 )
    {
        const int total_particles = static_cast<int>( gathered_q.size() );
        AoSoA_ht all_particles_h( "all_particles_h", total_particles );
        auto all_pos = Cabana::slice<Position>( all_particles_h );
        auto all_q = Cabana::slice<Charge>( all_particles_h );
        for ( int i = 0; i < total_particles; i++ )
        {
            for ( int d = 0; d < 3; ++d )
                all_pos( i, d ) = gathered_pos[3 * i + d];
            all_q( i, 0 ) = gathered_q[i];
        }

        // Root cell center (the global bounding box is the same on all ranks)
        const BoundingBox& box = pipe.builder.root_box();
        const double cx = 0.5 * ( box.min[0] + box.max[0] );
        const double cy = 0.5 * ( box.min[1] + box.max[1] );
        const double cz = 0.5 * ( box.min[2] + box.max[2] );

        const double w_root = root_half_width( pipe.builder.cells() );
        ASSERT_GT( w_root, 0.0 ) << "Root cell not found in builder.cells()";

        std::vector<Kokkos::complex<double>> M_ref;
        direct_p2m_to_center( all_particles_h, total_particles, cx, cy, cz,
                              w_root, M_ref );

        int root_idx = pipe.sweep.cell_index( ROOT_KEY );
        ASSERT_GE( root_idx, 0 ) << "Root cell not found in sweep index";

        auto h_M = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), pipe.sweep.multipoles() );

        double max_rel_err = 0.0;
        for ( int idx = 0; idx < Kernel::num_coeffs_per_cell; idx++ )
        {
            auto fmm = h_M( root_idx, idx, 0 );
            auto ref = M_ref[idx];
            auto diff = fmm - ref;

            const double abs_err = std::sqrt( diff.real() * diff.real() +
                                              diff.imag() * diff.imag() );
            const double ref_mag =
                std::sqrt( ref.real() * ref.real() + ref.imag() * ref.imag() );
            const double rel_err =
                ( ref_mag > 1e-14 ) ? abs_err / ref_mag : abs_err;

            if ( rel_err > max_rel_err )
                max_rel_err = rel_err;
        }

        EXPECT_LT( max_rel_err, 1.0e-10 )
            << "FMM root multipole deviates from globally-gathered direct "
               "P2M reference; max relative error = "
            << max_rel_err;
    }
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( UpwardSweep, testRootMultipoleMatchesDirectP2MMultiRankBasic )
{
    testRootMultipoleMatchesDirectP2MMultiRank( 1000, 32, 6, 0.1, 2 );
}

TEST( UpwardSweep, testRootMultipoleMatchesDirectP2MMultiRankSmall )
{
    testRootMultipoleMatchesDirectP2MMultiRank( 200, 16, 4, 0.1, 1 );
}

TEST( UpwardSweep, testIdempotentExecutionBasic )
{
    testIdempotentExecution( 1000, 32, 6, 0.1, 2 );
}

TEST( UpwardSweep, testIdempotentExecutionSmall )
{
    testIdempotentExecution( 200, 16, 4, 0.1, 1 );
}

TEST( UpwardSweep, testZeroChargesGiveZeroMultipolesBasic )
{
    testZeroChargesGiveZeroMultipoles( 1000, 32, 6, 0.1, 2 );
}

TEST( UpwardSweep, testZeroChargesGiveZeroMultipolesSmall )
{
    testZeroChargesGiveZeroMultipoles( 200, 16, 4, 0.1, 1 );
}

//---------------------------------------------------------------------------//

} // end namespace Test
