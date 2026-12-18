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

#include "CanopyTest_Common.hpp"

#include "Canopy_CartesianTaylorBasis.hpp"
#include "Canopy_CommunicationPlan.hpp"
#include "Canopy_DownwardSweep.hpp"
#include "Canopy_LaplaceKernel.hpp"
#include "Canopy_SphericalCoefficients.hpp"
#include "Canopy_TreeBuilder.hpp"
#include "Canopy_TreePartitioner.hpp"
#include "Canopy_UpwardSweep.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace DownwardSweepTest
{

using CanopyTest::get_test_mac_theta;

enum FieldIdx
{
    Position = 0,
    Charge = 1
};

static constexpr int P_ORDER = 6;
using Kernel = LaplaceKernel<double, P_ORDER>;

using DataTypes =
    Cabana::MemberTypes<double[3], double[Kernel::num_components]>;
using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

static_assert( std::is_same<typename DownwardSweep<TEST_MEMSPACE, TEST_EXECSPACE,
                                                   Kernel>::coeff_view_type::
                                array_layout,
                            Kokkos::LayoutRight>::value,
               "DownwardSweep::coeff_view_type must be LayoutRight" );
static_assert( std::is_same<typename UpwardSweep<TEST_MEMSPACE, TEST_EXECSPACE,
                                                 Kernel>::coeff_view_type::
                                array_layout,
                            Kokkos::LayoutRight>::value,
               "UpwardSweep::coeff_view_type must be LayoutRight" );

// Positions in [0, 1)^3 and strictly positive charges in [0.1, 1.0], so the
// monopole moment is non-zero; seeded 42 + rank.
inline void generate_uniform( AoSoA_t& particles, int num_particles )
{
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    CanopyTest::generate_uniform_charged<Position, Charge,
                                         Kernel::num_components>(
        particles, num_particles, 42 + rank, 0.1, 1.0 );
}

// Sources uniform in [src_lo, src_hi)^3 with charges in [0.5, 1.5], then
// zero-charge targets uniform in [tgt_lo, tgt_hi)^3, from one stream.
inline void generate_two_clusters( AoSoA_t& particles, int num_sources,
                                   int num_targets, unsigned seed,
                                   double src_lo, double src_hi,
                                   double tgt_lo, double tgt_hi )
{
    std::mt19937 gen( seed );
    std::uniform_real_distribution<double> src_dist( src_lo, src_hi );
    std::uniform_real_distribution<double> tgt_dist( tgt_lo, tgt_hi );
    std::uniform_real_distribution<double> q_dist( 0.5, 1.5 );
    CanopyTest::fill_particles(
        particles, num_sources + num_targets,
        [&]( auto& h, int i )
        {
            auto x = Cabana::slice<Position>( h );
            const bool source = i < num_sources;
            auto& dist = source ? src_dist : tgt_dist;
            for ( int d = 0; d < 3; d++ )
                x( i, d ) = dist( gen );
            Cabana::slice<Charge>( h )( i, 0 ) = source ? q_dist( gen ) : 0.0;
        } );
}

// Tolerance for two solves of one problem: bit for bit on Kokkos::Serial,
// 1e-12 relative elsewhere.
template <class TEST_ES>
constexpr double repeat_rel_tol()
{
#ifdef KOKKOS_ENABLE_SERIAL
    if ( std::is_same<TEST_ES, Kokkos::Serial>::value )
        return 0.0;
#endif
    return 1e-12;
}

// Largest |a - b| / max(1, |a|) over the first n potentials; a NaN counts
// as HUGE_VAL.
template <class HostPotential>
double max_rel_diff( const HostPotential& ref, const HostPotential& got,
                     int n )
{
    double m = 0.0;
    for ( int p = 0; p < n; p++ )
    {
        const double a = ref( p, 0 );
        const double b = got( p, 0 );
        const double r = std::abs( a - b ) / std::max( 1.0, std::abs( a ) );
        m = std::isnan( r ) ? HUGE_VAL : std::max( m, r );
    }
    return m;
}

// Tree and plan parameters of a SweepFixture.
struct TreeParams
{
    int ncrit = 32;
    int max_depth = 6;
    double tolerance = 0.1; // bounding-box padding and ncrit tolerance factor
    int replication_depth = 2;
    double mac_theta = get_test_mac_theta();
    bool quantize_root_half_width = false;
    int tree_balance_max_level_delta = TREE_BALANCE_OFF;
    bool complete_octants = false;
};

// The pipeline the sweep tests run on: tree, partition, rebuild on the local
// particles, communication plan, upward sweep, and the downward sweep set up
// and ready to execute. Draw `particles`, then call setup(), or build_plan()
// for the plan alone.
template <class TEST_MS, class TEST_ES, class KernelT = Kernel>
struct SweepFixture
{
    using kernel = KernelT;
    // The particle AoSoA is fixed to Kernel's component count, so another
    // far-field type would silently mis-size the charge slice.
    static_assert( KernelT::num_components == Kernel::num_components,
                   "SweepFixture: the far-field type's component count must "
                   "match the particle AoSoA's charge extent" );

    TreeParams p;
    AoSoA_t particles{ "particles", 0 };
    TreeBuilder<TEST_MS, TEST_ES> builder;
    TreePartitioner<TEST_MS, TEST_ES> partitioner;
    CommunicationPlan<TEST_MS, TEST_ES> comm_plan;
    UpwardSweep<TEST_MS, TEST_ES, kernel> upward;
    DownwardSweep<TEST_MS, TEST_ES, kernel> downward;
    int num_local = 0;

    explicit SweepFixture( const TreeParams& params = {} )
        : p( params )
        , builder( MPI_COMM_WORLD, p.ncrit, p.max_depth,
                   std::array<double, 6>{ p.tolerance, p.tolerance,
                                          p.tolerance, p.tolerance,
                                          p.tolerance, p.tolerance },
                   p.tolerance, p.quantize_root_half_width,
                   p.tree_balance_max_level_delta, p.complete_octants )
        , partitioner( MPI_COMM_WORLD, p.replication_depth )
        , comm_plan( MPI_COMM_WORLD, p.mac_theta )
        , upward( MPI_COMM_WORLD )
        , downward( MPI_COMM_WORLD )
    {
    }

    void build_plan()
    {
        num_local = static_cast<int>( particles.size() );
        plan_with( builder );
    }

    // softening > 0 hands both sweeps that Plummer length before setup(), as
    // a basis whose operators need it (CartesianTaylorBasis) requires; 0
    // leaves the sweeps' unsoftened default.
    void setup( double softening = 0.0 )
    {
        if ( softening > 0.0 )
        {
            M2LKernelParams kernel_params;
            kernel_params.softening = softening;
            upward.set_m2l_kernel_params( kernel_params );
            downward.set_m2l_kernel_params( kernel_params );
        }
        build_plan();
        setup_sweeps( builder );
    }

    // Build the tree over the current particles with `tree`, partition, and
    // set both sweeps up on it, keeping the downward sweep and its operator
    // cache as Solver keeps its own across a rebuild.
    void rebuild_with( TreeBuilder<TEST_MS, TEST_ES>& tree )
    {
        plan_with( tree );
        setup_sweeps( tree );
    }

    void plan_with( TreeBuilder<TEST_MS, TEST_ES>& tree )
    {
        tree.build( Cabana::slice<Position>( particles ), num_local );
        partitioner.partition( tree, particles, num_local );
        num_local = partitioner.num_local_particles();
        tree.build( Cabana::slice<Position>( particles ), num_local );
        comm_plan.build( tree.cells(), partitioner.cell_owner_map(),
                         p.replication_depth );
    }

    void setup_sweeps( TreeBuilder<TEST_MS, TEST_ES>& tree )
    {
        // As Solver::_push_root_half_width: a key_needs_level basis builds
        // its operators from the per-depth widths this sets.
        downward.set_root_half_width( tree.root_half_width() );
        upward.setup( tree.cells(), partitioner.cell_owner_map(),
                      tree.particle_keys(), num_local );
        upward.execute( Cabana::slice<Charge>( particles ),
                        Cabana::slice<Position>( particles ), comm_plan );
        downward.invalidate_interaction_list();
        downward.setup( upward, num_local, TopologyChange::Changed );
    }

    // One execute() into a zeroed potential; returns its host copy. The
    // per-reason fallback tallies are set by build_interaction_list_device(),
    // which execute() drives.
    auto solve()
    {
        auto pot = downward.allocate_potential( num_local );
        auto grad = downward.allocate_gradient( num_local );
        Kokkos::deep_copy( pot, 0.0 );
        downward.execute( upward.multipoles(),
                          Cabana::slice<Position>( particles ), pot, grad,
                          false, comm_plan );
        return Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), pot );
    }
};

// The potential `h_phi` at the zero-charge particles (targets) against the
// direct Coulomb sum over the charged ones (sources), with every rank's
// particles gathered on rank 0 and checked there:
//   phi_ref(j) = sum_{i = sources} q_i / |r_j - r_i|
template <class Fixture, class HostPotential>
void expectMatchesDirectSum( const Fixture& fix, const HostPotential& h_phi,
                             double error_tol, const char* what )
{
    std::vector<double> phi_local( fix.num_local );
    for ( int i = 0; i < fix.num_local; i++ )
        phi_local[i] = h_phi( i, 0 );
    const auto pos = CanopyTest::gatherv_to_root( CanopyTest::to_host_vector(
        Cabana::slice<Position>( fix.particles ), fix.num_local ) );
    const auto q = CanopyTest::gatherv_to_root( CanopyTest::to_host_vector(
        Cabana::slice<Charge>( fix.particles ), fix.num_local ) );
    const auto phi = CanopyTest::gatherv_to_root( phi_local );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank != 0 )
        return;

    double max_rel_err = 0.0;
    int n_checked = 0;
    for ( std::size_t t = 0; t < q.size(); t++ )
    {
        if ( q[t] != 0.0 )
            continue;
        double ref = 0.0;
        for ( std::size_t s = 0; s < q.size(); s++ )
        {
            if ( q[s] == 0.0 )
                continue;
            const double dx = pos[3 * t + 0] - pos[3 * s + 0];
            const double dy = pos[3 * t + 1] - pos[3 * s + 1];
            const double dz = pos[3 * t + 2] - pos[3 * s + 2];
            const double dist = std::sqrt( dx * dx + dy * dy + dz * dz );
            if ( dist > 0.0 )
                ref += q[s] / dist;
        }
        const double rel_err = ( std::abs( ref ) > 1e-14 )
                                   ? std::abs( phi[t] - ref ) / std::abs( ref )
                                   : std::abs( phi[t] - ref );
        max_rel_err = std::max( max_rel_err, rel_err );
        n_checked++;
    }

    EXPECT_GT( n_checked, 0 ) << what << ": no target particles";
    EXPECT_LT( max_rel_err, error_tol )
        << what << ": FMM L2P deviates from the direct Coulomb sum; "
        << "max relative error = " << max_rel_err;
}

} // namespace DownwardSweepTest

//---------------------------------------------------------------------------//
/**
 * Verify that zero particle charges produce all-zero local coefficients and
 * all-zero particle potentials after the full upward + downward sweep.
 *
 * With zero charges P2M produces zero leaf multipoles; M2M propagates zeros
 * upward; M2L translating zero multipoles produces zero local increments;
 * L2L translating zero locals yields zero locals at children; L2P evaluating
 * a zero local returns zero potential. Any non-zero result indicates
 * uninitialized storage or an incorrect accumulation path.
 *
 * Checks:
 *   1. Every local coefficient in every cell is exactly zero.
 *   2. Every particle potential is exactly zero.
 */
void testZeroChargesGiveZeroLocalsAndPotential( int num_particles_per_rank,
                                                int ncrit, int max_depth,
                                                double tolerance,
                                                int replication_depth )
{
    using namespace DownwardSweepTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    SweepFixture<TEST_MEMSPACE, TEST_EXECSPACE> fix(
        { ncrit, max_depth, tolerance, replication_depth } );
    std::mt19937 gen( 42 + rank );
    std::uniform_real_distribution<double> pos_dist( 0.0, 1.0 );
    CanopyTest::fill_particles( fix.particles, num_particles_per_rank,
                                [&]( auto& h, int i )
                                {
                                    auto x = Cabana::slice<Position>( h );
                                    for ( int d = 0; d < 3; d++ )
                                        x( i, d ) = pos_dist( gen );
                                    Cabana::slice<Charge>( h )( i, 0 ) = 0.0;
                                } );
    fix.setup();
    const auto h_phi = fix.solve();

    // All local coefficients must be zero
    auto h_L = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    fix.downward.locals() );
    const int num_cells = static_cast<int>( h_L.extent( 0 ) );
    for ( int c = 0; c < num_cells; c++ )
        for ( int idx = 0; idx < Kernel::num_coeffs_per_cell; idx++ )
        {
            EXPECT_EQ( h_L( c, idx, 0 ).real(), 0.0 )
                << "Non-zero local real at cell " << c << " coeff " << idx;
            EXPECT_EQ( h_L( c, idx, 0 ).imag(), 0.0 )
                << "Non-zero local imag at cell " << c << " coeff " << idx;
        }

    // All particle potentials must be zero
    for ( int p = 0; p < fix.num_local; p++ )
        EXPECT_EQ( h_phi( p, 0 ), 0.0 )
            << "Non-zero potential at particle " << p << " with zero charges";
}

//---------------------------------------------------------------------------//
/**
 * Verify that calling execute() twice on the same sweep objects and inputs
 * produces bit-identical local coefficients and particle potentials.
 *
 * execute() zeros _locals at the start of every call, so results must not
 * accumulate across invocations or depend on leftover state from prior runs.
 * The potential output view is zeroed by the caller before each call; L2P
 * uses += so a non-zero initial value would cause a mismatch.
 *
 * Checks:
 *   1. Real and imaginary parts of every local coefficient match exactly
 *      between the first and second execute() calls.
 *   2. Every particle potential value matches exactly between the two calls.
 */
void testIdempotentExecution( int num_particles_per_rank, int ncrit,
                              int max_depth, double tolerance,
                              int replication_depth )
{
    using namespace DownwardSweepTest;

    SweepFixture<TEST_MEMSPACE, TEST_EXECSPACE> fix(
        { ncrit, max_depth, tolerance, replication_depth } );
    generate_uniform( fix.particles, num_particles_per_rank );
    fix.setup();

    // First execute — snapshot locals and potential. create_mirror always
    // allocates; create_mirror_view would alias downward.locals() on a host
    // memory space, and the comparison would be against itself.
    const auto h_phi1 = fix.solve();
    auto h_L1 =
        Kokkos::create_mirror( Kokkos::HostSpace(), fix.downward.locals() );
    Kokkos::deep_copy( h_L1, fix.downward.locals() );

    // Second execute — must give bit-identical results
    const auto h_phi2 = fix.solve();
    auto h_L2 = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                     fix.downward.locals() );

    const int num_cells = static_cast<int>( h_L1.extent( 0 ) );
    for ( int c = 0; c < num_cells; c++ )
        for ( int idx = 0; idx < Kernel::num_coeffs_per_cell; idx++ )
        {
            EXPECT_EQ( h_L1( c, idx, 0 ).real(), h_L2( c, idx, 0 ).real() )
                << "Local real mismatch at cell " << c << " coeff " << idx;
            EXPECT_EQ( h_L1( c, idx, 0 ).imag(), h_L2( c, idx, 0 ).imag() )
                << "Local imag mismatch at cell " << c << " coeff " << idx;
        }

    for ( int p = 0; p < fix.num_local; p++ )
        EXPECT_EQ( h_phi1( p, 0 ), h_phi2( p, 0 ) )
            << "Potential mismatch at particle " << p
            << " between first and second execute()";
}

//---------------------------------------------------------------------------//
/**
 * Verify that the FMM far-field potential at target particles approximates
 * the direct Coulomb sum from a well-separated source cluster, at any rank
 * count.
 *
 * Setup, per rank (seed 777 + rank, so the populations scale with nprocs):
 *   Sources: particles in [0.0, 0.2]^3, charges in [0.5, 1.5].
 *   Targets: particles in [0.8, 1.0]^3, charges = 0 (no P2M contribution).
 *
 * Because targets carry zero charge, only source cells produce non-zero
 * multipoles. At depth 2 the source cluster is entirely within one octree
 * cell and the target cluster is entirely within the diagonally opposite
 * cell; these two cells are in each other's interaction list (their depth-1
 * parents are adjacent). M2L translates the source multipole to the target
 * cell local; L2L propagates the local to the target leaves; L2P evaluates
 * it at each target particle. On several ranks, exchange_multipoles_for_m2l
 * communicates source cell multipoles to the ranks that own target cells.
 *
 * Checks (on rank 0, over every rank's particles):
 *   1. At least one target particle exists.
 *   2. Max relative error over all target particles is below error_tol.
 */
void testL2PApproximatesDirectSum( int num_sources, int num_targets,
                                   int ncrit, int max_depth, double tolerance,
                                   int replication_depth, double error_tol )
{
    using namespace DownwardSweepTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    SweepFixture<TEST_MEMSPACE, TEST_EXECSPACE> fix(
        { ncrit, max_depth, tolerance, replication_depth } );
    generate_two_clusters( fix.particles, num_sources, num_targets,
                           777 + rank, 0.0, 0.2, 0.8, 1.0 );
    fix.setup();
    expectMatchesDirectSum( fix, fix.solve(), error_tol, "two clusters" );
}

//---------------------------------------------------------------------------//
/**
 * Verify two structural invariants of the M2L interaction lists.
 *
 * In Greengard's adaptive FMM, for every cell C the interaction list (List 2)
 * consists of children of C's parent's neighbors that are not neighbors of C
 * itself. Two consequences must hold for any pair of cells (A, B) that this
 * rank can observe in `m2l_interaction_lists()`:
 *
 *   (a) **Same-depth symmetry.** If A and B are at the same depth, then
 *       B is in A's interaction list iff A is in B's interaction list.
 *       The relation "same-depth, parents adjacent, cells not adjacent" is
 *       symmetric, so any asymmetry indicates a neighbor-finding bug.
 *
 *   (b) **M2L / P2P disjointness.** If A is a leaf and B is in A's M2L
 *       interaction list, then B (or any descendant of B) cannot appear
 *       in A's P2P neighbor list. The two lists partition the far/near
 *       interactions; overlap means the same source-target pair is being
 *       evaluated twice.
 *
 * These invariants catch the failure mode of a probe-point neighbor finder:
 * probes at ±2*hw misidentify adjacency on adaptive trees, producing
 * asymmetric "B in A's list but not A in B's list" pairs and overlapping
 * near/far classification.
 *
 * This test runs single-rank only so all cells are visible to the checks.
 */
void testM2LListInvariants( int num_particles, int ncrit, int max_depth,
                            double tolerance, int replication_depth )
{
    using namespace DownwardSweepTest;

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    if ( nprocs != 1 )
        return;

    SweepFixture<TEST_MEMSPACE, TEST_EXECSPACE> fix(
        { ncrit, max_depth, tolerance, replication_depth } );
    generate_uniform( fix.particles, num_particles );
    fix.build_plan();

    const auto& ilists = fix.comm_plan.m2l_interaction_lists();
    const auto& p2p_lists = fix.comm_plan.p2p_plan().neighbor_lists;

    // Build a depth lookup from the cell list.
    std::unordered_map<MortonKey, int> depth_of;
    std::unordered_map<MortonKey, bool> is_leaf_of;
    for ( const auto& ci : fix.builder.cells() )
    {
        depth_of[ci.key] = ci.depth;
        is_leaf_of[ci.key] = ci.is_leaf;
    }

    // (a) Same-depth symmetry of m2l interaction lists.
    int n_same_depth_pairs = 0;
    int n_asymmetric = 0;
    for ( const auto& kv : ilists )
    {
        MortonKey A = kv.first;
        for ( const auto& [B, b_idx] : kv.second )
        {
            (void)b_idx;
            auto da = depth_of.find( A );
            auto db = depth_of.find( B );
            if ( da == depth_of.end() || db == depth_of.end() )
                continue;
            if ( da->second != db->second )
                continue;

            n_same_depth_pairs++;
            auto it = ilists.find( B );
            bool reciprocal = false;
            if ( it != ilists.end() )
            {
                for ( const auto& [k, k_idx] : it->second )
                {
                    (void)k_idx;
                    if ( k == A )
                    {
                        reciprocal = true;
                        break;
                    }
                }
            }
            if ( !reciprocal )
            {
                n_asymmetric++;
                EXPECT_TRUE( false )
                    << "M2L list asymmetry: cell " << A << " has " << B
                    << " in its list at same depth " << da->second
                    << ", but reciprocal is missing";
                if ( n_asymmetric >= 5 )
                    break;
            }
        }
        if ( n_asymmetric >= 5 )
            break;
    }
    EXPECT_GT( n_same_depth_pairs, 0 )
        << "No same-depth M2L pairs observed; tree may be too shallow";

    // (b) M2L / P2P disjointness for leaves.
    int n_overlaps = 0;
    for ( const auto& kv : ilists )
    {
        MortonKey A = kv.first;
        auto la_it = is_leaf_of.find( A );
        if ( la_it == is_leaf_of.end() || !la_it->second )
            continue;

        auto pp_it = p2p_lists.find( A );
        if ( pp_it == p2p_lists.end() )
            continue;
        std::unordered_set<MortonKey> p2p_set( pp_it->second.begin(),
                                               pp_it->second.end() );
        for ( const auto& [B, b_idx] : kv.second )
        {
            (void)b_idx;
            if ( p2p_set.count( B ) )
            {
                n_overlaps++;
                EXPECT_TRUE( false ) << "Cell " << A << " has " << B
                                     << " in BOTH M2L and P2P lists "
                                        "(near/far classification overlap)";
                if ( n_overlaps >= 5 )
                    break;
            }
        }
        if ( n_overlaps >= 5 )
            break;
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify L2P matches a direct Coulomb sum on a deliberately non-uniform
 * particle distribution.
 *
 * The geometry forces an adaptive tree: a dense source cluster in
 * [0.0, 0.15]^3 (refines deeply because of high local particle count) and a
 * sparse target region in [0.6, 1.0]^3 (refines shallowly). Cells of
 * different sizes neighbor each other across the cluster boundary, so the
 * M2L interaction list at fine target/source cells must include coarser
 * cells from the opposite side. This is the regime where a probe-point
 * neighbor finder produces incorrect lists.
 *
 * Same direct-sum reference and tolerance check as the uniform two-cluster
 * test. Single-rank only.
 */
void testL2PApproximatesDirectSumAdaptive( int num_dense_sources,
                                           int num_sparse_targets, int ncrit,
                                           int max_depth, double tolerance,
                                           int replication_depth,
                                           double error_tol )
{
    using namespace DownwardSweepTest;

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    if ( nprocs != 1 )
        return;

    SweepFixture<TEST_MEMSPACE, TEST_EXECSPACE> fix(
        { ncrit, max_depth, tolerance, replication_depth } );
    generate_two_clusters( fix.particles, num_dense_sources,
                           num_sparse_targets, 31337, 0.0, 0.15, 0.6, 1.0 );
    fix.setup();
    expectMatchesDirectSum( fix, fix.solve(), error_tol, "adaptive tree" );
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( DownwardSweep, testZeroChargesGiveZeroLocalsAndPotentialBasic )
{
    testZeroChargesGiveZeroLocalsAndPotential( 1000, 32, 6, 0.1, 2 );
}

TEST( DownwardSweep, testZeroChargesGiveZeroLocalsAndPotentialSmall )
{
    testZeroChargesGiveZeroLocalsAndPotential( 200, 16, 4, 0.1, 1 );
}

TEST( DownwardSweep, testIdempotentExecutionBasic )
{
    testIdempotentExecution( 1000, 32, 6, 0.1, 2 );
}

TEST( DownwardSweep, testIdempotentExecutionSmall )
{
    testIdempotentExecution( 200, 16, 4, 0.1, 1 );
}

TEST( DownwardSweep, testL2PApproximatesDirectSumBasic )
{
    testL2PApproximatesDirectSum( 100, 100, 8, 5, 0.1, 2, 1e-3 );
}

TEST( DownwardSweep, testL2PApproximatesDirectSumSmall )
{
    testL2PApproximatesDirectSum( 40, 40, 4, 4, 0.1, 1, 1e-3 );
}

TEST( DownwardSweep, testM2LListInvariantsBasic )
{
    testM2LListInvariants( 1000, 32, 6, 0.1, 2 );
}

TEST( DownwardSweep, testM2LListInvariantsSmall )
{
    testM2LListInvariants( 200, 16, 4, 0.1, 1 );
}

TEST( DownwardSweep, testL2PApproximatesDirectSumAdaptiveBasic )
{
    testL2PApproximatesDirectSumAdaptive( 200, 100, 8, 5, 0.1, 2, 1e-3 );
}

TEST( DownwardSweep, testL2PApproximatesDirectSumAdaptiveSmall )
{
    testL2PApproximatesDirectSumAdaptive( 80, 40, 4, 4, 0.1, 1, 1e-3 );
}

//---------------------------------------------------------------------------//
// DownwardSweepCaching.setupTopologyNoneKeepsList: execute() on a clean
// interaction list and setup( ..., TopologyChange::None ) on an unchanged
// tree keep the device interaction list (no rebuild), while
// setup( ..., TopologyChange::Changed ) rebuilds it; None also keeps a dirty
// flag that invalidate_interaction_list() set. Every solve gives the first
// solve's potential (repeat_rel_tol).
//
// No rebuild of the unchanged tree calls KernelType::build_m2l_operators
// again: the per-tree key -> op_idx map is rebuilt on the dirty flag, the
// geometry-keyed operator cache is not. A cache that silently rebuilt
// everything would be invisible in every other number this class exposes,
// including a bit-for-bit comparison of the operator table, because it would
// rebuild the same bits; a cached operator that did not match the tree
// would move the potentials while the counters stayed silent.
//---------------------------------------------------------------------------//

namespace DownwardSweepTest
{
template <class TEST_MS, class TEST_ES>
void testSetupTopologyNoneKeepsList()
{
    SweepFixture<TEST_MS, TEST_ES> fix;
    generate_uniform( fix.particles, 1000 );
    fix.setup();

    const double rel_tol = repeat_rel_tol<TEST_ES>();
    auto expect_same = [&]( const auto& ref, const auto& got,
                            const char* what )
    {
        EXPECT_LE( max_rel_diff( ref, got, fix.num_local ), rel_tol )
            << what << ": potentials differ from the first solve's";
    };

    const auto pot_ref = fix.solve();
    EXPECT_EQ( fix.downward.interaction_list_build_count(), 1 );

    // The operator cache after the first build: one column per realized
    // canonical key, and every one of them a miss, since the cache started
    // empty.
    const int cache_size = fix.downward.m2l_op_cache_size();
    const long long keys_built = fix.downward.m2l_op_keys_built_count();
    EXPECT_GT( cache_size, 0 );
    EXPECT_EQ( keys_built, static_cast<long long>( cache_size ) );

    const auto pot_clean = fix.solve();
    EXPECT_EQ( fix.downward.interaction_list_build_count(), 1 )
        << "execute() rebuilt a clean interaction list";
    expect_same( pot_ref, pot_clean, "Clean" );

    fix.downward.setup( fix.upward, fix.num_local, TopologyChange::None );
    const auto pot_none = fix.solve();
    EXPECT_EQ( fix.downward.interaction_list_build_count(), 1 )
        << "setup( None ) rebuilt the interaction list";
    expect_same( pot_ref, pot_none, "None" );

    fix.downward.setup( fix.upward, fix.num_local, TopologyChange::Changed );
    const auto pot_changed = fix.solve();
    EXPECT_EQ( fix.downward.interaction_list_build_count(), 2 )
        << "setup( Changed ) did not rebuild the interaction list";
    expect_same( pot_ref, pot_changed, "Changed" );

    fix.downward.invalidate_interaction_list();
    fix.downward.setup( fix.upward, fix.num_local, TopologyChange::None );
    const auto pot_dirty = fix.solve();
    EXPECT_EQ( fix.downward.interaction_list_build_count(), 3 )
        << "setup( None ) cleared a dirty flag";
    expect_same( pot_ref, pot_dirty, "None after invalidate" );

    EXPECT_EQ( fix.downward.m2l_op_keys_built_count(), keys_built );
    EXPECT_EQ( fix.downward.m2l_op_cache_size(), cache_size );

    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    std::printf( "[downward-caching] rank %d builds=%d cache_keys=%d "
                 "keys_built=%lld\n",
                 rank, fix.downward.interaction_list_build_count(),
                 fix.downward.m2l_op_cache_size(),
                 fix.downward.m2l_op_keys_built_count() );
    std::fflush( stdout );
}

// set_cell_occupancy() on a complete-octant tree with empty cells: the
// compacted lists give the potentials of the built lists (repeat_rel_tol)
// with fewer pairs and no rebuild, and m2l_interaction_list() still reports
// the build. Failure direction: an occupancy that marks one occupied source
// cell empty changes the field, and restoring the true occupancy recompacts
// from the built lists.
template <class TEST_MS, class TEST_ES>
void testOccupancyCompaction()
{
    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    TreeParams params;
    params.complete_octants = true;
    SweepFixture<TEST_MS, TEST_ES> fix( params );
    auto& downward = fix.downward;

    // Most particles in one corner of the box and a few in the opposite one,
    // so the complete-octant tree has empty leaves between them.
    std::mt19937 gen( 42 + rank );
    std::uniform_real_distribution<double> near( 0.0, 0.3 );
    std::uniform_real_distribution<double> far( 0.7, 1.0 );
    std::uniform_real_distribution<double> q_dist( 0.1, 1.0 );
    CanopyTest::fill_particles( fix.particles, 1000,
                                [&]( auto& h, int i )
                                {
                                    auto x = Cabana::slice<Position>( h );
                                    auto& dist = ( i % 20 == 0 ) ? far : near;
                                    for ( int d = 0; d < 3; d++ )
                                        x( i, d ) = dist( gen );
                                    Cabana::slice<Charge>( h )( i, 0 ) =
                                        q_dist( gen );
                                } );
    fix.setup();
    const int num_local = fix.num_local;

    const std::vector<CellInfo> cells = fix.builder.cells();
    int n_empty = 0;
    for ( const auto& c : cells )
        n_empty += c.global_count == 0 ? 1 : 0;
    ASSERT_GT( n_empty, 0 ) << "the complete-octant tree has no empty cell";

    const double rel_tol = repeat_rel_tol<TEST_ES>();
    struct Extents
    {
        std::size_t ns_t, ns_o, ns_s, ns_op, sh_t, sh_o, sh_s, sh_op, fb_t,
            fb_s;
    };
    auto extents = [&]()
    {
        const auto l = downward.m2l_interaction_list();
        return Extents{ l.ns_targets.extent( 0 ),  l.ns_offsets.extent( 0 ),
                        l.ns_sources.extent( 0 ),  l.ns_op_idx.extent( 0 ),
                        l.sh_targets.extent( 0 ),  l.sh_offsets.extent( 0 ),
                        l.sh_sources.extent( 0 ),  l.sh_op_idx.extent( 0 ),
                        l.fallback_targets.extent( 0 ),
                        l.fallback_sources.extent( 0 ) };
    };
    auto same_extents = []( const Extents& a, const Extents& b )
    {
        return a.ns_t == b.ns_t && a.ns_o == b.ns_o && a.ns_s == b.ns_s &&
               a.ns_op == b.ns_op && a.sh_t == b.sh_t && a.sh_o == b.sh_o &&
               a.sh_s == b.sh_s && a.sh_op == b.sh_op && a.fb_t == b.fb_t &&
               a.fb_s == b.fb_s;
    };

    // P0: no occupancy, the built lists.
    const auto pot0 = fix.solve();
    ASSERT_EQ( downward.interaction_list_build_count(), 1 );
    const Extents ext0 = extents();
    const long long total0 = downward.total_m2l_pair_count();
    EXPECT_EQ( downward.active_m2l_pair_count(), total0 );

    // P1: the true occupancy.
    downward.set_cell_occupancy( cells );
    EXPECT_EQ( downward.num_empty_cells(), n_empty );
    const auto pot1 = fix.solve();
    EXPECT_EQ( downward.interaction_list_build_count(), 1 )
        << "set_cell_occupancy rebuilt the interaction list";
    EXPECT_TRUE( same_extents( ext0, extents() ) )
        << "m2l_interaction_list() does not describe the build";
    EXPECT_EQ( downward.total_m2l_pair_count(), total0 );
    const long long active1 = downward.active_m2l_pair_count();
    EXPECT_LE( active1, total0 );
    const double p1_rel = max_rel_diff( pot0, pot1, num_local );
    EXPECT_LE( p1_rel, rel_tol ) << "compaction changed the potential";

    long long sums[2] = { total0, active1 };
    MPI_Allreduce( MPI_IN_PLACE, sums, 2, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    EXPECT_LT( sums[1], sums[0] ) << "compaction dropped no pair";

    // P2: rank 0's first occupied nonshared source cell marked empty.
    int bad_cell = -1;
    if ( rank == 0 )
    {
        const auto l = downward.m2l_interaction_list();
        for ( auto src : { l.ns_sources, l.sh_sources } )
        {
            auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          src );
            for ( std::size_t s = 0; s < h.extent( 0 ) && bad_cell < 0; s++ )
                if ( cells[h( s )].global_count > 0 )
                    bad_cell = h( s );
            if ( bad_cell >= 0 )
                break;
        }
    }
    MPI_Bcast( &bad_cell, 1, MPI_INT, 0, MPI_COMM_WORLD );
    ASSERT_GE( bad_cell, 0 ) << "rank 0 has no occupied M2L source";
    std::vector<CellInfo> cells_bad = cells;
    cells_bad[bad_cell].global_count = 0;
    downward.set_cell_occupancy( cells_bad );
    const auto pot2 = fix.solve();
    double p2_rel = max_rel_diff( pot0, pot2, num_local );
    MPI_Allreduce( MPI_IN_PLACE, &p2_rel, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    EXPECT_GT( p2_rel, 1e-6 )
        << "a wrong occupancy did not change the potential";

    // P3: the true occupancy again, recompacted from the built lists.
    downward.set_cell_occupancy( cells );
    const auto pot3 = fix.solve();
    EXPECT_EQ( downward.active_m2l_pair_count(), active1 );
    const double p3_rel = max_rel_diff( pot1, pot3, num_local );
    EXPECT_LE( p3_rel, rel_tol )
        << "recompaction did not restore the true-occupancy potential";
    EXPECT_EQ( downward.interaction_list_build_count(), 1 );

    std::vector<CellInfo> cells_short( cells.begin(), cells.end() - 1 );
    EXPECT_THROW( downward.set_cell_occupancy( cells_short ),
                  std::invalid_argument );
}
} // namespace DownwardSweepTest

TEST( DownwardSweepCaching, setupTopologyNoneKeepsList )
{
    DownwardSweepTest::testSetupTopologyNoneKeepsList<TEST_MEMSPACE,
                                                      TEST_EXECSPACE>();
}

TEST( DownwardSweepCaching, occupancyCompaction )
{
    DownwardSweepTest::testOccupancyCompaction<TEST_MEMSPACE,
                                               TEST_EXECSPACE>();
}

//---------------------------------------------------------------------------//
// DownwardSweepCaching.opTableCacheLifecycle: the operator table assembled
// from the persistent cache is bitwise equal to the one a fresh sweep builds
// at the same cap, through the cache's whole lifecycle — a first fill, a
// growth (_grow_m2l_op_cache), a rebuild that realizes no new key, an explicit
// clear_m2l_op_cache(), and the cap-overflow clear. A device column that
// missed a clear or a growth gives a plausible field, so the guard is this
// comparison, not a field tolerance. On a host backend the sweep gathers from
// the host cache and holds no device copy; the comparison still holds.
//---------------------------------------------------------------------------//

namespace DownwardSweepTest
{
// Columns of b's table that are not bitwise equal to a's column for the same
// key, or whose key a lacks. Columns are matched by key.
template <class DS>
int countOpTableMismatches( const DS& a, const DS& b )
{
    const auto& keys_h = a.m2l_realized_keys();
    const auto& keys_d = b.m2l_realized_keys();
    EXPECT_EQ( keys_h.size(), keys_d.size() );

    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  a.m2l_op_table() );
    auto d = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  b.m2l_op_table() );
    EXPECT_EQ( h.extent( 0 ), d.extent( 0 ) );
    EXPECT_EQ( h.extent( 1 ), d.extent( 1 ) );
    EXPECT_EQ( h.extent( 2 ), d.extent( 2 ) );

    std::map<std::array<int, 5>, std::size_t> col_h;
    for ( std::size_t j = 0; j < keys_h.size(); j++ )
    {
        const auto& k = keys_h[j];
        col_h[{ k.max_d, k.dd, k.ii, k.jj, k.kk }] = j;
    }

    const std::size_t col_bytes =
        h.extent( 0 ) * h.extent( 1 ) *
        sizeof( typename decltype( h )::value_type );
    int bad = 0;
    for ( std::size_t j = 0; j < keys_d.size(); j++ )
    {
        const auto& k = keys_d[j];
        const auto it = col_h.find( { k.max_d, k.dd, k.ii, k.jj, k.kk } );
        if ( it == col_h.end() ||
             std::memcmp( &h( 0, 0, it->second ), &d( 0, 0, j ),
                          col_bytes ) != 0 )
            bad++;
    }
    return bad;
}

template <class TEST_MS, class TEST_ES>
void testOpTableCacheLifecycle()
{
    SweepFixture<TEST_MS, TEST_ES> fix;
    generate_uniform( fix.particles, 1000 );
    fix.setup();
    using DS = DownwardSweep<TEST_MS, TEST_ES, Kernel>;

    DS& device_path = fix.downward;
    int cur_cap = device_path.m2l_op_count_cap();

    auto set_cap = [&]( int cap )
    {
        cur_cap = cap;
        device_path.set_m2l_op_count_cap( cap );
    };
    auto build_and_compare = [&]( const char* stage )
    {
        DS fresh( MPI_COMM_WORLD );
        fresh.setup( fix.upward, fix.num_local, TopologyChange::Changed );
        fresh.set_m2l_op_count_cap( cur_cap );
        fresh.build_interaction_list_device( fix.comm_plan );
        device_path.invalidate_interaction_list();
        device_path.build_interaction_list_device( fix.comm_plan );
        EXPECT_GT( device_path.m2l_n_unique_ops(), 0 ) << stage;
        EXPECT_EQ( countOpTableMismatches( fresh, device_path ), 0 )
            << stage;
    };

    // First fill, held to one column so the next build must grow the cache.
    const int default_cap = device_path.m2l_op_count_cap();
    set_cap( 1 );
    build_and_compare( "first fill" );
    EXPECT_EQ( device_path.m2l_op_cache_size(), 1 );

    // Growth: the remaining keys are appended through _grow_m2l_op_cache.
    set_cap( default_cap );
    build_and_compare( "growth" );
    const int full = device_path.m2l_op_cache_size();
    EXPECT_GT( full, 1 );

    // No new key: every column comes from what earlier builds uploaded.
    const long long built = device_path.m2l_op_keys_built_count();
    build_and_compare( "no new key" );
    EXPECT_EQ( device_path.m2l_op_keys_built_count(), built );
    EXPECT_EQ( device_path.m2l_op_cache_size(), full );

    // Forced clear, then a refill.
    device_path.clear_m2l_op_cache();
    build_and_compare( "after clear_m2l_op_cache" );
    EXPECT_EQ( device_path.m2l_op_keys_built_count(), built + full );

    // A cap under the cache size empties it at the start of stage 4.
    const int small_cap = std::max( 1, full / 2 );
    const long long built_before_overflow =
        device_path.m2l_op_keys_built_count();
    set_cap( small_cap );
    build_and_compare( "after cap-overflow clear" );
    EXPECT_LE( device_path.m2l_op_cache_size(), small_cap );
    EXPECT_EQ( device_path.m2l_op_keys_built_count(),
               built_before_overflow + device_path.m2l_op_cache_size() );
}
} // namespace DownwardSweepTest

TEST( DownwardSweepCaching, opTableCacheLifecycle )
{
    DownwardSweepTest::testOpTableCacheLifecycle<TEST_MEMSPACE,
                                                 TEST_EXECSPACE>();
}

//---------------------------------------------------------------------------//
// DownwardSweepCaching.csrMatchesPlan: stage 5's CSRs, shared depth offsets
// and per-depth fallback table equal, element for element, a reference built
// on the host from the plan's interaction lists, the cells and
// m2l_realized_keys(). Kept targets are those found in key_to_cell_idx(),
// shared ones on rank 0 only, in (depth, target_idx) order and partitioned
// into non-shared and shared; sources in plan order; a pair's op_idx is its
// canonical key's column in m2l_realized_keys(), or -1 when the range guards
// refuse it or the key has no column. Fallback pairs (op_idx < 0) whose
// target depth is in [0, max_depth] fill the fallback table by target depth,
// targets in that order and each target's pairs in plan order. Checked at
// the default count cap and under half the realized key count, for
// LaplaceKernel and CartesianTaylorBasis. The comparator must also reject
// the reference with two pairs of one row swapped. The plan's
// m2l_emissions() hold exactly the pairs of its interaction lists.
//---------------------------------------------------------------------------//

namespace DownwardSweepTest
{
struct HostInteractionList
{
    std::vector<int> ns_targets, ns_offsets, ns_sources, ns_op_idx;
    std::vector<int> sh_targets, sh_offsets, sh_sources, sh_op_idx;
    std::vector<int> sh_depth_offsets;
    std::vector<int> fallback_targets, fallback_sources;
    std::vector<int> fallback_offsets;
};

template <class DS>
HostInteractionList hostInteractionList( const DS& sweep )
{
    const auto il = sweep.m2l_interaction_list();
    auto to_vec = []( const auto& v )
    {
        auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), v );
        return std::vector<int>( h.data(), h.data() + h.extent( 0 ) );
    };
    HostInteractionList out;
    out.ns_targets = to_vec( il.ns_targets );
    out.ns_offsets = to_vec( il.ns_offsets );
    out.ns_sources = to_vec( il.ns_sources );
    out.ns_op_idx = to_vec( il.ns_op_idx );
    out.sh_targets = to_vec( il.sh_targets );
    out.sh_offsets = to_vec( il.sh_offsets );
    out.sh_sources = to_vec( il.sh_sources );
    out.sh_op_idx = to_vec( il.sh_op_idx );
    out.sh_depth_offsets = il.sh_depth_offsets;
    out.fallback_targets = to_vec( il.fallback_targets );
    out.fallback_sources = to_vec( il.fallback_sources );
    out.fallback_offsets = il.fallback_offsets;
    return out;
}

// The reference list of the sweep's last build, from the plan.
template <class Fixture>
HostInteractionList expectedInteractionList( const Fixture& fix )
{
    using KernelT = typename Fixture::kernel;
    using DS = std::decay_t<decltype( fix.downward )>;
    using Key = typename DS::m2l_key_type;
    // DownwardSweep::M2L_KEY_OFFSET_MAX.
    constexpr int key_offset_max = 32;
    constexpr int key_dd_max = KernelT::m2l_key_dd_max;

    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const int max_depth = fix.upward.max_depth();
    const auto& key_to_idx = fix.upward.key_to_cell_idx();
    const auto h_cells = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), fix.upward.device_cells() );

    std::map<std::array<int, 5>, int> column;
    const auto& realized = fix.downward.m2l_realized_keys();
    for ( std::size_t i = 0; i < realized.size(); i++ )
    {
        const auto& k = realized[i];
        column.emplace( std::array<int, 5>{ k.max_d, k.dd, k.ii, k.jj, k.kk },
                        static_cast<int>( i ) );
    }

    auto op_idx_of = [&]( MortonKey t_key, MortonKey s_key )
    {
        int d_t, ix_t, iy_t, iz_t, d_s, ix_s, iy_s, iz_s;
        decode_morton( t_key, d_t, ix_t, iy_t, iz_t );
        decode_morton( s_key, d_s, ix_s, iy_s, iz_s );
        const int max_d = std::max( d_t, d_s );
        const int dd = d_s - d_t;
        auto offset = [&]( int i_s, int i_t )
        {
            const long long s = ( 2LL * i_s + 1 - ( 1LL << d_s ) )
                                * ( 1LL << ( max_d - d_s ) );
            const long long t = ( 2LL * i_t + 1 - ( 1LL << d_t ) )
                                * ( 1LL << ( max_d - d_t ) );
            return s - t;
        };
        const long long ii = offset( ix_s, ix_t );
        const long long jj = offset( iy_s, iy_t );
        const long long kk = offset( iz_s, iz_t );
        if ( max_d < 0 || max_d > max_depth || std::abs( dd ) > key_dd_max ||
             std::llabs( ii ) > key_offset_max ||
             std::llabs( jj ) > key_offset_max ||
             std::llabs( kk ) > key_offset_max )
            return -1;
        const Key key = KernelT::canonicalize_key(
            Key{ max_d, dd, static_cast<int>( ii ), static_cast<int>( jj ),
                 static_cast<int>( kk ) } );
        const auto it =
            column.find( std::array<int, 5>{ key.max_d, key.dd, key.ii,
                                             key.jj, key.kk } );
        return it == column.end() ? -1 : it->second;
    };

    struct Target
    {
        int depth;
        int idx;
        MortonKey key;
        bool shared;
        const std::vector<std::pair<MortonKey, int>>* sources;
    };
    std::vector<Target> targets;
    for ( const auto& [t_key, sources] :
          fix.comm_plan.m2l_interaction_lists() )
    {
        const auto it = key_to_idx.find( t_key );
        if ( it == key_to_idx.end() )
            continue;
        const auto& cell = h_cells( it->second );
        const bool shared = cell.owner_rank == OWNER_SHARED;
        if ( shared && rank != 0 )
            continue;
        targets.push_back(
            Target{ cell.depth, it->second, t_key, shared, &sources } );
    }
    std::sort( targets.begin(), targets.end(),
               []( const Target& a, const Target& b )
               {
                   return a.depth != b.depth ? a.depth < b.depth
                                             : a.idx < b.idx;
               } );

    HostInteractionList out;
    out.ns_offsets.push_back( 0 );
    out.sh_offsets.push_back( 0 );
    out.sh_depth_offsets.assign( max_depth + 2, 0 );
    std::vector<std::vector<std::pair<int, int>>> fallback_by_depth(
        max_depth + 1 );
    for ( const auto& t : targets )
    {
        auto& tgt = t.shared ? out.sh_targets : out.ns_targets;
        auto& off = t.shared ? out.sh_offsets : out.ns_offsets;
        auto& src = t.shared ? out.sh_sources : out.ns_sources;
        auto& op = t.shared ? out.sh_op_idx : out.ns_op_idx;
        tgt.push_back( t.idx );
        for ( const auto& [s_key, s_idx] : *t.sources )
        {
            const int o = op_idx_of( t.key, s_key );
            src.push_back( s_idx );
            op.push_back( o );
            if ( o < 0 && t.depth >= 0 && t.depth <= max_depth )
                fallback_by_depth[t.depth].emplace_back( t.idx, s_idx );
        }
        off.push_back( static_cast<int>( src.size() ) );
        if ( t.shared )
            for ( int d = t.depth + 1; d <= max_depth + 1; d++ )
                out.sh_depth_offsets[d]++;
    }
    out.fallback_offsets.assign( max_depth + 2, 0 );
    for ( int d = 0; d <= max_depth; d++ )
    {
        for ( const auto& [t, s] : fallback_by_depth[d] )
        {
            out.fallback_targets.push_back( t );
            out.fallback_sources.push_back( s );
        }
        out.fallback_offsets[d + 1] =
            static_cast<int>( out.fallback_targets.size() );
    }
    return out;
}

// Number of arrays of the two lists that differ; with report, each is
// printed. Row lengths are compared first (R3 of tasks/optimizations1.md):
// equal offsets with differing sources mean an ordering defect.
inline int countInteractionListDiffs( const HostInteractionList& a,
                                      const HostInteractionList& b,
                                      const std::string& stage, bool report )
{
    int n_diff = 0;
    auto cmp = [&]( const std::vector<int>& x, const std::vector<int>& y,
                    const char* what )
    {
        if ( x == y )
            return;
        ++n_diff;
        if ( !report )
            return;
        std::size_t first = 0;
        while ( first < x.size() && first < y.size() && x[first] == y[first] )
            ++first;
        ADD_FAILURE() << stage << ": " << what << " differ (sizes "
                      << x.size() << " and " << y.size()
                      << ", first difference at " << first << ")";
    };
    cmp( a.ns_targets, b.ns_targets, "nonshared targets" );
    cmp( a.ns_offsets, b.ns_offsets, "nonshared offsets" );
    cmp( a.ns_sources, b.ns_sources, "nonshared sources" );
    cmp( a.ns_op_idx, b.ns_op_idx, "nonshared op_idx" );
    cmp( a.sh_targets, b.sh_targets, "shared targets" );
    cmp( a.sh_offsets, b.sh_offsets, "shared offsets" );
    cmp( a.sh_sources, b.sh_sources, "shared sources" );
    cmp( a.sh_op_idx, b.sh_op_idx, "shared op_idx" );
    cmp( a.sh_depth_offsets, b.sh_depth_offsets, "shared depth offsets" );
    cmp( a.fallback_targets, b.fallback_targets, "fallback targets" );
    cmp( a.fallback_sources, b.fallback_sources, "fallback sources" );
    cmp( a.fallback_offsets, b.fallback_offsets, "fallback offsets" );
    return n_diff;
}

template <class TEST_MS, class TEST_ES, class KernelT>
void testCsrMatchesPlan( double softening, const char* basis )
{
    SweepFixture<TEST_MS, TEST_ES, KernelT> fix;
    generate_uniform( fix.particles, 1000 );
    fix.setup( softening );
    auto& sweep = fix.downward;

    auto build_and_compare = [&]( const char* cap )
    {
        const std::string stage = std::string( basis ) + ", " + cap;
        sweep.invalidate_interaction_list();
        sweep.build_interaction_list_device( fix.comm_plan );
        const auto actual = hostInteractionList( sweep );
        const auto expected = expectedInteractionList( fix );
        EXPECT_EQ( countInteractionListDiffs( actual, expected, stage, true ),
                   0 );

        // The reference with two pairs of one row swapped (source and op_idx
        // together, an ordering defect) must be rejected.
        auto swapped = expected;
        bool found = false;
        auto swap_in = [&]( const std::vector<int>& off,
                            std::vector<int>& src, std::vector<int>& op )
        {
            for ( std::size_t r = 0; !found && r + 1 < off.size(); r++ )
                if ( off[r + 1] - off[r] >= 2 )
                {
                    std::swap( src[off[r]], src[off[r] + 1] );
                    std::swap( op[off[r]], op[off[r] + 1] );
                    found = true;
                }
        };
        swap_in( swapped.ns_offsets, swapped.ns_sources, swapped.ns_op_idx );
        swap_in( swapped.sh_offsets, swapped.sh_sources, swapped.sh_op_idx );
        ASSERT_TRUE( found ) << stage << ": no row with two pairs";
        EXPECT_GT( countInteractionListDiffs( actual, swapped, stage, false ),
                   0 )
            << stage;
    };

    build_and_compare( "default cap" );

    std::size_t n_list_pairs = 0;
    for ( const auto& kv : fix.comm_plan.m2l_interaction_lists() )
        n_list_pairs += kv.second.size();
    EXPECT_EQ( fix.comm_plan.m2l_emissions().size(), n_list_pairs );

    const int n_keys = sweep.m2l_n_unique_ops();
    ASSERT_GT( n_keys, 0 );
    const int small_cap = std::max( 1, n_keys / 2 );
    sweep.set_m2l_op_count_cap( small_cap );
    build_and_compare( "count cap" );
    EXPECT_GT( sweep.total_fallback_pair_count(), 0 );
}
} // namespace DownwardSweepTest

TEST( DownwardSweepCaching, csrMatchesPlan )
{
    DownwardSweepTest::testCsrMatchesPlan<TEST_MEMSPACE, TEST_EXECSPACE,
                                          DownwardSweepTest::Kernel>(
        0.0, "LaplaceKernel" );
    // CartesianTaylorBasis has no expansion of the unsoftened kernel.
    DownwardSweepTest::testCsrMatchesPlan<
        TEST_MEMSPACE, TEST_EXECSPACE, CartesianTaylorBasis<double, 3>>(
        1.0e-3, "CartesianTaylorBasis" );
}

//---------------------------------------------------------------------------//

namespace DownwardSweepTest
{
// The device interaction list built from an M2LListStorage::EmissionsOnly
// plan equals, array for array (CSR, every op_idx, the fallback table), the
// one built from the fixture's Materialized plan of the same cells and owner
// map, with the default operator cap and with a count cap that sends pairs
// to the fallback.
template <class TEST_MS, class TEST_ES, class KernelT>
void testEmissionsOnlyListMatches( double softening, const char* basis )
{
    SweepFixture<TEST_MS, TEST_ES, KernelT> fix;
    generate_uniform( fix.particles, 1000 );
    fix.setup( softening );
    auto& sweep = fix.downward;
    ASSERT_EQ( fix.comm_plan.built_m2l_list_storage(),
               M2LListStorage::Materialized );

    CommunicationPlan<TEST_MS, TEST_ES> lean_plan( MPI_COMM_WORLD,
                                                   get_test_mac_theta() );
    lean_plan.set_m2l_list_storage( M2LListStorage::EmissionsOnly );
    lean_plan.build( fix.builder.cells(), fix.partitioner.cell_owner_map(),
                     fix.p.replication_depth );
    ASSERT_EQ( lean_plan.built_m2l_list_storage(),
               M2LListStorage::EmissionsOnly );

    DownwardSweep<TEST_MS, TEST_ES, KernelT> lean_sweep( MPI_COMM_WORLD );
    if ( softening > 0.0 )
    {
        M2LKernelParams kernel_params;
        kernel_params.softening = softening;
        lean_sweep.set_m2l_kernel_params( kernel_params );
    }
    lean_sweep.set_root_half_width( fix.builder.root_half_width() );
    lean_sweep.setup( fix.upward, fix.num_local, TopologyChange::Changed );

    auto build_and_compare = [&]( const char* cap )
    {
        const std::string stage = std::string( basis ) + ", " + cap +
                                  ", Materialized vs EmissionsOnly plan";
        sweep.invalidate_interaction_list();
        sweep.build_interaction_list_device( fix.comm_plan );
        lean_sweep.invalidate_interaction_list();
        lean_sweep.build_interaction_list_device( lean_plan );
        const auto full_list = hostInteractionList( sweep );
        const auto lean_list = hostInteractionList( lean_sweep );
        EXPECT_EQ(
            countInteractionListDiffs( full_list, lean_list, stage, true ),
            0 );
    };

    build_and_compare( "default cap" );

    const int n_keys = sweep.m2l_n_unique_ops();
    ASSERT_GT( n_keys, 0 );
    const int small_cap = std::max( 1, n_keys / 2 );
    sweep.set_m2l_op_count_cap( small_cap );
    lean_sweep.set_m2l_op_count_cap( small_cap );
    build_and_compare( "count cap" );
    EXPECT_GT( lean_sweep.total_fallback_pair_count(), 0 );
}
} // namespace DownwardSweepTest

TEST( DownwardSweepCaching, emissionsOnlyListMatches )
{
    DownwardSweepTest::testEmissionsOnlyListMatches<
        TEST_MEMSPACE, TEST_EXECSPACE, DownwardSweepTest::Kernel>(
        0.0, "LaplaceKernel" );
    DownwardSweepTest::testEmissionsOnlyListMatches<
        TEST_MEMSPACE, TEST_EXECSPACE, CartesianTaylorBasis<double, 3>>(
        1.0e-3, "CartesianTaylorBasis" );
}

//---------------------------------------------------------------------------//
// DownwardSweepTwoScale: the non-uniform fixture the tree-opt measurements
// are taken on (T1 of tasks/tree-opt.md).
//
// WHY A NEW DRAW RATHER THAN THE CLUSTERED ONE IN tstMultiSolve.hpp. That
// draw's refusals were measured per-reason first (T1 step 1, recorded in
// tasks/tree-opt-progress-log.md): all of them are range-guard refusals, and
// within the range guard all of them are OFFSET refusals -- its occupancy
// never passes depth 6, so |dd| can never exceed LaplaceKernel's
// m2l_key_dd_max of 6 and the dd half of the guard is unreachable there. It
// has no large depth difference to offer, which is the one property the tasks
// built on this fixture need. Hence a two-scale draw: a dense cluster that
// refines several levels below ncrit, beside a sparse halo whose cells reach
// ncrit immediately and stop as shallow leaves. A single Gaussian does not
// guarantee that; a large density ratio over a short distance does.
//---------------------------------------------------------------------------//

namespace DownwardSweepTest
{
// The two-scale draw is CanopyTest::generate_two_scale: a blob whose
// refinement does not terminate until depth 7-8 at ncrit 8, beside a halo
// that reaches ncrit at depth 2-4. That spread is the fixture's reason for
// existing; testTwoScaleTreeHasShallowAndDeepLeaves asserts it rather than
// trusting it. The skirt (A1 of tasks/tree-opt.md) occupies the cells beside
// the blob at depth 5, so they stop as leaves against the blob's depth 7-8
// leaves; without it those cells are empty, not in the cell list, and no
// shallow leaf TOUCHES a deep one (touching-leaf level difference 1 at np 2,
// 5 and 6).

// Geometry of the graded draw (B0b of tasks/tree-opt.md), in DOMAIN units:
// r = R_MIN * (R_MAX / R_MIN)^u, u ~ U(0,1), isotropic about the centre.
// Density falls as r^-3, so the leaf depth drops one level per octave of r
// and every shell boundary is a one-level step -- the geometry that admits
// the most |dd| = 1 pairs inside the range guard. Six octaves put leaves at
// depths 2-8 at ncrit = 8, max_depth = 8.
constexpr double TWO_SCALE_GRADED_CENTER = 0.5;
constexpr double TWO_SCALE_GRADED_R_MAX = 0.45;
constexpr double TWO_SCALE_GRADED_R_MIN = TWO_SCALE_GRADED_R_MAX / 64.0;

// Graded positions, charges in [0.1, 1.0], seeded 42 + 7919 * rank. A
// position outside [0, 1)^3 is REJECTED and redrawn, not clamped: clamping
// would pile particles onto the box faces. At the constants above the sphere
// lies inside the box, so the rejection never fires.
void generate_graded_particles( AoSoA_t& particles, int num_particles,
                                int rank )
{
    std::mt19937 gen( 42 + rank * 7919 );
    std::uniform_real_distribution<double> u_dist( 0.0, 1.0 );
    std::uniform_real_distribution<double> cos_dist( -1.0, 1.0 );
    std::uniform_real_distribution<double> phi_dist( 0.0,
                                                     2.0 * std::acos( -1.0 ) );
    std::uniform_real_distribution<double> q_dist( 0.1, 1.0 );

    CanopyTest::fill_particles(
        particles, num_particles,
        [&]( auto& h, int i )
        {
            double x[3];
            bool inside = false;
            while ( !inside )
            {
                const double r =
                    TWO_SCALE_GRADED_R_MIN *
                    std::pow( TWO_SCALE_GRADED_R_MAX / TWO_SCALE_GRADED_R_MIN,
                              u_dist( gen ) );
                const double ct = cos_dist( gen );
                const double st = std::sqrt( 1.0 - ct * ct );
                const double phi = phi_dist( gen );
                x[0] = TWO_SCALE_GRADED_CENTER + r * st * std::cos( phi );
                x[1] = TWO_SCALE_GRADED_CENTER + r * st * std::sin( phi );
                x[2] = TWO_SCALE_GRADED_CENTER + r * ct;
                inside = true;
                for ( int d = 0; d < 3; d++ )
                    inside = inside && x[d] >= 0.0 && x[d] < 1.0;
            }
            auto pos = Cabana::slice<Position>( h );
            for ( int d = 0; d < 3; d++ )
                pos( i, d ) = x[d];
            Cabana::slice<Charge>( h )( i, 0 ) = q_dist( gen );
        } );
}

// Which draw TwoScaleFixture builds its tree over.
enum class TwoScaleDraw
{
    TwoScale, // CanopyTest::generate_two_scale: T1's fixture
    Graded    // generate_graded_particles: B0b's cross-level-dense tree
};

inline const char* to_string( TwoScaleDraw draw )
{
    return draw == TwoScaleDraw::Graded ? "graded" : "two-scale";
}

// A SweepFixture over the selected draw (two-scale by default), set up.
//
// TEMPLATED ON THE FAR-FIELD TYPE, not fixed to this file's `Kernel`, because
// B0 reads its numbers out of this same fixture for both CartesianTaylorBasis
// and LaplaceKernel and the two must be the same tree.
//
// THE COLUMN CAP IS LEFT AT ITS DEFAULT, deliberately. An uncapped sweep can
// refuse a pair a column for exactly one reason, representability, so a
// non-zero range_guard reading here is unambiguous and count_cap must be 0.
//
// Tree: ncrit 8 (leaf capacity, global count), max_depth 8 (the blob reaches
// 7-8 at this ncrit), bounding-box padding 0.1, replication depth 2. The MAC
// angle defaults to 0.3, tighter than the solver's 0.5 on purpose: a tighter
// theta descends further before admitting a pair, which is what puts admitted
// pairs at the deep end of the tree where an offset can exceed
// M2L_KEY_OFFSET_MAX = 32 half-widths at that depth.
// tree_balance_max_level_delta: TreeBuilder's balancing knob, in levels; off
// by default. Only A2's cases set it.
template <class TEST_MS, class TEST_ES, class FarField = Kernel>
struct TwoScaleFixture : SweepFixture<TEST_MS, TEST_ES, FarField>
{
    // GLOBAL particle count, split across ranks below -- NOT per rank. The
    // tree is built from the global set, so a per-rank count would make the
    // tree deeper and the blob's interaction list larger at every added rank:
    // measured, a per-rank 1200 ran the two cases in 8 s at np 4 and had not
    // finished at 300 s by np 5. A fixed global count also makes the rank
    // counts comparable to each other, which is the whole point of reading
    // B0/A1/C1's numbers per (nprocs, rank) off one fixture.
    static constexpr int num_particles_global = 1200;
    // Plummer softening LENGTH eps, domain units; the kernel's b is eps^2.
    // Positive because CartesianTaylorBasis aborts on b <= 0. It moves no
    // integer key and no interaction-list entry, and nothing here asserts
    // accuracy, so its value is otherwise arbitrary.
    static constexpr double softening = 1.0e-3;

    TwoScaleDraw draw;

    explicit TwoScaleFixture( TwoScaleDraw draw_in = TwoScaleDraw::TwoScale,
                              double mac_theta = 0.3,
                              bool quantize_root_half_width = false,
                              int tree_balance_max_level_delta =
                                  TREE_BALANCE_OFF )
        : SweepFixture<TEST_MS, TEST_ES, FarField>(
              { 8, 8, 0.1, 2, mac_theta, quantize_root_half_width,
                tree_balance_max_level_delta } )
        , draw( draw_in )
    {
        int rank, nprocs;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

        // Split the global count across ranks, remainder to the low ranks,
        // so the global set is the same size at every rank count.
        const int num_particles = num_particles_global / nprocs +
                                  ( rank < num_particles_global % nprocs );

        if ( draw == TwoScaleDraw::Graded )
            generate_graded_particles( this->particles, num_particles, rank );
        else
            CanopyTest::generate_two_scale<Position, Charge>(
                this->particles, num_particles, rank );
        this->setup( softening );
    }
};

// THE FIXTURE'S CONTRACT, and the reason it is an assertion and not a print:
// a later change to ncrit, to max_depth or to the draw could flatten this tree
// to a uniform one, on which the range-guard counter reads 0 everywhere and
// every measurement built on the fixture becomes a measurement of nothing that
// still passes. Risk R7 in tasks/tree-opt.md. So the geometry is asserted at
// the source.
template <class TEST_MS, class TEST_ES>
void testTwoScaleTreeHasShallowAndDeepLeaves()
{
    TwoScaleFixture<TEST_MS, TEST_ES> fix;
    fix.solve();

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const std::vector<int> cells_at_depth = fix.downward.m2l_cells_at_depth();

    // Occupied depths, and the shallowest and deepest of them. Depth 0 is the
    // root and is occupied on every tree, so it is the depths BELOW it that
    // carry the claim.
    int n_occupied = 0;
    int deepest = -1;
    for ( std::size_t d = 0; d < cells_at_depth.size(); ++d )
    {
        if ( cells_at_depth[d] <= 0 )
            continue;
        ++n_occupied;
        deepest = static_cast<int>( d );
    }

    // The shallowest depth at which refinement STOPS for some cell: occupancy
    // falls from d to d+1, so at least one occupied cell at d has no children
    // and is a leaf. "Shallowest OCCUPIED depth" would not do -- depth 0 is
    // the root and is occupied on every tree ever built, uniform ones
    // included, so asserting on it asserts nothing.
    int shallowest_leaf = -1;
    for ( std::size_t d = 1; d + 1 < cells_at_depth.size(); ++d )
    {
        if ( cells_at_depth[d] > 0 &&
             cells_at_depth[d] > cells_at_depth[d + 1] )
        {
            shallowest_leaf = static_cast<int>( d );
            break;
        }
    }

    std::string depth_occ;
    for ( std::size_t d = 0; d < cells_at_depth.size(); ++d )
    {
        depth_occ += std::to_string( cells_at_depth[d] );
        if ( d + 1 < cells_at_depth.size() )
            depth_occ += ",";
    }

    // Step 8's record line: every number a later task reads out of this
    // fixture, on one line, per (nprocs, rank). Printed before the assertions
    // so a failing rank still contributes its numbers to the log.
    std::printf( "[two-scale] nprocs %d rank %d num_local %d "
                 "range_guard %lld count_cap %lld depth_dropped %lld "
                 "total_fallback %lld unique_ops %d demanded_ops %d "
                 "realized_keys %d occupied_depths %d shallowest_leaf %d "
                 "deepest %d cells_at_depth [%s]\n",
                 nprocs, rank, fix.num_local,
                 fix.downward.m2l_n_fallback_pairs_range_guard(),
                 fix.downward.m2l_n_fallback_pairs_count_cap(),
                 fix.downward.m2l_n_fallback_pairs_depth_dropped(),
                 fix.downward.total_fallback_pair_count(),
                 fix.downward.m2l_n_unique_ops(),
                 fix.downward.m2l_n_demanded_ops(),
                 static_cast<int>( fix.downward.m2l_realized_keys().size() ),
                 n_occupied, shallowest_leaf, deepest, depth_occ.c_str() );
    std::fflush( stdout );

    EXPECT_GE( n_occupied, 3 )
        << "the two-scale tree has fewer than three occupied depths, so it is "
           "not the shallow-beside-deep geometry every tree-opt measurement "
           "assumes (cells_at_depth = [" << depth_occ << "])";

    // A shallow leaf beside a deep subtree, stated as its two halves. Both
    // matter -- a uniformly deep tree has no shallow leaf and a uniformly
    // shallow one has no deep subtree, and neither carries a level
    // difference.
    ASSERT_GE( shallowest_leaf, 1 )
        << "occupancy never falls going deeper, so no cell below the root "
           "terminated as a leaf and this tree is uniformly refined "
           "(cells_at_depth = [" << depth_occ << "])";
    EXPECT_LE( shallowest_leaf, 4 )
        << "the shallowest leaf is deeper than level 4: the halo did not "
           "reach ncrit early, so there are no shallow leaves "
           "(cells_at_depth = [" << depth_occ << "])";
    EXPECT_GE( deepest, 6 )
        << "no deep occupied depth: the blob did not force refinement below "
           "the halo's level (cells_at_depth = [" << depth_occ << "])";
    EXPECT_GE( deepest - shallowest_leaf, 2 )
        << "a shallow leaf and the deepest cell are under 2 levels apart, so "
           "no pair in this tree carries the depth difference the fixture "
           "exists to produce (cells_at_depth = [" << depth_occ << "])";
}

// The refusal claim: on this geometry the range guard actually fires, and the
// count cap -- left at its default, so unbounded -- does not. The second half
// is what makes the first unambiguous.
template <class TEST_MS, class TEST_ES>
void testTwoScaleRefusalsAreRangeGuard()
{
    TwoScaleFixture<TEST_MS, TEST_ES> fix;
    fix.solve();

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const long long range_guard =
        fix.downward.m2l_n_fallback_pairs_range_guard();
    const long long count_cap =
        fix.downward.m2l_n_fallback_pairs_count_cap();
    const long long depth_dropped =
        fix.downward.m2l_n_fallback_pairs_depth_dropped();
    const long long total = fix.downward.total_fallback_pair_count();

    std::printf( "[two-scale-refusals] nprocs %d rank %d range_guard %lld "
                 "count_cap %lld depth_dropped %lld total_fallback %lld "
                 "op_count_cap %d\n",
                 nprocs, rank, range_guard, count_cap, depth_dropped, total,
                 fix.downward.m2l_op_count_cap() );
    std::fflush( stdout );

#ifdef CANOPY_ENABLE_PROFILING
    // Sum over ranks: the assertion the exit criterion names is "at least one
    // rank", because the partition decides which rank carries the deep
    // subtree and that assignment is not reproducible above two ranks
    // (risk R6). A per-rank EXPECT_GT would be asserting the partition.
    long long global_range_guard = 0;
    MPI_Allreduce( &range_guard, &global_range_guard, 1, MPI_LONG_LONG,
                   MPI_SUM, MPI_COMM_WORLD );

    EXPECT_GT( global_range_guard, 0 )
        << "no pair in the two-scale tree was refused a key by the range "
           "guard, so this fixture measures nothing. Either the tree "
           "flattened (see testTwoScaleTreeHasShallowAndDeepLeaves) or "
           "M2L_KEY_OFFSET_MAX / KernelType::m2l_key_dd_max was raised past "
           "what this geometry produces";

    // The column cap is at its default here, so a budget refusal is not
    // available and every refusal above is a representability refusal.
    EXPECT_EQ( count_cap, 0 )
        << "a pair was refused a column by the count cap on a sweep whose "
           "cap was never set, which would make the range_guard reading "
           "above ambiguous";

    // A dropped pair is a contribution that is never evaluated at all -- not
    // through a column and not through the fallback.
    EXPECT_EQ( depth_dropped, 0 )
        << "a refused pair was placed in neither an operator column nor the "
           "fallback table, so its contribution is missing from the solve";

    // The two reasons partition the fallback population exactly.
    EXPECT_EQ( range_guard + count_cap, total )
        << "the per-reason counters do not sum to the fallback total, so at "
           "least one refusal path is unaccounted for";
#else
    // Built without CANOPY_ENABLE_PROFILING: all three read -1, the
    // "unavailable" sentinel, and NEVER 0 -- 0 is a legal count for each of
    // them, so a 0 here would be indistinguishable from a real measurement of
    // no refusals.
    EXPECT_EQ( range_guard, -1 );
    EXPECT_EQ( count_cap, -1 );
    EXPECT_EQ( depth_dropped, -1 );

    // The sum identity is SKIPPED, not evaluated: -1 + -1 against a real
    // total is a claim about nothing, and a check that "passed" on sentinels
    // would be a vacuous pass.
    if ( rank == 0 )
        std::printf( "[two-scale-refusals] sum identity SKIPPED: built "
                     "without CANOPY_ENABLE_PROFILING, counters are "
                     "sentinels\n" );
    std::fflush( stdout );
#endif
}

// B0 of tasks/tree-opt.md: how many admitted operator columns differ from
// another only in dd. CartesianTaylorBasis's operator ignores dd
// (Canopy_CartesianTaylorBasis.hpp, m2l_operator_block), so for it
// admitted / distinct-ignoring-dd is the factor a dd-free key would remove.
// LaplaceKernel's operator does depend on dd, so its figure is the control,
// not a saving. A measurement: the only assertion on the counts is the
// by-construction distinct <= admitted.
//
// `tag` and `context` name the counts line: B0's case prints "[b0-dd] basis
// ..." unchanged, B0b's prefixes its draw and angle. The [dd-hist] line
// (B0b step 1) histograms the admitted keys by signed dd = d_s - d_t, from
// -m2l_key_dd_max to +m2l_key_dd_max; the range guard admits nothing outside,
// so `outside` must read 0. Returns the number of admitted keys with dd != 0.
template <class FarField, class Fixture>
long long reportTwoScaleDdDuplicates( const char* basis, const Fixture& fix,
                                      int nprocs, int rank,
                                      const char* tag = "b0-dd",
                                      const std::string& context = "" )
{
    const auto& keys = fix.downward.m2l_realized_keys();
    std::set<std::array<int, 4>> distinct;
    constexpr int dd_max = FarField::m2l_key_dd_max;
    std::array<long long, 2 * dd_max + 1> hist{};
    long long outside = 0;
    for ( const auto& k : keys )
    {
        distinct.insert( { k.max_d, k.ii, k.jj, k.kk } );
        if ( std::abs( k.dd ) <= dd_max )
            ++hist[k.dd + dd_max];
        else
            ++outside;
    }

    const long long admitted = static_cast<long long>( keys.size() );
    const long long n_distinct = static_cast<long long>( distinct.size() );
    const long long bytes_per_key =
        static_cast<long long>( FarField::bytes_per_key );
    const long long cross_level = admitted - hist[dd_max];

    std::printf( "[%s] %sbasis %s nprocs %d rank %d admitted %lld "
                 "distinct_no_dd %lld factor %.4f demanded_ops %d "
                 "bytes_per_key %lld admitted_bytes %lld "
                 "distinct_bytes %lld\n",
                 tag, context.c_str(), basis, nprocs, rank, admitted,
                 n_distinct,
                 n_distinct > 0 ? double( admitted ) / double( n_distinct )
                                : 1.0,
                 fix.downward.m2l_n_demanded_ops(), bytes_per_key,
                 admitted * bytes_per_key, n_distinct * bytes_per_key );

    std::string hist_str;
    for ( int dd = -dd_max; dd <= dd_max; ++dd )
    {
        hist_str += std::to_string( dd ) + ":" +
                    std::to_string( hist[dd + dd_max] );
        if ( dd < dd_max )
            hist_str += " ";
    }
    std::printf( "[dd-hist] draw %s theta %.2f basis %s nprocs %d rank %d "
                 "admitted %lld cross_level %lld outside %lld hist [%s]\n",
                 to_string( fix.draw ), fix.p.mac_theta, basis, nprocs, rank,
                 admitted, cross_level, outside, hist_str.c_str() );
    std::fflush( stdout );

    EXPECT_LE( n_distinct, admitted )
        << basis << ": more distinct (max_d, ii, jj, kk) tuples than "
                    "admitted keys, so the count itself is wrong";
    return cross_level;
}

template <class TEST_MS, class TEST_ES>
void testTwoScaleDdDuplicates()
{
    using CTBasis = CartesianTaylorBasis<double, 3, 1>;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    TwoScaleFixture<TEST_MS, TEST_ES, CTBasis> ct;
    ct.solve();
    reportTwoScaleDdDuplicates<CTBasis>( "CartesianTaylor", ct, nprocs,
                                         rank );

    TwoScaleFixture<TEST_MS, TEST_ES, Kernel> laplace;
    laplace.solve();
    reportTwoScaleDdDuplicates<Kernel>( "Laplace", laplace, nprocs, rank );

    // The control means something only on the same tree.
    EXPECT_EQ( ct.downward.m2l_cells_at_depth(),
               laplace.downward.m2l_cells_at_depth() );
}

// B0b of tasks/tree-opt.md: B0's count on the graded draw, beside T1's draw,
// at the fixture's angle and the solver default. Its contract, on a basis
// whose key keeps dd (key_needs_dd): the graded tree admits more cross-level
// (dd != 0) keys, summed over ranks, than T1's at the same rank count and
// angle -- otherwise it tests nothing B0 did not. On a basis that zeroes dd
// (B1), the cross-level count must instead be 0 on every rank, which checks
// that the trait reaches the table. No threshold on the factor.
template <class TEST_MS, class TEST_ES>
void testGradedDdDuplicates()
{
    using CTBasis = CartesianTaylorBasis<double, 3, 1>;
    // The draw under test. Pointing it at TwoScaleDraw::TwoScale is the
    // failure direction: the contract below must then fail.
    const TwoScaleDraw graded = TwoScaleDraw::Graded;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    for ( const double theta : { 0.3, 0.5 } )
    {
        // Cross-level admitted keys on this rank, [draw][basis], draw 0 the
        // two-scale baseline and 1 the graded draw; basis 0 CT, 1 Laplace.
        long long cross[2][2] = {};
        for ( int di = 0; di < 2; ++di )
        {
            const TwoScaleDraw draw = di == 0 ? TwoScaleDraw::TwoScale : graded;
            char context[64];
            std::snprintf( context, sizeof( context ), "draw %s theta %.2f ",
                           to_string( draw ), theta );

            TwoScaleFixture<TEST_MS, TEST_ES, CTBasis> ct( draw, theta );
            ct.solve();
            cross[di][0] = reportTwoScaleDdDuplicates<CTBasis>(
                "CartesianTaylor", ct, nprocs, rank, "b0b-dd", context );

            TwoScaleFixture<TEST_MS, TEST_ES, Kernel> laplace( draw, theta );
            laplace.solve();
            cross[di][1] = reportTwoScaleDdDuplicates<Kernel>(
                "Laplace", laplace, nprocs, rank, "b0b-dd", context );

            EXPECT_EQ( ct.downward.m2l_cells_at_depth(),
                       laplace.downward.m2l_cells_at_depth() );

            // Leaves per depth of the global tree, so the log shows how many
            // depths the draw actually spans.
            std::vector<int> leaves( ct.p.max_depth + 1, 0 );
            for ( const auto& c : ct.builder.cells() )
                if ( c.is_leaf && c.depth >= 0 && c.depth <= ct.p.max_depth )
                    ++leaves[c.depth];
            int leaf_depths = 0;
            std::string leaf_str;
            for ( std::size_t d = 0; d < leaves.size(); ++d )
            {
                leaf_depths += leaves[d] > 0;
                leaf_str += std::to_string( leaves[d] );
                if ( d + 1 < leaves.size() )
                    leaf_str += ",";
            }
            std::printf( "[b0b-tree] %snprocs %d rank %d leaf_depths %d "
                         "leaves_at_depth [%s]\n",
                         context, nprocs, rank, leaf_depths,
                         leaf_str.c_str() );
            std::fflush( stdout );
        }

        const char* basis_name[2] = { "CartesianTaylor", "Laplace" };
        const bool needs_dd[2] = { CTBasis::key_needs_dd,
                                   Kernel::key_needs_dd };
        for ( int b = 0; b < 2; ++b )
        {
            long long sum[2] = {};
            MPI_Allreduce( &cross[0][b], &sum[0], 1, MPI_LONG_LONG, MPI_SUM,
                           MPI_COMM_WORLD );
            MPI_Allreduce( &cross[1][b], &sum[1], 1, MPI_LONG_LONG, MPI_SUM,
                           MPI_COMM_WORLD );
            if ( rank == 0 )
                std::printf( "[b0b-cross] theta %.2f basis %s nprocs %d "
                             "two-scale %lld graded %lld\n",
                             theta, basis_name[b], nprocs, sum[0], sum[1] );
            std::fflush( stdout );
            if ( !needs_dd[b] )
            {
                for ( int di = 0; di < 2; ++di )
                    EXPECT_EQ( cross[di][b], 0 )
                        << basis_name[b] << " at theta " << theta
                        << ", draw " << ( di == 0 ? "two-scale" : "graded" )
                        << ": key_needs_dd is false, yet a realized key "
                           "carries dd != 0, so canonicalize_key did not "
                           "reach the table";
                continue;
            }
            EXPECT_GT( sum[1], sum[0] )
                << basis_name[b] << " at theta " << theta
                << ": the graded draw admits no more cross-level (dd != 0) "
                   "keys, summed over ranks, than T1's two-scale draw, so it "
                   "tests nothing B0 did not";
        }
    }
}

// B2 of tasks/tree-opt.md: the operator cache survives a rebuild whose box
// stays inside one octave, knob on, and is rebuilt in full otherwise. One
// downward sweep, two builds of the SAME particles, the second by a builder
// whose symmetric bounding-box padding is larger (so the box keeps its centre
// and only its half-width grows); ncrit_tolerance_factor is unchanged. The
// per-build increment of m2l_op_keys_built_count() is read on every rank.
//
//   in-octave, knob on:   the quantized width and the key set are unchanged,
//                         so the increment is 0;
//   in-octave, knob off:  the sweep is told a new width, so the whole cache
//                         is rebuilt: increment == m2l_n_unique_ops();
//   cross-octave, knob on: the quantized width doubles, increment as knob off.
//
// Either cache assertion alone is satisfied by a cache that always reuses or
// always clears (R4); the three together are not.
template <class TEST_MS, class TEST_ES>
void testRootWidthQuantizationRetainsCache()
{
    using CTBasis = CartesianTaylorBasis<double, 3, 1>;
    static_assert( CTBasis::key_needs_level,
                   "the retention case needs a basis whose cache a width "
                   "change clears" );

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    struct Arm
    {
        const char* name;
        bool quantize;
        // Second build's per-face padding, a fraction of the axis width; the
        // first build uses the fixture's own (0.1). The expanded half-width
        // grows by the factor (1 + 2 tol2) / 1.2: 1.17 for the in-octave arms
        // (that it stays in one octave on this draw is asserted below), 2.08
        // for the cross-octave one, and a factor >= 2 always crosses one.
        double tol2;
        bool expect_retained;
    };
    const Arm arms[] = { { "in-octave", true, 0.2, true },
                         { "in-octave", false, 0.2, false },
                         { "cross-octave", true, 0.75, false } };

    for ( const Arm& arm : arms )
    {
        TwoScaleFixture<TEST_MS, TEST_ES, CTBasis> fix(
            TwoScaleDraw::TwoScale, 0.3, arm.quantize );
        fix.solve();
        const double w1 = fix.downward.root_half_width();
        const long long built1 = fix.downward.m2l_op_keys_built_count();
        const int unique1 = fix.downward.m2l_n_unique_ops();

        TreeBuilder<TEST_MS, TEST_ES> wider(
            MPI_COMM_WORLD, fix.p.ncrit, fix.p.max_depth,
            std::array<double, 6>{ arm.tol2, arm.tol2, arm.tol2, arm.tol2,
                                   arm.tol2, arm.tol2 },
            fix.p.tolerance, arm.quantize );
        fix.rebuild_with( wider );
        fix.solve();
        const double w2 = fix.downward.root_half_width();
        const long long inc =
            fix.downward.m2l_op_keys_built_count() - built1;
        const int unique2 = fix.downward.m2l_n_unique_ops();

        std::printf( "[b2-retain] arm %s quantize %d nprocs %d rank %d "
                     "w1 %.17g w2 %.17g keys_built_inc %lld unique1 %d "
                     "unique2 %d\n",
                     arm.name, arm.quantize ? 1 : 0, nprocs, rank, w1, w2,
                     inc, unique1, unique2 );
        std::fflush( stdout );

        // The arm's premise, so a draw whose box sits near an octave edge
        // fails here rather than as a cache defect.
        EXPECT_EQ( w1, fix.builder.root_half_width() );
        EXPECT_EQ( w2, wider.root_half_width() );
        EXPECT_EQ( w1 == w2, arm.expect_retained )
            << arm.name << " quantize " << arm.quantize << ": w1 " << w1
            << " w2 " << w2;
        // Summed over ranks: a rank can own no admitted pair at all (np 5
        // rank 2, knob on).
        int unique1_sum = 0;
        MPI_Allreduce( &unique1, &unique1_sum, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        EXPECT_GT( unique1_sum, 0 ) << "no column was admitted: vacuous";

        if ( arm.expect_retained )
        {
            EXPECT_EQ( inc, 0 )
                << "knob on, box inside one octave: the cache should have "
                   "survived the rebuild, rank "
                << rank;
            EXPECT_EQ( unique2, unique1 );
        }
        else
        {
            EXPECT_EQ( inc, unique2 )
                << arm.name << " quantize " << arm.quantize
                << ": a width change must rebuild every admitted column, "
                   "rank "
                << rank;
        }
    }
}

// A1 of tasks/tree-opt.md: how far apart in depth touching leaves are, and how
// many cells a balance to within `delta` levels would add. A model of the
// balance over builder.cells(), not an implementation of it.
//
// Leaves touch if their closed cubes meet: face, edge or corner. A cell is
// (depth d, integer anchor a), in units of a depth-d cell width; the bits of
// a are the key's octants, bit 0 x, bit 1 y, bit 2 z (which_octant).
struct BalanceCellCoord
{
    int depth;
    long long a[3];
};

inline BalanceCellCoord balance_decode( MortonKey k )
{
    BalanceCellCoord c{ key_depth( k ), { 0, 0, 0 } };
    for ( int l = c.depth - 1; l >= 0; --l )
    {
        const int oct = static_cast<int>( ( k >> ( 3 * l ) ) & 7 );
        for ( int ax = 0; ax < 3; ++ax )
            c.a[ax] = 2 * c.a[ax] + ( ( oct >> ax ) & 1 );
    }
    return c;
}

inline MortonKey balance_encode( int depth, const long long a[3] )
{
    MortonKey k = ROOT_KEY;
    for ( int l = depth - 1; l >= 0; --l )
    {
        int oct = 0;
        for ( int ax = 0; ax < 3; ++ax )
            oct |= static_cast<int>( ( a[ax] >> l ) & 1 ) << ax;
        k = child_key( k, oct );
    }
    return k;
}

// The tree as a key -> is_leaf map. Occupied cells only, as in cells().
using BalanceTree = std::map<MortonKey, bool>;

// The touching leaves of `leaf` at its own depth or shallower. A deeper
// neighbour is found from its own side, so over all leaves this enumerates
// every touching pair. For each of the 26 same-depth cells beside `leaf`, the
// first existing cell walking up its ancestors is either a leaf (the
// neighbour), the same-depth cell itself as an internal cell (deeper
// neighbours), or a shallower internal cell (an empty region, no neighbour).
inline std::set<MortonKey> balance_coarser_neighbours( const BalanceTree& tree,
                                                       MortonKey leaf )
{
    const BalanceCellCoord c = balance_decode( leaf );
    const long long side = 1LL << c.depth;
    std::set<MortonKey> out;
    for ( int dx = -1; dx <= 1; ++dx )
        for ( int dy = -1; dy <= 1; ++dy )
            for ( int dz = -1; dz <= 1; ++dz )
            {
                if ( dx == 0 && dy == 0 && dz == 0 )
                    continue;
                const long long n[3] = { c.a[0] + dx, c.a[1] + dy,
                                         c.a[2] + dz };
                if ( n[0] < 0 || n[1] < 0 || n[2] < 0 || n[0] >= side ||
                     n[1] >= side || n[2] >= side )
                    continue;
                for ( int d = c.depth; d >= 0; --d )
                {
                    const int s = c.depth - d;
                    const long long up[3] = { n[0] >> s, n[1] >> s,
                                              n[2] >> s };
                    auto it = tree.find( balance_encode( d, up ) );
                    if ( it == tree.end() )
                        continue;
                    if ( it->second )
                        out.insert( it->first );
                    break;
                }
            }
    return out;
}

// Touching-leaf level differences: hist[ld] counts unordered pairs.
inline std::vector<long long> balance_level_hist( const BalanceTree& tree,
                                                  int max_depth )
{
    std::vector<long long> hist( max_depth + 1, 0 );
    for ( const auto& [key, is_leaf] : tree )
    {
        if ( !is_leaf )
            continue;
        const int d = key_depth( key );
        for ( MortonKey nb : balance_coarser_neighbours( tree, key ) )
        {
            const int dn = key_depth( nb );
            // Equal-depth pairs are found from both sides; count one.
            if ( dn == d && nb > key )
                continue;
            ++hist[d - dn];
        }
    }
    return hist;
}

struct BalanceCost
{
    long long added = 0; // cells the balance creates
    int passes = 0;      // refinement passes that refined something
    long long stuck = 0; // leaves out of balance and already at max_depth
};

// Refine every leaf more than `delta` levels shallower than a touching leaf,
// until none is. Refining creates only the children `occupied` holds, so the
// balanced tree keeps the builder's rule that every cell is occupied. A leaf
// at max_depth cannot be refined; it is counted in `stuck`, not dropped.
inline BalanceCost balance_simulate( BalanceTree& tree, int delta,
                                     int max_depth,
                                     const std::set<MortonKey>& occupied )
{
    // A pass deepens every refined leaf by one level, and no leaf is deeper
    // than max_depth, so a terminating balance needs well under this.
    const int max_passes = 8 * ( max_depth + 1 );
    BalanceCost cost;
    for ( int pass = 0;; ++pass )
    {
        if ( pass == max_passes )
            throw std::runtime_error(
                "balance_simulate: no fixed point after " +
                std::to_string( max_passes ) + " passes" );
        std::set<MortonKey> refine;
        for ( const auto& [key, is_leaf] : tree )
        {
            if ( !is_leaf )
                continue;
            const int d = key_depth( key );
            for ( MortonKey nb : balance_coarser_neighbours( tree, key ) )
                if ( d - key_depth( nb ) > delta )
                    refine.insert( nb );
        }
        long long stuck = 0;
        bool refined = false;
        for ( MortonKey k : refine )
        {
            if ( key_depth( k ) >= max_depth )
            {
                ++stuck;
                continue;
            }
            tree[k] = false;
            refined = true;
            for ( int oct = 0; oct < 8; ++oct )
            {
                const MortonKey ck = child_key( k, oct );
                if ( occupied.count( ck ) )
                {
                    tree[ck] = true;
                    ++cost.added;
                }
            }
        }
        cost.stuck = stuck;
        if ( !refined )
            break;
        ++cost.passes;
    }
    return cost;
}

// Global occupancy, as build() counts it: each rank walks its local particles
// down from `root` with the builder's own arithmetic to max_depth, and the
// occupied keys are united over ranks.
template <class Fixture>
std::set<MortonKey> balance_global_occupancy( Fixture& fix,
                                              const CellInfo& root )
{
    const int max_depth = fix.p.max_depth;
    auto particles_h = Cabana::create_mirror_view_and_copy(
        Kokkos::HostSpace(), fix.particles );
    auto pos = Cabana::slice<Position>( particles_h );
    std::vector<MortonKey> local_keys;
    local_keys.reserve( static_cast<std::size_t>( fix.num_local ) *
                        ( max_depth + 1 ) );
    using TB = std::decay_t<decltype( fix.builder )>;
    for ( int i = 0; i < fix.num_local; ++i )
    {
        MortonKey k = ROOT_KEY;
        double c[3] = { root.center[0], root.center[1], root.center[2] };
        double hw = root.half_width;
        local_keys.push_back( k );
        for ( int d = 1; d <= max_depth; ++d )
        {
            const int oct = TB::which_octant( pos( i, 0 ), pos( i, 1 ),
                                              pos( i, 2 ), c[0], c[1], c[2] );
            TB::child_center( c[0], c[1], c[2], hw, oct, c[0], c[1], c[2] );
            hw *= 0.5;
            k = child_key( k, oct );
            local_keys.push_back( k );
        }
    }
    std::sort( local_keys.begin(), local_keys.end() );
    local_keys.erase( std::unique( local_keys.begin(), local_keys.end() ),
                      local_keys.end() );
    const auto all_keys = CanopyTest::allgatherv( local_keys );
    return std::set<MortonKey>( all_keys.begin(), all_keys.end() );
}

// `cells` as a BalanceTree; returns the root cell, or nullptr if absent.
inline const CellInfo* balance_tree_of( const std::vector<CellInfo>& cells,
                                        BalanceTree& tree )
{
    const CellInfo* root = nullptr;
    for ( const auto& c : cells )
    {
        tree[c.key] = c.is_leaf;
        if ( c.key == ROOT_KEY )
            root = &c;
    }
    return root;
}

// `sig`, with an FNV-1a digest of the cells' keys, counts and leaf flags
// appended, is the same on every rank.
inline void expectSameOnAllRanks( std::vector<long long> sig,
                                  const std::vector<CellInfo>& cells,
                                  const std::string& what )
{
    std::uint64_t digest = 1469598103934665603ULL;
    for ( const auto& c : cells )
        for ( std::uint64_t v :
              { std::uint64_t( c.key ), std::uint64_t( c.global_count ),
                std::uint64_t( c.is_leaf ) } )
            digest = ( digest ^ v ) * 1099511628211ULL;
    sig.push_back( static_cast<long long>( digest >> 1 ) );
    std::vector<long long> sig_min( sig.size() ), sig_max( sig.size() );
    MPI_Allreduce( sig.data(), sig_min.data(), static_cast<int>( sig.size() ),
                   MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD );
    MPI_Allreduce( sig.data(), sig_max.data(), static_cast<int>( sig.size() ),
                   MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD );
    EXPECT_EQ( sig_min, sig_max ) << what;
}

template <class TEST_MS, class TEST_ES>
void testTwoScaleBalanceCost()
{
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    // The range guard's two bounds, for reading max_ld against: Laplace's
    // |dd| <= m2l_key_dd_max, and DownwardSweep::M2L_KEY_OFFSET_MAX (private),
    // in half-widths at the finer cell's depth.
    constexpr int dd_bound = Kernel::m2l_key_dd_max;
    constexpr int offset_bound = 32;
    const int deltas[3] = { 1, 2, 3 };

    for ( const TwoScaleDraw draw :
          { TwoScaleDraw::TwoScale, TwoScaleDraw::Graded } )
    {
        // Root quantization off, the fixture default: B2 showed knob-on is a
        // different tree.
        TwoScaleFixture<TEST_MS, TEST_ES> fix( draw, 0.3 );
        const auto& cells = fix.builder.cells();
        const int max_depth = fix.p.max_depth;

        BalanceTree tree;
        const CellInfo* root = balance_tree_of( cells, tree );
        ASSERT_NE( root, nullptr );
        std::vector<int> per_depth( max_depth + 1, 0 );
        long long n_leaves = 0;
        for ( const auto& c : cells )
        {
            ++per_depth[c.depth];
            n_leaves += c.is_leaf;
        }

        const std::set<MortonKey> occupied =
            balance_global_occupancy( fix, *root );

        // The occupancy model must reproduce the builder's tree: every cell
        // occupied, and an internal cell's children exactly its occupied
        // octants. Otherwise the cost model refines into the wrong cells.
        long long occupancy_mismatch = 0;
        for ( const auto& c : cells )
        {
            occupancy_mismatch += !occupied.count( c.key );
            if ( !c.is_leaf )
                for ( int oct = 0; oct < 8; ++oct )
                {
                    const MortonKey ck = child_key( c.key, oct );
                    occupancy_mismatch +=
                        tree.count( ck ) != occupied.count( ck );
                }
        }

        const std::vector<long long> hist =
            balance_level_hist( tree, max_depth );
        long long n_pairs = 0, ld_gt1 = 0;
        int ld_min = -1, ld_max = -1;
        for ( int ld = 0; ld <= max_depth; ++ld )
        {
            n_pairs += hist[ld];
            if ( ld > 1 )
                ld_gt1 += hist[ld];
            if ( hist[ld] > 0 )
            {
                if ( ld_min < 0 )
                    ld_min = ld;
                ld_max = ld;
            }
        }

        BalanceCost cost[3];
        int balanced_ld_max[3];
        long long balanced_cells[3];
        for ( int i = 0; i < 3; ++i )
        {
            BalanceTree balanced = tree;
            cost[i] = balance_simulate( balanced, deltas[i], max_depth,
                                        occupied );
            balanced_cells[i] = static_cast<long long>( balanced.size() );
            const auto h = balance_level_hist( balanced, max_depth );
            balanced_ld_max[i] = 0;
            for ( int ld = 0; ld <= max_depth; ++ld )
                if ( h[ld] > 0 )
                    balanced_ld_max[i] = ld;
        }

        std::string depth_str, hist_str, cost_str;
        for ( int d = 0; d <= max_depth; ++d )
        {
            depth_str += std::to_string( per_depth[d] );
            hist_str += std::to_string( hist[d] );
            if ( d < max_depth )
            {
                depth_str += ",";
                hist_str += ",";
            }
        }
        const long long n_cells = static_cast<long long>( cells.size() );
        for ( int i = 0; i < 3; ++i )
        {
            char buf[160];
            std::snprintf( buf, sizeof( buf ),
                           " d%d added %lld cells %lld mult %.4f passes %d "
                           "stuck %lld",
                           deltas[i], cost[i].added, balanced_cells[i],
                           double( balanced_cells[i] ) / double( n_cells ),
                           cost[i].passes, cost[i].stuck );
            cost_str += buf;
        }
        std::printf( "[a1-balance] draw %s nprocs %d rank %d cells %lld "
                     "leaves %lld cells_at_depth [%s] pairs %lld "
                     "ld_hist [%s] ld_min %d ld_max %d ld_gt1 %lld "
                     "dd_bound %d offset_bound %d%s\n",
                     to_string( draw ), nprocs, rank, n_cells, n_leaves,
                     depth_str.c_str(), n_pairs, hist_str.c_str(), ld_min,
                     ld_max, ld_gt1, dd_bound, offset_bound,
                     cost_str.c_str() );
        std::fflush( stdout );

        // The cell list is the global tree, so every figure above is the same
        // on every rank; a cell-list digest covers what the figures do not.
        std::vector<long long> sig = { n_cells, n_leaves, n_pairs, ld_gt1,
                                       ld_min, ld_max,
                                       static_cast<long long>(
                                           occupied.size() ) };
        sig.insert( sig.end(), hist.begin(), hist.end() );
        for ( int i = 0; i < 3; ++i )
        {
            sig.push_back( cost[i].added );
            sig.push_back( cost[i].passes );
            sig.push_back( cost[i].stuck );
        }
        expectSameOnAllRanks( sig, cells,
                              std::string( "draw " ) + to_string( draw ) +
                                  ": ranks disagree on the global tree or "
                                  "on a figure computed from it" );

        EXPECT_EQ( occupancy_mismatch, 0 )
            << "draw " << to_string( draw ) << ": the particle walk does not "
            << "reproduce builder.cells()' occupancy";

        for ( int i = 0; i < 3; ++i )
        {
            EXPECT_EQ( cost[i].added, balanced_cells[i] - n_cells );
            if ( cost[i].stuck == 0 )
            {
                EXPECT_LE( balanced_ld_max[i], deltas[i] )
                    << "draw " << to_string( draw ) << ": the simulated "
                    << "balance at delta " << deltas[i] << " left a pair "
                    << balanced_ld_max[i] << " levels apart";
            }
        }

        if ( draw != TwoScaleDraw::TwoScale )
            continue;

        // T1's tree: at np 1 the per-depth count is T1's cells_at_depth line.
        if ( nprocs == 1 )
        {
            EXPECT_EQ( depth_str, "1,8,42,2,8,11,8,30,135" )
                << "builder.cells() at np 1 is not the tree T1 recorded";
        }

        // The failure direction: a largest level difference of 1 means the
        // fixture is already balanced, and A2 would have nothing to test.
        EXPECT_GE( ld_max, 2 )
            << "T1's two-scale tree has no touching leaves 2 or more levels "
               "apart (ld_hist [" << hist_str << "])";
    }
}

// Vertices of the partition (leaves, and cells deeper than replication_depth)
// with no owner in cell_owner_map().
template <class Fixture>
long long balance_unowned( const Fixture& fix )
{
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    const auto& owners = fix.partitioner.cell_owner_map();
    long long unowned = 0;
    for ( const auto& c : fix.builder.cells() )
    {
        if ( !c.is_leaf && c.depth <= fix.p.replication_depth )
            continue;
        auto it = owners.find( c.key );
        unowned +=
            it == owners.end() || it->second < 0 || it->second >= nprocs;
    }
    return unowned;
}

// A2 of tasks/tree-opt.md: the balancing pass at the end of TreeBuilder::build()
// on T1's draw at max_level_delta 1. It must build exactly the tree A1's model
// predicts from the knob-off tree in this binary (balance_simulate: the same
// keys and leaf flags, so the same cell count, and the same passes), with no
// touching leaves more than 1 level apart. Range-guard refusals are not
// asserted: a touching-leaf balance does not bound a pair across empty space,
// where T1's refusals come from (tree-opt-progress-log.md A1).
template <class TEST_MS, class TEST_ES>
void testTwoScaleBalancePass()
{
    constexpr int delta = 1;

    TwoScaleFixture<TEST_MS, TEST_ES> off( TwoScaleDraw::TwoScale, 0.3 );
    off.solve();
    TwoScaleFixture<TEST_MS, TEST_ES> on( TwoScaleDraw::TwoScale, 0.3, false,
                                          delta );
    on.solve();

    const int max_depth = off.p.max_depth;
    const auto& cells_off = off.builder.cells();
    const auto& cells_on = on.builder.cells();

    BalanceTree tree_off;
    const CellInfo* root = balance_tree_of( cells_off, tree_off );
    ASSERT_NE( root, nullptr );
    const std::set<MortonKey> occupied = balance_global_occupancy( off, *root );
    BalanceTree model = tree_off;
    const BalanceCost cost =
        balance_simulate( model, delta, max_depth, occupied );

    // The balanced cell list: in build()'s ascending key order, every cell
    // occupied, and every knob-off cell kept with its geometry and count
    // (a knob-off internal cell stays internal).
    BalanceTree tree_on;
    std::map<MortonKey, const CellInfo*> on_by_key;
    long long order_breaks = 0, unoccupied = 0, changed = 0;
    for ( std::size_t i = 0; i < cells_on.size(); ++i )
    {
        const auto& c = cells_on[i];
        tree_on[c.key] = c.is_leaf;
        on_by_key[c.key] = &c;
        order_breaks += i > 0 && cells_on[i - 1].key >= c.key;
        unoccupied += c.global_count <= 0;
    }
    for ( const auto& c : cells_off )
    {
        auto it = on_by_key.find( c.key );
        if ( it == on_by_key.end() )
        {
            ++changed;
            continue;
        }
        const CellInfo& b = *it->second;
        changed += b.depth != c.depth || b.half_width != c.half_width ||
                   b.center[0] != c.center[0] || b.center[1] != c.center[1] ||
                   b.center[2] != c.center[2] ||
                   b.global_count != c.global_count ||
                   ( !c.is_leaf && b.is_leaf );
    }

    auto h_keys = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), on.builder.particle_keys() );
    long long off_leaf = 0;
    for ( int i = 0; i < on.num_local; ++i )
    {
        auto it = tree_on.find( h_keys( i ) );
        off_leaf += it == tree_on.end() || !it->second;
    }

    const auto ld_max = []( const std::vector<long long>& h )
    {
        int m = 0;
        for ( std::size_t ld = 0; ld < h.size(); ++ld )
            if ( h[ld] > 0 )
                m = static_cast<int>( ld );
        return m;
    };
    const int ld_max_off = ld_max( balance_level_hist( tree_off, max_depth ) );
    const int ld_max_on = ld_max( balance_level_hist( tree_on, max_depth ) );

    const TreeBalanceStats& st = on.builder.balance_stats();
    const long long n_off = static_cast<long long>( cells_off.size() );
    const long long n_on = static_cast<long long>( cells_on.size() );
    const long long n_model = static_cast<long long>( model.size() );

    // The figures are global, so equal on every rank; a digest of the
    // balanced cell list covers the rest.
    expectSameOnAllRanks( { n_off, n_on, n_model, st.cells_added, st.passes,
                            st.stuck, ld_max_off, ld_max_on },
                          cells_on,
                          "ranks disagree on the balanced cell list or a "
                          "figure from it" );

    // Without a pair 2+ levels apart there is nothing to balance (R7).
    EXPECT_GE( ld_max_off, 2 );

    // R1: the pass and A1's model must agree exactly.
    EXPECT_EQ( n_on, n_model )
        << "the pass built " << n_on << " cells, balance_simulate " << n_model;
    EXPECT_TRUE( tree_on == model )
        << "the pass and balance_simulate built different trees";
    EXPECT_EQ( st.cells_before, n_off );
    EXPECT_EQ( st.cells_added, cost.added );
    EXPECT_EQ( st.cells_added, n_on - n_off );
    EXPECT_EQ( st.passes, cost.passes );
    EXPECT_EQ( st.stuck, 0 );
    EXPECT_EQ( cost.stuck, 0 );

    EXPECT_LE( ld_max_on, delta )
        << "touching leaves " << ld_max_on << " levels apart after balancing";

    EXPECT_EQ( order_breaks, 0 ) << "cells() not in ascending key order";
    EXPECT_EQ( unoccupied, 0 ) << "the pass created empty cells";
    EXPECT_EQ( changed, 0 ) << "the pass moved or dropped a knob-off cell";
    EXPECT_EQ( off_leaf, 0 ) << "particles keyed to a non-leaf after the pass";
    EXPECT_EQ( balance_unowned( off ), 0 );
    EXPECT_EQ( balance_unowned( on ), 0 );
}
} // namespace DownwardSweepTest

TEST( DownwardSweepTwoScale, treeHasShallowAndDeepLeaves )
{
    DownwardSweepTest::testTwoScaleTreeHasShallowAndDeepLeaves<
        TEST_MEMSPACE, TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, refusalsAreRangeGuard )
{
    DownwardSweepTest::testTwoScaleRefusalsAreRangeGuard<TEST_MEMSPACE,
                                                         TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, ddDuplicateColumns )
{
    DownwardSweepTest::testTwoScaleDdDuplicates<TEST_MEMSPACE,
                                                TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, ddDuplicateColumnsGraded )
{
    DownwardSweepTest::testGradedDdDuplicates<TEST_MEMSPACE,
                                              TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, rootWidthQuantizationRetainsCache )
{
    DownwardSweepTest::testRootWidthQuantizationRetainsCache<
        TEST_MEMSPACE, TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, balanceCost )
{
    DownwardSweepTest::testTwoScaleBalanceCost<TEST_MEMSPACE,
                                               TEST_EXECSPACE>();
}

TEST( DownwardSweepTwoScale, balancePass )
{
    DownwardSweepTest::testTwoScaleBalancePass<TEST_MEMSPACE,
                                               TEST_EXECSPACE>();
}

//---------------------------------------------------------------------------//

} // end namespace Test
