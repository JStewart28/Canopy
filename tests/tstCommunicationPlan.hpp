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

#include <Canopy_CommunicationPlan.hpp>
#include <Canopy_TreeBuilder.hpp>
#include <Canopy_TreePartitioner.hpp>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <random>
#include <set>
#include <unordered_set>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace CommunicationPlanTest
{

enum FieldIdx
{
    Position = 0
};

using DataTypes = Cabana::MemberTypes<double[3]>;
using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;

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

// Build a tree, partition it, and return a ready-to-use CommunicationPlan.
// Caller receives ownership of the plan; builder and partitioner are
// also returned by output parameter so callers can inspect them.
template <class MemorySpace, class ExecutionSpace>
CommunicationPlan<MemorySpace, ExecutionSpace>
build_plan( TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>& builder,
            TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE>& partitioner,
            AoSoA_t& particles, int num_particles_per_rank, int rank )
{
    generate_test_particles( particles, num_particles_per_rank, rank );

    auto positions = Cabana::slice<Position>( particles );
    builder.build( positions, num_particles_per_rank );

    partitioner.partition( builder, particles, num_particles_per_rank );

    CommunicationPlan<MemorySpace, ExecutionSpace> plan( MPI_COMM_WORLD );
    plan.build( builder.cells(), partitioner.ownership(),
                partitioner.cell_owner_map(), partitioner.replication_depth() );
    return plan;
}

// Every public field of two plans is equal: the M2M and L2L sends,
// receives, shared cells and max depth; every M2L interaction list (source
// keys and cell indices) and the M2L sends and receives; every P2P neighbor
// list, the ghost keys and owners, and the send leaves. Vectors are compared
// in order, maps by key.
template <class Plan>
void expectSamePlan( const Plan& x, const Plan& y )
{
    auto same_transfers = []( const std::vector<CellTransfer>& a,
                              const std::vector<CellTransfer>& b,
                              const char* what )
    {
        ASSERT_EQ( a.size(), b.size() ) << what;
        for ( std::size_t i = 0; i < a.size(); i++ )
        {
            EXPECT_EQ( a[i].cell_key, b[i].cell_key ) << what << " [" << i << "]";
            EXPECT_EQ( a[i].remote_rank, b[i].remote_rank )
                << what << " [" << i << "]";
        }
    };

    same_transfers( x.m2m_plan().sends, y.m2m_plan().sends, "m2m sends" );
    same_transfers( x.m2m_plan().receives, y.m2m_plan().receives,
                    "m2m receives" );
    EXPECT_EQ( x.m2m_plan().shared_cells, y.m2m_plan().shared_cells );
    EXPECT_EQ( x.m2m_plan().max_depth, y.m2m_plan().max_depth );
    same_transfers( x.l2l_plan().sends, y.l2l_plan().sends, "l2l sends" );
    same_transfers( x.l2l_plan().receives, y.l2l_plan().receives,
                    "l2l receives" );
    EXPECT_EQ( x.l2l_plan().shared_cells, y.l2l_plan().shared_cells );
    EXPECT_EQ( x.l2l_plan().max_depth, y.l2l_plan().max_depth );

    const auto& xl = x.m2l_plan().interaction_lists;
    const auto& yl = y.m2l_plan().interaction_lists;
    EXPECT_EQ( xl.size(), yl.size() ) << "m2l target count";
    for ( const auto& [t, sources] : xl )
    {
        auto it = yl.find( t );
        ASSERT_TRUE( it != yl.end() ) << "m2l target " << t << " missing";
        EXPECT_EQ( sources, it->second ) << "m2l list of " << t;
    }
    same_transfers( x.m2l_plan().sends, y.m2l_plan().sends, "m2l sends" );
    same_transfers( x.m2l_plan().receives, y.m2l_plan().receives,
                    "m2l receives" );

    const auto& xn = x.p2p_plan().neighbor_lists;
    const auto& yn = y.p2p_plan().neighbor_lists;
    EXPECT_EQ( xn.size(), yn.size() ) << "p2p target count";
    for ( const auto& [t, nbrs] : xn )
    {
        auto it = yn.find( t );
        ASSERT_TRUE( it != yn.end() ) << "p2p target " << t << " missing";
        EXPECT_EQ( nbrs, it->second ) << "p2p list of " << t;
    }
    EXPECT_EQ( x.p2p_plan().ghost_leaf_keys, y.p2p_plan().ghost_leaf_keys );
    EXPECT_EQ( x.p2p_plan().ghost_leaf_owners, y.p2p_plan().ghost_leaf_owners );
    same_transfers( x.p2p_plan().send_leaves, y.p2p_plan().send_leaves,
                    "p2p send leaves" );
}

} // namespace CommunicationPlanTest

//---------------------------------------------------------------------------//
/**
 * Verify that build() marks the plan valid and that invalidate() clears it.
 * Rebuilding after invalidate() must restore validity.
 *
 * Checks:
 *   1. valid() is false before build().
 *   2. valid() is true after build().
 *   3. invalidate() makes valid() false.
 *   4. A second build() makes valid() true again.
 */
void testBuildAndValid( int num_particles_per_rank, int ncrit, int max_depth,
                        double tolerance, int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );

    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    generate_test_particles( particles, num_particles_per_rank, rank );
    auto positions = Cabana::slice<Position>( particles );
    builder.build( positions, num_particles_per_rank );
    partitioner.partition( builder, particles, num_particles_per_rank );

    CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE> plan( MPI_COMM_WORLD );

    // Check 1: not yet valid
    EXPECT_FALSE( plan.valid() );

    // Check 2: valid after build
    plan.build( builder.cells(), partitioner.ownership(),
                partitioner.cell_owner_map(), partitioner.replication_depth() );
    EXPECT_TRUE( plan.valid() );

    // Check 3: invalidate clears it
    plan.invalidate();
    EXPECT_FALSE( plan.valid() );

    // Check 4: rebuild restores it
    plan.build( builder.cells(), partitioner.ownership(),
                partitioner.cell_owner_map(), partitioner.replication_depth() );
    EXPECT_TRUE( plan.valid() );
}

//---------------------------------------------------------------------------//
/**
 * Verify the structural invariants of the M2M and L2L vertical plans.
 *
 * Checks:
 *   1. max_depth matches the deepest cell in the tree.
 *   2. M2M and L2L share the same max_depth.
 *   3. Every cell in shared_cells has depth <= replication_depth.
 *   4. No duplicate keys appear in shared_cells.
 */
void testVerticalPlanStructure( int num_particles_per_rank, int ncrit,
                                int max_depth, double tolerance,
                                int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    const auto& cells = builder.cells();

    // Check 1 & 2: max_depth agrees with tree
    int actual_max_depth = 0;
    for ( const auto& c : cells )
        actual_max_depth = std::max( actual_max_depth, c.depth );

    EXPECT_EQ( plan.m2m_plan().max_depth, actual_max_depth );
    EXPECT_EQ( plan.l2l_plan().max_depth, actual_max_depth );

    // Check 3 & 4: shared_cells depth constraint and no duplicates
    for ( const auto& vplan : { &plan.m2m_plan(), &plan.l2l_plan() } )
    {
        std::unordered_set<MortonKey> seen;
        for ( MortonKey sk : vplan->shared_cells )
        {
            auto it = std::find_if( cells.begin(), cells.end(),
                                    [sk]( const CellInfo& c )
                                    { return c.key == sk; } );
            ASSERT_NE( it, cells.end() )
                << "shared_cells contains key not in the tree: " << sk;

            EXPECT_LE( it->depth, replication_depth )
                << "Shared cell at depth " << it->depth
                << " exceeds replication_depth " << replication_depth;

            EXPECT_TRUE( seen.insert( sk ).second )
                << "Duplicate key in shared_cells: " << sk;
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify that M2M and L2L send/receive counts are globally balanced.
 *
 * Every send on one rank must correspond to a receive on another. So the
 * global sum of sends must equal the global sum of receives for both plans.
 *
 * Checks:
 *   1. Global M2M sends == global M2M receives.
 *   2. Global L2L sends == global L2L receives.
 *   3. CellTransfer::remote_rank is a valid rank in [0, nprocs).
 */
void testVerticalPlanBalance( int num_particles_per_rank, int ncrit,
                              int max_depth, double tolerance,
                              int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    for ( const auto& vplan : { &plan.m2m_plan(), &plan.l2l_plan() } )
    {
        int local_sends = static_cast<int>( vplan->sends.size() );
        int local_recvs = static_cast<int>( vplan->receives.size() );

        int global_sends = 0, global_recvs = 0;
        MPI_Allreduce( &local_sends, &global_sends, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( &local_recvs, &global_recvs, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );

        // Check 1 & 2
        EXPECT_EQ( global_sends, global_recvs )
            << "Vertical plan: global sends != global receives";

        // Check 3
        for ( const auto& ct : vplan->sends )
            EXPECT_LT( ct.remote_rank, nprocs );
        for ( const auto& ct : vplan->receives )
            EXPECT_LT( ct.remote_rank, nprocs );
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify structural invariants of the M2L interaction lists.
 *
 * Checks:
 *   1. No cell's interaction list contains itself (no self-interaction).
 *   2. Every key in an interaction list exists in the tree.
 *
 * Note: both leaf and internal cells are valid M2L targets — leaves
 * accumulate local expansions from well-separated cells just as
 * internal cells do.
 */
void testM2LInteractionLists( int num_particles_per_rank, int ncrit,
                              int max_depth, double tolerance,
                              int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    const auto& cells = builder.cells();

    // Build a lookup set of all cell keys in the tree
    std::unordered_set<MortonKey> cell_key_set;
    std::unordered_map<MortonKey, bool> is_leaf_map;
    for ( const auto& c : cells )
    {
        cell_key_set.insert( c.key );
        is_leaf_map[c.key] = c.is_leaf;
    }

    const auto& ilists = plan.m2l_plan().interaction_lists;

    for ( const auto& [target_key, sources] : ilists )
    {
        // Check 1: no self-interaction
        for ( const auto& [src, src_idx] : sources )
        {
            (void)src_idx;
            EXPECT_NE( src, target_key )
                << "Cell " << target_key << " has itself in interaction list";
        }

        // Check 2: every source key exists in the tree
        for ( const auto& [src, src_idx] : sources )
        {
            (void)src_idx;
            EXPECT_TRUE( cell_key_set.count( src ) > 0 )
                << "Interaction list source " << src << " not in tree";
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify that M2L send/receive counts are globally balanced.
 *
 * Checks:
 *   1. Global M2L sends == global M2L receives.
 *   2. All remote_rank values in sends and receives are valid ranks.
 */
void testM2LBalance( int num_particles_per_rank, int ncrit, int max_depth,
                     double tolerance, int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    const auto& m2l = plan.m2l_plan();

    int local_sends = static_cast<int>( m2l.sends.size() );
    int local_recvs = static_cast<int>( m2l.receives.size() );

    int global_sends = 0, global_recvs = 0;
    MPI_Allreduce( &local_sends, &global_sends, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local_recvs, &global_recvs, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );

    // Check 1
    EXPECT_EQ( global_sends, global_recvs )
        << "M2L plan: global sends != global receives";

    // Check 2
    for ( const auto& ct : m2l.sends )
    {
        EXPECT_GE( ct.remote_rank, 0 );
        EXPECT_LT( ct.remote_rank, nprocs );
    }
    for ( const auto& ct : m2l.receives )
    {
        EXPECT_GE( ct.remote_rank, 0 );
        EXPECT_LT( ct.remote_rank, nprocs );
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify P2P neighbor list invariants.
 *
 * Checks:
 *   1. Every locally-owned leaf has a neighbor list entry.
 *   2. Each neighbor list contains the cell itself (self-interaction).
 *   3. Every key in a neighbor list exists in the tree.
 *   4. Every key in a neighbor list maps to a leaf cell.
 */
void testP2PNeighborLists( int num_particles_per_rank, int ncrit, int max_depth,
                           double tolerance, int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    const auto& cells = builder.cells();

    std::unordered_set<MortonKey> cell_key_set;
    std::unordered_map<MortonKey, bool> is_leaf_map;
    for ( const auto& c : cells )
    {
        cell_key_set.insert( c.key );
        is_leaf_map[c.key] = c.is_leaf;
    }

    const auto& nlists = plan.p2p_plan().neighbor_lists;

    for ( const auto& c : cells )
    {
        if ( !c.is_leaf )
            continue;
        int owner = partitioner.cell_owner( c.key );
        if ( owner != rank )
            continue;

        // Check 1: locally-owned leaf must have an entry
        auto it = nlists.find( c.key );
        ASSERT_NE( it, nlists.end() ) << "Locally-owned leaf " << c.key
                                      << " missing from P2P neighbor lists";

        const auto& nbrs = it->second;

        // Check 2: self-interaction present
        bool has_self =
            std::find( nbrs.begin(), nbrs.end(), c.key ) != nbrs.end();
        EXPECT_TRUE( has_self )
            << "Leaf " << c.key << " missing self-interaction in P2P list";

        // Check 3 & 4: every neighbor is a known leaf
        for ( MortonKey nk : nbrs )
        {
            EXPECT_TRUE( cell_key_set.count( nk ) > 0 )
                << "P2P neighbor " << nk << " not in tree";

            auto li = is_leaf_map.find( nk );
            if ( li != is_leaf_map.end() )
            {
                EXPECT_TRUE( li->second )
                    << "P2P neighbor " << nk << " is not a leaf";
            }
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * Verify P2P ghost leaf metadata is consistent.
 *
 * Checks:
 *   1. ghost_leaf_keys and ghost_leaf_owners have the same size.
 *   2. Every ghost owner is a valid rank in [0, nprocs) (not OWNER_SHARED).
 *   3. No ghost key equals a locally-owned leaf key (ghosts are remote).
 *   4. Every ghost key exists in the tree and is a leaf.
 */
void testP2PGhostConsistency( int num_particles_per_rank, int ncrit,
                              int max_depth, double tolerance,
                              int replication_depth )
{
    using namespace CommunicationPlanTest;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    const auto& cells = builder.cells();
    const auto& p2p = plan.p2p_plan();

    // Check 1
    ASSERT_EQ( p2p.ghost_leaf_keys.size(), p2p.ghost_leaf_owners.size() )
        << "ghost_leaf_keys and ghost_leaf_owners size mismatch";

    // Build sets for fast lookup
    std::unordered_map<MortonKey, bool> is_leaf_map;
    for ( const auto& c : cells )
        is_leaf_map[c.key] = c.is_leaf;

    std::unordered_set<MortonKey> local_owned_leaves;
    for ( const auto& c : cells )
    {
        if ( c.is_leaf && partitioner.cell_owner( c.key ) == rank )
            local_owned_leaves.insert( c.key );
    }

    for ( std::size_t i = 0; i < p2p.ghost_leaf_keys.size(); ++i )
    {
        MortonKey gk = p2p.ghost_leaf_keys[i];
        int gowner = p2p.ghost_leaf_owners[i];

        // Check 2
        EXPECT_NE( gowner, OWNER_SHARED )
            << "Ghost leaf " << gk
            << " has OWNER_SHARED — ghosts must have a "
               "unique owner";
        EXPECT_GE( gowner, 0 );
        EXPECT_LT( gowner, nprocs );

        // Check 3
        EXPECT_FALSE( local_owned_leaves.count( gk ) > 0 )
            << "Ghost key " << gk << " is also a locally-owned leaf";

        // Check 4
        auto li = is_leaf_map.find( gk );
        ASSERT_NE( li, is_leaf_map.end() )
            << "Ghost key " << gk << " not found in tree";
        EXPECT_TRUE( li->second ) << "Ghost key " << gk << " is not a leaf";
    }
}

//---------------------------------------------------------------------------//
/**
 * On a single MPI rank every cell is owned by rank 0 (or OWNER_SHARED for
 * shallow cells). No point-to-point communication should be planned.
 *
 * Checks:
 *   1. M2M sends and receives are empty.
 *   2. L2L sends and receives are empty.
 *   3. M2L sends and receives are empty.
 *   4. P2P ghost list is empty.
 */
void testSingleRankNoTransfers( int num_particles_per_rank, int ncrit,
                                int max_depth, double tolerance,
                                int replication_depth )
{
    using namespace CommunicationPlanTest;

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( nprocs != 1 )
        return; // only meaningful on one rank

    int rank = 0;

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, num_particles_per_rank, rank );

    // Check 1
    EXPECT_TRUE( plan.m2m_plan().sends.empty() )
        << "M2M sends non-empty on single rank";
    EXPECT_TRUE( plan.m2m_plan().receives.empty() )
        << "M2M receives non-empty on single rank";

    // Check 2
    EXPECT_TRUE( plan.l2l_plan().sends.empty() )
        << "L2L sends non-empty on single rank";
    EXPECT_TRUE( plan.l2l_plan().receives.empty() )
        << "L2L receives non-empty on single rank";

    // Check 3
    EXPECT_TRUE( plan.m2l_plan().sends.empty() )
        << "M2L sends non-empty on single rank";
    EXPECT_TRUE( plan.m2l_plan().receives.empty() )
        << "M2L receives non-empty on single rank";

    // Check 4
    EXPECT_TRUE( plan.p2p_plan().ghost_leaf_keys.empty() )
        << "P2P ghost list non-empty on single rank";
}

//---------------------------------------------------------------------------//
/**
 * Verify that the indexed build (set_indexed_build( true )) produces exactly
 * the plan the hash-driven build produces, on one tree and one partition.
 *
 * Every public field is compared, in order where it is a vector: the M2M and
 * L2L sends, receives, shared cells and max depth; every M2L interaction
 * list (source keys and cell indices) and the M2L sends and receives; every
 * P2P neighbor list, the ghost keys and owners, and the send leaves. The
 * maps are compared by key. A second indexed build on the same plan object
 * must match too, so emission buffers kept across builds leave no residue.
 */
void testIndexedMatchesLegacy( int num_particles_per_rank, int ncrit,
                               int max_depth, double tolerance,
                               int replication_depth, double mac_theta,
                               double softening )
{
    using namespace CommunicationPlanTest;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", num_particles_per_rank );
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder(
        MPI_COMM_WORLD, ncrit, max_depth, std::array<double, 6>{tolerance, tolerance, tolerance, tolerance, tolerance, tolerance}, tolerance );
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner(
        MPI_COMM_WORLD, replication_depth );

    generate_test_particles( particles, num_particles_per_rank, rank );
    auto positions = Cabana::slice<Position>( particles );
    builder.build( positions, num_particles_per_rank );
    partitioner.partition( builder, particles, num_particles_per_rank );

    using Plan = CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE>;
    auto make = [&]( bool indexed )
    {
        Plan p( MPI_COMM_WORLD, mac_theta );
        p.set_near_softening( softening, 4.0 );
        p.set_indexed_build( indexed );
        p.build( builder.cells(), partitioner.ownership(),
                 partitioner.cell_owner_map(),
                 partitioner.replication_depth() );
        return p;
    };
    Plan legacy = make( false );
    Plan indexed = make( true );
    ASSERT_TRUE( indexed.indexed_build() );
    ASSERT_FALSE( legacy.indexed_build() );

    // The fixture must exercise every part of the plan being compared.
    EXPECT_GT( legacy.m2l_plan().interaction_lists.size(), 0u );
    EXPECT_GT( legacy.p2p_plan().neighbor_lists.size(), 0u );
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( nprocs > 1 )
    {
        long long local = static_cast<long long>(
            legacy.m2l_plan().receives.size() +
            legacy.p2p_plan().ghost_leaf_keys.size() );
        long long global = 0;
        MPI_Allreduce( &local, &global, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        EXPECT_GT( global, 0 ) << "no cross-rank traffic to compare";
    }

    expectSamePlan( legacy, indexed );

    indexed.build( builder.cells(), partitioner.ownership(),
                   partitioner.cell_owner_map(),
                   partitioner.replication_depth() );
    expectSamePlan( legacy, indexed );
}

//---------------------------------------------------------------------------//
// Live cells (EmptyLeafPairs::NearOccupied) on a complete-octant tree with
// balancing off. The draw is two tight Gaussian blobs, half the particles
// each, around (0.25, 0.25, 0.25) and (0.75, 0.75, 0.75) with sigma 0.03,
// clamped to [0, 1], from mt19937(4242 + 7919 * rank): the space between
// them holds empty leaves that touch no occupied leaf. 2000 particles per
// rank, ncrit 32, max_depth 10, tolerance 0.1, replication depth 2.
//---------------------------------------------------------------------------//
namespace LiveSetTest
{
using namespace CommunicationPlanTest;
using Builder = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
using Partitioner = TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE>;
using Plan = CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE>;

constexpr int NPP = 2000;
constexpr int NCRIT = 32;
constexpr int MAX_DEPTH = 10;
constexpr double TOL = 0.1;
constexpr int REPL_DEPTH = 2;

inline void generate_two_blobs( AoSoA_t& particles, int n, int rank )
{
    AoSoA_ht h( "two_blobs_h", n );
    auto hp = Cabana::slice<Position>( h );
    std::mt19937 gen( 4242 + 7919 * rank );
    std::normal_distribution<double> blob( 0.0, 0.03 );
    for ( int i = 0; i < n; ++i )
    {
        const double c = ( i % 2 == 0 ) ? 0.25 : 0.75;
        for ( int d = 0; d < 3; ++d )
            hp( i, d ) = std::clamp( c + blob( gen ), 0.0, 1.0 );
    }
    particles.resize( n );
    Cabana::deep_copy( particles, h );
}

inline Builder make_builder( bool complete )
{
    return Builder( MPI_COMM_WORLD, NCRIT, MAX_DEPTH,
                    std::array<double, 6>{ TOL, TOL, TOL, TOL, TOL, TOL }, TOL,
                    /*quantize_root_half_width=*/false, TREE_BALANCE_OFF,
                    complete );
}

// Builds the tree on the two-blob draw and partitions it.
inline void build_and_partition( Builder& builder, Partitioner& partitioner,
                                 AoSoA_t& particles )
{
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    generate_two_blobs( particles, NPP, rank );
    auto positions = Cabana::slice<Position>( particles );
    builder.build( positions, NPP );
    partitioner.partition( builder, particles, NPP );
}

inline Plan make_plan( const Builder& builder, const Partitioner& partitioner,
                       EmptyLeafPairs mode, bool indexed = true )
{
    Plan p( MPI_COMM_WORLD );
    p.set_indexed_build( indexed );
    p.set_empty_leaf_pairs( mode );
    p.build( builder.cells(), partitioner.ownership(),
             partitioner.cell_owner_map(), partitioner.replication_depth() );
    return p;
}

// Closed-cube contact of two cells, on the lattice of the deepest depth D:
// a cell of depth d spans [i * 2^(D-d), (i + 1) * 2^(D-d)] per axis.
struct LatticeBox
{
    long long lo[3], hi[3];
};

inline LatticeBox lattice_box( const CellInfo& c, int deepest )
{
    uint64_t ijk[3];
    key_to_lattice( c.key, c.depth, ijk );
    const long long w = 1LL << ( deepest - c.depth );
    LatticeBox b;
    for ( int a = 0; a < 3; ++a )
    {
        b.lo[a] = static_cast<long long>( ijk[a] ) * w;
        b.hi[a] = b.lo[a] + w;
    }
    return b;
}

inline bool boxes_touch( const LatticeBox& a, const LatticeBox& b )
{
    for ( int d = 0; d < 3; ++d )
        if ( a.lo[d] > b.hi[d] || b.lo[d] > a.hi[d] )
            return false;
    return true;
}

// The union over ranks of a plan's directed (target key, source key) pairs,
// M2L ( which = 0 ) or P2P ( which = 1 ), identical on every rank.
inline std::set<std::pair<MortonKey, MortonKey>>
gather_pairs( const Plan& plan, int which )
{
    std::vector<unsigned long long> local;
    if ( which == 0 )
    {
        for ( const auto& [t, sources] : plan.m2l_plan().interaction_lists )
            for ( const auto& s : sources )
            {
                local.push_back( t );
                local.push_back( s.first );
            }
    }
    else
    {
        for ( const auto& [t, nbrs] : plan.p2p_plan().neighbor_lists )
            for ( MortonKey s : nbrs )
            {
                local.push_back( t );
                local.push_back( s );
            }
    }
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    int len = static_cast<int>( local.size() );
    std::vector<int> lens( nprocs ), displs( nprocs, 0 );
    MPI_Allgather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, MPI_COMM_WORLD );
    for ( int r = 1; r < nprocs; ++r )
        displs[r] = displs[r - 1] + lens[r - 1];
    std::vector<unsigned long long> all( displs[nprocs - 1] +
                                         lens[nprocs - 1] );
    MPI_Allgatherv( local.data(), len, MPI_UNSIGNED_LONG_LONG, all.data(),
                    lens.data(), displs.data(), MPI_UNSIGNED_LONG_LONG,
                    MPI_COMM_WORLD );
    std::set<std::pair<MortonKey, MortonKey>> out;
    for ( std::size_t i = 0; i + 1 < all.size(); i += 2 )
        out.insert( { all[i], all[i + 1] } );
    return out;
}

// Index of the first leaf in list order outside `plan`'s live set, or -1.
inline int first_pruned_leaf( const std::vector<CellInfo>& cells,
                              const Plan& plan )
{
    for ( std::size_t i = 0; i < cells.size(); ++i )
        if ( cells[i].is_leaf && !plan.live_cells()[i] )
            return static_cast<int>( i );
    return -1;
}

} // namespace LiveSetTest

//---------------------------------------------------------------------------//
/**
 * The live set against a brute force over every pair of leaves on the
 * integer lattice: an occupied leaf is live; an empty leaf is live iff it
 * touches (closed cubes) an occupied leaf; an internal cell is live iff a
 * child is live. num_pruned_leaves() counts the leaves outside the set and
 * is > 0 on this draw. Under All every cell is live and none is pruned.
 */
void testLiveSetHalo()
{
    using namespace LiveSetTest;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", NPP );
    Builder builder = make_builder( true );
    Partitioner partitioner( MPI_COMM_WORLD, REPL_DEPTH );
    build_and_partition( builder, partitioner, particles );
    const auto& cells = builder.cells();
    const Plan plan = make_plan( builder, partitioner,
                                 EmptyLeafPairs::NearOccupied );
    const auto& live = plan.live_cells();
    ASSERT_EQ( live.size(), cells.size() );

    int deepest = 0;
    std::vector<int> leaves;
    for ( std::size_t i = 0; i < cells.size(); ++i )
    {
        deepest = std::max( deepest, cells[i].depth );
        if ( cells[i].is_leaf )
            leaves.push_back( static_cast<int>( i ) );
    }
    std::vector<LatticeBox> box( cells.size() );
    for ( std::size_t i = 0; i < cells.size(); ++i )
        box[i] = lattice_box( cells[i], deepest );

    std::vector<char> touches_occupied( cells.size(), 0 );
    for ( int a : leaves )
    {
        if ( cells[a].global_count > 0 )
            continue;
        for ( int b : leaves )
            if ( b != a && cells[b].global_count > 0 &&
                 boxes_touch( box[a], box[b] ) )
            {
                touches_occupied[a] = 1;
                break;
            }
    }

    std::unordered_map<MortonKey, int> index;
    for ( std::size_t i = 0; i < cells.size(); ++i )
        index[cells[i].key] = static_cast<int>( i );
    std::vector<char> live_child( cells.size(), 0 );
    for ( std::size_t i = 0; i < cells.size(); ++i )
        if ( cells[i].key != ROOT_KEY && live[i] )
            live_child[index.at( parent_key( cells[i].key ) )] = 1;

    int pruned = 0, empty = 0, halo = 0, bad = 0;
    for ( std::size_t i = 0; i < cells.size(); ++i )
    {
        const CellInfo& c = cells[i];
        bool expect;
        if ( !c.is_leaf )
            expect = live_child[i];
        else if ( c.global_count > 0 )
            expect = true;
        else
        {
            ++empty;
            expect = touches_occupied[i];
            halo += expect;
        }
        if ( c.is_leaf && !live[i] )
            ++pruned;
        if ( bool( live[i] ) != expect )
        {
            ++bad;
            ADD_FAILURE() << "cell " << c.key << " depth " << c.depth
                          << " leaf " << c.is_leaf << " count "
                          << c.global_count << " live " << int( live[i] )
                          << " expected " << expect;
            if ( bad > 10 )
                break;
        }
    }
    EXPECT_EQ( plan.num_pruned_leaves(), pruned );
    EXPECT_GT( plan.num_pruned_leaves(), 0 ) << "the draw prunes nothing";
    if ( rank == 0 )
        std::printf( "[t5b-live] halo nprocs %d cells %zu leaves %zu empty %d "
                     "live_empty %d pruned %d\n",
                     nprocs, cells.size(), leaves.size(), empty, halo, pruned );

    const Plan all = make_plan( builder, partitioner, EmptyLeafPairs::All );
    ASSERT_EQ( all.live_cells().size(), cells.size() );
    for ( char x : all.live_cells() )
        ASSERT_EQ( x, 1 );
    EXPECT_EQ( all.num_pruned_leaves(), 0 );
}

/**
 * The NearOccupied plan's pairs between occupied cells are the pairs of an
 * All plan on the tree built from the same particles without complete
 * octants, as sets of directed (target key, source key) over all ranks, for
 * M2L and for P2P. No NearOccupied pair names a pruned cell, and the All
 * plan on the complete tree does (the off direction: the plans differ).
 */
void testLiveSetKeepsOccupiedPairs()
{
    using namespace LiveSetTest;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t pc( "particles_complete", NPP ), pi( "particles_incomplete", NPP );
    Builder bc = make_builder( true ), bi = make_builder( false );
    Partitioner partc( MPI_COMM_WORLD, REPL_DEPTH ),
        parti( MPI_COMM_WORLD, REPL_DEPTH );
    build_and_partition( bc, partc, pc );
    build_and_partition( bi, parti, pi );

    const Plan near = make_plan( bc, partc, EmptyLeafPairs::NearOccupied );
    const Plan all_complete = make_plan( bc, partc, EmptyLeafPairs::All );
    const Plan all_incomplete = make_plan( bi, parti, EmptyLeafPairs::All );

    std::unordered_map<MortonKey, int> index;
    for ( std::size_t i = 0; i < bc.cells().size(); ++i )
        index[bc.cells()[i].key] = static_cast<int>( i );
    auto occupied = [&]( MortonKey k )
    { return bc.cells()[index.at( k )].global_count > 0; };
    auto pruned = [&]( MortonKey k ) { return !near.live_cells()[index.at( k )]; };
    for ( const auto& c : bi.cells() )
        ASSERT_GT( c.global_count, 0 ) << "an empty cell without complete octants";

    const char* name[2] = { "M2L", "P2P" };
    for ( int which = 0; which < 2; ++which )
    {
        const auto n_pairs = gather_pairs( near, which );
        const auto a_pairs = gather_pairs( all_incomplete, which );
        const auto c_pairs = gather_pairs( all_complete, which );

        std::set<std::pair<MortonKey, MortonKey>> n_occupied;
        long long n_pruned = 0, c_pruned = 0;
        for ( const auto& p : n_pairs )
        {
            n_pruned += pruned( p.first ) || pruned( p.second );
            if ( occupied( p.first ) && occupied( p.second ) )
                n_occupied.insert( p );
        }
        for ( const auto& p : c_pairs )
            c_pruned += pruned( p.first ) || pruned( p.second );

        long long missing = 0, extra = 0;
        for ( const auto& p : a_pairs )
            missing += !n_occupied.count( p );
        for ( const auto& p : n_occupied )
            extra += !a_pairs.count( p );
        EXPECT_EQ( missing, 0 ) << name[which]
                                << ": occupied pairs absent under NearOccupied";
        EXPECT_EQ( extra, 0 ) << name[which]
                              << ": occupied pairs absent without complete octants";
        EXPECT_EQ( n_occupied.size(), a_pairs.size() ) << name[which];
        EXPECT_EQ( n_pruned, 0 ) << name[which]
                                 << ": a NearOccupied pair names a pruned cell";
        EXPECT_GT( c_pruned, 0 ) << name[which]
                                 << ": the All plan names no pruned cell";
        if ( rank == 0 )
            std::printf( "[t5b-live] pairs nprocs %d %s near %zu near_occupied "
                         "%zu incomplete %zu all_complete %zu "
                         "all_complete_pruned %lld\n",
                         nprocs, name[which], n_pairs.size(), n_occupied.size(),
                         a_pairs.size(), c_pairs.size(), c_pruned );
    }
}

/**
 * Under NearOccupied the indexed and the hash-driven builds give equal plans
 * and equal live sets, also on a second indexed build of the same object.
 */
void testLiveSetIndexedMatchesLegacy()
{
    using namespace LiveSetTest;
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_t particles( "particles", NPP );
    Builder builder = make_builder( true );
    Partitioner partitioner( MPI_COMM_WORLD, REPL_DEPTH );
    build_and_partition( builder, partitioner, particles );

    const Plan legacy = make_plan( builder, partitioner,
                                   EmptyLeafPairs::NearOccupied, false );
    Plan indexed = make_plan( builder, partitioner,
                              EmptyLeafPairs::NearOccupied, true );
    ASSERT_FALSE( legacy.indexed_build() );
    ASSERT_TRUE( indexed.indexed_build() );
    EXPECT_GT( legacy.num_pruned_leaves(), 0 );
    EXPECT_GT( legacy.m2l_plan().interaction_lists.size(), 0u );
    EXPECT_GT( legacy.p2p_plan().neighbor_lists.size(), 0u );
    if ( nprocs > 1 )
    {
        long long local = static_cast<long long>(
            legacy.m2l_plan().receives.size() +
            legacy.p2p_plan().ghost_leaf_keys.size() );
        long long global = 0;
        MPI_Allreduce( &local, &global, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        EXPECT_GT( global, 0 ) << "no cross-rank traffic to compare";
    }

    EXPECT_EQ( legacy.live_cells(), indexed.live_cells() );
    EXPECT_EQ( legacy.num_pruned_leaves(), indexed.num_pruned_leaves() );
    CommunicationPlanTest::expectSamePlan( legacy, indexed );

    indexed.build( builder.cells(), partitioner.ownership(),
                   partitioner.cell_owner_map(),
                   partitioner.replication_depth() );
    EXPECT_EQ( legacy.live_cells(), indexed.live_cells() );
    CommunicationPlanTest::expectSamePlan( legacy, indexed );
}

/**
 * occupied_leaves_outside_live: 0 on the unmoved particles; 1 after rank 0
 * moves one particle to the centre of a pruned leaf and rebin() recounts the
 * leaves (the failure direction); 0 for the same move under All, whose live
 * set is every cell. A cell list of another size throws std::logic_error.
 */
void testOccupiedOutsideLive()
{
    using namespace LiveSetTest;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    AoSoA_t particles( "particles", NPP );
    Builder builder = make_builder( true );
    Partitioner partitioner( MPI_COMM_WORLD, REPL_DEPTH );
    build_and_partition( builder, partitioner, particles );
    const Plan near = make_plan( builder, partitioner,
                                 EmptyLeafPairs::NearOccupied );
    const Plan all = make_plan( builder, partitioner, EmptyLeafPairs::All );

    EXPECT_EQ( near.occupied_leaves_outside_live( builder.cells() ), 0 );
    EXPECT_EQ( all.occupied_leaves_outside_live( builder.cells() ), 0 );

    const int leaf = first_pruned_leaf( builder.cells(), near );
    ASSERT_GE( leaf, 0 ) << "no pruned leaf";
    const CellInfo target = builder.cells()[leaf];

    const int n_local = partitioner.num_local_particles();
    int has_local = rank == 0 ? n_local > 0 : 1;
    MPI_Bcast( &has_local, 1, MPI_INT, 0, MPI_COMM_WORLD );
    ASSERT_TRUE( has_local ) << "rank 0 holds no particle to move";
    if ( rank == 0 )
    {
        auto h = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      particles );
        auto hp = Cabana::slice<Position>( h );
        for ( int d = 0; d < 3; ++d )
            hp( 0, d ) = target.center[d];
        Cabana::deep_copy( particles, h );
    }
    Kokkos::fence();
    auto positions = Cabana::slice<Position>( particles );
    const RebinResult rr = builder.rebin( positions, n_local );
    EXPECT_EQ( rr.strays, 0 );
    EXPECT_EQ( builder.cells()[leaf].global_count, 1 );

    EXPECT_EQ( near.occupied_leaves_outside_live( builder.cells() ), 1 );
    EXPECT_EQ( all.occupied_leaves_outside_live( builder.cells() ), 0 );

    std::vector<CellInfo> shorter( builder.cells().begin(),
                                   builder.cells().end() - 1 );
    EXPECT_THROW( near.occupied_leaves_outside_live( shorter ),
                  std::logic_error );
}

//---------------------------------------------------------------------------//
// Near-field (P2P) leaf work and the work-weighted partition.
//---------------------------------------------------------------------------//
namespace LeafWorkTest
{
using namespace CommunicationPlanTest;
using Builder = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
using Partitioner = TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE>;
using Plan = CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE>;

bool owner_map_agrees_across_ranks(
    const std::unordered_map<MortonKey, int>& owners )
{
    const uint64_t h = owner_map_hash( owners );
    uint64_t hmin = h, hmax = h;
    MPI_Allreduce( MPI_IN_PLACE, &hmin, 1, MPI_UINT64_T, MPI_MIN,
                   MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &hmax, 1, MPI_UINT64_T, MPI_MAX,
                   MPI_COMM_WORLD );
    return hmin == hmax;
}

// p2p_leaf_work recomputed from the plan's neighbour lists and the counts of
// `cells`: n_t * sum n_s for each leaf of `cells` with a list, a listed
// neighbour absent from `cells` contributing 0; -1 elsewhere. missing counts
// the listed neighbours absent from `cells`.
std::vector<std::int64_t> brute_leaf_work( const Plan& plan,
                                           const std::vector<CellInfo>& cells,
                                           long long& missing )
{
    std::unordered_map<MortonKey, int> idx;
    for ( std::size_t i = 0; i < cells.size(); i++ )
        idx[cells[i].key] = static_cast<int>( i );
    const auto& lists = plan.p2p_plan().neighbor_lists;
    std::vector<std::int64_t> work( cells.size(), -1 );
    missing = 0;
    for ( std::size_t i = 0; i < cells.size(); i++ )
    {
        auto it = lists.find( cells[i].key );
        if ( !cells[i].is_leaf || it == lists.end() )
            continue;
        std::int64_t n_near = 0;
        for ( MortonKey s : it->second )
        {
            auto si = idx.find( s );
            if ( si == idx.end() )
                missing++;
            else
                n_near += cells[si->second].global_count;
        }
        work[i] = std::int64_t( cells[i].global_count ) * n_near;
    }
    return work;
}

// max/mean over ranks of the summed non-negative p2p_leaf_work entries
// (each rank's owned leaves under plan). 0 when the total is 0.
double work_imbalance( const Plan& plan, const std::vector<CellInfo>& cells )
{
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    long long mine = 0;
    for ( std::int64_t w : plan.p2p_leaf_work( cells ) )
        if ( w >= 0 )
            mine += w;
    std::vector<long long> all( nprocs );
    MPI_Allgather( &mine, 1, MPI_LONG_LONG, all.data(), 1, MPI_LONG_LONG,
                   MPI_COMM_WORLD );
    long long mx = 0, sum = 0;
    for ( long long v : all )
    {
        mx = std::max( mx, v );
        sum += v;
    }
    return sum > 0 ? double( mx ) * nprocs / double( sum ) : 0.0;
}
} // namespace LeafWorkTest

/**
 * p2p_leaf_work equals a brute recomputation from the neighbour lists, on
 * the tree the plan was built for and on a tree rebuilt from 60% of the
 * local particles (listed neighbours that vanish contribute 0). An unbuilt
 * plan throws std::logic_error.
 */
void testP2PLeafWork()
{
    using namespace LeafWorkTest;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    constexpr int npp = 4000;
    const double tol = 0.1;

    AoSoA_t particles( "particles", npp );
    Builder builder( MPI_COMM_WORLD, 32, 10,
                     std::array<double, 6>{ tol, tol, tol, tol, tol, tol },
                     tol );
    Partitioner partitioner( MPI_COMM_WORLD, 2 );
    auto plan = build_plan<TEST_MEMSPACE, TEST_EXECSPACE>(
        builder, partitioner, particles, npp, rank );

    long long missing = 0;
    {
        const auto& cells = builder.cells();
        const auto work = plan.p2p_leaf_work( cells );
        const auto expect = brute_leaf_work( plan, cells, missing );
        ASSERT_EQ( work.size(), cells.size() );
        EXPECT_EQ( missing, 0 );
        long long listed = 0;
        for ( std::size_t i = 0; i < cells.size(); i++ )
        {
            EXPECT_EQ( work[i], expect[i] ) << "cell " << i;
            listed += ( work[i] >= 0 );
            if ( cells[i].is_leaf && cells[i].global_count > 0 &&
                 partitioner.cell_owner( cells[i].key ) == rank )
                EXPECT_GT( work[i], 0 ) << "owned occupied leaf " << i;
        }
        EXPECT_EQ( listed,
                   static_cast<long long>( plan.p2p_plan().neighbor_lists.size() ) );
    }

    const int num_local = partitioner.num_local_particles();
    auto positions = Cabana::slice<Position>( particles );
    builder.build( positions, num_local * 3 / 5 );
    {
        const auto& cells = builder.cells();
        const auto work = plan.p2p_leaf_work( cells );
        const auto expect = brute_leaf_work( plan, cells, missing );
        ASSERT_EQ( work.size(), cells.size() );
        for ( std::size_t i = 0; i < cells.size(); i++ )
            EXPECT_EQ( work[i], expect[i] ) << "rebuilt cell " << i;
    }
    MPI_Allreduce( MPI_IN_PLACE, &missing, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    EXPECT_GT( missing, 0 ) << "the rebuilt tree drops no listed neighbour";

    Plan unbuilt( MPI_COMM_WORLD );
    EXPECT_THROW( unbuilt.p2p_leaf_work( builder.cells() ), std::logic_error );
}

/**
 * NearFieldWork balances P2P pair work where ParticleCount does not. The
 * clustered fixture (generate_test_particles, 48000 particles in total) with
 * set_near_softening( 0.01, 4.0 ) gives the cluster's leaves far more P2P
 * neighbours than the background's. The replication depth equals max_depth,
 * so every vertex is a leaf and no band constraint is kept: with bands, the
 * cluster's deep cells form their own band, which spreads the cluster evenly
 * under either weight. A leaf_work one entry short throws
 * std::invalid_argument on every rank (np 1 checks only this).
 */
void testNearFieldWorkBalance()
{
    using namespace LeafWorkTest;
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int num_global = 48000;
    constexpr int max_depth = 10;
    const int npp = num_global / nprocs;
    const double tol = 0.1;

    AoSoA_t particles( "particles", npp );
    generate_test_particles( particles, npp, rank );
    auto positions = Cabana::slice<Position>( particles );
    Builder builder( MPI_COMM_WORLD, 32, max_depth,
                     std::array<double, 6>{ tol, tol, tol, tol, tol, tol },
                     tol );
    builder.build( positions, npp );
    Partitioner partitioner( MPI_COMM_WORLD, max_depth, 0.05 );

    {
        std::vector<std::int64_t> short_work( builder.cells().size() - 1, 0 );
        bool threw = false;
        try
        {
            partitioner.partition_cells( builder.cells(), false, short_work );
        }
        catch ( const std::invalid_argument& )
        {
            threw = true;
        }
        EXPECT_TRUE( threw ) << "rank " << rank;
        EXPECT_EQ( MPI_Barrier( MPI_COMM_WORLD ), MPI_SUCCESS );
    }
    if ( nprocs == 1 )
        return;

    partitioner.partition( builder, particles, npp );
    auto make_plan = [&]()
    {
        Plan p( MPI_COMM_WORLD );
        p.set_near_softening( 0.01, 4.0 );
        p.build( builder.cells(), partitioner.ownership(),
                 partitioner.cell_owner_map(),
                 partitioner.replication_depth() );
        return p;
    };
    const auto& cells = builder.cells();
    auto count_leaves = [&]()
    {
        int mine = 0;
        for ( const auto& c : cells )
            mine += c.is_leaf && partitioner.cell_owner( c.key ) == rank;
        MPI_Allreduce( MPI_IN_PLACE, &mine, 1, MPI_INT, MPI_MIN,
                       MPI_COMM_WORLD );
        return mine;
    };

    const Plan count_plan = make_plan();
    const double count_imb = work_imbalance( count_plan, cells );
    const auto leaf_work = count_plan.p2p_leaf_work( cells );
    long long fallback = 0;
    for ( std::size_t i = 0; i < cells.size(); i++ )
        fallback += cells[i].is_leaf && cells[i].global_count > 0 &&
                    partitioner.cell_owner( cells[i].key ) == rank &&
                    leaf_work[i] < 0;
    MPI_Allreduce( MPI_IN_PLACE, &fallback, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    const int count_min_leaves = count_leaves();

    // Every leaf's r_t (neighbour lists are geometric, so r_t does not depend
    // on the owner): the granularity bounds of a work partition, and the
    // imbalance of an owner map, from replicated data.
    std::vector<std::int64_t> all_work( leaf_work );
    MPI_Allreduce( MPI_IN_PLACE, all_work.data(),
                   static_cast<int>( all_work.size() ), MPI_INT64_T, MPI_MAX,
                   MPI_COMM_WORLD );
    auto map_imbalance = [&]( const std::unordered_map<MortonKey, int>& owners )
    {
        std::vector<double> load( nprocs, 0.0 );
        double sum = 0.0;
        for ( std::size_t i = 0; i < cells.size(); i++ )
            if ( cells[i].is_leaf && all_work[i] > 0 )
            {
                load[owners.at( cells[i].key )] += double( all_work[i] );
                sum += double( all_work[i] );
            }
        return *std::max_element( load.begin(), load.end() ) * nprocs / sum;
    };
    double total = 0.0, heaviest = 0.0;
    std::vector<double> lw;
    for ( std::size_t i = 0; i < cells.size(); i++ )
        if ( cells[i].is_leaf && all_work[i] > 0 )
        {
            lw.push_back( double( all_work[i] ) );
            total += lw.back();
            heaviest = std::max( heaviest, lw.back() );
        }
    std::sort( lw.rbegin(), lw.rend() );
    std::vector<double> bins( nprocs, 0.0 );
    for ( double w : lw )
        *std::min_element( bins.begin(), bins.end() ) += w;
    const double lpt = *std::max_element( bins.begin(), bins.end() ) * nprocs / total;
    if ( rank == 0 )
        std::printf( "[nfb-fixture] np %d ParticleCount work max/mean %.4f, min "
                     "leaves per rank %d, heaviest leaf / mean rank work %.4f, "
                     "LPT max/mean %.4f, leaves %zu\n",
                     nprocs, count_imb, count_min_leaves,
                     heaviest * nprocs / total, lpt, lw.size() );
    ASSERT_GE( count_imb, 1.20 )
        << "fixture: ParticleCount leaves too little work imbalance";
    ASSERT_GE( count_min_leaves, 50 ) << "fixture: a rank has under 50 leaves";

    partitioner.repartition( builder, particles,
                             partitioner.num_local_particles(), leaf_work );
    const Plan near_plan = make_plan();
    const double near_imb = work_imbalance( near_plan, cells );
    {
        // Diagnostic only: PartKway on the same, fully known work.
        const auto kway = partitioner.partition_cells( cells, false, all_work );
        const double near_map = map_imbalance( partitioner.cell_owner_map() );
        const double kway_imb = map_imbalance( kway );
        if ( rank == 0 )
            std::printf( "[nfb-diag] np %d near (from map) %.4f PartKway near "
                         "%.4f\n",
                         nprocs, near_map, kway_imb );
    }
    if ( rank == 0 )
        std::printf( "[nfb] np %d work max/mean count %.4f near %.4f "
                     "fallback %lld\n",
                     nprocs, count_imb, near_imb, fallback );
    EXPECT_LE( near_imb, 1.10 );
    EXPECT_LT( near_imb, count_imb );
    EXPECT_GE( count_leaves(), 50 );
    EXPECT_TRUE( owner_map_agrees_across_ranks( partitioner.cell_owner_map() ) );
    for ( const auto& c : cells )
        if ( c.is_leaf )
        {
            const int r = partitioner.cell_owner( c.key );
            EXPECT_TRUE( r >= 0 && r < nprocs ) << "leaf " << c.key << " owner " << r;
        }
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( CommunicationPlan, testBuildAndValidBasic )
{
    testBuildAndValid( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testBuildAndValidSmall )
{
    testBuildAndValid( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testVerticalPlanStructureBasic )
{
    testVerticalPlanStructure( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testVerticalPlanStructureSmall )
{
    testVerticalPlanStructure( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testVerticalPlanBalanceBasic )
{
    testVerticalPlanBalance( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testVerticalPlanBalanceSmall )
{
    testVerticalPlanBalance( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testM2LInteractionListsBasic )
{
    testM2LInteractionLists( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testM2LInteractionListsSmall )
{
    testM2LInteractionLists( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testM2LBalanceBasic )
{
    testM2LBalance( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testM2LBalanceSmall )
{
    testM2LBalance( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testP2PNeighborListsBasic )
{
    testP2PNeighborLists( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testP2PNeighborListsSmall )
{
    testP2PNeighborLists( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testP2PGhostConsistencyBasic )
{
    testP2PGhostConsistency( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testP2PGhostConsistencySmall )
{
    testP2PGhostConsistency( 500, 32, 10, 0.1, 2 );
}

TEST( CommunicationPlan, testSingleRankNoTransfers )
{
    testSingleRankNoTransfers( 10000, 128, 15, 0.1, 3 );
}

// A deep tree at Beatnik's measurement leaf size and MAC, with the
// near-softening floor active, and the default configuration.
TEST( CommunicationPlan, testIndexedMatchesLegacyDeep )
{
    testIndexedMatchesLegacy( 4000, 8, 10, 0.1, 1, 0.3, 1.0e-3 );
}

TEST( CommunicationPlan, testIndexedMatchesLegacyBasic )
{
    testIndexedMatchesLegacy( 10000, 128, 15, 0.1, 3, 0.5, 0.0 );
}

TEST( CommunicationPlan, liveSetHalo ) { testLiveSetHalo(); }

TEST( CommunicationPlan, liveSetKeepsOccupiedPairs )
{
    testLiveSetKeepsOccupiedPairs();
}

TEST( CommunicationPlan, liveSetIndexedMatchesLegacy )
{
    testLiveSetIndexedMatchesLegacy();
}

TEST( CommunicationPlan, occupiedOutsideLive ) { testOccupiedOutsideLive(); }

TEST( CommunicationPlan, p2pLeafWork ) { testP2PLeafWork(); }

TEST( CommunicationPlan, nearFieldWorkBalance ) { testNearFieldWorkBalance(); }

//---------------------------------------------------------------------------//

} // end namespace Test
