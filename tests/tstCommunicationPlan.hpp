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

#include "CanopyTest_Common.hpp"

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
using Plan = CommunicationPlan<TEST_MEMSPACE, TEST_EXECSPACE>;

// A tree built on the clustered draw (seed 42 + rank) and partitioned.
struct PlanFixture
{
    int rank, nprocs;
    AoSoA_t particles;
    TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE> builder;
    TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE> partitioner;

    PlanFixture( int num_particles_per_rank, int ncrit, int max_depth,
                 double tolerance, int replication_depth )
        : particles( "particles", num_particles_per_rank )
        , builder( MPI_COMM_WORLD, ncrit, max_depth,
                   std::array<double, 6>{ tolerance, tolerance, tolerance,
                                          tolerance, tolerance, tolerance },
                   tolerance )
        , partitioner( MPI_COMM_WORLD, replication_depth )
    {
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
        CanopyTest::generate_clustered_positions<Position>(
            particles, num_particles_per_rank, 42 + rank );
        builder.build( Cabana::slice<Position>( particles ),
                       num_particles_per_rank );
        partitioner.partition( builder, particles, num_particles_per_rank );
    }

    void build( Plan& plan ) const
    {
        plan.build( builder.cells(), partitioner.cell_owner_map(),
                    partitioner.replication_depth() );
    }

    Plan make_plan() const
    {
        Plan p( MPI_COMM_WORLD );
        build( p );
        return p;
    }
};

void expectSameTransfers( const std::vector<CellTransfer>& a,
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
}

// Every public field of two plans is equal: the M2M and L2L sends,
// receives, shared cells and max depth; every M2L interaction list (source
// keys and cell indices) and the M2L sends and receives; every P2P neighbor
// list, the ghost keys and owners, and the send leaves. Vectors are compared
// in order, maps by key.
void expectSamePlan( const Plan& x, const Plan& y )
{
    expectSameTransfers( x.m2m_plan().sends, y.m2m_plan().sends,
                         "m2m sends" );
    expectSameTransfers( x.m2m_plan().receives, y.m2m_plan().receives,
                         "m2m receives" );
    EXPECT_EQ( x.m2m_plan().shared_cells, y.m2m_plan().shared_cells );
    EXPECT_EQ( x.m2m_plan().max_depth, y.m2m_plan().max_depth );
    expectSameTransfers( x.l2l_plan().sends, y.l2l_plan().sends,
                         "l2l sends" );
    expectSameTransfers( x.l2l_plan().receives, y.l2l_plan().receives,
                         "l2l receives" );
    EXPECT_EQ( x.l2l_plan().shared_cells, y.l2l_plan().shared_cells );
    EXPECT_EQ( x.l2l_plan().max_depth, y.l2l_plan().max_depth );

    const auto& xl = x.m2l_interaction_lists();
    const auto& yl = y.m2l_interaction_lists();
    EXPECT_EQ( xl.size(), yl.size() ) << "m2l target count";
    for ( const auto& [t, sources] : xl )
    {
        auto it = yl.find( t );
        ASSERT_TRUE( it != yl.end() ) << "m2l target " << t << " missing";
        EXPECT_EQ( sources, it->second ) << "m2l list of " << t;
    }
    expectSameTransfers( x.m2l_plan().sends, y.m2l_plan().sends,
                         "m2l sends" );
    expectSameTransfers( x.m2l_plan().receives, y.m2l_plan().receives,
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
    expectSameTransfers( x.p2p_plan().send_leaves, y.p2p_plan().send_leaves,
                         "p2p send leaves" );
}

// On more than one rank, some rank has an M2L receive or a P2P ghost, so a
// comparison of two plans covers cross-rank traffic.
void expectCrossRankTraffic( const Plan& plan )
{
    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( nprocs == 1 )
        return;
    long long local = static_cast<long long>(
        plan.m2l_plan().receives.size() +
        plan.p2p_plan().ghost_leaf_keys.size() );
    long long global = 0;
    MPI_Allreduce( &local, &global, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD );
    EXPECT_GT( global, 0 ) << "no cross-rank traffic to compare";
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
void checkBuildAndValid( const CommunicationPlanTest::PlanFixture& f )
{
    CommunicationPlanTest::Plan plan( MPI_COMM_WORLD );

    // Check 1: not yet valid
    EXPECT_FALSE( plan.valid() );

    // Check 2: valid after build
    f.build( plan );
    EXPECT_TRUE( plan.valid() );

    // Check 3: invalidate clears it
    plan.invalidate();
    EXPECT_FALSE( plan.valid() );

    // Check 4: rebuild restores it
    f.build( plan );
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
void checkVerticalPlanStructure( const CommunicationPlanTest::PlanFixture& f,
                                 const CommunicationPlanTest::Plan& plan )
{
    const auto& cells = f.builder.cells();
    const int replication_depth = f.partitioner.replication_depth();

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
 * Verify that M2M, L2L and M2L send/receive counts are globally balanced.
 *
 * Every send on one rank must correspond to a receive on another, so the
 * global sum of sends must equal the global sum of receives for each plan.
 *
 * Checks, for each of M2M, L2L and M2L:
 *   1. Global sends == global receives.
 *   2. CellTransfer::remote_rank is a valid rank in [0, nprocs).
 */
void checkTransferBalance( const CommunicationPlanTest::PlanFixture& f,
                           const CommunicationPlanTest::Plan& plan )
{
    struct Transfers
    {
        const char* name;
        const std::vector<CellTransfer>& sends;
        const std::vector<CellTransfer>& receives;
    };
    for ( const Transfers& t :
          { Transfers{ "M2M", plan.m2m_plan().sends, plan.m2m_plan().receives },
            Transfers{ "L2L", plan.l2l_plan().sends, plan.l2l_plan().receives },
            Transfers{ "M2L", plan.m2l_plan().sends,
                       plan.m2l_plan().receives } } )
    {
        int local_sends = static_cast<int>( t.sends.size() );
        int local_recvs = static_cast<int>( t.receives.size() );

        int global_sends = 0, global_recvs = 0;
        MPI_Allreduce( &local_sends, &global_sends, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( &local_recvs, &global_recvs, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );

        // Check 1
        EXPECT_EQ( global_sends, global_recvs )
            << t.name << " plan: global sends != global receives";

        // Check 2
        for ( const auto* list : { &t.sends, &t.receives } )
            for ( const auto& ct : *list )
            {
                EXPECT_GE( ct.remote_rank, 0 ) << t.name;
                EXPECT_LT( ct.remote_rank, f.nprocs ) << t.name;
            }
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
void checkM2LInteractionLists( const CommunicationPlanTest::PlanFixture& f,
                               const CommunicationPlanTest::Plan& plan )
{
    // Build a lookup set of all cell keys in the tree
    std::unordered_set<MortonKey> cell_key_set;
    for ( const auto& c : f.builder.cells() )
        cell_key_set.insert( c.key );

    const auto& ilists = plan.m2l_interaction_lists();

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
 * Verify P2P neighbor list invariants.
 *
 * Checks:
 *   1. Every locally-owned leaf has a neighbor list entry.
 *   2. Each neighbor list contains the cell itself (self-interaction).
 *   3. Every key in a neighbor list exists in the tree.
 *   4. Every key in a neighbor list maps to a leaf cell.
 */
void checkP2PNeighborLists( const CommunicationPlanTest::PlanFixture& f,
                            const CommunicationPlanTest::Plan& plan )
{
    const auto& cells = f.builder.cells();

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
        int owner = f.partitioner.cell_owner( c.key );
        if ( owner != f.rank )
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
void checkP2PGhostConsistency( const CommunicationPlanTest::PlanFixture& f,
                               const CommunicationPlanTest::Plan& plan )
{
    const auto& cells = f.builder.cells();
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
        if ( c.is_leaf && f.partitioner.cell_owner( c.key ) == f.rank )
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
        EXPECT_LT( gowner, f.nprocs );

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
 * Checks (one rank only):
 *   1. M2M sends and receives are empty.
 *   2. L2L sends and receives are empty.
 *   3. M2L sends and receives are empty.
 *   4. P2P ghost list is empty.
 */
void checkSingleRankNoTransfers( const CommunicationPlanTest::PlanFixture& f,
                                 const CommunicationPlanTest::Plan& plan )
{
    if ( f.nprocs != 1 )
        return;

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
 * The plan's P2P CSR holds exactly P2PPlan::neighbor_lists: its targets with
 * a non-empty group are the map's keys, and each group, mapped to keys, is
 * its target's list in order. The CSR has cells.size() + 1 offsets.
 */
void checkP2PCsrMatchesNeighborLists(
    const CommunicationPlanTest::PlanFixture& f,
    const CommunicationPlanTest::Plan& plan )
{
    const auto& cells = f.builder.cells();
    const auto& lists = plan.p2p_plan().neighbor_lists;
    const auto& csr = plan.p2p_neighbor_csr();
    ASSERT_EQ( csr.offsets.size(), cells.size() + 1 );
    EXPECT_EQ( csr.offsets.front(), 0 );
    EXPECT_EQ( static_cast<std::size_t>( csr.offsets.back() ),
               csr.sources.size() );
    EXPECT_GT( lists.size(), 0u );

    std::size_t n_targets = 0;
    for ( std::size_t t = 0; t < cells.size(); ++t )
    {
        const int first = csr.offsets[t];
        const int last = csr.offsets[t + 1];
        ASSERT_LE( first, last );
        if ( first == last )
            continue;
        ++n_targets;
        auto it = lists.find( cells[t].key );
        ASSERT_NE( it, lists.end() )
            << "CSR target " << t << " is not a neighbor_lists key";
        std::vector<MortonKey> keys;
        for ( int n = first; n < last; ++n )
        {
            const int s = csr.sources[n];
            ASSERT_GE( s, 0 );
            ASSERT_LT( static_cast<std::size_t>( s ), cells.size() );
            keys.push_back( cells[s].key );
        }
        EXPECT_EQ( keys, it->second ) << "CSR target " << t;
    }
    EXPECT_EQ( n_targets, lists.size() );
}

//---------------------------------------------------------------------------//
// Every invariant above on one default plan, each failure traced with the
// name of the invariant that failed.
void testPlanInvariants( int num_particles_per_rank, int ncrit, int max_depth,
                         double tolerance, int replication_depth )
{
    using namespace CommunicationPlanTest;

    const PlanFixture f( num_particles_per_rank, ncrit, max_depth, tolerance,
                         replication_depth );
    {
        SCOPED_TRACE( "BuildAndValid" );
        checkBuildAndValid( f );
    }
    const Plan plan = f.make_plan();
    const std::pair<const char*, void ( * )( const PlanFixture&, const Plan& )>
        checks[] = {
            { "VerticalPlanStructure", checkVerticalPlanStructure },
            { "TransferBalance", checkTransferBalance },
            { "M2LInteractionLists", checkM2LInteractionLists },
            { "P2PNeighborLists", checkP2PNeighborLists },
            { "P2PGhostConsistency", checkP2PGhostConsistency },
            { "SingleRankNoTransfers", checkSingleRankNoTransfers },
            { "P2PCsrMatchesNeighborLists", checkP2PCsrMatchesNeighborLists },
        };
    for ( const auto& [name, check] : checks )
    {
        SCOPED_TRACE( name );
        check( f, plan );
    }
}

//---------------------------------------------------------------------------//
/**
 * A second build on the same plan object produces exactly the plan a fresh
 * object builds, on one tree and one partition, so emission buffers kept
 * across builds leave no residue. Every public field is compared
 * (expectSamePlan).
 */
void testRebuildMatchesFresh( int num_particles_per_rank, int ncrit,
                               int max_depth, double tolerance,
                               int replication_depth, double mac_theta,
                               double softening )
{
    using namespace CommunicationPlanTest;

    const PlanFixture f( num_particles_per_rank, ncrit, max_depth, tolerance,
                         replication_depth );
    auto make = [&]()
    {
        Plan p( MPI_COMM_WORLD, mac_theta );
        p.set_near_softening( softening, 4.0 );
        f.build( p );
        return p;
    };
    const Plan fresh = make();
    Plan rebuilt = make();

    // The fixture must exercise every part of the plan being compared.
    EXPECT_GT( fresh.m2l_interaction_lists().size(), 0u );
    EXPECT_GT( fresh.p2p_plan().neighbor_lists.size(), 0u );
    expectCrossRankTraffic( fresh );

    f.build( rebuilt );
    expectSamePlan( fresh, rebuilt );
}

//---------------------------------------------------------------------------//
/**
 * M2LListStorage::EmissionsOnly changes what the plan keeps, not what it
 * sends. On one tree, a Materialized and an EmissionsOnly plan have
 * equal m2l_emissions(), M2L receives and sends, element for element; the
 * Materialized plan's lists are exactly its emissions grouped by target and
 * sorted by source key; and m2l_interaction_lists() on the EmissionsOnly
 * plan throws std::logic_error.
 */
void testEmissionsOnlyKeepsTransfers( int num_particles_per_rank, int ncrit,
                                      int max_depth, double tolerance,
                                      int replication_depth )
{
    using namespace CommunicationPlanTest;

    const PlanFixture f( num_particles_per_rank, ncrit, max_depth, tolerance,
                         replication_depth );
    const auto& cells = f.builder.cells();

    auto make = [&]( M2LListStorage storage )
    {
        Plan p( MPI_COMM_WORLD );
        p.set_m2l_list_storage( storage );
        f.build( p );
        return p;
    };
    Plan full = make( M2LListStorage::Materialized );
    Plan lean = make( M2LListStorage::EmissionsOnly );
    ASSERT_EQ( full.built_m2l_list_storage(), M2LListStorage::Materialized );
    ASSERT_EQ( lean.built_m2l_list_storage(), M2LListStorage::EmissionsOnly );

    const auto& emits = full.m2l_emissions();
    EXPECT_GT( emits.size(), 0u );
    EXPECT_EQ( emits, lean.m2l_emissions() );

    expectSameTransfers( full.m2l_plan().receives, lean.m2l_plan().receives,
                         "m2l receives" );
    expectSameTransfers( full.m2l_plan().sends, lean.m2l_plan().sends,
                         "m2l sends" );

    // The emissions grouped by target, each group sorted by source key.
    std::unordered_map<MortonKey, std::vector<std::pair<MortonKey, int>>>
        grouped;
    for ( const auto& [t, s] : emits )
        grouped[cells[t].key].push_back( { cells[s].key, s } );
    for ( auto& kv : grouped )
        std::sort( kv.second.begin(), kv.second.end() );
    const auto& lists = full.m2l_interaction_lists();
    EXPECT_EQ( lists.size(), grouped.size() ) << "m2l target count";
    for ( const auto& [t, sources] : grouped )
    {
        auto it = lists.find( t );
        ASSERT_TRUE( it != lists.end() ) << "m2l target " << t << " missing";
        EXPECT_EQ( it->second, sources ) << "m2l list of " << t;
    }

    EXPECT_THROW( lean.m2l_interaction_lists(), std::logic_error );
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

constexpr int NPP = 2000;
constexpr int NCRIT = 32;
constexpr int MAX_DEPTH = 10;
constexpr double TOL = 0.1;
constexpr int REPL_DEPTH = 2;

inline void generate_two_blobs( AoSoA_t& particles, int n, int rank )
{
    std::mt19937 gen( 4242 + 7919 * rank );
    std::normal_distribution<double> blob( 0.0, 0.03 );
    CanopyTest::fill_particles( particles, n,
                                [&]( auto& h, int i )
                                {
                                    auto hp = Cabana::slice<Position>( h );
                                    const double c =
                                        ( i % 2 == 0 ) ? 0.25 : 0.75;
                                    for ( int d = 0; d < 3; ++d )
                                        hp( i, d ) = std::clamp(
                                            c + blob( gen ), 0.0, 1.0 );
                                } );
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
                       EmptyLeafPairs mode )
{
    Plan p( MPI_COMM_WORLD );
    p.set_empty_leaf_pairs( mode );
    p.build( builder.cells(),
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
    std::vector<std::uint64_t> local;
    if ( which == 0 )
    {
        for ( const auto& [t, sources] : plan.m2l_interaction_lists() )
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
    const auto all = CanopyTest::allgatherv( local );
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

    int pruned = 0, bad = 0;
    for ( std::size_t i = 0; i < cells.size(); ++i )
    {
        const CellInfo& c = cells[i];
        bool expect;
        if ( !c.is_leaf )
            expect = live_child[i];
        else if ( c.global_count > 0 )
            expect = true;
        else
            expect = touches_occupied[i];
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
    }
}

/**
 * Under NearOccupied a second build of the same object gives the plan and
 * live set a fresh object builds.
 */
void testLiveSetRebuildMatchesFresh()
{
    using namespace LiveSetTest;

    AoSoA_t particles( "particles", NPP );
    Builder builder = make_builder( true );
    Partitioner partitioner( MPI_COMM_WORLD, REPL_DEPTH );
    build_and_partition( builder, partitioner, particles );

    const Plan fresh = make_plan( builder, partitioner,
                                  EmptyLeafPairs::NearOccupied );
    Plan rebuilt = make_plan( builder, partitioner,
                              EmptyLeafPairs::NearOccupied );
    EXPECT_GT( fresh.num_pruned_leaves(), 0 );
    EXPECT_GT( fresh.m2l_interaction_lists().size(), 0u );
    EXPECT_GT( fresh.p2p_plan().neighbor_lists.size(), 0u );
    expectCrossRankTraffic( fresh );

    rebuilt.build( builder.cells(),
                   partitioner.cell_owner_map(),
                   partitioner.replication_depth() );
    EXPECT_EQ( fresh.live_cells(), rebuilt.live_cells() );
    EXPECT_EQ( fresh.num_pruned_leaves(), rebuilt.num_pruned_leaves() );
    expectSamePlan( fresh, rebuilt );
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
// RUN TESTS
//---------------------------------------------------------------------------//

TEST( CommunicationPlan, testPlanInvariantsBasic )
{
    testPlanInvariants( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, testPlanInvariantsSmall )
{
    testPlanInvariants( 500, 32, 10, 0.1, 2 );
}

// A deep tree at Beatnik's measurement leaf size and MAC, with the
// near-softening floor active, and the default configuration.
TEST( CommunicationPlan, testRebuildMatchesFreshDeep )
{
    testRebuildMatchesFresh( 4000, 8, 10, 0.1, 1, 0.3, 1.0e-3 );
}

TEST( CommunicationPlan, testRebuildMatchesFreshBasic )
{
    testRebuildMatchesFresh( 10000, 128, 15, 0.1, 3, 0.5, 0.0 );
}

TEST( CommunicationPlan, emissionsOnlyKeepsTransfers )
{
    testEmissionsOnlyKeepsTransfers( 10000, 128, 15, 0.1, 3 );
}

TEST( CommunicationPlan, liveSetHalo ) { testLiveSetHalo(); }

TEST( CommunicationPlan, liveSetKeepsOccupiedPairs )
{
    testLiveSetKeepsOccupiedPairs();
}

TEST( CommunicationPlan, liveSetRebuildMatchesFresh )
{
    testLiveSetRebuildMatchesFresh();
}

TEST( CommunicationPlan, occupiedOutsideLive ) { testOccupiedOutsideLive(); }

//---------------------------------------------------------------------------//

} // end namespace Test
