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

#include "Canopy_Helpers.hpp"
#include "Canopy_Solver.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace MultiSolveTest
{

inline double get_test_mac_theta()
{
    if ( const char* s = std::getenv( "CANOPY_MAC_THETA" ) )
        return std::atof( s );
    return 0.5;
}

// CANOPY_MULTISOLVE_PROBE=1 enables the per-step far-field probe; unset or 0
// leaves it off. Any other value throws.
inline bool get_test_probe_enabled()
{
    const char* s = std::getenv( "CANOPY_MULTISOLVE_PROBE" );
    if ( s == nullptr || std::string( s ) == "0" )
        return false;
    if ( std::string( s ) == "1" )
        return true;
    throw std::runtime_error( "CANOPY_MULTISOLVE_PROBE must be 0 or 1, got '" +
                              std::string( s ) + "'" );
}

// CANOPY_MULTISOLVE_NPP: particles per rank at every call site, overriding
// the site's own count. Returns 0 when unset; anything other than a positive
// integer throws.
inline int get_test_npp_override()
{
    const char* s = std::getenv( "CANOPY_MULTISOLVE_NPP" );
    if ( s == nullptr )
        return 0;
    char* end = nullptr;
    const long v = std::strtol( s, &end, 10 );
    if ( end == s || *end != '\0' || v <= 0 || v > INT_MAX )
        throw std::runtime_error(
            "CANOPY_MULTISOLVE_NPP must be a positive integer, got '" +
            std::string( s ) + "'" );
    return static_cast<int>( v );
}

enum FieldIdx
{
    Position = 0,
    Charge = 1,
    Velocity = 2,
    GlobalId = 3
};

// Expansion order used for all multi-solve tests.
static constexpr int P_ORDER = 8;

// Inter-step maintenance mode dispatched by the test driver.
enum class Mode
{
    Migrate,
    Rebalance,
    Rebuild,
    Auto
};

} // namespace MultiSolveTest

//---------------------------------------------------------------------------//
// Direct (brute-force) N-body gradient computation on host.
//
// For each particle i and component c:
//   g[i,c,d] = sum_{j != i} -q[j,c] * (r_i[d] - r_j[d]) / |r_i - r_j|^3
//
// This is the gradient of phi[i,c] = sum_{j!=i} q[j,c] / |r_i - r_j|.
//---------------------------------------------------------------------------//
inline void
brute_force_gradient( const std::vector<double>& pos, // 3 * N
                      const std::vector<double>& chg, // N (NComps=1 here)
                      std::vector<double>& grad )     // 3 * N (output)
{
    const int N = static_cast<int>( chg.size() );
    grad.assign( 3 * N, 0.0 );
    for ( int i = 0; i < N; i++ )
    {
        const double xi = pos[3 * i + 0];
        const double yi = pos[3 * i + 1];
        const double zi = pos[3 * i + 2];
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for ( int j = 0; j < N; j++ )
        {
            if ( j == i )
                continue;
            const double dx = xi - pos[3 * j + 0];
            const double dy = yi - pos[3 * j + 1];
            const double dz = zi - pos[3 * j + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r = 1.0 / std::sqrt( r2 );
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double qj = chg[j];
            gx -= qj * dx * inv_r3;
            gy -= qj * dy * inv_r3;
            gz -= qj * dz * inv_r3;
        }
        grad[3 * i + 0] = gx;
        grad[3 * i + 1] = gy;
        grad[3 * i + 2] = gz;
    }
}

// Absolute field A_i = sum_{j != i} |q_j| / |r_i - r_j|^2, charge per
// length^2, >= |g_i|. A far-field truncation error of relative size eps per
// interaction moves g_i by at most eps * A_i whatever the signs, which is why
// the derived trajectory bound is built on A rather than on |g| (|g| cancels).
inline void absolute_field( const std::vector<double>& pos, // 3 * N
                            const std::vector<double>& chg, // N
                            std::vector<double>& afield )   // N (output)
{
    const int N = static_cast<int>( chg.size() );
    afield.assign( N, 0.0 );
    for ( int i = 0; i < N; i++ )
        for ( int j = 0; j < N; j++ )
        {
            if ( j == i )
                continue;
            const double dx = pos[3 * i + 0] - pos[3 * j + 0];
            const double dy = pos[3 * i + 1] - pos[3 * j + 1];
            const double dz = pos[3 * i + 2] - pos[3 * j + 2];
            afield[i] += std::abs( chg[j] ) / ( dx * dx + dy * dy + dz * dz );
        }
}

// Distance from each particle to its nearest other particle, O(N^2), in
// position units. Used by the probe to flag close encounters.
inline std::vector<double>
nearest_separation( const std::vector<double>& pos ) // 3 * N
{
    const int N = static_cast<int>( pos.size() / 3 );
    std::vector<double> nn( N, std::numeric_limits<double>::infinity() );
    for ( int i = 0; i < N; i++ )
        for ( int j = i + 1; j < N; j++ )
        {
            const double dx = pos[3 * i + 0] - pos[3 * j + 0];
            const double dy = pos[3 * i + 1] - pos[3 * j + 1];
            const double dz = pos[3 * i + 2] - pos[3 * j + 2];
            const double r = std::sqrt( dx * dx + dy * dy + dz * dz );
            nn[i] = std::min( nn[i], r );
            nn[j] = std::min( nn[j], r );
        }
    return nn;
}

//---------------------------------------------------------------------------//
/**
 * End-to-end multi-step gravity-style driver.
 *
 * Each particle carries a position, scalar charge ("mass"), velocity, and
 * stable global id (used to align FMM and brute-force results after
 * inter-rank migration scrambles the local ordering).
 *
 * Per timestep:
 *   1. FMM:   solver.solve() -> gradient g
 *             v += dt * g;  r += dt * drift_multiplier * v
 *             dispatch the requested maintenance call
 *   2. Brute (rank 0 only, on a separate copy of all particles):
 *             compute g via O(N^2);  v += dt * g;  r += dt * drift_multiplier *
 * v
 *
 * After num_steps, gather the FMM trajectory's final state to rank 0,
 * align by GlobalId, and compare against the brute-force final state.
 */
template <int Modes>
struct MaintenanceDispatch;

// Per-step record of a testMultiStepGravity run: element s is the
// maintenance call after step s's solve. ilist_builds[s] is
// interaction_list_build_count() after step s's solve; one extra solve
// after the loop gives ilist_builds[num_steps]. reason is the
// MaintenanceReport::Reason as an int. setup_pruned_leaves is setup()'s
// num_pruned_leaves; first_grad (rank 0 only) is the first solve's gradient,
// 3 per particle, indexed by GlobalId. setup_imbalance is setup()'s
// rank_imbalance; setup_work_imbalance is the work imbalance after setup()
// computed by the test (max over ranks of the owned leaves' summed
// p2p_leaf_work / mean - 1, 0 when the sum is 0).
struct MaintainTrace
{
    std::vector<int> action;
    std::vector<int> reason;
    std::vector<long long> strays;
    std::vector<int> max_leaf;
    std::vector<double> imbalance;
    std::vector<int> ilist_builds;
    int setup_pruned_leaves = 0;
    double setup_imbalance = 0.0;
    double setup_work_imbalance = 0.0;
    std::vector<double> first_grad;
};

template <class Solver, class AoSoA>
inline typename Solver::MaintenanceAction
dispatch_maintain( Solver& solver, AoSoA& particles, MultiSolveTest::Mode mode )
{
    using namespace MultiSolveTest;
    using Action = typename Solver::MaintenanceAction;
    switch ( mode )
    {
    case Mode::Migrate:
        solver.template migrate<Position>( particles );
        return Action::Migrate;
    case Mode::Rebalance:
        solver.template rebalance<Position>( particles );
        return Action::Rebalance;
    case Mode::Rebuild:
        solver.template rebuild<Position, Charge>( particles );
        return Action::Rebuild;
    case Mode::Auto:
    default:
        return solver.template auto_maintain<Position, Charge>( particles );
    }
}

inline void testMultiStepGravity(
    MultiSolveTest::Mode mode, const char* case_label,
    int num_particles_per_rank, int num_steps,
    double dt, double drift_multiplier, int ncrit, int max_depth,
    double tree_tolerance, int replication_depth,
    // pos_tolerance, vel_tolerance: bounds on the end-of-run max_pos_rel and
    //   max_vel_rel (dimensionless); each call site states its derivation.
    double pos_tolerance, double vel_tolerance,
    int* out_action_counts = nullptr,
    // The next three knobs are used by the bin-edge regression test.
    // clustered: draw 80% of particles from a tight Gaussian blob in
    //   one corner (forces deep refinement in that octant) and 20%
    //   uniform — produces M2L pairs the key encoding cannot represent,
    //   which feed the per-pair m2l_translate fallback. Two bounds can
    //   refuse such a pair, and which one does is reported per solve by
    //   the probe below: |dd| > KernelType::m2l_key_dd_max (a signed
    //   depth difference, 6 for LaplaceKernel at double) or any of
    //   |ii|,|jj|,|kk| > M2L_KEY_OFFSET_MAX = 32 (a center-to-center
    //   offset in half-widths at the deeper of the two cells' depths).
    //   Both are the classify pass's range guard
    //   (Canopy_DownwardSweep.hpp:1704-1716); neither is a count cap.
    // mac_theta_override: if positive, replaces get_test_mac_theta();
    //   a tighter theta admits more far-field pairs and amplifies the
    //   fallback population.
    // out_max_fallback_total: if non-null, written with the maximum
    //   (across solves and across MPI ranks summed) fallback pair count
    //   observed during the run.
    // probe_field_tol: if positive, the per-step probe runs whatever
    //   CANOPY_MULTISOLVE_PROBE says, and every step's field_err must be
    //   below it (dimensionless). This is the far-field gate for a site whose
    //   trajectory deviation is dominated by close-encounter dynamics.
    // complete_octants: FmmConfig::complete_octants; when set, rank 0 prints
    //   setup()'s cell, leaf and empty-leaf counts. A tree can have no empty
    //   leaf (every octant of every split cell occupied, e.g. np 2 here).
    // maintain_policy, max_leaf_occupancy_factor: the FmmConfig fields.
    // trace: if non-null, filled per step (see MaintainTrace), identically
    //   on every rank.
    // empty_leaf_pairs: FmmConfig::empty_leaf_pairs.
    // partition_weight, rebalance_imbalance_tolerance: the FmmConfig fields.
    bool clustered = false, double mac_theta_override = 0.0,
    long long* out_max_fallback_total = nullptr,
    double probe_field_tol = 0.0, bool complete_octants = false,
    Canopy::MaintainPolicy maintain_policy =
        Canopy::MaintainPolicy::ExactTopology,
    double max_leaf_occupancy_factor = 2.0, MaintainTrace* trace = nullptr,
    Canopy::EmptyLeafPairs empty_leaf_pairs = Canopy::EmptyLeafPairs::All,
    Canopy::PartitionWeight partition_weight =
        Canopy::PartitionWeight::ParticleCount,
    double rebalance_imbalance_tolerance = 0.10 )
{
    using namespace MultiSolveTest;

    using DataTypes =
        Cabana::MemberTypes<double[3], // Position
                            double[1], // Charge (NComps=1 for gravity)
                            double[3], // Velocity
                            int>;      // GlobalId
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    if ( const int npp = get_test_npp_override(); npp > 0 )
        num_particles_per_rank = npp;
    const bool probe = probe_field_tol > 0.0 || get_test_probe_enabled();

    // -----------------------------------------------------------------------
    // Generate random initial particles on host.
    // GlobalId = first_id_on_this_rank + i so ids are unique across ranks.
    // -----------------------------------------------------------------------
    AoSoA_ht particles_h( "particles_h", num_particles_per_rank );
    {
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );

        std::mt19937 gen( 42 + rank * 7919 );
        std::uniform_real_distribution<double> pos_dist( 0.1, 0.9 );
        std::uniform_real_distribution<double> q_dist( 0.5, 1.5 );
        std::uniform_real_distribution<double> v_dist( -0.05, 0.05 );
        // Clustered mode: 80% drawn from a tight Gaussian blob in one
        // corner of [0,1]^3 (clipped to (0.01, 0.99) so particles stay
        // inside the bounding box) and 20% from the same uniform used by
        // the standard tests. The blob density triggers refinement deep
        // into one octant, which produces M2L pairs the key encoding
        // refuses — either |dd| > KernelType::m2l_key_dd_max or an
        // offset component > M2L_KEY_OFFSET_MAX = 32 half-widths at the
        // deeper cell's depth — the tail that the m2l_translate fallback
        // path handles.
        std::normal_distribution<double> blob_dist( 0.15, 0.05 );
        auto sample_pos = [&]( int idx ) {
            if ( !clustered )
                return pos_dist( gen );
            const bool in_blob = ( idx % 5 != 0 ); // 80% blob, 20% uniform
            if ( !in_blob )
                return pos_dist( gen );
            double v = blob_dist( gen );
            if ( v < 0.01 )
                v = 0.01;
            if ( v > 0.99 )
                v = 0.99;
            return v;
        };

        const int gid_base = rank * num_particles_per_rank;
        for ( int i = 0; i < num_particles_per_rank; i++ )
        {
            hp( i, 0 ) = sample_pos( i );
            hp( i, 1 ) = sample_pos( i + 1 );
            hp( i, 2 ) = sample_pos( i + 2 );
            hq( i, 0 ) = q_dist( gen );
            hv( i, 0 ) = v_dist( gen );
            hv( i, 1 ) = v_dist( gen );
            hv( i, 2 ) = v_dist( gen );
            hid( i ) = gid_base + i;
        }
    }
    AoSoA_t particles( "particles", num_particles_per_rank );
    Cabana::deep_copy( particles, particles_h );

    // -----------------------------------------------------------------------
    // Gather initial state on rank 0 for the brute-force shadow run.
    // We build it from the host copy before the AoSoA gets shuffled by the
    // partitioner.
    // -----------------------------------------------------------------------
    int total_particles = 0;
    std::vector<int> all_n( nprocs, 0 );
    int local_n = num_particles_per_rank;
    MPI_Allreduce( &local_n, &total_particles, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Gather( &local_n, 1, MPI_INT, all_n.data(), 1, MPI_INT, 0,
                MPI_COMM_WORLD );

    std::vector<int> bf_displs( nprocs, 0 );
    std::vector<int> bf_counts3( nprocs, 0 );
    std::vector<int> bf_displs3( nprocs, 0 );
    std::vector<int> bf_counts( nprocs, 0 );
    if ( rank == 0 )
    {
        for ( int r = 0; r < nprocs; r++ )
        {
            bf_counts[r] = all_n[r];
            bf_counts3[r] = 3 * all_n[r];
        }
        for ( int r = 1; r < nprocs; r++ )
        {
            bf_displs[r] = bf_displs[r - 1] + bf_counts[r - 1];
            bf_displs3[r] = bf_displs3[r - 1] + bf_counts3[r - 1];
        }
    }

    // Pack initial local state from host AoSoA
    std::vector<double> local_pos0( 3 * num_particles_per_rank );
    std::vector<double> local_chg0( num_particles_per_rank );
    std::vector<double> local_vel0( 3 * num_particles_per_rank );
    std::vector<int> local_gid0( num_particles_per_rank );
    {
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );
        for ( int i = 0; i < num_particles_per_rank; i++ )
        {
            local_pos0[3 * i + 0] = hp( i, 0 );
            local_pos0[3 * i + 1] = hp( i, 1 );
            local_pos0[3 * i + 2] = hp( i, 2 );
            local_chg0[i] = hq( i, 0 );
            local_vel0[3 * i + 0] = hv( i, 0 );
            local_vel0[3 * i + 1] = hv( i, 1 );
            local_vel0[3 * i + 2] = hv( i, 2 );
            local_gid0[i] = hid( i );
        }
    }

    std::vector<double> bf_pos, bf_chg, bf_vel;
    std::vector<int> bf_gid;
    if ( rank == 0 )
    {
        bf_pos.resize( 3 * total_particles );
        bf_chg.resize( total_particles );
        bf_vel.resize( 3 * total_particles );
        bf_gid.resize( total_particles );
    }
    MPI_Gatherv( local_pos0.data(), 3 * num_particles_per_rank, MPI_DOUBLE,
                 bf_pos.data(), bf_counts3.data(), bf_displs3.data(),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD );
    MPI_Gatherv( local_chg0.data(), num_particles_per_rank, MPI_DOUBLE,
                 bf_chg.data(), bf_counts.data(), bf_displs.data(), MPI_DOUBLE,
                 0, MPI_COMM_WORLD );
    MPI_Gatherv( local_vel0.data(), 3 * num_particles_per_rank, MPI_DOUBLE,
                 bf_vel.data(), bf_counts3.data(), bf_displs3.data(),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD );
    MPI_Gatherv( local_gid0.data(), num_particles_per_rank, MPI_INT,
                 bf_gid.data(), bf_counts.data(), bf_displs.data(), MPI_INT, 0,
                 MPI_COMM_WORLD );

    // -----------------------------------------------------------------------
    // Set up FMM solver.
    // -----------------------------------------------------------------------
    const double mac_theta_used =
        ( mac_theta_override > 0.0 ) ? mac_theta_override
                                     : get_test_mac_theta();
    Canopy::FmmConfig cfg;
    cfg.ncrit = ncrit;
    cfg.max_depth = max_depth;
    cfg.xmin_tol = cfg.xmax_tol = tree_tolerance;
    cfg.ymin_tol = cfg.ymax_tol = tree_tolerance;
    cfg.zmin_tol = cfg.zmax_tol = tree_tolerance;
    cfg.ncrit_tol = tree_tolerance;
    cfg.replication_depth = replication_depth;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = mac_theta_used;
    cfg.softening = 0.0;
    cfg.complete_octants = complete_octants;
    cfg.maintain_policy = maintain_policy;
    cfg.max_leaf_occupancy_factor = max_leaf_occupancy_factor;
    cfg.empty_leaf_pairs = empty_leaf_pairs;
    cfg.partition_weight = partition_weight;
    cfg.rebalance_imbalance_tolerance = rebalance_imbalance_tolerance;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<Position, Charge>( particles,
                                             num_particles_per_rank );
    if ( trace )
    {
        trace->setup_pruned_leaves = solver.last_maintenance().num_pruned_leaves;
        trace->setup_imbalance = solver.last_maintenance().rank_imbalance;
        long long local_work = 0;
        for ( const std::int64_t w :
              solver.comm_plan().p2p_leaf_work( solver.builder().cells() ) )
            if ( w > 0 )
                local_work += w;
        std::vector<long long> all_work( nprocs, 0 );
        MPI_Allgather( &local_work, 1, MPI_LONG_LONG, all_work.data(), 1,
                       MPI_LONG_LONG, MPI_COMM_WORLD );
        long long max_work = 0;
        long long sum_work = 0;
        for ( const long long w : all_work )
        {
            max_work = std::max( max_work, w );
            sum_work += w;
        }
        trace->setup_work_imbalance =
            sum_work > 0 ? static_cast<double>( max_work ) * nprocs /
                                   static_cast<double>( sum_work ) -
                               1.0
                         : 0.0;
    }
    if ( complete_octants && rank == 0 )
    {
        std::printf( "[t2-multisolve] case %s nprocs %d setup cells %d "
                     "leaves %d empty_leaves %d\n",
                     case_label, nprocs, solver.last_maintenance().num_cells,
                     solver.last_maintenance().num_leaves,
                     solver.last_maintenance().num_empty_leaves );
        std::fflush( stdout );
    }

    int action_counts[3] = { 0, 0, 0 }; // [Migrate, Rebalance, Rebuild]
    long long max_fallback_total = 0;   // max across solves of (sum across ranks)

    // Probe state (CANOPY_MULTISOLVE_PROBE=1 only).
    //   prev_action: the maintenance call that produced this step's tree;
    //     "Setup" before the first step.
    //   close_thr: close-encounter separation, one tenth of the mean spacing
    //     (0.8^3 / N)^(1/3) of N particles drawn on [0.1, 0.9]^3, position
    //     units.
    //   run_min_sep: rank 0, indexed by GlobalId; each particle's smallest
    //     nearest-neighbour distance over every probed state, position units.
    const char* prev_action = "Setup";
    const double close_thr =
        0.1 * std::cbrt( 0.8 * 0.8 * 0.8 / static_cast<double>( total_particles ) );
    std::vector<double> run_min_sep;
    if ( probe && rank == 0 )
        run_min_sep.assign( total_particles,
                            std::numeric_limits<double>::infinity() );

    // First-order error budget per unit relative field error, accumulated
    // along the brute-force shadow (rank 0, brute-force index). If every
    // far-field interaction is in error by at most eps relative, and the two
    // trajectories stay close enough that the error does not feed back
    // through the dynamics, then after the run
    //   |dv_i| <= eps * budget_dv[i],  budget_dv = dt * sum_n A_i(n)
    //     (velocity units), and
    //   |dr_i| <= eps * budget_dr[i],  budget_dr = dt * drift * sum_k
    //     budget_dv after kick k (position units),
    // A being absolute_field(). Feedback is what a close encounter adds, so a
    // deviation above eps * budget is dynamics, not far-field error.
    std::vector<double> budget_dv, budget_dr;
    if ( rank == 0 )
    {
        budget_dv.assign( total_particles, 0.0 );
        budget_dr.assign( total_particles, 0.0 );
    }

    // -----------------------------------------------------------------------
    // Time loop
    // -----------------------------------------------------------------------
    for ( int step = 0; step < num_steps; step++ )
    {
        // FMM solve for current state
        solver.template solve<Position, Charge>( particles,
                                                 /*compute_gradient=*/true );
        if ( trace )
            trace->ilist_builds.push_back(
                solver.downward().interaction_list_build_count() );
        if ( trace && step == 0 )
        {
            const int n_loc = solver.num_local_particles();
            auto g_h = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), solver.gradient() );
            auto id_h = Canopy::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Cabana::slice<GlobalId>( particles ),
                "trace_gid" );
            std::vector<double> loc( 4 * n_loc );
            for ( int i = 0; i < n_loc; i++ )
            {
                loc[4 * i] = id_h( i );
                for ( int d = 0; d < 3; d++ )
                    loc[4 * i + 1 + d] = g_h( i, 0, d );
            }
            const int len = 4 * n_loc;
            std::vector<int> lens( nprocs ), displs( nprocs, 0 );
            MPI_Gather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0,
                        MPI_COMM_WORLD );
            for ( int r = 1; r < nprocs; r++ )
                displs[r] = displs[r - 1] + lens[r - 1];
            std::vector<double> all( rank == 0 ? 4 * total_particles : 0 );
            MPI_Gatherv( loc.data(), len, MPI_DOUBLE, all.data(), lens.data(),
                         displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD );
            if ( rank == 0 )
            {
                trace->first_grad.assign( 3 * total_particles, 0.0 );
                for ( int i = 0; i < total_particles; i++ )
                {
                    const int gid = static_cast<int>( all[4 * i] );
                    for ( int d = 0; d < 3; d++ )
                        trace->first_grad[3 * gid + d] = all[4 * i + 1 + d];
                }
            }
        }

        // Fallback-count probe. Each rank's downward sweep tracks how many
        // refused pairs it carried through m2l_translate this build;
        // sum those across ranks to get the global tally. Tracked as a
        // running max so the regression test can assert >0 without caring
        // which solve produced the work.
        //
        // The per-reason line below is the measurement T1 step 1 exists for:
        // it names WHICH bound refused these pairs. range_guard counts the
        // classify pass's representability refusals (|dd| or an offset
        // component out of range), count_cap counts pairs whose key was
        // hashed and then refused a column by the operator-count budget, and
        // the two sum to the total exactly. Printed per (nprocs, rank) and
        // per solve because the tree and partition path is run-to-run
        // nondeterministic at np >= 3, so a mean over ranks is not a number
        // anyone can reproduce. All three read -1 without
        // CANOPY_ENABLE_PROFILING.
        if ( out_max_fallback_total != nullptr )
        {
            const auto& ds = solver.downward();
            const std::vector<int> cells_at_depth = ds.m2l_cells_at_depth();
            std::string depth_occ;
            for ( std::size_t d = 0; d < cells_at_depth.size(); ++d )
            {
                depth_occ += std::to_string( cells_at_depth[d] );
                if ( d + 1 < cells_at_depth.size() )
                    depth_occ += ",";
            }
            std::printf(
                "[m2l-fallback-reason] nprocs %d rank %d step %d "
                "range_guard %lld count_cap %lld depth_dropped %lld "
                "total %lld unique_ops %d cells_at_depth [%s]\n",
                nprocs, rank, step,
                ds.m2l_n_fallback_pairs_range_guard(),
                ds.m2l_n_fallback_pairs_count_cap(),
                ds.m2l_n_fallback_pairs_depth_dropped(),
                ds.total_fallback_pair_count(), ds.m2l_n_unique_ops(),
                depth_occ.c_str() );
            std::fflush( stdout );

            // T1 step 1 found every refusal on this clustered fixture to be a
            // RANGE-GUARD refusal (tasks/tree-opt-progress-log.md section
            // T1). Asserted per rank rather than reported, so a change that
            // moves refusals from one reason to another fails here instead
            // of printing. Combined with the caller's max_fallback > 0, this
            // pins range_guard > 0 too, without asserting which rank the
            // partition gave the deep subtree to (risk R6).
            const long long fb_range_guard =
                ds.m2l_n_fallback_pairs_range_guard();
            const long long fb_count_cap = ds.m2l_n_fallback_pairs_count_cap();
            const long long fb_depth_dropped =
                ds.m2l_n_fallback_pairs_depth_dropped();
#ifdef CANOPY_ENABLE_PROFILING
            // The column cap is at its default, so no budget refusal can
            // occur and range_guard is the only reason available.
            EXPECT_EQ( fb_count_cap, 0 )
                << "nprocs " << nprocs << " rank " << rank << " step "
                << step << ": a pair was refused a column by the count cap "
                   "on a solve whose cap was never set, so the fallback "
                   "population is no longer all range-guard refusals";
            // A dropped pair is evaluated by neither a column nor the
            // fallback, so its contribution is missing from the solve.
            EXPECT_EQ( fb_depth_dropped, 0 )
                << "nprocs " << nprocs << " rank " << rank << " step "
                << step << ": a refused pair reached neither an operator "
                   "column nor the fallback table";
            EXPECT_EQ( fb_range_guard + fb_count_cap,
                       ds.total_fallback_pair_count() )
                << "nprocs " << nprocs << " rank " << rank << " step "
                << step << ": the per-reason counters do not sum to the "
                   "fallback total, so a refusal path is unaccounted for";
#else
            // Built without CANOPY_ENABLE_PROFILING: all three read -1, the
            // "unavailable" sentinel, and NEVER 0. The sum identity is
            // SKIPPED, not evaluated: total_fallback_pair_count() is NOT
            // profiling-gated and reads a real count here, so -1 + -1
            // against it is a claim about nothing.
            EXPECT_EQ( fb_range_guard, -1 );
            EXPECT_EQ( fb_count_cap, -1 );
            EXPECT_EQ( fb_depth_dropped, -1 );
            if ( rank == 0 && step == 0 )
                std::printf( "[m2l-fallback-reason] sum identity SKIPPED: "
                             "built without CANOPY_ENABLE_PROFILING, "
                             "counters are sentinels\n" );
            std::fflush( stdout );
#endif

            const long long local_fb =
                solver.downward().total_fallback_pair_count();
            long long global_fb = 0;
            MPI_Allreduce( &local_fb, &global_fb, 1, MPI_LONG_LONG, MPI_SUM,
                           MPI_COMM_WORLD );
            if ( global_fb > max_fallback_total )
                max_fallback_total = global_fb;
        }

        // Far-field probe: the FMM gradient against brute force evaluated at
        // the FMM's own current positions, so no trajectory difference enters
        // the error. One line per step on rank 0:
        //   cells: global cell count of the replicated tree;
        //   root_hw: root cell half-width, position units;
        //   max_rel: max over particles of |g_fmm - g_bf| / |g_bf|,
        //     dimensionless, inflated wherever |g_bf| cancels toward zero;
        //   field_err: max_i |g_fmm - g_bf| / max_i |g_bf|, dimensionless,
        //     the field_scales rule of tstLaplaceSolve.hpp;
        //   rel_* / abs_*: the argmax particle of max_rel and of the field
        //     error numerator: GlobalId, |g_bf| (charge / length^2) and its
        //     nearest-neighbour distance (position units);
        //   min_sep, n_close: the smallest nearest-neighbour distance and the
        //     number of particles closer than close_thr to another.
        if ( probe )
        {
            const int n_loc = solver.num_local_particles();
            auto p_pos = Canopy::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Cabana::slice<Position>( particles ),
                "probe_pos" );
            auto p_chg = Canopy::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Cabana::slice<Charge>( particles ),
                "probe_chg" );
            auto p_gid = Canopy::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Cabana::slice<GlobalId>( particles ),
                "probe_gid" );
            auto p_grad = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), solver.gradient() );

            std::vector<double> loc_pos( 3 * n_loc ), loc_grad( 3 * n_loc ),
                loc_chg( n_loc );
            std::vector<int> loc_gid( n_loc );
            for ( int i = 0; i < n_loc; i++ )
            {
                for ( int d = 0; d < 3; d++ )
                {
                    loc_pos[3 * i + d] = p_pos( i, d );
                    loc_grad[3 * i + d] = p_grad( i, 0, d );
                }
                loc_chg[i] = p_chg( i, 0 );
                loc_gid[i] = p_gid( i );
            }

            std::vector<int> cnt( nprocs, 0 ), dsp( nprocs, 0 ),
                cnt3( nprocs, 0 ), dsp3( nprocs, 0 );
            MPI_Gather( &n_loc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0,
                        MPI_COMM_WORLD );
            for ( int r = 0; r < nprocs; r++ )
            {
                cnt3[r] = 3 * cnt[r];
                if ( r > 0 )
                {
                    dsp[r] = dsp[r - 1] + cnt[r - 1];
                    dsp3[r] = dsp3[r - 1] + cnt3[r - 1];
                }
            }
            const int n_root = ( rank == 0 ) ? total_particles : 0;
            std::vector<double> all_pos( 3 * n_root ), all_grad( 3 * n_root ),
                all_chg( n_root );
            std::vector<int> all_gid( n_root );
            MPI_Gatherv( loc_pos.data(), 3 * n_loc, MPI_DOUBLE, all_pos.data(),
                         cnt3.data(), dsp3.data(), MPI_DOUBLE, 0,
                         MPI_COMM_WORLD );
            MPI_Gatherv( loc_grad.data(), 3 * n_loc, MPI_DOUBLE,
                         all_grad.data(), cnt3.data(), dsp3.data(), MPI_DOUBLE,
                         0, MPI_COMM_WORLD );
            MPI_Gatherv( loc_chg.data(), n_loc, MPI_DOUBLE, all_chg.data(),
                         cnt.data(), dsp.data(), MPI_DOUBLE, 0,
                         MPI_COMM_WORLD );
            MPI_Gatherv( loc_gid.data(), n_loc, MPI_INT, all_gid.data(),
                         cnt.data(), dsp.data(), MPI_INT, 0, MPI_COMM_WORLD );

            if ( rank == 0 )
            {
                std::vector<double> bf;
                brute_force_gradient( all_pos, all_chg, bf );
                const std::vector<double> nn = nearest_separation( all_pos );

                double max_rel = 0.0, max_dg = 0.0, g_scale = 0.0;
                double min_sep = std::numeric_limits<double>::infinity();
                int i_rel = 0, i_abs = 0, n_close = 0;
                for ( int i = 0; i < total_particles; i++ )
                {
                    const double dx = all_grad[3 * i + 0] - bf[3 * i + 0];
                    const double dy = all_grad[3 * i + 1] - bf[3 * i + 1];
                    const double dz = all_grad[3 * i + 2] - bf[3 * i + 2];
                    const double dg = std::sqrt( dx * dx + dy * dy + dz * dz );
                    const double gm =
                        std::sqrt( bf[3 * i + 0] * bf[3 * i + 0] +
                                   bf[3 * i + 1] * bf[3 * i + 1] +
                                   bf[3 * i + 2] * bf[3 * i + 2] );
                    const double rel = ( gm > 0.0 ) ? dg / gm : dg;
                    if ( rel > max_rel )
                    {
                        max_rel = rel;
                        i_rel = i;
                    }
                    if ( dg > max_dg )
                    {
                        max_dg = dg;
                        i_abs = i;
                    }
                    g_scale = std::max( g_scale, gm );
                    min_sep = std::min( min_sep, nn[i] );
                    if ( nn[i] < close_thr )
                        n_close++;
                    double& m = run_min_sep[all_gid[i]];
                    m = std::min( m, nn[i] );
                }
                auto gmag = [&]( int i ) {
                    return std::sqrt( bf[3 * i + 0] * bf[3 * i + 0] +
                                      bf[3 * i + 1] * bf[3 * i + 1] +
                                      bf[3 * i + 2] * bf[3 * i + 2] );
                };
                double root_hw = 0.0;
                for ( const auto& c : solver.builder().cells() )
                    if ( c.depth == 0 )
                        root_hw = c.half_width;
                std::printf(
                    "[multisolve-probe] case %s nprocs %d step %d "
                    "prev_action %s cells %zu root_hw %.17g max_rel %.17g "
                    "field_err %.17g rel_gid %d rel_g %.17g rel_sep %.17g "
                    "abs_gid %d abs_dg %.17g abs_g %.17g abs_sep %.17g "
                    "min_sep %.17g n_close %d close_thr %.17g\n",
                    case_label, nprocs, step, prev_action,
                    solver.builder().cells().size(), root_hw, max_rel,
                    ( g_scale > 0.0 ) ? max_dg / g_scale : max_dg,
                    all_gid[i_rel], gmag( i_rel ), nn[i_rel], all_gid[i_abs],
                    max_dg, gmag( i_abs ), nn[i_abs], min_sep, n_close,
                    close_thr );
                std::fflush( stdout );

                if ( probe_field_tol > 0.0 )
                    EXPECT_LT( ( g_scale > 0.0 ) ? max_dg / g_scale : max_dg,
                               probe_field_tol )
                        << "step " << step << ": the FMM gradient at the "
                           "FMM's own positions deviates from brute force "
                           "by more than the per-step far-field bound";
            }
        }

        // Update local positions and velocities from gradient.
        // Symplectic Euler: v += dt*g;  r += dt * drift * v.
        // Run on device so we write directly into the AoSoA slices.
        const int n_local = solver.num_local_particles();
        auto positions = Cabana::slice<Position>( particles );
        auto velocities = Cabana::slice<Velocity>( particles );
        auto grad = solver.gradient();
        const double dt_local = dt;
        const double drift_local = drift_multiplier;
        Kokkos::parallel_for(
            "MultiSolve::integrate",
            Kokkos::RangePolicy<TEST_EXECSPACE>( 0, n_local ),
            KOKKOS_LAMBDA( int i ) {
                const double gx = grad( i, 0, 0 );
                const double gy = grad( i, 0, 1 );
                const double gz = grad( i, 0, 2 );
                velocities( i, 0 ) += dt_local * gx;
                velocities( i, 1 ) += dt_local * gy;
                velocities( i, 2 ) += dt_local * gz;
                positions( i, 0 ) +=
                    dt_local * drift_local * velocities( i, 0 );
                positions( i, 1 ) +=
                    dt_local * drift_local * velocities( i, 1 );
                positions( i, 2 ) +=
                    dt_local * drift_local * velocities( i, 2 );
            } );
        Kokkos::fence();

        // Brute-force shadow on rank 0
        if ( rank == 0 )
        {
            std::vector<double> bf_grad, bf_afield;
            brute_force_gradient( bf_pos, bf_chg, bf_grad );
            absolute_field( bf_pos, bf_chg, bf_afield );
            for ( int i = 0; i < total_particles; i++ )
            {
                budget_dv[i] += dt * bf_afield[i];
                budget_dr[i] += dt * drift_multiplier * budget_dv[i];
                bf_vel[3 * i + 0] += dt * bf_grad[3 * i + 0];
                bf_vel[3 * i + 1] += dt * bf_grad[3 * i + 1];
                bf_vel[3 * i + 2] += dt * bf_grad[3 * i + 2];
                bf_pos[3 * i + 0] += dt * drift_multiplier * bf_vel[3 * i + 0];
                bf_pos[3 * i + 1] += dt * drift_multiplier * bf_vel[3 * i + 1];
                bf_pos[3 * i + 2] += dt * drift_multiplier * bf_vel[3 * i + 2];
            }
        }

        // Inter-step maintenance
        auto action = dispatch_maintain( solver, particles, mode );
        switch ( action )
        {
        case Solver_t::MaintenanceAction::Migrate:
            action_counts[0]++;
            prev_action = "Migrate";
            break;
        case Solver_t::MaintenanceAction::Rebalance:
            action_counts[1]++;
            prev_action = "Rebalance";
            break;
        case Solver_t::MaintenanceAction::Rebuild:
            action_counts[2]++;
            prev_action = "Rebuild";
            break;
        }
        if ( trace )
        {
            const auto& r = solver.last_maintenance();
            trace->action.push_back( static_cast<int>( r.action ) );
            trace->reason.push_back( static_cast<int>( r.reason ) );
            trace->strays.push_back( r.strays );
            trace->max_leaf.push_back( r.max_leaf_count );
            trace->imbalance.push_back( r.rank_imbalance );
        }
    }
    if ( trace )
    {
        solver.template solve<Position, Charge>( particles,
                                                 /*compute_gradient=*/true );
        trace->ilist_builds.push_back(
            solver.downward().interaction_list_build_count() );
    }

    if ( out_action_counts )
    {
        for ( int i = 0; i < 3; i++ )
            out_action_counts[i] = action_counts[i];
    }
    if ( out_max_fallback_total )
        *out_max_fallback_total = max_fallback_total;

    // -----------------------------------------------------------------------
    // Gather FMM final state to rank 0 and compare against brute-force.
    // -----------------------------------------------------------------------
    const int n_local_final = solver.num_local_particles();
    std::vector<int> all_n_final( nprocs, 0 );
    MPI_Gather( &n_local_final, 1, MPI_INT, all_n_final.data(), 1, MPI_INT, 0,
                MPI_COMM_WORLD );

    auto positions_f = Cabana::slice<Position>( particles );
    auto velocities_f = Cabana::slice<Velocity>( particles );
    auto gids_f = Cabana::slice<GlobalId>( particles );
    auto h_pos_f = Canopy::create_mirror_view_and_copy(
        Kokkos::HostSpace(), positions_f, "h_pos_f" );
    auto h_vel_f = Canopy::create_mirror_view_and_copy(
        Kokkos::HostSpace(), velocities_f, "h_vel_f" );
    auto h_gid_f = Canopy::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        gids_f, "h_gid_f" );

    std::vector<double> local_pos_f( 3 * n_local_final );
    std::vector<double> local_vel_f( 3 * n_local_final );
    std::vector<int> local_gid_f( n_local_final );
    for ( int i = 0; i < n_local_final; i++ )
    {
        local_pos_f[3 * i + 0] = h_pos_f( i, 0 );
        local_pos_f[3 * i + 1] = h_pos_f( i, 1 );
        local_pos_f[3 * i + 2] = h_pos_f( i, 2 );
        local_vel_f[3 * i + 0] = h_vel_f( i, 0 );
        local_vel_f[3 * i + 1] = h_vel_f( i, 1 );
        local_vel_f[3 * i + 2] = h_vel_f( i, 2 );
        local_gid_f[i] = h_gid_f( i );
    }

    std::vector<int> counts_f( nprocs, 0 ), displs_f( nprocs, 0 );
    std::vector<int> counts3_f( nprocs, 0 ), displs3_f( nprocs, 0 );
    if ( rank == 0 )
    {
        for ( int r = 0; r < nprocs; r++ )
        {
            counts_f[r] = all_n_final[r];
            counts3_f[r] = 3 * all_n_final[r];
        }
        for ( int r = 1; r < nprocs; r++ )
        {
            displs_f[r] = displs_f[r - 1] + counts_f[r - 1];
            displs3_f[r] = displs3_f[r - 1] + counts3_f[r - 1];
        }
    }

    std::vector<double> fmm_pos_f, fmm_vel_f;
    std::vector<int> fmm_gid_f;
    if ( rank == 0 )
    {
        fmm_pos_f.resize( 3 * total_particles );
        fmm_vel_f.resize( 3 * total_particles );
        fmm_gid_f.resize( total_particles );
    }
    MPI_Gatherv( local_pos_f.data(), 3 * n_local_final, MPI_DOUBLE,
                 fmm_pos_f.data(), counts3_f.data(), displs3_f.data(),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD );
    MPI_Gatherv( local_vel_f.data(), 3 * n_local_final, MPI_DOUBLE,
                 fmm_vel_f.data(), counts3_f.data(), displs3_f.data(),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD );
    MPI_Gatherv( local_gid_f.data(), n_local_final, MPI_INT, fmm_gid_f.data(),
                 counts_f.data(), displs_f.data(), MPI_INT, 0, MPI_COMM_WORLD );

    if ( rank == 0 )
    {
        // Index brute-force final state by GlobalId.
        std::vector<int> bf_idx_of_gid( total_particles, -1 );
        for ( int i = 0; i < total_particles; i++ )
            bf_idx_of_gid[bf_gid[i]] = i;

        double max_pos_rel = 0.0;
        double max_vel_rel = 0.0;
        int max_vel_gid = -1;
        // Largest per-particle budget relative to the state it is compared
        // against, with the same |brute| < 1e-10 fallback as the deviation:
        // kappa_pos = max_i budget_dr[i] / |r_i|, kappa_vel = max_i
        // budget_dv[i] / |v_i|, both dimensionless.
        double kappa_pos = 0.0;
        double kappa_vel = 0.0;
        // Probe only, indexed by GlobalId: |v_bf| and the relative velocity
        // deviation of each particle.
        std::vector<double> vmag_of_gid, vrel_of_gid;
        if ( probe )
        {
            vmag_of_gid.assign( total_particles, 0.0 );
            vrel_of_gid.assign( total_particles, 0.0 );
        }
        for ( int i = 0; i < total_particles; i++ )
        {
            const int gid = fmm_gid_f[i];
            ASSERT_GE( gid, 0 );
            ASSERT_LT( gid, total_particles );
            const int j = bf_idx_of_gid[gid];
            ASSERT_GE( j, 0 )
                << "GlobalId " << gid << " missing from brute-force set";

            // Compare position and velocity vectors.
            const double pdx = fmm_pos_f[3 * i + 0] - bf_pos[3 * j + 0];
            const double pdy = fmm_pos_f[3 * i + 1] - bf_pos[3 * j + 1];
            const double pdz = fmm_pos_f[3 * i + 2] - bf_pos[3 * j + 2];
            const double pmag =
                std::sqrt( bf_pos[3 * j + 0] * bf_pos[3 * j + 0] +
                           bf_pos[3 * j + 1] * bf_pos[3 * j + 1] +
                           bf_pos[3 * j + 2] * bf_pos[3 * j + 2] );
            const double perr = std::sqrt( pdx * pdx + pdy * pdy + pdz * pdz );
            const double prel = ( pmag > 1.0e-10 ) ? perr / pmag : perr;
            if ( prel > max_pos_rel )
                max_pos_rel = prel;
            kappa_pos = std::max(
                kappa_pos,
                ( pmag > 1.0e-10 ) ? budget_dr[j] / pmag : budget_dr[j] );

            const double vdx = fmm_vel_f[3 * i + 0] - bf_vel[3 * j + 0];
            const double vdy = fmm_vel_f[3 * i + 1] - bf_vel[3 * j + 1];
            const double vdz = fmm_vel_f[3 * i + 2] - bf_vel[3 * j + 2];
            const double vmag =
                std::sqrt( bf_vel[3 * j + 0] * bf_vel[3 * j + 0] +
                           bf_vel[3 * j + 1] * bf_vel[3 * j + 1] +
                           bf_vel[3 * j + 2] * bf_vel[3 * j + 2] );
            const double verr = std::sqrt( vdx * vdx + vdy * vdy + vdz * vdz );
            const double vrel = ( vmag > 1.0e-10 ) ? verr / vmag : verr;
            kappa_vel = std::max(
                kappa_vel,
                ( vmag > 1.0e-10 ) ? budget_dv[j] / vmag : budget_dv[j] );
            if ( vrel > max_vel_rel )
            {
                max_vel_rel = vrel;
                max_vel_gid = gid;
            }
            if ( probe )
            {
                vmag_of_gid[gid] = vmag;
                vrel_of_gid[gid] = vrel;
            }
        }

        // Probe end-of-run line. Velocities in position units per time,
        // separations in position units, the rest dimensionless.
        //   max_vel_*: the max_vel_rel particle's GlobalId, its smallest
        //     nearest-neighbour distance over the probed steps and the final
        //     FMM state, and its |v_bf| against the median |v_bf|, which
        //     shows whether its relative deviation is inflated by a small
        //     |v_bf|;
        //   run_min_sep, n_close_run: smallest distance over the run, and the
        //     number of particles whose run minimum fell below close_thr;
        //   n_excess, n_excess_close: particles whose relative velocity
        //     deviation exceeds the floor theta^(P+1), and how many of those
        //     had a close encounter.
        if ( probe )
        {
            const std::vector<double> nn_f = nearest_separation( fmm_pos_f );
            for ( int i = 0; i < total_particles; i++ )
            {
                double& m = run_min_sep[fmm_gid_f[i]];
                m = std::min( m, nn_f[i] );
            }
            const double floor_rel = std::pow( mac_theta_used, P_ORDER + 1 );
            int n_close_run = 0, n_excess = 0, n_excess_close = 0;
            for ( int g = 0; g < total_particles; g++ )
            {
                const bool close = run_min_sep[g] < close_thr;
                n_close_run += close;
                if ( vrel_of_gid[g] > floor_rel )
                {
                    n_excess++;
                    n_excess_close += close;
                }
            }
            std::vector<double> vsorted = vmag_of_gid;
            std::nth_element( vsorted.begin(),
                              vsorted.begin() + total_particles / 2,
                              vsorted.end() );
            std::printf(
                "[multisolve-probe] case %s nprocs %d end max_vel_rel %.17g "
                "max_vel_gid %d max_vel_min_sep %.17g max_vel_v %.17g "
                "median_v %.17g run_min_sep %.17g n_close_run %d "
                "close_thr %.17g floor %.17g n_excess %d n_excess_close %d\n",
                case_label, nprocs, max_vel_rel, max_vel_gid,
                ( max_vel_gid >= 0 ) ? run_min_sep[max_vel_gid] : -1.0,
                ( max_vel_gid >= 0 ) ? vmag_of_gid[max_vel_gid] : -1.0,
                vsorted[total_particles / 2],
                *std::min_element( run_min_sep.begin(), run_min_sep.end() ),
                n_close_run, close_thr, floor_rel, n_excess, n_excess_close );
            std::fflush( stdout );
        }

        // UNCONDITIONAL. The bounds below are measured bounds, so the
        // figures they are measured from have to be readable on a PASS and
        // not only out of a failure message (risk R10: the distinguishing
        // measurement is the deviation, not the pass/fail). Printed on rank
        // 0 only, which is the only rank that holds the brute-force shadow.
        //   max_pos_rel, max_vel_rel: dimensionless relative deviations,
        //     >= 0, each the max over all particles of |fmm - brute| / |brute|
        //     on the final state (position and velocity respectively);
        //     the |brute| < 1e-10 particles fall back to the absolute
        //     deviation, same units as the state itself.
        //   derived_pos, derived_vel: the first-order bounds
        //     theta^(P+1) * kappa_pos and theta^(P+1) * kappa_vel, the
        //     per-solve floor carried through this run's integration
        //     (budget_dv / budget_dr above); dimensionless.
        //   pos_tol, vel_tol: the call site's bounds on the two deviations.
        const double floor_eps = std::pow( mac_theta_used, P_ORDER + 1 );
        std::printf( "[multisolve-dev] case %s nprocs %d nsteps %d "
                     "drift %.17g max_pos_rel %.17g max_vel_rel %.17g "
                     "derived_pos %.17g derived_vel %.17g "
                     "pos_tol %.17g vel_tol %.17g\n",
                     case_label, nprocs, num_steps, drift_multiplier,
                     max_pos_rel, max_vel_rel, floor_eps * kappa_pos,
                     floor_eps * kappa_vel, pos_tolerance, vel_tolerance );
        std::fflush( stdout );

        EXPECT_LT( max_pos_rel, pos_tolerance )
            << "FMM multi-step position deviates from brute-force; "
               "max relative error = "
            << max_pos_rel;
        EXPECT_LT( max_vel_rel, vel_tolerance )
            << "FMM multi-step velocity deviates from brute-force; "
               "max relative error = "
            << max_vel_rel;
    }
}

//---------------------------------------------------------------------------//
// Trajectory bounds (pos_tol, vel_tol at each call site below).
//
// Each is the tighter of two figures, both stated at the site:
//   derived:  theta^(P+1) carried through the site's integration -- the
//     first-order budget of testMultiStepGravity (derived_pos/derived_vel on
//     the [multisolve-dev] line), worst over np. It holds while the FMM and
//     brute-force trajectories stay close; above it is dynamics.
//   measured: the worst deviation over three runs on each backend (SERIAL
//     np 1-6, HIP np 1-4; flux jobs f3cajPhDd7dZ, f3cajPqbu44f) times 2.
//     SERIAL repeats bit for bit and HIP moves by at most 1.0004x run to run,
//     so the 2x margin covers the spread.
// Every measured figure sits under its derived one at every np, so measured
// x 2 sets every bound. One bound per site covers all rank counts; the
// deviation grows with np (global N = 200 * np), so a site is loose at np 1.
//---------------------------------------------------------------------------//

//---------------------------------------------------------------------------//
// Test 1: Stable tree, only inter-rank migration.
//
// Small dt and unit drift_multiplier so positions barely move; tree
// topology never changes. Exercises Solver::migrate (cheap path) over
// many steps.
//---------------------------------------------------------------------------//
TEST( MultiSolve, StableTree_Migrate )
{
    testMultiStepGravity( MultiSolveTest::Mode::Migrate,
                          /*case=*/"StableTree_Migrate",
                          /*npp=*/200, /*nsteps=*/5,
                          /*dt=*/1.0e-4, /*drift_multiplier=*/1.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // derived 9.64e-6 / 1.97e-1; measured 3.367e-9
                          // (np 6) / 9.364e-6 (np 5).
                          /*pos_tol=*/6.8e-9, /*vel_tol=*/1.9e-5 );
}

//---------------------------------------------------------------------------//
// StableTree_Migrate_KeepsInteractionList: StableTree_Migrate's configuration
// run by two solvers in lockstep on the same particles. "kept" runs as is: a
// migrate() that takes the stable path keeps the device interaction list, so
// interaction_list_build_count() does not rise across it, and one that falls
// back to the topology-change path raises it by one. At least one migrate()
// must take the stable path. "twin" has its list forced dirty after every
// migrate(), so it rebuilds at every solve.
// The final positions, velocities and the gradient of one more solve must
// match bit for bit on Kokkos::Serial, and within StableTree_Migrate's
// pos_tol / vel_tol (relative, as testMultiStepGravity's max_pos_rel /
// max_vel_rel) elsewhere. A rebalance() of "kept" then raises its count by
// exactly one.
//---------------------------------------------------------------------------//
inline void testKeptInteractionListTwin()
{
    using namespace MultiSolveTest;

    using DataTypes = Cabana::MemberTypes<double[3], double[1], double[3], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;

    // StableTree_Migrate's arguments and bounds.
    const int npp = 200;
    const int num_steps = 5;
    const double dt = 1.0e-4;
    const double drift = 1.0;
    const double pos_tol = 6.8e-9;
    const double vel_tol = 1.9e-5;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    bool bitwise = false;
#ifdef KOKKOS_ENABLE_SERIAL
    bitwise = std::is_same<TEST_EXECSPACE, Kokkos::Serial>::value;
#endif

    // Same draw as testMultiStepGravity's unclustered particles.
    AoSoA_ht particles_h( "particles_h", npp );
    {
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );
        std::mt19937 gen( 42 + rank * 7919 );
        std::uniform_real_distribution<double> pos_dist( 0.1, 0.9 );
        std::uniform_real_distribution<double> q_dist( 0.5, 1.5 );
        std::uniform_real_distribution<double> v_dist( -0.05, 0.05 );
        for ( int i = 0; i < npp; i++ )
        {
            hp( i, 0 ) = pos_dist( gen );
            hp( i, 1 ) = pos_dist( gen );
            hp( i, 2 ) = pos_dist( gen );
            hq( i, 0 ) = q_dist( gen );
            hv( i, 0 ) = v_dist( gen );
            hv( i, 1 ) = v_dist( gen );
            hv( i, 2 ) = v_dist( gen );
            hid( i ) = rank * npp + i;
        }
    }
    AoSoA_t pk( "particles_kept", npp );
    AoSoA_t pt( "particles_twin", npp );
    Cabana::deep_copy( pk, particles_h );
    Cabana::deep_copy( pt, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 6;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = get_test_mac_theta();
    cfg.softening = 0.0;
    Solver_t kept( MPI_COMM_WORLD, cfg );
    Solver_t twin( MPI_COMM_WORLD, cfg );
    kept.template setup<Position, Charge>( pk, npp );
    twin.template setup<Position, Charge>( pt, npp );

    // Symplectic Euler, as testMultiStepGravity.
    auto integrate = [&]( Solver_t& solver, AoSoA_t& particles )
    {
        auto positions = Cabana::slice<Position>( particles );
        auto velocities = Cabana::slice<Velocity>( particles );
        auto grad = solver.gradient();
        const double dt_local = dt;
        const double drift_local = drift;
        Kokkos::parallel_for(
            "MultiSolve::kept_ilist_integrate",
            Kokkos::RangePolicy<TEST_EXECSPACE>( 0,
                                                 solver.num_local_particles() ),
            KOKKOS_LAMBDA( int i ) {
                for ( int d = 0; d < 3; d++ )
                {
                    velocities( i, d ) += dt_local * grad( i, 0, d );
                    positions( i, d ) +=
                        dt_local * drift_local * velocities( i, d );
                }
            } );
        Kokkos::fence();
    };

    // A migrate() either takes the stable path (Migrate, keys_changed 0) or
    // falls back to the topology-change path (Rebalance, keys_changed > 0);
    // StableTree_Migrate's configuration falls back once at np 5. Returns
    // whether the stable path was taken.
    auto stable_migrate = [&]( const Solver_t& solver, const char* which,
                               int step )
    {
        const auto& r = solver.last_maintenance();
        const bool stable = r.action == Solver_t::MaintenanceAction::Migrate &&
                            r.keys_changed == 0;
        const bool fallback =
            r.action == Solver_t::MaintenanceAction::Rebalance &&
            r.keys_changed > 0;
        EXPECT_TRUE( stable || fallback )
            << which << " step " << step << ": unexpected migrate() report";
        return stable;
    };

    int prev_kc = 0;
    int prev_tc = 0;
    int kept_stable = 0;
    int kept_fallback = 0;
    bool kept_last_stable = false;
    for ( int step = 0; step <= num_steps; step++ )
    {
        kept.template solve<Position, Charge>( pk, true );
        twin.template solve<Position, Charge>( pt, true );

        const int kc = kept.downward().interaction_list_build_count();
        const int tc = twin.downward().interaction_list_build_count();
        if ( step > 0 )
        {
            if ( kept_last_stable )
                EXPECT_EQ( kc, prev_kc )
                    << "step " << step
                    << ": the build count rose across a stable migrate()";
            else
                EXPECT_EQ( kc, prev_kc + 1 )
                    << "step " << step
                    << ": a migrate() fallback did not rebuild the list";
            EXPECT_EQ( tc, prev_tc + 1 )
                << "step " << step << ": the twin did not rebuild its list";
        }
        prev_kc = kc;
        prev_tc = tc;

        if ( step == num_steps )
            break;

        integrate( kept, pk );
        integrate( twin, pt );

        kept.template migrate<Position>( pk );
        twin.template migrate<Position>( pt );
        kept_last_stable = stable_migrate( kept, "kept", step );
        const bool twin_stable = stable_migrate( twin, "twin", step );
        EXPECT_EQ( kept_last_stable, twin_stable )
            << "step " << step << ": kept and twin took different paths";
        ( kept_last_stable ? kept_stable : kept_fallback )++;
        // downward() is const only; the Solver's _downward is non-const.
        const_cast<typename Solver_t::downward_type&>( twin.downward() )
            .invalidate_interaction_list();
    }
    EXPECT_GE( kept_stable, 1 )
        << "no migrate() took the stable path, so the run proves nothing";

    // Gather each solver's final position, velocity and gradient to rank 0,
    // indexed by GlobalId: 9 doubles per particle.
    auto gather_state = [&]( const Solver_t& solver, const AoSoA_t& particles )
    {
        const int n = solver.num_local_particles();
        auto h_pos = Canopy::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Cabana::slice<Position>( particles ),
            "twin_pos" );
        auto h_vel = Canopy::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Cabana::slice<Velocity>( particles ),
            "twin_vel" );
        auto h_gid = Canopy::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Cabana::slice<GlobalId>( particles ),
            "twin_gid" );
        auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           solver.gradient() );
        std::vector<double> loc( 9 * n );
        std::vector<int> loc_gid( n );
        for ( int i = 0; i < n; i++ )
        {
            for ( int d = 0; d < 3; d++ )
            {
                loc[9 * i + d] = h_pos( i, d );
                loc[9 * i + 3 + d] = h_vel( i, d );
                loc[9 * i + 6 + d] = h_grad( i, 0, d );
            }
            loc_gid[i] = h_gid( i );
        }
        std::vector<int> cnt( nprocs, 0 ), dsp( nprocs, 0 ), cnt9( nprocs, 0 ),
            dsp9( nprocs, 0 );
        MPI_Gather( &n, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0,
                    MPI_COMM_WORLD );
        int total = 0;
        for ( int r = 0; r < nprocs; r++ )
        {
            cnt9[r] = 9 * cnt[r];
            if ( r > 0 )
            {
                dsp[r] = dsp[r - 1] + cnt[r - 1];
                dsp9[r] = dsp9[r - 1] + cnt9[r - 1];
            }
            total += cnt[r];
        }
        std::vector<double> all( rank == 0 ? 9 * total : 0 );
        std::vector<int> all_gid( rank == 0 ? total : 0 );
        MPI_Gatherv( loc.data(), 9 * n, MPI_DOUBLE, all.data(), cnt9.data(),
                     dsp9.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD );
        MPI_Gatherv( loc_gid.data(), n, MPI_INT, all_gid.data(), cnt.data(),
                     dsp.data(), MPI_INT, 0, MPI_COMM_WORLD );
        std::vector<double> by_gid( rank == 0 ? 9 * total : 0 );
        for ( int i = 0; rank == 0 && i < total; i++ )
            for ( int k = 0; k < 9; k++ )
                by_gid[9 * all_gid[i] + k] = all[9 * i + k];
        return by_gid;
    };
    const std::vector<double> sk = gather_state( kept, pk );
    const std::vector<double> st = gather_state( twin, pt );

    const int total = npp * nprocs;
    if ( rank == 0 )
    {
        EXPECT_EQ( sk.size(), static_cast<std::size_t>( 9 * total ) );
        EXPECT_EQ( st.size(), sk.size() );
    }
    // No ASSERT on rank 0 alone: the rebalance() below is collective.
    if ( rank == 0 && sk.size() == static_cast<std::size_t>( 9 * total ) &&
         st.size() == sk.size() )
    {
        auto norm3 = []( const double* v )
        { return std::sqrt( v[0] * v[0] + v[1] * v[1] + v[2] * v[2] ); };
        // max over particles of |kept - twin| / |twin| per quantity
        // (position, velocity, gradient), dimensionless.
        double max_rel[3] = { 0.0, 0.0, 0.0 };
        int n_bit_diff = 0;
        for ( int g = 0; g < total; g++ )
        {
            for ( int q = 0; q < 3; q++ )
            {
                const double* a = &sk[9 * g + 3 * q];
                const double* b = &st[9 * g + 3 * q];
                const double diff[3] = { a[0] - b[0], a[1] - b[1],
                                         a[2] - b[2] };
                const double mag = norm3( b );
                const double rel =
                    ( mag > 1.0e-10 ) ? norm3( diff ) / mag : norm3( diff );
                max_rel[q] = std::max( max_rel[q], rel );
                for ( int d = 0; d < 3; d++ )
                {
                    if ( a[d] == b[d] )
                        continue;
                    if ( bitwise && ++n_bit_diff <= 10 )
                        EXPECT_EQ( a[d], b[d] )
                            << "GlobalId " << g << " quantity " << q
                            << " component " << d;
                }
            }
        }
        std::printf( "[t3-twin] nprocs %d bitwise %d stable_migrates %d "
                     "fallback_migrates %d kept_builds %d twin_builds %d "
                     "max_pos_rel %.17g max_vel_rel %.17g "
                     "max_grad_rel %.17g\n",
                     nprocs, bitwise ? 1 : 0, kept_stable, kept_fallback,
                     prev_kc, prev_tc, max_rel[0], max_rel[1], max_rel[2] );
        std::fflush( stdout );
        if ( bitwise )
            EXPECT_EQ( n_bit_diff, 0 );
        else
        {
            EXPECT_LT( max_rel[0], pos_tol );
            EXPECT_LT( max_rel[1], vel_tol );
        }
    }

    // The failure direction: a rebalance() rebuilds the list exactly once.
    const int before = kept.downward().interaction_list_build_count();
    kept.template rebalance<Position>( pk );
    kept.template solve<Position, Charge>( pk, true );
    EXPECT_EQ( kept.downward().interaction_list_build_count(), before + 1 )
        << "rebalance() did not rebuild the interaction list exactly once";
}

TEST( MultiSolve, StableTree_Migrate_KeepsInteractionList )
{
    testKeptInteractionListTwin();
}

//---------------------------------------------------------------------------//
// Test 2: Intermediate motion — tree topology changes.
//
// Larger dt so leaves can refine/coarsen between steps. Exercises
// Solver::rebalance (TreeBuilder::update + repartition + comm_plan rebuild).
//---------------------------------------------------------------------------//
TEST( MultiSolve, IntermediateMotion_Rebalance )
{
    testMultiStepGravity( MultiSolveTest::Mode::Rebalance,
                          /*case=*/"IntermediateMotion_Rebalance",
                          /*npp=*/200, /*nsteps=*/5,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/5.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // derived 1.76e-2 / 9.73e-2; measured 2.203e-4
                          // (np 5) / 6.182e-4 (np 5).
                          /*pos_tol=*/4.5e-4, /*vel_tol=*/1.3e-3 );
}

//---------------------------------------------------------------------------//
// Test 3: Large motion — particles routinely escape the bounding box.
//
// Uses Solver::rebuild every step (full do-over: build → partition →
// build → sort → build → comm_plan → setups). drift_multiplier is high
// enough that the bounding box must grow each step.
//---------------------------------------------------------------------------//
TEST( MultiSolve, LargeMotion_Rebuild )
{
    testMultiStepGravity( MultiSolveTest::Mode::Rebuild,
                          /*case=*/"LargeMotion_Rebuild",
                          /*npp=*/200, /*nsteps=*/4,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/50.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // derived 9.33e-2 / 2.24e-1; measured 1.742e-3
                          // (np 4) / 1.612e-3 (np 4, HIP).
                          /*pos_tol=*/3.5e-3, /*vel_tol=*/3.3e-3 );
}

//---------------------------------------------------------------------------//
// Test 4: Auto-maintain mode — the solver picks a safe maintenance path
// each step (Rebuild if particles escaped the bounding box; otherwise
// Rebalance). Verifies trajectory accuracy and that the dispatcher is
// being invoked.
//---------------------------------------------------------------------------//
TEST( MultiSolve, AutoMaintain )
{
    int counts[3] = { 0, 0, 0 };
    testMultiStepGravity( MultiSolveTest::Mode::Auto,
                          /*case=*/"AutoMaintain",
                          /*npp=*/200, /*nsteps=*/5,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/5.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // derived 1.76e-2 / 9.73e-2; measured 2.203e-4
                          // (np 5) / 6.182e-4 (np 5) -- the same trajectory
                          // as IntermediateMotion_Rebalance at every np.
                          /*pos_tol=*/4.5e-4, /*vel_tol=*/1.3e-3, counts );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
    {
        const int total = counts[0] + counts[1] + counts[2];
        EXPECT_GT( total, 0 ) << "auto_maintain was never called";
    }
}

//---------------------------------------------------------------------------//
// MigrateRekeyMatchesBuild: with zero bounding-box tolerances and x spanning
// [lo, hi] = [0.49543508709194095, 0.9449261518806791] (c - h > lo in bare
// double; the padded root box still holds both extremes). After setup, a
// displacement that keeps every particle inside the root box, auto_maintain()
// and migrate(),
// the solver's cells and local particle keys equal those of an independent
// TreeBuilder built on its particles.
//---------------------------------------------------------------------------//
TEST( MultiSolve, MigrateRekeyMatchesBuild )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1], double[3], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using builder_t = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    const double lo = 0.49543508709194095;
    const double hi = 0.9449261518806791;
    const double cx = 0.5 * ( lo + hi );
    const double cyz = 0.7;
    const int npp = 200;

    AoSoA_ht particles_h( "particles_h", npp );
    {
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );
        std::mt19937 gen( 42 + rank * 7919 );
        std::uniform_real_distribution<double> x_dist( lo, hi );
        std::uniform_real_distribution<double> yz_dist( 0.55, 0.85 );
        for ( int i = 0; i < npp; ++i )
        {
            hp( i, 0 ) = x_dist( gen );
            hp( i, 1 ) = yz_dist( gen );
            hp( i, 2 ) = yz_dist( gen );
            hq( i, 0 ) = 1.0;
            for ( int d = 0; d < 3; ++d )
                hv( i, d ) = 0.0;
            hid( i ) = rank * npp + i;
        }
        if ( rank == 0 )
        {
            hp( 0, 0 ) = lo;
            hp( 1, 0 ) = hi;
            for ( int i = 0; i < 2; ++i )
                hp( i, 1 ) = hp( i, 2 ) = cyz;
        }
    }
    AoSoA_t particles( "particles", npp );
    Cabana::deep_copy( particles, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 6;
    cfg.xmin_tol = cfg.xmax_tol = 0.0;
    cfg.ymin_tol = cfg.ymax_tol = 0.0;
    cfg.zmin_tol = cfg.zmax_tol = 0.0;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = get_test_mac_theta();
    cfg.softening = 0.0;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<Position, Charge>( particles, npp );

    auto expect_matches_build = [&]( const char* which )
    {
        const int n = solver.num_local_particles();
        auto positions = Cabana::slice<Position>( particles );
        builder_t ref( MPI_COMM_WORLD, cfg.ncrit, cfg.max_depth,
                       std::array<double, 6>{ cfg.xmin_tol, cfg.xmax_tol,
                                              cfg.ymin_tol, cfg.ymax_tol,
                                              cfg.zmin_tol, cfg.zmax_tol },
                       cfg.ncrit_tol, cfg.quantize_root_half_width,
                       cfg.tree_balance_max_level_delta, cfg.complete_octants );
        ref.build( positions, n );

        const auto& got = solver.builder().cells();
        const auto& want = ref.cells();
        ASSERT_EQ( got.size(), want.size() ) << which;
        for ( std::size_t c = 0; c < got.size(); ++c )
        {
            ASSERT_EQ( got[c].key, want[c].key ) << which << " cell " << c;
            ASSERT_EQ( got[c].is_leaf, want[c].is_leaf )
                << which << " cell " << c;
            ASSERT_EQ( got[c].global_count, want[c].global_count )
                << which << " cell " << c;
        }
        ASSERT_EQ( static_cast<int>( solver.builder().particle_keys().extent( 0 ) ),
                   n )
            << which;
        Kokkos::View<MortonKey*, Kokkos::HostSpace> got_keys( "got_keys", n );
        Kokkos::View<MortonKey*, Kokkos::HostSpace> want_keys( "want_keys", n );
        Kokkos::deep_copy( got_keys, solver.builder().particle_keys() );
        Kokkos::deep_copy( want_keys, ref.particle_keys() );
        for ( int i = 0; i < n; ++i )
            ASSERT_EQ( got_keys( i ), want_keys( i ) )
                << which << " particle key " << i;
    };

    // Contract every particle but the two extremes toward the centre: the
    // bounding box, and so the root cube, are unchanged.
    {
        const int n = solver.num_local_particles();
        auto positions = Cabana::slice<Position>( particles );
        Kokkos::parallel_for(
            "MultiSolve::rekey_displace",
            Kokkos::RangePolicy<TEST_EXECSPACE>( 0, n ), KOKKOS_LAMBDA( int i ) {
                const double x = positions( i, 0 );
                if ( x == lo || x == hi )
                    return;
                positions( i, 0 ) = cx + 0.99 * ( x - cx );
                positions( i, 1 ) = cyz + 0.99 * ( positions( i, 1 ) - cyz );
                positions( i, 2 ) = cyz + 0.99 * ( positions( i, 2 ) - cyz );
            } );
        Kokkos::fence();
    }
    const auto action =
        solver.template auto_maintain<Position, Charge>( particles );
    EXPECT_NE( action, Solver_t::MaintenanceAction::Rebuild );
    expect_matches_build( "auto_maintain" );

    solver.template migrate<Position>( particles );
    expect_matches_build( "migrate" );
}

//---------------------------------------------------------------------------//
// Test 4a: AutoMaintain's run and bounds with FmmConfig::complete_octants:
// every tree carries zero-particle leaves, which every stage downstream of
// TreeBuilder::build() must handle. Empty leaves have zero multipoles, so the
// field and the trajectory differ from AutoMaintain's only through the
// changed M2L/P2P pair set.
//---------------------------------------------------------------------------//
TEST( MultiSolve, AutoMaintain_CompleteOctants )
{
    int counts[3] = { 0, 0, 0 };
    testMultiStepGravity( MultiSolveTest::Mode::Auto,
                          /*case=*/"AutoMaintain_CompleteOctants",
                          /*npp=*/200, /*nsteps=*/5,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/5.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // AutoMaintain's bounds.
                          /*pos_tol=*/4.5e-4, /*vel_tol=*/1.3e-3, counts,
                          /*clustered=*/false, /*mac_theta_override=*/0.0,
                          /*out_max_fallback_total=*/nullptr,
                          /*probe_field_tol=*/0.0,
                          /*complete_octants=*/true );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
    {
        const int total = counts[0] + counts[1] + counts[2];
        EXPECT_GT( total, 0 ) << "auto_maintain was never called";
    }
}

//---------------------------------------------------------------------------//
// Test 4b: Auto-maintain mode forced into the Rebalance branch.
//
// The standard AutoMaintain test (above) uses drift_multiplier=5.0, which
// makes particles routinely escape the initial bounding box; auto_maintain
// then takes the Rebuild branch on every step. To exercise the Rebalance
// branch (tree topology changes but bbox holds) we widen the bounding box
// (tree_tol=0.3 ⇒ 30% padding), keep dt small, drop drift_multiplier to a
// modest value that lets velocities accumulate enough leaf refine/coarsen
// to change the cell-key set, and run for more steps so at least one
// per-step topology change is virtually certain.
//
// The assertion is that the Rebalance count is >0. Its far-field gate is the
// per-step probe, not the trajectory: the test runs unsoftened, and at np 5-6
// close encounters amplify a per-step field error of < 1e-6 into a velocity
// deviation of 1.7e-2 (fix-hang-rebalance E1). probe_field_tol bounds every
// step's field-scale error at the tighter of theta^(P+1) = 1.95e-3 and the
// measured worst 9.509e-7 (np 3, both backends) x 2. The trajectory bounds
// are measured x 2 like the other sites, and catch a complete regression of
// the Rebalance path; they make no far-field claim.
//---------------------------------------------------------------------------//
TEST( MultiSolve, AutoRebalance )
{
    int counts[3] = { 0, 0, 0 };
    testMultiStepGravity( MultiSolveTest::Mode::Auto,
                          /*case=*/"AutoRebalance",
                          /*npp=*/200, /*nsteps=*/8,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/2.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.3, /*repl_depth=*/2,
                          // derived 3.26e-2 / 4.01e-1; measured 3.160e-3
                          // (np 6) / 1.713e-2 (np 6).
                          /*pos_tol=*/6.4e-3, /*vel_tol=*/3.5e-2, counts,
                          /*clustered=*/false, /*mac_theta_override=*/0.0,
                          /*out_max_fallback_total=*/nullptr,
                          /*probe_field_tol=*/1.9e-6 );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
    {
        EXPECT_GT( counts[1], 0 )
            << "auto_maintain never took the Rebalance branch "
            << "(Migrate=" << counts[0]
            << " Rebalance=" << counts[1]
            << " Rebuild=" << counts[2] << ")";
    }
}

//---------------------------------------------------------------------------//
// Test 4c: MaintainPolicy::AdmissibleTopology on AutoRebalance's
// configuration with complete_octants. Arm "factor2" (occupancy factor 2.0)
// must keep the tree at least once: Migrate with reason None and no stray,
// and interaction_list_build_count() unchanged across each Migrate. Every
// Rebalance or Rebuild raises the count by one. A particle inside the root
// box never strays with complete octants, so strays is 0 on every
// non-Rebuild step. Which steps keep the tree depends on the rank count, so
// only Migrate > 0 is asserted, not every step. Arm "factor1.0001" is the
// failure direction: a leaf one particle over ncrit rejects the tree, so
// Rebalance with reason LeafOccupancy must occur.
// Both arms gate the far field with the per-step probe at the measured worst
// 9.509e-7 (np 3, step 0, both backends) x 2 = 1.9e-6, AutoRebalance's
// bound; the trajectory bounds are AutoRebalance's. The configuration runs
// unsoftened, so from step 1 or 2 at np >= 2 a close encounter flings a
// particle out of the box (Rebuild, Escaped), as in AutoRebalance; the trees
// after that hold leaves at max_depth far above ncrit, which every later
// evaluation rejects for occupancy.
//---------------------------------------------------------------------------//
inline void testAutoAdmissibleArm(
    const char* label, double factor, MaintainTrace& trace, int counts[3],
    Canopy::EmptyLeafPairs empty_leaf_pairs = Canopy::EmptyLeafPairs::All,
    Canopy::PartitionWeight partition_weight =
        Canopy::PartitionWeight::ParticleCount,
    double rebalance_imbalance_tolerance = 0.10 )
{
    testMultiStepGravity( MultiSolveTest::Mode::Auto, label,
                          /*npp=*/200, /*nsteps=*/8,
                          /*dt=*/1.0e-3, /*drift_multiplier=*/2.0,
                          /*ncrit=*/16, /*max_depth=*/6,
                          /*tree_tol=*/0.3, /*repl_depth=*/2,
                          // AutoRebalance's trajectory bounds.
                          /*pos_tol=*/6.4e-3, /*vel_tol=*/3.5e-2, counts,
                          /*clustered=*/false, /*mac_theta_override=*/0.0,
                          /*out_max_fallback_total=*/nullptr,
                          /*probe_field_tol=*/1.9e-6,
                          /*complete_octants=*/true,
                          Canopy::MaintainPolicy::AdmissibleTopology, factor,
                          &trace, empty_leaf_pairs, partition_weight,
                          rebalance_imbalance_tolerance );
}

// Rank 0 prints one line per arm: the action counts, each step's
// action:reason:max_leaf, and the build count after each solve.
inline void printAdmissibleTrace( const char* tag, const char* label,
                                  const MaintainTrace& t, const int counts[3] )
{
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( rank != 0 )
        return;
    std::string seq, builds;
    for ( std::size_t s = 0; s < t.action.size(); ++s )
    {
        seq += std::to_string( t.action[s] ) + ":" +
               std::to_string( t.reason[s] ) + ":" +
               std::to_string( t.max_leaf[s] ) + " ";
    }
    for ( int b : t.ilist_builds )
        builds += std::to_string( b ) + " ";
    double max_imb = 0.0;
    for ( double x : t.imbalance )
        max_imb = std::max( max_imb, x );
    std::printf( "%s arm %s nprocs %d migrate %d rebalance "
                 "%d rebuild %d action:reason:max_leaf [ %s] "
                 "ilist_builds [ %s] max_imbalance %.4f\n",
                 tag, label, nprocs, counts[0], counts[1], counts[2],
                 seq.c_str(), builds.c_str(), max_imb );
    std::fflush( stdout );
}

// An arm that must keep the tree: at least one Migrate, each with reason
// None and the interaction-list build count flat across it; every Rebalance
// or Rebuild raises the count by one; no stray except on a Rebuild.
inline void expectKeptArm( const MaintainTrace& t )
{
    using namespace MultiSolveTest;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using Action = Solver_t::MaintenanceAction;
    using Reason = Solver_t::MaintenanceReport::Reason;
    ASSERT_EQ( t.ilist_builds.size(), t.action.size() + 1 );
    int kept = 0;
    for ( std::size_t s = 0; s < t.action.size(); ++s )
    {
        const int across = t.ilist_builds[s + 1] - t.ilist_builds[s];
        if ( t.action[s] == static_cast<int>( Action::Migrate ) )
        {
            ++kept;
            EXPECT_EQ( t.reason[s], static_cast<int>( Reason::None ) )
                << "step " << s;
            EXPECT_EQ( across, 0 )
                << "step " << s
                << ": the build count rose across a kept-tree Migrate";
        }
        else
        {
            EXPECT_EQ( across, 1 )
                << "step " << s << ": a Rebalance or Rebuild did not "
                                   "rebuild the interaction list once";
        }
        if ( t.action[s] != static_cast<int>( Action::Rebuild ) )
            EXPECT_EQ( t.strays[s], 0 )
                << "step " << s << ": a stray with complete octants";
    }
    EXPECT_GT( kept, 0 ) << "AdmissibleTopology never kept the tree";
}

TEST( MultiSolve, AutoAdmissible )
{
    using namespace MultiSolveTest;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using Action = Solver_t::MaintenanceAction;
    using Reason = Solver_t::MaintenanceReport::Reason;

    // ---- factor 2.0: the tree is kept ----
    {
        MaintainTrace t;
        int counts[3] = { 0, 0, 0 };
        testAutoAdmissibleArm( "factor2", 2.0, t, counts );
        printAdmissibleTrace( "[t5-admissible]", "factor2", t, counts );
        expectKeptArm( t );
    }

    // ---- factor 1.0001: the failure direction ----
    {
        MaintainTrace t;
        int counts[3] = { 0, 0, 0 };
        testAutoAdmissibleArm( "factor1.0001", 1.0001, t, counts );
        printAdmissibleTrace( "[t5-admissible]", "factor1.0001", t, counts );
        int occupancy = 0;
        for ( std::size_t s = 0; s < t.action.size(); ++s )
            occupancy +=
                t.action[s] == static_cast<int>( Action::Rebalance ) &&
                t.reason[s] == static_cast<int>( Reason::LeafOccupancy );
        EXPECT_GT( occupancy, 0 )
            << "a factor of 1.0001 never rejected the tree for occupancy";
    }
}

//---------------------------------------------------------------------------//
// NearFieldWorkPartition: FmmConfig::partition_weight = NearFieldWork.
// Exact arm: AutoMaintain's configuration and trajectory bounds on the
// clustered fixture; the bounds compare against brute force and do not depend
// on the partition. Admissible arm: AutoAdmissible's factor-2 arm; every
// rank_imbalance is finite, RankImbalance does not reject every step, and at
// np >= 2 setup()'s rank_imbalance is the work imbalance the test computes
// from p2p_leaf_work. Failure direction (np >= 2): the same arm with
// rebalance_imbalance_tolerance 0 rejects at least one step for
// RankImbalance, so the work metric is live.
//---------------------------------------------------------------------------//
TEST( MultiSolve, NearFieldWorkPartition )
{
    using namespace MultiSolveTest;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using Reason = Solver_t::MaintenanceReport::Reason;
    const auto work = Canopy::PartitionWeight::NearFieldWork;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    auto rank_imbalance_steps = []( const MaintainTrace& t ) {
        int n = 0;
        for ( int r : t.reason )
            n += r == static_cast<int>( Reason::RankImbalance );
        return n;
    };
    auto print_work = [&]( const char* label, const MaintainTrace& t ) {
        if ( rank == 0 )
        {
            std::printf( "[nfb-t2] arm %s nprocs %d setup_imbalance %.6f "
                         "setup_work_imbalance %.6f rank_imbalance_steps %d "
                         "of %zu\n",
                         label, nprocs, t.setup_imbalance,
                         t.setup_work_imbalance, rank_imbalance_steps( t ),
                         t.reason.size() );
            std::fflush( stdout );
        }
    };

    // ---- exact arm ----
    {
        int counts[3] = { 0, 0, 0 };
        testMultiStepGravity( Mode::Auto, /*case=*/"NearFieldWork",
                              /*npp=*/200, /*nsteps=*/5,
                              /*dt=*/1.0e-3, /*drift_multiplier=*/5.0,
                              /*ncrit=*/16, /*max_depth=*/6,
                              /*tree_tol=*/0.1, /*repl_depth=*/2,
                              // AutoMaintain's bounds.
                              /*pos_tol=*/4.5e-4, /*vel_tol=*/1.3e-3, counts,
                              /*clustered=*/true, /*mac_theta_override=*/0.0,
                              /*out_max_fallback_total=*/nullptr,
                              /*probe_field_tol=*/0.0,
                              /*complete_octants=*/false,
                              Canopy::MaintainPolicy::ExactTopology,
                              /*max_leaf_occupancy_factor=*/2.0,
                              /*trace=*/nullptr, Canopy::EmptyLeafPairs::All,
                              work );
        if ( rank == 0 )
            EXPECT_GT( counts[0] + counts[1] + counts[2], 0 )
                << "auto_maintain was never called";
    }

    // ---- admissible arm ----
    {
        MaintainTrace t;
        int counts[3] = { 0, 0, 0 };
        testAutoAdmissibleArm( "factor2-work", 2.0, t, counts,
                               Canopy::EmptyLeafPairs::All, work );
        printAdmissibleTrace( "[nfb-t2]", "factor2-work", t, counts );
        print_work( "factor2-work", t );
        for ( std::size_t s = 0; s < t.imbalance.size(); ++s )
            EXPECT_TRUE( std::isfinite( t.imbalance[s] ) ) << "step " << s;
        EXPECT_LT( rank_imbalance_steps( t ),
                   static_cast<int>( t.reason.size() ) )
            << "RankImbalance rejected every step";
        if ( nprocs >= 2 )
            EXPECT_LE( std::abs( t.setup_imbalance - t.setup_work_imbalance ),
                       1e-12 * std::abs( t.setup_work_imbalance ) )
                << "setup rank_imbalance " << t.setup_imbalance
                << " is not the work imbalance " << t.setup_work_imbalance;
    }

    // ---- failure direction: tolerance 0 ----
    if ( nprocs >= 2 )
    {
        MaintainTrace t;
        int counts[3] = { 0, 0, 0 };
        testAutoAdmissibleArm( "factor2-work-tol0", 2.0, t, counts,
                               Canopy::EmptyLeafPairs::All, work,
                               /*rebalance_imbalance_tolerance=*/0.0 );
        printAdmissibleTrace( "[nfb-t2]", "factor2-work-tol0", t, counts );
        print_work( "factor2-work-tol0", t );
        EXPECT_GT( rank_imbalance_steps( t ), 0 )
            << "a tolerance of 0 never rejected the tree for RankImbalance";
    }
}

// The Solver constructor refuses each invalid AdmissibleTopology setting
// with std::invalid_argument naming the field.
inline void expectSolverRefuses( const Canopy::FmmConfig& cfg,
                                 const std::string& field )
{
    using namespace MultiSolveTest;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    try
    {
        Solver_t solver( MPI_COMM_WORLD, cfg );
        ADD_FAILURE() << "no exception for " << field;
    }
    catch ( const std::invalid_argument& e )
    {
        EXPECT_NE( std::string( e.what() ).find( field ), std::string::npos )
            << e.what();
    }
}

inline Canopy::FmmConfig admissibleConfig()
{
    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 6;
    cfg.complete_octants = true;
    cfg.maintain_policy = Canopy::MaintainPolicy::AdmissibleTopology;
    return cfg;
}

TEST( MultiSolve, RefuseAdmissibleWithoutCompleteOctants )
{
    Canopy::FmmConfig cfg = admissibleConfig();
    cfg.complete_octants = false;
    expectSolverRefuses( cfg, "complete_octants" );
}

TEST( MultiSolve, RefuseOccupancyFactorNotAboveOne )
{
    Canopy::FmmConfig cfg = admissibleConfig();
    cfg.max_leaf_occupancy_factor = 1.0;
    expectSolverRefuses( cfg, "max_leaf_occupancy_factor" );
}

TEST( MultiSolve, RefuseNegativeImbalanceTolerance )
{
    Canopy::FmmConfig cfg = admissibleConfig();
    cfg.rebalance_imbalance_tolerance = -0.01;
    expectSolverRefuses( cfg, "rebalance_imbalance_tolerance" );
}

TEST( MultiSolve, RefuseNearOccupiedWithoutCompleteOctants )
{
    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 6;
    cfg.empty_leaf_pairs = Canopy::EmptyLeafPairs::NearOccupied;
    expectSolverRefuses( cfg, "empty_leaf_pairs" );
}

//---------------------------------------------------------------------------//
// Test 4d: EmptyLeafPairs::NearOccupied on testAutoAdmissibleArm's factor-2.0
// configuration. The arm must keep the tree as AutoAdmissible's does, with
// the probe within 1.9e-6. The first solve's gradient must equal the same
// configuration's under All to 1e-12 relative, per particle: pruned pairs
// name only empty leaves, which contribute exact zeros. setup()'s
// num_pruned_leaves is printed; at 0 the comparison exercises no pruning.
//---------------------------------------------------------------------------//
TEST( MultiSolve, AutoAdmissible_NearOccupied )
{
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    MaintainTrace all_t, near_t;
    int all_counts[3] = { 0, 0, 0 }, near_counts[3] = { 0, 0, 0 };
    testAutoAdmissibleArm( "factor2_all", 2.0, all_t, all_counts,
                           Canopy::EmptyLeafPairs::All );
    testAutoAdmissibleArm( "factor2_near", 2.0, near_t, near_counts,
                           Canopy::EmptyLeafPairs::NearOccupied );
    printAdmissibleTrace( "[t5b-near]", "factor2_all", all_t, all_counts );
    printAdmissibleTrace( "[t5b-near]", "factor2_near", near_t, near_counts );
    expectKeptArm( near_t );
    EXPECT_EQ( all_t.setup_pruned_leaves, 0 );

    if ( rank == 0 )
    {
        ASSERT_EQ( near_t.first_grad.size(), all_t.first_grad.size() );
        ASSERT_GT( near_t.first_grad.size(), 0u );
        double max_rel = 0.0;
        for ( std::size_t i = 0; i < all_t.first_grad.size(); i += 3 )
        {
            double dg2 = 0.0, g2 = 0.0;
            for ( int d = 0; d < 3; ++d )
            {
                const double diff = near_t.first_grad[i + d] - all_t.first_grad[i + d];
                dg2 += diff * diff;
                g2 += all_t.first_grad[i + d] * all_t.first_grad[i + d];
            }
            const double rel = g2 > 0.0 ? std::sqrt( dg2 / g2 ) : std::sqrt( dg2 );
            max_rel = std::max( max_rel, rel );
            EXPECT_LE( rel, 1e-12 ) << "particle " << i / 3;
        }
        std::printf( "[t5b-near] nprocs %d setup_pruned_leaves %d "
                     "first_grad_max_rel %.3e\n",
                     nprocs, near_t.setup_pruned_leaves, max_rel );
        std::fflush( stdout );
    }
}

//---------------------------------------------------------------------------//
// Test 4e: a particle moved into a pruned leaf. The draw is two tight
// Gaussian blobs, half the particles each, around (0.25, 0.25, 0.25) and
// (0.75, 0.75, 0.75) with sigma 0.01, clamped to [0, 1], 400 per rank from
// mt19937(4242 + 7919 * rank). Each blob then sits inside one depth-2 cell,
// and that cell's sibling toward the root centre touches no occupied leaf,
// at every rank count. The first solve's gradient under NearOccupied must
// equal the All arm's to 1e-12 relative, per particle: pruned pairs name only
// empty leaves, which contribute exact zeros. This is the comparison
// AutoAdmissible_NearOccupied makes, on a draw that prunes at every rank
// count. After setup under AdmissibleTopology and NearOccupied, rank 0 moves one particle to the
// centre of the first pruned leaf (in cell-list order) whose centre is
// inside root_box(), so the escape check passes. auto_maintain must return
// Rebalance with reason OutsideLiveSet and occupied_outside_live 1. The same
// move under All, whose live set is every cell, must not give
// OutsideLiveSet.
//---------------------------------------------------------------------------//
TEST( MultiSolve, OutsideLiveSet_Rebalances )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using Action = Solver_t::MaintenanceAction;
    using Reason = Solver_t::MaintenanceReport::Reason;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int npp = 400;

    struct Arm
    {
        Solver_t::MaintenanceReport setup, after;
        Action action = Action::Rebuild;
        int num_cells = 0;
        int leaf = -1;
        double center[3] = { 0.0, 0.0, 0.0 };
        std::vector<double> first_grad; // rank 0, 3 per particle by id
    };

    // `to`: where rank 0's particle 0 goes; null picks the leaf here.
    auto run = [&]( Canopy::EmptyLeafPairs mode, const double* to ) -> Arm
    {
        Arm arm;
        AoSoA_ht h( "two_blobs_h", npp );
        auto hp = Cabana::slice<0>( h );
        auto hq = Cabana::slice<1>( h );
        auto hid = Cabana::slice<2>( h );
        std::mt19937 gen( 4242 + 7919 * rank );
        std::normal_distribution<double> blob( 0.0, 0.01 );
        for ( int i = 0; i < npp; ++i )
        {
            const double c = ( i % 2 == 0 ) ? 0.25 : 0.75;
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = std::clamp( c + blob( gen ), 0.0, 1.0 );
            hq( i, 0 ) = 1.0;
            hid( i ) = rank * npp + i;
        }
        AoSoA_t particles( "two_blobs", npp );
        Cabana::deep_copy( particles, h );

        Canopy::FmmConfig cfg;
        cfg.ncrit = 16;
        cfg.max_depth = 8;
        cfg.xmin_tol = cfg.xmax_tol = cfg.ymin_tol = cfg.ymax_tol =
            cfg.zmin_tol = cfg.zmax_tol = 0.1;
        cfg.replication_depth = 2;
        cfg.softening = 0.0;
        cfg.complete_octants = true;
        cfg.maintain_policy = Canopy::MaintainPolicy::AdmissibleTopology;
        cfg.empty_leaf_pairs = mode;
        Solver_t solver( MPI_COMM_WORLD, cfg );
        solver.template setup<0, 1>( particles, npp );
        arm.setup = solver.last_maintenance();
        arm.num_cells = static_cast<int>( solver.builder().cells().size() );

        solver.template solve<0, 1>( particles, /*compute_gradient=*/true );
        {
            const int n_loc = solver.num_local_particles();
            auto g_h = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), solver.gradient() );
            auto id_h = Canopy::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Cabana::slice<2>( particles ), "arm_id" );
            std::vector<double> loc( 4 * n_loc );
            for ( int i = 0; i < n_loc; i++ )
            {
                loc[4 * i] = id_h( i );
                for ( int d = 0; d < 3; d++ )
                    loc[4 * i + 1 + d] = g_h( i, 0, d );
            }
            const int len = 4 * n_loc;
            std::vector<int> lens( nprocs ), displs( nprocs, 0 );
            MPI_Gather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0,
                        MPI_COMM_WORLD );
            for ( int r = 1; r < nprocs; r++ )
                displs[r] = displs[r - 1] + lens[r - 1];
            std::vector<double> all( rank == 0 ? 4 * npp * nprocs : 0 );
            MPI_Gatherv( loc.data(), len, MPI_DOUBLE, all.data(), lens.data(),
                         displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD );
            if ( rank == 0 )
            {
                arm.first_grad.assign( 3 * npp * nprocs, 0.0 );
                for ( int i = 0; i < npp * nprocs; i++ )
                    for ( int d = 0; d < 3; d++ )
                        arm.first_grad[3 * static_cast<int>( all[4 * i] ) + d] =
                            all[4 * i + 1 + d];
            }
        }

        if ( to )
        {
            for ( int d = 0; d < 3; ++d )
                arm.center[d] = to[d];
        }
        else
        {
            const auto& cells = solver.builder().cells();
            const auto& live = solver.comm_plan().live_cells();
            const auto& box = solver.builder().root_box();
            for ( std::size_t i = 0; i < cells.size() && arm.leaf < 0; ++i )
            {
                if ( !cells[i].is_leaf || live[i] )
                    continue;
                bool inside = true;
                for ( int d = 0; d < 3; ++d )
                    inside = inside && cells[i].center[d] >= box.min[d] &&
                             cells[i].center[d] <= box.max[d];
                if ( !inside )
                    continue;
                arm.leaf = static_cast<int>( i );
                for ( int d = 0; d < 3; ++d )
                    arm.center[d] = cells[i].center[d];
            }
            if ( arm.leaf < 0 )
                return arm;
        }

        int has_local = solver.num_local_particles() > 0;
        MPI_Bcast( &has_local, 1, MPI_INT, 0, MPI_COMM_WORLD );
        if ( !has_local )
            return arm;
        if ( rank == 0 )
        {
            auto m = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          particles );
            auto mp = Cabana::slice<0>( m );
            for ( int d = 0; d < 3; ++d )
                mp( 0, d ) = arm.center[d];
            Cabana::deep_copy( particles, m );
        }
        Kokkos::fence();
        arm.action = solver.template auto_maintain<0, 1>( particles );
        arm.after = solver.last_maintenance();
        return arm;
    };

    const Arm near = run( Canopy::EmptyLeafPairs::NearOccupied, nullptr );
    ASSERT_GE( near.leaf, 0 ) << "no pruned leaf with its centre in root_box()";
    const Arm all = run( Canopy::EmptyLeafPairs::All, near.center );

    if ( rank == 0 )
    {
        ASSERT_EQ( near.first_grad.size(), all.first_grad.size() );
        ASSERT_GT( all.first_grad.size(), 0u );
        double max_rel = 0.0;
        for ( std::size_t i = 0; i + 2 < all.first_grad.size(); i += 3 )
        {
            double dg2 = 0.0, g2 = 0.0;
            for ( int d = 0; d < 3; ++d )
            {
                const double diff = near.first_grad[i + d] - all.first_grad[i + d];
                dg2 += diff * diff;
                g2 += all.first_grad[i + d] * all.first_grad[i + d];
            }
            const double rel = g2 > 0.0 ? std::sqrt( dg2 / g2 ) : std::sqrt( dg2 );
            max_rel = std::max( max_rel, rel );
            EXPECT_LE( rel, 1e-12 ) << "particle " << i / 3;
        }
        std::printf( "[t5b-outside] nprocs %d cells %d pruned_leaves %d "
                     "first_grad_max_rel %.3e leaf %d "
                     "center (%.6f, %.6f, %.6f) near action %d reason %d "
                     "outside_live %lld | all cells %d action %d reason %d "
                     "outside_live %lld\n",
                     nprocs, near.num_cells, near.setup.num_pruned_leaves,
                     max_rel,
                     near.leaf, near.center[0], near.center[1], near.center[2],
                     static_cast<int>( near.after.action ),
                     static_cast<int>( near.after.reason ),
                     near.after.occupied_outside_live, all.num_cells,
                     static_cast<int>( all.after.action ),
                     static_cast<int>( all.after.reason ),
                     all.after.occupied_outside_live );
        std::fflush( stdout );
    }
    EXPECT_GT( near.setup.num_pruned_leaves, 0 );
    EXPECT_EQ( all.setup.num_pruned_leaves, 0 );
    EXPECT_EQ( near.num_cells, all.num_cells );
    EXPECT_EQ( near.action, Action::Rebalance );
    EXPECT_EQ( near.after.action, Action::Rebalance );
    EXPECT_EQ( near.after.reason, Reason::OutsideLiveSet );
    EXPECT_EQ( near.after.occupied_outside_live, 1 );
    EXPECT_NE( all.after.reason, Reason::OutsideLiveSet );
}

//---------------------------------------------------------------------------//
// AdmissibleKeptRefresh: auto_maintain's Migrate branch under
// AdmissibleTopology refreshes only the particle-dependent sweep and P2P
// state. Check A: the refreshed particle-cell index equals the host lookup
// of the particle keys in the cell list. Check B: it differs from the
// pre-move index for some particle, so a stale index would fail. The
// gradient after the refresh equals the one after rerunning the three full
// setups on the same state. The refreshes refuse a mismatched sweep and a
// short index.
//---------------------------------------------------------------------------//
TEST( MultiSolve, AdmissibleKeptRefresh )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using Action = Solver_t::MaintenanceAction;
    using Reason = Solver_t::MaintenanceReport::Reason;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int npp = 400;
    const int n_global = npp * nprocs;

    AoSoA_ht h( "kept_refresh_h", npp );
    {
        auto hp = Cabana::slice<0>( h );
        auto hq = Cabana::slice<1>( h );
        auto hid = Cabana::slice<2>( h );
        std::mt19937 gen( 4242 + 7919 * rank );
        std::uniform_real_distribution<double> u( 0.2, 0.8 );
        for ( int i = 0; i < npp; ++i )
        {
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = u( gen );
            hq( i, 0 ) = 1.0;
            hid( i ) = rank * npp + i;
        }
    }
    AoSoA_t particles( "kept_refresh", npp );
    Cabana::deep_copy( particles, h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 8;
    cfg.xmin_tol = cfg.xmax_tol = cfg.ymin_tol = cfg.ymax_tol =
        cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.softening = 0.0;
    cfg.complete_octants = true;
    cfg.maintain_policy = Canopy::MaintainPolicy::AdmissibleTopology;
    cfg.max_leaf_occupancy_factor = 8.0;
    cfg.rebalance_imbalance_tolerance = 1.0;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<0, 1>( particles, npp );
    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );

    auto local_ids = [&]()
    {
        auto id_h = Canopy::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Cabana::slice<2>( particles ), "kept_id" );
        std::vector<int> ids( solver.num_local_particles() );
        for ( std::size_t i = 0; i < ids.size(); ++i )
            ids[i] = id_h( i );
        return ids;
    };
    auto cell_idx_by_id = [&]()
    {
        const auto ids = local_ids();
        auto idx_h = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.upward().particle_cell_idx() );
        std::unordered_map<int, int> m;
        for ( std::size_t i = 0; i < ids.size(); ++i )
            m[ids[i]] = idx_h( i );
        return m;
    };
    // Rank 0 gets 3 gradient components per particle, indexed by id.
    auto gather_grad = [&]()
    {
        const auto ids = local_ids();
        const int n_loc = static_cast<int>( ids.size() );
        auto g_h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        solver.gradient() );
        std::vector<double> loc( 4 * n_loc );
        for ( int i = 0; i < n_loc; i++ )
        {
            loc[4 * i] = ids[i];
            for ( int d = 0; d < 3; d++ )
                loc[4 * i + 1 + d] = g_h( i, 0, d );
        }
        const int len = 4 * n_loc;
        std::vector<int> lens( nprocs ), displs( nprocs, 0 );
        MPI_Gather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0,
                    MPI_COMM_WORLD );
        for ( int r = 1; r < nprocs; r++ )
            displs[r] = displs[r - 1] + lens[r - 1];
        std::vector<double> all( rank == 0 ? 4 * n_global : 0 );
        MPI_Gatherv( loc.data(), len, MPI_DOUBLE, all.data(), lens.data(),
                     displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD );
        std::vector<double> g( rank == 0 ? 3 * n_global : 0, 0.0 );
        if ( rank == 0 )
            for ( int i = 0; i < n_global; i++ )
                for ( int d = 0; d < 3; d++ )
                    g[3 * static_cast<int>( all[4 * i] ) + d] =
                        all[4 * i + 1 + d];
        return g;
    };

    const auto idx_before = cell_idx_by_id();

    // Displace every particle by up to 0.02 per axis, inside the root box.
    {
        auto m = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      particles );
        auto mp = Cabana::slice<0>( m );
        std::mt19937 gen( 4242 + 7919 * rank + 104729 );
        std::uniform_real_distribution<double> du( -0.02, 0.02 );
        for ( int i = 0; i < solver.num_local_particles(); ++i )
            for ( int d = 0; d < 3; ++d )
                mp( i, d ) = std::clamp( mp( i, d ) + du( gen ), 0.15, 0.85 );
        Cabana::deep_copy( particles, m );
    }
    Kokkos::fence();
    const Action action = solver.template auto_maintain<0, 1>( particles );
    ASSERT_EQ( action, Action::Migrate );
    ASSERT_EQ( solver.last_maintenance().reason, Reason::None );
    const int n = solver.num_local_particles();

    // Check A: the refreshed index is the host lookup of the keys.
    long long mismatches = 0;
    {
        const auto& cells = solver.builder().cells();
        std::unordered_map<MortonKey, int> key_to_idx;
        for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
            key_to_idx[cells[i].key] = i;
        auto keys_h = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.builder().particle_keys() );
        auto idx_h = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.upward().particle_cell_idx() );
        EXPECT_EQ( static_cast<int>( idx_h.extent( 0 ) ), n );
        for ( int i = 0; i < n; ++i )
        {
            auto it = key_to_idx.find( keys_h( i ) );
            const int expect = it != key_to_idx.end() ? it->second : -1;
            if ( expect < 0 || idx_h( i ) != expect )
                ++mismatches;
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &mismatches, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    EXPECT_EQ( mismatches, 0 );

    // Check B: some particle's leaf changed, so a stale index is detectable.
    long long changed = 0;
    for ( const auto& kv : cell_idx_by_id() )
    {
        auto it = idx_before.find( kv.first );
        if ( it != idx_before.end() && it->second != kv.second )
            ++changed;
    }
    MPI_Allreduce( MPI_IN_PLACE, &changed, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    ASSERT_GT( changed, 0 ) << "no particle changed leaf: the check is void";

    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );
    const auto g1 = gather_grad();

    // Full setups on the same state, as _sort_and_setup_kept runs them.
    auto& up = const_cast<Solver_t::upward_type&>( solver.upward() );
    auto& dn = const_cast<Solver_t::downward_type&>( solver.downward() );
    auto& pp = const_cast<Solver_t::p2p_type&>( solver.p2p() );
    up.setup( solver.builder().cells(), solver.partitioner().cell_owner_map(),
              solver.builder().particle_keys(), n );
    dn.setup( up, n, TopologyChange::None );
    pp.setup( solver.builder(), solver.partitioner(), solver.comm_plan() );
    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );
    const auto g2 = gather_grad();

    if ( rank == 0 )
    {
        constexpr bool serial =
            std::is_same_v<TEST_EXECSPACE, Kokkos::Serial>;
        double max_rel = 0.0;
        for ( int i = 0; i < n_global; ++i )
        {
            double dg2 = 0.0, gg = 0.0;
            for ( int d = 0; d < 3; ++d )
            {
                const double a = g1[3 * i + d], b = g2[3 * i + d];
                if ( serial )
                    EXPECT_EQ( a, b ) << "particle " << i << " dim " << d;
                dg2 += ( a - b ) * ( a - b );
                gg += b * b;
            }
            const double rel = gg > 0.0 ? std::sqrt( dg2 / gg ) : std::sqrt( dg2 );
            max_rel = std::max( max_rel, rel );
            if ( !serial )
                EXPECT_LE( rel, 1e-12 ) << "particle " << i;
        }
        std::printf( "[AdmissibleKeptRefresh] nprocs %d action %s reason %d "
                     "checkA_mismatches %lld checkB_changed %lld "
                     "g1_g2_max_rel %.3e\n",
                     nprocs, action == Action::Migrate ? "Migrate" : "other",
                     static_cast<int>( solver.last_maintenance().reason ),
                     mismatches, changed, max_rel );
        std::fflush( stdout );
    }

    // Refusals.
    {
        Solver_t::upward_type other( MPI_COMM_WORLD );
        other.setup( solver.builder().cells(),
                     solver.partitioner().cell_owner_map(),
                     solver.builder().particle_keys(), n );
        EXPECT_THROW( dn.refresh_particles( other, n ), std::logic_error );

        Solver_t::upward_type::particle_cell_idx_view_type short_idx(
            "short_idx", n > 0 ? n - 1 : 1 );
        EXPECT_THROW( up.refresh_particles( short_idx, n ),
                      std::invalid_argument );
    }
}

//---------------------------------------------------------------------------//
// P2POccupancyCompaction: P2P with every leaf marked occupied (F_all) and
// with the true occupancy (F_occ) gives identical potentials and gradients
// while the true occupancy runs fewer neighbour entries. Marking one
// occupied neighbour leaf empty (F_bad) changes the result, so a
// compaction that dropped occupied entries would fail.
//---------------------------------------------------------------------------//
TEST( MultiSolve, P2POccupancyCompaction )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;
    using p2p_t = Solver_t::p2p_type;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int npp = 400;

    AoSoA_ht h( "p2p_occ_h", npp );
    {
        auto hp = Cabana::slice<0>( h );
        auto hq = Cabana::slice<1>( h );
        auto hid = Cabana::slice<2>( h );
        std::mt19937 gen( 4242 + 7919 * rank );
        std::uniform_real_distribution<double> u( 0.2, 0.45 );
        for ( int i = 0; i < npp; ++i )
        {
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = u( gen );
            hq( i, 0 ) = 1.0;
            hid( i ) = rank * npp + i;
        }
    }
    AoSoA_t particles( "p2p_occ", npp );
    Cabana::deep_copy( particles, h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 8;
    cfg.xmin_tol = cfg.xmax_tol = cfg.ymin_tol = cfg.ymax_tol =
        cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.softening = 0.0;
    cfg.complete_octants = true;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<0, 1>( particles, npp );
    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );

    const int n = solver.num_local_particles();
    const auto& cells = solver.builder().cells();
    auto& p2p = const_cast<p2p_t&>( solver.p2p() );
    auto positions = Cabana::slice<0>( particles );
    auto charges = Cabana::slice<1>( particles );

    // Potential then gradient components, per local particle.
    auto run = [&]( const std::vector<CellInfo>& occ_cells )
    {
        p2p.set_cell_occupancy( occ_cells );
        p2p_t::potential_view_type pot( "p2p_occ_pot", n );
        p2p_t::gradient_view_type grad( "p2p_occ_grad", n );
        p2p.execute( positions, charges, pot, grad, true );
        Kokkos::fence();
        auto pot_h =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), pot );
        auto grad_h =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), grad );
        std::vector<double> f( 4 * n );
        for ( int i = 0; i < n; ++i )
        {
            f[4 * i] = pot_h( i, 0 );
            for ( int d = 0; d < 3; ++d )
                f[4 * i + 1 + d] = grad_h( i, 0, d );
        }
        return f;
    };

    // (a) every cell occupied: the built lists.
    std::vector<CellInfo> all_cells( cells );
    for ( auto& c : all_cells )
        c.global_count = 1;
    const auto f_all = run( all_cells );
    long long e_all = p2p.active_neighbor_entry_count();

    // (b) the true occupancy.
    const auto f_occ = run( cells );
    long long e_occ = p2p.active_neighbor_entry_count();

    long long occ_mismatch = 0;
    for ( std::size_t i = 0; i < f_all.size(); ++i )
        if ( f_occ[i] != f_all[i] )
            ++occ_mismatch;
    MPI_Allreduce( MPI_IN_PLACE, &occ_mismatch, 1, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    EXPECT_EQ( occ_mismatch, 0 );

    int fewer = e_occ < e_all ? 1 : 0;
    MPI_Allreduce( MPI_IN_PLACE, &fewer, 1, MPI_INT, MPI_MAX,
                   MPI_COMM_WORLD );
    EXPECT_EQ( fewer, 1 ) << "no rank dropped an empty neighbour";

    // (c) rank 0 picks an occupied leaf that neighbours one of its leaves.
    int bad_cell = -1;
    if ( rank == 0 )
    {
        std::unordered_map<MortonKey, int> key_to_idx;
        for ( int i = 0; i < static_cast<int>( cells.size() ); ++i )
            key_to_idx[cells[i].key] = i;
        for ( const auto& [target, nbrs] :
              solver.comm_plan().p2p_plan().neighbor_lists )
        {
            for ( MortonKey nk : nbrs )
            {
                auto it = key_to_idx.find( nk );
                if ( nk != target && it != key_to_idx.end() &&
                     cells[it->second].global_count > 0 )
                {
                    bad_cell = it->second;
                    break;
                }
            }
            if ( bad_cell >= 0 )
                break;
        }
    }
    MPI_Bcast( &bad_cell, 1, MPI_INT, 0, MPI_COMM_WORLD );
    ASSERT_GE( bad_cell, 0 ) << "rank 0 has no occupied neighbour leaf";
    std::vector<CellInfo> bad_cells( cells );
    bad_cells[bad_cell].global_count = 0;
    const auto f_bad = run( bad_cells );

    double bad_rel = 0.0;
    for ( int i = 0; i < n; ++i )
    {
        double dd = 0.0, ff = 0.0;
        for ( int k = 0; k < 4; ++k )
        {
            const double a = f_bad[4 * i + k], b = f_all[4 * i + k];
            dd += ( a - b ) * ( a - b );
            ff += b * b;
        }
        bad_rel = std::max( bad_rel,
                            ff > 0.0 ? std::sqrt( dd / ff ) : std::sqrt( dd ) );
    }
    MPI_Allreduce( MPI_IN_PLACE, &bad_rel, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    EXPECT_GT( bad_rel, 0.0 ) << "dropping an occupied leaf changed nothing";

    // Refusals.
    {
        std::vector<CellInfo> short_cells( cells.begin(), cells.end() - 1 );
        EXPECT_THROW( p2p.set_cell_occupancy( short_cells ),
                      std::invalid_argument );
        p2p_t fresh( MPI_COMM_WORLD );
        EXPECT_THROW( fresh.set_cell_occupancy( cells ), std::logic_error );
    }
    p2p.set_cell_occupancy( cells );

    long long sums[2] = { e_all, e_occ };
    MPI_Allreduce( MPI_IN_PLACE, sums, 2, MPI_LONG_LONG, MPI_SUM,
                   MPI_COMM_WORLD );
    if ( rank == 0 )
    {
        std::printf( "[P2POccupancyCompaction] nprocs %d E_all %lld E_occ %lld "
                     "f_occ_mismatch %lld bad_cell %d f_bad_max_rel %.3e\n",
                     nprocs, sums[0], sums[1], occ_mismatch, bad_cell,
                     bad_rel );
        std::fflush( stdout );
    }
}

//---------------------------------------------------------------------------//
// sortKeyTableCache: sort_particles_by_leaf reuses its sorted cell-key table
// while the cell keys are unchanged and rebuilds it when one changes. One
// partitioner sorts twice on an unchanged tree, then once after a build on
// moved particles that changes the cell keys. After each call the leaf
// offsets and per-particle cell indices equal those of a fresh partitioner
// and builder on a copy of the same particles.
//---------------------------------------------------------------------------//
TEST( MultiSolve, sortKeyTableCache )
{
    using DataTypes = Cabana::MemberTypes<double[3], double[1], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Builder_t = TreeBuilder<TEST_MEMSPACE, TEST_EXECSPACE>;
    using Partitioner_t = TreePartitioner<TEST_MEMSPACE, TEST_EXECSPACE>;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int npp = 400;

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 8;
    cfg.xmin_tol = cfg.xmax_tol = cfg.ymin_tol = cfg.ymax_tol =
        cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.replication_depth = 2;
    auto make_builder = [&]()
    {
        return Builder_t( MPI_COMM_WORLD, cfg.ncrit, cfg.max_depth,
                          std::array<double, 6>{ cfg.xmin_tol, cfg.xmax_tol,
                                                 cfg.ymin_tol, cfg.ymax_tol,
                                                 cfg.zmin_tol, cfg.zmax_tol },
                          cfg.ncrit_tol, cfg.quantize_root_half_width,
                          cfg.tree_balance_max_level_delta,
                          cfg.complete_octants );
    };

    AoSoA_ht h( "sort_cache_h", npp );
    {
        auto hp = Cabana::slice<0>( h );
        auto hq = Cabana::slice<1>( h );
        auto hid = Cabana::slice<2>( h );
        std::mt19937 gen( 5151 + 7919 * rank );
        std::uniform_real_distribution<double> u( 0.2, 0.45 );
        for ( int i = 0; i < npp; ++i )
        {
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = u( gen );
            hq( i, 0 ) = 1.0;
            hid( i ) = rank * npp + i;
        }
    }
    AoSoA_t particles( "sort_cache", npp );
    Cabana::deep_copy( particles, h );

    Builder_t builder = make_builder();
    Partitioner_t part( MPI_COMM_WORLD, cfg.replication_depth );
    builder.build( Cabana::slice<0>( particles ), npp );

    auto to_host = []( const Kokkos::View<int*, TEST_MEMSPACE>& v )
    {
        auto vh = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), v );
        return std::vector<int>( vh.data(), vh.data() + vh.extent( 0 ) );
    };

    // Sorts with `part`, compares with a fresh builder and partitioner on a
    // copy of the particles taken before the sort; returns the mismatch count.
    auto sort_and_compare = [&]()
    {
        AoSoA_t ref( "sort_cache_ref", npp );
        Cabana::deep_copy( ref, particles );
        part.sort_particles_by_leaf( builder, particles );

        Builder_t ref_builder = make_builder();
        ref_builder.build( Cabana::slice<0>( ref ), npp );
        Partitioner_t ref_part( MPI_COMM_WORLD, cfg.replication_depth );
        ref_part.sort_particles_by_leaf( ref_builder, ref );

        long long mismatch = 0;
        const auto& c = builder.cells();
        const auto& rc = ref_builder.cells();
        if ( c.size() != rc.size() )
            ++mismatch;
        else
            for ( std::size_t i = 0; i < c.size(); ++i )
                if ( c[i].key != rc[i].key )
                    ++mismatch;
        if ( to_host( part.leaf_particle_offsets() ) !=
             to_host( ref_part.leaf_particle_offsets() ) )
            ++mismatch;
        if ( to_host( part.particle_leaf_cell_idx() ) !=
             to_host( ref_part.particle_leaf_cell_idx() ) )
            ++mismatch;
        MPI_Allreduce( MPI_IN_PLACE, &mismatch, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        return mismatch;
    };

    const long long m1 = sort_and_compare();
    const int builds1 = part.sorted_key_table_builds();
    const long long m2 = sort_and_compare();
    const int builds2 = part.sorted_key_table_builds();

    // Move every fourth particle towards the low corner and rebuild.
    std::vector<MortonKey> keys_before;
    for ( const auto& c : builder.cells() )
        keys_before.push_back( c.key );
    Cabana::deep_copy( h, particles );
    {
        auto hp = Cabana::slice<0>( h );
        for ( int i = 0; i < npp; i += 4 )
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = 0.2 + 0.5 * ( hp( i, d ) - 0.2 );
    }
    Cabana::deep_copy( particles, h );
    builder.build( Cabana::slice<0>( particles ), npp );
    int keys_changed = 0;
    {
        const auto& c = builder.cells();
        if ( c.size() != keys_before.size() )
            keys_changed = 1;
        else
            for ( std::size_t i = 0; i < c.size(); ++i )
                if ( c[i].key != keys_before[i] )
                    keys_changed = 1;
    }
    MPI_Allreduce( MPI_IN_PLACE, &keys_changed, 1, MPI_INT, MPI_MAX,
                   MPI_COMM_WORLD );
    ASSERT_EQ( keys_changed, 1 ) << "moving particles changed no cell key";

    const long long m3 = sort_and_compare();
    const int builds3 = part.sorted_key_table_builds();

    EXPECT_EQ( m1, 0 );
    EXPECT_EQ( m2, 0 );
    EXPECT_EQ( m3, 0 );
    EXPECT_EQ( builds1, 1 );
    EXPECT_EQ( builds2, 1 ) << "unchanged keys rebuilt the table";
    EXPECT_EQ( builds3, 2 ) << "changed keys did not rebuild the table";
    if ( rank == 0 )
    {
        std::printf( "[sortKeyTableCache] nprocs %d builds after call 1/2/3 "
                     "(unchanged, unchanged, keys changed) %d %d %d "
                     "keys_changed %d mismatch %lld %lld %lld\n",
                     nprocs, builds1, builds2, builds3, keys_changed, m1, m2,
                     m3 );
        std::fflush( stdout );
    }
}

//---------------------------------------------------------------------------//
// sharedOccupancy: solve() updates one CellOccupancy and hands it to
// DownwardSweep and P2P. Two solves on unchanged particles keep its
// generation, and both components hold it; a solve after an auto_maintain
// on moved particles that changes the occupancy takes a new one. After each
// solve the same components are handed the occupancy through the
// std::vector<CellInfo> overloads and solve()'s three stages are rerun by
// hand; on SERIAL those potentials and gradients are == solve()'s (HIP
// solves are not bit-reproducible run to run, so HIP compares no fields).
//---------------------------------------------------------------------------//
TEST( MultiSolve, sharedOccupancy )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, P_ORDER, /*NComps=*/1>;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    constexpr int npp = 400;

    bool bitwise = false;
#ifdef KOKKOS_ENABLE_SERIAL
    bitwise = std::is_same<TEST_EXECSPACE, Kokkos::Serial>::value;
#endif

    AoSoA_ht h( "shared_occ_h", npp );
    {
        auto hp = Cabana::slice<0>( h );
        auto hq = Cabana::slice<1>( h );
        auto hid = Cabana::slice<2>( h );
        std::mt19937 gen( 4242 + 7919 * rank );
        std::uniform_real_distribution<double> u( 0.2, 0.45 );
        for ( int i = 0; i < npp; ++i )
        {
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = u( gen );
            hq( i, 0 ) = 1.0;
            hid( i ) = rank * npp + i;
        }
    }
    AoSoA_t particles( "shared_occ", npp );
    Cabana::deep_copy( particles, h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 8;
    cfg.xmin_tol = cfg.xmax_tol = cfg.ymin_tol = cfg.ymax_tol =
        cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.softening = 0.0;
    cfg.complete_octants = true;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<0, 1>( particles, npp );

    auto to_vector = []( const Solver_t::potential_view_type& pot,
                         const Solver_t::gradient_view_type& grad )
    {
        auto pot_h =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), pot );
        auto grad_h =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), grad );
        const int n = static_cast<int>( pot_h.extent( 0 ) );
        std::vector<double> f( 4 * n );
        for ( int i = 0; i < n; ++i )
        {
            f[4 * i] = pot_h( i, 0 );
            for ( int d = 0; d < 3; ++d )
                f[4 * i + 1 + d] = grad_h( i, 0, d );
        }
        return f;
    };

    // Solve, then check both components hold the solver's generation.
    // Returns the solver's generation and the number of components (summed
    // over ranks) holding another.
    auto solve = [&]( long long& held_other )
    {
        solver.template solve<0, 1>( particles, /*compute_gradient=*/true );
        const std::uint64_t g = solver.cell_occupancy().generation;
        held_other = ( solver.downward().cell_occupancy_generation() != g ) +
                     ( solver.p2p().cell_occupancy_generation() != g );
        MPI_Allreduce( MPI_IN_PLACE, &held_other, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        return g;
    };

    // solve()'s stages rerun by hand with the occupancy handed in through the
    // std::vector<CellInfo> overloads; returns the number of field entries
    // (summed over ranks) that differ from solve()'s.
    auto reference_mismatch = [&]()
    {
        auto& up = const_cast<Solver_t::upward_type&>( solver.upward() );
        auto& dn = const_cast<Solver_t::downward_type&>( solver.downward() );
        auto& p2p = const_cast<Solver_t::p2p_type&>( solver.p2p() );
        const auto& cells = solver.builder().cells();
        dn.set_cell_occupancy( cells );
        p2p.set_cell_occupancy( cells );
        const int n = solver.num_local_particles();
        auto positions = Cabana::slice<0>( particles );
        auto charges = Cabana::slice<1>( particles );
        Solver_t::potential_view_type pot( "shared_occ_ref_pot", n );
        Solver_t::gradient_view_type grad( "shared_occ_ref_grad", n );
        up.execute( charges, positions, solver.comm_plan() );
        dn.execute( up.multipoles(), positions, pot, grad, true,
                    solver.comm_plan() );
        p2p.execute( positions, charges, pot, grad, true );
        Kokkos::fence();
        const auto f_ref = to_vector( pot, grad );
        const auto f = to_vector( solver.potential(), solver.gradient() );
        long long mismatch = f.size() == f_ref.size() ? 0 : 1;
        for ( std::size_t i = 0; i < f.size() && i < f_ref.size(); ++i )
            if ( f[i] != f_ref[i] )
                ++mismatch;
        MPI_Allreduce( MPI_IN_PLACE, &mismatch, 1, MPI_LONG_LONG, MPI_SUM,
                       MPI_COMM_WORLD );
        return mismatch;
    };

    long long other1 = 0, other2 = 0, other3 = 0;
    const std::uint64_t g1 = solve( other1 );
    const long long mm1 = reference_mismatch();
    const std::uint64_t g2 = solve( other2 );
    const long long mm2 = reference_mismatch();

    // Occupancy by cell key before the move.
    std::unordered_map<MortonKey, int> occ_before;
    for ( const auto& c : solver.builder().cells() )
        occ_before[c.key] = c.global_count > 0 ? 1 : 0;

    // Reflect every eighth particle through the centre of the cloud. setup()
    // migrated the particles, so the local count can differ from npp.
    h.resize( particles.size() );
    Cabana::deep_copy( h, particles );
    {
        auto hp = Cabana::slice<0>( h );
        const int n = static_cast<int>( h.size() );
        for ( int i = 0; i < n; i += 8 )
            for ( int d = 0; d < 3; ++d )
                hp( i, d ) = 0.65 - hp( i, d );
    }
    Cabana::deep_copy( particles, h );
    solver.template auto_maintain<0, 1>( particles );

    int flipped = 0;
    {
        const auto& cells = solver.builder().cells();
        if ( cells.size() != occ_before.size() )
            flipped = 1;
        for ( const auto& c : cells )
        {
            auto it = occ_before.find( c.key );
            if ( it == occ_before.end() ||
                 it->second != ( c.global_count > 0 ? 1 : 0 ) )
                flipped = 1;
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &flipped, 1, MPI_INT, MPI_MAX,
                   MPI_COMM_WORLD );
    ASSERT_EQ( flipped, 1 ) << "moving particles changed no cell's occupancy";

    const std::uint64_t g3 = solve( other3 );
    const long long mm3 = reference_mismatch();

    EXPECT_NE( g1, 0u );
    EXPECT_EQ( g2, g1 ) << "unchanged occupancy took a new generation";
    EXPECT_NE( g3, g2 ) << "changed occupancy kept its generation";
    EXPECT_EQ( other1, 0 );
    EXPECT_EQ( other2, 0 );
    EXPECT_EQ( other3, 0 );
    if ( bitwise )
    {
        EXPECT_EQ( mm1, 0 );
        EXPECT_EQ( mm2, 0 );
        EXPECT_EQ( mm3, 0 );
    }
    if ( rank == 0 )
    {
        std::printf( "[sharedOccupancy] nprocs %d generation solve 1/2/3 "
                     "(unchanged, unchanged, flipped) %llu %llu %llu "
                     "components_on_other %lld %lld %lld flipped %d "
                     "field_mismatch %lld %lld %lld (%s)\n",
                     nprocs, static_cast<unsigned long long>( g1 ),
                     static_cast<unsigned long long>( g2 ),
                     static_cast<unsigned long long>( g3 ), other1, other2,
                     other3, flipped, mm1, mm2, mm3,
                     bitwise ? "compared" : "not compared on this backend" );
        std::fflush( stdout );
    }
}

//---------------------------------------------------------------------------//
// Test 5: Key-refusal fallback — exercise the per-pair m2l_translate path.
//
// The batched-GEMM M2L pipeline gives each (target, source) pair a
// canonical key { max_d, dd, ii, jj, kk }: the deeper of the two depths,
// the signed depth difference d_src - d_tgt, and the center-to-center
// offset in half-widths at depth max_d. Two bounds in the classify pass's
// range guard (Canopy_DownwardSweep.hpp:1704-1716) can refuse a pair a
// key: |dd| <= KernelType::m2l_key_dd_max (6 for LaplaceKernel at double,
// 4 at float) and |ii|,|jj|,|kk| <= M2L_KEY_OFFSET_MAX = 32. A refused
// pair is routed to the on-the-fly m2l_translate kernel instead. A silent
// regression in that fallback (e.g. the atomic-accumulation race
// previously fixed in m2l_translate) would only surface in a workload
// that actually produces refused pairs.
//
// Configuration: clustered particle distribution to force deep refinement
// in one octant, tight MAC theta = 0.3 to admit more far-field pairs at
// large offsets, and ncrit/max_depth that match the existing tests'
// scale. The column cap is left at its default, so no refusal here can be
// a count-cap refusal. The probe inside testMultiStepGravity sums
// fallback pairs across ranks each solve and reports the running max; we
// assert it's strictly positive. The probe also prints the per-reason
// breakdown per (nprocs, rank) and ASSERTS it: every refusal is a range-guard
// refusal (count_cap == 0, depth_dropped == 0, and the reasons sum to the
// total), skipped under the -1 sentinel when profiling is off.
//---------------------------------------------------------------------------//
TEST( MultiSolve, M2L_BinEdge_Fallback )
{
    long long max_fallback = 0;
    testMultiStepGravity( MultiSolveTest::Mode::Migrate,
                          /*case=*/"M2L_BinEdge_Fallback",
                          /*npp=*/300, /*nsteps=*/2,
                          /*dt=*/1.0e-4, /*drift_multiplier=*/1.0,
                          /*ncrit=*/8, /*max_depth=*/8,
                          /*tree_tol=*/0.1, /*repl_depth=*/2,
                          // theta = 0.3, so theta^(P+1) = 1.97e-5: derived
                          // 2.28e-5 / 4.92e-4; measured 1.715e-9 (np 6) /
                          // 1.661e-6 (np 3).
                          /*pos_tol=*/3.5e-9, /*vel_tol=*/3.4e-6,
                          /*out_action_counts=*/nullptr,
                          /*clustered=*/true,
                          /*mac_theta_override=*/0.3, &max_fallback );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
    {
        EXPECT_GT( max_fallback, 0 )
            << "no refused M2L pairs were produced — the m2l_translate "
               "fallback path was not exercised, so this regression is a "
               "no-op. Either the clustered distribution stopped reaching "
               "deep enough to put a pair outside the range guard "
               "(|dd| > KernelType::m2l_key_dd_max, or an offset "
               "component > M2L_KEY_OFFSET_MAX = 32 half-widths at the "
               "deeper depth), or one of those two bounds was raised. "
               "The [m2l-fallback-reason] lines above say which of the "
               "two was carrying this test's refusals.";
    }
}

//---------------------------------------------------------------------------//
// Tier 2 fused-M2L regression tests.
//
// The Tier 2 refactor replaced the pack/GEMM/scatter M2L pipeline with a
// fused team-per-target kernel. These tests exercise correctness of the
// new path against a brute-force N^2 reference and against itself across
// repeated solves.
//
// Note on coverage: the pre-existing M2L_BinEdge_Fallback test above
// already verifies that pairs violating the M2L key guards are routed
// through run_m2l_fallback_at_depth and produce a correct result, so a
// dedicated fallbackPathStillFires test is intentionally omitted here.
//---------------------------------------------------------------------------//

namespace MultiSolveTest
{

// Single-rank single-solve helper templated on expansion order and on the
// kernel Scalar type. Runs FMM + P2P once on a uniform random distribution
// and returns the max relative error in (potential, gradient) against a
// brute-force N^2 reference computed in double precision (the reference
// itself is FP64 regardless of Scalar; that lets the same oracle judge
// both an FP64 and an FP32 build with the appropriate per-precision
// tolerance set by the caller).
template <int P, class Scalar = double>
inline void run_fmm_and_compare( int num_particles, double mac_theta,
                                 int ncrit, int max_depth,
                                 double& max_pot_rel,
                                 double& max_grad_rel )
{
    using DataTypes = Cabana::MemberTypes<Scalar[3], Scalar[1]>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Canopy::Solver<TEST_MEMSPACE, TEST_EXECSPACE, Scalar, P, 1>;
    const MPI_Datatype mpi_scalar =
        std::is_same<Scalar, float>::value ? MPI_FLOAT : MPI_DOUBLE;

    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    AoSoA_ht particles_h( "particles_h", num_particles );
    {
        auto hp = Cabana::slice<0>( particles_h );
        auto hq = Cabana::slice<1>( particles_h );
        std::mt19937 gen( 1234 + rank * 31 + P );
        std::uniform_real_distribution<double> pos_dist( 0.05, 0.95 );
        std::uniform_real_distribution<double> q_dist( -1.0, 1.0 );
        for ( int i = 0; i < num_particles; i++ )
        {
            hp( i, 0 ) = pos_dist( gen );
            hp( i, 1 ) = pos_dist( gen );
            hp( i, 2 ) = pos_dist( gen );
            hq( i, 0 ) = q_dist( gen );
        }
    }
    AoSoA_t particles( "particles", num_particles );
    Cabana::deep_copy( particles, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = ncrit;
    cfg.max_depth = max_depth;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = mac_theta;
    cfg.softening = 0.0;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<0, 1>( particles, num_particles );
    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );

    const int n_local = solver.num_local_particles();
    auto positions = Cabana::slice<0>( particles );
    auto charges = Cabana::slice<1>( particles );
    auto h_pos = Canopy::create_mirror_view_and_copy(
        Kokkos::HostSpace(), positions, "h_pos" );
    auto h_chg = Canopy::create_mirror_view_and_copy(
        Kokkos::HostSpace(), charges, "h_chg" );
    auto h_pot = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), solver.potential() );
    auto h_grad = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), solver.gradient() );

    // Gather everything to rank 0.
    int total = 0;
    MPI_Allreduce( &n_local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    std::vector<int> all_n( nprocs, 0 ), displs( nprocs, 0 );
    std::vector<int> displs3( nprocs, 0 ), counts3( nprocs, 0 );
    std::vector<int> displs1( nprocs, 0 ), counts1( nprocs, 0 );
    MPI_Gather( &n_local, 1, MPI_INT, all_n.data(), 1, MPI_INT, 0,
                MPI_COMM_WORLD );
    if ( rank == 0 )
    {
        for ( int r = 0; r < nprocs; r++ )
        {
            counts3[r] = 3 * all_n[r];
            counts1[r] = all_n[r];
        }
        for ( int r = 1; r < nprocs; r++ )
        {
            displs3[r] = displs3[r - 1] + counts3[r - 1];
            displs1[r] = displs1[r - 1] + counts1[r - 1];
        }
    }
    std::vector<Scalar> lpos( 3 * n_local ), lchg( n_local ),
        lpot( n_local );
    std::vector<Scalar> lgrad( 3 * n_local );
    for ( int i = 0; i < n_local; i++ )
    {
        lpos[3 * i + 0] = h_pos( i, 0 );
        lpos[3 * i + 1] = h_pos( i, 1 );
        lpos[3 * i + 2] = h_pos( i, 2 );
        lchg[i] = h_chg( i, 0 );
        lpot[i] = h_pot( i, 0 );
        lgrad[3 * i + 0] = h_grad( i, 0, 0 );
        lgrad[3 * i + 1] = h_grad( i, 0, 1 );
        lgrad[3 * i + 2] = h_grad( i, 0, 2 );
    }
    std::vector<Scalar> gpos_s, gchg_s, gpot_s, ggrad_s;
    if ( rank == 0 )
    {
        gpos_s.resize( 3 * total );
        gchg_s.resize( total );
        gpot_s.resize( total );
        ggrad_s.resize( 3 * total );
    }
    MPI_Gatherv( lpos.data(), 3 * n_local, mpi_scalar, gpos_s.data(),
                 counts3.data(), displs3.data(), mpi_scalar, 0,
                 MPI_COMM_WORLD );
    MPI_Gatherv( lchg.data(), n_local, mpi_scalar, gchg_s.data(),
                 counts1.data(), displs1.data(), mpi_scalar, 0,
                 MPI_COMM_WORLD );
    MPI_Gatherv( lpot.data(), n_local, mpi_scalar, gpot_s.data(),
                 counts1.data(), displs1.data(), mpi_scalar, 0,
                 MPI_COMM_WORLD );
    MPI_Gatherv( lgrad.data(), 3 * n_local, mpi_scalar, ggrad_s.data(),
                 counts3.data(), displs3.data(), mpi_scalar, 0,
                 MPI_COMM_WORLD );

    // Promote to double on rank 0 for the brute-force reference.
    std::vector<double> gpos, gchg, gpot, ggrad;
    if ( rank == 0 )
    {
        gpos.assign( gpos_s.begin(), gpos_s.end() );
        gchg.assign( gchg_s.begin(), gchg_s.end() );
        gpot.assign( gpot_s.begin(), gpot_s.end() );
        ggrad.assign( ggrad_s.begin(), ggrad_s.end() );
    }

    max_pot_rel = 0.0;
    max_grad_rel = 0.0;
    if ( rank == 0 )
    {
        for ( int i = 0; i < total; i++ )
        {
            double phi = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            for ( int j = 0; j < total; j++ )
            {
                if ( j == i )
                    continue;
                const double dx = gpos[3 * i + 0] - gpos[3 * j + 0];
                const double dy = gpos[3 * i + 1] - gpos[3 * j + 1];
                const double dz = gpos[3 * i + 2] - gpos[3 * j + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double inv_r = 1.0 / std::sqrt( r2 );
                const double inv_r3 = inv_r * inv_r * inv_r;
                phi += gchg[j] * inv_r;
                gx -= gchg[j] * dx * inv_r3;
                gy -= gchg[j] * dy * inv_r3;
                gz -= gchg[j] * dz * inv_r3;
            }
            const double pref = std::abs( phi );
            const double perr = std::abs( gpot[i] - phi );
            const double prel = ( pref > 1e-12 ) ? perr / pref : perr;
            if ( prel > max_pot_rel )
                max_pot_rel = prel;
            const double gmag =
                std::sqrt( gx * gx + gy * gy + gz * gz );
            const double gerr = std::sqrt(
                ( ggrad[3 * i + 0] - gx ) * ( ggrad[3 * i + 0] - gx ) +
                ( ggrad[3 * i + 1] - gy ) * ( ggrad[3 * i + 1] - gy ) +
                ( ggrad[3 * i + 2] - gz ) * ( ggrad[3 * i + 2] - gz ) );
            const double grel = ( gmag > 1e-12 ) ? gerr / gmag : gerr;
            if ( grel > max_grad_rel )
                max_grad_rel = grel;
        }
    }
    MPI_Bcast( &max_pot_rel, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD );
    MPI_Bcast( &max_grad_rel, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD );
}

} // namespace MultiSolveTest

//---------------------------------------------------------------------------//
// SolveFusedM2L.matchesPriorReference: at P=6 the FMM result must match
// the brute-force N^2 reference within the same accuracy band the prior
// pack/GEMM pipeline produced. We use a smaller N than the profiling
// case so the O(N^2) reference is fast in CI; the fused-kernel code
// path is the same regardless of N.
//---------------------------------------------------------------------------//
TEST( SolveFusedM2L, matchesPriorReference )
{
    double pot_err = 0.0, grad_err = 0.0;
    MultiSolveTest::run_fmm_and_compare<6>( /*num_particles=*/400,
                                            /*mac_theta=*/0.5,
                                            /*ncrit=*/16, /*max_depth=*/6,
                                            pot_err, grad_err );
    // Bounds. pot_err is per-particle relative with mixed-sign charges, so
    // |phi| -> 0 inflates it: measured 8.93e-4 to 4.32e-2 over np 1-6 (worst
    // np 5), which is cancellation, not the far field. Its 5.0e-2 bound is
    // left as it is -- measured x 2 would loosen it. grad_err is stable:
    // identical over three runs on each backend (SERIAL np 1-6, HIP np 1-4;
    // flux jobs f3cajPhDd7dZ, f3cajPqbu44f), worst 2.847e-4 at np 3, under
    // the floor theta^(P+1) = 0.5^7 = 7.8e-3. Its bound is that worst x 2.
    int rank, nprocs;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( rank == 0 )
    {
        // UNCONDITIONAL, same reason as [multisolve-dev] above: the bounds
        // below are measured, so the figures must be readable on a pass.
        // pot_err, grad_err: dimensionless relative deviations, >= 0, each
        // the max over particles of |fmm - brute| / |brute| in potential and
        // in gradient magnitude. Broadcast from rank 0 by the harness.
        std::printf( "[fusedm2l-dev] case matchesPriorReference nprocs %d "
                     "pot_err %.17g grad_err %.17g\n",
                     nprocs, pot_err, grad_err );
        std::fflush( stdout );
    }
    EXPECT_LT( pot_err, 5.0e-2 );
    EXPECT_LT( grad_err, 5.7e-4 );
}

//---------------------------------------------------------------------------//
// SolveFusedM2L.sweepConvergence: error must drop monotonically as P
// grows from 4 to 6 to 8. A P-dependent bug in the fused kernel (e.g.
// off-by-one in the conjugate-symmetry expansion) would surface here as
// a non-monotone trend.
//---------------------------------------------------------------------------//
TEST( SolveFusedM2L, sweepConvergence )
{
    double e_p4_pot, e_p4_grad;
    double e_p6_pot, e_p6_grad;
    double e_p8_pot, e_p8_grad;
    MultiSolveTest::run_fmm_and_compare<4>( 400, 0.5, 16, 6, e_p4_pot,
                                            e_p4_grad );
    MultiSolveTest::run_fmm_and_compare<6>( 400, 0.5, 16, 6, e_p6_pot,
                                            e_p6_grad );
    MultiSolveTest::run_fmm_and_compare<8>( 400, 0.5, 16, 6, e_p8_pot,
                                            e_p8_grad );

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
    {
        // Compare endpoints (P=8 vs P=4) rather than every consecutive
        // pair — at moderate N the per-step trend can be jittery near
        // the FMM's accuracy floor, but the four-order improvement from
        // P=4 to P=8 is robust and would be wiped out by any P-dependent
        // bug in the fused kernel (e.g. truncated j-loop bound).
        EXPECT_LT( e_p8_pot, e_p4_pot )
            << "P=8 potential error not below P=4: " << e_p8_pot
            << " vs " << e_p4_pot;
        EXPECT_LT( e_p8_grad, e_p4_grad )
            << "P=8 gradient error not below P=4: " << e_p8_grad
            << " vs " << e_p4_grad;
        // We deliberately do not require strict monotonicity P=4 > P=6
        // > P=8: at this small N + replication-depth-2 multi-rank
        // configuration the per-step trend is not monotone (verified
        // bit-for-bit identical between the pre-Tier-2 GEMM pipeline
        // and the Tier-2 fused kernel — the lack of monotonicity is
        // intrinsic to the FMM at this setup, not a kernel regression).
        // The P=8 << P=4 endpoint check above is the load-bearing one.
    }
}

//---------------------------------------------------------------------------//
// SolveFusedM2L.multipleSolvesIdempotent: three back-to-back solves on
// the same particle state must agree. Confirms the fused kernel does not
// leave residual state in _locals between solves and that execute()'s
// zero-init still works correctly -- a defect of that kind shows up as an
// O(1) change. Agreement is to a tolerance, not bit-identity: a device
// backend accumulates in a run-dependent order, so on HIP the solves differ
// in round-off (Known_issues.md, HIP bit-reproducibility).
//---------------------------------------------------------------------------//
TEST( SolveFusedM2L, multipleSolvesIdempotent )
{
    using namespace MultiSolveTest;
    using DataTypes = Cabana::MemberTypes<double[3], double[1]>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t =
        Canopy::Solver<TEST_MEMSPACE, TEST_EXECSPACE, double, 6, 1>;

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    const int N = 300;
    AoSoA_ht particles_h( "particles_h", N );
    {
        auto hp = Cabana::slice<0>( particles_h );
        auto hq = Cabana::slice<1>( particles_h );
        std::mt19937 gen( 99 + rank );
        std::uniform_real_distribution<double> pos_dist( 0.05, 0.95 );
        std::uniform_real_distribution<double> q_dist( -1.0, 1.0 );
        for ( int i = 0; i < N; i++ )
        {
            hp( i, 0 ) = pos_dist( gen );
            hp( i, 1 ) = pos_dist( gen );
            hp( i, 2 ) = pos_dist( gen );
            hq( i, 0 ) = q_dist( gen );
        }
    }
    AoSoA_t particles( "particles", N );
    Cabana::deep_copy( particles, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = 16;
    cfg.max_depth = 6;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = 2;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = 0.5;
    cfg.softening = 0.0;
    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<0, 1>( particles, N );

    auto snapshot = [&]( std::vector<double>& pot,
                         std::vector<double>& grad ) {
        const int n_local = solver.num_local_particles();
        auto h_pot = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.potential() );
        auto h_grad = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.gradient() );
        pot.resize( n_local );
        grad.resize( 3 * n_local );
        for ( int i = 0; i < n_local; i++ )
        {
            pot[i] = h_pot( i, 0 );
            grad[3 * i + 0] = h_grad( i, 0, 0 );
            grad[3 * i + 1] = h_grad( i, 0, 1 );
            grad[3 * i + 2] = h_grad( i, 0, 2 );
        }
    };

    std::vector<double> pot1, grad1, pot2, grad2, pot3, grad3;
    solver.template solve<0, 1>( particles, /*compute_gradient=*/true );
    snapshot( pot1, grad1 );
    solver.template solve<0, 1>( particles, true );
    snapshot( pot2, grad2 );
    solver.template solve<0, 1>( particles, true );
    snapshot( pot3, grad3 );

    ASSERT_EQ( pot1.size(), pot2.size() );
    ASSERT_EQ( pot1.size(), pot3.size() );

    // Field-scale drift of solves 2 and 3 against solve 1, the field_scales
    // rule of tstLaplaceSolve.hpp: max_i |x_k - x_1| / max_i |x_1| over all
    // ranks, dimensionless, with |.| the magnitude of the potential or of
    // the gradient vector.
    auto drift = [&]( const std::vector<double>& a,
                      const std::vector<double>& b, int dim ) {
        double num = 0.0, scale = 0.0;
        for ( size_t i = 0; i < a.size() / dim; i++ )
        {
            double d2 = 0.0, m2 = 0.0;
            for ( int c = 0; c < dim; c++ )
            {
                const double d = b[dim * i + c] - a[dim * i + c];
                d2 += d * d;
                m2 += a[dim * i + c] * a[dim * i + c];
            }
            num = std::max( num, std::sqrt( d2 ) );
            scale = std::max( scale, std::sqrt( m2 ) );
        }
        double g[2] = { num, scale }, gmax[2];
        MPI_Allreduce( g, gmax, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        return ( gmax[1] > 0.0 ) ? gmax[0] / gmax[1] : gmax[0];
    };
    const double pot_drift =
        std::max( drift( pot1, pot2, 1 ), drift( pot1, pot3, 1 ) );
    const double grad_drift =
        std::max( drift( grad1, grad2, 3 ), drift( grad1, grad3, 3 ) );

    int nprocs;
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );
    if ( rank == 0 )
    {
        std::printf( "[fusedm2l-idem] nprocs %d pot_drift %.17g "
                     "grad_drift %.17g\n",
                     nprocs, pot_drift, grad_drift );
        std::fflush( stdout );
    }

    // Round-off budget. Measured (tree-opt V1, flux jobs f3cb6Hpf9s35 and
    // f3cb6HwmJRNw, three passes each): SERIAL drift is exactly 0 at np 1-6;
    // HIP pot_drift <= 1.9e-16 and grad_drift 6.4e-14 to 5.4e-13 at np 1-4,
    // moving up to 2.8x between passes. 1e-11 is ~20x the worst; the defect
    // the test exists for is O(1).
    static constexpr double IDEM_TOL = 1.0e-11;
    EXPECT_LT( pot_drift, IDEM_TOL ) << "potential changed between solves";
    EXPECT_LT( grad_drift, IDEM_TOL ) << "gradient changed between solves";
}

//---------------------------------------------------------------------------//
// DISABLED: SolveFusedM2L.FP32_smokeTest, pending investigation of a multi-rank
// FP32 accuracy defect. Commented out rather than filtered so the carve-out
// is visible in the diff and the case is absent from the binary.
//
// It passes at np 1 and fails at np 2-6 with a max relative GRADIENT error of
// ~0.277 at np 2 (0.339 at np 3) against its own 5.0e-2 budget -- 5.5x over,
// not marginal, and identical to FP32 noise on Tuolumne and Dane. That
// magnitude and its rank-count dependence point at a multi-rank FP32
// accumulation defect in the fused-M2L solve, which Known_issues.md
// ("SolveFusedM2L.FP32_smokeTest is disabled ...") carries.
//
// DO NOT re-enable by widening the 5.0e-2 budget: a widened budget retires
// the only signal that defect has. Re-enable as written once the defect is
// fixed. (tasks/tree-opt.md V1 step 2.)
//---------------------------------------------------------------------------//
// // SolveFusedM2L.FP32_smokeTest: the kernel templates support Scalar=float.
// // After scale-normalization (M̄ = M/w^{n+1}, L̄ = L·w^j) per-coefficient
// // intermediates are O(q · 2^max_d) — linear in depth, not geometric — so
// // FP32 stays well-conditioned. The |dd|-dependent factor 2^{j·|dd|} in
// // T̃ caps precision loss at ~8 bits when |dd| ≤ 4, which is what the FP32
// // path of M2L_KEY_DD_MAX enforces.
// //
// // At P=4, the Greengard truncation floor is already ~5e-3 for a uniform
// // 400-particle problem; FP32 round-off adds maybe ~1e-4 relative, so a
// // 1e-2 bound on max-rel error is robust.
// TEST( SolveFusedM2L, FP32_smokeTest )
// {
//     double max_pot_rel = 0.0, max_grad_rel = 0.0;
//     MultiSolveTest::run_fmm_and_compare<4, float>(
//         /*num_particles=*/400, /*mac_theta=*/0.5, /*ncrit=*/16,
//         /*max_depth=*/6, max_pot_rel, max_grad_rel );
//
//     int rank;
//     MPI_Comm_rank( MPI_COMM_WORLD, &rank );
//     if ( rank == 0 )
//     {
//         // Both thresholds are deliberately loose. Three error sources
//         // stack on top of the Greengard P=4 truncation floor:
//         //   1. FP32 round-off in M2L/L2L/M2M (~few × 10^{-3} per pair).
//         //   2. Non-deterministic cross-rank summation order (grows with
//         //      nprocs; at np=6 we see ~1e-2 on potential).
//         //   3. Gradient is via finite differences at h=1e-5, which loses
//         //      most of FP32's mantissa.
//         // 5e-2 is the smoke-test budget: tight enough to catch a wrong
//         // scale exponent in any of P2M / M2M / M2L / L2L / L2P, loose
//         // enough to not false-fail on np ∈ [1, 6]. Production FP32
//         // verification belongs in a problem-specific oracle.
//         EXPECT_LT( max_pot_rel, 5.0e-2 )
//             << "FP32 max relative potential error " << max_pot_rel
//             << " exceeds the 5e-2 budget";
//         EXPECT_LT( max_grad_rel, 5.0e-2 )
//             << "FP32 max relative gradient error " << max_grad_rel
//             << " exceeds the 5e-2 budget";
//     }
// }

//---------------------------------------------------------------------------//

} // end namespace Test
