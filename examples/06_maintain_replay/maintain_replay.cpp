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

// ===========================================================================
// maintain_replay — replay a recorded particle trajectory through
// Solver::auto_maintain + solve and report each maintenance decision and its
// per-phase cost.
//
// Input: a directory of positions_<level>.f64 files (little-endian float64,
// row-major (N, 3), no header; row i is the same particle in every file).
// Levels are taken in increasing numeric order. The first level is setup()
// + solve; each later level sets every local particle's position from that
// level's file by its global row, then runs auto_maintain + solve.
//
// The basis is CartesianTaylorBasis of order P_ORDER with three charge
// components; charges are fixed by global row from mt19937(1234), U[-1, 1],
// so they do not depend on the rank count. Rank r reads rows
// [r*N/np, (r+1)*N/np) of the first level. Each later level's file is read
// whole on every rank, and each particle takes the row it carries in its
// Row member.
//
// Output lines (rank 0, stdout):
//   REPLAY_CONFIG ...
//   REPLAY_SETUP level=<l> ...                     (the setup() report)
//   REPLAY level=<l> action=<a> reason=<r> keys_changed=<k> strays=<s>
//          max_leaf=<m> imbalance=<i> cells=<c> leaves=<n> empty_leaves=<e>
//          ilist_builds=<b> m2l_pairs=<p> p2p_pairs=<q> m2l_fallback=<f>
//          fb_range=<g> fb_cap=<c> outside_live=<o> pruned_leaves=<u>
//                                                   (one per auto_maintain)
// m2l_pairs and p2p_pairs are the directed (target, source) pairs of the
// communication plan, summed over ranks: the M2L interaction lists and the
// P2P neighbour lists (self pairs included). m2l_fallback is the M2L pairs
// taking the per-pair fallback in the last interaction-list build, and
// fb_range / fb_cap split it by reason (range guard, count cap), each summed
// over ranks; -1 where a rank cannot report it. outside_live and
// pruned_leaves are the report's occupied_outside_live and num_pruned_leaves.
//   CANOPY_TIMER <ctx> key=<k> min_s=<> max_s=<> mean_s=<>
//   REPLAY_MEDIAN <ctx> key=<k> n=<> median_mean_s=<> median_max_s=<>
// The timer lines carry, per call, every key the profiling build
// accumulated plus drv_call_wall (the whole call between fences), as min /
// max / mean across ranks. The medians are over the auto_maintain + solve
// evaluations (every level after the first).
//
// With --gradient-out-level L, after the solve at level L (outside the
// measured calls) rank 0 gathers solver.gradient() by Row: N rows of
// N_COMPS * 3 float64 in the view's (comp, dim) index order.
// --gradient-out FILE writes them to FILE and prints
//   REPLAY_GRADIENT_OUT level=<L> rows=<N> file=<FILE>
// --gradient-ref FILE reads a file in the same layout and prints
//   REPLAY_FIELD level=<L> max_abs_diff=<d> field_scale=<s> rel=<d/s>
// field_scale is the largest per-row 2-norm of FILE's entries, max_abs_diff
// the largest per-row 2-norm of the difference.
// ===========================================================================

#include "Canopy_CartesianTaylorBasis.hpp"
#include "Canopy_ExampleSpaces.hpp"
#include "Canopy_Solver.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <getopt.h>
#include <map>
#include <random>
#include <set>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#ifndef CANOPY_ENABLE_PROFILING
#error "maintain_replay needs a profiling build (Canopy_ENABLE_PROFILING=ON)"
#endif

enum FieldIdx
{
    Position = 0,
    Charge = 1,
    Row = 2
};

static constexpr int P_ORDER = 3;
static constexpr int N_COMPS = 3;

using DataTypes = Cabana::MemberTypes<double[3], double[N_COMPS], int>;
using MemorySpace = CanopyExample::MemorySpace;
using ExecutionSpace = CanopyExample::ExecutionSpace;
using AoSoA_t = Cabana::AoSoA<DataTypes, MemorySpace>;
using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
using Solver_t = Canopy::Solver<MemorySpace, ExecutionSpace, double, P_ORDER,
                                N_COMPS, Canopy::CartesianTaylorBasis>;
using Report = Solver_t::MaintenanceReport;

// Per-key reduced values of one call, kept on rank 0 for the medians.
using KeyStats = std::map<std::string, std::pair<double, double>>;

static void fail( MPI_Comm comm, const std::string& msg )
{
    std::fprintf( stderr, "maintain_replay: %s\n", msg.c_str() );
    MPI_Abort( comm, 1 );
}

static const char* action_name( Solver_t::MaintenanceAction a )
{
    switch ( a )
    {
    case Solver_t::MaintenanceAction::Migrate: return "Migrate";
    case Solver_t::MaintenanceAction::Rebalance: return "Rebalance";
    case Solver_t::MaintenanceAction::Rebuild: return "Rebuild";
    }
    return "Unknown";
}

static const char* reason_name( Report::Reason r )
{
    switch ( r )
    {
    case Report::Reason::None: return "None";
    case Report::Reason::KeysChanged: return "KeysChanged";
    case Report::Reason::Escaped: return "Escaped";
    case Report::Reason::Strays: return "Strays";
    case Report::Reason::LeafOccupancy: return "LeafOccupancy";
    case Report::Reason::RankImbalance: return "RankImbalance";
    case Report::Reason::OutsideLiveSet: return "OutsideLiveSet";
    }
    return "Unknown";
}

// positions_<level>.f64 files in `dir`, sorted by level.
static std::vector<std::pair<int, std::string>>
list_levels( const std::string& dir )
{
    std::vector<std::pair<int, std::string>> out;
    DIR* d = opendir( dir.c_str() );
    if ( !d )
        return out;
    while ( dirent* e = readdir( d ) )
    {
        int level = 0;
        char tail[8] = { 0 };
        if ( std::sscanf( e->d_name, "positions_%d.%7s", &level, tail ) == 2 &&
             std::strcmp( tail, "f64" ) == 0 )
            out.emplace_back( level, dir + "/" + e->d_name );
    }
    closedir( d );
    std::sort( out.begin(), out.end() );
    return out;
}

static long long file_rows( const std::string& path )
{
    struct stat st;
    if ( stat( path.c_str(), &st ) != 0 || st.st_size % 24 != 0 )
        return -1;
    return static_cast<long long>( st.st_size / 24 );
}

// Rows [row_begin, row_end) of `path` into `xyz` (3 doubles per row).
static bool read_rows( const std::string& path, long long row_begin,
                       long long row_end, std::vector<double>& xyz )
{
    const long long n = row_end - row_begin;
    xyz.resize( 3 * n );
    FILE* f = std::fopen( path.c_str(), "rb" );
    if ( !f )
        return false;
    bool ok = fseeko( f, static_cast<off_t>( row_begin * 24 ), SEEK_SET ) == 0;
    ok = ok && std::fread( xyz.data(), sizeof( double ), 3 * n, f ) ==
                   static_cast<std::size_t>( 3 * n );
    std::fclose( f );
    return ok;
}

// Union of timer_totals() keys over all ranks, sorted.
static std::vector<std::string> all_timer_keys( MPI_Comm comm )
{
    std::string mine;
    for ( const auto& kv : Canopy::Profiling::timer_totals() )
        mine += kv.first + '\n';
    int nprocs;
    MPI_Comm_size( comm, &nprocs );
    int len = static_cast<int>( mine.size() );
    std::vector<int> lens( nprocs ), displs( nprocs, 0 );
    MPI_Allgather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, comm );
    for ( int k = 1; k < nprocs; k++ )
        displs[k] = displs[k - 1] + lens[k - 1];
    std::string all( displs[nprocs - 1] + lens[nprocs - 1], '\0' );
    MPI_Allgatherv( mine.data(), len, MPI_CHAR, &all[0], lens.data(),
                    displs.data(), MPI_CHAR, comm );
    std::set<std::string> keys;
    std::size_t pos = 0, nl;
    while ( ( nl = all.find( '\n', pos ) ) != std::string::npos )
    {
        keys.insert( all.substr( pos, nl - pos ) );
        pos = nl + 1;
    }
    return { keys.begin(), keys.end() };
}

// Run `fn` as one measured call between fences, print its CANOPY_TIMER
// lines, and return the per-key (mean, max) across ranks (rank 0 only).
template <class Fn>
static KeyStats measure( MPI_Comm comm, const std::string& ctx, Fn&& fn )
{
    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );

    Kokkos::fence();
    MPI_Barrier( comm );
    Canopy::Profiling::reset_timer_totals();
    const double t0 = MPI_Wtime();
    fn();
    Kokkos::fence();
    const double wall = MPI_Wtime() - t0;

    auto keys = all_timer_keys( comm );
    std::vector<double> local;
    for ( const auto& k : keys )
    {
        auto it = Canopy::Profiling::timer_totals().find( k );
        local.push_back( it == Canopy::Profiling::timer_totals().end()
                             ? 0.0
                             : it->second );
    }
    keys.push_back( "drv_call_wall" );
    local.push_back( wall );

    const int n = static_cast<int>( local.size() );
    std::vector<double> mn( n ), mx( n ), sum( n );
    MPI_Reduce( local.data(), mn.data(), n, MPI_DOUBLE, MPI_MIN, 0, comm );
    MPI_Reduce( local.data(), mx.data(), n, MPI_DOUBLE, MPI_MAX, 0, comm );
    MPI_Reduce( local.data(), sum.data(), n, MPI_DOUBLE, MPI_SUM, 0, comm );

    KeyStats stats;
    if ( rank == 0 )
    {
        for ( int i = 0; i < n; i++ )
        {
            const double mean = sum[i] / nprocs;
            std::printf( "CANOPY_TIMER %s key=%s min_s=%.9e max_s=%.9e "
                         "mean_s=%.9e\n",
                         ctx.c_str(), keys[i].c_str(), mn[i], mx[i], mean );
            stats[keys[i]] = { mean, mx[i] };
        }
        std::fflush( stdout );
    }
    return stats;
}

static double median( std::vector<double> v )
{
    if ( v.empty() )
        return 0.0;
    std::sort( v.begin(), v.end() );
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * ( v[m - 1] + v[m] );
}

// Per-key medians over `calls`; a key absent from a call counts as 0 there.
static void print_medians( const std::string& ctx,
                           const std::vector<KeyStats>& calls )
{
    std::set<std::string> keys;
    for ( const auto& c : calls )
        for ( const auto& kv : c )
            keys.insert( kv.first );
    for ( const auto& k : keys )
    {
        std::vector<double> means, maxes;
        for ( const auto& c : calls )
        {
            auto it = c.find( k );
            means.push_back( it == c.end() ? 0.0 : it->second.first );
            maxes.push_back( it == c.end() ? 0.0 : it->second.second );
        }
        std::printf( "REPLAY_MEDIAN %s key=%s n=%zu median_mean_s=%.9e "
                     "median_max_s=%.9e\n",
                     ctx.c_str(), k.c_str(), calls.size(), median( means ),
                     median( maxes ) );
    }
    std::fflush( stdout );
}

static constexpr int GRAD_PER_ROW = N_COMPS * 3;

// Collective. The gradient of the last solve, N_total rows of GRAD_PER_ROW
// in Row order, on rank 0 (empty elsewhere). gradient() index i is the
// particle at AoSoA index i.
static std::vector<double> gather_gradient( MPI_Comm comm,
                                            const Solver_t& solver,
                                            const AoSoA_t& particles,
                                            long long n_total )
{
    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );

    const int n_local = solver.num_local_particles();
    Kokkos::fence();
    auto gh = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                   solver.gradient() );
    auto ph = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                   particles );
    if ( static_cast<int>( gh.extent( 0 ) ) != n_local ||
         static_cast<int>( ph.size() ) < n_local )
        fail( comm, "gradient extent " + std::to_string( gh.extent( 0 ) ) +
                        " != local particle count " +
                        std::to_string( n_local ) );
    auto hr = Cabana::slice<Row>( ph );
    std::vector<int> rows( n_local );
    std::vector<double> grad( static_cast<std::size_t>( n_local ) *
                              GRAD_PER_ROW );
    for ( int i = 0; i < n_local; i++ )
    {
        rows[i] = hr( i );
        for ( int c = 0; c < N_COMPS; c++ )
            for ( int d = 0; d < 3; d++ )
                grad[static_cast<std::size_t>( i ) * GRAD_PER_ROW + 3 * c +
                     d] = gh( i, c, d );
    }

    std::vector<int> counts( nprocs ), displs( nprocs, 0 );
    MPI_Gather( &n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm );
    std::vector<int> gcounts( nprocs ), gdispls( nprocs, 0 );
    long long n_gathered = 0;
    if ( rank == 0 )
    {
        for ( int k = 0; k < nprocs; k++ )
        {
            displs[k] = static_cast<int>( n_gathered );
            gcounts[k] = counts[k] * GRAD_PER_ROW;
            gdispls[k] = displs[k] * GRAD_PER_ROW;
            n_gathered += counts[k];
        }
    }
    std::vector<int> all_rows( rank == 0 ? n_gathered : 0 );
    std::vector<double> all_grad( rank == 0 ? n_gathered * GRAD_PER_ROW : 0 );
    MPI_Gatherv( rows.data(), n_local, MPI_INT, all_rows.data(),
                 counts.data(), displs.data(), MPI_INT, 0, comm );
    MPI_Gatherv( grad.data(), n_local * GRAD_PER_ROW, MPI_DOUBLE,
                 all_grad.data(), gcounts.data(), gdispls.data(), MPI_DOUBLE,
                 0, comm );

    std::vector<double> out;
    if ( rank != 0 )
        return out;
    if ( n_gathered != n_total )
        fail( comm, "gathered " + std::to_string( n_gathered ) +
                        " gradient rows, expected " +
                        std::to_string( n_total ) );
    out.assign( static_cast<std::size_t>( n_total ) * GRAD_PER_ROW, 0.0 );
    std::vector<char> seen( n_total, 0 );
    for ( long long j = 0; j < n_gathered; j++ )
    {
        const long long g = all_rows[j];
        if ( g < 0 || g >= n_total || seen[g] )
            fail( comm, "gradient row " + std::to_string( g ) +
                            " out of range or repeated" );
        seen[g] = 1;
        std::copy( all_grad.begin() + j * GRAD_PER_ROW,
                   all_grad.begin() + ( j + 1 ) * GRAD_PER_ROW,
                   out.begin() + g * GRAD_PER_ROW );
    }
    return out;
}

static void print_usage( const char* prog )
{
    std::printf(
        "Usage: %s [options] <dir of positions_<level>.f64>\n"
        "  --ncrit N                  leaf split threshold (default 64)\n"
        "  --max-depth D              tree depth limit (default 10)\n"
        "  --mac-theta T              MAC opening angle (default 0.3)\n"
        "  --bbox-tol X               all six bounding-box tolerances "
        "(default 0.1)\n"
        "  --quantize-root 0|1        quantize_root_half_width (default 1)\n"
        "  --complete-octants 0|1     complete_octants (default 0)\n"
        "  --maintain-policy exact|admissible\n"
        "                             maintain_policy (default exact)\n"
        "  --max-leaf-occupancy-factor F\n"
        "                             (default 2.0)\n"
        "  --rebalance-imbalance-tolerance X\n"
        "                             (default 0.10)\n"
        "  --empty-leaf-pairs all|near-occupied\n"
        "                             empty_leaf_pairs (default all)\n"
        "  --partition-weight count|near-field\n"
        "                             partition_weight (default count)\n"
        "  --replication-depth R      (default 3)\n"
        "  --imbalance-tolerance X    ParMETIS imbalance (default 0.10)\n"
        "  --softening E              Plummer softening length "
        "(default 0.04)\n"
        "  --near-softening-factor F  (default 0)\n"
        "  --m2l-op-count-cap C       (default 262144)\n"
        "  --label L                  run label in the output (default run)\n"
        "  --gradient-out-level L     level whose gradient --gradient-out\n"
        "                             writes and --gradient-ref compares\n"
        "  --gradient-out FILE        write the gradient at that level, by "
        "row\n"
        "  --gradient-ref FILE        compare the gradient at that level with "
        "FILE\n"
        "                             and print REPLAY_FIELD\n"
        "  --help\n",
        prog );
}

int main( int argc, char* argv[] )
{
    MPI_Init( &argc, &argv );
    Kokkos::initialize( argc, argv );
    {
        MPI_Comm comm = MPI_COMM_WORLD;
        int rank, nprocs;
        MPI_Comm_rank( comm, &rank );
        MPI_Comm_size( comm, &nprocs );

        Canopy::FmmConfig cfg;
        cfg.ncrit = 64;
        cfg.max_depth = 10;
        cfg.mac_theta = 0.3;
        double bbox_tol = 0.1;
        cfg.quantize_root_half_width = true;
        cfg.replication_depth = 3;
        cfg.imbalance_tolerance = 0.10;
        cfg.softening = 0.04;
        cfg.near_softening_factor = 0.0;
        cfg.m2l_op_count_cap = 262144;
        std::string label = "run";
        bool have_grad_level = false;
        int grad_level = 0;
        std::string grad_out, grad_ref;

        enum
        {
            OPT_NCRIT = 1000,
            OPT_MAX_DEPTH,
            OPT_MAC_THETA,
            OPT_BBOX_TOL,
            OPT_QUANTIZE,
            OPT_COMPLETE,
            OPT_POLICY,
            OPT_OCCUPANCY,
            OPT_REBAL_IMBALANCE,
            OPT_EMPTY_PAIRS,
            OPT_PARTITION_WEIGHT,
            OPT_REPL_DEPTH,
            OPT_IMBALANCE,
            OPT_SOFTENING,
            OPT_NEAR_SOFT,
            OPT_OP_CAP,
            OPT_LABEL,
            OPT_GRAD_LEVEL,
            OPT_GRAD_OUT,
            OPT_GRAD_REF,
            OPT_HELP
        };
        static const option long_opts[] = {
            { "ncrit", required_argument, nullptr, OPT_NCRIT },
            { "max-depth", required_argument, nullptr, OPT_MAX_DEPTH },
            { "mac-theta", required_argument, nullptr, OPT_MAC_THETA },
            { "bbox-tol", required_argument, nullptr, OPT_BBOX_TOL },
            { "quantize-root", required_argument, nullptr, OPT_QUANTIZE },
            { "complete-octants", required_argument, nullptr, OPT_COMPLETE },
            { "maintain-policy", required_argument, nullptr, OPT_POLICY },
            { "max-leaf-occupancy-factor", required_argument, nullptr,
              OPT_OCCUPANCY },
            { "rebalance-imbalance-tolerance", required_argument, nullptr,
              OPT_REBAL_IMBALANCE },
            { "empty-leaf-pairs", required_argument, nullptr, OPT_EMPTY_PAIRS },
            { "partition-weight", required_argument, nullptr,
              OPT_PARTITION_WEIGHT },
            { "replication-depth", required_argument, nullptr, OPT_REPL_DEPTH },
            { "imbalance-tolerance", required_argument, nullptr,
              OPT_IMBALANCE },
            { "softening", required_argument, nullptr, OPT_SOFTENING },
            { "near-softening-factor", required_argument, nullptr,
              OPT_NEAR_SOFT },
            { "m2l-op-count-cap", required_argument, nullptr, OPT_OP_CAP },
            { "label", required_argument, nullptr, OPT_LABEL },
            { "gradient-out-level", required_argument, nullptr,
              OPT_GRAD_LEVEL },
            { "gradient-out", required_argument, nullptr, OPT_GRAD_OUT },
            { "gradient-ref", required_argument, nullptr, OPT_GRAD_REF },
            { "help", no_argument, nullptr, OPT_HELP },
            { nullptr, 0, nullptr, 0 } };
        int opt;
        bool bad = false, help = false;
        while ( ( opt = getopt_long( argc, argv, "", long_opts, nullptr ) ) !=
                -1 )
        {
            switch ( opt )
            {
            case OPT_NCRIT: cfg.ncrit = std::atoi( optarg ); break;
            case OPT_MAX_DEPTH: cfg.max_depth = std::atoi( optarg ); break;
            case OPT_MAC_THETA: cfg.mac_theta = std::atof( optarg ); break;
            case OPT_BBOX_TOL: bbox_tol = std::atof( optarg ); break;
            case OPT_QUANTIZE:
                cfg.quantize_root_half_width = std::atoi( optarg ) != 0;
                break;
            case OPT_COMPLETE:
                cfg.complete_octants = std::atoi( optarg ) != 0;
                break;
            case OPT_POLICY:
                if ( std::strcmp( optarg, "exact" ) == 0 )
                    cfg.maintain_policy = Canopy::MaintainPolicy::ExactTopology;
                else if ( std::strcmp( optarg, "admissible" ) == 0 )
                    cfg.maintain_policy =
                        Canopy::MaintainPolicy::AdmissibleTopology;
                else
                    bad = true;
                break;
            case OPT_OCCUPANCY:
                cfg.max_leaf_occupancy_factor = std::atof( optarg );
                break;
            case OPT_REBAL_IMBALANCE:
                cfg.rebalance_imbalance_tolerance = std::atof( optarg );
                break;
            case OPT_EMPTY_PAIRS:
                if ( std::strcmp( optarg, "all" ) == 0 )
                    cfg.empty_leaf_pairs = Canopy::EmptyLeafPairs::All;
                else if ( std::strcmp( optarg, "near-occupied" ) == 0 )
                    cfg.empty_leaf_pairs = Canopy::EmptyLeafPairs::NearOccupied;
                else
                    bad = true;
                break;
            case OPT_PARTITION_WEIGHT:
                if ( std::strcmp( optarg, "count" ) == 0 )
                    cfg.partition_weight =
                        Canopy::PartitionWeight::ParticleCount;
                else if ( std::strcmp( optarg, "near-field" ) == 0 )
                    cfg.partition_weight =
                        Canopy::PartitionWeight::NearFieldWork;
                else
                {
                    if ( rank == 0 )
                        std::fprintf( stderr,
                                      "maintain_replay: --partition-weight: "
                                      "unknown value '%s' (count|near-field)\n",
                                      optarg );
                    bad = true;
                }
                break;
            case OPT_REPL_DEPTH:
                cfg.replication_depth = std::atoi( optarg );
                break;
            case OPT_IMBALANCE:
                cfg.imbalance_tolerance = std::atof( optarg );
                break;
            case OPT_SOFTENING: cfg.softening = std::atof( optarg ); break;
            case OPT_NEAR_SOFT:
                cfg.near_softening_factor = std::atof( optarg );
                break;
            case OPT_OP_CAP: cfg.m2l_op_count_cap = std::atoi( optarg ); break;
            case OPT_LABEL: label = optarg; break;
            case OPT_GRAD_LEVEL:
                have_grad_level = true;
                grad_level = std::atoi( optarg );
                break;
            case OPT_GRAD_OUT: grad_out = optarg; break;
            case OPT_GRAD_REF: grad_ref = optarg; break;
            case OPT_HELP: help = true; break;
            default: bad = true; break;
            }
        }
        // The level and at least one of the files go together.
        if ( have_grad_level != ( !grad_out.empty() || !grad_ref.empty() ) )
            bad = true;
        if ( help || bad || optind != argc - 1 )
        {
            if ( rank == 0 )
                print_usage( argv[0] );
            Kokkos::finalize();
            MPI_Finalize();
            return help ? 0 : 1;
        }
        const std::string dir = argv[optind];
        cfg.xmin_tol = cfg.xmax_tol = bbox_tol;
        cfg.ymin_tol = cfg.ymax_tol = bbox_tol;
        cfg.zmin_tol = cfg.zmax_tol = bbox_tol;

        const auto levels = list_levels( dir );
        if ( levels.size() < 2 )
            fail( comm, "need at least two positions_<level>.f64 in " + dir );
        const long long n_total = file_rows( levels[0].second );
        if ( n_total <= 0 )
            fail( comm, "bad file size: " + levels[0].second );
        for ( const auto& lv : levels )
            if ( file_rows( lv.second ) != n_total )
                fail( comm, "row count differs: " + lv.second );
        if ( have_grad_level &&
             std::none_of( levels.begin(), levels.end(),
                           [&]( const auto& lv ) {
                               return lv.first == grad_level;
                           } ) )
            fail( comm, "--gradient-out-level " +
                            std::to_string( grad_level ) + " is not in " +
                            dir );

        if ( rank == 0 )
        {
            std::printf(
                "REPLAY_CONFIG run=%s np=%d N=%lld levels=%zu first=%d "
                "last=%d dir=%s basis=cartesian_taylor P=%d ncomps=%d "
                "ncrit=%d max_depth=%d theta=%g bbox_tol=%g "
                "quantize_root=%d complete_octants=%d tree_balance=off "
                "maintain_policy=%s max_leaf_occupancy_factor=%g "
                "rebalance_imbalance_tolerance=%g empty_leaf_pairs=%s "
                "partition_weight=%s replication_depth=%d "
                "imbalance_tolerance=%g softening=%g "
                "near_softening_factor=%g m2l_op_count_cap=%d "
                "exec_space=%s\n",
                label.c_str(), nprocs, n_total, levels.size(),
                levels.front().first, levels.back().first, dir.c_str(),
                P_ORDER, N_COMPS, cfg.ncrit, cfg.max_depth, cfg.mac_theta,
                bbox_tol, int( cfg.quantize_root_half_width ),
                int( cfg.complete_octants ),
                cfg.maintain_policy == Canopy::MaintainPolicy::AdmissibleTopology
                    ? "admissible"
                    : "exact",
                cfg.max_leaf_occupancy_factor,
                cfg.rebalance_imbalance_tolerance,
                cfg.empty_leaf_pairs == Canopy::EmptyLeafPairs::NearOccupied
                    ? "near-occupied"
                    : "all",
                cfg.partition_weight == Canopy::PartitionWeight::NearFieldWork
                    ? "near-field"
                    : "count",
                cfg.replication_depth,
                cfg.imbalance_tolerance, cfg.softening,
                cfg.near_softening_factor, cfg.m2l_op_count_cap,
                ExecutionSpace::name() );
            std::fflush( stdout );
        }

        // The timer tables are collectives: switch them off on every rank.
        Canopy::Profiling::set_reporting( false );

        // First level: this rank's contiguous slice of rows.
        const long long i_begin = rank * n_total / nprocs;
        const long long i_end = ( rank + 1 ) * n_total / nprocs;
        const int n_local0 = static_cast<int>( i_end - i_begin );
        AoSoA_ht init_h( "init_h", n_local0 );
        {
            std::vector<double> xyz;
            if ( !read_rows( levels[0].second, i_begin, i_end, xyz ) )
                fail( comm, "read failed: " + levels[0].second );
            auto hp = Cabana::slice<Position>( init_h );
            auto hq = Cabana::slice<Charge>( init_h );
            auto hr = Cabana::slice<Row>( init_h );
            std::mt19937 gen( 1234 );
            std::uniform_real_distribution<double> q_dist( -1.0, 1.0 );
            for ( long long g = 0; g < i_end; g++ )
            {
                double q[N_COMPS];
                for ( int c = 0; c < N_COMPS; c++ )
                    q[c] = q_dist( gen );
                if ( g < i_begin )
                    continue;
                const int i = static_cast<int>( g - i_begin );
                for ( int d = 0; d < 3; d++ )
                    hp( i, d ) = xyz[3 * i + d];
                for ( int c = 0; c < N_COMPS; c++ )
                    hq( i, c ) = q[c];
                hr( i ) = static_cast<int>( g );
            }
        }
        AoSoA_t particles( "particles", n_local0 );
        Cabana::deep_copy( particles, init_h );

        Solver_t solver( comm, cfg );
        auto ctx_base = [&]( const char* state ) {
            char buf[256];
            std::snprintf( buf, sizeof( buf ), "run=%s np=%d state=%s",
                           label.c_str(), nprocs, state );
            return std::string( buf );
        };
        auto ctx = [&]( const char* state, int level ) {
            return ctx_base( state ) + " level=" + std::to_string( level );
        };
        auto solve = [&]() {
            solver.template solve<Position, Charge>( particles, true );
        };
        // Collective: every rank calls it.
        auto print_report = [&]( const char* tag, int level ) {
            const Report& r = solver.last_maintenance();
            const int ilb = solver.downward().interaction_list_build_count();
            // M2L pairs, P2P pairs, fallback total, range guard, count cap.
            long long pairs[5] = {
                0, 0, solver.downward().total_fallback_pair_count(),
                solver.downward().m2l_n_fallback_pairs_range_guard(),
                solver.downward().m2l_n_fallback_pairs_count_cap() };
            for ( const auto& kv :
                  solver.comm_plan().m2l_plan().interaction_lists )
                pairs[0] += static_cast<long long>( kv.second.size() );
            for ( const auto& kv : solver.comm_plan().p2p_plan().neighbor_lists )
                pairs[1] += static_cast<long long>( kv.second.size() );
            long long g_pairs[5] = { 0, 0, 0, 0, 0 };
            long long g_min[5] = { 0, 0, 0, 0, 0 };
            MPI_Reduce( pairs, g_pairs, 5, MPI_LONG_LONG, MPI_SUM, 0, comm );
            MPI_Reduce( pairs, g_min, 5, MPI_LONG_LONG, MPI_MIN, 0, comm );
            for ( int k = 2; k < 5; k++ )
                if ( g_min[k] < 0 )
                    g_pairs[k] = -1;
            if ( rank == 0 )
            {
                std::printf( "%s level=%d action=%s reason=%s keys_changed=%lld "
                             "strays=%lld max_leaf=%d imbalance=%.4f cells=%d "
                             "leaves=%d empty_leaves=%d ilist_builds=%d "
                             "m2l_pairs=%lld p2p_pairs=%lld m2l_fallback=%lld "
                             "fb_range=%lld fb_cap=%lld outside_live=%lld "
                             "pruned_leaves=%d\n",
                             tag, level, action_name( r.action ),
                             reason_name( r.reason ), r.keys_changed, r.strays,
                             r.max_leaf_count, r.rank_imbalance, r.num_cells,
                             r.num_leaves, r.num_empty_leaves, ilb, g_pairs[0],
                             g_pairs[1], g_pairs[2], g_pairs[3], g_pairs[4],
                             r.occupied_outside_live, r.num_pruned_leaves );
                std::fflush( stdout );
            }
        };

        // Collective: every rank calls it after every solve.
        auto gradient_io = [&]( int level ) {
            if ( !have_grad_level || level != grad_level )
                return;
            const auto grad =
                gather_gradient( comm, solver, particles, n_total );
            if ( rank != 0 )
                return;
            const std::size_t n_vals = grad.size();
            if ( !grad_out.empty() )
            {
                FILE* f = std::fopen( grad_out.c_str(), "wb" );
                const bool ok =
                    f && std::fwrite( grad.data(), sizeof( double ), n_vals,
                                      f ) == n_vals;
                if ( !f || std::fclose( f ) != 0 || !ok )
                    fail( comm, "write failed: " + grad_out );
                std::printf( "REPLAY_GRADIENT_OUT level=%d rows=%lld "
                             "file=%s\n",
                             level, n_total, grad_out.c_str() );
            }
            if ( !grad_ref.empty() )
            {
                struct stat st;
                if ( stat( grad_ref.c_str(), &st ) != 0 ||
                     static_cast<std::size_t>( st.st_size ) !=
                         n_vals * sizeof( double ) )
                    fail( comm, "missing, or not " +
                                    std::to_string( n_total ) +
                                    " gradient rows: " + grad_ref );
                std::vector<double> ref( n_vals );
                FILE* f = std::fopen( grad_ref.c_str(), "rb" );
                const bool ok =
                    f && std::fread( ref.data(), sizeof( double ), n_vals,
                                     f ) == n_vals;
                if ( f )
                    std::fclose( f );
                if ( !ok )
                    fail( comm, "read failed: " + grad_ref );
                double max_diff = 0.0, scale = 0.0;
                for ( long long g = 0; g < n_total; g++ )
                {
                    double d2 = 0.0, r2 = 0.0;
                    for ( int k = 0; k < GRAD_PER_ROW; k++ )
                    {
                        const std::size_t j = g * GRAD_PER_ROW + k;
                        const double d = grad[j] - ref[j];
                        d2 += d * d;
                        r2 += ref[j] * ref[j];
                    }
                    max_diff = std::max( max_diff, std::sqrt( d2 ) );
                    scale = std::max( scale, std::sqrt( r2 ) );
                }
                std::printf( "REPLAY_FIELD level=%d max_abs_diff=%.6e "
                             "field_scale=%.6e rel=%.6e\n",
                             level, max_diff, scale,
                             scale > 0.0 ? max_diff / scale : 0.0 );
            }
            std::fflush( stdout );
        };

        const int first = levels[0].first;
        measure( comm, ctx( "setup", first ), [&]() {
            solver.template setup<Position, Charge>( particles, n_local0 );
        } );
        measure( comm, ctx( "solve", first ), solve );
        print_report( "REPLAY_SETUP", first );
        gradient_io( first );

        std::vector<KeyStats> maintain_calls, solve_calls;
        std::vector<double> xyz;
        for ( std::size_t li = 1; li < levels.size(); li++ )
        {
            const int level = levels[li].first;
            if ( !read_rows( levels[li].second, 0, n_total, xyz ) )
                fail( comm, "read failed: " + levels[li].second );
            {
                const int n_local = solver.num_local_particles();
                auto h = Cabana::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), particles );
                auto hp = Cabana::slice<Position>( h );
                auto hr = Cabana::slice<Row>( h );
                for ( int i = 0; i < n_local; i++ )
                {
                    const long long g = hr( i );
                    for ( int d = 0; d < 3; d++ )
                        hp( i, d ) = xyz[3 * g + d];
                }
                Cabana::deep_copy( particles, h );
                Kokkos::fence();
            }
            maintain_calls.push_back(
                measure( comm, ctx( "maintain", level ), [&]() {
                    solver.template auto_maintain<Position, Charge>(
                        particles );
                } ) );
            solve_calls.push_back( measure( comm, ctx( "solve", level ), solve ) );
            print_report( "REPLAY", level );
            gradient_io( level );
        }

        if ( rank == 0 )
        {
            print_medians( ctx_base( "maintain" ), maintain_calls );
            print_medians( ctx_base( "solve" ), solve_calls );
            std::printf( "REPLAY_DONE run=%s np=%d\n", label.c_str(), nprocs );
            std::fflush( stdout );
        }
        Canopy::Profiling::set_reporting( true );
    }
    Kokkos::finalize();
    MPI_Finalize();
    return 0;
}
