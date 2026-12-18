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

// Multi-step solve harness pieces shared by tstLaplaceSolve and
// tstCartesianTaylorSolve: a global particle set sliced per rank, the
// symplectic-Euler step, the GlobalId-ordered gather of the last-step state,
// the O(N^2) direct sum and the global-scale field deviation.

#ifndef CANOPYTEST_SOLVE_HPP
#define CANOPYTEST_SOLVE_HPP

#include "CanopyTest_Common.hpp"

#include <Canopy_Solver.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace CanopyTest
{

// A global set of n particles: per particle x, y, z uniform on
// [pos_lo, pos_hi), then ncomps charges uniform on [q_lo, q_hi), from one
// mt19937 seeded with `seed`. pos is 3 * n, chg is ncomps * n.
struct GlobalSet
{
    std::vector<double> pos;
    std::vector<double> chg;
};

inline GlobalSet draw_global_set( int n, int ncomps, unsigned seed,
                                  double pos_lo, double pos_hi, double q_lo,
                                  double q_hi )
{
    GlobalSet g{ std::vector<double>( 3 * n ),
                 std::vector<double>( ncomps * n ) };
    std::mt19937 gen( seed );
    std::uniform_real_distribution<double> pos_dist( pos_lo, pos_hi );
    std::uniform_real_distribution<double> q_dist( q_lo, q_hi );
    for ( int i = 0; i < n; i++ )
    {
        for ( int d = 0; d < 3; d++ )
            g.pos[3 * i + d] = pos_dist( gen );
        for ( int c = 0; c < ncomps; c++ )
            g.chg[ncomps * i + c] = q_dist( gen );
    }
    return g;
}

// Fills `particles` with this rank's contiguous slice
// [rank * N / nprocs, (rank + 1) * N / nprocs) of `g`, at zero velocity and
// with GlobalId the global index. Returns the local count.
template <int PosIdx, int ChargeIdx, int VelIdx, int GidIdx, class AoSoA>
int fill_rank_slice( AoSoA& particles, const GlobalSet& g,
                     MPI_Comm comm = MPI_COMM_WORLD )
{
    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );
    const int n_total = static_cast<int>( g.pos.size() / 3 );
    const int ncomps = static_cast<int>( g.chg.size() ) / n_total;
    const int i_begin = rank * n_total / nprocs;
    const int n_local = ( rank + 1 ) * n_total / nprocs - i_begin;
    fill_particles( particles, n_local,
                    [&]( auto& h, int i )
                    {
                        auto x = Cabana::slice<PosIdx>( h );
                        auto q = Cabana::slice<ChargeIdx>( h );
                        auto v = Cabana::slice<VelIdx>( h );
                        const int gi = i_begin + i;
                        for ( int d = 0; d < 3; d++ )
                        {
                            x( i, d ) = g.pos[3 * gi + d];
                            v( i, d ) = 0.0;
                        }
                        for ( int c = 0; c < ncomps; c++ )
                            q( i, c ) = g.chg[ncomps * gi + c];
                        Cabana::slice<GidIdx>( h )( i ) = gi;
                    } );
    return n_local;
}

// The FmmConfig both solve harnesses start from: 0.1 bounding-box and ncrit
// tolerances and a 0.05 imbalance tolerance.
inline Canopy::FmmConfig solve_config( int ncrit, int max_depth,
                                       int replication_depth,
                                       double mac_theta, double softening )
{
    Canopy::FmmConfig cfg;
    cfg.ncrit = ncrit;
    cfg.max_depth = max_depth;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = replication_depth;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = mac_theta;
    cfg.softening = softening;
    return cfg;
}

// Symplectic Euler on component 0's gradient, on device:
// v += dt * grad;  x += dt * v.
template <int PosIdx, int VelIdx, class ExecutionSpace, class AoSoA,
          class Solver>
void kick_drift( AoSoA& particles, const Solver& solver, double dt )
{
    auto positions = Cabana::slice<PosIdx>( particles );
    auto velocities = Cabana::slice<VelIdx>( particles );
    auto grad = solver.gradient();
    Kokkos::parallel_for(
        "CanopyTest::kick_drift",
        Kokkos::RangePolicy<ExecutionSpace>( 0, solver.num_local_particles() ),
        KOKKOS_LAMBDA( int i ) {
            for ( int d = 0; d < 3; d++ )
            {
                velocities( i, d ) += dt * grad( i, 0, d );
                positions( i, d ) += dt * velocities( i, d );
            }
        } );
    Kokkos::fence();
}

// The last-step global state on rank 0, in GlobalId order; empty and
// `valid == false` on every other rank. With NComps charge components per
// particle: pos 3 * n, chg and pot NComps * n, grad 3 * NComps * n.
struct GatheredState
{
    bool valid = false;
    std::string err;
    int n = 0;
    std::vector<double> pos;
    std::vector<double> chg;
    std::vector<double> pot;
    std::vector<double> grad;
};

// Row-major host copy of the first n rows of a rank-2 or rank-3 View.
template <class View>
std::vector<double> view_to_host_vector( const View& v, int n )
{
    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), v );
    const int w1 = static_cast<int>( h.extent( 1 ) );
    const int w2 = View::rank == 3 ? static_cast<int>( h.extent( 2 ) ) : 1;
    std::vector<double> out( std::size_t( n ) * w1 * w2 );
    for ( int i = 0; i < n; i++ )
        for ( int c = 0; c < w1; c++ )
            for ( int d = 0; d < w2; d++ )
            {
                if constexpr ( View::rank == 3 )
                    out[( std::size_t( i ) * w1 + c ) * w2 + d] = h( i, c, d );
                else
                    out[std::size_t( i ) * w1 + c] = h( i, c );
            }
    return out;
}

// Gathers every rank's positions, charges, potential and gradient to rank 0
// and reorders them by GlobalId into a set of n_total. Particles pair across
// rank counts by GlobalId alone: migration scrambles the local ordering and
// the solve moves the particles. Collective.
template <int PosIdx, int ChargeIdx, int GidIdx, class Solver, class AoSoA>
GatheredState gather_by_global_id( const Solver& solver,
                                   const AoSoA& particles, int n_total )
{
    const int n_local = solver.num_local_particles();
    const auto pos = gatherv_to_root(
        to_host_vector( Cabana::slice<PosIdx>( particles ), n_local ) );
    const auto chg = gatherv_to_root(
        to_host_vector( Cabana::slice<ChargeIdx>( particles ), n_local ) );
    const auto gid = gatherv_to_root(
        to_host_vector( Cabana::slice<GidIdx>( particles ), n_local ) );
    const auto pot =
        gatherv_to_root( view_to_host_vector( solver.potential(), n_local ) );
    const auto grad =
        gatherv_to_root( view_to_host_vector( solver.gradient(), n_local ) );

    GatheredState gs;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank != 0 )
        return gs;

    const int nc = static_cast<int>( solver.potential().extent( 1 ) );
    const int total = static_cast<int>( gid.size() );
    gs.n = n_total;
    gs.pos.assign( 3 * n_total, 0.0 );
    gs.chg.assign( nc * n_total, 0.0 );
    gs.pot.assign( nc * n_total, 0.0 );
    gs.grad.assign( 3 * nc * n_total, 0.0 );
    std::vector<int> seen( n_total, 0 );
    std::ostringstream err;
    if ( total != n_total )
        err << "gathered " << total << " particles, expected " << n_total
            << "; ";
    for ( int i = 0; i < total && err.str().empty(); i++ )
    {
        const int g = gid[i];
        if ( g < 0 || g >= n_total )
        {
            err << "GlobalId " << g << " out of range; ";
            break;
        }
        if ( seen[g]++ )
        {
            err << "GlobalId " << g << " appears twice; ";
            break;
        }
        for ( int d = 0; d < 3; d++ )
            gs.pos[3 * g + d] = pos[3 * i + d];
        for ( int c = 0; c < nc; c++ )
        {
            gs.chg[nc * g + c] = chg[nc * i + c];
            gs.pot[nc * g + c] = pot[nc * i + c];
            for ( int d = 0; d < 3; d++ )
                gs.grad[3 * ( nc * g + c ) + d] = grad[3 * ( nc * i + c ) + d];
        }
    }
    for ( int g = 0; g < n_total && err.str().empty(); g++ )
        if ( seen[g] != 1 )
        {
            err << "GlobalId " << g << " missing from gathered set; ";
            break;
        }
    gs.err = err.str();
    gs.valid = gs.err.empty();
    return gs;
}

// Brute-force O(N^2) field over the gathered state, b = softening^2 (0 for
// the unsoftened kernel):
//
//   phi_i      =  sum_{j != i} q_j (r^2 + b)^{-1/2}
//   grad phi_i = -sum_{j != i} q_j d (r^2 + b)^{-3/2},   d = x_i - x_j
//
// The distance work is done once per (i, j), with the component loop inside.
template <int NComps>
void direct_sum( const GatheredState& gs, double b,
                 std::vector<double>& bf_pot, std::vector<double>& bf_grad )
{
    const int n = gs.n;
    bf_pot.assign( NComps * n, 0.0 );
    bf_grad.assign( 3 * NComps * n, 0.0 );
    for ( int i = 0; i < n; i++ )
    {
        double phi[NComps] = { 0.0 };
        double gx[NComps] = { 0.0 };
        double gy[NComps] = { 0.0 };
        double gz[NComps] = { 0.0 };
        for ( int j = 0; j < n; j++ )
        {
            if ( j == i )
                continue;
            const double dx = gs.pos[3 * i + 0] - gs.pos[3 * j + 0];
            const double dy = gs.pos[3 * i + 1] - gs.pos[3 * j + 1];
            const double dz = gs.pos[3 * i + 2] - gs.pos[3 * j + 2];
            const double inv_r =
                1.0 / std::sqrt( dx * dx + dy * dy + dz * dz + b );
            const double inv_r3 = inv_r * inv_r * inv_r;
            for ( int c = 0; c < NComps; c++ )
            {
                const double qj = gs.chg[NComps * j + c];
                phi[c] += qj * inv_r;
                gx[c] -= qj * dx * inv_r3;
                gy[c] -= qj * dy * inv_r3;
                gz[c] -= qj * dz * inv_r3;
            }
        }
        for ( int c = 0; c < NComps; c++ )
        {
            bf_pot[NComps * i + c] = phi[c];
            bf_grad[3 * ( NComps * i + c ) + 0] = gx[c];
            bf_grad[3 * ( NComps * i + c ) + 1] = gy[c];
            bf_grad[3 * ( NComps * i + c ) + 2] = gz[c];
        }
    }
}

// The worst deviation of (pot, grad) from (ref_pot, ref_grad), normalized by
// GLOBAL scales taken from the reference: max |phi| and the maximum gradient
// magnitude over the whole set. Never a per-particle relative error: the
// gradient components pass through zero by cancellation wherever a
// particle's neighbours pull against each other, so a per-particle ratio
// there would measure that cancellation rather than accuracy. Fails the
// calling test if either scale is not positive.
struct FieldDeviation
{
    double pot_scale = 0.0;
    double grad_scale = 0.0;
    double max_pot_dev = 0.0;
    double max_grad_dev = 0.0;
};

inline FieldDeviation field_deviation( const std::vector<double>& pot,
                                       const std::vector<double>& grad,
                                       const std::vector<double>& ref_pot,
                                       const std::vector<double>& ref_grad )
{
    FieldDeviation f;
    const std::size_t m = ref_pot.size();
    for ( std::size_t i = 0; i < m; i++ )
    {
        f.pot_scale = std::max( f.pot_scale, std::abs( ref_pot[i] ) );
        const double* g = &ref_grad[3 * i];
        f.grad_scale = std::max(
            f.grad_scale, std::sqrt( g[0] * g[0] + g[1] * g[1] + g[2] * g[2] ) );
    }
    EXPECT_GT( f.pot_scale, 0.0 );
    EXPECT_GT( f.grad_scale, 0.0 );
    for ( std::size_t i = 0; i < m; i++ )
    {
        f.max_pot_dev = std::max( f.max_pot_dev,
                                  std::abs( pot[i] - ref_pot[i] ) / f.pot_scale );
        const double dx = grad[3 * i + 0] - ref_grad[3 * i + 0];
        const double dy = grad[3 * i + 1] - ref_grad[3 * i + 1];
        const double dz = grad[3 * i + 2] - ref_grad[3 * i + 2];
        f.max_grad_dev =
            std::max( f.max_grad_dev,
                      std::sqrt( dx * dx + dy * dy + dz * dz ) / f.grad_scale );
    }
    return f;
}

} // namespace CanopyTest

#endif // CANOPYTEST_SOLVE_HPP
