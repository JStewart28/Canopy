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

// Particle draws, host copies and MPI gathers shared by the test stems.

#ifndef CANOPYTEST_COMMON_HPP
#define CANOPYTEST_COMMON_HPP

#include <Canopy_Helpers.hpp>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

namespace CanopyTest
{

// CANOPY_MAC_THETA overrides the MAC without rebuilding; default 0.5.
inline double get_test_mac_theta()
{
    if ( const char* s = std::getenv( "CANOPY_MAC_THETA" ) )
        return std::atof( s );
    return 0.5;
}

template <class AoSoA>
using HostAoSoA = Cabana::AoSoA<typename AoSoA::member_types, Kokkos::HostSpace>;

// Fills `particles` (resized to n) from a host buffer written by
// fill(host_aosoa, i) for each i in order.
template <class AoSoA, class Fill>
void fill_particles( AoSoA& particles, int n, Fill&& fill )
{
    HostAoSoA<AoSoA> h( "particles_h", n );
    for ( int i = 0; i < n; ++i )
        fill( h, i );
    particles.resize( n );
    Cabana::deep_copy( particles, h );
}

// Positions in [0, 1)^3: with probability 0.3 a particle is drawn from
// N(mean, 0.02) per axis, clamped to [0, 1]; otherwise uniformly.
template <int PosIdx, class AoSoA>
void generate_clustered_positions( AoSoA& particles, int n, unsigned seed,
                                   double mean = 0.1 )
{
    std::mt19937 gen( seed );
    std::uniform_real_distribution<double> uniform( 0.0, 1.0 );
    std::normal_distribution<double> clustered( mean, 0.02 );
    fill_particles( particles, n,
                    [&]( auto& h, int i )
                    {
                        auto x = Cabana::slice<PosIdx>( h );
                        const bool in_cluster = uniform( gen ) < 0.3;
                        for ( int d = 0; d < 3; ++d )
                            x( i, d ) =
                                in_cluster
                                    ? std::clamp( clustered( gen ), 0.0, 1.0 )
                                    : uniform( gen );
                    } );
}

// Positions uniform in [0, 1)^3 and NComps charges uniform in [q_lo, q_hi),
// drawn x, y, z, then the charges, per particle.
template <int PosIdx, int ChargeIdx, int NComps, class AoSoA>
void generate_uniform_charged( AoSoA& particles, int n, unsigned seed,
                               double q_lo, double q_hi )
{
    std::mt19937 gen( seed );
    std::uniform_real_distribution<double> pos_dist( 0.0, 1.0 );
    std::uniform_real_distribution<double> q_dist( q_lo, q_hi );
    fill_particles( particles, n,
                    [&]( auto& h, int i )
                    {
                        auto x = Cabana::slice<PosIdx>( h );
                        auto q = Cabana::slice<ChargeIdx>( h );
                        for ( int d = 0; d < 3; ++d )
                            x( i, d ) = pos_dist( gen );
                        for ( int c = 0; c < NComps; ++c )
                            q( i, c ) = q_dist( gen );
                    } );
}

// Geometry of the two-scale draw on [0, 1)^3: a dense cube (the blob) whose
// edge, 0.02, is shorter than a depth-5 cell, a sparse skirt about it so the
// cells beside the blob are occupied shallow leaves, and a uniform halo. At
// ncrit 8 the blob refines to depth 7-8 while the halo stops at depth 2-4.
constexpr double TWO_SCALE_BLOB_CENTER = 0.15;
constexpr double TWO_SCALE_BLOB_HALF_WIDTH = 0.01;
constexpr double TWO_SCALE_BLOB_FRACTION = 0.875;
constexpr double TWO_SCALE_SKIRT_HALF_WIDTH = 0.04;
constexpr double TWO_SCALE_SKIRT_FRACTION = 0.05;

// Two-scale positions and one charge in [0.1, 1.0] per particle, seeded
// 42 + 7919 * rank. ChargeIdx < 0 draws and discards the charge, so the
// position stream is the same with or without a charge member.
template <int PosIdx, int ChargeIdx, class AoSoA>
void generate_two_scale( AoSoA& particles, int n, int rank )
{
    std::mt19937 gen( 42 + rank * 7919 );
    std::uniform_real_distribution<double> halo_dist( 0.0, 1.0 );
    std::uniform_real_distribution<double> blob_dist(
        TWO_SCALE_BLOB_CENTER - TWO_SCALE_BLOB_HALF_WIDTH,
        TWO_SCALE_BLOB_CENTER + TWO_SCALE_BLOB_HALF_WIDTH );
    std::uniform_real_distribution<double> skirt_dist(
        TWO_SCALE_BLOB_CENTER - TWO_SCALE_SKIRT_HALF_WIDTH,
        TWO_SCALE_BLOB_CENTER + TWO_SCALE_SKIRT_HALF_WIDTH );
    std::uniform_real_distribution<double> q_dist( 0.1, 1.0 );
    const int num_blob = static_cast<int>( TWO_SCALE_BLOB_FRACTION * n );
    const int num_skirt = static_cast<int>( TWO_SCALE_SKIRT_FRACTION * n );
    fill_particles( particles, n,
                    [&]( auto& h, int i )
                    {
                        auto x = Cabana::slice<PosIdx>( h );
                        auto& dist = i < num_blob               ? blob_dist
                                     : i < num_blob + num_skirt ? skirt_dist
                                                                : halo_dist;
                        for ( int d = 0; d < 3; ++d )
                            x( i, d ) = dist( gen );
                        const double q = q_dist( gen );
                        if constexpr ( ChargeIdx >= 0 )
                            Cabana::slice<ChargeIdx>( h )( i, 0 ) = q;
                    } );
}

// Row-major host copy of the first n entries of a rank-1 or rank-2 slice
// (n x extent(2) for rank 2). n < 0 copies the whole slice.
template <class Slice>
std::vector<typename Slice::value_type> to_host_vector( const Slice& s,
                                                        int n = -1 )
{
    auto h = Canopy::create_mirror_view_and_copy( Kokkos::HostSpace(), s );
    if ( n < 0 )
        n = static_cast<int>( h.extent( 0 ) );
    if constexpr ( Slice::rank == 1 )
        return std::vector<typename Slice::value_type>( h.data(),
                                                        h.data() + n );
    else
    {
        const int w = static_cast<int>( h.extent( 1 ) );
        std::vector<typename Slice::value_type> out( std::size_t( n ) * w );
        for ( int i = 0; i < n; ++i )
            for ( int j = 0; j < w; ++j )
                out[std::size_t( i ) * w + j] = h( i, j );
        return out;
    }
}

template <class T>
MPI_Datatype mpi_type()
{
    if constexpr ( std::is_same_v<T, double> )
        return MPI_DOUBLE;
    else if constexpr ( std::is_same_v<T, float> )
        return MPI_FLOAT;
    else if constexpr ( std::is_same_v<T, int> )
        return MPI_INT;
    else if constexpr ( std::is_same_v<T, long long> )
        return MPI_LONG_LONG;
    else if constexpr ( std::is_same_v<T, std::uint64_t> )
        return MPI_UINT64_T;
    else
        static_assert( sizeof( T ) == 0, "mpi_type: unsupported type" );
}

// Every rank's `local`, concatenated in rank order, on `root`; empty on the
// other ranks.
template <class T>
std::vector<T> gatherv_to_root( const std::vector<T>& local,
                                MPI_Comm comm = MPI_COMM_WORLD, int root = 0 )
{
    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );
    const int n = static_cast<int>( local.size() );
    std::vector<int> counts( nprocs ), displs( nprocs, 0 );
    MPI_Gather( &n, 1, MPI_INT, counts.data(), 1, MPI_INT, root, comm );
    std::vector<T> out;
    if ( rank == root )
    {
        for ( int r = 1; r < nprocs; ++r )
            displs[r] = displs[r - 1] + counts[r - 1];
        out.resize( displs[nprocs - 1] + counts[nprocs - 1] );
    }
    MPI_Gatherv( local.data(), n, mpi_type<T>(), out.data(), counts.data(),
                 displs.data(), mpi_type<T>(), root, comm );
    return out;
}

// Every rank's `local`, concatenated in rank order, on every rank.
template <class T>
std::vector<T> allgatherv( const std::vector<T>& local,
                           MPI_Comm comm = MPI_COMM_WORLD )
{
    int nprocs;
    MPI_Comm_size( comm, &nprocs );
    const int n = static_cast<int>( local.size() );
    std::vector<int> counts( nprocs ), displs( nprocs, 0 );
    MPI_Allgather( &n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm );
    for ( int r = 1; r < nprocs; ++r )
        displs[r] = displs[r - 1] + counts[r - 1];
    std::vector<T> out( displs[nprocs - 1] + counts[nprocs - 1] );
    MPI_Allgatherv( local.data(), n, mpi_type<T>(), out.data(), counts.data(),
                    displs.data(), mpi_type<T>(), comm );
    return out;
}

} // namespace CanopyTest

#endif // CANOPYTEST_COMMON_HPP
