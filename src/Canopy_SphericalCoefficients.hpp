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

#ifndef CANOPY_SPHERICAL_COEFFICIENTS_HPP
#define CANOPY_SPHERICAL_COEFFICIENTS_HPP

#include <Kokkos_Complex.hpp>
#include <Kokkos_Core.hpp>

#include <cstdint>

namespace Canopy
{

// ============================================================================
// SphericalCoefficients — storage and indexing helpers for FMM expansion
// coefficients M_{n,m} and L_{n,m}.
//
// For real-sourced kernels (Laplace, gravity) in this code's Ynm
// convention (Y_{n,-m} = conj(Y_{n,m})), the coefficients satisfy
//   M_{n,-m} = conj(M_{n,m})
// so only m >= 0 is stored, in a triangular layout per cell:
//   idx(n, m) = n*(n+1)/2 + m     for m = 0, 1, ..., n
//
// Coefficients for all cells are stored in a single 2D Kokkos::View:
//   coeffs(cell_index, coeff_index)
// This gives coalesced access when cell_index is the slow dimension
// and team threads cooperate over coeff_index.
// ============================================================================

// Stored coefficients per cell at order p.
KOKKOS_INLINE_FUNCTION
constexpr int num_coeffs_symmetric( int p )
{
    return ( p + 1 ) * ( p + 2 ) / 2;
}

// Valid range: 0 <= m <= n <= p
KOKKOS_INLINE_FUNCTION
constexpr int coeff_index( int n, int m ) { return n * ( n + 1 ) / 2 + m; }

// M_{n,m} for any m, with M_{n,-|m|} = conj(M_{n,|m|}). Out-of-range
// queries (|m| > n or n > max_order) return zero.
template <class Scalar, class View>
KOKKOS_INLINE_FUNCTION Kokkos::complex<Scalar>
get_coeff( const View& coeffs, int cell_idx, int n, int m, int max_order )
{
    using complex = Kokkos::complex<Scalar>;

    if ( n < 0 || n > max_order )
        return complex( 0.0, 0.0 );

    const int abs_m = ( m < 0 ) ? -m : m;
    if ( abs_m > n )
        return complex( 0.0, 0.0 );

    const complex val = coeffs( cell_idx, coeff_index( n, abs_m ) );

    if ( m >= 0 )
        return val;

    return complex( val.real(), -val.imag() );
}

// Greengard/Rokhlin normalization A_{n,m} = (-1)^n / sqrt((n-m)! * (n+m)!)
// for |m| <= n, zero otherwise. build_A_coefficients() tabulates it.
template <class Scalar>
KOKKOS_INLINE_FUNCTION Scalar A_coeff( int n, int m )
{
    const int abs_m = ( m < 0 ) ? -m : m;
    if ( abs_m > n )
        return 0.0;

    // tgamma gives device-callable factorials.
    const Scalar num_fact =
        Kokkos::tgamma( static_cast<Scalar>( n - abs_m + 1 ) );
    const Scalar den_fact =
        Kokkos::tgamma( static_cast<Scalar>( n + abs_m + 1 ) );

    const Scalar sign = ( n % 2 == 0 ) ? 1.0 : -1.0;
    return sign / Kokkos::sqrt( num_fact * den_fact );
}

// A_{n,m} for all -n <= m <= n, n <= max_order, indexed by a_index().
template <class Scalar, class MemorySpace>
Kokkos::View<Scalar*, MemorySpace> build_A_coefficients( int max_order )
{
    const int num_entries = ( max_order + 1 ) * ( max_order + 1 );
    Kokkos::View<Scalar*, MemorySpace> A( "A_coeffs", num_entries );
    auto h_A = Kokkos::create_mirror_view( A );

    for ( int n = 0; n <= max_order; n++ )
    {
        for ( int m = -n; m <= n; m++ )
        {
            h_A( n * n + n + m ) = A_coeff<Scalar>( n, m );
        }
    }

    Kokkos::deep_copy( A, h_A );
    return A;
}

// Index into the A-coefficient table, valid for -n <= m <= n.
KOKKOS_INLINE_FUNCTION
constexpr int a_index( int n, int m ) { return n * n + n + m; }

} // namespace Canopy

#endif // CANOPY_SPHERICAL_COEFFICIENTS_HPP
