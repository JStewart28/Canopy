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

#include "Canopy_LaplaceKernel.hpp"
#include "Canopy_SphericalCoefficients.hpp"

#include <Kokkos_Complex.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

using namespace Canopy;

namespace LaplaceTest
{

static constexpr int P_ORDER = 6;
using Kernel = LaplaceKernel<double, P_ORDER>;
using complex = Kokkos::complex<double>;
using CoeffView2D = Kokkos::View<complex**, TEST_MEMSPACE>;
using CoeffView3D = Kokkos::View<complex***, TEST_MEMSPACE>;
using ScalarView1D = Kokkos::View<double*, TEST_MEMSPACE>;
using ScalarView2D = Kokkos::View<double**, TEST_MEMSPACE>;
using AuxTables = Kernel::aux_tables_type<TEST_MEMSPACE>;

// Every operator here takes cell half-widths. A width of 1 makes the
// scale-normalized coefficients (M/w^{n+1}, L w^n) equal the physical ones,
// so the closed-form expectations below hold as written.
static constexpr double UNIT_W = 1.0;

inline AuxTables make_aux( int a_order )
{
    AuxTables aux;
    aux.A_table = build_A_coefficients<double, TEST_MEMSPACE>( a_order );
    return aux;
}

// A random particle cloud, x, y, z, q drawn per particle in that order.
struct Cloud
{
    std::vector<double> x, y, z, q;
};

inline Cloud make_cloud( std::mt19937& gen, int n, double hw, double q_lo,
                         double q_hi )
{
    std::uniform_real_distribution<double> pos_dist( -hw, hw );
    std::uniform_real_distribution<double> q_dist( q_lo, q_hi );
    Cloud c{ std::vector<double>( n ), std::vector<double>( n ),
             std::vector<double>( n ), std::vector<double>( n ) };
    for ( int i = 0; i < n; i++ )
    {
        c.x[i] = pos_dist( gen );
        c.y[i] = pos_dist( gen );
        c.z[i] = pos_dist( gen );
        c.q[i] = q_dist( gen );
    }
    return c;
}

// Device P2M of the cloud into cell 0 of a (1, num_coeffs, 1) view, with
// atomics over a RangePolicy.
inline CoeffView3D p2m( const Cloud& c, double w )
{
    const int n = static_cast<int>( c.x.size() );
    Kokkos::View<double* [4], TEST_MEMSPACE> d( "cloud", n );
    auto h = Kokkos::create_mirror_view( d );
    for ( int i = 0; i < n; i++ )
    {
        h( i, 0 ) = c.x[i];
        h( i, 1 ) = c.y[i];
        h( i, 2 ) = c.z[i];
        h( i, 3 ) = c.q[i];
    }
    Kokkos::deep_copy( d, h );

    CoeffView3D M( "M", 1, Kernel::num_coeffs_per_cell, 1 );
    Kokkos::parallel_for(
        "P2M", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, n ),
        KOKKOS_LAMBDA( int p ) {
            double charges[1] = { d( p, 3 ) };
            auto M_out = Kokkos::subview( M, 0, Kokkos::ALL, Kokkos::ALL );
            Kernel::p2m_contribution( charges, d( p, 0 ), d( p, 1 ), d( p, 2 ),
                                      w, M_out );
        } );
    Kokkos::fence();
    return M;
}

// Host reference P2M, M_{n,m} = sum_p q_p rho^n Y_{n,-m}(theta, phi), with
// every particle offset by `shift`.
inline std::vector<complex> host_p2m( const Cloud& c, const double shift[3] )
{
    std::vector<complex> M( Kernel::num_coeffs_per_cell, complex( 0.0, 0.0 ) );
    for ( std::size_t p = 0; p < c.x.size(); p++ )
    {
        const double dx = c.x[p] + shift[0];
        const double dy = c.y[p] + shift[1];
        const double dz = c.z[p] + shift[2];
        const double rho = std::sqrt( dx * dx + dy * dy + dz * dz );
        const double theta = ( rho > 0.0 ) ? std::acos( dz / rho ) : 0.0;
        const double phi = std::atan2( dy, dx );

        double rho_n = 1.0;
        for ( int n = 0; n <= P_ORDER; n++ )
        {
            for ( int m = 0; m <= n; m++ )
                M[coeff_index( n, m )] +=
                    c.q[p] * rho_n * Ynm<double>( n, -m, theta, phi );
            rho_n *= rho;
        }
    }
    return M;
}

// Largest per-coefficient relative error of got(idx) against ref[idx]
// (absolute where |ref| <= 1e-14).
template <class HostView>
double max_rel_err( const HostView& got, const std::vector<complex>& ref )
{
    double max_err = 0.0;
    for ( int idx = 0; idx < Kernel::num_coeffs_per_cell; idx++ )
    {
        const double abs_err = Kokkos::abs( got( idx ) - ref[idx] );
        const double ref_mag = Kokkos::abs( ref[idx] );
        max_err = std::fmax( max_err, ( ref_mag > 1e-14 ) ? abs_err / ref_mag
                                                          : abs_err );
    }
    return max_err;
}

// Direct potential sum_i q_i / |x - s_i|.
inline double direct_phi( const Cloud& c, double x, double y, double z )
{
    double phi = 0.0;
    for ( std::size_t i = 0; i < c.x.size(); i++ )
    {
        const double rx = x - c.x[i];
        const double ry = y - c.y[i];
        const double rz = z - c.z[i];
        phi += c.q[i] / std::sqrt( rx * rx + ry * ry + rz * rz );
    }
    return phi;
}

// M2L of cell 0 of M into a fresh local view; (dx,dy,dz) is source center
// minus target center.
inline CoeffView3D m2l( const CoeffView3D& M, double dx, double dy, double dz,
                        double w_src, double w_tgt, const AuxTables& aux )
{
    CoeffView3D L( "L", 1, Kernel::num_coeffs_per_cell, 1 );
    using team_policy = Kokkos::TeamPolicy<TEST_EXECSPACE>;
    Kokkos::parallel_for(
        "M2L", team_policy( 1, Kokkos::AUTO ),
        KOKKOS_LAMBDA( const typename team_policy::member_type& team ) {
            auto L_out = Kokkos::subview( L, 0, Kokkos::ALL, Kokkos::ALL );
            Kernel::m2l_translate( team, M, 0, dx, dy, dz, w_src, w_tgt, aux,
                                   L_out );
        } );
    Kokkos::fence();
    return L;
}

// L2P of cell 0 of L at offset (dx,dy,dz) from its center. Returns the
// potential; fills grad when it is given.
inline double l2p( const CoeffView3D& L, double dx, double dy, double dz,
                   double w, double* grad = nullptr )
{
    ScalarView1D phi_dev( "phi", 1 );
    ScalarView2D grad_dev( "grad", 1, 3 ); // (comp, dim)
    const bool want_grad = ( grad != nullptr );
    Kokkos::parallel_for(
        "L2P", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, 1 ),
        KOKKOS_LAMBDA( int ) {
            double phi_out[1];
            Kernel::l2p_evaluate( L, 0, dx, dy, dz, w, phi_out, grad_dev,
                                  want_grad );
            phi_dev( 0 ) = phi_out[0];
        } );
    Kokkos::fence();

    auto h_phi =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi_dev );
    if ( want_grad )
    {
        auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           grad_dev );
        for ( int d = 0; d < 3; d++ )
            grad[d] = h_grad( 0, d );
    }
    return h_phi( 0 );
}

} // namespace LaplaceTest

//---------------------------------------------------------------------------//
/**
 * Verify coeff_index(n,m) produces a dense, injective mapping into
 * [0, num_coeffs_per_cell) and that num_coeffs_symmetric matches the kernel
 * constant.
 */
TEST( LaplaceKernel, testCoeffIndexing )
{
    using namespace LaplaceTest;

    EXPECT_EQ( num_coeffs_symmetric( 0 ), 1 );
    EXPECT_EQ( num_coeffs_symmetric( 1 ), 3 );
    EXPECT_EQ( num_coeffs_symmetric( 2 ), 6 );
    EXPECT_EQ( num_coeffs_symmetric( P_ORDER ), Kernel::num_coeffs_per_cell );

    const int N = Kernel::num_coeffs_per_cell;
    std::vector<bool> seen( N, false );

    for ( int n = 0; n <= P_ORDER; n++ )
    {
        for ( int m = 0; m <= n; m++ )
        {
            const int idx = coeff_index( n, m );
            EXPECT_GE( idx, 0 )
                << "negative index at (" << n << "," << m << ")";
            EXPECT_LT( idx, N )
                << "out-of-range index at (" << n << "," << m << ")";
            EXPECT_FALSE( seen[idx] )
                << "duplicate index at (" << n << "," << m << ")";
            seen[idx] = true;
        }
    }

    for ( int i = 0; i < N; i++ )
        EXPECT_TRUE( seen[i] ) << "unused coefficient slot " << i;
}

//---------------------------------------------------------------------------//
/**
 * Verify A_{n,m} values at analytically-known points.
 *
 *   A_{0,0}  =  1 / sqrt(0! * 0!) = 1
 *   A_{1,0}  = -1 / sqrt(1! * 1!) = -1
 *   A_{1,1}  = -1 / sqrt(0! * 2!) = -1/sqrt(2)   (|m|=1 used)
 *   A_{1,-1} = same (formula uses |m|)
 *   Out-of-range (|m| > n) -> 0
 */
TEST( LaplaceKernel, testACoefficients )
{
    EXPECT_NEAR( A_coeff<double>( 0, 0 ), 1.0, 1e-14 );
    EXPECT_NEAR( A_coeff<double>( 1, 0 ), -1.0, 1e-14 );
    EXPECT_NEAR( A_coeff<double>( 1, 1 ), -1.0 / std::sqrt( 2.0 ), 1e-14 );
    EXPECT_NEAR( A_coeff<double>( 1, -1 ), -1.0 / std::sqrt( 2.0 ), 1e-14 );
    EXPECT_EQ( A_coeff<double>( 1, 2 ), 0.0 );
}

//---------------------------------------------------------------------------//
/**
 * Verify Y_{n,m} on the z-axis (theta = 0).
 *
 * At theta = 0, cos(theta) = 1. The associated Legendre polynomial
 * P_n^m(1) = 0 for m > 0 and P_n^0(1) = 1. The normalization factor
 * sqrt((n-0)!/(n+0)!) = 1, so Y_{n,0}(0, phi) = 1 and Y_{n,m}(0, phi) = 0
 * for m != 0.
 */
TEST( LaplaceKernel, testYnmOnZAxis )
{
    using namespace LaplaceTest;

    const double theta = 0.0;
    const double phi = 0.0;

    for ( int n = 0; n <= P_ORDER; n++ )
    {
        complex y0 = Ynm<double>( n, 0, theta, phi );
        EXPECT_NEAR( y0.real(), 1.0, 1e-12 ) << "Y_{" << n << ",0} real";
        EXPECT_NEAR( y0.imag(), 0.0, 1e-12 ) << "Y_{" << n << ",0} imag";

        for ( int m = 1; m <= n; m++ )
        {
            complex yp = Ynm<double>( n, m, theta, phi );
            EXPECT_NEAR( yp.real(), 0.0, 1e-12 )
                << "Y_{" << n << "," << m << "} real";
            EXPECT_NEAR( yp.imag(), 0.0, 1e-12 )
                << "Y_{" << n << "," << m << "} imag";

            complex yn = Ynm<double>( n, -m, theta, phi );
            EXPECT_NEAR( yn.real(), 0.0, 1e-12 )
                << "Y_{" << n << "," << -m << "} real";
            EXPECT_NEAR( yn.imag(), 0.0, 1e-12 )
                << "Y_{" << n << "," << -m << "} imag";
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * P2M for a single particle on the z-axis has a closed-form result.
 *
 * Particle at (0, 0, dz) relative to the cell center:
 *   rho = dz, theta = 0, phi = 0
 *   Y_{n,-m}(0, phi) = 1 if m=0, else 0
 *
 * So:  M_{n,0} = q * dz^n   and   M_{n,m} = 0  for m > 0.
 */
void testP2MSingleParticleOnAxis()
{
    using namespace LaplaceTest;

    const double q = 2.5;
    const double dz = 0.7;

    auto h_M = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),
        p2m( Cloud{ { 0.0 }, { 0.0 }, { dz }, { q } }, UNIT_W ) );

    double rho_n = 1.0;
    for ( int n = 0; n <= P_ORDER; n++ )
    {
        EXPECT_NEAR( h_M( 0, coeff_index( n, 0 ), 0 ).real(), q * rho_n, 1e-12 )
            << "M_{" << n << ",0} real, n=" << n;
        EXPECT_NEAR( h_M( 0, coeff_index( n, 0 ), 0 ).imag(), 0.0, 1e-12 )
            << "M_{" << n << ",0} imag, n=" << n;

        for ( int m = 1; m <= n; m++ )
        {
            EXPECT_NEAR( h_M( 0, coeff_index( n, m ), 0 ).real(), 0.0, 1e-12 )
                << "M_{" << n << "," << m << "} real";
            EXPECT_NEAR( h_M( 0, coeff_index( n, m ), 0 ).imag(), 0.0, 1e-12 )
                << "M_{" << n << "," << m << "} imag";
        }

        rho_n *= dz;
    }
}
TEST( LaplaceKernel, testP2MSingleParticleOnAxis )
{
    testP2MSingleParticleOnAxis();
}

//---------------------------------------------------------------------------//
/**
 * P2M reference comparison for a random particle cloud.
 *
 * Compute P2M with the device kernel (atomics over RangePolicy) and compare
 * to a CPU reference that applies the same formula serially.
 */
void testP2MRefComparison()
{
    using namespace LaplaceTest;

    const int N_PARTICLES = 200;
    const double CELL_HALF_WIDTH = 0.5;

    std::mt19937 gen( 1234 );
    const auto cloud =
        make_cloud( gen, N_PARTICLES, CELL_HALF_WIDTH, -2.0, 2.0 );

    auto h_M = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    p2m( cloud, UNIT_W ) );

    const double zero[3] = { 0.0, 0.0, 0.0 };
    const double err = max_rel_err(
        Kokkos::subview( h_M, 0, Kokkos::ALL, 0 ), host_p2m( cloud, zero ) );

    EXPECT_LT( err, 1e-10 )
        << "P2M device result deviates from CPU reference; "
           "max relative error = "
        << err;
}
TEST( LaplaceKernel, testP2MRefComparison ) { testP2MRefComparison(); }

//---------------------------------------------------------------------------//
/**
 * M2M translation exactness: P2M-to-child + M2M == direct P2M-to-parent.
 *
 * Per the Greengard M2M theorem, translating a multipole computed at a child
 * center to a parent center gives the same coefficients as a direct P2M at
 * the parent center.
 */
void testM2MTranslationVsDirectP2M()
{
    using namespace LaplaceTest;

    const double tx = 0.25, ty = 0.15, tz = -0.10;
    const double child_hw = 0.25;
    const int N_PARTICLES = 50;

    std::mt19937 gen( 5678 );
    const auto cloud = make_cloud( gen, N_PARTICLES, child_hw, -1.0, 1.0 );

    // CPU reference: direct P2M to parent center
    const double t[3] = { tx, ty, tz };
    const auto M_direct = host_p2m( cloud, t );

    // P2M into child (3D view: 1 cell x num_coeffs x 1 comp)
    const auto M_child = p2m( cloud, UNIT_W );

    // A-coefficient table
    auto aux = make_aux( P_ORDER );

    // M2M translate child (cell 0) into parent (2D output: num_coeffs x 1)
    CoeffView2D M_parent( "M_parent", Kernel::num_coeffs_per_cell, 1 );

    using team_policy = Kokkos::TeamPolicy<TEST_EXECSPACE>;
    Kokkos::parallel_for(
        "M2M_translate", team_policy( 1, Kokkos::AUTO ),
        KOKKOS_LAMBDA( const typename team_policy::member_type& team ) {
            Kernel::m2m_translate( team, M_child, 0, tx, ty, tz, UNIT_W,
                                   UNIT_W, aux, M_parent );
        } );
    Kokkos::fence();

    auto h_M_parent =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), M_parent );
    const double err =
        max_rel_err( Kokkos::subview( h_M_parent, Kokkos::ALL, 0 ), M_direct );

    EXPECT_LT( err, 1e-10 )
        << "P2M+M2M deviates from direct P2M to parent; "
           "max relative error = "
        << err;
}
TEST( LaplaceKernel, testM2MTranslationVsDirectP2M )
{
    testM2MTranslationVsDirectP2M();
}

//---------------------------------------------------------------------------//
/**
 * Verify get_coeff negative-m symmetry:
 *   get_coeff(n, -m) == conj(get_coeff(n, m))   for m > 0
 */
TEST( LaplaceKernel, testGetCoeffSymmetry )
{
    using namespace LaplaceTest;

    const int N = Kernel::num_coeffs_per_cell;
    Kokkos::View<complex**, Kokkos::HostSpace> h_coeffs( "coeffs", 1, N );
    std::mt19937 gen( 42 );
    std::uniform_real_distribution<double> d( -1.0, 1.0 );
    for ( int i = 0; i < N; i++ )
        h_coeffs( 0, i ) = complex( d( gen ), d( gen ) );

    for ( int n = 0; n <= P_ORDER; n++ )
    {
        for ( int m = 1; m <= n; m++ )
        {
            const complex pos_m =
                get_coeff<double>( h_coeffs, 0, n, m, P_ORDER );
            const complex neg_m =
                get_coeff<double>( h_coeffs, 0, n, -m, P_ORDER );
            EXPECT_NEAR( neg_m.real(), pos_m.real(), 1e-15 )
                << "symmetry real  n=" << n << " m=" << m;
            EXPECT_NEAR( neg_m.imag(), -pos_m.imag(), 1e-15 )
                << "symmetry imag  n=" << n << " m=" << m;
        }
    }
}

//---------------------------------------------------------------------------//
/**
 * M2L correctness: P2M at source + M2L + L2P matches direct 1/r sum.
 *
 * Source particles are randomly distributed within a box at the origin.
 * The target cell is 5 units away along x. The observation point is
 * slightly off-center inside the target cell. At P=6 with a 5:0.4 separation
 * ratio the FMM truncation error is O((0.4/5)^7) ~ 2e-8.
 */
void testM2LThenL2P()
{
    using namespace LaplaceTest;

    const int N_PARTICLES = 50;
    const double src_hw = 0.4;
    const double sep = 5.0; // target cell center along x

    std::mt19937 gen( 2345 );
    const auto src = make_cloud( gen, N_PARTICLES, src_hw, -1.0, 1.0 );

    // Observation point relative to target cell center
    const double test_dx = 0.12, test_dy = -0.08, test_dz = 0.05;

    const double phi_direct =
        direct_phi( src, sep + test_dx, test_dy, test_dz );

    // A table must cover orders up to 2*P for M2L (accesses A_{n+j, m-k})
    auto aux = make_aux( 2 * P_ORDER );

    // M2L: translation vector = source_center - target_center =
    // (0,0,0)-(sep,0,0)
    const auto L =
        m2l( p2m( src, UNIT_W ), -sep, 0.0, 0.0, UNIT_W, UNIT_W, aux );

    const double phi_fmm = l2p( L, test_dx, test_dy, test_dz, UNIT_W );

    const double abs_err = std::abs( phi_fmm - phi_direct );
    const double ref_mag = std::abs( phi_direct );
    const double rel_err = ( ref_mag > 1e-14 ) ? abs_err / ref_mag : abs_err;

    EXPECT_LT( rel_err, 1e-6 ) << "M2L+L2P deviates from direct sum; "
                                  "relative error = "
                               << rel_err << "  phi_fmm=" << phi_fmm
                               << "  phi_direct=" << phi_direct;
}
TEST( LaplaceKernel, testM2LThenL2P ) { testM2LThenL2P(); }

//---------------------------------------------------------------------------//
/**
 * L2L translation correctness: P2M + M2L to parent + L2L to child + L2P
 * matches the direct 1/r sum at the same observation point.
 *
 * Source at origin, parent target at (5,0,0), child center at (5.25,0,0).
 * L2L is exact for finite expansions; any error is purely from P truncation.
 */
void testL2LTranslation()
{
    using namespace LaplaceTest;

    const int N_PARTICLES = 50;
    const double src_hw = 0.4;
    const double sep = 5.0;          // parent cell center along x
    const double child_off_x = 0.25; // child center relative to parent

    std::mt19937 gen( 3456 );
    const auto src = make_cloud( gen, N_PARTICLES, src_hw, -1.0, 1.0 );

    // Observation point relative to child cell center
    const double test_dx = 0.05, test_dy = 0.03, test_dz = -0.04;

    // Direct potential at global position (sep + child_off_x + test_dx, ...)
    const double phi_direct =
        direct_phi( src, sep + child_off_x + test_dx, test_dy, test_dz );

    auto aux = make_aux( 2 * P_ORDER );

    // M2L into parent local (cell 0)
    const auto L_parent =
        m2l( p2m( src, UNIT_W ), -sep, 0.0, 0.0, UNIT_W, UNIT_W, aux );

    // L2L: translate parent local (at sep,0,0) to child local (at
    // sep+child_off_x,0,0) translation = child_center - parent_center =
    // (child_off_x, 0, 0)
    CoeffView3D L_child( "L_child", 1, Kernel::num_coeffs_per_cell, 1 );

    using team_policy = Kokkos::TeamPolicy<TEST_EXECSPACE>;
    Kokkos::parallel_for(
        "L2L", team_policy( 1, Kokkos::AUTO ),
        KOKKOS_LAMBDA( const typename team_policy::member_type& team ) {
            auto L_out =
                Kokkos::subview( L_child, 0, Kokkos::ALL, Kokkos::ALL );
            Kernel::l2l_translate( team, L_parent, 0, child_off_x, 0.0, 0.0,
                                   UNIT_W, UNIT_W, aux, L_out );
        } );
    Kokkos::fence();

    // L2P at child observation point
    const double phi_fmm = l2p( L_child, test_dx, test_dy, test_dz, UNIT_W );

    const double abs_err = std::abs( phi_fmm - phi_direct );
    const double ref_mag = std::abs( phi_direct );
    const double rel_err = ( ref_mag > 1e-14 ) ? abs_err / ref_mag : abs_err;

    EXPECT_LT( rel_err, 1e-6 ) << "P2M+M2L+L2L+L2P deviates from direct sum; "
                                  "relative error = "
                               << rel_err << "  phi_fmm=" << phi_fmm
                               << "  phi_direct=" << phi_direct;
}
TEST( LaplaceKernel, testL2LTranslation ) { testL2LTranslation(); }

//---------------------------------------------------------------------------//
/**
 * L2P gradient check against analytical 1/r gradient.
 *
 * A single particle at the source cell center contributes only M_{0,0}=q
 * (all higher multipoles vanish because rho=0). After M2L the local expansion
 * at the target cell represents the Coulomb field up to P-truncation, so the
 * L2P gradient must match -q*r/r^3 to that truncation.
 */
void testL2PGradient()
{
    using namespace LaplaceTest;

    const double q_charge = 1.5;
    const double sep = 6.0; // target cell center at (sep, 0, 0)

    // Observation point relative to target cell center
    const double test_dx = 0.10, test_dy = 0.06, test_dz = -0.04;

    // P2M: single particle at source cell center (rho=0, only M_{0,0} nonzero)
    const auto M =
        p2m( Cloud{ { 0.0 }, { 0.0 }, { 0.0 }, { q_charge } }, UNIT_W );

    auto aux = make_aux( 2 * P_ORDER );
    const auto L = m2l( M, -sep, 0.0, 0.0, UNIT_W, UNIT_W, aux );

    double grad[3];
    const double phi = l2p( L, test_dx, test_dy, test_dz, UNIT_W, grad );

    // Analytical: source at (0,0,0), obs at (sep+test_dx, test_dy, test_dz)
    const double rx = sep + test_dx, ry = test_dy, rz = test_dz;
    const double r = std::sqrt( rx * rx + ry * ry + rz * rz );
    const double phi_analytic = q_charge / r;
    const double grad_analytic[3] = { -q_charge * rx / ( r * r * r ),
                                      -q_charge * ry / ( r * r * r ),
                                      -q_charge * rz / ( r * r * r ) };

    // Potential tolerance: FMM truncation ~ O((0/sep)^7) = 0 for point at
    // origin, but residual from P-truncation of the expansion is ~1e-12; use
    // 1e-8.
    EXPECT_NEAR( phi, phi_analytic, 1e-8 ) << "L2P potential mismatch";

    // Gradient tolerance: the gradient is analytic (canopy0 C11), so its error
    // is the P = 6 truncation of the local expansion's derivative,
    // 8.7512e-12 in x at this geometry (computed independently at 40 digits),
    // plus roundoff.
    const char* dim_name[3] = { "x", "y", "z" };
    for ( int d = 0; d < 3; d++ )
        EXPECT_NEAR( grad[d], grad_analytic[d], 1e-11 )
            << "L2P gradient mismatch in " << dim_name[d];
}
TEST( LaplaceKernel, testL2PGradient ) { testL2PGradient(); }

//---------------------------------------------------------------------------//
/**
 * The analytic L2P gradient agrees with central finite differences of the
 * L2P potential, to the finite differences' own accuracy.
 *
 *   fd2  second order, h = 1e-5 * w_self. Roundoff-dominated at this step
 *        (~eps S / h, S the scale of the summed terms), reaching ~3e-8
 *        relative where the gradient is small against the potential.
 *   fd4  fourth order, h = 1e-3 * w_self: truncation ~h^4 and roundoff
 *        ~eps S / h both far below fd2's error. Asserted at 1e-8.
 *
 * fd2's own error is measured as |fd2 - fd4|; the analytic gradient's
 * distance from fd2 must be no larger than that plus fd4's bound.
 *
 * Unlike the tests above this one uses real, unequal half-widths (source
 * 0.4, target 0.25) and an off-axis translation, so the L̄ = L w^n scaling
 * and every m of the ladder relations are exercised. The evaluation points
 * are the leaf center, a point on the leaf's z-axis (the theta = 0 pole) and
 * random points filling the leaf.
 */
void testL2PGradientAnalyticVsFD()
{
    using namespace LaplaceTest;

    const int N_SOURCES = 50;
    const double w_src = 0.4;
    const double w_tgt = 0.25;
    const double tx = 2.5, ty = 1.2, tz = -0.9; // target leaf center

    std::mt19937 gen( 4567 );
    const auto src = make_cloud( gen, N_SOURCES, w_src, -1.0, 1.0 );
    std::uniform_real_distribution<double> tgt_dist( -w_tgt, w_tgt );

    const int N_EVAL = 66;
    Kokkos::View<double* [3], TEST_MEMSPACE> d_x( "x_eval", N_EVAL );
    auto h_x = Kokkos::create_mirror_view( d_x );
    for ( int d = 0; d < 3; d++ )
        h_x( 0, d ) = 0.0;
    h_x( 1, 0 ) = 0.0;
    h_x( 1, 1 ) = 0.0;
    h_x( 1, 2 ) = 0.6 * w_tgt;
    for ( int i = 2; i < N_EVAL; i++ )
        for ( int d = 0; d < 3; d++ )
            h_x( i, d ) = tgt_dist( gen );
    Kokkos::deep_copy( d_x, h_x );

    auto aux = make_aux( 2 * P_ORDER );
    const auto L = m2l( p2m( src, w_src ), -tx, -ty, -tz, w_src, w_tgt, aux );

    Kokkos::View<double** [3], TEST_MEMSPACE> d_grad( "grad", N_EVAL, 1 );
    Kokkos::View<double* [3], TEST_MEMSPACE> d_grad_fd( "grad_fd", N_EVAL );
    Kokkos::View<double* [3], TEST_MEMSPACE> d_grad_fd4( "grad_fd4", N_EVAL );
    Kokkos::parallel_for(
        "L2P_grad", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, N_EVAL ),
        KOKKOS_LAMBDA( int i ) {
            double phi_out[1];
            auto g = Kokkos::subview( d_grad, i, Kokkos::ALL, Kokkos::ALL );
            Kernel::l2p_evaluate( L, 0, d_x( i, 0 ), d_x( i, 1 ), d_x( i, 2 ),
                                  w_tgt, phi_out, g, true );

            // phi at x + k h e_d.
            auto phi_at = [&]( int d, double k, double h )
            {
                double x[3] = { d_x( i, 0 ), d_x( i, 1 ), d_x( i, 2 ) };
                x[d] += k * h;
                double phi[1];
                Kernel::l2p_evaluate( L, 0, x[0], x[1], x[2], w_tgt, phi, g,
                                      false );
                return phi[0];
            };
            const double h2 = 1.0e-5 * w_tgt;
            const double h4 = 1.0e-3 * w_tgt;
            for ( int d = 0; d < 3; d++ )
            {
                d_grad_fd( i, d ) =
                    ( phi_at( d, 1.0, h2 ) - phi_at( d, -1.0, h2 ) ) /
                    ( 2.0 * h2 );
                d_grad_fd4( i, d ) =
                    ( -phi_at( d, 2.0, h4 ) + 8.0 * phi_at( d, 1.0, h4 ) -
                      8.0 * phi_at( d, -1.0, h4 ) + phi_at( d, -2.0, h4 ) ) /
                    ( 12.0 * h4 );
            }
        } );
    Kokkos::fence();

    auto h_grad =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_grad );
    auto h_grad_fd =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_grad_fd );
    auto h_grad_fd4 =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_grad_fd4 );

    // Relative errors, inf-norm of the difference over the 2-norm of the
    // direct-sum gradient at that point.
    const double FD4_TOL = 1.0e-8;
    for ( int i = 0; i < N_EVAL; i++ )
    {
        double g_dir[3] = { 0.0, 0.0, 0.0 };
        for ( int s_i = 0; s_i < N_SOURCES; s_i++ )
        {
            const double r[3] = { tx + h_x( i, 0 ) - src.x[s_i],
                                  ty + h_x( i, 1 ) - src.y[s_i],
                                  tz + h_x( i, 2 ) - src.z[s_i] };
            const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            const double inv_r3 = 1.0 / ( r2 * std::sqrt( r2 ) );
            for ( int d = 0; d < 3; d++ )
                g_dir[d] -= src.q[s_i] * r[d] * inv_r3;
        }
        const double g_mag = std::sqrt( g_dir[0] * g_dir[0] +
                                        g_dir[1] * g_dir[1] +
                                        g_dir[2] * g_dir[2] );
        double an_fd = 0.0, an_fd4 = 0.0, fd_fd4 = 0.0;
        for ( int d = 0; d < 3; d++ )
        {
            const double an = h_grad( i, 0, d );
            an_fd = std::fmax( an_fd, std::abs( an - h_grad_fd( i, d ) ) );
            an_fd4 = std::fmax( an_fd4, std::abs( an - h_grad_fd4( i, d ) ) );
            fd_fd4 = std::fmax(
                fd_fd4, std::abs( h_grad_fd( i, d ) - h_grad_fd4( i, d ) ) );
        }
        an_fd /= g_mag;
        an_fd4 /= g_mag;
        fd_fd4 /= g_mag;
        EXPECT_LT( an_fd4, FD4_TOL )
            << "analytic vs fourth-order FD gradient, point " << i;
        EXPECT_LE( an_fd, fd_fd4 + FD4_TOL )
            << "analytic gradient farther from fd2 than fd2's own error, "
               "point "
            << i;
    }
}
TEST( LaplaceKernel, testL2PGradientAnalyticVsFD )
{
    testL2PGradientAnalyticVsFD();
}

//---------------------------------------------------------------------------//

} // end namespace Test
