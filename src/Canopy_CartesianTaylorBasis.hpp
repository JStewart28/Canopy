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

#ifndef CANOPY_CARTESIAN_TAYLOR_BASIS_HPP
#define CANOPY_CARTESIAN_TAYLOR_BASIS_HPP

#include "Canopy_FarFieldContract.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

namespace Canopy
{
namespace CartesianTaylor
{

// ============================================================================
// Cartesian-Taylor far field, part one: the multi-index <-> flat slot map and
// the derivative ladder b_k = d^k phi for the softened kernel
//
//     phi(r) = ( |r|^2 + b )^{-1/2},     w = |r|^2 + b,     b > 0.
//
// Recurrences from canopy-questions.md: §1 radial ladder, §2 closed-form
// tensors through |k| = 3, §3 arbitrary-order multi-index recurrence.
//
// Conventions for this file:
//
//   r     The offset at which the derivatives are taken, length units. For
//         the M2L this is R = c_target - c_source (canopy-questions.md §4).
//   b     SOFTENING SQUARED (the quantity added to r^2), length^2; not eps.
//         b > 0 is a precondition; b <= 0 aborts.
//   b_k   RAW derivatives d^k phi, with NO 1/k! factor, units
//         length^{-1-|k|}. The factorials live in the moment (1/q!) and in
//         the L2P evaluation (1/p!).
//
// The FarField contract surface is Canopy::CartesianTaylorBasis below, built
// on these free functions.
// ============================================================================

//---------------------------------------------------------------------------//
// Multi-index total order: DEGREE-GRADED, then ASCENDING LEXICOGRAPHIC IN
// (kx, ky):
//
//     k < k'   iff   |k| < |k'|,
//              or    |k| == |k'| and (kx, ky) < (kx', ky') lexicographically
//                    ( kz = |k| - kx - ky is then determined ).
//
// Degree-graded is load-bearing: the M2L needs b_{p+q} out to |p+q| = 2p
// while the moments only run to |q| <= p, so the order-p slot table is a
// PREFIX of the order-2p slot table and one flat index is valid in both.
// It is also why slot() takes no order argument. The within-degree order is
// arbitrary.
//
// Degrees 0 through 2 come out as
//
//   slot 0                  : (0,0,0)
//   slots 1,  2,  3         : (0,0,1) (0,1,0) (1,0,0)
//   slots 4..9              : (0,0,2) (0,1,1) (0,2,0) (1,0,1) (1,1,0) (2,0,0)
//---------------------------------------------------------------------------//

//---------------------------------------------------------------------------//
// Number of multi-indices of degree STRICTLY LESS THAN n, i.e. C(n+2,3).
// This is the flat index of the first slot of degree n.
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION
constexpr int slot_degree_base( int n ) { return n * ( n + 1 ) * ( n + 2 ) / 6; }

//---------------------------------------------------------------------------//
// Total number of slots covering every |k| <= p, i.e. C(p+3,3). This is the
// length the caller must allocate for derivative_ladder()'s `out`.
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION
constexpr int num_slots( int p ) { return slot_degree_base( p + 1 ); }

//---------------------------------------------------------------------------//
// slot: multi-index -> flat index, under the total order stated above.
// Returns a value in [ slot_degree_base(|k|), slot_degree_base(|k|+1) ), and
// hence in [0, num_slots(p)) for every p >= |k|.
//
// Within degree n the kx-block starts at sum_{a<kx} (n - a + 1), which is
// kx*(n+1) - kx*(kx-1)/2, and ky indexes inside that block.
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION
constexpr int slot( int kx, int ky, int kz )
{
    const int n = kx + ky + kz;
    return slot_degree_base( n ) + kx * ( n + 1 ) - kx * ( kx - 1 ) / 2 + ky;
}

//---------------------------------------------------------------------------//
// inverse_slot: flat index s >= 0 -> multi-index k = (kx, ky, kz), the exact
// inverse of slot(). O(|k|) walks; |k| <= 2p is small, so no table is built.
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION
void inverse_slot( int s, int k[3] )
{
    int n = 0;
    while ( slot_degree_base( n + 1 ) <= s )
        ++n;

    const int d = s - slot_degree_base( n );

    // Largest kx whose block start is still <= d.
    int kx = 0;
    while ( kx < n &&
            ( kx + 1 ) * ( n + 1 ) - ( kx + 1 ) * kx / 2 <= d )
        ++kx;

    k[0] = kx;
    k[1] = d - ( kx * ( n + 1 ) - kx * ( kx - 1 ) / 2 );
    k[2] = n - k[0] - k[1];
}

//---------------------------------------------------------------------------//
// derivative_ladder: fill b_k(r; b) = d^k phi for every |k| <= max_order.
//
// canopy-questions.md §3, obtained by solving w d_i phi = -r_i phi order by
// order:
//
//   w * b_{k+e_i} = - r_i b_k
//                   - k_i b_{k-e_i}
//                   - 2 sum_j k_j r_j     b_{k+e_i-e_j}
//                   -   sum_j k_j (k_j-1) b_{k+e_i-2e_j}
//
// with e_i the unit multi-index in direction i. Terms with a negative
// component are skipped (their coefficient k_j or k_j(k_j-1) vanishes).
// Every term on the right sits at degree |k| or |k|-1, so one forward sweep
// in ascending degree fills the table in place. b enters only through w.
// Base case (§1): b_0 = w^{-1/2} = phi.
//
// In:  r[3]       offset, length units
//      b          softening SQUARED, length^2, b > 0 required
//      max_order  fill every |k| <= max_order; 2p for an M2L at order p
// Out: out[ 0 .. num_slots(max_order)-1 ], indexed by slot(), holding the
//      RAW derivative d^k phi.
//
// Host- and device-callable; allocates nothing.
//
// Conditioning: each step divides by w >= b and accumulates terms weighted
// by k_j(k_j-1), so error can grow with |k|. Re-run the finite-difference
// check at |k| = 2p in tests/tstCartesianTaylor.hpp if p is raised.
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION
void derivative_ladder( const double r[3], double b, int max_order,
                        double* out )
{
    if ( !( b > 0.0 ) )
        Kokkos::abort( "Canopy::CartesianTaylor::derivative_ladder: b "
                       "(softening SQUARED, the quantity added to r^2) must "
                       "be strictly positive." );

    const double w = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + b;
    const double inv_w = 1.0 / w;

    out[0] = 1.0 / Kokkos::sqrt( w );

    for ( int n = 0; n < max_order; ++n )
    {
        const int first = slot_degree_base( n + 1 );
        const int last = slot_degree_base( n + 2 );

        for ( int s = first; s < last; ++s )
        {
            int m[3];
            inverse_slot( s, m );

            // The direction the recurrence steps in. Any i with m_i > 0 gives
            // the same b_m; the lowest is taken so the sweep is deterministic.
            const int i = ( m[0] > 0 ) ? 0 : ( ( m[1] > 0 ) ? 1 : 2 );

            int k[3] = { m[0], m[1], m[2] };
            k[i] -= 1;

            // - r_i b_k
            double acc = -r[i] * out[slot( k[0], k[1], k[2] )];

            // - k_i b_{k-e_i}
            if ( k[i] > 0 )
            {
                int t[3] = { k[0], k[1], k[2] };
                t[i] -= 1;
                acc -= static_cast<double>( k[i] ) *
                       out[slot( t[0], t[1], t[2] )];
            }

            for ( int j = 0; j < 3; ++j )
            {
                // - 2 k_j r_j b_{k+e_i-e_j}
                if ( k[j] > 0 )
                {
                    int t[3] = { k[0], k[1], k[2] };
                    t[i] += 1;
                    t[j] -= 1;
                    acc -= 2.0 * static_cast<double>( k[j] ) * r[j] *
                           out[slot( t[0], t[1], t[2] )];
                }

                // - k_j (k_j - 1) b_{k+e_i-2e_j}
                if ( k[j] > 1 )
                {
                    int t[3] = { k[0], k[1], k[2] };
                    t[i] += 1;
                    t[j] -= 2;
                    acc -= static_cast<double>( k[j] * ( k[j] - 1 ) ) *
                           out[slot( t[0], t[1], t[2] )];
                }
            }

            out[s] = acc * inv_w;
        }
    }
}

} // namespace CartesianTaylor

// ============================================================================
// CartesianTaylorBasis -- the FarField contract surface.
//
// A real-coefficient Cartesian Taylor expansion of the SOFTENED (Plummer)
// kernel
//
//     phi(r) = ( |r|^2 + b )^{-1/2},      b = eps^2,
//
// carrying PHYSICAL, un-normalized coefficients. The solid-harmonic basis
// expands the harmonic 1/|r|; the softened kernel is not harmonic, so it
// needs this basis. b enters only through w = |R|^2 + b in the M2L's
// derivative ladder, so M2L is the only kernel-dependent operator.
//
// Conventions:
//
//   * WIDTHS. Every width parameter (w_self, w_child, w_parent, w_source,
//     w_target) is a HALF-WIDTH and is IGNORED. A softened kernel has no
//     scale invariance (b does not rescale with the cell), so there is no
//     width normalization to divide out.
//
//   * OFFSETS. dx, dy, dz per call site:
//
//       p2m_contribution   particle position - cell center      ( d )
//       m2m_translate      child center      - parent center    ( s )
//       m2l_translate      source center     - target center    ( -R )
//       l2l_translate      child center      - parent center    ( s )
//       l2p_evaluate       particle position - cell center      ( a )
//
//     The ladder wants R = c_target - c_source (canopy-questions.md §4), so
//     the M2L NEGATES what it is handed.
//
//   * MULTIPOLE. M(cell, slot(q), c) is the physical Taylor moment
//
//         M_q = sum_{j in cell} ( y_j - c_cell )^q / q! * s_{j,c}
//
//     with s_{j,c} particle j's component-c charge. Units
//     charge * length^{|q|}. The 1/q! is in the moment and nowhere else.
//
//   * LOCAL. L(cell, slot(p), comp_set_slot(c, 0)) is the physical Taylor
//     coefficient l_p of the potential about the cell center, so that
//
//         u(x) = sum_p ( x - c_cell )^p / p! * l_p .
//
//     Units charge * length^{-1-|p|}. The 1/p! is in the evaluation (l2p).
//     This is a physical potential, comparable to a direct softened sum.
//
//   * SCALAR. double only. The FP32 conditioning argument behind the
//     solid-harmonic width normalizations does not apply here.
// ============================================================================

template <class Scalar, int P_ORDER, int NComps = 1>
struct CartesianTaylorBasis
{
    static_assert( std::is_same<Scalar, double>::value,
                   "CartesianTaylorBasis: Scalar must be double" );

    static_assert( P_ORDER >= 0,
                   "CartesianTaylorBasis: P_ORDER is the Taylor order p and "
                   "must be non-negative" );

    using scalar_type = Scalar;

    // -----------------------------------------------------------------------
    // ONE REAL coefficient per slot, so coeff_type is the component scalar and
    // Canopy::detail::coeff_traits' primary template covers it (no
    // specialization for coalesced_view_exchange or the shared-cell
    // Allreduces). The identity is coeff_type() == +0.0.
    // -----------------------------------------------------------------------
    using coeff_type = Scalar;
    using component_scalar_type = Scalar;
    static constexpr int scalars_per_coeff = 1;

    static_assert( sizeof( coeff_type ) ==
                       scalars_per_coeff * sizeof( component_scalar_type ),
                   "CartesianTaylorBasis: coeff_type is not "
                   "scalars_per_coeff contiguous component_scalar_type, so "
                   "the MPI packing in coalesced_view_exchange and in the two "
                   "shared-cell reductions would transfer the wrong byte "
                   "count" );

    // The Taylor order p. The expansion carries every multi-index with
    // |q| <= p.
    static constexpr int max_order = P_ORDER;

    static constexpr int num_components = NComps;

    // C(p+3,3), the number of multi-indices with |q| <= p. Spelled through
    // num_slots, the function the slot map is built from, so a flat index from
    // slot() is in range by construction. Must stay constexpr: it drives the
    // M2L's unrolling and the scratch size.
    static constexpr int num_coeffs_per_cell =
        Canopy::CartesianTaylor::num_slots( P_ORDER );

    // The M2L operator is (num_coeffs_per_cell x m2l_num_src_coeffs); both axes
    // run over the same order-p multi-index set, so this equals
    // num_coeffs_per_cell by construction.
    static constexpr int m2l_num_src_coeffs =
        Canopy::CartesianTaylor::num_slots( P_ORDER );

    // One set: a Taylor local is one set of C(p+3,3) coefficients per
    // component. constexpr: it multiplies into m2l_scratch_bytes and into the
    // sweep's TeamVectorRange zero-fill bound.
    static constexpr int sets_per_component = 1;

    // Slots one cell's coefficient occupies in the locals view and in the M2L
    // accumulator: the locals view's third extent.
    static constexpr int num_comp_slots = NComps * sets_per_component;

    // (component, set) -> the locals view's third index. Component-major,
    // set-minor -- identical to DownwardSweep::shared_slot's factor, so the
    // shared-cell round trip puts a coefficient back in its own slot. Every
    // slot expression in this file goes through this function.
    KOKKOS_INLINE_FUNCTION
    static constexpr int comp_set_slot( int c, int s )
    {
        return c * sets_per_component + s;
    }

    // -----------------------------------------------------------------------
    // The M2L key contract. See Canopy::LaplaceKernel for the full statement
    // of what the five key integers are.
    // -----------------------------------------------------------------------

    // The |dd| range guard. Not a precision bound here: the operators are
    // physical and dd is not in the key. 6 matches the other bases, so the set
    // of pairs routed to the fallback path, and total_fallback_pair_count(),
    // stay comparable across bases.
    static constexpr int m2l_key_dd_max = 6;

    // TRUE: the operator is b_k(R) at the physical R, whose length is the
    // integer offset times the half-width at the deeper depth, so a level-blind
    // key would alias different operators. Consequence: set_root_half_width
    // clears the entire operator cache when the root half-width changes.
    static constexpr bool key_needs_level = true;

    // FALSE: the operator depends on R, fixed by (max_d, ii, jj, kk), and not
    // on dd, so canonicalize_key zeroes dd and such keys share one column.
    static constexpr bool key_needs_dd = false;

    // Canonical key (max_d, 0, ii, jj, kk). A template on the key type because
    // M2LKey is nested in DownwardSweep and cannot be named here. Device-
    // callable: the dense classify calls it on the device.
    template <class Key>
    KOKKOS_INLINE_FUNCTION static Key canonicalize_key( Key k )
    {
        k.dd = 0;
        return k;
    }

    // Bytes per operator column, the full (Nt x Ns) dense block; 800 at p = 2.
    static constexpr std::size_t bytes_per_key =
        static_cast<std::size_t>( num_coeffs_per_cell ) *
        static_cast<std::size_t>( m2l_num_src_coeffs ) * sizeof( coeff_type );

    // A pair refused an operator column takes m2l_translate at its physical
    // geometry, which this basis implements.
    static constexpr Canopy::M2LOverflow m2l_overflow_policy =
        Canopy::M2LOverflow::PerPairTranslate;

    // -----------------------------------------------------------------------
    // The M2L operator set: (num_coeffs_per_cell, m2l_num_src_coeffs,
    // n_unique_ops), LayoutLeft. An alias template because DownwardSweep
    // instantiates it at both its memory space and Kokkos::HostSpace.
    // -----------------------------------------------------------------------
    template <class MemorySpace>
    using m2l_operators_type =
        Kokkos::View<coeff_type***, Kokkos::LayoutLeft, MemorySpace>;

    // -----------------------------------------------------------------------
    // Auxiliary tables: no table, one scalar -- the kernel's b (softening
    // SQUARED, length^2).
    //
    // m2l_translate is a device operator whose signature carries no
    // M2LKernelParams, so aux is the only channel from build_aux_tables to it.
    // A sweep never handed an M2LKernelParams has softening = 0, hence b = 0,
    // which is why m2l_translate checks b > 0.
    //
    // Tabulating the slot arithmetic here is an unmeasured optimization,
    // tracked in README.md's "Future Optimizations".
    //
    // MemorySpace is unused; the struct stays trivially copyable for the
    // sweeps' by-value capture.
    // -----------------------------------------------------------------------
    template <class MemorySpace>
    struct aux_tables_type
    {
        // Softening SQUARED, length^2. Zero means "never set".
        double b = 0.0;
    };

    // `order` is unused: the ladder order comes from P_ORDER. Squares the
    // softening LENGTH eps into b. Does not reject eps <= 0, because setup
    // calls this for sweeps that never run an M2L; build_m2l_operators and
    // m2l_translate check b at the point of use.
    template <class MemorySpace>
    static aux_tables_type<MemorySpace>
    build_aux_tables( int order, const Canopy::M2LKernelParams& kernel_params )
    {
        (void)order;
        aux_tables_type<MemorySpace> aux;
        aux.b = kernel_params.softening * kernel_params.softening;
        return aux;
    }

    // The M2L team scratch viewed as a scalar array. Basis-internal: the sweep
    // hands the stages raw bytes sized by m2l_scratch_bytes.
    template <class ScratchSpace>
    using m2l_accumulator_type =
        Kokkos::View<scalar_type*, ScratchSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    // =======================================================================
    // M2L accumulator layout, shared by m2l_core and m2l_post_cell:
    //
    //   n_acc = num_coeffs_per_cell * NComps * sets_per_component
    //           contiguous scalar_type,
    //
    //   acc_slot(out_idx, c, s) = out_idx * num_comp_slots
    //                             + comp_set_slot(c, s)
    //
    // Coefficient-major, the same nesting as the locals view, so the flush is
    // a slot-for-slot walk and the component loop is stride-1 against
    // M_full(source_cell, q_slot, c).
    // =======================================================================
    KOKKOS_INLINE_FUNCTION
    static constexpr int acc_slot( int out_idx, int c, int s )
    {
        return out_idx * num_comp_slots + comp_set_slot( c, s );
    }

    // =======================================================================
    // m2l_scratch_bytes -- per-team M2L scratch: n_acc scalar_type.
    //
    // Must stay constexpr: the sweep assigns it to a constexpr size_t and
    // derives its zero-fill bound from it; a runtime value silently
    // deoptimizes the fused kernel. n_comps is always num_components.
    //
    // The sweep zero-fills the bytes; all-zero binary64 is +0.0, the
    // accumulator identity.
    // =======================================================================
    KOKKOS_INLINE_FUNCTION
    static constexpr std::size_t m2l_scratch_bytes( int n_comps )
    {
        return static_cast<std::size_t>( num_coeffs_per_cell ) *
               static_cast<std::size_t>( n_comps ) *
               static_cast<std::size_t>( sets_per_component ) *
               sizeof( scalar_type );
    }

    // =======================================================================
    // taylor_accumulate -- the multiply-accumulate of every operator here.
    //
    // Two statements on purpose: `acc += a * b` may be contracted to an FMA
    // under -ffp-contract=on, and host and device compilers may decide
    // differently. The statement boundary forbids contraction.
    // =======================================================================
    KOKKOS_INLINE_FUNCTION
    static void taylor_accumulate( Scalar& acc, Scalar a, Scalar b )
    {
        const Scalar prod = a * b;
        acc += prod;
    }

    // =======================================================================
    // taylor_monomials -- the Taylor shift table:
    //
    //     t[ slot(k) ] = dx^kx dy^ky dz^kz / ( kx! ky! kz! )     for |k| <= p
    //
    // The four kernel-blind operators contract it against a coefficient array:
    //
    //   P2M   M_q       += t[q] * charge                 ( d = y - c_cell )
    //   M2M   M^par_q   += sum_{q' <= q}  t[q-q'] M^ch_q'   ( s = c_ch - c_par )
    //   L2L   l^ch_p    += sum_{p' >= p}  t[p'-p] l^par_p'  ( s = c_ch - c_par )
    //   L2P   u          = sum_p          t[p]    l_p      ( a = x - c_cell )
    //
    // Built as an outer product of per-axis tables pf_a[j] = d_a^j / j!, each
    // a running product.
    // =======================================================================
    KOKKOS_INLINE_FUNCTION
    static void taylor_monomials( Scalar dx, Scalar dy, Scalar dz,
                                  Scalar ( &t )[num_coeffs_per_cell] )
    {
        Scalar pf[3][P_ORDER + 1];
        const Scalar d[3] = { dx, dy, dz };

        for ( int a = 0; a < 3; a++ )
        {
            pf[a][0] = static_cast<Scalar>( 1 );
            for ( int j = 1; j <= P_ORDER; j++ )
                pf[a][j] = pf[a][j - 1] * d[a] / static_cast<Scalar>( j );
        }

        for ( int s = 0; s < num_coeffs_per_cell; s++ )
        {
            int k[3];
            Canopy::CartesianTaylor::inverse_slot( s, k );
            t[s] = pf[0][k[0]] * pf[1][k[1]] * pf[2][k[2]];
        }
    }

    // =======================================================================
    // P2M:  M(slot(q), c) += d^q / q! * charge_c ,  d = particle - cell center
    //
    // canopy-questions.md §4. Kernel-blind; w_self is ignored. M_out is this
    // leaf's slice M_out(coeff_slot, comp_idx). ATOMIC: one thread per
    // particle, and many particles share a leaf.
    // =======================================================================
    template <class MSliceType>
    KOKKOS_INLINE_FUNCTION static void
    p2m_contribution( const Scalar ( &charges )[NComps], Scalar dx, Scalar dy,
                      Scalar dz, Scalar w_self, const MSliceType& M_out )
    {
        (void)w_self;

        Scalar t[num_coeffs_per_cell];
        taylor_monomials( dx, dy, dz, t );

        for ( int s = 0; s < num_coeffs_per_cell; s++ )
            for ( int c = 0; c < NComps; c++ )
            {
                const Scalar contrib = t[s] * charges[c];
                Kokkos::atomic_add( &M_out( s, c ), contrib );
            }
    }

    // =======================================================================
    // M2M:  M^par_q += sum_{q' <= q} s^{q-q'} / (q-q')! * M^ch_q' ,
    //                                            s = c_child - c_parent
    //
    // canopy-questions.md §4. Follows from
    // (y - c_par)^q / q! = sum_{q' <= q} (y - c_ch)^q' / q'! * s^{q-q'}/(q-q')!
    // summed over the child's particles, so it is exact for every q the parent
    // carries. Widths and aux are ignored. NON-ATOMIC: one team per parent
    // walks its children sequentially.
    // =======================================================================
    template <class TeamMember, class MView, class AuxType, class MParentType>
    KOKKOS_INLINE_FUNCTION static void
    m2m_translate( const TeamMember& team_member, const MView& M_full,
                   int child_cell, Scalar dx, Scalar dy, Scalar dz,
                   Scalar w_child, Scalar w_parent, const AuxType& aux,
                   const MParentType& M_parent_out )
    {
        (void)w_child;
        (void)w_parent;
        (void)aux;

        Scalar t[num_coeffs_per_cell];
        taylor_monomials( dx, dy, dz, t );

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange( team_member, num_coeffs_per_cell ),
            [&]( const int out_idx )
            {
                int q[3];
                Canopy::CartesianTaylor::inverse_slot( out_idx, q );

                for ( int c = 0; c < NComps; c++ )
                {
                    Scalar acc = static_cast<Scalar>( 0 );

                    // q' <= q componentwise, so |q - q'| <= P_ORDER.
                    for ( int ax = 0; ax <= q[0]; ax++ )
                        for ( int ay = 0; ay <= q[1]; ay++ )
                            for ( int az = 0; az <= q[2]; az++ )
                            {
                                const int src =
                                    Canopy::CartesianTaylor::slot( ax, ay,
                                                                   az );
                                const int sh =
                                    Canopy::CartesianTaylor::slot(
                                        q[0] - ax, q[1] - ay, q[2] - az );
                                taylor_accumulate(
                                    acc, t[sh],
                                    M_full( child_cell, src, c ) );
                            }

                    M_parent_out( out_idx, c ) += acc;
                }
            } );
    }

    // =======================================================================
    // THE M2L OPERATOR. build_m2l_operators, m2l_translate and the host
    // references in tests/tstCartesianTaylor.hpp all obtain operator values
    // from m2l_operator_block, so fused and fallback paths agree exactly.
    // =======================================================================

    // The ladder order the M2L needs: the operator reads b_{p+q} and both
    // multi-indices run to degree P_ORDER, so |p+q| reaches 2*P_ORDER. A
    // ladder one degree short does not fault -- it reads a slot belonging to
    // some other multi-index -- it silently produces a wrong operator.
    static constexpr int m2l_ladder_order = 2 * P_ORDER;

    // C(2p+3,3). Under the degree-graded order the order-p slot table is a
    // prefix of this one, so a q_slot is the same integer in both.
    static constexpr int m2l_ladder_slots =
        Canopy::CartesianTaylor::num_slots( m2l_ladder_order );

    // Entries in one dense (Nt x Ns) operator block.
    static constexpr int m2l_op_entries =
        num_coeffs_per_cell * m2l_num_src_coeffs;

    // Target-slot-major, matching m2l_operators_type's (target, source) axes.
    KOKKOS_INLINE_FUNCTION
    static constexpr int m2l_op_index( int p_slot, int q_slot )
    {
        return p_slot * m2l_num_src_coeffs + q_slot;
    }

    // =======================================================================
    // m2l_operator_block -- the M2L operator:
    //
    //   op[ m2l_op_index( slot(p), slot(q) ) ] = (-1)^{|q|} b_{p+q}(R)
    //
    // so that l_p^A = sum_q op(p,q) M_q^B (canopy-questions.md §4).
    //
    //   * The (-1)^{|q|} is here: phi(R - d) = sum_q (-d)^q/q! d^q phi(R), and
    //     M_q carries d^q/q! with a PLUS sign. Dropping it leaves an expansion
    //     that still converges, to the wrong field.
    //   * The 1/q! is NOT here: b_k are raw derivatives and the factorial is in
    //     the moment.
    //
    // In:  R[3]  R = c_target - c_source, length units. Both callers receive
    //            source minus target and NEGATE it before calling. phi is
    //            even, so b_k(-R) = (-1)^{|k|} b_k(R): a missing negation
    //            gives a wrong field that still looks plausible.
    //      b     softening SQUARED, length^2, b > 0 (both callers check it).
    // Out: op    every one of the m2l_op_entries written.
    //
    // One ladder per call. Takes R rather than a key because m2l_translate
    // cannot reconstruct max_d from two half-widths; the operator depends on
    // (R, b) alone, hence key_needs_dd = false.
    // =======================================================================
    KOKKOS_INLINE_FUNCTION
    static void m2l_operator_block( const Scalar R[3], Scalar b,
                                    Scalar ( &op )[m2l_op_entries] )
    {
        Scalar bk[m2l_ladder_slots];
        Canopy::CartesianTaylor::derivative_ladder( R, b, m2l_ladder_order,
                                                    bk );

        for ( int q_slot = 0; q_slot < m2l_num_src_coeffs; q_slot++ )
        {
            int q[3];
            Canopy::CartesianTaylor::inverse_slot( q_slot, q );

            // (-1)^{|q|}. Exact in binary64: it is +1 or -1.
            const Scalar sign = ( ( ( q[0] + q[1] + q[2] ) & 1 ) == 0 )
                                    ? static_cast<Scalar>( 1 )
                                    : static_cast<Scalar>( -1 );

            for ( int p_slot = 0; p_slot < num_coeffs_per_cell; p_slot++ )
            {
                int p[3];
                Canopy::CartesianTaylor::inverse_slot( p_slot, p );

                // |p + q| <= 2*P_ORDER, so pq is inside the ladder.
                const int pq = Canopy::CartesianTaylor::slot(
                    p[0] + q[0], p[1] + q[1], p[2] + q[2] );

                op[m2l_op_index( p_slot, q_slot )] = sign * bk[pq];
            }
        }
    }

    // =======================================================================
    // M2L, per-pair fallback path, for a pair with no operator column (a range
    // guard or the table cap tripped):
    //
    //   L^target(p, comp_set_slot(c, s))
    //       += sum_q op(p, q) * M^source(q, c)
    //
    // Needs no key: the operator depends on (R, b) alone.
    //
    // Same arithmetic as m2l_core, term for term (q in ascending slot order
    // into a named local through taylor_accumulate), so the two paths give
    // BIT-IDENTICAL coefficients and which pairs overflow does not change the
    // answer. tests/tstCartesianTaylor.hpp's m2l_fused_vs_fallback asserts it.
    //
    //   dx, dy, dz    SOURCE CENTER MINUS TARGET CENTER (-R); negated here.
    //   w_source, w_target  ignored.
    //   aux           carries b; the only kernel-parameter channel here.
    //   L_target_out  2D slice L_target_out(coeff_slot, comp_set_slot)
    //
    // ATOMIC: one team per pair, so pairs sharing a target write concurrently.
    // =======================================================================
    template <class TeamMember, class MView, class AuxType, class LTargetType>
    KOKKOS_INLINE_FUNCTION static void
    m2l_translate( const TeamMember& team_member, const MView& M_full,
                   int source_cell, Scalar dx, Scalar dy, Scalar dz,
                   Scalar w_source, Scalar w_target, const AuxType& aux,
                   const LTargetType& L_target_out )
    {
        (void)w_source;
        (void)w_target;

        // aux.b is zero when the sweep was never handed an M2LKernelParams. Fail
        // here so the message names the configuration rather than the ladder.
        if ( !( aux.b > 0.0 ) )
            Kokkos::abort(
                "CartesianTaylorBasis::m2l_translate: aux.b (softening "
                "SQUARED, the quantity added to r^2) is not positive. It is "
                "built from M2LKernelParams::softening, a LENGTH eps whose "
                "default is 0.0 -- the unsoftened kernel, which this basis "
                "has no expansion of. Set a positive softening on the sweep "
                "or the Solver before running an M2L." );

        // R = c_target - c_source = -(source - target).
        const Scalar R[3] = { -dx, -dy, -dz };

        Scalar op[m2l_op_entries];
        m2l_operator_block( R, static_cast<Scalar>( aux.b ), op );

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange( team_member, num_coeffs_per_cell ),
            [&]( const int out_idx )
            {
                for ( int c = 0; c < NComps; c++ )
                {
                    Scalar acc = static_cast<Scalar>( 0 );
                    for ( int q_slot = 0; q_slot < m2l_num_src_coeffs;
                          q_slot++ )
                        taylor_accumulate(
                            acc, op[m2l_op_index( out_idx, q_slot )],
                            M_full( source_cell, q_slot, c ) );

                    // One operator for every set, as in m2l_core.
                    for ( int st = 0; st < sets_per_component; st++ )
                        Kokkos::atomic_add(
                            &L_target_out( out_idx, comp_set_slot( c, st ) ),
                            acc );
                }
            } );
    }

    // =======================================================================
    // build_m2l_operators -- fill the dense operator of every canonical key the
    // sweep's persistent cache is missing. Host-only.
    //
    //   keys[0..n_keys)   canonical keys (max_d kept, dd zeroed); column j of
    //                     `ops` is keys[j].
    //   unit_w[0..n_levels)
    //                     the HALF-WIDTH at each depth, indexed by max_d.
    //   kernel_params     softening as a LENGTH eps; b = eps^2.
    //   aux               unused: b comes from kernel_params here.
    //
    // The key's offset is SOURCE MINUS TARGET,
    //
    //     (ii, jj, kk) * unit_w[max_d] = c_source - c_target,
    //
    // so R = -(ii, jj, kk) * unit_w[max_d]. dd is not read.
    //
    // Aborts on softening <= 0 (the M2LKernelParams default), max_d outside
    // [0, n_levels), or unit_w[max_d] <= 0 (unit_w is zero until
    // set_root_half_width, and R = 0 gives a finite, wrong operator).
    //
    // `ops` is allocated WithoutInitializing; every entry is written.
    // =======================================================================
    template <class KeyType, class AuxType, class OpsView>
    static void build_m2l_operators( const KeyType* keys, int n_keys,
                                     const double* unit_w, int n_levels,
                                     const Canopy::M2LKernelParams&
                                         kernel_params,
                                     const AuxType& aux, const OpsView& ops )
    {
        (void)aux;

        if ( !( kernel_params.softening > 0.0 ) )
            Kokkos::abort(
                "CartesianTaylorBasis::build_m2l_operators: "
                "M2LKernelParams::softening is the Plummer softening LENGTH "
                "eps and must be strictly positive. The kernel's b is eps^2, "
                "the quantity added to r^2, and the derivative ladder "
                "requires b > 0 because b = 0 at r = 0 divides by zero. The "
                "default is 0.0 -- the unsoftened kernel -- which this basis "
                "has no expansion of." );

        const double b = kernel_params.softening * kernel_params.softening;

        for ( int j = 0; j < n_keys; j++ )
        {
            const int max_d = keys[j].max_d;

            if ( max_d < 0 || max_d >= n_levels )
                Kokkos::abort(
                    "CartesianTaylorBasis::build_m2l_operators: a key's "
                    "max_d is outside [0, n_levels). This basis declares "
                    "key_needs_level = true, so canonicalize_key keeps "
                    "max_d and it is a real tree level that indexes unit_w; "
                    "an out-of-range one would read past the end of that "
                    "array." );

            const double w_unit = unit_w[max_d];

            if ( !( w_unit > 0.0 ) )
                Kokkos::abort(
                    "CartesianTaylorBasis::build_m2l_operators: "
                    "unit_w[max_d] is not positive. unit_w is the HALF-WIDTH "
                    "at each depth and is all zeros until something calls "
                    "DownwardSweep::set_root_half_width; a zero entry gives "
                    "R = 0 and a finite, wrong, physical operator rather "
                    "than a failure." );

            // The key's offset is source minus target; R is its negation.
            const double R[3] = {
                -static_cast<double>( keys[j].ii ) * w_unit,
                -static_cast<double>( keys[j].jj ) * w_unit,
                -static_cast<double>( keys[j].kk ) * w_unit };

            Scalar op[m2l_op_entries];
            m2l_operator_block( R, static_cast<Scalar>( b ), op );

            for ( int q_slot = 0; q_slot < m2l_num_src_coeffs; q_slot++ )
                for ( int p_slot = 0; p_slot < num_coeffs_per_cell; p_slot++ )
                    ops( p_slot, q_slot, j ) =
                        op[m2l_op_index( p_slot, q_slot )];
        }
    }

    // =======================================================================
    // m2l_pre_cell -- no-op: there is no per-source-cell work to hoist. It must
    // not write scratch: the accumulator there is zeroed once per team and
    // carried across all of that team's pairs.
    // =======================================================================
    template <class TeamMember, class MView, class OpsType, class ScratchView>
    KOKKOS_INLINE_FUNCTION static void
    m2l_pre_cell( const TeamMember& team_member, const MView& M_full,
                  int source_cell, const OpsType& ops,
                  const ScratchView& scratch )
    {
        (void)team_member;
        (void)M_full;
        (void)source_cell;
        (void)ops;
        (void)scratch;
    }

    // =======================================================================
    // m2l_core -- the per-pair apply:
    //
    //   acc( acc_slot(p, c, s) )
    //       += sum_q ops(p, q, op_idx) * M(source_cell, q, c)
    //
    // The column already carries the sign (m2l_operator_block). One named local
    // per (p, c), summed over q and added to scratch once: it keeps the inner
    // loop in a register and matches m2l_translate's shape, so the two paths
    // are bit-identical (the first `+=` onto +0.0 is exact).
    // =======================================================================
    // =======================================================================
    template <class TeamMember, class MView, class OpsType, class ScratchView>
    KOKKOS_INLINE_FUNCTION static void
    m2l_core( const TeamMember& team_member, const MView& M_full,
              int source_cell, const OpsType& ops, int op_idx,
              const ScratchView& scratch )
    {
        using acc_type =
            m2l_accumulator_type<typename ScratchView::memory_space>;
        constexpr int n_acc = num_coeffs_per_cell * num_comp_slots;
        scalar_type* acc_base =
            reinterpret_cast<scalar_type*>( scratch.data() );
        acc_type team_acc( acc_base, n_acc );

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange( team_member, num_coeffs_per_cell ),
            [&]( const int out_idx )
            {
                for ( int c = 0; c < NComps; c++ )
                {
                    Scalar acc = static_cast<Scalar>( 0 );
                    for ( int q_slot = 0; q_slot < m2l_num_src_coeffs;
                          q_slot++ )
                        taylor_accumulate( acc, ops( out_idx, q_slot, op_idx ),
                                           M_full( source_cell, q_slot, c ) );

                    for ( int st = 0; st < sets_per_component; st++ )
                        team_acc( acc_slot( out_idx, c, st ) ) += acc;
                }
            } );
    }

    // =======================================================================
    // m2l_post_cell -- flush the team's accumulator into the locals view:
    //
    //   L_out(target_cell, p, comp_set_slot(c, s))
    //       += acc( acc_slot(p, c, s) )
    //
    // The only stage that writes the locals view. += because on a shared
    // target L2L from a shallower depth has already written there. One team
    // owns each target cell, so no atomics. `ops` is unused.
    // =======================================================================
    template <class TeamMember, class ScratchView, class LView, class OpsType>
    KOKKOS_INLINE_FUNCTION static void
    m2l_post_cell( const TeamMember& team_member, const ScratchView& scratch,
                   const LView& L_out, int target_cell, const OpsType& ops )
    {
        (void)ops;

        using acc_type =
            m2l_accumulator_type<typename ScratchView::memory_space>;
        constexpr int n_acc = num_coeffs_per_cell * num_comp_slots;
        scalar_type* acc_base =
            reinterpret_cast<scalar_type*>( scratch.data() );
        acc_type team_acc( acc_base, n_acc );

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange( team_member, num_coeffs_per_cell ),
            [&]( const int out_idx )
            {
                for ( int c = 0; c < NComps; c++ )
                    for ( int st = 0; st < sets_per_component; st++ )
                        L_out( target_cell, out_idx,
                               comp_set_slot( c, st ) ) +=
                            team_acc( acc_slot( out_idx, c, st ) );
            } );
    }

    // =======================================================================
    // L2L:  l^ch_p += sum_{p' >= p} s^{p'-p} / (p'-p)! * l^par_p' ,
    //                                            s = c_child - c_parent
    //
    // canopy-questions.md §4: substitute (x - c_par) = (x - c_ch) + s into u(x)
    // and collect powers of (x - c_ch). Truncated to the p' the parent carries.
    // Widths and aux are ignored. NON-ATOMIC: one team per parent, and each
    // child has exactly one parent.
    // =======================================================================
    template <class TeamMember, class LView, class AuxType, class LChildType>
    KOKKOS_INLINE_FUNCTION static void
    l2l_translate( const TeamMember& team_member, const LView& L_full,
                   int parent_cell, Scalar dx, Scalar dy, Scalar dz,
                   Scalar w_child, Scalar w_parent, const AuxType& aux,
                   const LChildType& L_child_out )
    {
        (void)w_child;
        (void)w_parent;
        (void)aux;

        Scalar t[num_coeffs_per_cell];
        taylor_monomials( dx, dy, dz, t );

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange( team_member, num_coeffs_per_cell ),
            [&]( const int out_idx )
            {
                int pp[3];
                Canopy::CartesianTaylor::inverse_slot( out_idx, pp );

                // p' = p + a with |p'| <= P_ORDER, so |a| <= P_ORDER - |p|.
                const int rem = P_ORDER - ( pp[0] + pp[1] + pp[2] );

                // L2L acts on each (component, set) slot independently.
                for ( int cs = 0; cs < num_comp_slots; cs++ )
                {
                    Scalar acc = static_cast<Scalar>( 0 );

                    for ( int ax = 0; ax <= rem; ax++ )
                        for ( int ay = 0; ax + ay <= rem; ay++ )
                            for ( int az = 0; ax + ay + az <= rem; az++ )
                            {
                                const int src =
                                    Canopy::CartesianTaylor::slot(
                                        pp[0] + ax, pp[1] + ay, pp[2] + az );
                                const int sh =
                                    Canopy::CartesianTaylor::slot( ax, ay,
                                                                   az );
                                taylor_accumulate(
                                    acc, t[sh],
                                    L_full( parent_cell, src, cs ) );
                            }

                    L_child_out( out_idx, cs ) += acc;
                }
            } );
    }

    // =======================================================================
    // L2P: evaluate the local expansion, and its gradient, at a particle:
    //
    //   u(x)         = sum_p a^p / p! * l_p ,      a = particle - cell center
    //   d_i u(x)     = sum_{p : p_i >= 1} a^{p-e_i} / (p-e_i)! * l_p
    //
    // The gradient is the exact derivative of the polynomial (the shift table
    // read at slot(p - e_i), |p - e_i| <= P_ORDER - 1) and returns +grad(phi),
    // the same sign as LaplaceKernel::l2p_evaluate.
    //
    //   w_self      ignored.
    //   phi_out     WRITTEN WITH =, not +=; the sweep accumulates it.
    //   grad_out    grad_out(c, dim) returns a writable Scalar&; written only
    //               when compute_gradient.
    //
    // Reads set 0, the only set. One thread per particle; no atomics.
    // =======================================================================
    template <class LView, class GradAccess>
    KOKKOS_INLINE_FUNCTION static void
    l2p_evaluate( const LView& L_full, int leaf_cell, Scalar dx, Scalar dy,
                  Scalar dz, Scalar w_self, Scalar ( &phi_out )[NComps],
                  const GradAccess& grad_out, bool compute_gradient )
    {
        (void)w_self;

        Scalar t[num_coeffs_per_cell];
        taylor_monomials( dx, dy, dz, t );

        for ( int c = 0; c < NComps; c++ )
        {
            Scalar acc = static_cast<Scalar>( 0 );
            for ( int s = 0; s < num_coeffs_per_cell; s++ )
                taylor_accumulate(
                    acc, t[s], L_full( leaf_cell, s, comp_set_slot( c, 0 ) ) );
            phi_out[c] = acc;
        }

        if ( !compute_gradient )
            return;

        for ( int c = 0; c < NComps; c++ )
            for ( int i = 0; i < 3; i++ )
                grad_out( c, i ) = static_cast<Scalar>( 0 );

        for ( int s = 0; s < num_coeffs_per_cell; s++ )
        {
            int p[3];
            Canopy::CartesianTaylor::inverse_slot( s, p );

            for ( int i = 0; i < 3; i++ )
            {
                // p - e_i has a negative component: a constant in x_i, derivative zero.
                if ( p[i] == 0 )
                    continue;

                int sh_k[3] = { p[0], p[1], p[2] };
                sh_k[i] -= 1;
                const int sh = Canopy::CartesianTaylor::slot( sh_k[0], sh_k[1],
                                                              sh_k[2] );

                for ( int c = 0; c < NComps; c++ )
                {
                    Scalar g = grad_out( c, i );
                    taylor_accumulate(
                        g, t[sh],
                        L_full( leaf_cell, s, comp_set_slot( c, 0 ) ) );
                    grad_out( c, i ) = g;
                }
            }
        }
    }
};

} // namespace Canopy

#endif // CANOPY_CARTESIAN_TAYLOR_BASIS_HPP
