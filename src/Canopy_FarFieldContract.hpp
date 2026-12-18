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

#ifndef CANOPY_FAR_FIELD_CONTRACT_HPP
#define CANOPY_FAR_FIELD_CONTRACT_HPP

namespace Canopy
{

// ============================================================================
// M2LOverflow — what a basis asks the downward sweep to do with an M2L pair
// whose key did not receive an operator column.
//
// The sweep hashes every M2L pair onto a canonical key and builds one operator
// per distinct key (see the key contract in Canopy_DownwardSweep.hpp and on
// LaplaceKernel). The number of columns it will build is capped, by an
// operator count and by a memory budget in bytes; a pair whose key arrives
// after the cap binds gets op_idx = -1 and is refused a column. So is a pair
// that trips the |dd| or |offset| range guards. This enum is how a basis says
// what must then happen to that pair. It is a per-basis decision, because the
// alternatives differ in what the basis must be able to compute.
//
// It lives in its own header so that a basis unrelated to the solid-harmonic
// one can name it without including Canopy_LaplaceKernel.hpp.
// ============================================================================

enum class M2LOverflow
{
    // Evaluate the pair with the basis's own per-pair operator,
    // m2l_translate, at the physical geometry, via the sweep's per-depth
    // fallback tables (_m2l_fallback_*); total_fallback_pair_count() counts
    // the pairs that take it. This is the same mathematics as the operator-table path,
    // reassociated, so moving pairs onto it changes the answer at rounding
    // level.
    //
    // Requires the basis to define m2l_translate. The solid-harmonic and
    // Cartesian-Taylor bases select it.
    PerPairTranslate,

    // Hand the pair to the direct sum instead: refuse it in the far field and
    // let P2P carry it. Meant for a basis whose per-pair operator is as
    // expensive as building a column (e.g. an SVD per key).
    //
    // Not implemented: the P2P pair set is fixed by the MAC in
    // CommunicationPlan before the operator table is sized, so a basis
    // selecting this fails a static_assert in DownwardSweep rather than
    // producing a partial far field. Implementing it means adding pairs to
    // P2P's plan in CommunicationPlan.
    EscalateToP2P
};

// ============================================================================
// M2LKernelParams — the kernel's own physical parameters, handed to a basis
// when it builds its M2L operators and its auxiliary tables.
//
// A basis whose operator is a function of geometry alone (the solid-harmonic
// one, whose operators are scale-normalized) ignores this entirely. A basis
// with physical operators cannot: a softened kernel's operator depends on
// the softening as well as on the translation vector.
//
// Units:
//
//   softening  is a length, epsilon, in the same units as the particle
//              coordinates and the cell half-widths. It is not epsilon^2.
//              The Plummer kernel the near field evaluates is
//
//                  phi(r) = 1 / sqrt( r^2 + b ),      b = epsilon^2
//
//              so a basis that wants the kernel's b must square this field.
//              The length is carried because that is what
//              FmmConfig::softening and P2P::set_softening take, so P2P,
//              CommunicationPlan and the downward sweep share one number.
//
//              The value is the effective softening: when
//              FmmConfig::softening < 0 selects auto-softening, this is the
//              length chosen.
//
// Equality is load-bearing: the downward sweep's operator cache assumes a
// canonicalized key plus these parameters determines the operator, and
// compares M2LKernelParams to decide whether the cache is still valid. A
// field added here must join operator==.
// ============================================================================

struct M2LKernelParams
{
    // Zero (the default) is an unsoftened kernel.
    double softening = 0.0;

    bool operator==( const M2LKernelParams& o ) const noexcept
    {
        return softening == o.softening;
    }
    bool operator!=( const M2LKernelParams& o ) const noexcept
    {
        return !( *this == o );
    }
};

} // namespace Canopy

#endif // CANOPY_FAR_FIELD_CONTRACT_HPP
