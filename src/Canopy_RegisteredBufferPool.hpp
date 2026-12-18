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

#ifndef CANOPY_REGISTERED_BUFFER_POOL_HPP
#define CANOPY_REGISTERED_BUFFER_POOL_HPP

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace Canopy
{
namespace detail
{

// A persistent, grow-only device buffer reused across solve() calls for the
// send/recv staging of GPU-aware MPI exchanges (coalesced_view_exchange,
// gather_ghost_particles).
//
// On Slingshot/CXI with GPU-aware Cray-MPICH, each fresh device allocation
// passed to MPI triggers a fresh NIC memory registration; per-peer, per-step
// allocations exhaust registration resources and abort with
// `cxil_map: write error`. The pool keeps one allocation with a stable base
// address and packs all peers into non-overlapping [offset, offset+n)
// sub-ranges, so the registration footprint stays bounded.
//
// Usage:
//   pool.reserve( total_elems );                 // once, before any subview()
//   auto v = pool.subview( peer_off, peer_n );   // unmanaged view per peer
//   MPI_Isend( v.data(), ... );                  // points into the one region
//
// Caller contract: reserve() the full total for the call BEFORE taking any
// subview(), so the base address is stable for the lifetime of every subview
// handed out that call. Distinct peers must use non-overlapping ranges.
template <class T, class MemorySpace>
class RegisteredBufferPool
{
  public:
    using memory_space = MemorySpace;
    using view_type = Kokkos::View<T*, memory_space>;
    using unmanaged_view_type =
        Kokkos::View<T*, memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    // Ensure capacity for at least n elements of T. Grow-only with 1.5x
    // headroom, so grows (each a reallocation) are log-many over a run.
    void reserve( std::size_t n )
    {
        if ( n > _capacity )
        {
            const std::size_t new_cap = n + n / 2; // 1.5x headroom
            _buf = view_type(
                Kokkos::view_alloc( "Canopy_RegisteredBufferPool",
                                    Kokkos::WithoutInitializing ),
                new_cap );
            _capacity = new_cap;
        }
    }

    // Unmanaged view of the [offset, offset+n) element range of the pool.
    // Valid only while no intervening reserve() has grown the pool. The
    // caller guarantees offset + n <= the reserved capacity.
    unmanaged_view_type subview( std::size_t offset, std::size_t n ) const
    {
        return unmanaged_view_type( _buf.data() + offset, n );
    }

    T* data() const { return _buf.data(); }
    std::size_t capacity() const { return _capacity; }

  private:
    view_type _buf;
    std::size_t _capacity = 0;
};

} // namespace detail
} // namespace Canopy

#endif // CANOPY_REGISTERED_BUFFER_POOL_HPP
