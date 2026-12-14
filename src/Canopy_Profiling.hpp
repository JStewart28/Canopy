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

#ifndef CANOPY_PROFILING_HPP
#define CANOPY_PROFILING_HPP

#include "Canopy_Config.hpp"

#include <mpi.h>

// ---------------------------------------------------------------------------
// Profiling level hierarchy
//
//   0 — off (no instrumentation)
//   1 — basic: top-level phases (P2M, M2M, M2L kernel, L2L, L2P, P2P, ...)
//   2 — detailed: sub-phases inside DownwardSweep::execute() — allocations,
//       interaction-list build, per-depth pre-M2L / M2L call / post-M2L
//   3 — verbose (reserved for future even finer-grained timers)
//
// Set via CMake: -DCanopy_PROFILING_LEVEL=2 (or the legacy
// -DCanopy_ENABLE_PROFILING=ON, which defaults to level 1).
// ---------------------------------------------------------------------------
#ifndef CANOPY_PROFILING_LEVEL
#  ifdef CANOPY_ENABLE_PROFILING
#    define CANOPY_PROFILING_LEVEL 1
#  else
#    define CANOPY_PROFILING_LEVEL 0
#  endif
#endif

namespace Canopy
{
namespace Profiling
{

// ---------------------------------------------------------------------------
// Run-time reporting switch. When off, every print_* table, the
// "[Canopy diag]" maintenance and partition lines, and the per-rank M2L
// operator-table line are suppressed; timers still accumulate into
// timer_registry() and timer_totals(). Default on.
//
// PRECONDITION: set identically on every rank of every communicator Canopy
// uses. The print_* functions are collectives (MPI_Reduce); turning them off
// on some ranks only deadlocks the rest. A mismatch is not detected.
//
// Without CANOPY_ENABLE_PROFILING both functions exist and do nothing:
// set_reporting() is ignored and reporting_enabled() is false.
// ---------------------------------------------------------------------------
#ifdef CANOPY_ENABLE_PROFILING
inline bool& reporting_flag()
{
    static bool s_on = true;
    return s_on;
}

inline bool reporting_enabled() { return reporting_flag(); }

inline void set_reporting( bool on ) { reporting_flag() = on; }
#else
inline bool reporting_enabled() { return false; }

inline void set_reporting( bool ) {}
#endif

// ---------------------------------------------------------------------------
// Run-time comm-wait split, default off. When on, comm_wait( comm, key )
// times an MPI_Barrier on `comm` into `key`. Each call sits immediately
// before a communication scope, outside it, so the scope's own key keeps
// only the transfer and the wait key takes the time spent waiting for the
// slowest rank. The barrier perturbs what follows it: for attribution runs
// only.
//
// PRECONDITION: set identically on every rank, and every comm_wait call site
// is reached by every rank of `comm` on every call. A mismatch deadlocks.
//
// Without CANOPY_ENABLE_PROFILING the functions and keys exist and do
// nothing; with it and the switch off, no barrier is called.
// ---------------------------------------------------------------------------
static constexpr const char* TIMER_M2M_ALLREDUCE_WAIT  = "m2m_allreduce_wait";
static constexpr const char* TIMER_M2L_COMM_WAIT       = "m2l_comm_wait";
static constexpr const char* TIMER_M2L_ALLREDUCE_WAIT  = "m2l_allreduce_wait";
static constexpr const char* TIMER_L2L_COMM_WAIT       = "l2l_comm_wait";
static constexpr const char* TIMER_P2P_GHOST_COMM_WAIT = "p2p_ghost_comm_wait";
static constexpr const char* TIMER_REPARTITION_WAIT    = "repartition_wait";

#ifdef CANOPY_ENABLE_PROFILING
inline bool& comm_wait_split_flag()
{
    static bool s_on = false;
    return s_on;
}

inline bool comm_wait_split_enabled() { return comm_wait_split_flag(); }

inline void set_comm_wait_split( bool on ) { comm_wait_split_flag() = on; }

// Defined after accumulate().
inline void comm_wait( MPI_Comm comm, const char* key );
#else
inline bool comm_wait_split_enabled() { return false; }

inline void set_comm_wait_split( bool ) {}

inline void comm_wait( MPI_Comm, const char* ) {}
#endif

} // namespace Profiling
} // namespace Canopy

#ifdef CANOPY_ENABLE_PROFILING

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace Canopy
{
namespace Profiling
{

// ---------------------------------------------------------------------------
// Phase key constants — used as keys in the timer registry and as labels in
// the PhaseEntry descriptors. Defined here so all instrumented headers share
// the same strings without risk of typos.
// ---------------------------------------------------------------------------

// Setup phases
static constexpr const char* TIMER_SETUP_TOTAL    = "setup_total";
static constexpr const char* TIMER_BUILDER_BUILD  = "builder_build";
static constexpr const char* TIMER_PARTITION      = "partition";
static constexpr const char* TIMER_PARTITION_GRAPH    = "partition_graph";
static constexpr const char* TIMER_PARTITION_PARMETIS = "partition_parmetis";
static constexpr const char* TIMER_SORT_BY_LEAF   = "sort_by_leaf";
static constexpr const char* TIMER_COMM_PLAN_BUILD = "comm_plan_build";

// Upward sweep
static constexpr const char* TIMER_UPWARD_TOTAL   = "upward_total";
static constexpr const char* TIMER_P2M            = "p2m";
static constexpr const char* TIMER_M2M            = "m2m";
static constexpr const char* TIMER_M2M_ALLREDUCE  = "m2m_allreduce";

// Solver::solve() — the cell-occupancy updates of DownwardSweep and P2P on a
// complete-octant tree, before the sweeps run.
static constexpr const char* TIMER_SOLVE_CELL_OCCUPANCY = "solve_cell_occupancy";

// solve() — downward sweep
static constexpr const char* TIMER_DOWNWARD_TOTAL = "downward_total";
static constexpr const char* TIMER_M2L_COMM       = "m2l_comm";
static constexpr const char* TIMER_M2L_KERNEL     = "m2l_kernel";
static constexpr const char* TIMER_M2L_ALLREDUCE  = "m2l_allreduce";
static constexpr const char* TIMER_L2L_KERNEL     = "l2l_kernel";
static constexpr const char* TIMER_L2L_COMM       = "l2l_comm";
static constexpr const char* TIMER_L2P            = "l2p";

// Downward sweep — detailed (level 2) sub-phases.
// These dissolve unaccounted time inside DownwardSweep::execute() that the
// basic timers do not name explicitly.
static constexpr const char* TIMER_DN_ZERO_LOCALS = "dn_zero_locals";
static constexpr const char* TIMER_DN_BUILD_ILIST = "dn_build_ilist";
// Nested in TIMER_DN_BUILD_ILIST: compact_m2l_lists().
static constexpr const char* TIMER_DN_COMPACT_M2L = "dn_compact_m2l";
static constexpr const char* TIMER_DN_PRE_M2L     = "dn_pre_m2l";
static constexpr const char* TIMER_DN_M2L_CALL    = "dn_m2l_call";
static constexpr const char* TIMER_DN_POST_M2L    = "dn_post_m2l";

// Comm-plan build — detailed (level 2) sub-phases inside
// CommunicationPlan::build().
static constexpr const char* TIMER_COMMPLAN_CELL_MAP_FILL      = "commplan_cell_map_fill";
static constexpr const char* TIMER_COMMPLAN_VERTICAL_PLANS     = "commplan_vertical_plans";
static constexpr const char* TIMER_COMMPLAN_SUBTREE_RELEVANCE  = "commplan_subtree_relevance";
static constexpr const char* TIMER_COMMPLAN_DTT_TRAVERSAL      = "commplan_dtt_traversal";
static constexpr const char* TIMER_COMMPLAN_LIVE_SET          = "commplan_live_set";
static constexpr const char* TIMER_COMMPLAN_FINALIZE_M2L       = "commplan_finalize_m2l";
static constexpr const char* TIMER_COMMPLAN_FINALIZE_P2P       = "commplan_finalize_p2p";

// Build-ilist — detailed (level 2) sub-phases inside
// DownwardSweep::build_interaction_list_device(). Names match the Stage 1-5
// comments in that routine.
static constexpr const char* TIMER_ILIST_S1_COLLECT_ENTRIES   = "ilist_s1_collect_entries";
static constexpr const char* TIMER_ILIST_S2_SORT_BY_DEPTH     = "ilist_s2_sort_by_depth";
static constexpr const char* TIMER_ILIST_S3_CLASSIFY_PAIRS    = "ilist_s3_classify_pairs";
// Stage 3's three parts, nested inside TIMER_ILIST_S3_CLASSIFY_PAIRS: the
// sharded per-pair classify, the serial merge of the per-thread key lists,
// and the parallel local-to-global remap.
static constexpr const char* TIMER_ILIST_S3_CLASSIFY_SHARD    = "ilist_s3_classify_shard";
static constexpr const char* TIMER_ILIST_S3_MERGE             = "ilist_s3_merge";
static constexpr const char* TIMER_ILIST_S3_REMAP             = "ilist_s3_remap";
// Nested in TIMER_ILIST_S3_REMAP on the dense-key path: the remap's kernels,
// from the slot fill through the slot reset, without the pair_op_idx copy.
static constexpr const char* TIMER_ILIST_S3_REMAP_KERNELS     = "ilist_s3_remap_kernels";
// Nested in TIMER_ILIST_S3_MERGE, and only on the dense-key path
// (DownwardSweep::set_dense_key_classify): the profiling-only demanded-key
// count, timed on its own. The hash-map path counts inside its merge loop,
// where it cannot be timed apart.
static constexpr const char* TIMER_ILIST_S3_INSTRUMENTATION   = "ilist_s3_instrumentation";
static constexpr const char* TIMER_ILIST_S4_OP_TABLE_BUILD    = "ilist_s4_op_table_build";
static constexpr const char* TIMER_ILIST_S4_OP_TABLE_COPY     = "ilist_s4_op_table_copy";
static constexpr const char* TIMER_ILIST_S5_CSR_PARTITION_SORT = "ilist_s5_csr_partition_sort";
static constexpr const char* TIMER_ILIST_S5_CSR_BUILD         = "ilist_s5_csr_build";
static constexpr const char* TIMER_ILIST_S5_FALLBACK_TABLE    = "ilist_s5_fallback_table";
static constexpr const char* TIMER_ILIST_S5_DEVICE_UPLOAD     = "ilist_s5_device_upload";

// solve() — P2P
static constexpr const char* TIMER_P2P_TOTAL        = "p2p_total";
static constexpr const char* TIMER_P2P_GHOST_COMM   = "p2p_ghost_comm";
static constexpr const char* TIMER_P2P_INTRA_KERNEL = "p2p_intra_kernel";
static constexpr const char* TIMER_P2P_INTER_KERNEL = "p2p_inter_kernel";
// Level-3 diagnostic only: a warm re-launch of the inter-leaf kernel into a
// scratch output within the same solve. Used to distinguish a one-time
// first-touch/allocation cost (rerun fast) from genuinely heavier kernel
// work at a given step (rerun also slow). Never populated below level 3.
static constexpr const char* TIMER_P2P_INTER_KERNEL_RERUN =
    "p2p_inter_kernel_rerun";

// Maintenance phases — migrate() and rebalance()
static constexpr const char* TIMER_MIGRATE_TOTAL    = "migrate_total";
static constexpr const char* TIMER_REDISTRIBUTE     = "redistribute";
static constexpr const char* TIMER_REBALANCE_TOTAL  = "rebalance_total";
static constexpr const char* TIMER_REPARTITION      = "repartition";

// auto_maintain() — the work around the timed children above: the
// bounding-box escape check, the old-key snapshot, the comparison tree build
// and key-set difference that pick the action, and the sweep setups that
// close the Rebalance and Migrate paths.
static constexpr const char* TIMER_MAINT_REBUILD_CHECK = "maint_rebuild_check";
static constexpr const char* TIMER_MAINT_KEY_SNAPSHOT  = "maint_key_snapshot";
static constexpr const char* TIMER_MAINT_COMPARE_BUILD = "maint_compare_build";
static constexpr const char* TIMER_MAINT_KEY_DIFF      = "maint_key_diff";
static constexpr const char* TIMER_MAINT_SWEEP_SETUP   = "maint_sweep_setup";
// MaintainPolicy::AdmissibleTopology: each TreeBuilder::rebin call, and the
// whole admissibility check (rebin, redistribute, rebin, imbalance).
static constexpr const char* TIMER_MAINT_REBIN         = "maint_rebin";
static constexpr const char* TIMER_MAINT_ADMISSIBILITY = "maint_admissibility";

// ---------------------------------------------------------------------------
// Timer registry — process-local accumulator map, key -> elapsed seconds.
// Using a function-local static so this is safe in a header-only library:
// exactly one instance per process, initialized on first use.
// ---------------------------------------------------------------------------
inline std::unordered_map<std::string, double>& timer_registry()
{
    static std::unordered_map<std::string, double> s_reg;
    return s_reg;
}

inline void reset_timers()
{
    timer_registry().clear();
}

// Totals that reset_timers() leaves alone. The sweeps' and P2P's execute()
// each reset the registry on entry, so after a whole Solver::solve() the
// registry holds only P2P's keys; to time a phase across solve(), call
// reset_timer_totals() before it and read timer_totals() after.
inline std::unordered_map<std::string, double>& timer_totals()
{
    static std::unordered_map<std::string, double> s_totals;
    return s_totals;
}

inline void reset_timer_totals()
{
    timer_totals().clear();
}

inline void accumulate( const char* key, double elapsed )
{
    timer_registry()[key] += elapsed;
    timer_totals()[key] += elapsed;
}

inline void comm_wait( MPI_Comm comm, const char* key )
{
    if ( !comm_wait_split_enabled() )
        return;
    const double t0 = MPI_Wtime();
    MPI_Barrier( comm );
    accumulate( key, MPI_Wtime() - t0 );
}

// ---------------------------------------------------------------------------
// ScopedTimer — RAII guard. Records wall time at construction via MPI_Wtime
// and accumulates the elapsed time at destruction. Non-copyable.
//
// Usage:
//   { ScopedTimer t( TIMER_P2M ); /* work */ }  // accumulates on scope exit
//
// Because each instrumented method already has a Kokkos::fence() at the end,
// the destructor fires after device work completes, giving accurate wall time.
// ---------------------------------------------------------------------------
struct ScopedTimer
{
    const char* key;
    double      t0;

    explicit ScopedTimer( const char* phase_key )
        : key( phase_key )
        , t0( MPI_Wtime() )
    {
        Kokkos::Profiling::pushRegion( key );
    }

    ~ScopedTimer()
    {
        Kokkos::Profiling::popRegion();
        accumulate( key, MPI_Wtime() - t0 );
    }

    ScopedTimer( const ScopedTimer& ) = delete;
    ScopedTimer& operator=( const ScopedTimer& ) = delete;
};

// ---------------------------------------------------------------------------
// PhaseEntry — describes one row in the printed timing table.
// ---------------------------------------------------------------------------
struct PhaseEntry
{
    const char* label;
    const char* key;
    int         indent; // 0 = top-level, 1 = sub-phase (2 leading spaces each)
};

// ---------------------------------------------------------------------------
// Ordered phase entry lists for each print site.
// ---------------------------------------------------------------------------
inline std::vector<PhaseEntry> setup_phase_entries()
{
    return {
        { "Setup total",             TIMER_SETUP_TOTAL,    0 },
        { "Tree build (all steps)",  TIMER_BUILDER_BUILD,  1 },
        { "Partition",               TIMER_PARTITION,      1 },
        { "Sort particles by leaf",  TIMER_SORT_BY_LEAF,   1 },
        { "Comm plan build",         TIMER_COMM_PLAN_BUILD,1 },
    };
}

inline std::vector<PhaseEntry> upward_phase_entries()
{
    return {
        { "Upward sweep total",  TIMER_UPWARD_TOTAL,  0 },
        { "P2M",                 TIMER_P2M,           1 },
        { "M2M (all depths)",    TIMER_M2M,           1 },
        { "M2M Allreduce",       TIMER_M2M_ALLREDUCE, 1 },
    };
}

inline std::vector<PhaseEntry> downward_phase_entries()
{
    std::vector<PhaseEntry> entries = {
        { "Downward sweep total",       TIMER_DOWNWARD_TOTAL, 0 },
        { "M2L comm (all depths)",      TIMER_M2L_COMM,       1 },
        { "M2L kernel (all depths)",    TIMER_M2L_KERNEL,     1 },
        { "M2L Allreduce (all depths)", TIMER_M2L_ALLREDUCE,  1 },
        { "L2L kernel (all depths)",    TIMER_L2L_KERNEL,     1 },
        { "L2L comm (all depths)",      TIMER_L2L_COMM,       1 },
        { "L2P",                        TIMER_L2P,            1 },
    };
#if CANOPY_PROFILING_LEVEL >= 2
    // Detailed sub-phases — sum to the in-execute() share of "Downward
    // sweep total" not already attributed above. Indented one further
    // level in the printed table for readability.
    entries.push_back( { "[detail] Zero locals",      TIMER_DN_ZERO_LOCALS, 1 } );
    entries.push_back( { "[detail] Build ilist",     TIMER_DN_BUILD_ILIST, 1 } );
    entries.push_back( { "[detail] Pre-M2L setup",   TIMER_DN_PRE_M2L,     1 } );
    entries.push_back( { "[detail] M2L call (loop)", TIMER_DN_M2L_CALL,    1 } );
    entries.push_back( { "[detail] Post-M2L (loop)", TIMER_DN_POST_M2L,    1 } );
#endif
    return entries;
}

inline std::vector<PhaseEntry> p2p_phase_entries()
{
    std::vector<PhaseEntry> entries = {
        { "P2P total",             TIMER_P2P_TOTAL,        0 },
        { "P2P ghost comm",        TIMER_P2P_GHOST_COMM,   1 },
        { "P2P intra-leaf kernel", TIMER_P2P_INTRA_KERNEL, 1 },
        { "P2P inter-leaf kernel", TIMER_P2P_INTER_KERNEL, 1 },
    };
#if CANOPY_PROFILING_LEVEL >= 3
    // Warm re-launch of the inter-leaf kernel (diagnostic, level 3 only).
    entries.push_back(
        { "[detail] inter-leaf RERUN (warm)", TIMER_P2P_INTER_KERNEL_RERUN, 1 } );
#endif
    return entries;
}

inline std::vector<PhaseEntry> commplan_phase_entries()
{
    return {
        { "Comm plan build (total)",  TIMER_COMM_PLAN_BUILD,           0 },
        { "Cell-map fill",            TIMER_COMMPLAN_CELL_MAP_FILL,    1 },
        { "Live set",                 TIMER_COMMPLAN_LIVE_SET,         1 },
        { "Vertical plans (M2M/L2L)", TIMER_COMMPLAN_VERTICAL_PLANS,   1 },
        { "Subtree relevance",        TIMER_COMMPLAN_SUBTREE_RELEVANCE,1 },
        { "DTT traversal",            TIMER_COMMPLAN_DTT_TRAVERSAL,    1 },
        { "Finalize M2L plan",        TIMER_COMMPLAN_FINALIZE_M2L,     1 },
        { "Finalize P2P plan",        TIMER_COMMPLAN_FINALIZE_P2P,     1 },
    };
}

inline std::vector<PhaseEntry> ilist_phase_entries()
{
    return {
        { "Build ilist (total)",     TIMER_DN_BUILD_ILIST,           0 },
        { "compact M2L lists",       TIMER_DN_COMPACT_M2L,           1 },
        { "S1 collect entries",      TIMER_ILIST_S1_COLLECT_ENTRIES, 1 },
        { "S2 sort by depth",        TIMER_ILIST_S2_SORT_BY_DEPTH,   1 },
        { "S3 classify pairs",       TIMER_ILIST_S3_CLASSIFY_PAIRS,  1 },
        { "S3a classify shard",      TIMER_ILIST_S3_CLASSIFY_SHARD,  2 },
        { "S3b serial merge",        TIMER_ILIST_S3_MERGE,           2 },
        { "demanded-key set",        TIMER_ILIST_S3_INSTRUMENTATION, 3 },
        { "S3c remap",               TIMER_ILIST_S3_REMAP,           2 },
        { "remap kernels",           TIMER_ILIST_S3_REMAP_KERNELS,   3 },
        { "S4 op-table build",       TIMER_ILIST_S4_OP_TABLE_BUILD,  1 },
        { "S4 op-table deep_copy",   TIMER_ILIST_S4_OP_TABLE_COPY,   1 },
        { "S5 CSR partition+sort",   TIMER_ILIST_S5_CSR_PARTITION_SORT, 1 },
        { "S5 CSR build",            TIMER_ILIST_S5_CSR_BUILD,       1 },
        { "S5 fallback table",       TIMER_ILIST_S5_FALLBACK_TABLE,  1 },
        { "S5 device upload",        TIMER_ILIST_S5_DEVICE_UPLOAD,   1 },
    };
}

inline std::vector<PhaseEntry> migrate_phase_entries()
{
    return {
        { "Migrate total",       TIMER_MIGRATE_TOTAL,   0 },
        { "Redistribute",        TIMER_REDISTRIBUTE,    1 },
        { "Builder build (all)", TIMER_BUILDER_BUILD,   1 },
        { "Sort by leaf",        TIMER_SORT_BY_LEAF,    1 },
        { "Comm plan build",     TIMER_COMM_PLAN_BUILD, 1 },
    };
}

inline std::vector<PhaseEntry> rebalance_phase_entries()
{
    return {
        { "Rebalance total",     TIMER_REBALANCE_TOTAL, 0 },
        { "Repartition",         TIMER_REPARTITION,     1 },
        { "Builder build (all)", TIMER_BUILDER_BUILD,   1 },
        { "Sort by leaf",        TIMER_SORT_BY_LEAF,    1 },
        { "Comm plan build",     TIMER_COMM_PLAN_BUILD, 1 },
    };
}

// ---------------------------------------------------------------------------
// print_solve_breakdown
//
// Prints a compact percentage-of-total table for Solver::solve(). Each
// execute() call resets the shared registry, so solve() captures per-phase
// wall time with raw MPI_Wtime() and passes the three values here.
// ---------------------------------------------------------------------------
inline void print_solve_breakdown( MPI_Comm comm,
                                   double t_up, double t_dn, double t_p2p )
{
    if ( !reporting_enabled() )
        return;

    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );

    double local[3] = { t_up, t_dn, t_p2p };
    double sum_v[3];
    MPI_Reduce( local, sum_v, 3, MPI_DOUBLE, MPI_SUM, 0, comm );
    if ( rank != 0 )
        return;

    const double inv      = 1.0 / static_cast<double>( nprocs );
    const double mean_up  = sum_v[0] * inv;
    const double mean_dn  = sum_v[1] * inv;
    const double mean_p2p = sum_v[2] * inv;
    const double total    = mean_up + mean_dn + mean_p2p;
    const double safe_tot = ( total > 0.0 ) ? total : 1.0;

    static constexpr int COL_LABEL = 20;
    static constexpr int COL_NUM   = 9;
    std::printf( "\n[Canopy Diagnostics] solve() phase breakdown (%d MPI rank%s)\n",
                 nprocs, nprocs > 1 ? "s" : "" );
    std::printf( "  %-*s  %*s  %s\n",
                 COL_LABEL, "Phase", COL_NUM, "Mean (s)", "% of total" );
    const int sep_len = COL_LABEL + COL_NUM + 16;
    for ( int i = 0; i < sep_len; i++ )
        std::putchar( '-' );
    std::putchar( '\n' );
    std::printf( "  %-*s  %*.3f  %5.1f%%\n",
                 COL_LABEL, "Total solve", COL_NUM, total, 100.0 );
    std::printf( "  %-*s  %*.3f  %5.1f%%\n",
                 COL_LABEL, "Upward sweep", COL_NUM, mean_up,
                 mean_up / safe_tot * 100.0 );
    std::printf( "  %-*s  %*.3f  %5.1f%%\n",
                 COL_LABEL, "Downward sweep", COL_NUM, mean_dn,
                 mean_dn / safe_tot * 100.0 );
    std::printf( "  %-*s  %*.3f  %5.1f%%\n",
                 COL_LABEL, "P2P", COL_NUM, mean_p2p,
                 mean_p2p / safe_tot * 100.0 );
    std::putchar( '\n' );
    std::fflush( stdout );
}

// ---------------------------------------------------------------------------
// print_timing_table
//
// Gathers per-rank timing data via three MPI_Reduce calls (MIN, MAX, SUM)
// to rank 0. Only rank 0 prints the formatted table. Other ranks return
// immediately after the reduce, so this is a collective call. With reporting
// off it returns before the reduce, on every rank.
//
// Parameters:
//   comm         - MPI communicator (same one used for the solve)
//   section_name - printed in the header line (e.g. "solve()")
//   phases       - ordered list of PhaseEntry rows to print
// ---------------------------------------------------------------------------
inline void print_timing_table( MPI_Comm comm, const char* section_name,
                                 const std::vector<PhaseEntry>& phases )
{
    if ( !reporting_enabled() )
        return;

    int rank, nprocs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &nprocs );

    const auto& reg = timer_registry();
    const int   N   = static_cast<int>( phases.size() );

    std::vector<double> local_vals( N, 0.0 );
    for ( int i = 0; i < N; i++ )
    {
        auto it = reg.find( phases[i].key );
        if ( it != reg.end() )
            local_vals[i] = it->second;
    }

    std::vector<double> min_vals( N ), max_vals( N ), sum_vals( N );
    MPI_Reduce( local_vals.data(), min_vals.data(), N,
                MPI_DOUBLE, MPI_MIN, 0, comm );
    MPI_Reduce( local_vals.data(), max_vals.data(), N,
                MPI_DOUBLE, MPI_MAX, 0, comm );
    MPI_Reduce( local_vals.data(), sum_vals.data(), N,
                MPI_DOUBLE, MPI_SUM, 0, comm );

    if ( rank != 0 )
        return;

    // Column widths
    static constexpr int COL_LABEL = 36;
    static constexpr int COL_NUM   = 9;

    std::printf( "\n[Canopy Diagnostics] %s timing (%d MPI rank%s)\n",
                 section_name, nprocs, nprocs > 1 ? "s" : "" );
    std::printf( "  %-*s  %*s  %*s  %*s  %s\n",
                 COL_LABEL, "Phase",
                 COL_NUM,   "Min (s)",
                 COL_NUM,   "Max (s)",
                 COL_NUM,   "Mean (s)",
                 "Imbalance" );

    const int sep_len = COL_LABEL + 3 * ( COL_NUM + 2 ) + 12;
    for ( int i = 0; i < sep_len; i++ )
        std::putchar( '-' );
    std::putchar( '\n' );

    const double inv_nprocs = 1.0 / static_cast<double>( nprocs );
    for ( int i = 0; i < N; i++ )
    {
        const double mn   = min_vals[i];
        const double mx   = max_vals[i];
        const double mean = sum_vals[i] * inv_nprocs;
        const double imb  = ( mean > 0.0 )
                            ? ( mx - mean ) / mean * 100.0
                            : 0.0;

        // Build indented label
        char buf[64];
        const int indent_spaces = 2 * phases[i].indent;
        std::snprintf( buf, sizeof( buf ), "%*s%s",
                       indent_spaces, "", phases[i].label );

        std::printf( "  %-*s  %*.3f  %*.3f  %*.3f  %.1f%%\n",
                     COL_LABEL, buf,
                     COL_NUM,   mn,
                     COL_NUM,   mx,
                     COL_NUM,   mean,
                     imb );
    }
    std::putchar( '\n' );
    std::fflush( stdout );
}

} // namespace Profiling
} // namespace Canopy

#endif // CANOPY_ENABLE_PROFILING

// ---------------------------------------------------------------------------
// Convenience macros — defined whether or not diagnostics are enabled so
// instrumentation in other headers compiles in both modes.
// ---------------------------------------------------------------------------
#ifdef CANOPY_ENABLE_PROFILING
#  define CANOPY_SCOPED_TIMER( key ) \
       ::Canopy::Profiling::ScopedTimer _canopy_timer_##__LINE__( (key) )
#  define CANOPY_RESET_TIMERS() \
       ::Canopy::Profiling::reset_timers()
#  define CANOPY_WTIME() MPI_Wtime()
#  define CANOPY_PRINT_SETUP_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "setup()", ::Canopy::Profiling::setup_phase_entries() )
#  define CANOPY_PRINT_UPWARD_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "UpwardSweep::execute()", \
           ::Canopy::Profiling::upward_phase_entries() )
#  define CANOPY_PRINT_DOWNWARD_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "DownwardSweep::execute()", \
           ::Canopy::Profiling::downward_phase_entries() )
#  define CANOPY_PRINT_P2P_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "P2P::execute()", \
           ::Canopy::Profiling::p2p_phase_entries() )
#  define CANOPY_PRINT_SOLVE_BREAKDOWN( comm, t_up, t_dn, t_p2p ) \
       ::Canopy::Profiling::print_solve_breakdown( (comm), (t_up), (t_dn), (t_p2p) )
#  define CANOPY_PRINT_MIGRATE_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "migrate()", ::Canopy::Profiling::migrate_phase_entries() )
#  define CANOPY_PRINT_REBALANCE_TIMERS( comm ) \
       ::Canopy::Profiling::print_timing_table( \
           (comm), "rebalance()", ::Canopy::Profiling::rebalance_phase_entries() )
// The comm-plan and interaction-list breakdowns are pure level-2 detail:
// their timers are only populated by CANOPY_SCOPED_TIMER_DETAILED, which is a
// no-op below level 2. Skip the tables entirely there rather than printing a
// table full of zeros.
#  if CANOPY_PROFILING_LEVEL >= 2
#    define CANOPY_PRINT_COMMPLAN_TIMERS( comm ) \
         ::Canopy::Profiling::print_timing_table( \
             (comm), "CommunicationPlan::build()", \
             ::Canopy::Profiling::commplan_phase_entries() )
#    define CANOPY_PRINT_ILIST_TIMERS( comm ) \
         ::Canopy::Profiling::print_timing_table( \
             (comm), "DownwardSweep::build_interaction_list_device()", \
             ::Canopy::Profiling::ilist_phase_entries() )
#  else
#    define CANOPY_PRINT_COMMPLAN_TIMERS( comm )  do {} while ( 0 )
#    define CANOPY_PRINT_ILIST_TIMERS( comm )     do {} while ( 0 )
#  endif
// Detailed (level 2) and verbose (level 3) timer macros. They compile away
// to no-ops below the requested level so call sites can be left in place.
#  if CANOPY_PROFILING_LEVEL >= 2
#    define CANOPY_SCOPED_TIMER_DETAILED( key ) \
         ::Canopy::Profiling::ScopedTimer _canopy_timer_d_##__LINE__( (key) )
#  else
#    define CANOPY_SCOPED_TIMER_DETAILED( key ) do {} while ( 0 )
#  endif
#  if CANOPY_PROFILING_LEVEL >= 3
#    define CANOPY_SCOPED_TIMER_VERBOSE( key ) \
         ::Canopy::Profiling::ScopedTimer _canopy_timer_v_##__LINE__( (key) )
#  else
#    define CANOPY_SCOPED_TIMER_VERBOSE( key ) do {} while ( 0 )
#  endif
#else
#  define CANOPY_SCOPED_TIMER( key )            do {} while ( 0 )
#  define CANOPY_RESET_TIMERS()                 do {} while ( 0 )
#  define CANOPY_WTIME()                        0.0
#  define CANOPY_PRINT_SETUP_TIMERS( comm )     do {} while ( 0 )
#  define CANOPY_PRINT_UPWARD_TIMERS( comm )    do {} while ( 0 )
#  define CANOPY_PRINT_DOWNWARD_TIMERS( comm )  do {} while ( 0 )
#  define CANOPY_PRINT_P2P_TIMERS( comm )       do {} while ( 0 )
#  define CANOPY_PRINT_SOLVE_BREAKDOWN( comm, t_up, t_dn, t_p2p ) \
       do { (void)(comm); (void)(t_up); (void)(t_dn); (void)(t_p2p); } while(0)
#  define CANOPY_PRINT_MIGRATE_TIMERS( comm )   do {} while ( 0 )
#  define CANOPY_PRINT_REBALANCE_TIMERS( comm ) do {} while ( 0 )
#  define CANOPY_PRINT_COMMPLAN_TIMERS( comm )  do {} while ( 0 )
#  define CANOPY_PRINT_ILIST_TIMERS( comm )     do {} while ( 0 )
#  define CANOPY_SCOPED_TIMER_DETAILED( key )    do {} while ( 0 )
#  define CANOPY_SCOPED_TIMER_VERBOSE( key )     do {} while ( 0 )
#endif

#endif // CANOPY_PROFILING_HPP
