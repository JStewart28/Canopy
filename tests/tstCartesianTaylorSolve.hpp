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
// tstCartesianTaylorSolve — the solve-level accuracy gate for
// CartesianTaylorBasis. T4 of tasks/cartesian-taylor-basis.md.
//
// One multi-step FMM solve is driven through Solver at np 1-6 and its
// last-step field is compared against a brute-force O(N^2) SOFTENED direct
// sum, at two admissibilities:
//
//   matchesDirectSumThetaRef     mac_theta = 0.3, the reference treecode's
//                                admissibility. This is the matched-
//                                admissibility comparison, and the one the
//                                1e-3 accuracy claim is made against.
//   matchesDirectSumThetaCanopy  mac_theta = 0.5, Canopy's own frozen gate.
//                                Its deviation is measured and pinned; it is
//                                NOT expected to reach 1e-3 (see below).
//
// WHY THE FAR FIELD HERE IS SOFTENED AND THE NEAR FIELD IS NOT SPECIAL.
// LaplaceKernel's multipole far field is the UNSOFTENED 1/r kernel, so a
// solve with a positive softening has to keep every near pair out of the M2L
// (FmmConfig::near_softening_factor, default 4). CartesianTaylorBasis expands
// the SOFTENED kernel (r^2 + b)^{-1/2} directly, so that floor is not needed
// and is switched off here: near_softening_factor = 0. That is the whole
// point of the basis, and it is why the reference this file compares against
// is a softened sum rather than an unsoftened one:
//
//   phi_i        =  sum_{j != i} q_j (r^2 + b)^{-1/2}
//   grad phi_i   = -sum_{j != i} q_j d (r^2 + b)^{-3/2},  d = x_i - x_j
//
// with b = softening^2 — the same convention P2P uses (Canopy_P2P.hpp:803,
// :885) and the same sign convention tstLaplaceSolve.hpp:1535-1538 uses for
// the unsoftened case.
//
// THE SOFTENING IS EXPLICIT AND POSITIVE. FmmConfig::softening defaults to
// -1.0, which selects distribution-based auto-softening whose effective eps
// moves with the particle distribution; the tolerances below would then be
// unpinnable. CTS_SOFTENING is the downstream solver's 0.025.
//
// WHY THE TWO ARMS DO NOT LAND IN THE SAME PLACE. Canopy's MAC is
// R^2 theta^2 > 3 (w_a + w_b)^2, so equal-sized cells are admissible at
// R > 11.55 W for theta = 0.3 and at R > 6.93 W for theta = 0.5. Taylor
// truncation goes as (c W/R)^{p+1}, so the theta = 0.5 arm admits pairs the
// theta = 0.3 arm refuses and is necessarily the less accurate of the two.
// tasks/cartesian-taylor-basis-progress-log.md §T3 measured a single pair at
// R/W = 8 — just inside the theta = 0.5 MAC — at 2.34e-3 relative, ABOVE the
// 1e-3 bar. A whole-solve deviation is not a single-pair bound (the near
// field is exact and the global-scale normalization is over the whole field),
// so both arms are measured rather than extrapolated, but a theta = 0.5
// figure near 1e-3 is the expected result and not a defect.
// ===========================================================================

#include "Canopy_CartesianTaylorBasis.hpp"
#include "Canopy_Helpers.hpp"
#include "Canopy_Solver.hpp"

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <sstream>
#include <set>
#include <string>
#include <vector>

namespace Test
{
//---------------------------------------------------------------------------//

namespace CartesianTaylorSolveTest
{

// ---------------------------------------------------------------------------
// The configuration. The pinned theta = 0.5 constant below was measured at
// exactly this one, and its provenance comment names it again.
//
// CTS_NUM_PARTICLES is the GLOBAL total, sliced contiguously per rank, so the
// same physics problem is solved at every rank count. 8640 is divisible by
// every rank count from 1 to 6.
//
// CTS_NUM_PARTICLES and CTS_NCRIT ARE CHOSEN TOGETHER, TO MAKE THE theta =
// 0.3 ARM NON-VACUOUS. The tree refines while a cell holds more than ncrit
// particles, so a uniform set of N reaches depth d when N / 8^d ~ ncrit; at
// 8640 and ncrit = 8 that is depth 4, a 16^3 leaf grid. The near field at
// theta = 0.3 reaches 11.55 W = 5.77 cell widths, which is a neighbourhood of
// about 800 cells — under 20% of a 16^3 grid, so most pairs are far field. At
// depth 3 (an 8^3 grid, 512 cells) that same neighbourhood covers the WHOLE
// grid and only a handful of corner pairs stay admissible: the far field is
// then live by the m2l_n_unique_ops() > 0 guard while carrying almost none of
// the field, and the accuracy check passes without measuring anything. That
// is the failure mode the particle count exists to prevent, and it is why
// lowering CTS_NUM_PARTICLES to make the test cheaper is not a free change.
//
// CTS_DT and CTS_NUM_STEPS. The solve is multi-step so the operator cache is
// exercised across a topology change (risk R5): this basis's operators depend
// on unit_w, which is not part of the cache's key premise, and the only thing
// that saves it is set_root_half_width clearing the cache for a
// key_needs_level basis. The step schedule is
//
//   solve -> migrate -> solve -> REBALANCE -> solve -> migrate -> solve
//
// i.e. 4 solves with 3 intervening maintenance steps, the middle one a
// rebalance(). rebalance() repartitions, rebuilds the comm plan and
// invalidates the interaction list unconditionally, so the last two solves
// run against a tree that was torn down and rebuilt after the first operator
// table was constructed. tstLaplaceSolve.hpp:860-871 uses migrate() and never
// rebalance() for the opposite reason — it has a np 1-2 BITWISE gate and
// needs a single partition. This file has no bitwise gate, so it wants the
// repartition rather than avoiding it.
//
// CTS_DT is small: the point of the motion is to move the root bounding box
// (which empties the operator cache) and to change the tree topology, not to
// integrate anything physical. Charges are ONE-SIGNED, as
// tstLaplaceSolve.hpp:775-785 explains at length: a two-signed set at this
// softening still collapses, and a degenerate tree makes every check here
// pass vacuously.
// ---------------------------------------------------------------------------
static constexpr int CTS_P = 2; // the reference treecode's order

// The order the theta = 0.3 arm runs at, which is NOT the reference's.
//
// The reference treecode is order 2 and CTS_P stays 2 for the theta = 0.5 arm
// and for the particle-set seed. The theta = 0.3 arm is the one carrying the
// 1e-3 accuracy claim, and at p = 2 its GRADIENT cannot meet that claim for a
// structural reason: the gradient of a degree-p Taylor local is a
// degree-(p-1) polynomial, so grad phi truncates one order before phi, while
// the reference treecode has no target-side expansion at all and so has no
// such term. Its documented 1e-3 is a source-side-only figure. Raising this
// arm to p = 3 restores the comparison by giving grad phi the same truncation
// order the reference's velocity has. Measured at p = 2: 8.996e-03 gradient
// against the bar. See tasks/cartesian-taylor-basis-progress-log.md section T4.
static constexpr int CTS_P_THETA_REF = 3;
static constexpr int CTS_NCOMPS = 3;
static constexpr int CTS_NUM_PARTICLES = 8640; // global total
static constexpr int CTS_NCRIT = 8;
static constexpr int CTS_MAX_DEPTH = 6;
static constexpr int CTS_REPLICATION_DEPTH = 2;
static constexpr int CTS_NUM_STEPS = 4;
static constexpr double CTS_DT = 1.0e-5;

// ---------------------------------------------------------------------------
// THE SPATIAL EXTENT OF THE PARTICLE SET, AND WHY IT IS NOT [0.05, 0.95].
//
// This is the one configuration choice that decides whether this test can tell
// CartesianTaylorBasis apart from LaplaceKernel at all, and it was got WRONG
// first: the original [0.05, 0.95] (copied from tstLaplaceSolve.hpp) was
// measured on job f3YfdTuJH59H and the LaplaceKernel failure-direction arm did
// NOT fire — 1.26e-03 potential and 7.51e-03 gradient against this basis's
// 3.43e-04 and 8.10e-03, i.e. LaplaceKernel was 3.7x worse on the potential
// and slightly BETTER on the gradient. T4's failure direction requires orders
// of magnitude.
//
// The cause is dimensionless and has nothing to do with the particle count.
// Canopy's MAC is R^2 theta^2 > 3 (w_a + w_b)^2, so the CLOSEST admissible
// pair sits at R = 11.55 W (theta = 0.3), and the unsoftened far field's
// relative error from ignoring b is b / (2 R^2). What decides whether that is
// large is therefore eps / W — the softening measured in cell half-widths —
// and nothing else. With a half-span h the root half-width is 1.2 h (the 0.1
// per-face padding included), a depth-4 leaf is W = 1.2 h / 16, and the
// closest admissible separation is R = 0.866 h, i.e. R / eps = 34.6 h.
//
// TWO REQUIREMENTS PULL OPPOSITE WAYS, and both are stated in T4:
//   (a) the failure direction must fail by orders of magnitude, which wants
//       the closest admissible pair at a FEW eps — a SMALL h;
//   (b) the theta = 0.3 gradient must meet 1e-3, which gets harder as the
//       softening comes to dominate the expansion parameter — a LARGE h.
//
// h = 0.1155 IS AN ANCHOR, NOT A FIT. It is the h at which the closest
// admissible pair sits at exactly R = 4 eps — the DEFAULT
// FmmConfig::near_softening_factor, i.e. the precise separation at which
// Canopy itself declares an unsoftened far field unsafe and forces the pair
// back to softened P2P. A basis that is accurate there while LaplaceKernel is
// not is exactly the claim this test exists to make. The value was fixed on
// that reasoning BEFORE the sweep below was run, and the sweep then confirmed
// it satisfies both requirements rather than being chosen because it does.
//
// Swept at theta = 0.3 on job f3YfvsefN86T, np 1 and 2 (this basis at p = 3,
// LaplaceKernel at p = 2, same particle set, same everything else):
//
//   h       R/eps   CT p=3 gradient    LaplaceKernel p=2 potential   ratio
//   0.060   2.08    1.1412e-03  MISS   6.907e-02                     3171x
//   0.1155  4.00    7.0132e-04  PASS   1.894e-02                      999x
//   0.231   8.00    7.5834e-04  PASS   4.728e-03                      207x
//
// The failure direction weakens monotonically with h, as b / (2 R^2) requires;
// the gradient has a shallow minimum near the anchor. h = 0.1155 clears the
// bar with a 1.43x margin and still fails LaplaceKernel by three orders.
//
// NOTHING ELSE ABOUT THE PROBLEM CHANGES WITH h. The tree is a function of the
// dimensionless geometry, and the sweep says so directly: n_cells 2936 / 2913
// / 2916 and realized keys 26260 / 26180 / 26570 across the three spans.
//
// CTS_DT is derived from h rather than fixed, by cts_dt_for_half_span below.
// Self-gravity gives g ~ M / L^2 and hence a dynamical time ~ sqrt(L^3 / M),
// so dt scales as L^(3/2) and the span sweep above compared spans at a
// constant dimensionless trajectory. CTS_DT = 1.0e-5 is the value AT
// CTS_POS_HALF_SPAN, and it is worth being exact about what it is not: it was
// originally calibrated at h = 0.06, so carrying the same number to h = 0.1155
// makes the shipped trajectory 2.67x SHORTER in dimensionless terms than that
// calibration. That is deliberate and costs nothing here — no claim this file
// makes depends on dt, which only has to move the root box (so that
// set_root_half_width empties the operator cache for a key_needs_level basis,
// R5) and perturb the topology. It does, in two separate senses that T4
// conflated: the root half-width differs between the two ARMS in its 8th
// significant figure, 0.138419475 against 0.138419418, which is the particles
// having moved under two different fields — but it also drifts ACROSS STEPS by
// -0.118% on this trajectory (0.138583467 to 0.138419475 over the four solves,
// measured per step by T5 on job f3ZcosWuders), which is the 4th significant
// figure and not the 8th. A body wanting a MORE visibly drifting box asks for
// one through CTS_DT_SCALE_DRIFT, a runtime multiplier; CTS_DT itself is not
// raised, because both pinned tolerances were measured at this value.
// ---------------------------------------------------------------------------
static constexpr double CTS_POS_CENTER = 0.5;
static constexpr double CTS_POS_HALF_SPAN = 0.1155;

// The half-span is a RUNTIME parameter of the harness, defaulting to this
// constant, so that a diagnostic arm can sweep the domain without editing the
// code under test. `dt` is derived from it rather than fixed, by the L^(3/2)
// law above, so every span runs the same dimensionless trajectory and the
// arms stay comparable.
inline double cts_dt_for_half_span( double half_span )
{
    const double ratio = half_span / CTS_POS_HALF_SPAN;
    return CTS_DT * ratio * std::sqrt( ratio );
}

// ---------------------------------------------------------------------------
// THE TRAJECTORY AMPLIFIER FOR THE OPERATOR-CACHE MEASUREMENT (T5, risk R6),
// AND WHY IT IS A MULTIPLIER RATHER THAN A LARGER CTS_DT.
//
// The cache measurement needs a root bounding box that drifts VISIBLY between
// rebuilds, which the shipped trajectory does not give: at dt_scale = 1 the
// root half-width moves in its 8th significant figure over the four solves,
// enough to trip set_root_half_width's exact-double comparison but not enough
// to distinguish "the box moved" from "the box's last bit moved".
//
// CTS_DT IS NOT RAISED, deliberately. cts_dt_for_half_span above reads it on
// behalf of BOTH gating arms, and CTS_DEV_TOL_THETA_REF (the 1e-3 bar itself,
// met with a 1.41x margin) and CTS_DEV_TOL_THETA_CANOPY were both measured at
// CTS_DT = 1.0e-5. Raising the constant would move the trajectory under those
// pinned tolerances and silently change what the T4 gate means. So the
// amplification is a RUNTIME multiplier on the L^(3/2)-scaled dt, defaulting
// to 1.0 on runArm, which leaves both gating arms on the exact trajectory
// they were measured on while letting a measurement body ask for a longer
// one. The L^(3/2) scaling stays in cts_dt_for_half_span, so a measurement
// arm at another span still runs a constant dimensionless trajectory.
//
// 3.0 IS PINNED FROM A SWEEP, NOT CHOSEN. Probe job f3ZcosWuders, theta = 0.5,
// p = 2, np 1-2, reading builder_root_half_width off the [ct-cache] lines at
// step 0..3 (displacement goes as dt^2 under symplectic Euler from rest, so
// the drift is quadratic in this multiplier):
//
//   dt_scale  per-step drift in the root half-width   net      verdict
//   1         -0.020%, -0.039%, -0.059%               -0.118%  too small
//   3         -0.177%, -0.349%, -0.399%               -0.922%  SHIPPED
//   10        -1.574%, -2.927%, -4.630%               -8.879%  caps out
//   30        -12.9%,  -29.0%,  +252%                 +118%    degenerate
//
// At 1 the box moves only in its 5th significant figure per build. At 10 the
// theta = 0.3 arm's cache reaches 32528 and then EXACTLY 32768 operators — the
// effective operator-count cap — so the cache overflows, is emptied and
// refilled, which overlays that mechanism on the R6 measurement and clamps
// n_unique_ops; the same run at theta = 0.5 is fine, but one constant keeps
// the two arms comparable. At 30 the cloud collapses through its own centre
// and re-expands (the box more than doubles on the last step) and the
// distribution is no longer the one the configuration was chosen for. 3 moves
// the 4th significant figure at every build, leaves the cap unbound in both
// arms, and keeps the contraction monotone and under 1%.
//
// Worth recording because the T4 note here previously implied otherwise: the
// drift at dt_scale = 1 is NOT eighth-figure. That figure was the difference
// between the two ARMS' final boxes at a shared trajectory; the drift ACROSS
// STEPS is -0.118%, the 4th significant figure, already enough to empty the
// cache. And the measurement's conclusion does not depend on this constant at
// all — the cache retained zero keys at every dt_scale in the sweep above.
// See section T5 of tasks/cartesian-taylor-basis-progress-log.md.
// ---------------------------------------------------------------------------
static constexpr double CTS_DT_SCALE_DRIFT = 3.0;

// The softening LENGTH, eps. b = eps^2 is what is added to r^2. The
// downstream solver's value; stated as a length because that is what
// FmmConfig::softening is (P2P and the basis each square it themselves).
static constexpr double CTS_SOFTENING = 0.025;

// The two admissibilities. 0.3 is treecode.py's Barnes-Hut theta; 0.5 is
// Canopy's FmmConfig default and the value tstLaplaceSolve freezes.
static constexpr double CTS_THETA_REF = 0.3;
static constexpr double CTS_THETA_CANOPY = 0.5;

// ---------------------------------------------------------------------------
// THE ACCURACY BAR, which is not a measurement.
//
// 1e-3 relative is the reference treecode's DOCUMENTED accuracy at its own
// order (2) and its own admissibility (theta = 0.3) — README.md:71 and
// PHYSICS.md:137 of the downstream solver's repository, with 5.9e-4 / 1.1e-3
// / 9.4e-4 measured at N = 642 / 2562 / 10242 in PARALLELIZATION.md:24-30.
// See tasks/cartesian-taylor-basis.md, "The reference implementation, and
// what it fixes".
//
// This is the exit criterion of T4 and it is not a tolerance to be tuned. The
// static_assert below is what stops a later session from raising the pinned
// theta = 0.3 constant past it to accommodate a miss; if the measurement
// moves above the bar, the diagnostics to work are R1 and R2 in
// tasks/cartesian-taylor-basis.md, in that order.
// ---------------------------------------------------------------------------
static constexpr double CTS_REFERENCE_BAR = 1.0e-3;

// ---------------------------------------------------------------------------
// MEASURED, THEN PINNED.
//
// Measured at the configuration above and nowhere else: 8640 particles global
// on a cube of half-span 0.1155 about 0.5, ncrit = 8, max_depth = 6,
// replication_depth = 2, softening = 0.025 (b = 6.25e-4) with
// near_softening_factor = 0, NComps = 3, 4 solves with migrate / rebalance /
// migrate between them, dt derived by cts_dt_for_half_span, charges one-signed
// on [0.5, 1.5] drawn per component from seed 90210 + CTS_P, SERIAL backend.
// Each figure is the worst of potential and gradient, normalized by the GLOBAL
// field scale as tstLaplaceSolve.hpp:1546-1552 normalizes.
//
// CTS_DEV_TOL_THETA_REF IS THE BAR ITSELF, not a measurement, because the bar
// is T4's exit criterion. The theta = 0.3 arm runs at CTS_P_THETA_REF = 3 and
// achieves 7.0717918545e-04 on the gradient and 1.9263340835e-05 on the
// potential (tree-opt V1, flux jobs f3cajPhDd7dZ and f3cajPqbu44f: identical
// over three runs at SERIAL np 1-6 and HIP np 1-4), so it clears the bar by
// 1.41x. It is NOT pinned at 2x the measurement — that would be 1.41e-03,
// above the bar, which would be a weaker gate than the criterion itself.
//
// WHY THAT ARM IS AT p = 3 WHILE THE REFERENCE IS ORDER 2. At p = 2 its
// gradient is 8.996e-03, a factor of 9 over the bar, and that is structural
// rather than a defect: the gradient of a degree-p Taylor local is a
// degree-(p-1) polynomial, so grad phi truncates one order before phi, while
// the reference treecode has NO target-side expansion and so carries no such
// term — its documented 1e-3 velocity figure is source-side-only, the same
// truncation order as this solve's POTENTIAL, which meets the bar at p = 2.
// Measured rather than argued, and R1 / R2 / R4 were all excluded first; the
// full attribution is in tasks/cartesian-taylor-basis-progress-log.md
// section T4. Raising this arm to p = 3 gives grad phi the order the
// reference's velocity has, which is what makes the comparison a comparison.
//
// CTS_DEV_TOL_THETA_CANOPY is 2x the worst measured theta = 0.5 figure,
// 1.8651551291e-02 (gradient; the potential is 9.9666786091e-04), identical
// over three runs at SERIAL np 1-6 and HIP np 1-4 (tree-opt V1, flux jobs
// f3cajPhDd7dZ and f3cajPqbu44f); 3.74e-02 is 2.005x it. That arm stays at CTS_P = 2, the reference's order, because its job
// is to record what Canopy's own default admissibility delivers rather than to
// meet a bar, and it has no bar to meet. It lands ABOVE the 1e-3 bar on both
// fields, which is the expected ordering and the whole point of running two
// arms: the reference's figure transfers at matched admissibility and nowhere
// else.
// ---------------------------------------------------------------------------
static constexpr double CTS_DEV_TOL_THETA_REF = CTS_REFERENCE_BAR;
static constexpr double CTS_DEV_TOL_THETA_CANOPY = 3.74e-02;

static_assert( CTS_DEV_TOL_THETA_REF <= CTS_REFERENCE_BAR,
               "The pinned theta = 0.3 tolerance is above the reference "
               "treecode's documented 1e-3 accuracy. T4's exit criterion is "
               "that bar, not this constant; raising this past it silently "
               "changes what the test means. Work R1 and R2 in "
               "tasks/cartesian-taylor-basis.md instead." );

// THE DRIFT CASES' BOUNDS (B2 of tasks/tree-opt.md, R9, R10). Relative to
// the global field scale, worst of potential and gradient, as the gating arms.
// Measured on each case's OWN trajectory (CTS_DT_SCALE_DRIFT, p = CTS_P = 2
// at both angles), not inherited from the gating arms. Each is 2x the worst
// over SERIAL np 1-6 (flux job f3civx1CZ2qD) and HIP np 1-4 (f3civx9mCtEj),
// rounded up at the third figure; the gradient is the worst field in every
// case, and every figure agrees across np and backend to 12 figures:
//
//   case                  knob  max_grad_dev       max_pot_dev       bound
//   drift theta 0.5       off   1.8799053015e-02   1.0217956014e-03  3.76e-02
//   drift theta 0.3       off   9.5675103599e-03   3.3292179793e-04  1.92e-02
//   drift_q theta 0.5     on    1.8211525767e-02   1.0861234562e-03  3.65e-02
//   drift_q theta 0.3     on    7.6584280953e-03   2.1453247968e-04  1.54e-02
//
// The knob-on figures are a different tree's (root half-width 0.25 against
// 0.1386), so they are not the knob-off figures with the cache kept.
static constexpr double CTS_DEV_TOL_DRIFT_THETA_CANOPY = 3.76e-02;
static constexpr double CTS_DEV_TOL_DRIFT_THETA_REF = 1.92e-02;
static constexpr double CTS_DEV_TOL_DRIFT_Q_THETA_CANOPY = 3.65e-02;
static constexpr double CTS_DEV_TOL_DRIFT_Q_THETA_REF = 1.54e-02;

// AoSoA member indices. Velocity and GlobalId exist for the time loop:
// GlobalId is what pairs a particle back to the global set after migration
// has scrambled the local ordering.
enum FieldIdx
{
    Position = 0,
    Charge = 1,
    Velocity = 2,
    GlobalId = 3
};

// The solver under test.
//
// PARAMETERIZED ON THE ORDER AND THE BASIS, and not because the shipped tests
// need it: both pass CTS_P and CartesianTaylorBasis. It is parameterized so
// that a DIAGNOSTIC arm — the LaplaceKernel failure direction this task
// records, or an order sweep — is an added TEST body rather than an edit to
// the harness, and so that T5's measurement body can drive the same multi-step
// solve without copying it. The particle set does NOT depend on either
// parameter (the seed is 90210 + CTS_P, a constant), so every arm solves the
// same physics problem and their deviations are directly comparable.
template <class MemorySpace, class ExecutionSpace, int P,
          template <class, int, int> class Basis>
using solver_type =
    Canopy::Solver<MemorySpace, ExecutionSpace, double, P, CTS_NCOMPS, Basis>;

// ---------------------------------------------------------------------------
// The gathered last-step state, on rank 0 only, in GlobalId order.
// ---------------------------------------------------------------------------
struct GatheredState
{
    bool valid = false;
    std::string err;
    int n = 0;
    std::vector<double> pos; // 3 * n
    std::vector<double> chg; // NComps * n
    std::vector<double> pot; // NComps * n
    std::vector<double> grad; // 3 * NComps * n
};

// ---------------------------------------------------------------------------
// C1 of tasks/tree-opt.md: one rank's M2L figures from a run of
// with_cartesian_taylor_solve. Times in s, from the profiling timer totals
// (the registry itself is reset inside solve()): 0 if the timer did not run,
// the -1 sentinel if its level is not compiled in.
// ---------------------------------------------------------------------------
struct M2LPathTiming
{
    // ilist_s4_op_table_build (level 2) over the cold first solve.
    double cold_op_table_build_s = -1.0;
    // m2l_kernel (level 1) over a warm re-solve of the unchanged last tree.
    double warm_m2l_kernel_s = -1.0;
    // At the warm re-solve: total_m2l_pair_count(), the fallback-path share
    // of it, and the columns admitted.
    long long pairs = 0;
    long long fallback_pairs = 0;
    int n_unique_ops = 0;
};

inline void cts_reset_timer_totals()
{
#ifdef CANOPY_ENABLE_PROFILING
    Canopy::Profiling::reset_timer_totals();
#endif
}

inline double cts_m2l_kernel_s()
{
#ifdef CANOPY_ENABLE_PROFILING
    const auto& reg = Canopy::Profiling::timer_totals();
    auto it = reg.find( Canopy::Profiling::TIMER_M2L_KERNEL );
    return it == reg.end() ? 0.0 : it->second;
#else
    return -1.0;
#endif
}

inline double cts_op_table_build_s()
{
#if defined( CANOPY_ENABLE_PROFILING ) && CANOPY_PROFILING_LEVEL >= 2
    const auto& reg = Canopy::Profiling::timer_totals();
    auto it = reg.find( Canopy::Profiling::TIMER_ILIST_S4_OP_TABLE_BUILD );
    return it == reg.end() ? 0.0 : it->second;
#else
    return -1.0;
#endif
}

// ---------------------------------------------------------------------------
// Drive the configuration above at `mac_theta` for CTS_NUM_STEPS solves and
// hand the gathered last-step state to `after`. `quantize_root_half_width`
// sets FmmConfig's knob of that name (B2 of tasks/tree-opt.md); every case
// that predates it runs with it off. `m2l_op_count_cap` >= 0 sets
// FmmConfig::m2l_op_count_cap (C1); negative leaves its default. A non-null
// `timing` resets the profiling timers before the first solve, re-solves the
// last tree once more after the loop, and fills `timing` (C1).
//
// Every rank asserts its own far field was live before anything is compared.
// ---------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, int P,
          template <class, int, int> class Basis, class Fn>
void with_cartesian_taylor_solve( double mac_theta, double pos_half_span,
                                  double dt_scale, Fn&& after,
                                  bool quantize_root_half_width = false,
                                  int m2l_op_count_cap = -1,
                                  M2LPathTiming* timing = nullptr )
{
    using Scalar = double;
    using DataTypes = Cabana::MemberTypes<Scalar[3],          // Position
                                          Scalar[CTS_NCOMPS], // Charge
                                          Scalar[3],          // Velocity
                                          int>;               // GlobalId
    using AoSoA_t = Cabana::AoSoA<DataTypes, MemorySpace>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t = solver_type<MemorySpace, ExecutionSpace, P, Basis>;

    int rank = 0, nprocs = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const int n_total = CTS_NUM_PARTICLES;

    // The global particle set, generated identically on every rank at every
    // rank count. Positions on a cube of half-span pos_half_span about
    // CTS_POS_CENTER; charges one-signed on
    // [0.5, 1.5], drawn INDEPENDENTLY PER COMPONENT so that a component-
    // crosstalk bug in the M2L accumulator's (component, set) flattening
    // shows up as a wrong field rather than as three copies of a right one.
    std::vector<double> g_pos( 3 * n_total );
    std::vector<double> g_chg( CTS_NCOMPS * n_total );
    {
        std::mt19937 gen( 90210 + CTS_P );
        std::uniform_real_distribution<double> pos_dist(
            CTS_POS_CENTER - pos_half_span, CTS_POS_CENTER + pos_half_span );
        std::uniform_real_distribution<double> q_dist( 0.5, 1.5 );
        for ( int i = 0; i < n_total; i++ )
        {
            g_pos[3 * i + 0] = pos_dist( gen );
            g_pos[3 * i + 1] = pos_dist( gen );
            g_pos[3 * i + 2] = pos_dist( gen );
            for ( int c = 0; c < CTS_NCOMPS; c++ )
                g_chg[CTS_NCOMPS * i + c] = q_dist( gen );
        }
    }

    const int i_begin = rank * n_total / nprocs;
    const int i_end = ( rank + 1 ) * n_total / nprocs;
    const int n_local_initial = i_end - i_begin;

    AoSoA_ht particles_h( "particles_h", n_local_initial );
    {
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );
        for ( int i = 0; i < n_local_initial; i++ )
        {
            const int g = i_begin + i;
            for ( int d = 0; d < 3; d++ )
            {
                hp( i, d ) = g_pos[3 * g + d];
                hv( i, d ) = 0.0;
            }
            for ( int c = 0; c < CTS_NCOMPS; c++ )
                hq( i, c ) = g_chg[CTS_NCOMPS * g + c];
            hid( i ) = g;
        }
    }
    AoSoA_t particles( "particles", n_local_initial );
    Cabana::deep_copy( particles, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = CTS_NCRIT;
    cfg.max_depth = CTS_MAX_DEPTH;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = CTS_REPLICATION_DEPTH;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = mac_theta;
    // An EXPLICIT positive softening: the default -1.0 selects auto-softening
    // and the tolerances would not be pinnable. See the header.
    cfg.softening = CTS_SOFTENING;
    // 0 disables the near-field softening floor. LaplaceKernel needs that
    // floor because its far field is unsoftened; this basis's far field is
    // the softened kernel itself, so the floor would only narrow the far
    // field for no reason and hide exactly what this test measures.
    cfg.near_softening_factor = 0.0;
    cfg.quantize_root_half_width = quantize_root_half_width;
    if ( m2l_op_count_cap >= 0 )
        cfg.m2l_op_count_cap = m2l_op_count_cap;
    // At cap 0 no column is built and every pair takes m2l_translate.
    const bool no_columns = m2l_op_count_cap == 0;

    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<Position, Charge>( particles, n_local_initial );

    // B2's per-build cache check: the keys realized since the sweep's root
    // half-width last changed (the cache's key set, absent a cap overflow),
    // and the cumulative build count and width at the previous solve.
    std::set<std::array<int, 5>> cached_keys;
    long long prev_keys_built = 0;
    double prev_sweep_hw = 0.0;

    // -----------------------------------------------------------------------
    // The step loop: solve -> migrate -> solve -> rebalance -> solve ->
    // migrate -> solve. The update and the maintenance are omitted after the
    // last solve, as tstLaplaceSolve.hpp:872-890 omits them, because every
    // check below reads that solve's field and maintenance would overwrite
    // the locals and the operator table while the update would move the
    // particles away from the positions the field was evaluated at.
    // -----------------------------------------------------------------------
    for ( int step = 0; step < CTS_NUM_STEPS; step++ )
    {
        if ( timing && step == 0 )
            cts_reset_timer_totals();
        solver.template solve<Position, Charge>(
            particles, Canopy::SolveOutputs::PotentialAndGradient );
        if ( timing && step == 0 )
            timing->cold_op_table_build_s = cts_op_table_build_s();

        // -------------------------------------------------------------------
        // THE PER-STEP OPERATOR-CACHE MEASUREMENT (T5, risk R6).
        //
        // Tagged [ct-cache] and NOT [ct-solve]: that tag belongs to the
        // once-per-run configuration echo below the loop, and a later session
        // greps for one or the other.
        //
        // Read INSIDE the loop, after each solve(). A single end-of-run read
        // cannot substitute for this: _m2l_op_keys_built is CUMULATIVE and is
        // never reset by clear_m2l_op_cache()
        // (src/Canopy_DownwardSweep.hpp:682-686), so an end-of-run value is a
        // total over every build and carries no per-build figure. The
        // per-step INCREMENT of keys_built, read against cache_size, is what
        // says whether the cache retained anything across a rebuild: on a
        // basis whose cache survived, keys_built stops climbing while
        // ilist_builds keeps going up (that is exactly T9's measured zero,
        // tasks/abstract-solver-backend-progress-log.md section T9).
        //
        // Both root half-widths are printed because the CLEARING RULE reads
        // the sweep's copy: Solver::_push_root_half_width()
        // (src/Canopy_Solver.hpp:756-770) pushes the builder's box into
        // DownwardSweep::set_root_half_width() before every _downward.setup(),
        // and that setter empties the whole cache on ANY change — an exact
        // double comparison — for a key_needs_level basis
        // (src/Canopy_DownwardSweep.hpp:406-416). This basis declares
        // key_needs_level = true, so the two numbers agreeing while they drift
        // is the mechanism R6 describes, visible in one line.
        //
        // The harness is shared, so both gating arms emit this line too. That
        // is harmless: it is echo-only, and the one assertion below holds in
        // every arm.
        // -------------------------------------------------------------------
        {
            const auto& ds_step = solver.downward();
            const double step_root_hw = solver.builder().root_half_width();

            std::printf( "[ct-cache] theta=%.17g p_order=%d half_span=%.17g "
                         "nprocs=%d rank=%d step=%d dt_scale=%.17g dt=%.17g "
                         "keys_built=%lld cache_size=%d ilist_builds=%d "
                         "n_unique_ops=%d sweep_root_half_width=%.17g "
                         "builder_root_half_width=%.17g\n",
                         mac_theta, P, pos_half_span, nprocs, rank, step,
                         dt_scale,
                         dt_scale * cts_dt_for_half_span( pos_half_span ),
                         ds_step.m2l_op_keys_built_count(),
                         ds_step.m2l_op_cache_size(),
                         ds_step.interaction_list_build_count(),
                         ds_step.m2l_n_unique_ops(),
                         ds_step.root_half_width(), step_root_hw );
            std::fflush( stdout );

            // THE FAILURE DIRECTION FOR THIS MEASUREMENT. A zero here would
            // mean no operator was ever constructed, so every per-step
            // increment below is a difference of zeros and the whole
            // measurement is vacuous — a green run that measured nothing.
            //
            // EXPECT and not ASSERT, for the same reason the n_unique_ops
            // guard below the loop is non-fatal: a fatal assertion returns
            // from this function and the MPI_Gather/MPI_Gatherv below are
            // COLLECTIVE, so one rank leaving early hangs every other rank
            // until the job's walltime and destroys the log these numbers
            // have to be read out of.
            // THE CACHE RULE, per build (B2). A changed width empties the
            // cache, so the build makes every admitted column; an unchanged
            // one keeps it, so the build makes exactly the admitted keys the
            // cache has not seen since the last change -- 0 when the key set
            // did not grow. Printed in both knob states; the knob decides
            // only how often the width changes.
            {
                const long long inc =
                    ds_step.m2l_op_keys_built_count() - prev_keys_built;
                const bool width_changed =
                    step == 0 || ds_step.root_half_width() != prev_sweep_hw;
                if ( width_changed )
                    cached_keys.clear();
                long long new_keys = 0;
                for ( const auto& k : ds_step.m2l_realized_keys() )
                    new_keys += cached_keys
                                        .insert( { k.max_d, k.dd, k.ii, k.jj,
                                                   k.kk } )
                                        .second
                                    ? 1
                                    : 0;
                std::printf( "[ct-cache-inc] theta=%.17g p_order=%d "
                             "nprocs=%d rank=%d step=%d dt_scale=%.17g "
                             "quantize=%d width_changed=%d "
                             "keys_built_inc=%lld new_keys=%lld "
                             "n_unique_ops=%d sweep_root_half_width=%.17g\n",
                             mac_theta, P, nprocs, rank, step, dt_scale,
                             quantize_root_half_width ? 1 : 0,
                             width_changed ? 1 : 0, inc, new_keys,
                             ds_step.m2l_n_unique_ops(),
                             ds_step.root_half_width() );
                std::fflush( stdout );
                if ( width_changed )
                    EXPECT_EQ( inc, ds_step.m2l_n_unique_ops() )
                        << "step " << step << ": the width changed, so every "
                           "admitted column must have been rebuilt (rank "
                        << rank << ")";
                else
                    EXPECT_EQ( inc, new_keys )
                        << "step " << step << ": the width is unchanged, so "
                           "only keys the cache had not seen may be built "
                           "(rank "
                        << rank << ")";
                prev_keys_built = ds_step.m2l_op_keys_built_count();
                prev_sweep_hw = ds_step.root_half_width();
            }

            if ( step == 0 && no_columns )
                EXPECT_EQ( ds_step.m2l_op_keys_built_count(), 0 )
                    << "a column was built at cap 0 (rank " << rank << ")";
            else if ( step == 0 )
                EXPECT_GT( ds_step.m2l_op_keys_built_count(), 0 )
                    << "m2l_op_keys_built_count() is 0 after the first "
                       "solve: no M2L operator was ever built, so the "
                       "per-step cache measurement is vacuous (theta="
                    << mac_theta << " nprocs=" << nprocs
                    << " rank=" << rank << ")";
        }

        if ( step + 1 == CTS_NUM_STEPS )
            break;

        // Symplectic Euler on COMPONENT 0's gradient. The other two
        // components are carried for their own sake — they are solved and
        // checked, but they do not move anything, so the trajectory stays a
        // function of one field and is reproducible across rank counts up to
        // reassociation.
        const int n_local = solver.num_local_particles();
        auto positions = Cabana::slice<Position>( particles );
        auto velocities = Cabana::slice<Velocity>( particles );
        auto grad = solver.gradient();
        const double dt_local =
            dt_scale * cts_dt_for_half_span( pos_half_span );
        Kokkos::parallel_for(
            "CartesianTaylorSolve::integrate",
            Kokkos::RangePolicy<ExecutionSpace>( 0, n_local ),
            KOKKOS_LAMBDA( int i ) {
                for ( int d = 0; d < 3; d++ )
                {
                    velocities( i, d ) += dt_local * grad( i, 0, d );
                    positions( i, d ) += dt_local * velocities( i, d );
                }
            } );
        Kokkos::fence();

        // The middle maintenance step is the rebalance. It is what
        // repartitions, rebuilds the comm plan and invalidates the
        // interaction list, so the last two solves face an operator table
        // built from scratch after the root box has moved (R5).
        if ( step == 1 )
            solver.template rebalance<Position>( particles );
        else
            solver.template migrate<Position>( particles );
    }

    // The warm re-solve: nothing moved, so the interaction list and the
    // operator table must be reused as they stand.
    if ( timing )
    {
        const auto& dw = solver.downward();
        const int builds = dw.interaction_list_build_count();
        const long long built = dw.m2l_op_keys_built_count();
        cts_reset_timer_totals();
        solver.template solve<Position, Charge>(
            particles, Canopy::SolveOutputs::PotentialAndGradient );
        timing->warm_m2l_kernel_s = cts_m2l_kernel_s();
        timing->pairs = dw.total_m2l_pair_count();
        timing->fallback_pairs = dw.total_fallback_pair_count();
        timing->n_unique_ops = dw.m2l_n_unique_ops();
        EXPECT_EQ( dw.interaction_list_build_count(), builds )
            << "the warm re-solve rebuilt the interaction list (rank " << rank
            << ")";
        EXPECT_EQ( dw.m2l_op_keys_built_count(), built )
            << "the warm re-solve built a column (rank " << rank << ")";
    }

    const auto& ds = solver.downward();
    const int n_unique_ops = ds.m2l_n_unique_ops();
    const long long fallback_pairs = ds.total_fallback_pair_count();

    const double root_hw = solver.builder().root_half_width();

    // Always echo, so a later failure is attributable from a ctest -V log
    // without a rebuild (T4 step 6). A non-zero fallback count is NOT a
    // failure — T3's m2l_fused_vs_fallback proves the two paths agree
    // bitwise — but it changes which arithmetic ran, so it must be visible
    // (R4). At P_ORDER = 2 the count cap (32768) binds far above any
    // realized key count, so 0 is the expected value.
    std::printf( "[ct-solve] theta=%.17g p_order=%d half_span=%.17g "
                 "nprocs=%d rank=%d steps=%d "
                 "n_particles=%d ncrit=%d max_depth=%d softening=%.17g "
                 "n_cells=%zu root_half_width=%.17g n_unique_ops=%d "
                 "fallback_pairs=%lld op_cap=%d\n",
                 mac_theta, P, pos_half_span, nprocs, rank, CTS_NUM_STEPS,
                 CTS_NUM_PARTICLES,
                 CTS_NCRIT, CTS_MAX_DEPTH, CTS_SOFTENING,
                 solver.builder().cells().size(), root_hw, n_unique_ops,
                 fallback_pairs, ds.m2l_effective_op_cap() );
    std::fflush( stdout );

    const std::string tag = "(theta=" + std::to_string( mac_theta ) +
                            " nprocs=" + std::to_string( nprocs ) +
                            " rank=" + std::to_string( rank ) + ")";

    // The degeneracy guard, on EVERY rank and in BOTH arms. Canopy's MAC is
    // R^2 theta^2 > 3 (w_a + w_b)^2, so theta = 0.3 needs R > 11.55 W against
    // 6.93 W at theta = 0.5; a tree too shallow for the tighter MAC admits no
    // pair at all, and the accuracy comparison below would then be a test of
    // P2P. See tstLaplaceSolve.hpp:1211-1212, which asserts the same thing
    // for the same reason.
    //
    // EXPECT and not ASSERT, deliberately. A fatal assertion returns from this
    // function, and the MPI_Gather/MPI_Gatherv below are COLLECTIVE: one rank
    // leaving early would hang every other rank until the job's walltime,
    // which destroys the very log the failure has to be read out of. The
    // non-fatal form fails the test and still lets the gather complete.
    if ( no_columns )
    {
        EXPECT_EQ( n_unique_ops, 0 ) << "a column was admitted at cap 0 " << tag;
        EXPECT_GT( fallback_pairs, 0 )
            << "no pair reached the fallback at cap 0, so the far field was "
               "never evaluated "
            << tag;
    }
    else
        EXPECT_GT( n_unique_ops, 0 )
            << "m2l_n_unique_ops() is 0: no pair is MAC-admissible, so the far "
               "field this test exists to measure was never evaluated and the "
               "direct-sum comparison below would pass vacuously "
            << tag;

    // -----------------------------------------------------------------------
    // Gather the last-step state to rank 0 in GlobalId order. Particles pair
    // to the global set by GlobalId and by nothing else: migration scrambles
    // the local ordering and the solve has moved the particles.
    // -----------------------------------------------------------------------
    GatheredState gs;
    {
        const int n_local = solver.num_local_particles();
        auto positions = Cabana::slice<Position>( particles );
        auto charges = Cabana::slice<Charge>( particles );
        auto gids = Cabana::slice<GlobalId>( particles );
        auto h_pos = Canopy::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          positions, "h_pos" );
        auto h_chg = Canopy::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          charges, "h_chg" );
        auto h_gid = Canopy::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          gids, "h_gid" );
        auto h_pot = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          solver.potential() );
        auto h_grad = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           solver.gradient() );

        std::vector<double> l_pos( 3 * n_local );
        std::vector<double> l_chg( CTS_NCOMPS * n_local );
        std::vector<double> l_pot( CTS_NCOMPS * n_local );
        std::vector<double> l_grad( 3 * CTS_NCOMPS * n_local );
        std::vector<int> l_gid( n_local );
        for ( int i = 0; i < n_local; i++ )
        {
            for ( int d = 0; d < 3; d++ )
                l_pos[3 * i + d] = h_pos( i, d );
            for ( int c = 0; c < CTS_NCOMPS; c++ )
            {
                l_chg[CTS_NCOMPS * i + c] = h_chg( i, c );
                l_pot[CTS_NCOMPS * i + c] = h_pot( i, c );
                for ( int d = 0; d < 3; d++ )
                    l_grad[3 * ( CTS_NCOMPS * i + c ) + d] = h_grad( i, c, d );
            }
            l_gid[i] = h_gid( i );
        }

        std::vector<int> all_n( nprocs, 0 );
        MPI_Gather( &n_local, 1, MPI_INT, all_n.data(), 1, MPI_INT, 0,
                    MPI_COMM_WORLD );
        std::vector<int> c1( nprocs, 0 ), d1( nprocs, 0 );
        std::vector<int> c3( nprocs, 0 ), d3( nprocs, 0 );
        std::vector<int> cq( nprocs, 0 ), dq( nprocs, 0 );
        std::vector<int> cg( nprocs, 0 ), dg( nprocs, 0 );
        int total = 0;
        if ( rank == 0 )
        {
            for ( int k = 0; k < nprocs; k++ )
            {
                c1[k] = all_n[k];
                c3[k] = 3 * all_n[k];
                cq[k] = CTS_NCOMPS * all_n[k];
                cg[k] = 3 * CTS_NCOMPS * all_n[k];
                total += all_n[k];
            }
            for ( int k = 1; k < nprocs; k++ )
            {
                d1[k] = d1[k - 1] + c1[k - 1];
                d3[k] = d3[k - 1] + c3[k - 1];
                dq[k] = dq[k - 1] + cq[k - 1];
                dg[k] = dg[k - 1] + cg[k - 1];
            }
        }

        std::vector<double> a_pos, a_chg, a_pot, a_grad;
        std::vector<int> a_gid;
        if ( rank == 0 )
        {
            a_pos.resize( 3 * total );
            a_chg.resize( CTS_NCOMPS * total );
            a_pot.resize( CTS_NCOMPS * total );
            a_grad.resize( 3 * CTS_NCOMPS * total );
            a_gid.resize( total );
        }
        MPI_Gatherv( l_pos.data(), 3 * n_local, MPI_DOUBLE, a_pos.data(),
                     c3.data(), d3.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD );
        MPI_Gatherv( l_chg.data(), CTS_NCOMPS * n_local, MPI_DOUBLE,
                     a_chg.data(), cq.data(), dq.data(), MPI_DOUBLE, 0,
                     MPI_COMM_WORLD );
        MPI_Gatherv( l_pot.data(), CTS_NCOMPS * n_local, MPI_DOUBLE,
                     a_pot.data(), cq.data(), dq.data(), MPI_DOUBLE, 0,
                     MPI_COMM_WORLD );
        MPI_Gatherv( l_grad.data(), 3 * CTS_NCOMPS * n_local, MPI_DOUBLE,
                     a_grad.data(), cg.data(), dg.data(), MPI_DOUBLE, 0,
                     MPI_COMM_WORLD );
        MPI_Gatherv( l_gid.data(), n_local, MPI_INT, a_gid.data(), c1.data(),
                     d1.data(), MPI_INT, 0, MPI_COMM_WORLD );

        if ( rank == 0 )
        {
            gs.n = n_total;
            gs.pos.assign( 3 * n_total, 0.0 );
            gs.chg.assign( CTS_NCOMPS * n_total, 0.0 );
            gs.pot.assign( CTS_NCOMPS * n_total, 0.0 );
            gs.grad.assign( 3 * CTS_NCOMPS * n_total, 0.0 );
            std::vector<int> seen( n_total, 0 );
            std::ostringstream err;
            if ( total != n_total )
                err << "gathered " << total << " particles, expected "
                    << n_total << "; ";
            for ( int i = 0; i < total && err.str().empty(); i++ )
            {
                const int g = a_gid[i];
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
                    gs.pos[3 * g + d] = a_pos[3 * i + d];
                for ( int c = 0; c < CTS_NCOMPS; c++ )
                {
                    gs.chg[CTS_NCOMPS * g + c] = a_chg[CTS_NCOMPS * i + c];
                    gs.pot[CTS_NCOMPS * g + c] = a_pot[CTS_NCOMPS * i + c];
                    for ( int d = 0; d < 3; d++ )
                        gs.grad[3 * ( CTS_NCOMPS * g + c ) + d] =
                            a_grad[3 * ( CTS_NCOMPS * i + c ) + d];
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
        }
    }

    after( gs, nprocs, rank );
}

// ---------------------------------------------------------------------------
// The brute-force O(N^2) SOFTENED reference over the gathered last-step
// state, and the global-scale normalization the deviations are taken in.
//
//   phi_i      =  sum_{j != i} q_j (r^2 + b)^{-1/2}
//   grad phi_i = -sum_{j != i} q_j d (r^2 + b)^{-3/2},   d = x_i - x_j
//
// b = CTS_SOFTENING^2. The distance work is done ONCE per (i, j) and the
// component loop is inside it: the geometry is shared by all NComps solves
// and this is an O(N^2) body run 12 times per suite.
//
// The scales are GLOBAL maxima — max |phi| and max |grad phi| over the
// reference field — not per-particle ratios, for the cancellation reason
// tstLaplaceSolve.hpp:1546-1549 gives: a one-signed charge set still has
// particles near the centre of the cloud whose gradient nearly cancels, and
// a per-particle ratio there measures the cancellation rather than the
// method.
// ---------------------------------------------------------------------------
inline void direct_softened_sum( const GatheredState& gs,
                                 std::vector<double>& bf_pot,
                                 std::vector<double>& bf_grad )
{
    const int n = gs.n;
    const double b = CTS_SOFTENING * CTS_SOFTENING;
    bf_pot.assign( CTS_NCOMPS * n, 0.0 );
    bf_grad.assign( 3 * CTS_NCOMPS * n, 0.0 );

    for ( int i = 0; i < n; i++ )
    {
        double phi[CTS_NCOMPS] = { 0.0 };
        double gx[CTS_NCOMPS] = { 0.0 };
        double gy[CTS_NCOMPS] = { 0.0 };
        double gz[CTS_NCOMPS] = { 0.0 };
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
            for ( int c = 0; c < CTS_NCOMPS; c++ )
            {
                const double qj = gs.chg[CTS_NCOMPS * j + c];
                phi[c] += qj * inv_r;
                gx[c] -= qj * dx * inv_r3;
                gy[c] -= qj * dy * inv_r3;
                gz[c] -= qj * dz * inv_r3;
            }
        }
        for ( int c = 0; c < CTS_NCOMPS; c++ )
        {
            bf_pot[CTS_NCOMPS * i + c] = phi[c];
            bf_grad[3 * ( CTS_NCOMPS * i + c ) + 0] = gx[c];
            bf_grad[3 * ( CTS_NCOMPS * i + c ) + 1] = gy[c];
            bf_grad[3 * ( CTS_NCOMPS * i + c ) + 2] = gz[c];
        }
    }
}

// ---------------------------------------------------------------------------
// One arm: drive the solve at `mac_theta`, compare against the direct
// softened sum, print the deviations, and assert them against `tol`.
// ---------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace, int P,
          template <class, int, int> class Basis>
void runArm( double mac_theta, double tol, const char* arm,
             double pos_half_span = CTS_POS_HALF_SPAN,
             double dt_scale = 1.0, bool quantize_root_half_width = false )
{
    with_cartesian_taylor_solve<MemorySpace, ExecutionSpace, P, Basis>(
        mac_theta, pos_half_span, dt_scale,
        [mac_theta, tol, arm, pos_half_span]( const GatheredState& gs,
                                              int nprocs, int rank )
        {
            if ( rank != 0 )
                return;

            ASSERT_TRUE( gs.valid )
                << "gathered last-step state is invalid: " << gs.err;

            const int n = gs.n;
            std::vector<double> bf_pot, bf_grad;
            direct_softened_sum( gs, bf_pot, bf_grad );

            double pot_scale = 0.0, grad_scale = 0.0;
            for ( int i = 0; i < CTS_NCOMPS * n; i++ )
            {
                pot_scale = std::max( pot_scale, std::abs( bf_pot[i] ) );
                const double gm =
                    std::sqrt( bf_grad[3 * i + 0] * bf_grad[3 * i + 0] +
                               bf_grad[3 * i + 1] * bf_grad[3 * i + 1] +
                               bf_grad[3 * i + 2] * bf_grad[3 * i + 2] );
                grad_scale = std::max( grad_scale, gm );
            }
            ASSERT_GT( pot_scale, 0.0 );
            ASSERT_GT( grad_scale, 0.0 );

            double max_pot_dev = 0.0, max_grad_dev = 0.0;
            for ( int i = 0; i < CTS_NCOMPS * n; i++ )
            {
                max_pot_dev = std::max(
                    max_pot_dev,
                    std::abs( gs.pot[i] - bf_pot[i] ) / pot_scale );
                const double dx = gs.grad[3 * i + 0] - bf_grad[3 * i + 0];
                const double dy = gs.grad[3 * i + 1] - bf_grad[3 * i + 1];
                const double dz = gs.grad[3 * i + 2] - bf_grad[3 * i + 2];
                max_grad_dev = std::max(
                    max_grad_dev,
                    std::sqrt( dx * dx + dy * dy + dz * dz ) / grad_scale );
            }

            std::printf( "[ct-solve] theta=%.17g p_order=%d half_span=%.17g "
                         "nprocs=%d arm=%s "
                         "direct_softened_sum max_pot_dev=%.17g "
                         "max_grad_dev=%.17g tol=%.17g bar=%.17g "
                         "pot_scale=%.17g grad_scale=%.17g\n",
                         mac_theta, P, pos_half_span, nprocs, arm,
                         max_pot_dev, max_grad_dev,
                         tol, CTS_REFERENCE_BAR, pot_scale, grad_scale );
            std::fflush( stdout );

            EXPECT_LT( max_pot_dev, tol )
                << "np=" << nprocs << " theta=" << mac_theta
                << ": the potential does not match the direct SOFTENED sum at "
                   "the pinned deviation. This is the whole claim of the "
                   "basis — a far field that is accurate at "
                   "near_softening_factor = 0 — so read it as a defect, not "
                   "as a tolerance to widen. R1 then R2 in "
                   "tasks/cartesian-taylor-basis.md.";
            EXPECT_LT( max_grad_dev, tol )
                << "np=" << nprocs << " theta=" << mac_theta
                << ": the gradient does not match the direct SOFTENED sum at "
                   "the pinned deviation. R1 then R2 in "
                   "tasks/cartesian-taylor-basis.md.";
        },
        quantize_root_half_width );
}

// C1 of tasks/tree-opt.md: the two M2L paths' agreement, as a fraction of
// the default-cap field's global max (the scales runArm uses), 2x the worst
// over SERIAL np 1-6 (flux job f3cthX8moa3R) and HIP np 1-4 (f3cthZYvbgC7),
// rounded up at the third figure. Worst max_grad_dev 3.2709134320e-15
// (SERIAL np 2), worst max_pot_dev 3.1129740174e-15 (SERIAL np 1). HIP's
// figures move between runs (device reduction order); its worst over two
// runs (f3cthZYvbgC7, f3ctpMeC6syq) is 2.9400310164e-15 (potential, np 1).
static constexpr double CTS_PATH_DEV_TOL = 6.55e-15;

// ---------------------------------------------------------------------------
// C1: the same solve at column cap 0 (every pair through m2l_translate) and
// at FmmConfig's default cap (the fused GEMM), at theta 0.3 and order 3, the
// downstream configuration. dt_scale 0 keeps every particle in place, so the
// two runs differ only in which path evaluated the far field. Prints each
// rank's per-pair m2l_kernel ratio, and asserts the two fields agree.
// ---------------------------------------------------------------------------
template <class MemorySpace, class ExecutionSpace>
void runPathAgreement()
{
    constexpr int P = CTS_P_THETA_REF;
    const int default_cap = Canopy::FmmConfig{}.m2l_op_count_cap;

    GatheredState gs_fb, gs_gemm;
    M2LPathTiming t_fb, t_gemm;
    auto keep = []( GatheredState& dst )
    { return [&dst]( const GatheredState& gs, int, int ) { dst = gs; }; };
    with_cartesian_taylor_solve<MemorySpace, ExecutionSpace, P,
                                Canopy::CartesianTaylorBasis>(
        CTS_THETA_REF, CTS_POS_HALF_SPAN, 0.0, keep( gs_fb ), false, 0,
        &t_fb );
    with_cartesian_taylor_solve<MemorySpace, ExecutionSpace, P,
                                Canopy::CartesianTaylorBasis>(
        CTS_THETA_REF, CTS_POS_HALF_SPAN, 0.0, keep( gs_gemm ), false,
        default_cap, &t_gemm );

    int rank = 0, nprocs = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    // Per pair, in s: the cap-0 run evaluates every pair by m2l_translate;
    // the default-cap run evaluates pairs - fallback_pairs by the GEMM.
    const long long gemm_pairs = t_gemm.pairs - t_gemm.fallback_pairs;
    std::printf( "[c1-m2l] nprocs=%d rank=%d p_order=%d theta=%.17g "
                 "cap0: pairs=%lld fallback_pairs=%lld n_unique_ops=%d "
                 "warm_m2l_kernel_s=%.6e cold_op_table_build_s=%.6e "
                 "cap%d: pairs=%lld fallback_pairs=%lld n_unique_ops=%d "
                 "warm_m2l_kernel_s=%.6e cold_op_table_build_s=%.6e",
                 nprocs, rank, P, CTS_THETA_REF, t_fb.pairs,
                 t_fb.fallback_pairs, t_fb.n_unique_ops,
                 t_fb.warm_m2l_kernel_s, t_fb.cold_op_table_build_s,
                 default_cap, t_gemm.pairs, t_gemm.fallback_pairs,
                 t_gemm.n_unique_ops, t_gemm.warm_m2l_kernel_s,
                 t_gemm.cold_op_table_build_s );
    if ( t_fb.warm_m2l_kernel_s < 0.0 || t_gemm.warm_m2l_kernel_s < 0.0 )
        std::printf( " ratio SKIPPED (profiling off: timers read -1)\n" );
    else if ( t_fb.fallback_pairs > 0 && gemm_pairs > 0 &&
              t_gemm.warm_m2l_kernel_s > 0.0 )
    {
        const double per_fb = t_fb.warm_m2l_kernel_s / t_fb.fallback_pairs;
        const double per_gemm = t_gemm.warm_m2l_kernel_s / gemm_pairs;
        std::printf( " per_pair_fallback_s=%.6e per_pair_gemm_s=%.6e "
                     "ratio=%.4f\n",
                     per_fb, per_gemm, per_fb / per_gemm );
    }
    else
        std::printf( " ratio SKIPPED (no pairs on a path)\n" );
    std::fflush( stdout );

    EXPECT_EQ( t_fb.n_unique_ops, 0 );
    EXPECT_EQ( t_fb.fallback_pairs, t_fb.pairs )
        << "a pair escaped the fallback at cap 0 (rank " << rank << ")";
    EXPECT_EQ( t_fb.pairs, t_gemm.pairs )
        << "the two runs' trees carry different pairs (rank " << rank << ")";
    EXPECT_GT( t_gemm.n_unique_ops, 0 );

    if ( rank != 0 )
        return;
    ASSERT_TRUE( gs_fb.valid ) << gs_fb.err;
    ASSERT_TRUE( gs_gemm.valid ) << gs_gemm.err;
    ASSERT_EQ( gs_fb.n, gs_gemm.n );
    const int n = gs_gemm.n;
    double pos_dev = 0.0, pot_scale = 0.0, grad_scale = 0.0;
    for ( int i = 0; i < 3 * n; i++ )
        pos_dev = std::max( pos_dev, std::abs( gs_fb.pos[i] - gs_gemm.pos[i] ) );
    for ( int i = 0; i < CTS_NCOMPS * n; i++ )
    {
        pot_scale = std::max( pot_scale, std::abs( gs_gemm.pot[i] ) );
        const double* g = &gs_gemm.grad[3 * i];
        grad_scale = std::max(
            grad_scale, std::sqrt( g[0] * g[0] + g[1] * g[1] + g[2] * g[2] ) );
    }
    ASSERT_GT( pot_scale, 0.0 );
    ASSERT_GT( grad_scale, 0.0 );
    double pot_dev = 0.0, grad_dev = 0.0;
    for ( int i = 0; i < CTS_NCOMPS * n; i++ )
    {
        pot_dev = std::max( pot_dev, std::abs( gs_fb.pot[i] - gs_gemm.pot[i] ) /
                                         pot_scale );
        const double dx = gs_fb.grad[3 * i + 0] - gs_gemm.grad[3 * i + 0];
        const double dy = gs_fb.grad[3 * i + 1] - gs_gemm.grad[3 * i + 1];
        const double dz = gs_fb.grad[3 * i + 2] - gs_gemm.grad[3 * i + 2];
        grad_dev = std::max( grad_dev, std::sqrt( dx * dx + dy * dy + dz * dz ) /
                                           grad_scale );
    }
    std::printf( "[c1-paths] nprocs=%d p_order=%d theta=%.17g "
                 "max_pos_dev=%.17g max_pot_dev=%.17g max_grad_dev=%.17g "
                 "tol=%.17g\n",
                 nprocs, P, CTS_THETA_REF, pos_dev, pot_dev, grad_dev,
                 CTS_PATH_DEV_TOL );
    std::fflush( stdout );
    EXPECT_EQ( pos_dev, 0.0 ) << "dt_scale 0 moved a particle";
    EXPECT_LE( pot_dev, CTS_PATH_DEV_TOL )
        << "np=" << nprocs << ": the cap-0 (m2l_translate) and default-cap "
           "(GEMM) potentials disagree beyond the measured deviation";
    EXPECT_LE( grad_dev, CTS_PATH_DEV_TOL )
        << "np=" << nprocs << ": the cap-0 (m2l_translate) and default-cap "
           "(GEMM) gradients disagree beyond the measured deviation";
}

// ---------------------------------------------------------------------------
// SolveOutputs selects work without changing the selected output, at
// NComps = 3. One tree, the with_cartesian_taylor_solve particle set and
// configuration at theta = CTS_THETA_CANOPY and p = CTS_P, one solve per mode:
//
//   (a) PotentialAndGradient -> P0, G0
//   (b) PotentialAndGradient -> P1, G1; floors f_P = max|P1-P0|,
//       f_G = max|G1-G0| (run-to-run nondeterminism, 0 on Serial)
//   (c) Gradient  -> potential() zero-extent, max|G-G0| <= tol_G
//   (d) Potential -> gradient() zero-extent,  max|P-P0| <= tol_P
//   with tol_X = max( f_X, 16 * DBL_EPSILON * max|X0| ): the gradient-off
//   kernels may round the potential differently by an ulp
//   (e) one owned particle's charges doubled on every rank that owns any,
//       Gradient -> max|G-G0| > f_G, so (c)'s comparison is not vacuous
//
// Maxima are reduced over ranks. On Kokkos::Serial f_P = f_G = 0 and the
// Gradient result is bitwise equal to G0.
// ---------------------------------------------------------------------------
template <class View>
auto cts_host_copy( const View& v )
{
    auto h = Kokkos::create_mirror( Kokkos::HostSpace(), v );
    Kokkos::deep_copy( h, v );
    return h;
}

template <class HostA, class HostB>
double cts_global_max_abs_diff( const HostA& a, const HostB& b )
{
    double m = 0.0;
    const double* pa = a.data();
    const double* pb = b.data();
    for ( std::size_t i = 0; i < a.size(); i++ )
        m = std::max( m, std::abs( pa[i] - pb[i] ) );
    double g = 0.0;
    MPI_Allreduce( &m, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    return g;
}

template <class HostA>
double cts_global_max_abs( const HostA& a )
{
    double m = 0.0;
    const double* pa = a.data();
    for ( std::size_t i = 0; i < a.size(); i++ )
        m = std::max( m, std::abs( pa[i] ) );
    double g = 0.0;
    MPI_Allreduce( &m, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    return g;
}

template <class MemorySpace, class ExecutionSpace>
void testSolveOutputsSelectWork()
{
    using Scalar = double;
    using DataTypes = Cabana::MemberTypes<Scalar[3], Scalar[CTS_NCOMPS],
                                          Scalar[3], int>;
    using AoSoA_t = Cabana::AoSoA<DataTypes, MemorySpace>;
    using AoSoA_ht = Cabana::AoSoA<DataTypes, Kokkos::HostSpace>;
    using Solver_t = solver_type<MemorySpace, ExecutionSpace, CTS_P,
                                 Canopy::CartesianTaylorBasis>;
    using Canopy::SolveOutputs;

    int rank = 0, nprocs = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

    const int n_total = CTS_NUM_PARTICLES;
    const int i_begin = rank * n_total / nprocs;
    const int i_end = ( rank + 1 ) * n_total / nprocs;
    const int n_initial = i_end - i_begin;

    AoSoA_ht particles_h( "particles_h", n_initial );
    {
        std::mt19937 gen( 90210 + CTS_P );
        std::uniform_real_distribution<double> pos_dist(
            CTS_POS_CENTER - CTS_POS_HALF_SPAN,
            CTS_POS_CENTER + CTS_POS_HALF_SPAN );
        std::uniform_real_distribution<double> q_dist( 0.5, 1.5 );
        auto hp = Cabana::slice<Position>( particles_h );
        auto hq = Cabana::slice<Charge>( particles_h );
        auto hv = Cabana::slice<Velocity>( particles_h );
        auto hid = Cabana::slice<GlobalId>( particles_h );
        for ( int g = 0; g < n_total; g++ )
        {
            double x[3], q[CTS_NCOMPS];
            for ( int d = 0; d < 3; d++ )
                x[d] = pos_dist( gen );
            for ( int c = 0; c < CTS_NCOMPS; c++ )
                q[c] = q_dist( gen );
            if ( g < i_begin || g >= i_end )
                continue;
            const int i = g - i_begin;
            for ( int d = 0; d < 3; d++ )
            {
                hp( i, d ) = x[d];
                hv( i, d ) = 0.0;
            }
            for ( int c = 0; c < CTS_NCOMPS; c++ )
                hq( i, c ) = q[c];
            hid( i ) = g;
        }
    }
    AoSoA_t particles( "particles", n_initial );
    Cabana::deep_copy( particles, particles_h );

    Canopy::FmmConfig cfg;
    cfg.ncrit = CTS_NCRIT;
    cfg.max_depth = CTS_MAX_DEPTH;
    cfg.xmin_tol = cfg.xmax_tol = 0.1;
    cfg.ymin_tol = cfg.ymax_tol = 0.1;
    cfg.zmin_tol = cfg.zmax_tol = 0.1;
    cfg.ncrit_tol = 0.1;
    cfg.replication_depth = CTS_REPLICATION_DEPTH;
    cfg.imbalance_tolerance = 0.05;
    cfg.mac_theta = CTS_THETA_CANOPY;
    cfg.softening = CTS_SOFTENING;
    cfg.near_softening_factor = 0.0;

    Solver_t solver( MPI_COMM_WORLD, cfg );
    solver.template setup<Position, Charge>( particles, n_initial );
    const int n = solver.num_local_particles();
    auto solve = [&]( SolveOutputs o )
    { solver.template solve<Position, Charge>( particles, o ); };

    // (a), (b)
    solve( SolveOutputs::PotentialAndGradient );
    const auto p0 = cts_host_copy( solver.potential() );
    const auto g0 = cts_host_copy( solver.gradient() );
    solve( SolveOutputs::PotentialAndGradient );
    const double f_p =
        cts_global_max_abs_diff( cts_host_copy( solver.potential() ), p0 );
    const double f_g =
        cts_global_max_abs_diff( cts_host_copy( solver.gradient() ), g0 );
    const double ulp_scale = 16.0 * std::numeric_limits<double>::epsilon();
    const double tol_p = std::max( f_p, ulp_scale * cts_global_max_abs( p0 ) );
    const double tol_g = std::max( f_g, ulp_scale * cts_global_max_abs( g0 ) );

    // (c)
    solve( SolveOutputs::Gradient );
    EXPECT_EQ( solver.potential().extent( 0 ), 0u )
        << "rank=" << rank << " Gradient must leave potential() zero-extent";
    ASSERT_EQ( static_cast<int>( solver.gradient().extent( 0 ) ), n );
    const double d_g =
        cts_global_max_abs_diff( cts_host_copy( solver.gradient() ), g0 );

    // (d)
    solve( SolveOutputs::Potential );
    EXPECT_EQ( solver.gradient().extent( 0 ), 0u )
        << "rank=" << rank << " Potential must leave gradient() zero-extent";
    ASSERT_EQ( static_cast<int>( solver.potential().extent( 0 ) ), n );
    const double d_p =
        cts_global_max_abs_diff( cts_host_copy( solver.potential() ), p0 );

    // (e)
    if ( n > 0 )
    {
        auto charges = Cabana::slice<Charge>( particles );
        Kokkos::parallel_for(
            "CartesianTaylorSolve::double_one_charge",
            Kokkos::RangePolicy<ExecutionSpace>( 0, 1 ),
            KOKKOS_LAMBDA( int i ) {
                for ( int c = 0; c < CTS_NCOMPS; c++ )
                    charges( i, c ) *= 2.0;
            } );
        Kokkos::fence();
    }
    solve( SolveOutputs::Gradient );
    const double d_g_e =
        cts_global_max_abs_diff( cts_host_copy( solver.gradient() ), g0 );

    if ( rank == 0 )
        std::printf( "[ct-solve] nprocs=%d solve_outputs f_P=%.17g f_G=%.17g "
                     "grad_only_dG=%.17g pot_only_dP=%.17g "
                     "perturbed_dG=%.17g tol_P=%.17g tol_G=%.17g\n",
                     nprocs, f_p, f_g, d_g, d_p, d_g_e, tol_p, tol_g );

    EXPECT_LE( d_g, tol_g ) << "np=" << nprocs
                            << " Gradient changed the gradient beyond "
                               "max(run-to-run floor, 16 eps max|G0|)";
    EXPECT_LE( d_p, tol_p ) << "np=" << nprocs
                            << " Potential changed the potential beyond "
                               "max(run-to-run floor, 16 eps max|P0|)";
    EXPECT_GT( d_g_e, f_g ) << "np=" << nprocs
                            << " doubling a charge did not move the gradient "
                               "past the floor: the comparison is vacuous";
    if constexpr ( std::is_same_v<ExecutionSpace, Kokkos::Serial> )
    {
        EXPECT_EQ( f_g, 0.0 ) << "np=" << nprocs;
        EXPECT_EQ( f_p, 0.0 ) << "np=" << nprocs;
        EXPECT_EQ( d_g, 0.0 )
            << "np=" << nprocs
            << " on Serial the Gradient result must equal G0 bitwise";
    }
}

} // namespace CartesianTaylorSolveTest

//---------------------------------------------------------------------------//
// np 1-6, mac_theta = 0.3 — the reference treecode's admissibility. This is
// the arm the 1e-3 accuracy claim is made against, and CTS_DEV_TOL_THETA_REF
// is static_asserted to sit at or below that bar.
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, matchesDirectSumThetaRef )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P_THETA_REF,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_REF,
        CartesianTaylorSolveTest::CTS_DEV_TOL_THETA_REF, "theta_ref" );
}

//---------------------------------------------------------------------------//
// np 1-6, mac_theta = 0.5 — Canopy's own default and the value
// tstLaplaceSolve freezes. Measured and pinned beside the 0.3 arm, and it
// lands ABOVE the reference bar on both fields (9.9667e-04 potential,
// 1.8652e-02 gradient, job f3Yg13MRtyp3, np 1-6) because this MAC admits
// pairs at R ~ 6.93 W where the p = 2 Taylor truncation is largest — 26x the
// theta = 0.3 arm's gradient and 52x its potential, though that arm runs at
// p = 3, so those ratios mix expansion order with admissibility and are not
// a measurement of admissibility alone. That ordering is the expected one and
// is the point of running two arms: the 1e-3 figure transfers at matched
// admissibility and nowhere else. This arm PASSES against its own pinned
// constant.
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, matchesDirectSumThetaCanopy )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_CANOPY,
        CartesianTaylorSolveTest::CTS_DEV_TOL_THETA_CANOPY, "theta_canopy" );
}

//---------------------------------------------------------------------------//
// THE OPERATOR-CACHE MEASUREMENT (T5, risk R6), np 1-6, TWO ARMS.
//
// What is measured, and where to read it: the [ct-cache] line the harness
// prints after every solve() carries m2l_op_keys_built_count(),
// m2l_op_cache_size(), interaction_list_build_count() and the root half-width,
// per step and per rank. R6 predicts keys_built climbing by roughly the full
// key count at EVERY build once the box drifts, because this basis declares
// key_needs_level = true and set_root_half_width therefore empties the entire
// operator cache whenever the root half-width changes
// (src/Canopy_DownwardSweep.hpp:406-416), which
// Solver::_push_root_half_width() makes happen before every _downward.setup()
// (src/Canopy_Solver.hpp:756-770). The baseline it is stated against is T9's
// measurement on a key_needs_level = FALSE basis: ZERO keys rebuilt across an
// invalidate_interaction_list(), i.e. keys_built == cache_size at every rank
// (tasks/abstract-solver-backend-progress-log.md section T9).
//
// SINCE B2 (tasks/tree-opt.md, R9) THESE BODIES ASSERT A DEVIATION: runArm's
// direct-softened-sum comparison, at a bound measured on this LONGER
// trajectory (CTS_DT_SCALE_DRIFT), not the gating arms' constants, which were
// not. The harness also asserts the cache rule per build ([ct-cache-inc]).
//
// BOTH ARMS RUN AT CTS_P = 2. The pair brackets both admissibilities at the
// order the reference treecode itself runs, and — the consequence worth
// holding onto — no arm here evaluates the derivative ladder above |k| = 4,
// so risk R8 (the recurrence's accuracy at |k| = 6, still open) does not bear
// on these numbers. The theta = 0.3 GATING arm runs at p = 3 and this one
// does not; that is deliberate, since nothing here is compared to a bar.
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, operatorCacheAcrossDriftThetaCanopy )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_CANOPY,
        CartesianTaylorSolveTest::CTS_DEV_TOL_DRIFT_THETA_CANOPY,
        "drift_theta_canopy", CartesianTaylorSolveTest::CTS_POS_HALF_SPAN,
        CartesianTaylorSolveTest::CTS_DT_SCALE_DRIFT, false );
}

TEST( CartesianTaylorSolve, operatorCacheAcrossDriftThetaRef )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_REF,
        CartesianTaylorSolveTest::CTS_DEV_TOL_DRIFT_THETA_REF,
        "drift_theta_ref", CartesianTaylorSolveTest::CTS_POS_HALF_SPAN,
        CartesianTaylorSolveTest::CTS_DT_SCALE_DRIFT, false );
}

//---------------------------------------------------------------------------//
// The same two trajectories with FmmConfig::quantize_root_half_width on (B2).
// The quantized root half-width stays in one octave over the whole run, so
// the cache survives every rebuild and [ct-cache-inc] reports, per build,
// only the keys the tree realizes for the first time. The direct-sum bound is
// what says the reused columns are still at the right width (R4, R9).
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, operatorCacheAcrossDriftQuantizedThetaCanopy )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_CANOPY,
        CartesianTaylorSolveTest::CTS_DEV_TOL_DRIFT_Q_THETA_CANOPY,
        "drift_q_theta_canopy", CartesianTaylorSolveTest::CTS_POS_HALF_SPAN,
        CartesianTaylorSolveTest::CTS_DT_SCALE_DRIFT, true );
}

TEST( CartesianTaylorSolve, operatorCacheAcrossDriftQuantizedThetaRef )
{
    CartesianTaylorSolveTest::runArm<TEST_MEMSPACE, TEST_EXECSPACE,
                                     CartesianTaylorSolveTest::CTS_P,
                                     Canopy::CartesianTaylorBasis>(
        CartesianTaylorSolveTest::CTS_THETA_REF,
        CartesianTaylorSolveTest::CTS_DEV_TOL_DRIFT_Q_THETA_REF,
        "drift_q_theta_ref", CartesianTaylorSolveTest::CTS_POS_HALF_SPAN,
        CartesianTaylorSolveTest::CTS_DT_SCALE_DRIFT, true );
}

//---------------------------------------------------------------------------//
// C1 of tasks/tree-opt.md: the fallback and GEMM M2L paths agree, and the
// per-pair cost of each.
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, m2lPathsAgreeAndCost )
{
    CartesianTaylorSolveTest::runPathAgreement<TEST_MEMSPACE,
                                               TEST_EXECSPACE>();
}

//---------------------------------------------------------------------------//
// np 1-6, NComps = 3: each SolveOutputs value skips the output it does not
// ask for and leaves the one it does at the run-to-run floor.
//---------------------------------------------------------------------------//
TEST( CartesianTaylorSolve, solveOutputsSelectWork )
{
    CartesianTaylorSolveTest::testSolveOutputsSelectWork<TEST_MEMSPACE,
                                                         TEST_EXECSPACE>();
}

//---------------------------------------------------------------------------//

} // end namespace Test
