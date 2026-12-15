# Rejected Optimizations

Optimizations that were implemented, measured, and not kept because they gave
no speedup. Check this list before proposing or implementing an optimization.
Each entry names the branch and task where it was tried and the measurement
that rejected it.

## Near-field balance (`tasks/near-field-balance.md`, branch `opt/near-field-balance`)

- **Balance near-field P2P work across ranks.** Weighting ParMETIS
  constraint 0 by each leaf's P2P pair work instead of its particle count.
  In the `maintain_replay` `ex` runs the near-field weight lowered the P2P
  imbalance $P$ (near/count 0.9629 at np 32, 0.9766 at np 64) but raised the
  slowest-rank evaluation wall $E^{*}$: 0.6316/0.5778 = 1.0932 at np 32 and
  0.8032/0.7089 = 1.1329 at np 64, failing the clause
  $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ at both (jobs `f3qxmmNctALf`,
  `f3qxp2TPh8iT`, `f3qxmmemrLSb`, `f3qy7GocYGZV`). The P2P inter-kernel time
  does not follow pair work: in every `near-field` arm, np 4 included,
  $P_{\text{inter}}$ stays at 2.0–7.4 while the work imbalance the partition
  targeted is 0.06–0.11. Under `adm` the work weight also adds `RankImbalance`
  Rebalances (2 at np 16 and 8 at np 64, against 0 for `count`), and the
  work-weighted repartition needed a `PartKway` rerun when `AdaptiveRepart`
  missed `ubvec` on constraint 0. A further attempt should first find what
  the per-rank inter-kernel time tracks. Rejected in T4 (progress log
  `## T4`); all code reverted on the branch.

## Solve work trim (`tasks/solve-work-trim.md`, branch `opt/solve-work-trim`)

- **Gradient-only solve.** Replacing `Solver::solve`'s `bool
  compute_gradient` with `Canopy::SolveOutputs` (`Potential`, `Gradient`,
  `PotentialAndGradient`) so each phase skips allocating, zeroing and
  accumulating the potential when only the gradient is asked for (task C8 of
  `tasks/canopy0.md`). On the 483k `maintain_replay`, target metric
  `rep_exact_*:solve:p2p_total+l2p` changed by −0.122 % (np01 −0.105 %, np04
  −0.140 %) and `drv_call_wall` by −0.264 % (job `f3qxjPRqMzwZ`; an earlier
  job `f3qxhkbWrXnX` gave +0.008 %, within noise). The P2P potential FMA is
  not measurable, and `l2p`, though 7–14 % faster, is ~4e-4 s of a ~0.38 s
  `p2p_total`. Rejected in V1 (progress log `## V1`); the implementation
  (`ad088a1`, `9c190f1`) stays on the branch and is not merged into
  `develop`.
