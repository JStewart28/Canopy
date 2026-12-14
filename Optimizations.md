# Optimization Opportunities

## Interaction-list build and admissible maintenance (`tasks/optimizations1.md`)

- **Skip the per-solve occupancy walk when the cells are unchanged.**
  `CellOccupancy::update` (`src/Canopy_TreeBuilder.hpp`) compares every cell
  with its host copy on each complete-octant solve to detect a change. A
  `TreeBuilder` counter of `global_count` writes would make the unchanged case
  $O(1)$, at the cost of every writer having to bump it (the risk O1's key
  comparison avoids). Observed in T2 (progress log `## T2`).
- **Drop stage 5's fallback count pass.** Stage 5 of the interaction-list
  build reads every pair's `op_idx` once more on every build to count fallback
  pairs per entry, although fallback pairs are rare. The dense remap's
  breakdown (under profiling) and the hash-map remap already see each fallback
  pair, so the per-entry count could be produced there. Observed in T3
  (progress log `## T3`).
- **Avoid the emission copy on host backends.** Stage 1 copies the plan's
  emissions (8 B/pair) into `_s1_pairs`; on a host backend that is a
  host-to-host copy an unmanaged View over `m2l_emissions()` would avoid.
  Observed in T5 (progress log `## T5`).
- **Reuse stage 2's sort storage across builds.** `ilist_s2_sort_by_depth`
  (the device `Kokkos::sort` and `sort_by_key` of the cell and pair keys) is
  152 ms of the 565 ms warmB `dn_build_ilist` sum over the `lap_*`/`ct_*`
  configs (V1, job `f3qLZq5fkxWT`). On host backends `sort_by_key` allocates
  its permutation on every build, and rocThrust probably its temporary storage
  on HIP. Observed in T5 (progress log `## T5`, `## V1`).
- **Drop the host sum of list sizes in stage 1.** The pair-count check walks
  every target's interaction list on the host once per build to sum the list
  sizes; the plan could record the total when it finalizes the lists.
  Observed in T5 (progress log `## T5`).
- **Grow the stage-3 debug-only host mirrors only under debug.**
  `_s3_entry_target_idx_h` and `_s3_pair_source_h`
  ([src/Canopy_DownwardSweep.hpp](src/Canopy_DownwardSweep.hpp)) are grown
  with their device Views on every build through `grow`, though they are read
  only under `CANOPY_ENABLE_DEBUG`; on HIP that keeps 4 B/entry and 4 B/pair of
  host memory release builds never touch. Observed in T5's review (progress
  log `## T5 review`, nit 1).
- **Reuse stage 5's CSR and fallback output Views across builds.** The
  `ilist_s5_device_upload` scope that allocates the ten CSR and fallback
  output Views fresh on every rebuild is 90 ms of the 565 ms warmB
  `dn_build_ilist` sum (V1, job `f3qLZq5fkxWT`). Capacity-grown members would
  remove the allocations, provided no reader relies on each rebuild handing
  out new Views (the design keeps them fresh per rebuild, `tasks/optimizations1.md`,
  Conventions). Observed in V1 (progress log `## V1`).

## Near-field balance (`tasks/near-field-balance.md`)

- **Balance near-field P2P work across ranks.** Weighting ParMETIS
  constraint 0 by each leaf's P2P pair work instead of its particle count was
  tried and rejected; the code is not in the tree. In the `maintain_replay`
  `ex` runs the near-field weight lowered the P2P imbalance $P$ (near/count
  0.9629 at np 32, 0.9766 at np 64) but raised the slowest-rank evaluation
  wall $E^{*}$: 0.6316/0.5778 = 1.0932 at np 32 and 0.8032/0.7089 = 1.1329 at
  np 64, failing the clause $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ at
  both (jobs `f3qxmmNctALf`, `f3qxp2TPh8iT`, `f3qxmmemrLSb`, `f3qy7GocYGZV`).
  The P2P inter-kernel time does not follow pair work: in every `near-field`
  arm, np 4 included, $P_{\text{inter}}$ stays at 2.0–7.4 while the work
  imbalance the partition targeted is 0.06–0.11. Under `adm` the work weight
  also adds `RankImbalance` Rebalances (2 at np 16 and 8 at np 64, against 0
  for `count`). The work-weighted repartition also needed a `PartKway` rerun
  when `AdaptiveRepart` missed `ubvec` on constraint 0 (progress log `## T1`).
  A further attempt should first find what the per-rank inter-kernel time
  tracks. Observed in this design's T4 (`tasks/near-field-balance.md`,
  progress log `## T4`).
