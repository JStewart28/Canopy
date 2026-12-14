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

## Maintenance round 2 (`tasks/maintain-opt2.md`)

- **Sort the P2P finalizer's groups on a contiguous key array.**
  `finalize_p2p_plan_indexed` (`src/Canopy_CommunicationPlan.hpp`) sorts each
  target's source indices by `cells[s].key`, a gather through the cell list on
  every comparison. On the replay (`rep_exact_np01` / `np04`, `maintain`)
  `commplan_finalize_p2p` is 147.3 / 37.0 ms against 100.7 / 23.1 ms for a
  sort of the keys themselves (baseline `f3qwQR98PP7m`); the P2P setup saves more than that
  (`maint_p2p_setup` 119.3 → 15.2 ms at np 1). Sorting (key, index) pairs, or
  ranking the cells by key once per build and sorting by rank, would remove
  the indirection. Observed in V1 (progress log `## V1`, job `f3qy3VEYuYVV`).
- **Hand the P2P exchange plan cell indices instead of keys.** `P2P::setup`
  (`src/Canopy_P2P.hpp`) still hashes every cell key (`key_to_idx`) so that
  `build_exchange_plan` can resolve send cells and `setup` can resolve ghost
  leaves; an indexed plan already knows both as cell indices. On an indexed
  plan `build_exchange_plan` also fills `_ghost_leaf_key_to_idx`, which only
  the hash-driven branch of `build_neighbor_lists_device` reads. Observed in
  T3 (progress log `## T3`, `## T3 review`).
- **Upload the P2P neighbour lists without a host copy.** `P2P::setup` copies
  each of its five `std::vector` lists element by element into a fresh host
  mirror before the `deep_copy`; an unmanaged host View over the vector, as
  `_d_ghost_leaf_cell` uses, skips that copy. Observed in T3 (progress log
  `## T3`).
