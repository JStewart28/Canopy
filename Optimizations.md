# Optimization Opportunities

## Interaction-list build (`tasks/opt-ilist-build.md`)

- **Move the remaining host stages of the build to the device.** After
  device-side pair classification, `ilist_s1_collect_entries` (about 40 % of
  the warmB build), `ilist_s5_csr_build` (about 28 %) and
  `ilist_s5_fallback_table` (about 11 %) are the build's remaining host cost.
  Running stage 1's entry collection and stage 5's CSR assembly on
  `execution_space` would address it. Observed in T6 (progress log `## T6`,
  `## Sweep` follow-up 2).
- **Fuse the stage-3 profiling breakdown reductions.** The three breakdown
  reductions counted in `ilist_s3_remap` on profiling builds could be one pass
  with a custom three-field reduction type, once a multi-value reduction is
  shown correct on HIP. Observed in T4.
- **Fold the stage-3 slot kernels into their neighbours.** The
  `"ilist_s3_remap_slots"` and `"ilist_s3_reset_slots"` kernels
  ([src/Canopy_DownwardSweep.hpp](src/Canopy_DownwardSweep.hpp)) each launch
  over $n_{\text{distinct}}$ (about $10^4$) entries; folding them into the
  adjacent kernels would save launches if launch latency shows in
  `ilist_s3_remap`. Observed in T4.
- **Drop the unused device View on the hash-map branch.** The hash-map branch
  fills `_s3_pair_op_idx_h` on the host and on HIP never reads the device
  `_s3_pair_op_idx`, which it keeps allocated. Observed in T4.

## Admissible-topology maintenance (`tasks/opt-admissible-maintain.md`)

- **Cache `sort_particles_by_leaf`'s sorted key table on the kept path.** It
  rebuilds the table on the host each call ($O(\text{cells})$), though on the
  kept path the cell list is unchanged. Observed in T2.
- **Read the per-depth boundaries in one copy.** `detail::read_view_entry`
  issues one small `deep_copy` per depth boundary, about
  $2(\text{max\_depth} + 2)$ per recompaction; one subview copy of the whole
  `row_pos` / `fb_pos` would do. Low priority: recompaction is rare on the
  replay. Observed in T3.
- **Share one occupancy vector per solve.** `set_cell_occupancy` is called on
  both `DownwardSweep` and `P2P` every complete-octant solve, and each builds
  and compares its own $O(\text{cells})$ host occupancy vector from
  `_builder.cells()`. Computing it once per solve would halve that host work.
  Observed in T4.
