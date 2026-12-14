# Hand-over to Beatnik: Canopy maintain-opt2 verdicts

This note lists the Beatnik edits that follow from the verdicts of Canopy's
maintain-opt2 design (`tasks/maintain-opt2.md` in Canopy). Apply them in the
Beatnik repository (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`).
Canopy wrote nothing there.

- Canopy branch: `opt/maintain-opt2`, branched from `develop` at
  `d5fe89dcdd0ab1d31ff5123e6d49cab1748798aa`.
- Kept commits:
  - `0abe343c48e8233cd73b0d110f3d4baed690d3b1` `[T1-timers]`: level-2 split
    timers;
  - `6dd04c38fe7158d40c4f89056d1ee2d2d08c128a` `[O1]`: the `Solver`'s indexed
    plan keeps the M2L emissions only;
  - `a9183519dfc7a3e17ab5ca15faf97a1bb1148c83` `[O2]`: `P2P::setup` builds its
    device neighbour lists from the indexed plan's CSR.
- Revert commits: none.
- Beatnik picks the code change up at its next Canopy pull and
  `spack install`, once `opt/maintain-opt2` is on Canopy `develop`. Beatnik
  source needs no change: `P2PPlan::neighbor_lists`, which
  `Beatnik_FarFieldInterface.hpp` (`p2pPairCountLocal`) reads, is still
  filled, and Beatnik reads no M2L interaction list.

## `Optimizations.md`

Target: `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`,
Far-field section, the entry that begins:

> - **Maintenance left after the indexed comm plan (canopy_profiling O11, not
>   started).**

Edit: **delete the entry** (all of its bullet, through "Observed in
canopy_profiling O5/O6 (`tasks/canopy_profiling.md`, "### O11")."). Every
optimization Canopy took for it is kept.

Evidence: Canopy optimization profiling suite, 483,074-particle
deforming-sheet replay, `maintain` state, sum over `rep_exact_np01` and
`rep_exact_np04` of the slowest rank's median per call. Baseline job
`f3qwQR98PP7m` (Canopy `0abe343`), new job `f3qy3VEYuYVV` (Canopy `d4b9ae6`).

| Optimization | Verdict | Metric | Base (ms) | New (ms) | Improvement | Canopy commit |
|---|---|---|---|---|---|---|
| O1: no materialized M2L lists in the `Solver`'s plan | KEEP | `commplan_finalize_m2l` | 496.8 | 0.51 | +99.9 % | `6dd04c3` |
| O2: P2P neighbour lists from the plan's CSR | KEEP | `maint_p2p_setup` | 149.2 | 22.5 | +84.9 % | `a918351` |
| O3: upward/downward setup host work | NOT TAKEN (1.5 % / 3.8 % of the call) | — | — | — | — | — |

The whole maintenance call (`drv_call_wall`) went from 733.7 to 309.3 ms
(np 1) and from 284.4 to 133.7 ms (np 4).

## Progress log

Target:
`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tasks/canopy_profiling-progress-log.md`.
Append this section at its end:

````markdown
## O11 — Canopy maintain-opt2

O11's maintenance cost was taken up in Canopy by the design
`tasks/maintain-opt2.md` (branch `opt/maintain-opt2`, commits
`0abe343c48e8233cd73b0d110f3d4baed690d3b1`..`a9183519dfc7a3e17ab5ca15faf97a1bb1148c83`
on `d5fe89dcdd0ab1d31ff5123e6d49cab1748798aa`; no reverts). It was judged on
Canopy's optimization profiling suite: the 483,074-particle deforming-sheet
replay, `maintain` state, slowest rank's median per call, summed over
`rep_exact_np01` and `rep_exact_np04`. Baseline job `f3qwQR98PP7m` (Canopy
`0abe343`), new job `f3qy3VEYuYVV` (Canopy `d4b9ae6`).

- **O1, KEEP.** The `Solver`'s indexed communication plan keeps only the M2L
  emissions and no per-target interaction lists
  (`M2LListStorage::EmissionsOnly`). `commplan_finalize_m2l`: 496.8 → 0.51 ms,
  +99.9 %. Canopy `6dd04c3`.
- **O2, KEEP.** `P2P::setup` builds its device neighbour lists from the
  indexed plan's per-target index CSR instead of two hash lookups per pair.
  `maint_p2p_setup`: 149.2 → 22.5 ms, +84.9 %. Canopy `a918351`.
  `commplan_finalize_p2p` rose from 100.7 / 23.1 to 147.3 / 37.0 ms (np 1 /
  np 4), which Canopy lists as an optimization opportunity. The net effect is
  still a large gain.
- **O3, NOT TAKEN.** `maint_up_setup + maint_dn_setup` was 1.5 % / 3.8 % of
  the call, below the 5 % entry condition.

The maintenance call's `drv_call_wall` is 733.7 → 309.3 ms at np 1 and
284.4 → 133.7 ms at np 4. No `drv_call_wall` of any suite config regressed
by 5 % or more. In Canopy, `maint_compare_build` is the comparison build (a
full `TreeBuilder::build`, 23.4 / 15.6 ms) and the second build is a
`TreeBuilder::rebin`.

Beatnik picks the change up at its next Canopy pull and `spack install`, once
`opt/maintain-opt2` is on Canopy `develop`; no Beatnik source changes.
`P2PPlan::neighbor_lists` (read by `p2pPairCountLocal`) is still filled. The
replay is 483k particles on a sheet, while Beatnik's icosphere levels 4–5 are
2.5k–10k vertices, where per-call constant costs weigh more. Re-measuring
Beatnik's own `ff_maintain` share belongs to Beatnik's canopy_profiling tasks.
The `Optimizations.md` entry "Maintenance left after the indexed comm plan
(canopy_profiling O11, not started)" is deleted.
````
