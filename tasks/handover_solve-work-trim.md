# Beatnik hand-over: Canopy solve-work-trim

This file lists changes Beatnik should make as a consequence of Canopy's
solve-work-trim work. Canopy sessions did not make them, because they do not
edit, build or run Beatnik. Each `## B<n>` section is self-contained: a
session working in Beatnik applies it from this file alone.

**Canopy branch:** `opt/solve-work-trim`, not merged into Canopy `develop`.
**Canopy commits:** none yet (T1 not started).
**Beatnik read at:** `035c18a` (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`).
**Sections:**
- B1 — Delete the stale demanded-key `Optimizations.md` entry: advisory (documentation only; no build breaks without it).

## B1 — Delete the stale demanded-key Optimizations.md entry

**Target:** `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`,
lines 145-149 at Beatnik `035c18a`: the bullet beginning
"- **Profiling builds' demanded-key set costs 11–33 % of stage 3.**".

**Applies when:** now. Canopy `develop` already contains `fee4db3`.

**Edit:** delete this whole bullet, all five lines, and nothing around it:

```markdown
- **Profiling builds' demanded-key set costs 11–33 % of stage 3.**
  *[Canopy-side]* Median per state 11.1 % (level 5 np 1) to 32.6 % (level 4
  np 4) on HIP, 1.3–6.6 s per run, so a profiling build overstates
  production's stage 3. The dense merge already holds the distinct keys, so the
  count could be read from it. Observed in canopy_profiling O9 (`## O9`).
```

The bullet before it (ending "Observed in canopy_profiling O9 (`## O9`).")
and the bullet after it ("- **Canopy always computes the potential.**") stay.

**Evidence:** the entry's proposed fix is already in Canopy. The dense stage-3
path reads the demanded-key count off its distinct-key list and builds no set:
Canopy `src/Canopy_DownwardSweep.hpp:2968-2981` computes, inside
`CANOPY_SCOPED_TIMER_DETAILED( Canopy::Profiling::TIMER_ILIST_S3_INSTRUMENTATION )`,

```cpp
_m2l_demanded_op_count =
    static_cast<int>( std::min( n_distinct_sz, demand_cap ) );
```

with `demand_cap = M2L_DEMAND_COUNT_CAP`. The `std::unordered_set<M2LKey, M2LKeyHash>`
(`:2612`) exists only inside `if ( !_dense_key_classify )` (`:2351-2759`), the
hash-map path. The dense path is the default on both sides:
`bool dense_key_classify = true;` in Canopy `src/Canopy_Solver.hpp:170` and in
Beatnik `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_Params.hpp:532`.
The change landed in Canopy as opt-ilist-build T2, squash-merged into
`develop` as `fee4db3` ("Opt/ilist build (#26)"; the T2 commit on the
pre-squash branch was `0e34dc4`, "ilist-build A: read the dense path's
demanded-key count off first_seen"). Its verification, Canopy
`tasks/opt-ilist-build-progress-log.md` V1 compare (line 950), measured
`lap_*,ct_*:warmB:ilist_s3_instrumentation` at 6.093e-03 s before and
4.41e-06 s after, +99.9 %. The entry's 11–33 % (canopy_profiling O9) was
measured before that change, so it no longer describes Canopy.

**Verify:** in `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`, run
`grep -n "demanded-key set" Optimizations.md`. Pass: it prints nothing.
Failure direction: any match means the bullet, or part of it, is still there.
Also confirm `grep -n "Canopy always computes the potential" Optimizations.md`
still matches once (the next entry was not deleted with it). No build or run:
the change is documentation, and takes seconds.
