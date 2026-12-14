# Hand-over note: Canopy near-field balance → Beatnik

This note lists the Beatnik changes that follow from Canopy's near-field-balance
work (design `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance/tasks/near-field-balance.md`,
progress log `tasks/near-field-balance-progress-log.md` in the same clone).

- **Verdict: REJECT.** Weighting Canopy's partition by near-field (P2P) pair
  work does not lower the slowest rank's evaluation time, so Beatnik adopts
  nothing and only records the result (B8).
- **Canopy branch:** `opt/near-field-balance` in the clone
  `/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance`,
  based on `origin/develop` `d5fe89dcdd0ab1d31ff5123e6d49cab1748798aa`.
- **Canopy commits.** The 12 `[NFB-T*]` code commits and their reverts (the
  `[NFB-T1]` and `[NFB-T2]` ones carried the API below):

  | Code commit | Prefix | Revert |
  | --- | --- | --- |
  | `3b9a3739c3ee69cc5182236971c145f3888c4d31` | `[NFB-T3]` | `7ac4ddb` |
  | `9ac049202e7ac37dfeaf6854bc5949aedd964351` | `[NFB-T3]` | `1152e19` |
  | `abb7c6b1e30914a95927bef8122067f7df4eef26` | `[NFB-T3]` | `207bc07` |
  | `f3ba2898a5c0db5d7f7ed5b2b52d7adba9fbcbc5` | `[NFB-T2]` | `0e30bc7` |
  | `84972839086c1f523061ac4beb4f888dee6b4b27` | `[NFB-T2]` | `8267a28` |
  | `c364a413ae0b00301a667c9cba8670aa30dfc90a` | `[NFB-T1]` | `27f4b70` |
  | `095e77c970d342948aebcba6b3c2a3e570b2fa61` | `[NFB-T1]` | `bb4aa60` |
  | `1d213873d19eb449dd7a2014ae62b951d7d0f3c7` | `[NFB-T1]` | `c16b91a` |
  | `e4933cee363079cb7ac1a0508a89313348582797` | `[NFB-T1]` | `a5cf32a` |
  | `bb894050afd1a6df602a804a7e2829d596fc1523` | `[NFB-T1]` | `b348e00` |
  | `96cfa465a1116b7e708907382d3609feddf343ad` | `[NFB-T1]` | `bdb9586` |
  | `77e006132d4a45a6571baf1fd277e969c42d35dc` | `[NFB-T1]` | `acb069a` |

  `Optimizations.md` record: `c4604e3c8727a971dc04efe7e4b0ac267c5b2e14`
  (`[NFB-T5]`). This note's commit: `c448b49c3fffb4fb9cc86360de70c23ac429f46d`.
- **Beatnik HEAD the anchors were read at:**
  `b70cfa63b1738de640f9d45f8c3944b3fa9870ef`
  (`/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik`).
- The user merges the branch into `develop`. It carries the reverts, the
  `Optimizations.md` record and this note; the Canopy code itself does not
  reach `develop`.

## Canopy API (not in `develop`)

At `f3ba289` Canopy had `enum class Canopy::PartitionWeight { ParticleCount, NearFieldWork }`
(`src/Canopy_TreePartitioner.hpp:76`) and `FmmConfig::partition_weight`,
default `ParticleCount` (`src/Canopy_Solver.hpp:221`); under `NearFieldWork`
`setup()` added one repartition weighted by each leaf's P2P pair work, and
`AdmissibleTopology`'s `RankImbalance` used the pair-work imbalance. That API
is reverted on the branch and absent from `develop`, so Beatnik has nothing to
select.

## Evidence

Canopy's `maintain_replay` replayed 12 levels per launch at np 4, 16, 32 and
64, with each weight (`count` = `ParticleCount`, `near-field` =
`NearFieldWork`) under the `exact` (`ex`) and `admissible` (`adm`) maintain
policies. $E^{*}$ is the slowest rank's evaluation wall per evaluation including
the amortised setup (s), $E$ the same without setup, $S$ setup (s), $P$ the
max/mean of `p2p_total` across ranks, $P_{\text{inter}}$ and $P_{\text{ghost}}$
its inter-kernel and ghost-communication parts, $B$ the number of
`AdmissibleTopology` Rebalances, and `imbalance` the max/mean − 1 of the
partition's own weight. Output of `compare_weight.py`, written to
`/p/lustre5/stewartj/Canopy/opt_near-field-balance/results/compare_weight.txt`
and `/p/lustre5/stewartj/Canopy/opt_near-field-balance/results/compare_weight.csv`:

```
== ex np 4
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          2     0.7286     0.0024     0.7256     0.5910     1.9868     0.0000     2.0016     1.3043         12     0.0277     0.2091     0.0240
  near-field          2     0.7908     0.0023     0.7865     0.8595     1.9953     0.0011     2.0100     1.2840         12     0.0594     0.2096     0.0639
  clause E*_near <= 1.02 E*_count: 0.7908 / 0.7286 = 1.0854 FAIL
== ex np 16
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.6174     0.0056     0.6146     0.5562     3.7375     0.0052     3.8429     1.2188         12     0.0251     0.1205     0.0815
  near-field          4     0.6130     0.0047     0.6092     0.7587     3.5387     0.0040     3.6434     1.2088         12     0.0327     0.1205     0.0768
  clause E*_near <= 1.02 E*_count: 0.6130 / 0.6174 = 0.9928 PASS
  clause P_near < 1.00 P_count: 3.5387 / 3.7375 = 0.9468 PASS
== ex np 32
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.5778     0.0076     0.5753     0.5015     5.0209     0.0070     5.3164     1.1901         12     0.0250     0.1060     0.0663
  near-field          4     0.6316     0.0373     0.6282     0.6879     4.8348     0.0054     5.0989     1.1959         12     0.0667     0.1055     0.0871
  clause E*_near < 1.00 E*_count: 0.6316 / 0.5778 = 1.0932 FAIL
  clause P_near < 1.00 P_count: 4.8348 / 5.0209 = 0.9629 PASS
== ex np 64
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.7089     0.0126     0.7065     0.4949     6.5353     0.0111     7.4629     1.1122         12     0.1174     0.0994     0.0916
  near-field          4     0.8032     0.0096     0.7997     0.6978     6.3821     0.0035     7.2392     1.1067         12     0.2154     0.0992     0.1079
  clause E*_near < 1.00 E*_count: 0.8032 / 0.7089 = 1.1329 FAIL
  clause P_near < 1.00 P_count: 6.3821 / 6.5353 = 0.9766 PASS
== adm np 16
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.4681     0.0086     0.4644     0.7452     3.1542     0.0075     3.9534     1.1782          0        n/a        n/a     0.0607
  near-field          4     0.5979     0.0109     0.5912     1.3388     2.9729     0.0055     3.7703     1.1651          2     0.0000     0.0000     0.0988
  clause E*_near <= 1.02 E*_count: 0.5979 / 0.4681 = 1.2772 FAIL
  clause B_near <= B_count + 1: 2 vs 0 FAIL
== adm np 64
      weight       reps       E*_s      s(E*)        E_s        S_s          P       s(P)    P_inter    P_ghost          B   repart_s      cpb_s  imbalance
       count          4     0.4652     0.0154     0.4623     0.5830     4.8389     0.0090     8.0004     1.1059          0        n/a        n/a     0.0990
  near-field          4     1.1260     0.0081     1.1209     1.0232     4.4747     0.0110     7.3949     1.1122          8     0.2500     0.1737     0.1038
  clause E*_near <= 1.02 E*_count: 1.1260 / 0.4652 = 2.4204 FAIL
  clause B_near <= B_count + 1: 8 vs 0 FAIL
void check (count P >= 1.5): ex np16 P=3.7375, ex np32 P=5.0209, ex np64 P=6.5353, adm np16 P=3.1542, adm np64 P=4.8389 ok
VERDICT REJECT
```

Clauses (near/count):

| Clause | near | count | ratio | Result |
| --- | --- | --- | --- | --- |
| `ex` np 4 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.7908 | 0.7286 | 1.0854 | FAIL |
| `ex` np 16 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.6130 | 0.6174 | 0.9928 | PASS |
| `ex` np 32 $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ | 0.6316 | 0.5778 | 1.0932 | FAIL |
| `ex` np 64 $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ | 0.8032 | 0.7089 | 1.1329 | FAIL |
| `ex` np 16 $P_{\text{near}} < P_{\text{count}}$ | 3.5387 | 3.7375 | 0.9468 | PASS |
| `ex` np 32 $P_{\text{near}} < P_{\text{count}}$ | 4.8348 | 5.0209 | 0.9629 | PASS |
| `ex` np 64 $P_{\text{near}} < P_{\text{count}}$ | 6.3821 | 6.5353 | 0.9766 | PASS |
| `adm` np 16 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 0.5979 | 0.4681 | 1.2772 | FAIL |
| `adm` np 16 $B_{\text{near}} \le B_{\text{count}} + 1$ | 2 | 0 | — | FAIL |
| `adm` np 64 $E^{*}_{\text{near}} \le 1.02\,E^{*}_{\text{count}}$ | 1.1260 | 0.4652 | 2.4204 | FAIL |
| `adm` np 64 $B_{\text{near}} \le B_{\text{count}} + 1$ | 8 | 0 | — | FAIL |

- **Void check:** passes; every `count` arm at np ≥ 16 has $P \ge 1.5$
  (`ex` 3.7375/5.0209/6.5353 at np 16/32/64, `adm` 3.1542/4.8389 at np 16/64),
  so the replay does show the imbalance the work set out to fix.
- **Deciding clauses:** `ex` $E^{*}_{\text{near}} < E^{*}_{\text{count}}$ fails
  at np 32 (1.0932) and np 64 (1.1329); every `adm` clause fails.
- **Reading:** in every `near-field` arm the work imbalance the partition
  targeted is 0.06–0.11 while $P_{\text{inter}}$ stays at 2.0–7.4, np 4
  included, and $P_{\text{ghost}}$ is 1.1–1.3. The slow rank's P2P
  inter-kernel time does not follow pair work, so balancing pair work does
  not balance it. Under `adm` the work weight also triggers extra
  `RankImbalance` Rebalances (2 and 8 against 0).
- **Jobs (Canopy, tuolumne flux):** `f3qxmkoZxAxo` (np 4), `f3qxmm5kQLM5` and
  `f3qxp2BSarsH` (np 16), `f3qxmmNctALf` and `f3qxp2TPh8iT` (np 32),
  `f3qxmmemrLSb` and `f3qy7GocYGZV` (np 64). Logs:
  `/p/lustre5/stewartj/Canopy/opt_near-field-balance/logs/canopy-nfb-replay.<jobid>.log`.
- **Staged `COMMIT`:** `13d890deac37c017181cf8db1719b9e88b2eec0f` (binary built
  at `9ac0492`).

## Beatnik changes

Paths are absolute; line numbers are at Beatnik
`b70cfa63b1738de640f9d45f8c3944b3fa9870ef`. Each anchor is found by
`grep -nF '<anchor>' <path>`.

- **B1** — not applied: Canopy has no `PartitionWeight` to mirror (REJECT).
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_Types.hpp`,
  anchor `enum class FmmEmptyLeafPairs` (`:233`).
- **B2** — not applied: no `FmmParams::partition_weight` without B1.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_Params.hpp`,
  anchor `FmmEmptyLeafPairs empty_leaf_pairs` (`:516`).
- **B3** — not applied: `Canopy::FmmConfig` has no `partition_weight` to set.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/src/Beatnik_FarFieldInterface.hpp`,
  anchor `switch ( _params.empty_leaf_pairs )` (`:1195`, in `buildConfig` at
  `:1152`).
- **B4** — not applied: no `--br-fmm-partition-weight` option without B2.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/examples/02_adaptive_mesh_bubble/InputFile.hpp`,
  anchor `t["br-fmm-empty-leaf-pairs"]` (`:558`; help text `:1184`, knob
  comment `:497`).
- **B5** — not applied: no `partition_weight=` config field without B2.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/examples/02_adaptive_mesh_bubble/profile_bubble.cpp`,
  anchor `empty_leaf_pairs=<all|near_occupied>` (`:53`; `--help` grammar
  `:236`, `### BEATNIK_PROFILE config` printf `:319`).
- **B6** — not applied: no `partition_weight` field to parse without B5.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/scripts/tuolumne/steve_profiling/parse_profile.py`,
  anchor `CONFIG_FIELDS = (` (`:77`).
- **B7** — not applied: no option or `FmmParams` member to document.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/README.md`, anchor
  `` | `--br-fmm-empty-leaf-pairs` `` (`:470`; config grammar `:370`, FMM
  tunables `:454`, CLI-option sentence `:497`, `FmmParams` row `:512`).
- **B9** — not applied: Beatnik's Canopy dependency stays where it is; the
  Canopy commits it would need are reverted.
  `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/systems/tuolumne/spack.yaml`,
  anchor `canopy@develop +profiling profiling_level=2` (`:16`).

### B8 — record the rejection in `Optimizations.md`

**File:** `/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`.
**Anchor:** `Balance near-field work, not vertex count` (`:50`), the entry
"Balance near-field work, not vertex count, across ranks" (`:50-62`).
**Edit:** append these two sentences to the end of that entry, after
"Beatnik's share of the step outside `ff_solve`")." on `:62`, wrapped like the
rest of the entry:

> *[Canopy-side, rejected]* Canopy tried weighting the ParMETIS leaf by its
> near-field pair work (`opt/near-field-balance`,
> `tasks/near-field-balance.md` T4) and its `maintain_replay` `exact` runs give
> a REJECT verdict on the failing clause $E^{*}_{\text{near}} < E^{*}_{\text{count}}$:
> the slowest-rank evaluation wall $E^{*}$ is 0.5778 s (`count`) against
> 0.6316 s (`near-field`) at np 32 with P2P imbalance $P$ 5.0209 against 4.8348,
> and 0.7089 s against 0.8032 s at np 64 with $P$ 6.5353 against 6.3821
> (Canopy jobs `f3qxmmNctALf`, `f3qxp2TPh8iT`, `f3qxmmemrLSb`, `f3qy7GocYGZV`).
> The work weight brings the pair-work imbalance down to 0.06–0.11 while the
> P2P inter-kernel imbalance $P_{\text{inter}}$ stays at 2.0–7.4 at every np
> from 4 to 64, so the slow rank's inter-kernel time does not follow pair work
> and a pair-work leaf weight does not target it.

**Evidence:** section "Evidence" above, rows `ex` np 32 and np 64.

## Verification

REJECT: Beatnik's only change is B8, a documentation edit, so Beatnik builds
and runs nothing for it. The check is that B8's text is present:
`grep -n 'Canopy-side, rejected' /g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/Optimizations.md`
prints one line inside the entry "Balance near-field work, not vertex count,
across ranks". The commit follows Beatnik's own rules in its `CLAUDE.md` and
`systems/tuolumne/claude.md`.
