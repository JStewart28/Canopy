# Optimization profiling suite (Tuolumne)

Every optimization design under `tasks/opt-*.md` is judged against one fixed
baseline, produced by this suite from commit `5c0363b` of `develop`. Each
design's final task reruns the same suite on its branch and compares.

## The baseline

`/p/lustre5/stewartj/Canopy/opt_baseline/`:

| Path | Contents |
|---|---|
| `COMMIT` | `5c0363b4c6f412825f0fdc5a8c47151ae16528bc` |
| `src/` | `git archive` of that commit; `src/build/` is its profiling build (`run_cmake_tuolumne.sh`: RelWithDebInfo, HIP, profiling level 2) |
| `stage/` | the staged drivers the baseline job ran (`bin/`, `COMMIT`) |
| `runs/` | one `<config>.log` per launch, plus `provenance.<jobid>.txt` |
| `summary.csv` | `opt_profile.py summary runs/` |
| `JOBID` | the flux job that produced `runs/` |

Do not write anything under `opt_baseline/`. It is shared by every design's
sessions.

## The configurations

`run_opt_profile.flux` runs twelve launches, one APU per rank, on up to 4 nodes
(17.5 minutes for the baseline job `f3pyUehLtCaK`):

| Config | Driver | Ranks | Problem |
|---|---|---|---|
| `lap_np01`, `ct_np01` | `scaling_breakdown`, `scaling_breakdown_ct` | 1 | 500k particles (`-l shared`) |
| `lap_np04`, `ct_np04` | same | 4 | 500k total (`-l strong`) |
| `lap_np16`, `ct_np16` | same | 16 | 500k total (`-l strong`) |
| `lap_w16`, `ct_w16` | same | 16 | 8M total, 500k per rank (`-l weak`) |
| `rep_exact_np01`, `rep_exact_np04` | `maintain_replay` | 1, 4 | `deforming_sheet_483k/dense`, defaults (`ExactTopology`) |
| `rep_adm_np01`, `rep_adm_np04` | `maintain_replay` | 1, 4 | same, `--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied` |

The scaling drivers' problem and states (`setup`, `cold`, `warmA`, `warmB`,
`maintain`, `tsolve`, and with `-S` `resetup` and `recold`) are described in
`figures/CLAUDE.md`; the replay driver's in `README.md` (Profiling). Replay
states are `solve` and `maintain`.

`opt_profile.py summary` names two cold quantities as states of their own:

- a scaling log's warm-up reps (rep id ≤ 0) as `<state>_w0`, e.g. `cold_w0`,
  the first cold solve in the process; measured reps keep the plain names;
- a replay log's solve at the first level, right after `setup`, as
  `first_solve` (one call, `n` = 1).

## Running it on a branch

From the clone, after building the three drivers in the clone's own profiling
build (never a bare `make`):

```bash
make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay   # in build-tuolumne/
D=/p/lustre5/stewartj/Canopy/opt_<design>
SHA=$(git rev-parse --short HEAD)
scripts/tuolumne/opt_profile/stage_opt_profile.sh build-tuolumne $D/stage_$SHA
flux batch scripts/tuolumne/opt_profile/run_opt_profile.flux $D/stage_$SHA $D/runs_$SHA
```

`stage_opt_profile.sh` takes an optional driver list after its two
arguments (`scaling_breakdown`, `scaling_breakdown_ct`, `maintain_replay`);
with none it stages all three.

Optional third and fourth arguments append flags to every scaling and every
replay launch. A run meant to be compared with the baseline passes none,
unless the design's metric is defined on a new opt-in mode, in which case the
design names the flags.

The job's own log goes to `/p/lustre5/stewartj/Canopy/opt_logs/`. Its last
line is `### suite status=0` when every launch reached its done marker.
Multi-node launches segfault at exit after finishing (Known_issues.md);
the suite judges a launch by its done marker, not by its exit code.

## Comparing

```bash
P=scripts/tuolumne/opt_profile/opt_profile.py
B=/p/lustre5/stewartj/Canopy/opt_baseline/runs
python3 $P compare $B $D/runs_$SHA --csv $D/compare_$SHA.csv \
    --metric 'rep_exact_*:maintain:comm_plan_build' ...
```

A metric is `CONFIGS:STATE:KEY[+KEY...]`: the sum, over the matching configs,
of each key's median across calls of the slowest rank's time. `compare` marks
each metric KEEP (improved at all, > 0 %) or REJECT, and exits 1 if any is
REJECT. `--csv` writes every (config, state, key) present in both runs with
its improvement.

## The acceptance rule

- Each optimization in a design names one target metric in this form. It is
  kept if that metric shows **any improvement** (> 0 %) against the baseline:
  a small gain is still a gain.
- An optimization with no improvement (≤ 0 %) is rejected: its commits are reverted with
  `git revert` (each optimization lands in its own commits so this is
  possible), and its `README.md` Future Optimizations entry stays, with one
  sentence giving the measured improvement and the job ID.
- A kept optimization's Future Optimizations entry is deleted from
  `README.md`.
- No kept optimization may make `drv_call_wall` of any config and state worse
  by 5 % or more. Such a regression is explained in the progress log, and the
  optimization is rejected unless the regression is outside the code it
  changed.
- Comm-dominated phases vary by up to 15 % between reps (figures/CLAUDE.md).
  A metric that is mostly communication needs a second suite run on the
  branch before a KEEP or REJECT within 5 points of the threshold (0 %) is
  final.

## Scale suite

`run_scale_profile.flux` is the multi-node sibling of `run_opt_profile.flux`:
the same arguments (`<stage_dir> <out_dir> [scaling args] [replay args]`), the
same `launch` helper, environment, provenance block and done-marker rule. It
runs on 16 nodes in `pbatch` (45 minutes), one APU per rank, and needs a stage
holding `scaling_breakdown_ct` and `maintain_replay`:

```bash
make -j 32 scaling_breakdown_ct maintain_replay   # in build-tuolumne/
D=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling
scripts/tuolumne/opt_profile/stage_opt_profile.sh build-tuolumne $D/stage_<tag> \
    scaling_breakdown_ct maintain_replay
flux batch scripts/tuolumne/opt_profile/run_scale_profile.flux $D/stage_<tag> $D/runs_<tag>
```

| Config | np | Driver and arguments | Env |
|---|---|---|---|
| `ct_np{16,32,64}` | 16, 32, 64 | `scaling_breakdown_ct -N 500000 -l strong -q -S -r 3 -w 1` | — |
| `ct_np{16,32,64}_wt` | same | the same plus `-W` | — |
| `rep_exact_np{16,32,64}` | same | `maintain_replay --label exact_np<n> <dense>` | — |
| `rep_exact_np{16,32,64}_wt` | same | the same plus `--comm-wait-split` | — |
| `rep_exact_np64_hl` | 64 | as `rep_exact_np64` | `HIP_ENABLE_DEFERRED_LOADING=0` |

The `_wt` configs turn on the comm-wait split: a timed `MPI_Barrier` before
each communication phase, into `m2m_allreduce_wait`, `m2l_comm_wait`,
`m2l_allreduce_wait`, `l2l_comm_wait`, `p2p_ghost_comm_wait` and
`repartition_wait`, so each phase's own key keeps only the transfer. The
barrier perturbs what follows it: a `_wt` config is for attribution only and
never supplies a metric. A wait key is charged at the first barrier after the
slow work, so read the sum of the `_wait` keys per call, not each one alone.

The job's own log goes to `$D/logs/`.
