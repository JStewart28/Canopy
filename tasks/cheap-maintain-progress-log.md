# Cheap maintenance for slowly moving particles — progress log

Session record for cheap-maintain. Companion to `cheap-maintain.md`, which holds
the design, the task sequence and the risks; this file holds what actually
happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `cheap-maintain.md` can cite it
by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`**: the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion: each job's ID, script,
output path, and the direction it showed. A review can then verify the task
from that output instead of queueing another run.

Reviews of a task are recorded here too, as `## <ID> review` sections written
by `review-task`, and a feature-wide sweep as `## Sweep`. They follow the same
rules, end with the same `**Affects:**` line, and are how a later session
learns what a review required.

**End each section with `**Affects:**`**: the later task IDs whose stated plan
this entry changes, one clause each on how, or `none`. A finding that
invalidates a later task is worthless if the session starting that task has to
read the whole log to notice it; this line is the index that makes it findable.

Worth recording, because none of it is recoverable from the code afterwards:
semantic decisions and what forced them, signature changes and why they could
not stay as they were, bugs that only running revealed, measured numbers, and
approaches tried that did not work. Record too where the implementation
departed from the task's stated **Do** steps, and why. A task marked `**DONE**`
that was done differently than it was written is the quietest way for a design
to stop describing the code.

## Measurements

The measurements the design's Problem section rests on, taken before T1.

**Commits:** none (no Canopy code changed).

**Jobs:**

- `f3pbnoq4x6Vm`: a downstream application's binary linked against Canopy
  `9cb0682` (`+profiling profiling_level=2`, reporting on), 1 node pdebug,
  np 4. It ran 12 application steps (3 evaluations each) from level 2001,
  printing every `[Canopy diag] auto_maintain` line, and wrote positions at
  every level.
  - Log: `/p/lustre5/stewartj/beatnik/sp/kchg/run/kchg.launch.log`, rc 0,
    wall 58.5 s.
  - Output: the 13 position levels now in
    `/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense/`.

**Canopy's own decisions** (35 lines; the first evaluation is `setup`):

- every line is `action=Rebalance`;
- `N_total` 23,627–23,661;
- `k_changed` per evaluation, grouped by application step:
  `92 57 57 | 93 43 43 | 121 57 57 | 73 21 21 | 98 37 37 | 67 30 30 | 75 55 55 | 93 47 47 | 98 39 39 | 84 53 53 | 66 40 40 | 75 37`.

The second and third value of every group are equal. The tree at an
application step's third intermediate position differs from the second's by y
keys, and the next step's first position returns to the second's tree. The
first value of each group (the tree at the step's second intermediate position
against the previous step's end) equals the replica's level-to-level
`k_changed` below exactly. So the tree at the second intermediate position is
the tree at the step's end.

**Replica.** `tree_replica.py` (beside the data; it cites the TreeBuilder lines
it replicates) on `dense/`:

- level-to-level `k_changed` 92, 93, 121, 73, 98, 67, 75, 93, 98, 84, 66, 75:
  equal to Canopy's at all 12;
- cell counts equal Canopy's `N_total` wherever the new tree is the larger
  (`N_total` is the larger of the two counts);
- root half-width 0.5 at every level;
- root centre drift 1.85e-5 per level in z, 0.019 of the finest (depth-10)
  cell width.

**Classification of the changes**, per level pair:

```
level  k_changed  split(+children)  merge(-children)  octant_appear  octant_vanish  changed keys at depth 5..10
2002    92   10 (+39)    5 (-25)   14   14  [0, 16, 24, 52, 0, 0]
2003    93    8 (+40)    7 (-33)   11    9  [0,  6, 25, 62, 0, 0]
2004   121    9 (+48)   11 (-55)    9    9  [1,  3, 46, 71, 0, 0]
2005    73    6 (+30)    4 (-20)    8   15  [0, 17, 28, 28, 0, 0]
2006    98    9 (+49)    6 (-23)    8   18  [0, 11, 47, 40, 0, 0]
2007    67    3 (+14)    7 (-35)   11    7  [0,  8, 30, 28, 0, 0]
2008    75    6 (+31)    6 (-26)   12    6  [2,  8, 18, 47, 0, 0]
2009    93    8 (+30)    6 (-30)   14   19  [3, 12, 35, 43, 0, 0]
2010    98    6 (+28)    9 (-43)   10   17  [2,  8, 41, 47, 0, 0]
2011    84   10 (+49)    2 (-10)   15   10  [3,  8, 40, 33, 0, 0]
2012    66    4 (+24)    7 (-30)    6    6  [0, 10, 26, 30, 0, 0]
2013    75    2  (+9)    9 (-41)   14   11  [3,  5, 25, 42, 0, 0]
```

**Root centre frozen** at level 2001 (replica section B): `k_changed` per level
pair 205, 152, 107, 120, 166, 139, 139, 126, 159, 121, 122, 129. That is
higher than with the drifting centre, so the drift is not the cause of the key
changes.

**Topology frozen** at level 2001, particles descended into it (section C), on
`dense/` and on `sparse/` (the same run's levels 2001–2051 every 10):

```
level  pruned-octant particles  max leaf  p99  leaves>64  leaves>128  sum(n^2) frozen/fresh
2002     16                      69       62    21         0           1.002
2010    212                      73       62    78         0           1.002
2013    286                      79       63    94         0           1.004
2020    464                      77       63   101         0           1.003
2030    740                      80       63   111         0           1.007
2040   1080                      88       64   163         0           1.010
2051   1513                      93       64   167         0           1.010
```

Complete octants on level 2001: 18,889 occupied leaves → 33,069 leaves
(+14,180 empty, 1.75×), 4,724 internal cells. No particle leaves the
tolerance-expanded root box through level 2051: the minimum distance to its
faces goes from 0.0456 to 0.0445.

**Per-evaluation cost** (the table in the design's Problem section): medians
over 199 steady application steps × 3 evaluations at np 1, 4, 16, 32 and 64,
from the application's profiled 200-step runs with the same Canopy build.

**Affects:**

- T1: its `keys_changed` sequence on `dense/` is the replica's sequence above.
- T2: about 14,200 empty leaves on level 2001 is the expected count.
- T6: the frozen-tree numbers are the replay prediction it checks against.
