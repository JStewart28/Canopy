#!/usr/bin/env python3
############################################################################
# Copyright (c) 2025 by the Canopy authors                                 #
# All rights reserved.                                                     #
#                                                                          #
# This file is part of the Canopy library. Canopy is distributed under a   #
# BSD 3-clause license. For the licensing terms see the LICENSE file in    #
# the top-level directory.                                                 #
#                                                                          #
# SPDX-License-Identifier: BSD-3-Clause                                    #
############################################################################
"""Compare the partition weights on maintain_replay runs.

  compare_weight.py <run_dir>... [--csv FILE]

Each <run_dir> holds the <tag>.log files run_nfb_replay.flux writes, tag
<ex|adm>_<w>_np<NN>_<rep>. Figures per launch (tasks/near-field-balance.md,
"Validation at scale"):

  E   median over the evaluation levels of max_s(maintain, drv_call_wall)
      + max_s(solve, drv_call_wall), from the CANOPY_TIMER lines
  S   max_s(setup, drv_call_wall) at the first level
  E*  E + S / 200
  P   median_max_s / median_mean_s of REPLAY_MEDIAN state=solve key=p2p_total;
      P_inter (p2p_inter_kernel) and P_ghost (p2p_ghost_comm) likewise
  B   REPLAY lines with action=Rebalance

An arm (policy, np, weight) reports the mean over its reps; B is the largest
rep's count. The spread s of E* and P is (max - min) / mean over the reps,
n/a with one rep. Per (policy, np) it prints both weights, every verdict-rule
clause that applies as PASS, FAIL or CLOSE (n/a when a weight is missing),
then the void check and a final line

  VERDICT KEEP | REJECT | VOID | NEEDS-REPEAT <np list> | INCOMPLETE missing <arms>

A clause on E* or P is CLOSE when its near/count ratio lies within
max(0.05, s_count, s_near) of its threshold and each arm has exactly two
reps; with one rep there is no spread, and with more (the repeat, reps c and
d) the judgement is final. INCOMPLETE is printed when an arm the verdict rule
needs is absent.

Exit status 1, naming the file and the field, when a log lacks REPLAY_DONE,
a required field is absent, its tag disagrees with its REPLAY_CONFIG, or two
logs of one (policy, np) have REPLAY_CONFIG records that differ in a field
other than run and partition_weight. Otherwise 0.
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "opt_profile"))
from opt_profile import KV, parse_replay  # noqa: E402

TAG = re.compile(r"^(ex|adm)_([\w-]+)_np(\d+)_(\w+)$")
POLICY_NAME = {"ex": "exact", "adm": "admissible"}
WEIGHTS = ("count", "near-field")
SETUP_AMORTIZATION = 200.0
VOID_P = 1.5
CLOSE_MIN = 0.05

# (policy, np) -> clauses: (figure, threshold, strict). Holds when
# near / count < threshold (strict) or <= threshold.
CLAUSES = {
    ("ex", 4): [("E*", 1.02, False)],
    ("ex", 16): [("E*", 1.02, False), ("P", 1.00, True)],
    ("ex", 32): [("E*", 1.00, True), ("P", 1.00, True)],
    ("ex", 64): [("E*", 1.00, True), ("P", 1.00, True)],
    ("adm", 16): [("E*", 1.02, False), ("B", None, False)],
    ("adm", 64): [("E*", 1.02, False), ("B", None, False)],
}
VOID_ARMS = [("ex", 16), ("ex", 32), ("ex", 64), ("adm", 16), ("adm", 64)]


def fail(msg):
    print(f"compare_weight: {msg}", file=sys.stderr)
    sys.exit(1)


def need(d, key, path, what):
    if key not in d:
        fail(f"{path}: {what} lacks field {key}")
    return d[key]


def parse_launch(path):
    m = TAG.match(os.path.basename(path)[:-4])
    if not m:
        fail(f"{path}: file name is not a <policy>_<w>_np<NN>_<rep> tag")
    policy, _, np_s, rep = m.groups()
    config = None
    wall = {}
    rebalances = 0
    imbalances = []
    done = False
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("REPLAY_CONFIG "):
                config = dict(KV.findall(line))
            elif line.startswith("CANOPY_TIMER ") and "key=drv_call_wall " in line:
                d = dict(KV.findall(line))
                wall[(d["state"], int(d["level"]))] = float(d["max_s"])
            elif line.startswith("REPLAY "):
                d = dict(KV.findall(line))
                if need(d, "action", path, "REPLAY line") == "Rebalance":
                    rebalances += 1
                imbalances.append(float(need(d, "imbalance", path,
                                             "REPLAY line")))
            elif line.startswith("REPLAY_DONE "):
                done = True
    if not done:
        fail(f"{path}: no REPLAY_DONE line")
    if config is None:
        fail(f"{path}: no REPLAY_CONFIG line")
    weight = need(config, "partition_weight", path, "REPLAY_CONFIG")
    if weight not in WEIGHTS:
        fail(f"{path}: REPLAY_CONFIG partition_weight={weight} is not "
             f"count or near-field")
    if need(config, "maintain_policy", path, "REPLAY_CONFIG") != POLICY_NAME[policy]:
        fail(f"{path}: REPLAY_CONFIG maintain_policy={config['maintain_policy']} "
             f"disagrees with tag policy {policy}")
    if int(need(config, "np", path, "REPLAY_CONFIG")) != int(np_s):
        fail(f"{path}: REPLAY_CONFIG np={config['np']} disagrees with tag "
             f"np{np_s}")
    first = int(need(config, "first", path, "REPLAY_CONFIG"))
    if ("setup", first) not in wall:
        fail(f"{path}: no CANOPY_TIMER state=setup level={first} "
             f"key=drv_call_wall")
    levels = sorted(l for (s, l) in wall if s == "maintain")
    if not levels:
        fail(f"{path}: no CANOPY_TIMER state=maintain key=drv_call_wall")
    per_level = []
    for l in levels:
        if ("solve", l) not in wall:
            fail(f"{path}: no CANOPY_TIMER state=solve level={l} "
                 f"key=drv_call_wall")
        per_level.append(wall[("maintain", l)] + wall[("solve", l)])
    medians = parse_replay(path)

    def ratio(key):
        v = medians.get(("solve", key))
        if v is None:
            fail(f"{path}: no REPLAY_MEDIAN state=solve key={key}")
        return v[1] / v[0] if v[0] > 0 else float("nan")

    def maint(key):
        v = medians.get(("maintain", key))
        return v[1] if v is not None else None

    e = statistics.median(per_level)
    s = wall[("setup", first)]
    return {
        "path": path, "policy": policy, "np": int(np_s), "rep": rep,
        "weight": weight, "config": config,
        "E": e, "S": s, "E*": e + s / SETUP_AMORTIZATION,
        "P": ratio("p2p_total"), "P_inter": ratio("p2p_inter_kernel"),
        "P_ghost": ratio("p2p_ghost_comm"), "B": rebalances,
        "repartition": maint("repartition"),
        "comm_plan_build": maint("comm_plan_build"),
        "imbalance": statistics.mean(imbalances) if imbalances else None,
    }


def check_configs(launches):
    groups = {}
    for x in launches:
        groups.setdefault((x["policy"], x["np"]), []).append(x)
    for xs in groups.values():
        ref = xs[0]
        for x in xs[1:]:
            for k in sorted(set(ref["config"]) | set(x["config"])):
                if k in ("run", "partition_weight"):
                    continue
                a, b = ref["config"].get(k), x["config"].get(k)
                if a != b:
                    fail(f"{x['path']}: REPLAY_CONFIG field {k}={b} differs "
                         f"from {ref['path']} ({k}={a})")
    return groups


def arm_figures(xs):
    def mean(k):
        vals = [x[k] for x in xs if x[k] is not None]
        return statistics.mean(vals) if vals else None

    def spread(k):
        if len(xs) < 2:
            return None
        vals = [x[k] for x in xs]
        m = statistics.mean(vals)
        return (max(vals) - min(vals)) / m if m else None

    out = {k: mean(k) for k in ("E", "S", "E*", "P", "P_inter", "P_ghost",
                                "repartition", "comm_plan_build",
                                "imbalance")}
    out["B"] = max(x["B"] for x in xs)
    out["s_E*"] = spread("E*")
    out["s_P"] = spread("P")
    out["reps"] = len(xs)
    out["rep_names"] = ",".join(sorted(x["rep"] for x in xs))
    return out


def fmt(v, spec=".4f"):
    return "n/a" if v is None else format(v, spec)


def judge(fig, threshold, strict, count, near):
    """Returns (text, state) with state PASS, FAIL, CLOSE or None (n/a)."""
    if count is None or near is None:
        return f"{fig}: n/a (needs both weights)", None
    if fig == "B":
        ok = near["B"] <= count["B"] + 1
        state = "PASS" if ok else "FAIL"
        return (f"B_near <= B_count + 1: {near['B']} vs {count['B']} "
                f"{state}"), state
    r = near[fig] / count[fig]
    ok = r < threshold if strict else r <= threshold
    state = "PASS" if ok else "FAIL"
    s_c, s_n = count["s_" + fig], near["s_" + fig]
    if count["reps"] == 2 and near["reps"] == 2 and s_c is not None \
            and s_n is not None:
        if abs(r - threshold) <= max(CLOSE_MIN, s_c, s_n):
            state = "CLOSE"
    op = "<" if strict else "<="
    return (f"{fig}_near {op} {threshold:.2f} {fig}_count: "
            f"{near[fig]:.4f} / {count[fig]:.4f} = {r:.4f} {state}"), state


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--csv")
    args = ap.parse_args()

    launches = []
    for d in args.run_dirs:
        logs = sorted(glob.glob(os.path.join(d, "*.log")))
        if not logs:
            fail(f"{d}: no <tag>.log files")
        launches += [parse_launch(p) for p in logs]
    groups = check_configs(launches)

    arms = {}
    for (policy, np_), xs in groups.items():
        for w in WEIGHTS:
            ws = [x for x in xs if x["weight"] == w]
            if ws:
                arms[(policy, np_, w)] = arm_figures(ws)

    cols = ["weight", "reps", "E*_s", "s(E*)", "E_s", "S_s", "P", "s(P)",
            "P_inter", "P_ghost", "B", "repart_s", "cpb_s", "imbalance"]
    states = []
    close_nps = set()
    csv_rows = []
    for key in sorted(groups, key=lambda k: (k[0] != "ex", k[1])):
        policy, np_ = key
        print(f"== {policy} np {np_}")
        print("  " + " ".join(f"{c:>10}" for c in cols))
        for w in WEIGHTS:
            a = arms.get((policy, np_, w))
            if a is None:
                print(f"  {w:>10} " + "missing")
                continue
            row = [w, str(a["reps"]), fmt(a["E*"]), fmt(a["s_E*"]),
                   fmt(a["E"]), fmt(a["S"]), fmt(a["P"]), fmt(a["s_P"]),
                   fmt(a["P_inter"]), fmt(a["P_ghost"]), str(a["B"]),
                   fmt(a["repartition"]), fmt(a["comm_plan_build"]),
                   fmt(a["imbalance"])]
            print("  " + " ".join(f"{c:>10}" for c in row))
            csv_rows.append([policy, np_, w, a["rep_names"], a["E*"],
                             a["s_E*"], a["E"], a["S"], a["P"], a["s_P"],
                             a["P_inter"], a["P_ghost"], a["B"],
                             a["repartition"], a["comm_plan_build"],
                             a["imbalance"]])
        clauses = CLAUSES.get(key)
        if not clauses:
            print("  clauses: none apply at this (policy, np)")
            continue
        count = arms.get((policy, np_, "count"))
        near = arms.get((policy, np_, "near-field"))
        for fig, thr, strict in clauses:
            text, state = judge(fig, thr, strict, count, near)
            print(f"  clause {text}")
            states.append(state)
            if state == "CLOSE":
                close_nps.add(np_)

    present = [(p, n) for (p, n) in VOID_ARMS if (p, n, "count") in arms]
    if not present:
        print("void check: n/a (no count arm at np >= 16)")
        void = False
    else:
        parts = []
        void = False
        for p, n in present:
            pv = arms[(p, n, "count")]["P"]
            parts.append(f"{p} np{n} P={pv:.4f}")
            void = void or pv < VOID_P
        absent = [f"{p} np{n}" for (p, n) in VOID_ARMS if (p, n) not in present]
        print(f"void check (count P >= {VOID_P}): " + ", ".join(parts) +
              (" VOID" if void else " ok") +
              (f" (absent: {', '.join(absent)})" if absent else ""))

    missing = [f"{p}_{'near' if w == 'near-field' else w}_np{n:02d}"
               for (p, n) in CLAUSES for w in WEIGHTS
               if (p, n, w) not in arms]
    if missing:
        verdict = "INCOMPLETE missing " + ",".join(missing)
    elif void:
        verdict = "VOID"
    elif close_nps:
        verdict = "NEEDS-REPEAT " + ",".join(str(n) for n in sorted(close_nps))
    elif all(s == "PASS" for s in states):
        verdict = "KEEP"
    else:
        verdict = "REJECT"

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["policy", "np", "weight", "reps", "E_star_s",
                        "spread_E_star", "E_s", "S_s", "P", "spread_P",
                        "P_inter", "P_ghost", "B", "repartition_max_s",
                        "comm_plan_build_max_s", "imbalance_mean"])
            w.writerows(csv_rows)
    print(f"VERDICT {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
