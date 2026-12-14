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
"""Summarize and compare runs of the optimization profiling suite.

  opt_profile.py summary <run_dir> [--csv FILE]
  opt_profile.py compare <base_dir> <new_dir> [--metric SPEC ...]
                         [--threshold 0] [--all] [--csv FILE]

<run_dir> holds the per-config logs run_opt_profile.flux writes
(<config>.log). A summary row is one (config, state, key):

  scaling_breakdown logs (lap_*, ct_*): the median over every measured call
    of that state (every step of maintain/tsolve pooled) of the across-rank
    mean (median_mean_s) and max (median_max_s). Measured reps give the
    driver's states (setup, cold, warmA, resetup, recold, maintain, tsolve,
    warmB); warm-up reps (rep id <= 0) give the same states suffixed _w0
    (cold_w0 is the first cold solve in the process).
  maintain_replay logs (rep_*): the driver's own REPLAY_MEDIAN lines, the
    median over the evaluated levels, plus state first_solve: the single
    solve after setup at the first level (n = 1).

A metric SPEC is  CONFIGS:STATE:KEY[+KEY...]  where CONFIGS is a config name,
a comma-separated list, or a glob (ct_*). The metric's value is the sum of the
keys' median_max_s (the slowest rank: what the caller waits for), summed over
the matching configs. compare prints each metric's base and new value and the
improvement, (base - new) / base, and marks it KEEP when the improvement is
above --threshold percent (default 0: any improvement) and REJECT otherwise. The exit status is 0 when every
metric is KEEP, 1 otherwise.

drv_call_wall is the driver's fenced wall time of one whole call; use it for
the no-regression check on the call a change targets.
"""
import argparse
import csv
import fnmatch
import glob
import os
import re
import statistics
import sys

KV = re.compile(r"(\w+)=(\S+)")


def parse_scaling(path):
    vals = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("CANOPY_TIMER "):
                d = dict(KV.findall(line))
                state = d["state"]
                if int(d["rep"]) <= 0:
                    state += "_w0"
                k = (state, d["key"])
                vals.setdefault(k, ([], []))
                vals[k][0].append(float(d["mean_s"]))
                vals[k][1].append(float(d["max_s"]))
    return {k: (statistics.median(m), statistics.median(x), len(m))
            for k, (m, x) in vals.items()}


def parse_replay(path):
    out = {}
    first = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("REPLAY_CONFIG "):
                first = dict(KV.findall(line)).get("first")
            elif line.startswith("CANOPY_TIMER "):
                d = dict(KV.findall(line))
                if d["state"] == "solve" and d.get("level") == first:
                    out[("first_solve", d["key"])] = (float(d["mean_s"]),
                                                      float(d["max_s"]), 1)
            elif line.startswith("REPLAY_MEDIAN "):
                d = dict(KV.findall(line))
                out[(d["state"], d["key"])] = (float(d["median_mean_s"]),
                                               float(d["median_max_s"]),
                                               int(d["n"]))
    return out


def load(run_dir):
    rows = {}
    logs = sorted(glob.glob(os.path.join(run_dir, "*.log")))
    if not logs:
        sys.exit(f"no <config>.log files in {run_dir}")
    for log in logs:
        cfg = os.path.basename(log)[:-4]
        with open(log, errors="replace") as f:
            text = f.read()
        if cfg.startswith("rep_"):
            if "REPLAY_DONE" not in text:
                print(f"warning: {log} did not finish; skipped", file=sys.stderr)
                continue
            parsed = parse_replay(log)
        else:
            if "### CANOPY_SCALING done" not in text:
                print(f"warning: {log} did not finish; skipped", file=sys.stderr)
                continue
            parsed = parse_scaling(log)
        for (state, key), v in parsed.items():
            rows[(cfg, state, key)] = v
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def metric_value(rows, spec):
    try:
        cfgs, state, keys = spec.split(":")
    except ValueError:
        sys.exit(f"bad metric '{spec}': want CONFIGS:STATE:KEY[+KEY...]")
    pats = cfgs.split(",")
    configs = sorted({c for (c, _, _) in rows
                      if any(fnmatch.fnmatch(c, p) for p in pats)})
    if not configs:
        return None, f"no config matches {cfgs}"
    total = 0.0
    for c in configs:
        for k in keys.split("+"):
            v = rows.get((c, state, k))
            if v is None:
                return None, f"{c}:{state}:{k} missing"
            total += v[1]
    return total, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("run_dir")
    s.add_argument("--csv")
    c = sub.add_parser("compare")
    c.add_argument("base_dir")
    c.add_argument("new_dir")
    c.add_argument("--metric", action="append", default=[])
    c.add_argument("--threshold", type=float, default=0.0)
    c.add_argument("--all", action="store_true",
                   help="also print every (config, state, key) present in both")
    c.add_argument("--csv")
    a = ap.parse_args()

    if a.cmd == "summary":
        rows = load(a.run_dir)
        out = [(c, s_, k, f"{v[0]:.6e}", f"{v[1]:.6e}", v[2])
               for (c, s_, k), v in sorted(rows.items())]
        hdr = ["config", "state", "key", "median_mean_s", "median_max_s", "n"]
        if a.csv:
            write_csv(a.csv, hdr, out)
        else:
            print(",".join(hdr))
            for r in out:
                print(",".join(map(str, r)))
        return 0

    base, new = load(a.base_dir), load(a.new_dir)
    if a.all or a.csv:
        out = []
        for k in sorted(set(base) & set(new)):
            b, n = base[k][1], new[k][1]
            imp = 100.0 * (b - n) / b if b > 0 else float("nan")
            out.append((*k, f"{b:.6e}", f"{n:.6e}", f"{imp:.1f}"))
        hdr = ["config", "state", "key", "base_max_s", "new_max_s",
               "improvement_pct"]
        if a.csv:
            write_csv(a.csv, hdr, out)
        if a.all:
            print(",".join(hdr))
            for r in out:
                print(",".join(map(str, r)))
    status = 0
    for spec in a.metric:
        b, eb = metric_value(base, spec)
        n, en = metric_value(new, spec)
        if b is None or n is None or b <= 0:
            print(f"ERROR {spec}: {eb or en or 'zero baseline'}")
            status = 1
            continue
        imp = 100.0 * (b - n) / b
        verdict = "KEEP" if imp > a.threshold else "REJECT"
        if verdict == "REJECT":
            status = 1
        print(f"{verdict} {spec}: base {b:.6e} s  new {n:.6e} s  "
              f"improvement {imp:+.1f}% (threshold {a.threshold:g}%)")
    return status


if __name__ == "__main__":
    sys.exit(main())
