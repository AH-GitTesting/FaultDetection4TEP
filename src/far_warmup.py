#!/usr/bin/env python3
"""Sensitivity check: false alarms with and without the first hour after simulator
initialisation (start-up transient). Reads results/sim/scores, writes results/sim/far_warmup.csv."""
import csv, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tepfdd.metrics import false_alarm_events
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for m in ["PCA", "DPCA", "CVA", "AE", "FCVA"]:
    for skip in (0, 20):
        a_all, ev, hrs = [], 0, 0.0
        for p in sorted(glob.glob(os.path.join(ROOT, "results", "sim", "scores", f"{m}_*.npz"))):
            R = np.load(p)["R"]
            end = 160 if "idv" in os.path.basename(p) else len(R)
            seg = R[skip:end]
            seg = seg[~np.isnan(seg)] > 1
            a_all.append(seg); ev += false_alarm_events(seg, 6); hrs += len(seg) * 0.05
        a = np.concatenate(a_all)
        by_hour = None
        rows.append(dict(method=m, warmup_excluded_h=skip * 0.05, FAR=round(float(a.mean()), 4),
                         confirmed_events=ev, hours=round(hrs)))
with open(os.path.join(ROOT, "results", "sim", "far_warmup.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
