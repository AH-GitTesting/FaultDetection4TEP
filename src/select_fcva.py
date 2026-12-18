#!/usr/bin/env python3
"""
Fault-blind design of the proposed FCVA detector.

Only the five fault-free runs that are NOT used for testing (3 training + 2
validation) are used here. Rotating cross-validation: in each fold one run is the
held-out "pseudo-test" run, the next one sets the limits and the other three fit
the model. For every candidate (EWMA weight lambda x channel set) the
cross-validated per-sample false-alarm rate is recorded.

Selection rule (no fault data involved): keep candidates whose CV false-alarm
rate is at most 1.5 x the nominal alpha = 1 % and that produced no confirmed
(6-in-a-row) false alarm; among them take the most sensitive one, i.e. the most
channels, then the smallest lambda (longest memory).
Writes results/sim/fcva_selection.csv and results/sim/fcva_config.json.
"""
import glob, json, os, sys, csv, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tepfdd.monitors import FusedCVAMonitor, Limits
from tepfdd.metrics import false_alarm_events
from run_detection import load_csv, ROOT
warnings.filterwarnings("ignore")

D = os.path.join(ROOT, "data", "sim")
runs = [load_csv(p) for p in sorted(glob.glob(os.path.join(D, "normal_train_r*.csv.gz")))] + \
       [load_csv(p) for p in sorted(glob.glob(os.path.join(D, "normal_valid_r*.csv.gz")))]
ALL = FusedCVAMonitor.ALL
SETS = {"all 7 channels": ALL,
        "without EWMA Ts2": tuple(c for c in ALL if c != "EWMA Ts2"),
        "without EWMA Ts2/Tr2": tuple(c for c in ALL if not c.startswith("EWMA"))}
rows = []
for lam in (0.05, 0.1, 0.2):
    for sname, ch in SETS.items():
        far, ev = [], 0
        for i in range(5):
            v = (i + 1) % 5
            tr = [runs[j] for j in range(5) if j not in (i, v)]
            M = FusedCVAMonitor(lags=3, order=30, lam=lam, channels=ch).fit(tr)
            L = Limits(0.01).fit([M.scores(runs[v])])
            _, R = L.alarms(M.scores(runs[i]))
            a = R[~np.isnan(R)] > 1
            far.append(a.mean()); ev += false_alarm_events(a, 6)
        rows.append(dict(lam=lam, channels=sname, n_channels=len(ch), cv_far=float(np.mean(far)),
                         cv_far_max=float(np.max(far)), cv_events=ev))
        print(rows[-1], flush=True)
ok = [r for r in rows if r["cv_far"] <= 0.015 and r["cv_events"] == 0]
best = sorted(ok, key=lambda r: (-r["n_channels"], r["lam"]))[0] if ok else \
       sorted(rows, key=lambda r: r["cv_far"])[0]
os.makedirs(os.path.join(ROOT, "results", "sim"), exist_ok=True)
with open(os.path.join(ROOT, "results", "sim", "fcva_selection.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
cfg = dict(lam=best["lam"], channels=list(SETS[best["channels"]]), rule="max channels, then min lambda, s.t. CV FAR<=1.5% and 0 events")
json.dump(cfg, open(os.path.join(ROOT, "results", "sim", "fcva_config.json"), "w"), indent=1)
print("selected:", best)
