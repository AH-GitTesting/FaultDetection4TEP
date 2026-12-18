#!/usr/bin/env python3
"""
Generate Tennessee Eastman Process (TEP) datasets with the jkitchin Python
simulator (github.com/jkitchin/tennessee-eastman-profbraatz, package `tep`).

The design follows Russell, Chiang & Braatz (2000):
  * sampling interval 3 min, 52 variables = XMEAS(1-41) + XMV(1-11)
  * fault "training" runs : 25 h, fault switched on at 1 h  (500 samples)
  * fault "testing"  runs : 48 h, fault switched on at 8 h  (960 samples)
Every run has its own random seed, so the training, validation and test data are
independent noise/disturbance realisations.

Datasets written to data/sim/ (one gzip CSV per run, 52 columns + time):
  normal_train_r{1..3}.csv.gz  3 x 48 h fault-free  -> model fitting
  normal_valid_r{1..2}.csv.gz  2 x 48 h fault-free  -> control limits
  normal_test_r{1..3}.csv.gz   3 x 48 h fault-free  -> false-alarm rate
  idv{XX}_train_r1.csv.gz      25 h, onset 1 h      -> fault identification
  idv{XX}_test_r{1..3}.csv.gz  48 h, onset 8 h      -> blind detection test
A manifest (data/sim/manifest.csv) records seed, onset, shutdown time for each run.

Usage:  python src/generate_data.py [--workers 2] [--test-reps 3] [--quick]
"""
import argparse, csv, gzip, hashlib, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "sim")
DT_REC = 180                      # seconds -> 3-min sampling
COLS = [f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)]


def seed_for(tag):
    """Deterministic, non-overlapping seed derived from the run name."""
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)


def run_one(job):
    tag, idv, onset, hours = job
    path = os.path.join(OUT, tag + ".csv.gz")
    seed = seed_for(tag)
    if os.path.exists(path):
        return tag, idv, onset, hours, seed, None, "cached"
    from tep import TEPSimulator
    from tep.simulator import ControlMode
    t0 = time.time()
    sim = TEPSimulator(random_seed=seed, control_mode=ControlMode.CLOSED_LOOP)
    sim.initialize()
    dist = {idv: (onset, 1)} if idv > 0 else None
    r = sim.simulate(duration_hours=hours, disturbances=dist, record_interval=DT_REC)
    X = np.hstack([r.measurements, r.manipulated_vars[:, :11]])[1:]   # drop t=0 row
    t = np.asarray(r.time)[1:]
    with gzip.open(path, "wt") as fh:
        fh.write("time_h," + ",".join(COLS) + "\n")
        for ti, row in zip(t, X):
            fh.write(f"{ti:.4f}," + ",".join(f"{v:.6g}" for v in row) + "\n")
    shut = r.shutdown_time if r.shutdown else None
    return tag, idv, onset, hours, seed, shut, f"{time.time()-t0:.0f}s, {len(t)} samples"


def jobs(test_reps, quick):
    J = []
    nh = 12.0 if quick else 48.0
    J += [(f"normal_train_r{r}", 0, 0.0, nh) for r in (1, 2, 3)]
    J += [(f"normal_valid_r{r}", 0, 0.0, nh) for r in (1, 2)]
    J += [(f"normal_test_r{r}", 0, 0.0, nh) for r in (1, 2, 3)]
    faults = range(1, 21)
    for f in faults:
        for r in range(1, test_reps + 1):
            J.append((f"idv{f:02d}_test_r{r}", f, 8.0 if not quick else 2.0, nh))
    for f in faults:
        J.append((f"idv{f:02d}_train_r1", f, 1.0, 25.0 if not quick else 6.0))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--test-reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="short runs for a smoke test")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    J = jobs(a.test_reps, a.quick)
    print(f"{len(J)} simulations -> {OUT}", flush=True)
    rows = []
    with Pool(a.workers) as p:
        for i, res in enumerate(p.imap_unordered(run_one, J), 1):
            rows.append(res)
            print(f"[{i}/{len(J)}] {res[0]}: {res[6]}  shutdown={res[5]}", flush=True)
    # manifest (re-read shutdown for cached runs is not needed: kept from first run)
    man = os.path.join(OUT, "manifest.csv")
    old = {}
    if os.path.exists(man):
        with open(man) as fh:
            for r in csv.DictReader(fh):
                old[r["run"]] = r
    for tag, idv, onset, hours, seed, shut, msg in rows:
        if msg == "cached" and tag in old:
            continue
        old[tag] = dict(run=tag, idv=idv, onset_h=onset, duration_h=hours, seed=seed,
                        shutdown_h="" if shut is None else f"{shut:.3f}")
    with open(man, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "idv", "onset_h", "duration_h", "seed", "shutdown_h"])
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])


if __name__ == "__main__":
    sys.exit(main())
