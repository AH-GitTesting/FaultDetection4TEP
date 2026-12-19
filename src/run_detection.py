#!/usr/bin/env python3
"""
Blind fault-detection study on the Tennessee Eastman Process.

Every detector is fitted on fault-free training data, its control limits are set
on separate fault-free validation data, and it is then applied to independent
test runs WITHOUT being told which fault (if any) is present. Fault labels are
used only afterwards, to score the alarms.

Datasets
  --data sim        runs simulated with the jkitchin Python TEP simulator
                    (src/generate_data.py -> data/sim/)
  --data benchmark  original Braatz benchmark files d00..d21 (external check)

Outputs (results/<data>/)
  per_fault.csv     FDR, delay per fault, method, statistic (mean over replicates)
  per_run.csv       the same for every individual test run
  far.csv           per-sample false-alarm rate and confirmed false-alarm events
  scores/*.npz      monitoring statistics of every test run (for figures)
"""
import argparse, csv, glob, gzip, os, sys, time, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tepfdd.monitors import (PCAMonitor, CVAMonitor, FusedCVAMonitor, AEMonitor, Limits)
from tepfdd.metrics import detection_rate, detection_delay, false_alarm_events

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA, NCONSEC = 0.01, 6


def load_csv(path):
    with gzip.open(path, "rt") as fh:
        next(fh)
        A = np.loadtxt(fh, delimiter=",")
    return A[:, 1:]


def load_sim():
    d = os.path.join(ROOT, "data", "sim")
    get = lambda pat: [load_csv(p) for p in sorted(glob.glob(os.path.join(d, pat)))]
    tests = []
    for p in sorted(glob.glob(os.path.join(d, "normal_test_r*.csv.gz"))):
        tests.append((0, os.path.basename(p)[:-7], load_csv(p), None))
    for p in sorted(glob.glob(os.path.join(d, "idv*_test_r*.csv.gz"))):
        name = os.path.basename(p)[:-7]
        tests.append((int(name[3:5]), name, load_csv(p), 160))       # onset 8 h = sample 160
    return get("normal_train_r*.csv.gz"), get("normal_valid_r*.csv.gz"), tests


def load_benchmark():
    d = os.path.join(ROOT, "data", "benchmark")
    if not os.path.isdir(d):
        d = os.path.join(ROOT, "..", "ext", "tennessee-eastman-profbraatz", "data")
    tr = np.loadtxt(os.path.join(d, "d00.dat")).T
    te0 = np.loadtxt(os.path.join(d, "d00_te.dat"))
    tests = [(0, "d00_te_second_half", te0[480:], None)]
    for f in range(1, 22):
        tests.append((f, f"d{f:02d}_te", np.loadtxt(os.path.join(d, f"d{f:02d}_te.dat")), 160))
    return [tr], [te0[:480]], tests


def methods():
    """Baselines + proposed FCVA. FCVA settings come from select_fcva.py (fault-blind
    cross-validation on fault-free runs only)."""
    import json
    cfg_p = os.path.join(ROOT, "results", "sim", "fcva_config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {"lam": 0.2, "channels": FusedCVAMonitor.ALL}
    M = [PCAMonitor(lags=1), PCAMonitor(lags=3), CVAMonitor(lags=3, order=30)]
    if sklearn_ok():
        M.append(AEMonitor(lags=2))
    M.append(FusedCVAMonitor(lags=3, order=30, lam=cfg["lam"], channels=cfg["channels"]))
    return M


def sklearn_ok():
    """The autoencoder needs scikit-learn. On some Windows PCs, Smart App Control or an
    Application Control policy blocks its compiled files; then the AE is skipped.
    Checked once only: a blocked import leaves scikit-learn half-loaded, and a second
    import attempt fails with a different error."""
    if not hasattr(sklearn_ok, "result"):
        try:
            import sklearn.neural_network  # noqa: F401
            sklearn_ok.result = True
        except Exception as e:
            print(f"NOTE: scikit-learn could not be loaded ({e.__class__.__name__}: {str(e)[:90]}).\n"
                  "      The autoencoder (AE) is skipped; PCA, DPCA, CVA and FCVA run as normal.\n"
                  "      Results go to results/<data>_noAE/ so the stored results are not overwritten.")
            sklearn_ok.result = False
    return sklearn_ok.result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["sim", "benchmark"], default="sim")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.data if sklearn_ok() else a.data + "_noAE")
    os.makedirs(os.path.join(out, "scores"), exist_ok=True)
    train, valid, tests = load_sim() if a.data == "sim" else load_benchmark()
    print(f"{a.data}: {len(train)} training runs ({sum(len(x) for x in train)} samples), "
          f"{len(valid)} validation runs, {len(tests)} test runs")

    per_run, far_rows, info = [], [], []
    for M in methods():
        t0 = time.time()
        M.fit(train)
        L = Limits(ALPHA).fit([M.scores(v) for v in valid])
        size = getattr(M, "a", getattr(M, "k", ""))
        info.append(f"{M.name}: lags={getattr(M, 'l', '')}, size={size}, fit {time.time()-t0:.1f}s")
        print(info[-1], flush=True)
        stats_names = None
        far_acc = {}
        Rstore = []
        for idv, name, X, onset in tests:
            S = M.scores(X)
            A, R = L.alarms(S)
            A[f"{M.name} combined"] = R > 1.0
            stats_names = list(A)
            np.savez_compressed(os.path.join(out, "scores", f"{M.name}_{name}.npz"),
                                R=R, **{k.replace(' ', '_'): v for k, v in S.items()},
                                **{"lim_" + k.replace(' ', '_'): L.L[k] for k in S})
            valid_idx = ~np.isnan(R)
            Rstore.append((idv, name, R, onset))
            for st, al in A.items():
                al = al & valid_idx
                normal_part = al[valid_idx] if onset is None else al[:onset][valid_idx[:onset]]
                acc = far_acc.setdefault(st, [0, 0, 0, 0])
                acc[0] += normal_part.sum(); acc[1] += len(normal_part)
                if onset is None:      # whole fault-free test run
                    acc[2] += false_alarm_events(al[valid_idx], NCONSEC); acc[3] += len(al) * 3 / 60
                    continue
                # confirmed false alarm before the onset (6 in a row, entirely pre-onset)
                acc[2] += false_alarm_events(al[:onset][valid_idx[:onset]], NCONSEC)
                acc[3] += onset * 3 / 60
                per_run.append(dict(method=M.name, stat=st, idv=idv, run=name,
                                    n_post=len(X) - onset,
                                    FDR=detection_rate(al, onset),
                                    FAR_pre=float(normal_part.mean()),
                                    delay_min=detection_delay(al, onset, NCONSEC)))
        # Russell et al. (2000)-style secondary analysis: threshold of the combined index moved to
        # the 99th percentile of ALL fault-free TEST samples, so every method has the same FAR (1 %).
        # This uses test data and is reported only as an equal-FAR comparison.
        pool = np.concatenate([R[~np.isnan(R)] if o is None else R[:o][~np.isnan(R[:o])] for _, _, R, o in Rstore])
        thr = np.quantile(pool, 1 - ALPHA)
        for idv, name, R, onset in Rstore:
            if onset is None:
                continue
            al = np.nan_to_num(R) > thr
            per_run.append(dict(method=M.name, stat=f"{M.name} combined (equal-FAR)", idv=idv, run=name,
                                n_post=len(R) - onset, FDR=detection_rate(al, onset),
                                FAR_pre=float(al[:onset].mean()), delay_min=detection_delay(al, onset, NCONSEC)))
        for st, (k, n, ev, hrs) in far_acc.items():
            far_rows.append(dict(method=M.name, stat=st, FAR=k / n, n_normal=n,
                                 confirmed_events=ev, hours=hrs,
                                 events_per_48h=ev / hrs * 48 if hrs else np.nan))

    # ---- write tables
    with open(os.path.join(out, "per_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_run[0])); w.writeheader(); w.writerows(per_run)
    with open(os.path.join(out, "far.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(far_rows[0])); w.writeheader(); w.writerows(far_rows)
    agg = {}
    for r in per_run:
        agg.setdefault((r["method"], r["stat"], r["idv"]), []).append(r)
    rows = []
    for (m, st, f), rr in agg.items():
        d = np.array([r["delay_min"] for r in rr])
        rows.append(dict(method=m, stat=st, idv=f, n_runs=len(rr),
                         FDR=np.mean([r["FDR"] for r in rr]),
                         FDR_min=np.min([r["FDR"] for r in rr]),
                         FDR_max=np.max([r["FDR"] for r in rr]),
                         delay_min=np.nanmean(d) if np.isfinite(d).any() else np.nan,
                         n_detected=int(np.isfinite(d).sum())))
    with open(os.path.join(out, "per_fault.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "models.txt"), "w") as fh:
        fh.write("\n".join(info) + "\n")

    # ---- console summary: combined index of every method
    print("\nFAR (per sample, fault-free test data):")
    for r in far_rows:
        if r["stat"].endswith("combined"):
            print(f"  {r['method']:5s} {r['FAR']:.4f}  confirmed false events {r['confirmed_events']} in {r['hours']:.0f} h")
    print("\nFDR of the combined index per fault:")
    ms = [m.name for m in methods()]
    print("IDV " + " ".join(f"{m:>12s}" for m in ms))
    for f in sorted({r["idv"] for r in rows}):
        cells = []
        for m in ms:
            r = [x for x in rows if x["method"] == m and x["idv"] == f and x["stat"] == f"{m} combined"][0]
            cells.append(f"{r['FDR']:.3f}/{r['delay_min']:5.0f}" if np.isfinite(r['delay_min']) else f"{r['FDR']:.3f}/  n.d.")
        print(f"{f:3d} " + " ".join(f"{c:>12s}" for c in cells))


if __name__ == "__main__":
    main()
