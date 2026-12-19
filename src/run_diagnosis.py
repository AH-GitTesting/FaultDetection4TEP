#!/usr/bin/env python3
"""
Optional extension: fault diagnosis on simulated data.

Step 1 (unsupervised, no fault labels): reconstruction-based contributions (RBC,
        Alcala & Qin 2009) of the combined PCA index, averaged over the first hour
        after the FCVA detector alarms. The variables with the largest contribution
        point to where the fault enters the plant.
Step 2 (supervised identification): a random-forest classifier trained on the
        fault *training* runs (idvXX_train_r1, 25 h, onset 1 h) and normal runs,
        using window features (20-sample mean and standard deviation of every
        autoscaled variable). It is applied to the independent *test* runs only
        from the moment FCVA raised its alarm, so the classifier never sees when
        or whether a fault occurred other than through the detector.
Outputs in results/sim/: rbc_top_variables.csv, identification_per_fault.csv,
        confusion.csv
"""
import csv, glob, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tepfdd.monitors import PCAMonitor, FusedCVAMonitor, Limits
from tepfdd.metrics import runs_of
from run_detection import load_csv, ROOT

warnings.filterwarnings("ignore")
SIM = os.path.join(ROOT, "data", "sim")
OUT = os.path.join(ROOT, "results", "sim")
NAMES = ([f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)])
W = 20


def files(pat):
    return sorted(glob.glob(os.path.join(SIM, pat)))


def window_features(Z, w=W):
    n = len(Z)
    c1 = np.cumsum(np.vstack([np.zeros(Z.shape[1]), Z]), 0)
    c2 = np.cumsum(np.vstack([np.zeros(Z.shape[1]), Z ** 2]), 0)
    F = np.full((n, 2 * Z.shape[1]), np.nan)
    m = (c1[w:] - c1[:-w]) / w
    v = np.maximum((c2[w:] - c2[:-w]) / w - m ** 2, 0)
    F[w - 1:] = np.hstack([m, np.sqrt(v)])
    return F


def main():
    try:
        from sklearn.ensemble import RandomForestClassifier
    except Exception as e:
        print(f"scikit-learn could not be loaded ({e.__class__.__name__}), so identification is skipped.\n"
              "On Windows this is usually Smart App Control or an Application Control policy.\n"
              "Run this step in the Colab notebook (MODE = 'load') instead.")
        return
    train = [load_csv(p) for p in files("normal_train_r*.csv.gz")]
    valid = [load_csv(p) for p in files("normal_valid_r*.csv.gz")]
    import json
    cfg = json.load(open(os.path.join(OUT, "fcva_config.json")))
    det = FusedCVAMonitor(lags=3, order=30, lam=cfg["lam"], channels=cfg["channels"]).fit(train)
    Ldet = Limits(0.01).fit([det.scores(v) for v in valid])
    pca = PCAMonitor(lags=1).fit(train)
    keep = pca.sc.keep
    names = [n for n, k in zip(NAMES, keep) if k]
    # combined-index matrix Phi for RBC (Alcala & Qin 2009)
    Lp = Limits(0.01).fit([pca.scores(v) for v in valid])
    P, lam = pca.P, pca.lam
    m = P.shape[0]
    Phi = (P / lam) @ P.T / Lp.L["PCA T2"] + (np.eye(m) - P @ P.T) / Lp.L["PCA Q"]

    def detect_idx(X, onset):
        _, R = Ldet.alarms(det.scores(X))
        r = np.flatnonzero(runs_of(R[onset:] > 1, 6))
        return onset + r[0] if len(r) else None

    # -------- Step 2 training set
    Xtr, ytr = [], []
    for x in train:
        Xtr.append(window_features(pca._z(x))); ytr += [0] * len(x)
    for p in files("idv*_train_r1.csv.gz"):
        f = int(os.path.basename(p)[3:5])
        x = load_csv(p)
        F = window_features(pca._z(x))
        F[:20 + W] = np.nan                       # keep only windows fully after the 1 h onset
        Xtr.append(F); ytr += [f] * len(x)
    Xtr, ytr = np.vstack(Xtr), np.array(ytr)
    ok = ~np.isnan(Xtr).any(1)
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=2,
                                 random_state=0).fit(Xtr[ok], ytr[ok])

    rbc_rows, id_rows, conf = [], [], {}
    for p in files("idv*_test_r*.csv.gz"):
        name = os.path.basename(p)[:-7]
        f = int(name[3:5])
        X = load_csv(p)
        d = detect_idx(X, 160)
        if d is None:
            id_rows.append(dict(run=name, idv=f, detected=0, acc_samples="", vote="", top3_rbc=""))
            continue
        Z = pca._z(X)
        seg = Z[d:d + 20]
        diag = np.diag(Phi)
        rbc = ((seg @ Phi) ** 2 / diag).mean(0)
        top = np.argsort(rbc)[::-1][:3]
        F = window_features(Z)[d:]
        F = F[~np.isnan(F).any(1)]
        pred = clf.predict(F)
        vote = np.bincount(pred[:40], minlength=21).argmax()      # first 2 h after alarm
        for yp in pred:
            conf[(f, int(yp))] = conf.get((f, int(yp)), 0) + 1
        id_rows.append(dict(run=name, idv=f, detected=1, acc_samples=float(np.mean(pred == f)),
                            vote=int(vote), top3_rbc=" ".join(names[i] for i in top)))
        rbc_rows.append(dict(run=name, idv=f, **{f"top{i+1}": names[j] for i, j in enumerate(top)},
                             **{f"rbc{i+1}": float(rbc[j]) for i, j in enumerate(top)}))
    for fn, rows in [("rbc_top_variables.csv", rbc_rows), ("identification_per_run.csv", id_rows)]:
        with open(os.path.join(OUT, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "confusion.csv"), "w") as fh:
        fh.write("true_idv,pred_idv,count\n")
        for (a, b), c in sorted(conf.items()):
            fh.write(f"{a},{b},{c}\n")
    print("run         det  acc   vote  top-3 RBC variables")
    for r in id_rows:
        print(f"{r['run']:14s} {r['detected']}  {r['acc_samples'] if r['acc_samples']=='' else round(r['acc_samples'],2):5}  {r['vote']:>3}  {r['top3_rbc']}")


if __name__ == "__main__":
    main()
