"""Builds notebooks/TEP_fault_detection_colab.ipynb from the repository sources,
so the notebook always runs the same detector code as src/."""
import os, re
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = lambda p: open(os.path.join(ROOT, p)).read()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def strip_doc(s):
    """Drop the module docstring (the notebook text explains it)."""
    return re.sub(r'^"""[\s\S]*?"""\n', "", s, count=1).strip()


cells = [
md("""# Tennessee Eastman Process: blind fault detection (Colab)

This notebook runs the whole study in Google Colab:

1. install the [jkitchin Python TEP simulator](https://github.com/jkitchin/tennessee-eastman-profbraatz),
2. simulate fault-free runs and runs for every fault IDV(1)–IDV(20),
3. fit five detectors on **fault-free data only**: PCA, dynamic PCA, CVA, an autoencoder and the proposed **FCVA** (fused CVA),
4. test them blind on independent runs and score detection rate, false-alarm rate and detection delay,
5. plot the results and, optionally, run the fault-identification extension.

**Run time.** The Python simulator needs about 75 s per 48 h run on one core.
`MODE = "quick"` (default) runs 24 simulations in about 15 min. `MODE = "full"` runs the 88 simulations of the report in about 55 min.
`MODE = "load"` skips simulation and downloads the stored datasets from the project's GitHub repository.

Use *Runtime → Run all*."""),
md("## 1. Install the simulator"),
code("""!pip install -q git+https://github.com/jkitchin/tennessee-eastman-profbraatz
import tep, numpy, sklearn
print("tep", tep.__version__, "| numpy", numpy.__version__, "| scikit-learn", sklearn.__version__)"""),
md("""## 2. Settings

* `quick`: 2 training, 1 validation, 1 test normal run; 1 test run per fault (24 runs in total). Short, but already shows the method ranking. Skips the identification extension.
* `full`: the report's design: 3 training, 2 validation, 3 test normal runs; 3 test runs per fault; 1 training run per fault for identification.
* `load`: downloads `data/sim/` from `REPO_URL` (the full 88-run dataset) instead of simulating.

Each run's random seed is a hash of its name, so a run always gives the same data."""),
code("""MODE = "quick"          # "quick" | "full" | "load"
REPO_URL = "https://github.com/<your-account>/tep-fdd"   # only used when MODE = "load"
RUN_IDENTIFICATION = True   # optional diagnosis extension (needs the fault training runs)
DATA_DIR = "data/sim"

FAULTS = list(range(1, 21))
if MODE == "quick":
    N_TRAIN, N_VALID, N_TEST, TEST_REPS, FAULT_TRAIN = 2, 1, 1, 1, False   # identification needs "full" or "load"
else:
    N_TRAIN, N_VALID, N_TEST, TEST_REPS, FAULT_TRAIN = 3, 2, 3, 3, RUN_IDENTIFICATION
ONSET_TEST_H, DURATION_H = 8.0, 48.0      # Russell et al. (2000): 960 samples, fault at sample 160
ONSET_TRAIN_H, DURATION_TRAIN_H = 1.0, 25.0
import os; os.makedirs(DATA_DIR, exist_ok=True)"""),
md("""## 3. Simulation code

`simulate_run` runs one closed-loop simulation with the decentralised PI controllers of the `tep` package and records the 52 monitored variables, XMEAS(1–41) and XMV(1–11), every 3 min.
A fault is switched on at `onset` hours and stays on. Runs that hit a plant safety limit stop early; the shutdown time is kept in `manifest.csv`.

Runs are spread over the CPU cores with `multiprocessing`, and finished runs are cached on disk, so a re-run skips them."""),
code('''import gzip, hashlib, time, csv
import numpy as np
from multiprocessing import Pool

DT_REC = 180                                   # recording interval, s -> 3-min samples
COLS = [f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)]

def seed_for(tag):
    """Deterministic, non-overlapping seed from the run name."""
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)

def simulate_run(job):
    """job = (run name, fault IDV (0 = none), onset [h], duration [h]). Writes DATA_DIR/<name>.csv.gz."""
    tag, idv, onset, hours = job
    path = os.path.join(DATA_DIR, tag + ".csv.gz")
    if os.path.exists(path):
        return tag, idv, onset, hours, seed_for(tag), None, "cached"
    from tep import TEPSimulator
    from tep.simulator import ControlMode
    t0 = time.time()
    sim = TEPSimulator(random_seed=seed_for(tag), control_mode=ControlMode.CLOSED_LOOP)
    sim.initialize()
    dist = {idv: (onset, 1)} if idv > 0 else None
    r = sim.simulate(duration_hours=hours, disturbances=dist, record_interval=DT_REC)
    X = np.hstack([r.measurements, r.manipulated_vars[:, :11]])[1:]   # drop the t = 0 row
    t = np.asarray(r.time)[1:]
    with gzip.open(path, "wt") as fh:
        fh.write("time_h," + ",".join(COLS) + "\\n")
        for ti, row in zip(t, X):
            fh.write(f"{ti:.4f}," + ",".join(f"{v:.6g}" for v in row) + "\\n")
    shut = r.shutdown_time if r.shutdown else None
    return tag, idv, onset, hours, seed_for(tag), shut, f"{time.time()-t0:.0f} s, {len(t)} samples"

def job_list():
    J  = [(f"normal_train_r{r}", 0, 0.0, DURATION_H) for r in range(1, N_TRAIN + 1)]
    J += [(f"normal_valid_r{r}", 0, 0.0, DURATION_H) for r in range(1, N_VALID + 1)]
    J += [(f"normal_test_r{r}",  0, 0.0, DURATION_H) for r in range(1, N_TEST + 1)]
    J += [(f"idv{f:02d}_test_r{r}", f, ONSET_TEST_H, DURATION_H) for f in FAULTS for r in range(1, TEST_REPS + 1)]
    if FAULT_TRAIN:
        J += [(f"idv{f:02d}_train_r1", f, ONSET_TRAIN_H, DURATION_TRAIN_H) for f in FAULTS]
    return J'''),
md("Quick check: one 2-hour run with fault IDV(1) at 1 h."),
code('''from tep import TEPSimulator
s = TEPSimulator(random_seed=1); s.initialize()
r = s.simulate(duration_hours=2.0, disturbances={1: (1.0, 1)}, record_interval=DT_REC)
print(r.measurements.shape, "measurements,", r.manipulated_vars.shape, "manipulated variables, shutdown:", r.shutdown)'''),
md("## 4. Generate (or download) the datasets"),
code('''if MODE == "load":
    !rm -rf repo && git clone -q --depth 1 {REPO_URL} repo && mkdir -p data && rm -rf {DATA_DIR} && cp -r repo/data/sim {DATA_DIR}
    print(len(os.listdir(DATA_DIR)), "files loaded")
else:
    jobs = job_list()
    print(f"{len(jobs)} simulations on {os.cpu_count()} cores ...", flush=True)
    rows = []
    with Pool(os.cpu_count()) as p:
        for i, res in enumerate(p.imap_unordered(simulate_run, jobs), 1):
            rows.append(res)
            print(f"[{i}/{len(jobs)}] {res[0]}: {res[6]}  shutdown={res[5]}", flush=True)
    with open(os.path.join(DATA_DIR, "manifest.csv"), "a", newline="") as fh:
        w = csv.writer(fh)
        for tag, idv, onset, hours, seed, shut, msg in rows:
            if msg != "cached":
                w.writerow([tag, idv, onset, hours, seed, "" if shut is None else f"{shut:.3f}"])'''),
md("""To keep the data, download it (`!zip -qr tep_data.zip data/sim` then the Files panel) or mount Google Drive and copy it there:
```python
from google.colab import drive; drive.mount('/content/drive')
!cp -r data/sim /content/drive/MyDrive/tep_data_sim
```"""),
md("""## 5. Detectors

All models are one-class: fitted on fault-free data, never shown a fault label.
Limits are the 99th percentiles of each statistic on separate fault-free validation runs; each method's statistics are then fused as R = max_c S_c/L_c with one more 99th-percentile threshold, so every method has a single alarm signal.

**FCVA** (proposed) = CVA statistics Ts², Tr², Q plus MEWMA memory channels on the canonical state and residual variates (λ = 0.2, chosen by cross-validation on fault-free runs only)."""),
code(strip_doc(src("src/tepfdd/monitors.py"))),
code(strip_doc(src("src/tepfdd/metrics.py"))),
md("## 6. Load data and run the blind test"),
code('''import glob, warnings
import pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)
ALPHA, NCONSEC, ONSET_IDX = 0.01, 6, 160

def load_csv(path):
    return pd.read_csv(path).values[:, 1:]

files = lambda pat: sorted(glob.glob(os.path.join(DATA_DIR, pat)))
train = [load_csv(p) for p in files("normal_train_r*.csv.gz")]
valid = [load_csv(p) for p in files("normal_valid_r*.csv.gz")]
tests = [(0, os.path.basename(p)[:-7], load_csv(p), None) for p in files("normal_test_r*.csv.gz")]
tests += [(int(os.path.basename(p)[3:5]), os.path.basename(p)[:-7], load_csv(p), ONSET_IDX)
          for p in files("idv*_test_r*.csv.gz")]
print(f"{len(train)} training, {len(valid)} validation, {len(tests)} test runs")

FCVA_CHANNELS = ("Ts2", "Tr2", "Q", "MEWMA state", "MEWMA resid")
methods = [PCAMonitor(lags=1), PCAMonitor(lags=3), CVAMonitor(lags=3, order=30),
           AEMonitor(lags=2), FusedCVAMonitor(lags=3, order=30, lam=0.2, channels=FCVA_CHANNELS)]

per_run, far_rows, R_all = [], [], {}
for M in methods:
    t0 = time.time()
    M.fit(train)
    L = Limits(ALPHA).fit([M.scores(v) for v in valid])
    nfa, nn, events, hours = 0, 0, 0, 0.0
    for idv, name, X, onset in tests:
        _, R = L.alarms(M.scores(X))
        R_all[(M.name, name)] = R
        ok = ~np.isnan(R); al = (R > 1) & ok
        normal = al[ok] if onset is None else al[:onset][ok[:onset]]
        nfa += normal.sum(); nn += len(normal)
        events += false_alarm_events(normal, NCONSEC); hours += len(normal) * 0.05
        if onset is not None:
            per_run.append(dict(method=M.name, idv=idv, run=name, FDR=detection_rate(al, onset),
                                delay_min=detection_delay(al, onset, NCONSEC)))
    far_rows.append(dict(method=M.name, FAR=nfa / nn, confirmed_false_alarms=events, normal_hours=round(hours)))
    print(f"{M.name:5s} fitted and tested in {time.time()-t0:.0f} s")

runs = pd.DataFrame(per_run)
far = pd.DataFrame(far_rows).set_index("method")
far'''),
md("### Detection rate (%) and detection delay (min) per fault"),
code('''order = ["PCA", "DPCA", "CVA", "AE", "FCVA"]
g = runs.groupby(["idv", "method"])
fdr = g.FDR.mean().unstack()[order] * 100
delay = g.delay_min.mean().unstack()[order]                       # NaN = never detected
detected = g.delay_min.count().unstack()[order]                   # runs with a confirmed alarm
missed = [f for f in fdr.index if detected.loc[f].max() == 0]
print("Faults not detected by any method:", missed)
summary = pd.DataFrame({"mean FDR %, detectable faults": fdr.drop(index=missed).mean(),
                        "median delay min": delay.drop(index=missed).median(),
                        "FAR %": far.FAR * 100, "confirmed false alarms": far.confirmed_false_alarms})
display(summary.round(1))
display(pd.concat({"FDR %": fdr.round(1), "delay min": delay.round(0)}, axis=1))'''),
md("## 7. Figures"),
code('''import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 3.2))
im = ax.imshow(fdr.T.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i, m in enumerate(order):
    for j, f in enumerate(fdr.index):
        v = fdr.loc[f, m]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
ax.set_xticks(range(len(fdr.index)), fdr.index); ax.set_yticks(range(len(order)), [f"{m} (FAR {far.FAR[m]*100:.1f}%)" for m in order])
ax.set_xlabel("Fault IDV"); ax.set_title("Detection rate (%) on blind test runs", loc="left")
plt.tight_layout(); plt.show()

show = ["normal_test_r1", "idv01_test_r1", "idv05_test_r1", "idv10_test_r1", "idv16_test_r1", "idv03_test_r1"]
fig, axs = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
for a, run in zip(axs.flat, show):
    R = R_all[("FCVA", run)]; t = np.arange(1, len(R) + 1) * 0.05
    a.semilogy(t, np.clip(R, 1e-2, None), lw=0.8); a.axhline(1, color="r", ls="--", lw=1)
    if run.startswith("idv"): a.axvline(ONSET_TEST_H, color="gray", ls=":")
    a.set_title(run, fontsize=9, loc="left")
for a in axs[-1]: a.set_xlabel("Time (h)")
fig.suptitle("FCVA fused index (alarm above the dashed line; dotted = fault onset)", x=0.01, ha="left")
plt.tight_layout(); plt.show()'''),
md("""## 8. Optional: fault identification after detection

A random forest is trained on the fault *training* runs (fault at 1 h) and the normal runs, using 20-sample window means and standard deviations.
On each test run it is applied only from the FCVA alarm onward, so it never learns the onset time from the labels. A majority vote over the first 2 h after the alarm names the fault."""),
code('''if RUN_IDENTIFICATION and files("idv*_train_r1.csv.gz"):
    from sklearn.ensemble import RandomForestClassifier
    W = 20
    pca = PCAMonitor(lags=1).fit(train)
    def window_features(Z, w=W):
        c1 = np.cumsum(np.vstack([np.zeros(Z.shape[1]), Z]), 0); c2 = np.cumsum(np.vstack([np.zeros(Z.shape[1]), Z**2]), 0)
        F = np.full((len(Z), 2 * Z.shape[1]), np.nan); m = (c1[w:] - c1[:-w]) / w
        F[w - 1:] = np.hstack([m, np.sqrt(np.maximum((c2[w:] - c2[:-w]) / w - m**2, 0))]); return F
    Xtr, ytr = [], []
    for x in train:
        Xtr.append(window_features(pca._z(x))); ytr += [0] * len(x)
    for p in files("idv*_train_r1.csv.gz"):
        F = window_features(pca._z(load_csv(p))); F[:20 + W] = np.nan       # windows fully after the 1 h onset
        Xtr.append(F); ytr += [int(os.path.basename(p)[3:5])] * len(F)
    Xtr, ytr = np.vstack(Xtr), np.array(ytr); ok = ~np.isnan(Xtr).any(1)
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(Xtr[ok], ytr[ok])
    out = []
    for idv, name, X, onset in tests:
        if onset is None: continue
        r = np.flatnonzero(runs_of(R_all[("FCVA", name)][onset:] > 1, NCONSEC))
        if not len(r): out.append(dict(run=name, idv=idv, detected=False)); continue
        F = window_features(pca._z(X))[onset + r[0]:]; pred = clf.predict(F[~np.isnan(F).any(1)])
        out.append(dict(run=name, idv=idv, detected=True, sample_accuracy=np.mean(pred == idv),
                        vote=int(np.bincount(pred[:40], minlength=21).argmax())))
    ident = pd.DataFrame(out); d = ident[ident.detected]
    print(f"correct vote in {(d.vote == d.idv).sum()} of {len(d)} detected runs; mean sample accuracy {d.sample_accuracy.mean():.2f}")
    display(ident)
else:
    print('Skipped: needs the fault training runs (MODE = "full" or "load", RUN_IDENTIFICATION = True).')'''),
md("""## References

* Downs & Vogel (1993), *Comput. Chem. Eng.* 17, 245–255 — the TEP problem.
* Russell, Chiang & Braatz (2000), *Chemom. Intell. Lab. Syst.* 51, 81–93 — CVA and DPCA fault detection on the TEP; protocol used here.
* Ku, Storer & Georgakis (1995) — dynamic PCA. Larimore (1990) — CVA. Lowry et al. (1992) — MEWMA.
* Simulator: https://github.com/jkitchin/tennessee-eastman-profbraatz"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "colab": {"name": "TEP_fault_detection_colab.ipynb", "provenance": []}})
out = os.path.join(ROOT, "notebooks", "TEP_fault_detection_colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
