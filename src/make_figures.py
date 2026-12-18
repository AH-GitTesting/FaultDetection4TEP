#!/usr/bin/env python3
"""Figures for the report (results/<data>/ -> figures/)."""
import csv, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]          # categorical, fixed order
TXT, TXT2, GRID, RED = "#191919", "#666666", "#e6e6e6", "#ec4647"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
METHODS = ["PCA", "DPCA", "CVA", "AE", "FCVA"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 10, "savefig.dpi": 160})


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def heatmap(data, fname, title):
    rows = read(os.path.join(ROOT, "results", data, "per_fault.csv"))
    faults = sorted({int(r["idv"]) for r in rows})
    M = np.array([[float([r for r in rows if r["method"] == m and int(r["idv"]) == f
                          and r["stat"].endswith("combined")][0]["FDR"]) for f in faults] for m in METHODS])
    far = {r["method"]: float(r["FAR"]) for r in read(os.path.join(ROOT, "results", data, "far.csv"))
           if r["stat"].endswith("combined")}
    fig, ax = plt.subplots(figsize=(11, 2.9))
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 else TXT)
    ax.set_xticks(range(len(faults))); ax.set_xticklabels([str(f) for f in faults])
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([f"{m}  (FAR {far[m]*100:.1f}%)" for m in METHODS])
    ax.set_xlabel("Fault IDV"); ax.set_title(title)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def charts():
    S = os.path.join(ROOT, "results", "sim", "scores")
    show = [("normal_test_r1", "Fault-free test run"), ("idv01_test_r1", "IDV1 A/C feed ratio step"),
            ("idv05_test_r1", "IDV5 condenser CW inlet T step"), ("idv10_test_r1", "IDV10 C feed T random"),
            ("idv11_test_r1", "IDV11 reactor CW inlet T random"), ("idv13_test_r1", "IDV13 kinetics drift"),
            ("idv16_test_r1", "IDV16 unknown"), ("idv03_test_r1", "IDV3 D feed T step"),
            ("idv15_test_r1", "IDV15 condenser CW valve sticking")]
    fig, axs = plt.subplots(3, 3, figsize=(11, 7), sharex=True)
    for ax, (run, lab) in zip(axs.flat, show):
        p = os.path.join(S, f"FCVA_{run}.npz")
        if not os.path.exists(p):
            ax.set_visible(False); continue
        R = np.load(p)["R"]
        t = np.arange(1, len(R) + 1) * 0.05
        ax.semilogy(t, np.clip(R, 1e-2, None), color=C[0], lw=0.9)
        ax.axhline(1, color=RED, lw=1, ls="--")
        if not run.startswith("normal"):
            ax.axvline(8, color=TXT2, lw=1, ls=":")
        ax.set_title(lab, fontsize=9); ax.grid(color=GRID, lw=0.6); ax.set_ylim(1e-2, None)
    for ax in axs[-1]: ax.set_xlabel("Time (h)")
    for ax in axs[:, 0]: ax.set_ylabel("FCVA index R / limit")
    fig.suptitle("FCVA fused index on blind test runs (log scale). Dashed red: limit R = 1; dotted grey: fault onset at 8 h",
                 x=0.01, ha="left", fontsize=10, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(FIG, "fig2_fcva_charts.png")); plt.close(fig)


def delays():
    rows = read(os.path.join(ROOT, "results", "sim", "per_fault.csv"))
    faults = sorted({int(r["idv"]) for r in rows})
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for k, m in enumerate(["PCA", "CVA", "FCVA"]):
        d = [float([r for r in rows if r["method"] == m and int(r["idv"]) == f and r["stat"].endswith("combined")][0]["delay_min"] or "nan") for f in faults]
        x = np.arange(len(faults)) + (k - 1) * 0.22
        d = np.array(d)
        ax.scatter(x[np.isfinite(d)], np.maximum(d[np.isfinite(d)], 1.5), s=30, color=C[[0, 2, 1][k]], label=m, zorder=3,
                   edgecolor="white", linewidth=0.8)
        ax.scatter(x[~np.isfinite(d)], np.full((~np.isfinite(d)).sum(), 3000), marker="x", s=28, color=C[[0, 2, 1][k]])
    ax.set_yscale("log"); ax.set_xticks(range(len(faults))); ax.set_xticklabels(faults)
    ax.set_xlabel("Fault IDV"); ax.set_ylabel("Detection delay (min)")
    ax.set_title("Detection delay, mean of 3 test runs (6 consecutive alarms; x = never detected; 0 plotted at 1.5)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.18))
    ax.set_ylim(1, 6000)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_delays.png")); plt.close(fig)


def confusion():
    p = os.path.join(ROOT, "results", "sim", "confusion.csv")
    if not os.path.exists(p):
        return
    rows = read(p)
    M = np.zeros((21, 21))
    for r in rows:
        M[int(r["true_idv"]), int(r["pred_idv"])] += int(r["count"])
    present = [i for i in range(1, 21) if M[i].sum() > 0]
    cols = [0] + list(range(1, 21))
    N = M[present][:, cols]
    N = N / N.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(N, cmap=SEQ, vmin=0, vmax=1)
    for i in range(N.shape[0]):
        for j in range(N.shape[1]):
            if N[i, j] >= 0.05:
                ax.text(j, i, f"{N[i, j]*100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if N[i, j] > 0.6 else TXT)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["N"] + [str(c) for c in cols[1:]])
    ax.set_yticks(range(len(present))); ax.set_yticklabels(present)
    ax.set_xlabel("Predicted class (N = normal)"); ax.set_ylabel("True fault IDV")
    ax.set_title("Fault identification after detection: share of samples per predicted class (%)")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_confusion.png")); plt.close(fig)


if __name__ == "__main__":
    if os.path.exists(os.path.join(ROOT, "results", "sim", "per_fault.csv")):
        heatmap("sim", "fig1_fdr_sim.png",
                "Detection rate (%) on blind test runs, Python TEP simulator, combined index of each method")
        charts(); delays(); confusion()
    if os.path.exists(os.path.join(ROOT, "results", "benchmark", "per_fault.csv")):
        heatmap("benchmark", "fig5_fdr_benchmark.png",
                "Detection rate (%) on the original Braatz benchmark test sets d01_te-d21_te")
