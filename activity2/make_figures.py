#!/usr/bin/env python3
"""Activity 2 figures and the comparison with Ricker (1996).
Reads activity2/results/runs/*.npz and metrics.csv; writes activity2/figures/*.png and
activity2/results/ricker_comparison.csv."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs")
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#7a4dc9", "#f2a600"]
TXT, MUT, GRID, RED = "#191919", "#666666", "#e6e6e6", "#dc3c3d"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 10, "savefig.dpi": 150,
                     "axes.edgecolor": MUT, "xtick.color": MUT, "ytick.color": MUT})


def load(name):
    p = os.path.join(RUNS, name + ".npz")
    return np.load(p) if os.path.exists(p) else None


def metrics():
    with open(os.path.join(HERE, "results", "metrics.csv")) as fh:
        return {r["scenario"]: r for r in csv.DictReader(fh)}


def setpoint_changes():
    cases = [("sp_prod", 16, 5, "Production rate (m3/h), setpoint -15 %"),
             ("sp_pressure", 6, 2, "Reactor pressure (kPa), setpoint -60 kPa"),
             ("sp_G", 39, 6, "G in product (mol%), setpoint -10 mol%"),
             ("sp_level", 7, 3, "Reactor level (%), setpoint 75 -> 60 %")]
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    for ax, (name, col, spcol, title) in zip(axs.flat, cases):
        R = load(name)
        if R is None:
            ax.set_visible(False); continue
        t, x, sp = R["t"], R["xmeas"], R["sp"]
        ax.plot(t, x[:, col], color=C[0], lw=0.9, label="measured")
        ax.plot(t, sp[:, spcol], color=TXT, lw=1.4, ls="--", label="setpoint (after rate limiter)")
        ax.set_title(title); ax.grid(color=GRID, lw=0.6)
    axs[0, 0].legend(frameon=False, fontsize=8)
    for ax in axs[-1]: ax.set_xlabel("Time (h)")
    fig.suptitle("Setpoint changes under Ricker's control structure (change at t = 2 h)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(FIG, "a2_setpoint_changes.png")); plt.close(fig)


def idv6():
    cases = [("idv06_no_override", "no override (Ricker Mode 1 file)", C[1]),
             ("idv06_pressure_override", "pressure override only", C[4]),
             ("idv06_antiwindup_only", "yA anti-windup only", C[3]),
             ("idv06", "pressure override + anti-windup (final)", C[0])]
    panels = [(6, "Reactor pressure (kPa)"), (16, "Production (m3/h)"), (14, "Stripper level (%)"), (None, "Fp (%)")]
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    for name, lab, col in cases:
        R = load(name)
        if R is None:
            continue
        sd = float(R["shutdown"])
        lab2 = lab + (f" - shutdown {sd:.1f} h" if not np.isnan(sd) else " - runs 48 h")
        for ax, (c, _) in zip(axs.flat, panels):
            y = R["log"][:, 0] if c is None else R["xmeas"][:, c]
            ax.plot(R["t"], y, color=col, lw=1.0, label=lab2)
    axs[0, 0].axhline(2950, color=RED, ls="--", lw=1); axs[0, 0].text(30, 2958, "override limit 2950", color=RED, fontsize=8)
    axs[0, 0].axhline(3000, color=TXT, ls=":", lw=1); axs[0, 0].text(30, 3005, "shutdown 3000", fontsize=8)
    for ax, (_, title) in zip(axs.flat, panels):
        ax.set_title(title); ax.grid(color=GRID, lw=0.6); ax.axvline(2, color=MUT, ls=":", lw=1)
    axs[0, 1].legend(frameon=False, fontsize=7.5, loc="lower left")
    for ax in axs[-1]: ax.set_xlabel("Time (h)")
    fig.suptitle("IDV(6) loss of A feed at t = 2 h: effect of the overrides", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(FIG, "a2_idv6_overrides.png")); plt.close(fig)


def disturbance_summary():
    M = metrics()
    fs = [f for f in range(1, 21) if f"idv{f:02d}" in M]
    g = lambda f, k: M[f"idv{f:02d}"][k]
    sd = [g(f, "shutdown_h") != "" for f in fs]
    prod = [float(g(f, "max_dev_prod_pct")) for f in fs]
    G = [float(g(f, "max_dev_G")) for f in fs]
    cost = [float(g(f, "cost_mean_post")) for f in fs]
    base_cost = float(M["base"]["cost_mean_post"])
    fig, axs = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    x = np.arange(len(fs))
    for ax, v, lim, title in [(axs[0], prod, 5, "Max production deviation (% of setpoint, 0.2 h average)"),
                              (axs[1], G, 5, "Max |%G - setpoint| (mol%)"),
                              (axs[2], cost, None, "Mean operating cost after the disturbance ($/h)")]:
        cols = [RED if s else C[0] for s in sd]
        ax.bar(x, v, 0.6, color=cols)
        for i, val in enumerate(v):
            ax.text(i, val, f"{val:.1f}" if val < 100 else f"{val:.0f}", ha="center", va="bottom", fontsize=7, color=TXT)
        if lim: ax.axhline(lim, color=TXT, ls="--", lw=1); ax.text(len(fs) - 0.6, lim, f" spec ±{lim}", va="bottom", fontsize=8)
        ax.set_title(title); ax.grid(axis="y", color=GRID, lw=0.6)
    axs[2].axhline(base_cost, color=TXT, ls="--", lw=1); axs[2].text(len(fs) - 0.6, base_cost, " base case", va="bottom", fontsize=8)
    axs[2].set_xticks(x); axs[2].set_xticklabels([f"IDV{f}" for f in fs])
    fig.suptitle("Disturbance rejection, 48 h runs, disturbance at 2 h (red = run ended in a safety shutdown)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(FIG, "a2_disturbances.png")); plt.close(fig)


def analysers():
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
    for name, lab, col in [("idv08_13", "analysers in service", C[0]), ("idv08_13_no_analysers", "yA, yAC loops off", C[1])]:
        R = load(name)
        if R is None:
            continue
        axs[0].plot(R["t"], R["xmeas"][:, 39], color=col, lw=0.8, label=lab)
        w = 50
        axs[1].plot(R["t"], np.convolve(R["cost"], np.ones(w) / w, "same"), color=col, lw=1.0, label=lab)
    axs[0].set_title("G in product (mol%)"); axs[1].set_title("Operating cost, 0.5 h average ($/h)")
    for ax in axs: ax.grid(color=GRID, lw=0.6); ax.set_xlabel("Time (h)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("IDV(8) + IDV(13) with and without the reactor-feed analysers (Ricker Fig. 13 case)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(FIG, "a2_analysers.png")); plt.close(fig)


def comparison():
    """Quantities Ricker (1996) reports, computed the same way from our runs."""
    M = metrics()

    def m(name, key):
        return float(M[name][key]) if name in M and M[name][key] != "" else np.nan

    def window(name, col, t0, t1, cost=False):
        R = load(name)
        if R is None:
            return np.nan
        sel = (R["t"] >= t0) & (R["t"] <= t1)
        return float(np.mean(R["cost"][sel] if cost else R["xmeas"][sel, col]))

    pc = lambda a, b: 100 * (a / b - 1)
    rows = [
        ("Base case", "Operating cost at the D&V base case", "$/h", "171", m("base", "cost_mean_post")),
        ("Fig. 6", "Production after -15 % setpoint ramp (mean last 10 h)", "m3/h", "19.51 (tracks ramp)", m("sp_prod", "mean_prod_last10h")),
        ("Fig. 7", "Change of B in purge after pressure setpoint change", "mol%", "about -2",
         m("sp_pressure", "mean_B_purge_last10h") - m("sp_pressure", "mean_B_purge_pre")),
        ("Fig. 7", "Change of operating cost after pressure setpoint change", "%", "about +5",
         pc(m("sp_pressure", "cost_last10h"), m("sp_pressure", "cost_pre"))),
        ("Fig. 8", "G in product after -10 mol% setpoint (mean last 10 h)", "mol%", "43.7 (reaches SP)", m("sp_G", "mean_G_last10h")),
        ("Fig. 9", "Max |G - setpoint| with IDV(8) and setpoint moves", "mol%", "< 5", m("idv08_spmoves", "max_dev_G")),
        ("Fig. 9", "Max production deviation with IDV(8) and setpoint moves", "%", "< 5", m("idv08_spmoves", "max_dev_prod_pct")),
        ("Fig. 11", "Production change after loss of A feed (last 10 h vs before)", "%", "about -15",
         pc(m("idv06", "mean_prod_last10h"), window("idv06", 16, 0, 2))),
        ("Fig. 11", "Max reactor pressure after loss of A feed", "kPa", "held at 2950", m("idv06", "max_pressure")),
        ("Fig. 13", "Mean operating cost, IDV(8)+IDV(13), analysers in service", "$/h", "188", m("idv08_13", "cost_mean_post")),
        ("Fig. 13", "Mean operating cost, IDV(8)+IDV(13), analysers lost", "$/h", "249", m("idv08_13_no_analysers", "cost_mean_post")),
        ("Fig. 13", "Cost increase when the analysers are lost", "%", "> 30",
         pc(m("idv08_13_no_analysers", "cost_mean_post"), m("idv08_13", "cost_mean_post"))),
    ]
    with open(os.path.join(HERE, "results", "ricker_comparison.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["Ricker figure", "Quantity", "Unit", "Ricker (1996)", "This work"])
        for r in rows:
            w.writerow(list(r[:4]) + [f"{r[4]:.2f}"])
    for r in rows:
        print(f"{r[0]:9s} {r[1]:62s} {r[3]:>20s} {r[4]:9.2f} {r[2]}")


if __name__ == "__main__":
    setpoint_changes(); idv6(); disturbance_summary(); analysers(); comparison()
