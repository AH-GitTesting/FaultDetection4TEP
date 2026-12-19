#!/usr/bin/env python3
"""
Activity 2: simulate Ricker's (1996) decentralized control structure on the
jkitchin Python TEP simulator for normal operation, setpoint changes and
disturbances, and compute control-performance metrics.

Each scenario starts at the Downs & Vogel base case, runs 48 h (72 h where noted),
and applies its change at t = 2 h. Results are stored every 0.01 h (36 s), as in
Ricker's Simulink model (Ts_save = 0.01 h).

Outputs (activity2/results/)
  runs/<scenario>.npz   time series: t, xmeas (41), xmv (12), Fp, override, setpoints, cost
  metrics.csv           one row per scenario (see METRICS in compute_metrics)
Usage: python activity2/run_scenarios.py [--workers 2] [--only base,sp_prod]
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ricker_control import RickerController, BASE

OUT = os.path.join(HERE, "results")
T_CHANGE = 2.0
REC = 36                                   # steps between records (0.01 h)
SEED = 20260101                            # same noise sequence in every scenario

IDV_NAMES = {1: "A/C feed ratio, B comp. constant (step)", 2: "B composition, A/C ratio constant (step)",
             3: "D feed temperature (step)", 4: "Reactor cooling water inlet T (step)",
             5: "Condenser cooling water inlet T (step)", 6: "A feed loss (step)",
             7: "C header pressure loss (step)", 8: "A, B, C feed composition (random)",
             9: "D feed temperature (random)", 10: "C feed temperature (random)",
             11: "Reactor cooling water inlet T (random)", 12: "Condenser cooling water inlet T (random)",
             13: "Reaction kinetics (slow drift)", 14: "Reactor cooling water valve (sticking)",
             15: "Condenser cooling water valve (sticking)", 16: "Unknown", 17: "Unknown",
             18: "Unknown", 19: "Unknown", 20: "Unknown"}


def scenarios():
    S = {"base": dict(desc="Normal operation (base case, no disturbance)")}
    # Downs & Vogel (1993) setpoint changes
    S["sp_prod"] = dict(desc="Production rate -15 % (22.95 -> 19.51 m3/h)",
                        sp=[(T_CHANGE, "prod", 0.85 * BASE["prod"])])
    S["sp_pressure"] = dict(desc="Reactor pressure -60 kPa (2705 -> 2645 kPa)",
                            sp=[(T_CHANGE, "pressure", BASE["pressure"] - 60)])
    S["sp_G"] = dict(desc="Product %G -10 mol% (53.72 -> 43.72), product mix change",
                     sp=[(T_CHANGE, "pctG", BASE["pctG"] - 10)])
    S["sp_level"] = dict(desc="Reactor level -15 % (75 -> 60 %)",
                         sp=[(T_CHANGE, "reac_level", BASE["reac_level"] - 15)])
    S["sp_prod_up"] = dict(desc="Production rate +5 % (22.95 -> 24.10 m3/h)",
                           sp=[(T_CHANGE, "prod", 1.05 * BASE["prod"])])
    for f in range(1, 21):
        S[f"idv{f:02d}"] = dict(desc=f"IDV({f}) {IDV_NAMES[f]}", idv=[(T_CHANGE, f)])
    # override and analyser cases (Ricker Figs 11 and 13)
    S["idv06_no_override"] = dict(desc="IDV(6) A feed loss, no override, no anti-windup (Ricker's Mode 1 Simulink structure)",
                                  idv=[(T_CHANGE, 6)], override=False, antiwindup=False)
    S["idv06_pressure_override"] = dict(desc="IDV(6) A feed loss, high-pressure override only",
                                        idv=[(T_CHANGE, 6)], antiwindup=False)
    S["idv06_antiwindup_only"] = dict(desc="IDV(6) A feed loss, yA anti-windup only (no override)",
                                      idv=[(T_CHANGE, 6)], override=False)
    S["idv08_13"] = dict(desc="IDV(8) + IDV(13), analysers in service", idv=[(T_CHANGE, 8), (T_CHANGE, 13)])
    S["idv08_13_no_analysers"] = dict(desc="IDV(8) + IDV(13), yA/yAC loops off (analysers lost)",
                                      idv=[(T_CHANGE, 8), (T_CHANGE, 13)], analysers=False)
    S["idv08_spmoves"] = dict(desc="IDV(8) with production -15 % then %G -10 mol%",
                              idv=[(T_CHANGE, 8)],
                              sp=[(T_CHANGE, "prod", 0.85 * BASE["prod"]), (24.0, "pctG", BASE["pctG"] - 10)])
    for v in S.values():
        v.setdefault("hours", 48.0)
    return S


def cost_rate(x, u):
    """Operating cost $/h, as in Ricker's 'HourlyCost' block (D&V base gives $170.7/h)."""
    purge = 0.44791 * x[:, 9] * (x[:, [28, 30, 31, 32, 33, 34, 35]] @ np.array([2.209, 6.177, 22.06, 14.56, 17.89, 30.44, 22.94]))
    prod = 4.541 * u[:, 7] * (x[:, [36, 37, 38]] @ np.array([0.2206, 0.1456, 0.1789]))
    return 0.0318 * x[:, 18] + 0.0536 * x[:, 19] + purge + prod


def run(name):
    from tep import TEPSimulator
    from tep.simulator import ControlMode
    S = scenarios()[name]
    path = os.path.join(OUT, "runs", name + ".npz")
    if os.path.exists(path):
        return name, "cached"
    t0 = time.time()
    sim = TEPSimulator(random_seed=SEED, control_mode=ControlMode.CLOSED_LOOP)
    sim.initialize()
    c = RickerController(xmeas0=sim.process.get_xmeas(), xmv0=sim.process.get_xmv(),
                         pressure_override=S.get("override", True), antiwindup=S.get("antiwindup", True),
                         analysers=S.get("analysers", True))
    sim.controller = c
    events = sorted([(t, "sp", k, v) for t, k, v in S.get("sp", [])] +
                    [(t, "idv", f, 1) for t, f in S.get("idv", [])])
    n = int(S["hours"] * 3600)
    T, X, U, LOG, SP = [], [], [], [], []
    shutdown = None
    for k in range(n):
        th = k / 3600.0
        while events and events[0][0] <= th:
            _, kind, key, val = events.pop(0)
            if kind == "sp":
                c.set_setpoint(key, val)
            else:
                sim.set_disturbance(key, val)
        if not sim.step():
            shutdown = (k + 1) / 3600.0
            break
        if (k + 1) % REC == 0:
            T.append((k + 1) / 3600.0)
            X.append(sim.process.get_xmeas().copy())
            U.append(sim.process.get_xmv().copy())
            LOG.append([c.log.get(key, np.nan) for key in ("Fp", "override", "Eadj", "sepT_sp", "r5")])
            SP.append([c.sp[key] for key in ("prod", "pctG", "pressure", "reac_level", "reac_T")] +
                      [c.sp_lim["prod"], c.sp_lim["pctG"]])
    X, U = np.array(X), np.array(U)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, t=np.array(T), xmeas=X, xmv=U, log=np.array(LOG), sp=np.array(SP),
                        cost=cost_rate(X, U), shutdown=np.nan if shutdown is None else shutdown,
                        desc=S["desc"])
    return name, f"{time.time()-t0:.0f} s" + (f", SHUTDOWN at {shutdown:.2f} h" if shutdown else "")


# ------------------------------------------------------------------------- metrics
def compute_metrics(name):
    R = np.load(os.path.join(OUT, "runs", name + ".npz"))
    t, x, cost, sp = R["t"], R["xmeas"], R["cost"], R["sp"]
    pre = t <= T_CHANGE
    post = t > T_CHANGE
    last = t >= t[-1] - 10.0
    prod, G, P, Lr, Tr = x[:, 16], x[:, 39], x[:, 6], x[:, 7], x[:, 8]
    prod_sp_lim, G_sp_lim = sp[:, 5], sp[:, 6]
    # production averaged over 0.2 h windows (D&V judge production on averages)
    w = 20
    prod_avg = np.convolve(prod, np.ones(w) / w, mode="same")
    shut = float(R["shutdown"])
    dt = 0.01
    m = dict(scenario=name, description=str(R["desc"]),
             shutdown_h="" if np.isnan(shut) else round(shut, 2),
             hours=round(t[-1], 2),
             IAE_prod=round(np.sum(np.abs(prod - prod_sp_lim)[post]) * dt, 2),
             max_dev_prod_pct=round(100 * np.max(np.abs(prod_avg - prod_sp_lim)[post][w:-w] / prod_sp_lim[post][w:-w]), 2),
             mean_prod_last10h=round(np.mean(prod[last]), 3),
             IAE_G=round(np.sum(np.abs(G - G_sp_lim)[post]) * dt, 2),
             max_dev_G=round(np.max(np.abs(G - G_sp_lim)[post]), 2),
             mean_G_last10h=round(np.mean(G[last]), 3),
             max_pressure=round(np.max(P), 1),
             mean_pressure_last10h=round(np.mean(P[last]), 1),
             max_dev_level=round(np.max(np.abs(Lr - sp[:, 3])[post]), 2),
             max_dev_reacT=round(np.max(np.abs(Tr - sp[:, 4])[post]), 2),
             mean_B_purge_pre=round(np.mean(x[pre, 29]), 2),
             mean_B_purge_last10h=round(np.mean(x[last, 29]), 2),
             cost_pre=round(np.mean(cost[pre]), 1),
             cost_mean_post=round(np.mean(cost[post]), 1),
             cost_last10h=round(np.mean(cost[last]), 1),
             override_active_h=round(np.sum(R["log"][post, 1] < -1e-6) * dt, 2),
             min_Fp=round(np.nanmin(R["log"][:, 0]), 1))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = list(scenarios())
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    print(f"{len(names)} scenarios", flush=True)
    with Pool(a.workers) as p:
        for i, (n, msg) in enumerate(p.imap_unordered(run, names), 1):
            print(f"[{i}/{len(names)}] {n}: {msg}", flush=True)
    rows = [compute_metrics(n) for n in scenarios() if os.path.exists(os.path.join(OUT, "runs", n + ".npz"))]
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"metrics for {len(rows)} scenarios -> {os.path.join(OUT, 'metrics.csv')}")


if __name__ == "__main__":
    main()
