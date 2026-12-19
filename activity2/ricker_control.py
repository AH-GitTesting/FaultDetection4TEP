"""
Ricker (1996) decentralized plantwide control of the Tennessee Eastman process,
re-implemented in Python for the jkitchin TEP simulator (package `tep`).

Source of the structure and tunings
-----------------------------------
N.L. Ricker, "Decentralized control of the Tennessee Eastman Challenge Process",
J. Process Control 6 (1996) 205-221, as coded by Ricker himself in the Simulink
model MultiLoop_mode1.mdl (TElib "Discrete PI" blocks, Mode_1_Init.m), which is
part of his temexd_mod archive. Every loop, gain, reset time, limit and the
feed-forward polynomials below are copied from that model; differences are
listed in DIFFERENCES at the bottom of this file.

Discrete PI ("TElib/Discrete PI"), velocity form with output clamping:
    e_k  = SP_k - y_k
    du_k = Kc * ( e_k + (Ts/Ti) e_k - e_{k-1} )
    u_k  = clip(u_{k-1} + du_k, Lo, Hi)        output held for one sample
Units: Ti and Ts in hours. Kc < 0 means direct action.

Loop list (numbering used in the report and the diagram)
--------------------------------------------------------
Production-rate index Fp (throughput manipulator, "TPM" on all feeds)
 1  A feed (stream 1)        XMV3  <- SP = r1*Fp,  meas XMEAS1
 2  D feed (stream 2)        XMV1  <- SP = r2*Fp,  meas XMEAS2
 3  E feed (stream 3)        XMV2  <- SP = r3*Fp,  meas XMEAS3
 4  A+C feed (stream 4)      XMV4  <- SP = r4*Fp,  meas XMEAS4
 5  Purge (stream 9)         XMV6  <- SP = r5*Fp,  meas XMEAS10
 6  Separator underflow      XMV7  <- SP = r6*Fp,  meas XMEAS14
 7  Stripper underflow       XMV8  <- SP = r7*Fp,  meas XMEAS17
 8  Production rate          Fp    <- SP production,  meas XMEAS17  (+ feedforward 100/22.89*SP)
 9  Stripper level           r7    <- meas XMEAS15
10  Separator level          r6    <- meas XMEAS12
11  Reactor level            separator-temperature SP  <- meas XMEAS8
12  Reactor pressure         r5    <- meas XMEAS7
13  %G in product            Eadj  <- meas XMEAS40   (r2, r3 by feedforward polynomials in %G SP)
14  yA  (A in reactor feed)  r1 (and r4) trim, every 0.1 h   <- meas 100*XMEAS23/(XMEAS23+XMEAS25)
15  yAC (A+C in reactor feed) r4 trim, every 0.1 h            <- meas XMEAS23+XMEAS25
16  Reactor temperature      XMV10 <- meas XMEAS9
17  Separator temperature    XMV11 <- SP from loop 11, meas XMEAS11
Constant: XMV5 compressor recycle valve, XMV9 stripper steam valve, XMV12 agitator.
Overrides on Fp (this implementation, see DIFFERENCES):
18  High reactor pressure    reduces Fp when XMEAS7 > 2950 kPa   (Ricker 1996, re-built)
Anti-windup on loop 14 while the A-feed valve is saturated (our addition).
"""
import numpy as np

H_PER_STEP = 1.0 / 3600.0          # simulator step: 1 s


class DiscretePI:
    """TElib 'Discrete PI' (velocity form, clamped, one-sample output delay)."""

    def __init__(self, Kc, Ti, Ts, x0, hi=np.inf, lo=-np.inf):
        self.Kc, self.Ti, self.Ts, self.hi, self.lo = Kc, Ti, Ts, hi, lo
        self.u = float(x0)          # state = output currently applied
        self.e_prev = None
        self.frozen = False         # conditional integration (used by the override)

    def update(self, sp, meas):
        e = sp - meas
        if self.e_prev is None:
            self.e_prev = e
        integ = 0.0 if self.frozen else (self.Ts / self.Ti) * e
        du = self.Kc * (e + integ - self.e_prev)
        self.e_prev = e
        out = self.u                                  # value held during this sample
        self.u = float(np.clip(self.u + du, self.lo, self.hi))
        return out


class OverridePI:
    """Constraint override: output <= 0, exactly 0 while the constraint is satisfied.
    e = margin to the limit (negative when violated); out = min(0, Kc*e + I),
    I integrates Kc*Ts/Ti*e and is clamped to <= 0 (unwinds when the limit is met)."""

    def __init__(self, Kc, Ti, Ts, lo=-40.0):
        self.Kc, self.Ti, self.Ts, self.lo, self.I = Kc, Ti, Ts, lo, 0.0

    def update(self, margin):
        self.I = min(0.0, max(self.lo, self.I + self.Kc * self.Ts / self.Ti * margin))
        return max(self.lo, min(0.0, self.Kc * margin + self.I))


class VelPI:
    """TElib 'Vel PI': returns only the increment du (used for yA / yAC trim)."""

    def __init__(self, Kc, Ti, Ts):
        self.Kc, self.Ti, self.Ts = Kc, Ti, Ts
        self.e_prev = None

    def update(self, sp, meas):
        e = sp - meas
        if self.e_prev is None:
            self.e_prev = e
        du = self.Kc * (e + (self.Ts / self.Ti) * e - self.e_prev)
        self.e_prev = e
        return du


# D&V base case (Mode 1): measured values at the simulator's initial steady state
BASE = dict(prod=22.949, strip_level=50.0, sep_level=50.0, reac_level=75.0,
            pressure=2705.0, pctG=53.724, yA=54.955, yAC=58.571, reac_T=120.4,
            recycle_valve=22.21, steam_valve=47.446, agitator=100.0)


class RickerController:
    """Ricker (1996) decentralized controller as a `tep` controller plugin.

    setpoints: dict of the operator setpoints (keys of BASE). They can be changed
    during a run with `set_setpoint` (production and %G pass through Ricker's rate
    limiters, as in his Simulink model).
    pressure_override: enable loop 18 (high-pressure override on Fp).
    analysers: if False, the yA / yAC loops (14, 15) are switched off (ratios r1, r4
    frozen), as in Ricker's Fig. 13 'loss of analysers' case.
    """

    TS = 2.0 / 3600.0               # base PI sample time: 2 s (Ricker: 0.0005 h = 1.8 s)
    TS_COMP = 0.1                   # analyser-based loops 14 and 15: 0.1 h, as Ricker
    P_OVERRIDE = 2950.0             # kPa, override threshold (Ricker Fig. 11)

    def __init__(self, setpoints=None, pressure_override=True,
                 antiwindup=True, analysers=True, xmeas0=None, xmv0=None):
        self.sp = dict(BASE)
        if setpoints:
            self.sp.update(setpoints)
        self.sp_lim = {"prod": self.sp["prod"], "pctG": self.sp["pctG"]}   # rate-limited copies
        self.pressure_override = pressure_override
        self.analysers, self.antiwindup = analysers, antiwindup
        self.n_sub = int(round(self.TS / H_PER_STEP))
        self.n_comp = int(round(self.TS_COMP / H_PER_STEP))
        self.k = 0
        self.t = 0.0
        x0 = np.asarray(xmeas0) if xmeas0 is not None else None
        u0 = np.asarray(xmv0) if xmv0 is not None else np.array(
            [63.053, 53.98, 24.644, 61.302, 22.21, 40.064, 38.10, 46.534, 47.446, 41.106, 18.114, 50.0])
        TS = self.TS
        # Fp starts at the value the production feedforward gives, ratios bumpless
        self.Fp = 100.0 / 22.89 * self.sp["prod"]
        base_flows = (x0[[0, 1, 2, 3, 9, 13, 16]] if x0 is not None else
                      np.array([0.251, 3664.0, 4509.0, 9.35, 0.337, 25.16, 22.95]))
        r = base_flows / self.Fp
        self.r1, self.r4 = r[0], r[3]
        # --- loops (Kc, Ti [h], limits) exactly as in MultiLoop_mode1.mdl
        self.L1 = DiscretePI(0.01,   0.001 / 60, TS, u0[2], 100, 0)     # A feed  -> XMV3
        self.L2 = DiscretePI(1.6e-6, 0.001 / 60, TS, u0[0], 100, 0)     # D feed  -> XMV1
        self.L3 = DiscretePI(1.8e-6, 0.001 / 60, TS, u0[1], 100, 0)     # E feed  -> XMV2
        self.L4 = DiscretePI(0.003,  0.001 / 60, TS, u0[3], 100, 0)     # A+C feed-> XMV4
        self.L5 = DiscretePI(0.01,   0.001 / 60, TS, u0[5], 100, 0)     # purge   -> XMV6
        self.L6 = DiscretePI(4e-4,   0.001 / 60, TS, u0[6], 100, 0)     # sep flow-> XMV7
        self.L7 = DiscretePI(4e-4,   0.001 / 60, TS, u0[7], 100, 0)     # strip flow -> XMV8
        self.L8 = DiscretePI(3.2,    120 / 60,   TS, 0.0, 30, -30)       # production -> Fp trim
        self.L9 = DiscretePI(-2e-4,  200 / 60,   TS, r[6], 100, 0)       # stripper level -> r7
        self.L10 = DiscretePI(-1e-3, 200 / 60,   TS, r[5], 100, 0)       # separator level -> r6
        self.L11 = DiscretePI(0.8,   60 / 60,    TS, 80.1, 120, 0)       # reactor level -> sep T SP
        self.L12 = DiscretePI(-1e-4, 20 / 60,    TS, r[4], 100, 0)       # reactor pressure -> r5
        self.L13 = DiscretePI(-0.4,  100 / 60,   TS, 0.0)                # %G -> Eadj
        self.L14 = VelPI(2e-4, 1.0, self.TS_COMP)                         # yA  -> r1, r4
        self.L15 = VelPI(3e-4, 2.0, self.TS_COMP)                         # yAC -> r4
        self.L16 = DiscretePI(-8,    7.5 / 60,   TS, u0[9], 100, 0)      # reactor T -> XMV10
        self.L17 = DiscretePI(-4,    15 / 60,    TS, u0[10], 100, 0)     # sep T -> XMV11
        # overrides on Fp (output <= 0, added to Fp)
        self.L18 = OverridePI(0.3, 0.5, TS)      # high pressure: 0.3 %Fp per kPa above 2950, Ti 0.5 h
        self.xmv = u0.copy()
        self.xmv[4], self.xmv[8], self.xmv[11] = (self.sp["recycle_valve"],
                                                  self.sp["steam_valve"], self.sp["agitator"])
        self.log = {}

    # ------------------------------------------------------------------ API
    def set_setpoint(self, name, value):
        self.sp[name] = value

    def reset(self):
        pass

    @staticmethod
    def feedforward(G):
        """Ricker's r2, r3 polynomials in the %G setpoint (MultiLoop_mode1, block 'Feedforward')."""
        P2 = 1.5192e-3 * G ** 2 + 5.9446e-1 * G + 2.7690e-1
        P3 = -1.1377e-3 * G ** 2 - 8.0893e-1 * G + 9.1060e+1
        return P2, P3

    def calculate(self, xmeas, xmv, step):
        self.k += 1
        self.t = step * H_PER_STEP
        if self.k % self.n_sub:
            return self.xmv
        y = xmeas
        dt = self.TS
        # rate limiters (Ricker): production 0.3*22.95/24 m3/h per h, %G 50/24 mol% per h
        for key, rate in (("prod", 0.3 * 22.95 / 24), ("pctG", 50 / 24)):
            d = np.clip(self.sp[key] - self.sp_lim[key], -rate * dt, rate * dt)
            self.sp_lim[key] += d
        prod_sp, G_sp = self.sp_lim["prod"], self.sp_lim["pctG"]

        # override first, so that loop 8 stops integrating while it acts
        ov = self.L18.update(self.P_OVERRIDE - y[6]) if self.pressure_override else 0.0
        self.L8.frozen = ov < 0.0
        # loop 8: Fp = 100/22.89*SP + PI(prod SP - XMEAS17) + override
        self.Fp = 100.0 / 22.89 * prod_sp + self.L8.update(prod_sp, y[16]) + ov
        Fp = self.Fp
        # loops 14/15: composition trims every 0.1 h on the analyser values
        if self.analysers and self.k % self.n_comp == 0:
            yA = 100.0 * y[22] / max(y[22] + y[24], 1e-6)
            yAC = y[22] + y[24]
            d14 = self.L14.update(self.sp["yA"], yA)
            d15 = self.L15.update(self.sp["yAC"], yAC)
            # anti-windup (our addition): no further yA trim while the A valve is saturated
            if self.antiwindup and self.xmv[2] >= 99.5 and d14 > 0:
                d14 = 0.0
            self.r1 = max(self.r1 + d14, 0.0)
            self.r4 = max(self.r4 + d15 - d14, 0.0)
        # loop 13 + feedforward
        Eadj = self.L13.update(G_sp, y[39])
        P2, P3 = self.feedforward(G_sp)
        r2 = P2 - 32.0 * Eadj / Fp
        r3 = P3 + 46.0 * Eadj / Fp
        # inventory loops -> ratios
        r7 = self.L9.update(self.sp["strip_level"], y[14])
        r6 = self.L10.update(self.sp["sep_level"], y[11])
        sepT_sp = self.L11.update(self.sp["reac_level"], y[7])
        r5 = self.L12.update(self.sp["pressure"], y[6])
        # flow loops (setpoint = ratio * Fp)
        u = self.xmv
        u[2] = self.L1.update(self.r1 * Fp, y[0])
        u[0] = self.L2.update(r2 * Fp, y[1])
        u[1] = self.L3.update(r3 * Fp, y[2])
        u[3] = self.L4.update(self.r4 * Fp, y[3])
        u[5] = self.L5.update(r5 * Fp, y[9])
        u[6] = self.L6.update(r6 * Fp, y[13])
        u[7] = self.L7.update(r7 * Fp, y[16])
        # temperature loops
        u[9] = self.L16.update(self.sp["reac_T"], y[8])
        u[10] = self.L17.update(sepT_sp, y[10])
        u[4], u[8], u[11] = self.sp["recycle_valve"], self.sp["steam_valve"], self.sp["agitator"]
        self.log = dict(Fp=Fp, override=ov, Eadj=Eadj, sepT_sp=sepT_sp, prod_sp=prod_sp, G_sp=G_sp,
                        r1=self.r1, r4=self.r4, r5=r5, r6=r6, r7=r7)
        return u


DIFFERENCES = """
Differences from Ricker's (1996) implementation
1. Simulator: jkitchin Python TEP (Downs & Vogel model, Python backend, fixed-step Euler,
   1 s) instead of the temexd_mod C S-function with ode45 (variable step).
2. PI sample time 2 s instead of 1.8 s (0.0005 h): the simulator steps in whole seconds.
3. Start from the Downs & Vogel base case (Mode 1 base, as in Ricker's paper), not from
   Ricker's optimised Mode 1 point used in his 2014 Simulink file (Mode1xInitial.mat).
   Setpoints therefore are the D&V base values (P 2705 kPa, level 75 %, T 120.4 C,
   %G 53.724, yA 54.96 %, yAC 58.57 %); the agitator is set to 100 % as Ricker does.
   Recycle valve (22.21 %) and stripper steam valve (47.45 %) are held at base values.
4. Initial ratios r1..r7 are computed from the simulator's initial flows so that the
   start is bumpless.
5. The high-pressure override (loop 18) is not in Ricker's published Mode 1 Simulink
   file; it is re-built here from the paper's description (Fp is cut when reactor pressure
   exceeds 2950 kPa; the production loop stops integrating while the override is active).
   Its form and tuning (Kc 0.3 %Fp/kPa, Ti 0.5 h) are ours.
6. Anti-windup on the yA trim (our addition): while the A-feed valve is saturated, the
   yA loop stops increasing r1 and decreasing r4, so the yAC loop can raise stream 4,
   which then becomes the only source of A.
7. The Mode 3 recycle-valve override and any other override of the paper are not used.
"""
