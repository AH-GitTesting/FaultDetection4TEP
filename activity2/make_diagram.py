#!/usr/bin/env python3
"""Draw Ricker's (1996) plantwide decentralized control structure on a TE flowsheet.
Output: activity2/figures/ricker_structure.png (and .svg)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
PROC, SIG, TXT, MUT = "#3a3a3a", "#257de0", "#191919", "#666666"
FLOW_C, INV_C, QUAL_C, OV_C, TPM_C = "#257de0", "#00b894", "#f47230", "#dc3c3d", "#7a4dc9"

fig, ax = plt.subplots(figsize=(17, 10.5))
ax.set_xlim(0, 19.5); ax.set_ylim(-0.75, 10.9); ax.axis("off")


def unit(x, y, w, h, label, r=0.25):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc="#f4f4f4", ec=PROC, lw=1.6, zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10.5, color=TXT,
            fontweight="bold", zorder=3)


def pipe(pts, label=None, lpos=None, arrow=True, color=PROC, lw=1.6):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, zorder=1, solid_capstyle="round")
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.75 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=1)
    if label:
        ax.text(*lpos, label, fontsize=8.5, color=MUT, ha="center", va="center", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.5))


def valve(x, y, tag):
    ax.add_patch(Polygon([[x - 0.17, y + 0.12], [x - 0.17, y - 0.12], [x + 0.17, y + 0.12], [x + 0.17, y - 0.12]],
                         closed=True, fc="white", ec=PROC, lw=1.2, zorder=4))
    ax.text(x, y - 0.3, tag, fontsize=7.5, color=MUT, ha="center", va="top", zorder=4)


def ctrl(x, y, tag, num, color):
    ax.add_patch(Circle((x, y), 0.36, fc="white", ec=color, lw=2.0, zorder=5))
    ax.text(x, y + 0.08, tag, ha="center", va="center", fontsize=8.5, color=TXT, fontweight="bold", zorder=6)
    ax.text(x, y - 0.17, num, ha="center", va="center", fontsize=7.5, color=color, zorder=6)


def sig(pts, color=SIG, label=None, lpos=None):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=1.2, ls=(0, (4, 2.5)), zorder=4)
    if label:
        ax.text(*lpos, label, fontsize=8, color=color, ha="center", va="center", zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.4))


# ---------------- process units
unit(6.2, 2.3, 2.2, 3.6, "Reactor")
unit(9.6, 6.3, 1.6, 0.9, "Condenser", r=0.15)
unit(11.7, 3.4, 2.3, 1.5, "Separator")
ax.add_patch(Circle((12.85, 8.6), 0.5, fc="#f4f4f4", ec=PROC, lw=1.6, zorder=2))
ax.text(12.85, 8.6, "Comp.", ha="center", va="center", fontsize=9, fontweight="bold", zorder=3)
unit(15.2, 0.9, 1.4, 3.8, "Stripper")

# ---------------- streams
for y, name, v in [(9.6, "A feed (1)", "XMV3"), (8.6, "D feed (2)", "XMV1"), (7.6, "E feed (3)", "XMV2")]:
    pipe([(0.4, y), (4.6, y), (4.6, 6.5)], arrow=False)
    ax.text(0.4, y + 0.22, name, fontsize=9.5, color=TXT, ha="left")
    valve(2.4, y, v)
pipe([(4.6, 6.5), (5.4, 6.5), (5.4, 5.3), (6.2, 5.3)], arrow=True)                    # reactor feed (6)
ax.text(5.0, 5.55, "feed (6)", fontsize=8.5, color=MUT, ha="center")
pipe([(8.4, 5.5), (10.8, 5.5), (10.8, 6.3)], arrow=True)                                # reactor vapour (7)
pipe([(11.2, 6.75), (12.85, 6.75), (12.85, 4.9)], arrow=True)                           # condenser -> separator
pipe([(13.6, 4.9), (13.6, 8.6), (13.35, 8.6)], arrow=True)                              # sep vapour -> compressor
pipe([(12.35, 8.6), (5.4, 8.6), (5.4, 6.5)], arrow=False)                               # recycle (8)
ax.text(9.0, 8.82, "recycle (8)", fontsize=8.5, color=MUT, ha="center")
valve(11.0, 8.6, "XMV5 fixed")
pipe([(13.6, 8.0), (19.2, 8.0)], arrow=True)                                            # purge (9)
ax.text(19.2, 8.22, "purge (9)", fontsize=9.5, color=TXT, ha="right")
valve(16.6, 8.0, "XMV6")
pipe([(12.85, 3.4), (12.85, 2.9), (15.2, 2.9)], arrow=True)                             # sep liquid (10)
valve(13.9, 2.9, "XMV7")
pipe([(15.9, 0.9), (15.9, 0.45), (19.2, 0.45)], arrow=True)                             # product (11)
ax.text(19.2, 0.18, "product (11)", fontsize=9.5, color=TXT, ha="right", va="center")
valve(17.0, 0.45, "XMV8")
pipe([(15.9, 4.7), (15.9, 7.4), (5.7, 7.4), (5.7, 6.5)], arrow=False)                   # stripper overhead (5)
ax.text(9.0, 7.6, "stripper overhead (5)", fontsize=8.5, color=MUT, ha="center")
pipe([(19.2, 2.4), (16.6, 2.4)], arrow=True)                                            # A+C feed (4)
ax.text(19.2, 2.62, "A+C feed (4)", fontsize=9.5, color=TXT, ha="right")
valve(17.6, 2.4, "XMV4")
ax.text(15.1, 1.05, "steam XMV9 fixed", fontsize=7.5, color=MUT, ha="right")
# cooling water
pipe([(6.6, 1.55), (6.6, 2.3)], arrow=True, color=MUT, lw=1.1); valve(6.6, 1.9, "")
ax.text(6.25, 1.35, "reactor CW XMV10", fontsize=7.5, color=MUT, ha="left")
pipe([(9.9, 5.85), (9.9, 6.3)], arrow=True, color=MUT, lw=1.1)
ax.text(9.15, 5.75, "cond. CW XMV11", fontsize=7.5, color=MUT, ha="center")
ax.text(7.3, 2.6, "agitator XMV12 fixed", fontsize=7.5, color=MUT, ha="center")

# ---------------- controllers
for (x, y, n, vy) in [(2.4, 10.25, "1  r1·Fp", 9.6), (3.4, 9.15, "2  r2·Fp", 8.6), (3.4, 8.15, "3  r3·Fp", 7.6)]:
    ctrl(x, y, "FC", n, FLOW_C); sig([(x, y - 0.36), (2.6, vy + 0.15)], FLOW_C)
ctrl(17.6, 3.2, "FC", "4  r4·Fp", FLOW_C); sig([(17.6, 2.84), (17.6, 2.52)], FLOW_C)
ctrl(16.6, 9.0, "FC", "5  r5·Fp", FLOW_C); sig([(16.6, 8.64), (16.6, 8.12)], FLOW_C)
ctrl(13.9, 1.9, "FC", "6  r6·Fp", FLOW_C); sig([(13.9, 2.26), (13.9, 2.78)], FLOW_C)
ctrl(17.0, 1.25, "FC", "7  r7·Fp", FLOW_C); sig([(17.0, 0.89), (17.0, 0.57)], FLOW_C)
# throughput manipulator
ctrl(18.0, -0.25, "FC", "8 prod.", TPM_C); sig([(18.0, 0.11), (18.0, 0.45)], TPM_C)
ax.text(17.5, -0.25, "production SP → Fp, which sets every ratio station", fontsize=8.5, color=TPM_C,
        ha="right", va="center")
# inventory, pressure and temperature loops
ctrl(14.75, 4.2, "LC", "9 → r7", INV_C); sig([(15.11, 4.2), (15.2, 4.2)], INV_C)
ctrl(11.2, 4.15, "LC", "10 → r6", INV_C); sig([(11.56, 4.15), (11.7, 4.15)], INV_C)
ctrl(5.5, 3.3, "LC", "11", INV_C); sig([(5.86, 3.3), (6.2, 3.3)], INV_C)
ctrl(10.2, 3.0, "TC", "17 sep T", INV_C); sig([(10.56, 3.0), (11.7, 3.55)], INV_C)
sig([(5.5, 2.94), (5.5, 1.0), (10.2, 1.0), (10.2, 2.64)], INV_C, "reactor level sets separator T SP", (7.9, 1.0))
sig([(10.2, 3.36), (10.2, 5.2), (9.9, 5.2), (9.9, 5.85)], INV_C)
ctrl(8.9, 4.9, "PC", "12 → r5", INV_C); sig([(8.54, 4.9), (8.4, 4.9)], INV_C)
ctrl(8.9, 3.4, "TC", "16", INV_C); sig([(8.54, 3.4), (8.4, 3.4)], INV_C)
sig([(8.9, 3.04), (8.9, 1.9), (6.8, 1.9)], INV_C)
# quality loops
ctrl(18.9, 1.25, "AC", "13 %G", QUAL_C); sig([(18.9, 0.89), (18.9, 0.45)], QUAL_C)
ax.text(18.9, 1.82, "Eadj → r2, r3", fontsize=8, color=QUAL_C, ha="center")
ctrl(4.0, 5.3, "AC", "14 yA", QUAL_C); ctrl(4.0, 4.3, "AC", "15 yAC", QUAL_C)
sig([(4.36, 5.3), (5.4, 5.3)], QUAL_C); sig([(4.36, 4.3), (5.4, 4.3), (5.4, 5.3)], QUAL_C)
ax.text(4.0, 3.65, "trim r1, r4 every 0.1 h", fontsize=8, color=QUAL_C, ha="center")
# overrides
ctrl(9.9, 9.9, "PC", "18 high", OV_C)
ax.text(10.5, 9.9, "override: cuts Fp when reactor pressure > 2950 kPa\n(+ yA anti-windup while the A valve is saturated)",
        fontsize=8.5, color=OV_C, ha="left", va="center")

# legend
items = [(TPM_C, "throughput: production loop sets Fp"), (FLOW_C, "flow loops, setpoint = ratio × Fp"),
         (INV_C, "inventory, pressure and temperature loops"), (QUAL_C, "composition loops (analysers)"),
         (OV_C, "high-pressure override 18 (re-built from the paper)")]
for i, (c, t) in enumerate(items):
    y = 2.3 - 0.36 * i
    ax.add_patch(Circle((0.55, y), 0.1, fc="white", ec=c, lw=2, zorder=5))
    ax.text(0.8, y, t, fontsize=9, color=TXT, va="center")
ax.set_title("Ricker (1996) decentralized control structure on the Tennessee Eastman process "
             "(numbers = loop numbers in the report)", loc="left", fontsize=12, color=TXT)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(os.path.join(FIG, f"ricker_structure.{ext}"), dpi=150)
print("ok")
