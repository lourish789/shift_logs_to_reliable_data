"""Figures for the paper (vector PDF, IJCAI single-column width).

  drift.pdf   one failure mode counted three ways, month by month: two raw fault strings and the
              normalised mode (TF-IDF normaliser, data/events_pred.csv)
  budget.pdf  TF-IDF failure-mode macro-F1 against the number of labelled records (results/analysis_budget.csv)

Needs the local data (not in git): python paper/figures/make_figures.py [--preview DIR]
Palette: categorical slots 1-3 of the reference palette, validated (light surface); every line also has
its own dash style and the legend names it, so identity never rests on colour alone.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--preview", default=None, help="also write PNG previews here")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})
W = 3.3   # inches, one IJCAI column

def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)

def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    if a.preview: fig.savefig(os.path.join(a.preview, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

# ---------- drift ----------
ev = pd.read_csv(os.path.join(ROOT, "data", "events_pred.csv"), low_memory=False)
ev = ev[ev.is_event == True].copy()
ev["m"] = pd.to_datetime(ev.date, errors="coerce").dt.to_period("M")
f = ev.fault.fillna("").str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
M = pd.DataFrame({"m": ev.m, "raw1": f.eq("HORIZONTAL CUTTING"), "raw2": f.eq("HORIZONTAL CUTTING FAULT"),
                  "norm": ev.pred_mode.eq("HORIZ_CUT_PERF"), "nofault": f.isin(["", "NONE", "NAN"])}).groupby("m").mean() * 100
x = np.arange(len(M))
fig, ax = plt.subplots(figsize=(W, 2.0))
style(ax)
gap = np.flatnonzero(M.nofault.values > 50)          # months whose logs have no fault field
if len(gap):
    ax.axvspan(gap.min() - 0.45, gap.max() + 0.45, color="#f2f2f2", lw=0)
    ax.text(gap.max() + 0.6, 28.5, "\u2190 fault field not recorded", ha="left", va="center", fontsize=6.5, color=INK2)
series = [("norm", S1, "-", "normalised mode"), ("raw1", S2, (0, (4, 1.5)), "“HORIZONTAL CUTTING”"),
          ("raw2", S3, (0, (1, 1.2)), "“HORIZONTAL CUTTING FAULT”")]
for col, c, ls, lab in series:
    ax.plot(x, M[col].values, color=c, lw=1.5, ls=ls, label=lab, solid_capstyle="round", dash_capstyle="round")
ticks = [i for i, p in enumerate(M.index) if p.month in (2, 6, 10)]
ax.set_xticks(ticks, [p.strftime("%b %y") for p in M.index[ticks]])
ax.set_xlim(-0.5, len(M) - 0.5); ax.set_ylim(0, 30)
ax.set_ylabel("share of breakdowns (%)")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=3, frameon=False,
           fontsize=6.5, handlelength=2.2, columnspacing=1.0)
save(fig, "drift")

# ---------- label budget ----------
Bd = pd.read_csv(os.path.join(ROOT, "results", "analysis_budget.csv"), header=[0, 1], index_col=0)
n = Bd.index.values.astype(float); mu = Bd[("macro_f1", "mean")].values; sd = Bd[("macro_f1", "std")].fillna(0).values
fig, ax = plt.subplots(figsize=(W, 1.8))
style(ax)
ax.fill_between(n, mu - sd, mu + sd, color=S1, alpha=0.15, lw=0)
ax.plot(n, mu, color=S1, lw=1.5, marker="o", ms=4, mfc=S1, mec=SURF, mew=1)
for xi, yi in zip(n, mu):
    if xi in (100, 400, n.max()): ax.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=6.5)
ax.axhline(0.852, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.text(52, 0.862, "best fine-tuned model, all 1,037 records (0.85)", fontsize=6.5, color=INK2, va="bottom")
ax.set_xscale("log"); ax.set_xticks(n, [f"{int(v):,}" for v in n]); ax.minorticks_off()
ax.set_ylim(0.3, 0.92); ax.set_xlabel("labelled training records"); ax.set_ylabel("macro-F1 (TF-IDF)")
save(fig, "budget")
print("wrote drift.pdf, budget.pdf")
