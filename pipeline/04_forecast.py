"""RQ3 preliminary: does structured failure-mode information improve next-7-day failure forecasting?

usage: python 04_forecast.py <events_clean.csv> <out_dir> [mode_col=silver_mode]
Machine-day panel over production days, temporal split (train < 2026-01-01 <= test).
Feature sets: A no text | B A + raw fault strings | C A + normalised mode groups | D = B + C
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

SRC, OUT = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "silver_mode"
H = 7
GROUP = {"VERT_SEAL_LEAK": "SEAL", "HORIZ_SEAL_LEAK": "SEAL", "SEAL_LEAK_UNSPEC": "SEAL", "SEAL_TEMPERATURE": "SEAL",
         "HORIZ_CUT_PERF": "CUT", "VERT_CUT_PERF": "CUT", "SLITTING": "CUT", "CUT_UNSPEC": "CUT",
         "DOSING_WEIGHT": "DOSE", "AUGER": "DOSE", "SILO_FEED": "DOSE", "JAW_MISALIGN": "JAW", "JAW_JAMMING": "JAW"}
GROUPS = ["SEAL", "CUT", "DOSE", "JAW", "OTH"]

d = pd.read_csv(SRC, parse_dates=["date"], low_memory=False)
days = pd.DatetimeIndex(sorted(d.date.unique()))                      # production days present in the logs
e = d[(d.is_event == True) & d.machine_id.notna()].copy()
keep = e.machine_id.value_counts()
keep = keep[keep >= 50].index
e = e[e.machine_id.isin(keep)].copy()
e["grp"] = e[MODE].map(GROUP).fillna("OTH")
e["raw"] = e.fault.fillna("<none>").str.upper().str.replace(r"[^A-Z ]", "", regex=True).str.strip()
top_raw = e.raw.value_counts().head(30).index.tolist()
line = e.groupby("machine_id").line.agg(lambda s: s.mode().iat[0] if s.notna().any() else "UNK")

cal = pd.date_range(days.min(), days.max(), freq="D")
rows = []
for m in keep:
    em = e[e.machine_id == m]
    def daily(mask):
        return em[mask].groupby("date").size().reindex(cal, fill_value=0)
    base = daily(np.ones(len(em), bool))
    dt = em.groupby("date").downtime_min.sum().reindex(cal, fill_value=0)
    f = pd.DataFrame(index=cal)
    for w in (1, 7, 30):
        f[f"all_{w}"] = base.rolling(w, min_periods=1).sum()
    f["dt_7"] = dt.rolling(7, min_periods=1).sum(); f["dt_30"] = dt.rolling(30, min_periods=1).sum()
    last = base.where(base > 0).index.to_series().where(base > 0).ffill()
    f["since_all"] = ((cal.to_series() - last).dt.days).fillna(60).clip(upper=60).values
    tgt = {}
    for g in GROUPS:
        s = daily((em.grp == g).values)
        for w in (7, 30):
            f[f"g_{g}_{w}"] = s.rolling(w, min_periods=1).sum()
        lg = s.where(s > 0).index.to_series().where(s > 0).ffill()
        f[f"g_{g}_since"] = ((cal.to_series() - lg).dt.days).fillna(60).clip(upper=60).values
        fut = s[::-1].rolling(H, min_periods=1).sum()[::-1].shift(-1)      # events in t+1..t+H
        f[f"y_{g}"] = (fut > 0).astype(float)
    futall = base[::-1].rolling(H, min_periods=1).sum()[::-1].shift(-1)
    f["y_ANY"] = (futall > 0).astype(float)
    for i, r in enumerate(top_raw):
        f[f"raw_{i}"] = daily((em.raw == r).values).rolling(30, min_periods=1).sum()
    f["machine"] = m; f["line"] = line.get(m, "UNK"); f["dow"] = cal.dayofweek
    rows.append(f[f.index.isin(days)])
P = pd.concat(rows).dropna(subset=["y_ANY"])
P = P[P.index <= days.max() - pd.Timedelta(days=H)]
P = pd.get_dummies(P, columns=["line"], dtype=float)
P["date"] = P.index
train, test = P[P.date < "2026-01-01"], P[P.date >= "2026-01-01"]

base_cols = [c for c in P if c.startswith(("all_", "dt_", "since_all", "line_"))] + ["dow"]
raw_cols = [c for c in P if c.startswith("raw_")]
grp_cols = [c for c in P if c.startswith("g_")]
FS = {"A_no_text": base_cols, "B_raw_strings": base_cols + raw_cols, "C_norm_modes": base_cols + grp_cols,
      "D_raw+norm": base_cols + raw_cols + grp_cols}
targets = ["y_ANY", "y_SEAL", "y_CUT", "y_DOSE", "y_JAW"]
res = []
for t in targets:
    for name, cols in FS.items():
        for mname, mk in [("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))),
                          ("gbm", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0))]:
            clf = mk().fit(train[cols], train[t])
            p = clf.predict_proba(test[cols])[:, 1]
            res.append(dict(target=t, features=name, model=mname, auroc=roc_auc_score(test[t], p),
                            prauc=average_precision_score(test[t], p), base_rate=test[t].mean()))
R = pd.DataFrame(res)

# machine-cluster bootstrap (logreg): CI for AUROC and for the gain of normalised modes over the alternatives
rng = np.random.default_rng(0)
mach = test["machine"].values; um = np.unique(mach); groups = {m: np.where(mach == m)[0] for m in um}
boot = []
for t in targets:
    preds = {}
    for name in ["A_no_text", "B_raw_strings", "C_norm_modes"]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(train[FS[name]], train[t])
        preds[name] = clf.predict_proba(test[FS[name]])[:, 1]
    y = test[t].values; stats = {k: [] for k in ["C", "C-A", "C-B"]}
    for _ in range(500):
        idx = np.concatenate([groups[m] for m in rng.choice(um, len(um), replace=True)])
        if y[idx].min() == y[idx].max(): continue
        au = {k: roc_auc_score(y[idx], v[idx]) for k, v in preds.items()}
        stats["C"].append(au["C_norm_modes"]); stats["C-A"].append(au["C_norm_modes"] - au["A_no_text"])
        stats["C-B"].append(au["C_norm_modes"] - au["B_raw_strings"])
    boot.append({"target": t, **{f"{k}_lo": np.percentile(v, 2.5) for k, v in stats.items()},
                 **{f"{k}_hi": np.percentile(v, 97.5) for k, v in stats.items()}})
B = pd.DataFrame(boot)
B.to_csv(os.path.join(OUT, f"forecast_bootstrap_{MODE}.csv"), index=False)
print("95% machine-cluster bootstrap intervals (logreg AUROC; gains of normalised modes):")
print(B.round(3).to_string(index=False))
R.to_csv(os.path.join(OUT, f"forecast_results_{MODE}.csv"), index=False)
print(f"panel rows: train {len(train):,}  test {len(test):,}  machines {len(keep)}  mode column: {MODE}")
print(R.pivot_table(index=["target", "model"], columns="features", values="auroc").round(3).to_string())
print("\nPR-AUC:")
print(R.pivot_table(index=["target", "model"], columns="features", values="prauc").round(3).to_string())
print("\nbase rates:", R.groupby("target").base_rate.first().round(3).to_dict())
