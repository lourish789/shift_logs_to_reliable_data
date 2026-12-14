"""Export one anonymised CSV for the Colab fine-tuning notebook (notebooks/finetune_colab.ipynb).

The text format, gold rule, brand scrub and train/test split match 05_benchmark.py exactly, so Colab
scores sit in the same table as the local baselines.

Rows with set == "gold": labelled records, with split_mode / split_cause / split_component
= train | test | drop. text_fault holds the fault field alone (what is known when the machine stops).
Rows with set == "silver": distinct event texts with keyword-rule labels, for optional
silver pre-training; texts that appear in the mode test set are removed.
Rows with set == "downtime": every event with a fault field, fault text only, labelled with its
repair-time bucket (<1h, 1-3h, >3h); split_time = train before --cutoff, test from it on.

Only anonymised text leaves the machine: no dates, machine ids or technician codes.
data/downtime_meta.csv (local only) maps downtime rows to machine and line for the no-text baseline.

Usage: python pipeline/06_export_colab.py [--labels labeling/labels_claude_v1.csv] [--out data/colab_bundle.csv]
"""
import argparse, json, os, re
import pandas as pd
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="labeling/label_items.json")
ap.add_argument("--private", default="labeling/label_items_PRIVATE.csv")
ap.add_argument("--labels", default="labeling/labels_claude_v1.csv")
ap.add_argument("--events", default="data/events_clean.csv")
ap.add_argument("--out", default="data/colab_bundle.csv")
ap.add_argument("--cutoff", default="2026-02-01", help="time split for the downtime task")
a = ap.parse_args()

items = pd.DataFrame(json.load(open(a.items, encoding="utf-8"))).set_index("id")
items = items.rename(columns={"cause": "cause_txt"})
def text_of(f, c, s):
    return " | ".join(f"{k}: {str(v).lower()}" for k, v in (("fault", f), ("cause", c), ("fix", s)) if isinstance(v, str))
items["text"] = [text_of(r.fault, r.cause_txt, r.fix) for r in items.itertuples()]
items["text_fault"] = [text_of(r.fault, None, None) for r in items.itertuples()]

# gold rule as in 05_benchmark.py: single label or agreement; else a unique majority
L = pd.read_csv(a.labels)
rows = []
for it, g in L.groupby("item"):
    if len(g) == 1 or (g["mode"].nunique() == 1 and g["cause"].nunique() == 1):
        r = g.iloc[0]; rows.append((it, r["mode"], r["cause"], r["component"]))
    else:
        m, c, k = g["mode"].mode(), g["cause"].mode(), g["component"].mode()
        if len(m) == 1 and len(c) == 1: rows.append((it, m.iat[0], c.iat[0], k.iat[0] if len(k) == 1 else None))
gold = pd.DataFrame(rows, columns=["item", "mode", "cause", "component"]).set_index("item")
D = items.join(gold, how="inner")
D = D[~D["mode"].isin(["UNCLEAR"])]

out = pd.DataFrame({"item": D.index, "text": D["text"].values, "text_fault": D["text_fault"].values,
                    "mode": D["mode"].values, "cause": D["cause"].values, "component": D["component"].values,
                    "no_fault": D["fault"].isna().values}).set_index("item")
# one test set for every task (taxonomy v1, Dec 14): the stratified failure-mode split, so humans label
# 445 records once. Cause and component use the same records; a test record whose class has no training
# record, or (component) that has no fault field or no stated component, is dropped from that task.
y = D["mode"].astype(str); vc = y.value_counts(); ok = y.isin(vc[vc >= 2].index)
tr_m, te_m = train_test_split(D.index[ok], test_size=0.3, random_state=13, stratify=y[ok])
for task in ["mode", "cause", "component"]:
    Ds = D[D["fault"].notna() & D["component"].notna()] if task == "component" else D   # component: triage subset
    tr = Ds.index.intersection(tr_m)
    seen = set(Ds.loc[tr, task].astype(str))
    te = [i for i in Ds.index.intersection(te_m) if str(Ds.at[i, task]) in seen]
    out[f"split_{task}"] = "drop"
    out.loc[tr, f"split_{task}"] = "train"; out.loc[te, f"split_{task}"] = "test"
# catch-all classes are kept in the labels but not used as targets: Other cause (like Cannot tell for mode)
out.loc[out["cause"] == "OTHER_CAUSE", "split_cause"] = "drop"
out["set"] = "gold"

ev = pd.read_csv(a.events, low_memory=False)
ev = ev[(ev.is_event == True) & (ev.fault_anon.notna() | ev.root_cause_anon.notna())]
ev["text"] = [text_of(f, c, s) for f, c, s in zip(ev.fault_anon, ev.root_cause_anon, ev.solution_anon)]
ev = ev.drop_duplicates("text")
ev = ev[~ev.text.isin(set(out.loc[out.split_mode == "test", "text"]))]
ev = ev[ev.silver_mode.isin(set(out["mode"]))]
silver = pd.DataFrame({"text": ev.text.values, "mode": ev.silver_mode.values, "set": "silver"})

# repair-time task: every event with a fault field, fault text only, split by date
dt = pd.read_csv(a.events, low_memory=False)
dt = dt[(dt.is_event == True) & dt.fault_anon.notna() & dt.downtime_min.notna()].reset_index(drop=True)
dt["item"] = [f"d{i:05d}" for i in range(len(dt))]
dt["text"] = [text_of(f, None, None) for f in dt.fault_anon]
bucket = pd.cut(dt.downtime_min, [0, 60, 180, float("inf")], right=False, labels=["<1h", "1-3h", ">3h"]).astype(str)
split_t = (pd.to_datetime(dt.date) >= a.cutoff).map({True: "test", False: "train"})
down = pd.DataFrame({"item": dt.item, "text": dt.text, "text_fault": dt.text, "downtime": bucket,
                     "split_time": split_t, "set": "downtime"})
dt[["item", "machine_id", "line_code", "date", "downtime_min"]].to_csv("data/downtime_meta.csv", index=False)

bundle = pd.concat([out.reset_index(), silver, down], ignore_index=True)
# product and machine brands that 02_clean.py missed; they would identify the plant
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from private_terms import brand_regex
EXTRA = brand_regex()   # brand names, kept in data/private_terms.json
for c in ["text", "text_fault"]:
    bundle[c] = bundle[c].str.replace(EXTRA, "[brand]", regex=True)
bundle.to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(out)} gold ({(out.split_mode=='train').sum()} train / {(out.split_mode=='test').sum()} test for mode), {len(silver)} silver, "
      f"{len(down)} downtime ({(down.split_time == 'train').sum()} train / {(down.split_time == 'test').sum()} test, cutoff {a.cutoff})")
print("component split:", out.split_component.value_counts().to_dict())
