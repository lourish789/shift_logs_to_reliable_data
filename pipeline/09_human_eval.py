"""Agreement and human-label test set from the blind labelling app.

Input: the CSV from the app's "Copy all labels as CSV" button (owner only), saved as
labeling/labels_human.csv. Columns: item, labeller, mode, cause, actions, component, unclear, note, ms, at.
As built on 16 Dec 2026: annotator1 = 56 app labels (53 on the current queue) + 364 from the offline sheet,
annotator2 = 150 from the offline sheet. The 13 Dec-11 pilot labels of a third account (7 on test records, made
before taxonomy v1) are left out.
The app holds the 417 test records left after near-repeats are removed (one test set for every task since
taxonomy v1, 14 Dec). Since 15 Dec the first annotator labels all of them and the second labels a random 150
(labeling/test_app/agreement_subset.py, flagged "ov" in items.json); human-human agreement is reported on those 150.

Steps
  1. Agreement between the two humans on double-labelled records (Cohen's kappa, % agreement).
  2. Disagreements go to labeling/adjudicate.csv. Fill final_mode / final_cause / final_component
     and rerun; until then a disputed label is left out of the test set for that task.
  3. Human gold per record: the single label, the agreed label, or the adjudicated one.
  4. LLM and keyword rules against human gold (kappa, accuracy) -> results/human/agreement.csv
  5. data/colab_bundle_human.csv: the bundle with each test label replaced by the human one
     (only for the task the record is a test record of; training labels stay LLM labels).
     Rerun the comparison on it:
       python pipeline/07_compare.py --bundle data/colab_bundle_human.csv --out results/human

  python pipeline/09_human_eval.py [--labels labeling/labels_human.csv]
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="labeling/labels_human.csv")
ap.add_argument("--adjudicate", default="labeling/adjudicate.csv")
ap.add_argument("--bundle", default="data/colab_bundle.csv")   # built from labels_claude_v1.csv
ap.add_argument("--private", default="labeling/label_items_PRIVATE.csv")
ap.add_argument("--out", default="results/human")
ap.add_argument("--repeats", default="labeling/test_app/repeats.csv",
                help="near-repeated test records taken out of the labelling queue (labeling/test_app/repeats.py)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

FIELDS = ["mode", "cause", "component"]
H = pd.read_csv(a.labels, dtype=str)
H = H[H.labeller.str.lower() != "claude"].copy()
H["component"] = H.component.fillna("").replace({"": "Not stated"})
H["at"] = pd.to_numeric(H["at"], errors="coerce")
H = H.sort_values(["item", "at"]).drop_duplicates(["item", "labeller"], keep="last")
print(f"{len(H)} human labels on {H.item.nunique()} records from {H.labeller.nunique()} labellers")

B = pd.read_csv(a.bundle)
G = B[B.set == "gold"].set_index("item")
test_of = {t: set(G.index[G[f"split_{t}"] == "test"]) for t in FIELDS}
union = set().union(*test_of.values())
H = H[H.item.isin(union)]
print(f"  test records labelled: {H.item.nunique()} of {len(union)}; "
      f"mode-test records with two labels: {(H[H.item.isin(test_of['mode'])].groupby('item').size() >= 2).sum()} of {len(test_of['mode'])}")

# ---- 1. human vs human ----
# a = the labeller with the most labels (the first annotator labels every record), b = the other; ordering by
# time instead would swap the two people between records (offline sheets are stamped at import time)
rank = H.labeller.value_counts()
H["_r"] = H.labeller.map({u: i for i, u in enumerate(rank.index)})
H = H.sort_values(["item", "_r"])
first = H.groupby("item").nth(0).set_index("item")
second = H.groupby("item").nth(1).set_index("item")
both = first.index.intersection(second.index)
# agreement on the planned subset only; any other double-labelled record (e.g. pilot labels) still goes to adjudication
OV = pd.read_json("labeling/test_app/items.json").set_index("id")
ov_ids = set(OV.index[OV["ov"].astype(bool)]) if "ov" in OV else set()
both_k = both.intersection(ov_ids) if ov_ids else both
print(f"  double-labelled: {len(both)} records, {len(both_k)} of them in the agreement subset ({len(ov_ids)} planned)")
rows = []
for f in FIELDS:
    if len(both_k):
        x, y = first.loc[both_k, f], second.loc[both_k, f]
        rows.append(dict(comparison="human vs human", label=f, n=len(both_k),
                         kappa=cohen_kappa_score(x, y), agree=np.mean(x.values == y.values)))

# ---- 2. adjudication ----
adj = pd.read_csv(a.adjudicate, dtype=str).set_index("item") if os.path.exists(a.adjudicate) else pd.DataFrame()
dis = [it for it in both if any(first.at[it, f] != second.at[it, f] for f in FIELDS)]
if dis:
    T = pd.read_json("labeling/test_app/items.json").set_index("id")
    sheet = pd.DataFrame({"item": dis, "fault": T.reindex(dis).fault.values, "cause_text": T.reindex(dis).cause.values,
                          "fix": T.reindex(dis).fix.values})
    for f in FIELDS:
        sheet[f"a_{f}"] = first.loc[dis, f].values
        sheet[f"b_{f}"] = second.loc[dis, f].values
        sheet[f"final_{f}"] = [adj.at[it, f"final_{f}"] if it in adj.index and f"final_{f}" in adj else ""
                               for it in dis]
    sheet.fillna("").to_csv(a.adjudicate, index=False)
    print(f"  {len(dis)} double-labelled records disagree on at least one label -> {a.adjudicate}")

# ---- 3. human gold ----
gold = {}
for it, grp in H.groupby("item"):
    g = {}
    for f in FIELDS:
        vals = grp[f].tolist()
        if len(vals) == 1 or vals[0] == vals[1]:
            g[f] = vals[0]
        else:
            v = adj.at[it, f"final_{f}"] if it in adj.index and f"final_{f}" in adj else np.nan
            g[f] = v if isinstance(v, str) and v.strip() else None   # disputed, not adjudicated yet
    g["unclear"] = grp.unclear.astype(str).isin(["1", "true", "True"]).any()
    gold[it] = g
HG = pd.DataFrame.from_dict(gold, orient="index")
HG.index.name = "item"
# near-repeats: a test twin takes its source's human label; a repeat of a training record is not scored
REP = pd.read_csv(a.repeats) if os.path.exists(a.repeats) else pd.DataFrame(columns=["item", "kind", "source"])
for r in REP[REP.kind == "test_twin"].itertuples():
    if r.source in HG.index: HG.loc[r.item] = HG.loc[r.source]
not_scored = set(REP.loc[REP.kind == "train_repeat", "item"])
HG = HG.drop(index=[i for i in not_scored if i in HG.index])
print(f"  near-repeats: {int((REP.kind == 'test_twin').sum())} twins copied, {len(not_scored)} repeats of training records not scored")
HG.to_csv(os.path.join(a.out, "human_gold.csv"))
for f in FIELDS:
    print(f"  human gold {f}: {HG[f].notna().sum()} records ({HG[f].isna().sum()} disputed, not adjudicated)")

# ---- 4. LLM and rules vs human gold, on each task's test records ----
rules = pd.read_csv(a.private).set_index("item_id").silver_mode
for f in FIELDS:
    its = [i for i in test_of[f] if i in HG.index and HG.at[i, f] is not None]
    if not its: continue
    hg = HG.loc[its, f].astype(str)
    llm = G.loc[its, f].fillna("Not stated").astype(str)
    rows.append(dict(comparison="LLM vs human gold", label=f, n=len(its),
                     kappa=cohen_kappa_score(hg, llm), agree=np.mean(hg.values == llm.values)))
    if f == "mode":
        ru = rules.reindex(its).fillna("UNCLEAR").astype(str)
        rows.append(dict(comparison="keyword rules vs human gold", label=f, n=len(its),
                         kappa=cohen_kappa_score(hg, ru), agree=np.mean(hg.values == ru.values)))
AG = pd.DataFrame(rows)
AG.to_csv(os.path.join(a.out, "agreement.csv"), index=False)
print("\n" + AG.round(3).to_string(index=False))

# ---- 5. bundle with human test labels ----
HB = B.copy()
gi = HB.set == "gold"
for f in FIELDS:
    sp = f"split_{f}"
    m = gi & (HB[sp] == "test")
    hv = HB.loc[m, "item"].map(HG[f]) if f in HG else pd.Series(index=HB.index[m], dtype=object)
    ok = hv.notna()
    val = hv[ok]
    if f == "component":
        val = val.replace({"Not stated": np.nan})
    HB.loc[val.index, f] = val
    HB.loc[ok[~ok].index, sp] = "unlabelled"          # no human gold yet: out of the test set
for f in FIELDS:                                         # repeats of training records leave every test set
    HB.loc[gi & HB.item.isin(not_scored) & HB[f"split_{f}"].isin(["test", "unlabelled"]), f"split_{f}"] = "repeat"
HB.to_csv("data/colab_bundle_human.csv", index=False)
print("\nwrote data/colab_bundle_human.csv; now run:\n"
      f"  python pipeline/07_compare.py --bundle data/colab_bundle_human.csv --out {a.out}")
