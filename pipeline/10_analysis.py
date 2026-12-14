"""Three analyses for the paper, on failure mode (the task whose labels and split are final).

  1. Drift: train the normaliser on records first seen in 2025, test on records first seen in 2026,
     against a random split with the same training size. Also an exact-string lookup (the raw-string
     approach: map a fault string to the mode most often seen with it in training).
  2. Label budget: TF-IDF macro-F1 on the fixed 445 test records as the training set grows.
  3. Slices: scores on short records, records missing a field, and records the LLM flagged as unclear,
     for keyword rules, TF-IDF and the best fine-tuned model.

Labels: --labels (default the LLM labels, taxonomy v1). With human labels, point --test-labels at
results/human/human_gold.csv to score the test records against them.

  python pipeline/10_analysis.py   ->  results/analysis_*.csv
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="data/colab_bundle.csv")
ap.add_argument("--labels", default="labeling/labels_claude_v1.csv")
ap.add_argument("--test-labels", default=None, help="results/human/human_gold.csv once human labels exist")
ap.add_argument("--out", default="results")
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()

def tfidf():  # as in 05_benchmark.py
    return make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         LogisticRegression(max_iter=3000, C=10, class_weight="balanced"))
def mf1(y, p, labels=None):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)

B = pd.read_csv(a.bundle)
G = B[B.set == "gold"].set_index("item")
G = G[G["mode"] != "UNCLEAR"]
if a.test_labels:
    H = pd.read_csv(a.test_labels).set_index("item")["mode"].dropna()
    te_idx = G.index[(G.split_mode == "test") & G.index.isin(H.index)]
    G.loc[te_idx, "mode"] = H[te_idx]
L = pd.read_csv(a.labels).set_index("item")
items = pd.DataFrame(json.load(open("labeling/label_items.json", encoding="utf-8"))).set_index("id")
priv = pd.read_csv("labeling/label_items_PRIVATE.csv").set_index("item_id")

# first date each record's text was logged
ev = pd.read_csv("data/events_clean.csv", low_memory=False, usecols=["date"])
dates = pd.to_datetime(ev["date"], errors="coerce")
first = priv.row_ids.astype(str).str.split().map(lambda r: dates.iloc[[int(x) for x in r]].min())
G["first_seen"] = first.reindex(G.index)
G["fault_norm"] = items.fault.reindex(G.index).fillna("").str.lower().str.replace(r"[^a-z ]", " ", regex=True).str.split().str.join(" ")
rng = np.random.default_rng(13)
os.makedirs(a.out, exist_ok=True)

# ---------- 1. drift ----------
cut = pd.Timestamp("2026-01-01")
old, new = G[G.first_seen < cut], G[G.first_seen >= cut]
new = new[new["mode"].isin(set(old["mode"]))]          # classes never seen in 2025 cannot be learnt
labels = sorted(set(new["mode"]))                        # macro-F1 over the classes present in the test set
def lookup(tr, te):
    table = tr.groupby("fault_norm")["mode"].agg(lambda s: s.mode().iat[0])
    hit = te.fault_norm.isin(table.index) & (te.fault_norm != "")
    return np.where(hit, te.fault_norm.map(table), tr["mode"].mode().iat[0]), hit.mean()
rows = []
p = tfidf().fit(old.text, old["mode"]).predict(new.text)
lp, cov = lookup(old, new)
f_cls = pd.Series(f1_score(new["mode"], p, labels=labels, average=None, zero_division=0), index=labels)
big = [c for c in labels if (new["mode"] == c).sum() >= 5]
rows.append(dict(split="time (2025 -> 2026)", n_train=len(old), n_test=len(new), n_classes=len(labels), tfidf=mf1(new["mode"], p, labels),
                 tfidf_classes_ge5=f_cls[big].mean(),
                 tfidf_acc=np.mean(new["mode"].values == p), lookup=mf1(new["mode"], lp, labels), lookup_coverage=cov,
                 rules=mf1(new["mode"], priv.silver_mode.reindex(new.index).fillna("OTHER"), labels)))
# random splits with the same sizes, from the same pool of records
pool = pd.concat([old, new])
r_t, r_l, r_c, r_r, r_a, r_b, r_n = [], [], [], [], [], [], []
for _ in range(a.reps):
    idx = rng.permutation(len(pool)); tr, te = pool.iloc[idx[:len(old)]], pool.iloc[idx[len(old):]]
    te = te[te["mode"].isin(set(tr["mode"]))]
    pr = tfidf().fit(tr.text, tr["mode"]).predict(te.text); lp, cov = lookup(tr, te); labels = sorted(set(te["mode"]))
    r_t.append(mf1(te["mode"], pr, labels)); r_a.append(np.mean(te["mode"].values == pr)); r_l.append(mf1(te["mode"], lp, labels)); r_c.append(cov)
    r_r.append(mf1(te["mode"], priv.silver_mode.reindex(te.index).fillna("OTHER"), labels))
    fc = pd.Series(f1_score(te["mode"], pr, labels=labels, average=None, zero_division=0), index=labels)
    r_b.append(fc[[c for c in labels if (te["mode"] == c).sum() >= 5]].mean()); r_n.append(len(labels))
rows.append(dict(split=f"random (mean of {a.reps})", n_train=len(old), n_test=len(pool) - len(old), n_classes=np.mean(r_n),
                 tfidf=np.mean(r_t), tfidf_classes_ge5=np.mean(r_b),
                 tfidf_acc=np.mean(r_a), lookup=np.mean(r_l), lookup_coverage=np.mean(r_c), rules=np.mean(r_r)))
D1 = pd.DataFrame(rows); D1.to_csv(os.path.join(a.out, "analysis_drift.csv"), index=False)
print("== drift\n" + D1.round(3).to_string(index=False))

# ---------- 2. label budget ----------
tr_all, te = G[G.split_mode == "train"], G[G.split_mode == "test"]
labels = sorted(set(G["mode"]))
rows = []
for n in [50, 100, 200, 400, 700, len(tr_all)]:
    for r in range(a.reps if n < len(tr_all) else 1):
        tr = tr_all.sample(n, random_state=r)
        p = tfidf().fit(tr.text, tr["mode"]).predict(te.text)
        rows.append(dict(n_train=n, rep=r, macro_f1=mf1(te["mode"], p, labels), acc=np.mean(te["mode"].values == p)))
D2 = pd.DataFrame(rows).groupby("n_train")[["macro_f1", "acc"]].agg(["mean", "std"]).round(3)
D2.to_csv(os.path.join(a.out, "analysis_budget.csv"))
print("\n== label budget (TF-IDF, failure mode, 445 test records)\n" + D2.to_string())

# ---------- 3. slices ----------
words = (items.fault.fillna("") + " " + items.cause.fillna("") + " " + items.fix.fillna("")).str.split().str.len()
blank = lambda c: items[c].isna() | (items[c].astype(str).str.strip() == "")
te = te.copy()
te["short"] = words.reindex(te.index) <= 8
te["no_fault"], te["no_cause"], te["no_fix"] = blank("fault").reindex(te.index), blank("cause").reindex(te.index), blank("fix").reindex(te.index)
te["flagged"] = L.unclear.reindex(te.index).astype(str).isin(["True", "1", "true"])
systems = {"keyword rules": priv.silver_mode.reindex(te.index).fillna("OTHER").values,
           "TF-IDF": tfidf().fit(tr_all.text, tr_all["mode"]).predict(te.text)}
P = pd.concat([pd.read_csv(f).set_index("item") for f in sorted(glob.glob("results/afroxlmr_predictions.csv") +
                                                               glob.glob("results/finetune_predictions_*.csv"))], axis=1)
P = P.loc[P.index.notna() & ~P.index.duplicated(), ~P.columns.duplicated(keep="last")]
ft = [c for c in P.columns if c.startswith("afro-xlmr-small|mode|silver+ft|")]
rows = []
for name, mask in [("all", np.ones(len(te), bool)), ("8 words or fewer", te.short.values), ("no fault field", te.no_fault.values),
                   ("no cause field", te.no_cause.values), ("no fix field", te.no_fix.values), ("flagged unclear by LLM", te.flagged.values)]:
    r = dict(slice=name, n=int(mask.sum()))
    for s, pr in systems.items():
        r[s] = np.mean(te["mode"].values[mask] == pr[mask])
    if ft:
        r["AfroXLMR-small + silver"] = np.mean([np.mean(te["mode"].values[mask] == P.reindex(te.index)[c].astype(str).values[mask]) for c in ft])
    rows.append(r)
D3 = pd.DataFrame(rows); D3.to_csv(os.path.join(a.out, "analysis_slices.csv"), index=False)
print("\n== accuracy by slice (failure mode, test records)\n" + D3.round(3).to_string(index=False))
