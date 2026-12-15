"""Compare the Colab fine-tuning runs with CPU baselines on the same test items.

Tasks and splits match notebooks/finetune_colab.ipynb (via data/colab_bundle.csv):
  mode, cause            full text
  cause_known, component full text or fault field only (variant fault_only)
Variant suffix +cw = trained with balanced class weights; paired against the same variant without.
  downtime               fault field only, repair-time bucket, time split
Baselines are refit here: majority, TF-IDF + LR on the same input, bge-small + LR (mode and cause),
and for downtime a no-text prior (most common bucket per machine, from data/downtime_meta.csv).

Paired bootstrap over test items (default 2000 resamples) for macro-F1 differences:
  compare_finetune.csv  each fine-tuned config (mean over seeds) vs the baselines on the same input
  compare_pairs.csv     variant vs plain fine-tuning of the same model (silver, dapt, fault_only),
                        and afro-xlmr-base vs xlm-roberta-base
  compare_perclass.csv  per-class F1, best config vs TF-IDF
macro_f1_ge5: macro-F1 over the classes with at least 5 test records (rare classes swing on one record);
for fine-tuned configs also its difference from TF-IDF on the same input, with a bootstrap interval.

  python pipeline/07_compare.py [--no-bge] [--pred a.csv b.csv ...]
Default --pred: results/afroxlmr_predictions.csv plus every results/finetune_predictions_*.csv.
"""
import argparse, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="data/colab_bundle.csv")
ap.add_argument("--meta", default="data/downtime_meta.csv")
ap.add_argument("--pred", nargs="+", default=None)
ap.add_argument("--out", default="results")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--no-bge", action="store_true")
a = ap.parse_args()

def m_tfidf():  # identical to pipeline/05_benchmark.py
    return make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         LogisticRegression(max_iter=3000, C=10, class_weight="balanced"))

B = pd.read_csv(a.bundle)
G = B[B.set == "gold"].set_index("item")
G["has_fault"] = G.text_fault.notna()
DT = B[B.set == "downtime"].set_index("item")

NO_REASON = ["NOT_STATED", "UNKNOWN_REFERRED", "PART_FAULT"]   # cause_known: a cause that gives a reason
def task_data(task):  # same definitions as the notebook
    if task == "downtime":    df, split, label = DT, "split_time", "downtime"
    elif task == "mode":      df, split, label = G, "split_mode", "mode"
    elif task == "cause":     df, split, label = G, "split_cause", "cause"
    elif task == "cause_known":
        df, split, label = G[G.has_fault & ~G.cause.isin(NO_REASON)], "split_cause", "cause"
    elif task == "component":
        df, split, label = G[G.has_fault & G.component.notna()], "split_component", "component"
    return df[df[split] == "train"], df[df[split] == "test"], label

def input_of(task, variant):
    return "text_fault" if variant.removesuffix("+cw") == "fault_only" or task == "downtime" else "text"

files = a.pred or sorted(glob.glob("results/afroxlmr_predictions.csv") + glob.glob("results/finetune_predictions_*.csv"))
print("predictions from:", files)
# predictions that no longer match the bundle: cause/component were relabelled in taxonomy v1 (14 Dec), and the
# downtime set was rebuilt after the 15 Dec data repair (new item ids, more training events)
STALE = {"afroxlmr_predictions.csv": {"cause", "cause_known", "component", "downtime"},
         "finetune_predictions_extended.csv": {"cause", "cause_known", "component", "downtime"}}
def load(f):
    p = pd.read_csv(f).set_index("item")
    stale = STALE.get(os.path.basename(f), set())
    return p[[c for c in p.columns if c.split("|")[1] not in stale]]
P = pd.concat([load(f) for f in files], axis=1)
P = P.loc[P.index.notna() & ~P.index.duplicated(), ~P.columns.duplicated(keep="last")]
tasks = [t for t in ["mode", "cause", "cause_known", "component", "downtime"] if any(c.split("|")[1] == t for c in P.columns)]

bge = None
if not a.no_bge:
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")

rng = np.random.default_rng(13)
rows, pairs, perclass = [], [], []
for task in tasks:
    tr, te, label = task_data(task)
    # with human test labels (09_human_eval.py) a few items can enter or leave a task's test set;
    # score on the items every config has a prediction for
    tcols = [c for c in P.columns if c.split("|")[1] == task]
    have = P.reindex(te.index)[tcols].notna().all(axis=1).values
    if not have.all():
        print(f"  {task}: {int((~have).sum())} test items have no predictions, scored on {int(have.sum())}")
        te = te[have]
    y = te[label].astype(str).values; ytr = tr[label].astype(str)
    labels = sorted(set(ytr) | set(y))
    f1 = lambda yy, pp: f1_score(yy, pp, labels=labels, average="macro", zero_division=0)
    vc = pd.Series(y).value_counts(); labels5 = [l for l in labels if vc.get(l, 0) >= 5]
    f15 = lambda yy, pp: f1_score(yy, pp, labels=labels5, average="macro", zero_division=0)
    n = len(y); idx = [rng.integers(0, n, n) for _ in range(a.boot)]
    boot = lambda plist, f=f1: np.array([np.mean([f(y[i], p[i]) for p in plist]) for i in idx])

    # ---- fine-tuned configs (one prediction array per seed) ----
    cols = [c for c in P.columns if c.split("|")[1] == task]
    configs = sorted({"|".join(c.split("|")[:3]) for c in cols})
    preds = {}
    for cfg in configs:
        plist = [P.reindex(te.index)[c].astype(str).values for c in cols if c.startswith(cfg + "|")]
        if any((p == "nan").any() for p in plist):
            print(f"  skip {cfg}: predictions missing for some {task} test items (bundle changed?)"); continue
        preds[cfg] = plist
    inputs = sorted({input_of(task, c.split("|")[2]) for c in preds})

    # ---- baselines ----
    base = {"majority": (None, np.array([ytr.mode().iat[0]] * n))}
    for inp in inputs:
        base[f"tfidf_lr[{inp}]"] = (inp, m_tfidf().fit(tr[inp], ytr).predict(te[inp]))
    if bge is not None and task in ("mode", "cause"):
        E = lambda t: bge.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        base["bge_small_lr[text]"] = ("text", LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
                                      .fit(E(tr.text), ytr).predict(E(te.text)))
    if task == "downtime" and os.path.exists(a.meta):
        M = pd.read_csv(a.meta).set_index("item")
        prior = ytr.groupby(M.loc[tr.index, "machine_id"]).agg(lambda s: s.mode().iat[0])
        base["machine_prior (no text)"] = (None, M.loc[te.index, "machine_id"].map(prior).fillna(ytr.mode().iat[0]).values)
    base_boot = {}
    for bn, (inp, bp) in base.items():
        base_boot[bn] = boot([bp])
        rows.append(dict(task=task, system=bn, input=inp or "-", macro_f1=f1(y, bp), acc=np.mean(y == bp), n=n,
                         macro_f1_ge5=f15(y, bp), n_classes_ge5=len(labels5)))

    # ---- configs vs baselines on the same input ----
    cfg_boot = {}
    for cfg, plist in preds.items():
        inp = input_of(task, cfg.split("|")[2])
        cfg_boot[cfg] = boot(plist)
        r = dict(task=task, system=cfg, input=inp, macro_f1=np.mean([f1(y, p) for p in plist]),
                 macro_f1_sd=np.std([f1(y, p) for p in plist], ddof=1) if len(plist) > 1 else np.nan,
                 acc=np.mean([np.mean(y == p) for p in plist]), n=n, seeds=len(plist),
                 macro_f1_ge5=np.mean([f15(y, p) for p in plist]), n_classes_ge5=len(labels5))
        tb = base[f"tfidf_lr[{inp}]"][1]
        d5 = boot(plist, f15) - boot([tb], f15)
        r["diff_ge5_vs_tfidf_lr"] = r["macro_f1_ge5"] - f15(y, tb)
        r["ci_lo_ge5_tfidf_lr"], r["ci_hi_ge5_tfidf_lr"] = np.percentile(d5, [2.5, 97.5])
        for bn, (binp, _) in base.items():
            if bn == "majority" or (binp is not None and binp != inp): continue
            d = cfg_boot[cfg] - base_boot[bn]
            key = bn.split("[")[0].split(" ")[0]
            r[f"diff_vs_{key}"] = r["macro_f1"] - f1(y, base[bn][1])
            r[f"ci_lo_{key}"], r[f"ci_hi_{key}"] = np.percentile(d, [2.5, 97.5])
        rows.append(r)

    # ---- paired comparisons between configs ----
    def add_pair(a_cfg, b_cfg, what):
        d = cfg_boot[b_cfg] - cfg_boot[a_cfg]
        pairs.append(dict(task=task, comparison=what, base=a_cfg, other=b_cfg,
                          diff=np.mean([f1(y, p) for p in preds[b_cfg]]) - np.mean([f1(y, p) for p in preds[a_cfg]]),
                          ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    for cfg in preds:
        mdl, _, var = cfg.split("|")
        ft = f"{mdl}|{task}|ft"
        if var.endswith("+cw") and f"{mdl}|{task}|{var[:-3]}" in preds:   # class weights vs the same run without
            add_pair(f"{mdl}|{task}|{var[:-3]}", cfg, f"class weights ({var} vs {var[:-3]})")
        elif var != "ft" and ft in preds:
            add_pair(ft, cfg, f"{var} vs ft")
        if mdl == "afro-xlmr-base" and f"xlm-roberta-base|{task}|{var}" in preds:
            add_pair(f"xlm-roberta-base|{task}|{var}", cfg, "African adaptation (afro-xlmr-base vs xlm-roberta-base)")

    # ---- per-class F1: best config vs TF-IDF on its input ----
    if preds:
        best = max(preds, key=lambda c: np.mean([f1(y, p) for p in preds[c]]))
        tb = base[f"tfidf_lr[{input_of(task, best.split('|')[2])}]"][1]
        pc_b = f1_score(y, tb, labels=labels, average=None, zero_division=0)
        pc_m = np.mean([f1_score(y, p, labels=labels, average=None, zero_division=0) for p in preds[best]], axis=0)
        sup = pd.Series(y).value_counts()
        for l, fb, fm in zip(labels, pc_b, pc_m):
            perclass.append(dict(task=task, label=l, support=int(sup.get(l, 0)), tfidf_lr=fb, best=best, best_f1=fm, gain=fm - fb))
    print(f"done {task}: test {n}, {len(preds)} configs")

out, pr, pc = pd.DataFrame(rows), pd.DataFrame(pairs), pd.DataFrame(perclass)
out.to_csv(os.path.join(a.out, "compare_finetune.csv"), index=False)
pr.to_csv(os.path.join(a.out, "compare_pairs.csv"), index=False)
pc.to_csv(os.path.join(a.out, "compare_perclass.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
print(out.round(3).to_string(index=False))
if len(pr): print("\n" + pr.round(3).to_string(index=False))
