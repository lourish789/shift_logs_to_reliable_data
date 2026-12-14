"""RQ1/RQ2 benchmark: failure-mode, cause and repair-action normalisation.

usage:
  python 05_benchmark.py --labels labeling/labels.csv [--finetune] [--silver-pretrain]
  python 05_benchmark.py --dry-run [--finetune]          # silver labels as stand-in gold, to test the pipeline

labels.csv = the app's "Copy all labels as CSV" format: item,labeller,mode,cause,actions,component,unclear,note,ms,at
Gold rule: one label -> gold; two or more that agree -> gold; disagreement -> listed for adjudication
(labeling/adjudicated.csv with columns item,mode,cause overrides).
Protocol: one stratified 70/30 split (seed 13) for every method; 5-fold CV for the cheap methods as a check.
"""
import argparse, json, os, re, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="labeling/label_items.json")
ap.add_argument("--private", default="labeling/label_items_PRIVATE.csv")
ap.add_argument("--labels", default="labeling/labels.csv")
ap.add_argument("--adjudicated", default="labeling/adjudicated.csv")
ap.add_argument("--events", default="data/events_clean.csv")
ap.add_argument("--out", default="results")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--finetune", action="store_true")
ap.add_argument("--silver-pretrain", action="store_true")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--maxlen", type=int, default=96)
ap.add_argument("--skip", default="", help="comma-separated method names to skip, e.g. bge_small_lr,minilm_lr")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = "dryrun" if a.dry_run else "gold"

items = pd.DataFrame(json.load(open(a.items, encoding="utf-8"))).set_index("id")
priv = pd.read_csv(a.private).set_index("item_id")
items = items.join(priv[["silver_mode"]]).rename(columns={"cause": "cause_txt"})
def text_of(r):
    return " | ".join(f"{k}: {str(v).lower()}" for k, v in (("fault", r.fault), ("cause", r.cause_txt), ("fix", r.fix)) if isinstance(v, str))
items["text"] = [text_of(r) for r in items.itertuples()]
# brands that 02_clean.py missed, as in 06_export_colab.py
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from private_terms import brand_regex
EXTRA = brand_regex()   # brand names, kept in data/private_terms.json
items["text"] = items["text"].str.replace(EXTRA, "[brand]", regex=True)

# ---------- gold ----------
if a.dry_run:
    gold = items[["silver_mode"]].rename(columns={"silver_mode": "mode"})
    gold["cause"] = None; gold["actions"] = None
else:
    L = pd.read_csv(a.labels)
    rows, adj = [], []
    for it, g in L.groupby("item"):
        if len(g) == 1 or (g["mode"].nunique() == 1 and g["cause"].nunique() == 1):
            r = g.iloc[0]; rows.append((it, r["mode"], r["cause"], r["actions"]))
        else:
            adj.append(it)
            # majority if one exists, else leave for adjudication
            m = g["mode"].mode(); c = g["cause"].mode()
            if len(m) == 1 and len(c) == 1: rows.append((it, m.iat[0], c.iat[0], g["actions"].iat[0]))
    gold = pd.DataFrame(rows, columns=["item", "mode", "cause", "actions"]).set_index("item")
    if os.path.exists(a.adjudicated):
        A = pd.read_csv(a.adjudicated).set_index("item")
        gold.update(A[["mode", "cause"]])
    pd.Series(adj, name="item").to_csv(os.path.join(a.out, "needs_adjudication.csv"), index=False)
    # agreement on multiply-labelled items
    from sklearn.metrics import cohen_kappa_score
    multi = L.groupby("item").filter(lambda g: len(g) >= 2).groupby("item").head(2)
    if len(multi) >= 20:
        p = multi.groupby("item").agg(list)
        for col in ["mode", "cause"]:
            x = [v[0] for v in p[col]]; y = [v[1] for v in p[col]]
            print(f"agreement {col}: {np.mean(np.array(x) == np.array(y)):.3f}  kappa {cohen_kappa_score(x, y):.3f}  (n={len(x)})")
    print(f"labels: {len(L)}  gold items: {len(gold)}  disagreements: {len(adj)}")
D = items.join(gold, how="inner")
D = D[~D["mode"].isin(["UNCLEAR"])]
print("gold set size:", len(D))

# ---------- methods ----------
def m_tfidf():
    return make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         LogisticRegression(max_iter=3000, C=10, class_weight="balanced"))
_emb_cache = {}
def embed(model_id, texts):
    from sentence_transformers import SentenceTransformer
    key = (model_id, len(texts), hash(tuple(texts)))
    if key not in _emb_cache:
        m = SentenceTransformer(model_id, device="cpu")
        _emb_cache[key] = m.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return _emb_cache[key]
def fuzzy_predict(tr_text, tr_y, te_text):
    from rapidfuzz import process, fuzz
    tr_text = list(tr_text); tr_y = list(tr_y)
    return [tr_y[process.extractOne(t, tr_text, scorer=fuzz.token_set_ratio)[2]] for t in te_text]

def score(y, p, name, task, slice_mask=None):
    r = dict(method=name, task=task, n=len(y), acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro", zero_division=0))
    if slice_mask is not None and slice_mask.sum() >= 5:
        r["no_fault_acc"] = accuracy_score(np.array(y)[slice_mask], np.array(p)[slice_mask]); r["no_fault_n"] = int(slice_mask.sum())
    return r

def finetune(tr_text, tr_y, te_text, classes, pre_text=None, pre_y=None, epochs=6, model_id="Davlan/afro-xlmr-small"):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    torch.manual_seed(13); torch.set_num_threads(os.cpu_count() or 4)
    idx = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=len(classes))
    # Freeze the word-embedding matrix (most of the params): fits 8 GB RAM and suits small data.
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    model.gradient_checkpointing_enable()          # trade compute for activation memory on small-RAM CPUs
    def run(texts, ys, ep, lr):
        enc = tok(list(texts), truncation=True, max_length=a.maxlen, padding="longest", return_tensors="pt")
        y = torch.tensor([idx[v] for v in ys])
        ds = list(zip(enc["input_ids"], enc["attention_mask"], y))
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.01)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * ep * len(dl)), ep * len(dl))
        model.train()
        for e in range(ep):
            t0, tot = time.time(), 0.0
            for ii, am, yy in dl:
                loss = model(input_ids=ii, attention_mask=am, labels=yy).loss
                loss.backward(); opt.step(); sch.step(); opt.zero_grad(); tot += loss.item()
            print(f"    epoch {e+1}/{ep} loss {tot/len(dl):.3f} ({time.time()-t0:.0f}s)", flush=True)
    if pre_text is not None:
        print("  silver pre-training on", len(pre_text), "records", flush=True)
        run(pre_text, pre_y, 2, 5e-5)
    run(tr_text, tr_y, epochs, 5e-5)
    model.eval(); preds = []
    enc = tok(list(te_text), truncation=True, max_length=a.maxlen, padding=True, return_tensors="pt")
    with torch.no_grad():
        for s in range(0, len(te_text), 32):
            lo = model(input_ids=enc["input_ids"][s:s+32], attention_mask=enc["attention_mask"][s:s+32]).logits
            preds += [classes[i] for i in lo.argmax(-1).tolist()]
    return preds

# ---------- run ----------
results = []
tasks = ["mode"] + ([] if a.dry_run else ["cause"])
# one test set for every task: the stratified failure-mode split (as in 06_export_colab.py)
_y = D["mode"].astype(str); _vc = _y.value_counts(); _ok = _y.isin(_vc[_vc >= 2].index)   # stratification needs >= 2
tr_m, te_m = train_test_split(D.index[_ok], test_size=0.3, random_state=13, stratify=_y[_ok])
for task in tasks:
    y = D[task].astype(str)
    if task == "cause": y = y[y != "OTHER_CAUSE"]          # catch-all, not a target (as in 06_export_colab.py)
    tr = y.index.intersection(tr_m)
    seen = set(y[tr])
    te = pd.Index([i for i in y.index.intersection(te_m) if y[i] in seen])
    Dt, yt = D.loc[tr.append(te)], y[tr.append(te)]
    Xtr, Xte, ytr, yte = Dt.loc[tr, "text"], Dt.loc[te, "text"], yt[tr], yt[te]
    nofault = Dt.loc[te, "fault"].isna().values
    print(f"\n== task {task}: train {len(tr)}  test {len(te)}  classes {yt.nunique()}")
    if task == "mode":
        results.append(score(yte, Dt.loc[te, "silver_mode"].astype(str), "keyword_rules", task, nofault))
    results.append(score(yte, [ytr.mode().iat[0]] * len(yte), "majority", task, nofault))
    t = time.time(); results.append(score(yte, fuzzy_predict(Xtr, ytr, Xte), "fuzzy_nn", task, nofault)); print("  fuzzy", f"{time.time()-t:.1f}s")
    t = time.time(); p = m_tfidf().fit(Xtr, ytr).predict(Xte); results.append(score(yte, p, "tfidf_lr", task, nofault)); print("  tfidf", f"{time.time()-t:.1f}s")
    for mid, nm in [("BAAI/bge-small-en-v1.5", "bge_small_lr"), ("sentence-transformers/all-MiniLM-L6-v2", "minilm_lr")]:
        if nm in a.skip.split(","): continue
        t = time.time(); E = embed(mid, tuple(Dt["text"])); pos = {k: i for i, k in enumerate(Dt.index)}
        clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced").fit(E[[pos[i] for i in tr]], ytr)
        results.append(score(yte, clf.predict(E[[pos[i] for i in te]]), nm, task, nofault)); print(" ", nm, f"{time.time()-t:.1f}s")
    if a.finetune:
        classes = sorted(yt.unique())
        t = time.time(); p = finetune(Xtr, ytr, Xte, classes, epochs=a.epochs)
        results.append(score(yte, p, "afroxlmr_small_ft", task, nofault)); print("  afroxlmr fine-tune", f"{time.time()-t:.0f}s")
        if a.silver_pretrain and task == "mode":
            ev = pd.read_csv(a.events, low_memory=False)
            ev = ev[(ev.is_event == True) & (ev.fault_anon.notna() | ev.root_cause_anon.notna())]
            ev["text"] = [" | ".join(f"{k}: {str(v).lower()}" for k, v in (("fault", f), ("cause", c), ("fix", s)) if isinstance(v, str))
                          for f, c, s in zip(ev.fault_anon, ev.root_cause_anon, ev.solution_anon)]
            ev = ev.drop_duplicates("text"); ev = ev[~ev.text.isin(set(Xte))]          # never pre-train on test texts
            ev = ev[ev.silver_mode.isin(classes)]
            t = time.time(); p = finetune(Xtr, ytr, Xte, classes, pre_text=ev.text, pre_y=ev.silver_mode, epochs=a.epochs)
            results.append(score(yte, p, "afroxlmr_small_silver+ft", task, nofault)); print("  silver+ft", f"{time.time()-t:.0f}s")
    # 5-fold CV check for the cheap methods
    skf = StratifiedKFold(5, shuffle=True, random_state=13)
    f1s = [f1_score(yt.iloc[b], m_tfidf().fit(Dt.text.iloc[a_], yt.iloc[a_]).predict(Dt.text.iloc[b]), average="macro", zero_division=0)
           for a_, b in skf.split(Dt.text, yt)]
    print(f"  tfidf 5-fold macro-F1 {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}")

# multi-label repair actions
if not a.dry_run:
    A_ = D.dropna(subset=["actions"]).copy()
    A_["acts"] = A_["actions"].astype(str).str.split("|")
    mlb = MultiLabelBinarizer(); Y = mlb.fit_transform(A_.acts)
    tr, te = np.flatnonzero(~A_.index.isin(te_m)), np.flatnonzero(A_.index.isin(te_m))   # same test records
    clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                        OneVsRestClassifier(LogisticRegression(max_iter=3000, C=10, class_weight="balanced")))
    clf.fit(A_.text.iloc[tr], Y[tr]); P = clf.predict(A_.text.iloc[te])
    results.append(dict(method="tfidf_lr", task="actions", n=len(te), micro_f1=f1_score(Y[te], P, average="micro", zero_division=0),
                        macro_f1=f1_score(Y[te], P, average="macro", zero_division=0)))

R = pd.DataFrame(results)
R.to_csv(os.path.join(a.out, f"benchmark_{tag}.csv"), index=False)
pd.set_option("display.width", 200)
print("\n", R.round(3).to_string(index=False))
