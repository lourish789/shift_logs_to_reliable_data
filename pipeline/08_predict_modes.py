"""Label every event with a trained normaliser, for the forecasting study (RQ3).

Trains TF-IDF + logistic regression (the CPU model from 05_benchmark.py) on all gold failure-mode labels,
predicts a mode for every event with text, and writes data/events_pred.csv = events_clean.csv + pred_mode.
Then: python pipeline/04_forecast.py data/events_pred.csv results pred_mode

  python pipeline/08_predict_modes.py [--labels labeling/labels_claude.csv]
"""
import argparse, json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="labeling/label_items.json")
ap.add_argument("--labels", default="labeling/labels_claude.csv")
ap.add_argument("--events", default="data/events_clean.csv")
ap.add_argument("--out", default="data/events_pred.csv")
a = ap.parse_args()

def text_of(f, c, s):  # same format as 05_benchmark.py / 06_export_colab.py
    return " | ".join(f"{k}: {str(v).lower()}" for k, v in (("fault", f), ("cause", c), ("fix", s)) if isinstance(v, str))

items = pd.DataFrame(json.load(open(a.items, encoding="utf-8"))).set_index("id")
items["text"] = [text_of(r.fault, r.cause, r.fix) for r in items.itertuples()]
L = pd.read_csv(a.labels)
gold = L.groupby("item")["mode"].agg(lambda s: s.mode().iat[0] if len(s.mode()) == 1 else None).dropna()
gold = gold[gold != "UNCLEAR"]
D = items.join(gold.rename("mode"), how="inner")

clf = make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                    LogisticRegression(max_iter=3000, C=10, class_weight="balanced")).fit(D.text, D["mode"])

ev = pd.read_csv(a.events, low_memory=False)
txt = [text_of(f, c, s) for f, c, s in zip(ev.fault_anon, ev.root_cause_anon, ev.solution_anon)]
has = [bool(t) for t in txt]
ev["pred_mode"] = None
ev.loc[has, "pred_mode"] = clf.predict([t for t, h in zip(txt, has) if h])
ev.to_csv(a.out, index=False)
e = ev[ev.is_event == True]
print(f"trained on {len(D)} gold records; labelled {sum(has)} rows -> {a.out}")
print("agreement with keyword rules on events with text:",
      round((e.pred_mode == e.silver_mode)[e.pred_mode.notna()].mean(), 3))
