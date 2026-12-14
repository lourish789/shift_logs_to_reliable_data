"""Take near-repeated test records out of the human labelling queue (Dec 14).

A test record counts as a repeat of another record when the whole text is >= 95% similar and the fault
field >= 90% similar (rapidfuzz ratio on lower-cased letters), so it differs only by spelling, spacing or
a few words. One changed fault word ("knife" vs "jamming") usually changes the label, hence the second test.

  train_repeat  repeats a labelled training record: gets that record's label (pre-filled, LLM source),
                leaves the queue, and is left out of scoring (near-duplicate of a training record = leakage).
  test_twin     repeats another test record: humans label the other one; 09_human_eval.py copies it.

Writes labeling/test_app/repeats.csv and rewrites labeling/test_app/items.json without these records.
"""
import json, re
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process

WHOLE, FAULT = 95, 90
B = pd.read_csv("data/colab_bundle.csv"); G = B[B.set == "gold"].set_index("item")
L = pd.read_csv("labeling/labels_claude_v1.csv").set_index("item")
key = lambda t: " ".join(re.sub(r"[^a-z ]+", " ", str(t).lower()).split()) if isinstance(t, str) else ""
G["k"], G["kf"] = G.text.map(key), G.text_fault.map(key)
tr, te = G[G.split_mode == "train"], G[G.split_mode == "test"]

def is_repeat(a, b):
    return fuzz.ratio(G.k[a], G.k[b]) >= WHOLE and fuzz.ratio(G.kf[a], G.kf[b]) >= FAULT

rows = []
# 1. repeats of a training record
trk = list(tr.k)
for it in te.index:
    best = process.extractOne(G.k[it], trk, scorer=fuzz.ratio)
    src = tr.index[best[2]]
    if is_repeat(it, src):
        rows.append(dict(item=it, kind="train_repeat", source=src, similarity=round(best[1], 1),
                         **{c: L.at[src, c] for c in ["mode", "cause", "actions", "component"]}))
done = {r["item"] for r in rows}
# 2. twins inside the test set: keep the first of each group in the queue
rest = [i for i in te.index if i not in done]
M = process.cdist([G.k[i] for i in rest], [G.k[i] for i in rest], scorer=fuzz.ratio)
kept = []
for j, it in enumerate(rest):
    src = next((rest[i] for i in range(j) if rest[i] in kept and M[j, i] >= WHOLE and is_repeat(it, rest[i])), None)
    if src: rows.append(dict(item=it, kind="test_twin", source=src, similarity=round(M[j, rest.index(src)], 1)))
    else: kept.append(it)

R = pd.DataFrame(rows)
R.to_csv("labeling/test_app/repeats.csv", index=False)
items = json.load(open("labeling/test_app/items.json", encoding="utf-8"))
drop = set(R.item)
items = [i for i in items if i["id"] not in drop]
json.dump(items, open("labeling/test_app/items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(R.kind.value_counts().to_string(), f"\nrecords left for humans: {len(items)} of {len(te)}")
