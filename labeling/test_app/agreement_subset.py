"""Mark the agreement subset: a random 150 of the labelling-app records (decided 15 Dec 2026).

The first annotator labels every record; the second labels only these 150, on which we report
human-human agreement. Sets "ov" (double-labelled) on the 150 and clears it on the rest, in
labeling/test_app/items.json (local only). Seeded, so rerunning gives the same 150.

  python labeling/test_app/agreement_subset.py
"""
import json
import numpy as np

N, SEED = 150, 2026
P = "labeling/test_app/items.json"
items = json.load(open(P, encoding="utf-8"))
ids = sorted(i["id"] for i in items)
pick = set(np.random.default_rng(SEED).choice(ids, size=N, replace=False))
for i in items:
    i["ov"] = i["id"] in pick
json.dump(items, open(P, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(items)} records, {len(pick)} in the agreement subset")
