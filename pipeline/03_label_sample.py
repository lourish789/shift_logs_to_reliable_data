"""Draw the stratified, anonymised annotation sample.

usage: python 03_label_sample.py <events_clean.csv> <out_dir> [n=1500] [n_overlap=300]
writes:
  label_items.json          what annotators see (anonymised, no dates, no technicians, no silver label)
  label_items_PRIVATE.csv   item -> silver label + source row keys (for evaluation; keep private)
"""
import sys, json, os, re
import numpy as np, pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
N_OV = int(sys.argv[4]) if len(sys.argv) > 4 else 300
rng = np.random.default_rng(2026)

d = pd.read_csv(SRC, low_memory=False)
d["row_id"] = np.arange(len(d))
e = d[(d.is_event == True) & (d.fault.notna() | d.root_cause.notna())].copy()
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip() if pd.notna(s) else ""
e["key"] = e.fault.map(norm) + " | " + e.root_cause.map(norm) + " | " + e.solution.map(norm)
g = e.groupby("key")
u = g.first().reset_index()
u["freq"] = g.size().values
u["row_ids"] = g.row_id.apply(lambda s: " ".join(map(str, s))).values
print("events with text:", len(e), " unique text triples:", len(u))

# allocation: floor per class + remainder proportional to event frequency
cls = u.groupby("silver_mode").freq.sum().sort_values(ascending=False)
floor = 30
alloc = {c: min(floor, (u.silver_mode == c).sum()) for c in cls.index}
rest = N - sum(alloc.values())
share = (cls / cls.sum() * rest).round().astype(int)
for c in cls.index:
    alloc[c] = min(alloc[c] + share[c], (u.silver_mode == c).sum())
picked = []
for c, k in alloc.items():
    pool = u[u.silver_mode == c]
    w = np.sqrt(pool.freq.values); w = w / w.sum()          # favour common phrasings, keep long tail
    idx = rng.choice(pool.index.values, size=k, replace=False, p=w)
    picked.extend(idx)
s = u.loc[picked].sample(frac=1, random_state=7).reset_index(drop=True)
s = s.head(N)
s["item_id"] = [f"i{n:04d}" for n in range(1, len(s) + 1)]
ov = set(s.groupby("silver_mode", group_keys=False).apply(lambda x: x.sample(frac=N_OV / len(s), random_state=11)).item_id)
s["overlap"] = s.item_id.isin(ov)

def txt(v):
    return None if pd.isna(v) else str(v)
items = [{"id": r.item_id, "line": txt(r.line_code), "machine": (f"M{r.machine_id}" if pd.notna(r.machine_id) else None),
          "downtime": (None if pd.isna(r.downtime_min) else round(float(r.downtime_min))),
          "fault": txt(r.fault_anon), "cause": txt(r.root_cause_anon), "fix": txt(r.solution_anon),
          "ov": bool(r.overlap)} for r in s.itertuples()]
with open(os.path.join(OUT, "label_items.json"), "w", encoding="utf-8") as f:
    json.dump(items, f, ensure_ascii=False, separators=(",", ":"))
s[["item_id", "overlap", "silver_mode", "freq", "row_ids", "key"]].to_csv(os.path.join(OUT, "label_items_PRIVATE.csv"), index=False)
print("items:", len(items), " overlap:", s.overlap.sum(), " json KB:", os.path.getsize(os.path.join(OUT, "label_items.json")) // 1024)
print(s.silver_mode.value_counts().to_string())
print("missing fault label:", s.fault.isna().sum())
