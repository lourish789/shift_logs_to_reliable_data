"""Bring a filled offline sheet (make_offline.py) back as labels in the app's CSV format.

Accepts the .csv or the .xlsx. Codes may be typed bare (FILM_TRACKING, C05) or as picked from the
drop-down ("FILM_TRACKING · Film tracking..."). Rows with an empty MODE are taken as not labelled yet.
Rows with an unknown code, or OTHER / OTHER_CAUSE without a note, are listed and left out.
The labeller id should be the one the person has in the app (shown in the app's team table export),
so their app and offline labels merge; if a record is labelled in both, the offline one (later) wins.

  python labeling/offline/import_offline.py <filled.csv|xlsx> --labeller <id> [--append labeling/labels_human.csv]
Without --append it writes <filled>_labels.csv next to the input.
"""
import argparse, os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_offline import options

ap = argparse.ArgumentParser()
ap.add_argument("sheet")
ap.add_argument("--labeller", required=True)
ap.add_argument("--append", default=None)
a = ap.parse_args()

opts, _ = options()
codes = {k: {c for c, _, _ in v} for k, v in opts.items()}
comp_name = {c: n for c, n, _ in opts["component"]}
comp_by_name = {n.lower(): n for n in comp_name.values()}

S = (pd.read_excel(a.sheet, sheet_name="Label", dtype=str) if a.sheet.lower().endswith(".xlsx")
     else pd.read_csv(a.sheet, dtype=str, encoding="utf-8-sig"))
S = S.fillna("")
S = S[S["id"].str.match(r"^i\d+$")]
code = lambda v: str(v).split("·")[0].strip()

rows, bad, now = [], [], int(time.time() * 1000)
for r in S.itertuples(index=False):
    r = r._asdict()
    if not code(r["MODE"]): continue
    m, c = code(r["MODE"]), code(r["CAUSE"])
    acts = [code(r[k]) for k in ("ACTION_1", "ACTION_2", "ACTION_3") if code(r[k])] or ["NONE_STATED"]
    comp = code(r["COMPONENT"])
    comp = comp_name.get(comp.upper(), comp_by_name.get(comp.lower(), "")) if comp else ""
    note = str(r["NOTE"]).strip()
    why = []
    if m not in codes["mode"]: why.append(f"mode {m!r}")
    if c not in codes["cause"]: why.append(f"cause {c!r}")
    why += [f"action {x!r}" for x in acts if x not in codes["action"]]
    if not comp: why.append(f"component {r['COMPONENT']!r}")
    if (m == "OTHER" or c == "OTHER_CAUSE") and len(note) < 3: why.append("OTHER needs a note")
    if why: bad.append((r["id"], "; ".join(why))); continue
    rows.append(dict(item=r["id"], labeller=a.labeller, mode=m, cause=c, actions="|".join(dict.fromkeys(acts)),
                     component=comp, unclear=1 if str(r["HARD"]).strip() in ("1", "1.0", "x", "X") else 0,
                     note=note, ms="", at=now))

out = pd.DataFrame(rows, columns=["item", "labeller", "mode", "cause", "actions", "component", "unclear", "note", "ms", "at"])
print(f"{len(out)} labels read from {len(S)} rows; {len(bad)} rows need fixing")
for i, w in bad: print(f"  {i}: {w}")
if a.append:
    old = pd.read_csv(a.append, dtype=str) if os.path.exists(a.append) else None
    (pd.concat([old, out.astype(str)]) if old is not None else out).to_csv(a.append, index=False)
    print(f"appended to {a.append}")
else:
    p = os.path.splitext(a.sheet)[0] + "_labels.csv"
    out.to_csv(p, index=False); print(f"wrote {p}")
