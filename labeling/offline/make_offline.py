"""Offline labelling sheets for the blind test set, from the labelling app's queue and option lists.

Writes (plant text: gitignored, share only with the labellers):
  first_annotator_remaining.csv / .xlsx  queue records the first annotator has not labelled yet
  second_annotator_150.csv / .xlsx       the 150 double-labelled records (flag "ov" in items.json)
Each file holds only the record text and empty label columns: no model or other-labeller labels.
The CSV lists the options in columns to the right; the .xlsx has drop-down lists and a Guide sheet.
Defaults match the app: empty cause -> NOT_STATED, empty fix -> NONE_STATED.
Bring labels back with import_offline.py.

  python labeling/offline/make_offline.py --done <labels.csv> [--labeller <uid>]
--done: any CSV with an item column (e.g. the app's "Copy all labels as CSV"); with --labeller, only that
labeller's rows count as done.
"""
import argparse, html, json, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "..", "test_app")


def options():
    s = open(os.path.join(APP, "index.html"), encoding="utf-8").read()
    get = lambda n: json.loads(re.search(rf"const {n} = (\[.*?\]);", s, re.S).group(1))
    modes = [(c, n, w) for _, c, n, w in get("MODES")]
    causes = [tuple(x) for x in get("CAUSES")]
    acts = [tuple(x) for x in get("ACTS")]
    comps = [(f"C{i:02d}", n, "") for i, n in enumerate([c for c in get("COMPS") if c], 1)]
    block = re.search(r"<summary>Rules of thumb</summary>(.*?)</details>", s, re.S).group(1)
    rules = [html.unescape(re.sub("<[^>]+>", "", r)).strip() for r in re.findall(r"<li>(.*?)</li>", block, re.S)]
    return dict(mode=modes, cause=causes, action=acts, component=comps), rules


def blank(v):
    return v is None or str(v).strip() in ("", "None", "nan")


HOW = ["HOW TO FILL: one row per record. MODE and CAUSE: one code each. ACTION_1-3: up to three codes. "
       "COMPONENT: its C-code. HARD: 1 if the record is hard or ambiguous. NOTE: required for OTHER and OTHER_CAUSE.",
       "Type the code (the part before the dot) from the option columns, e.g. FILM_TRACKING or C05.",
       "Do not sort or reorder the rows, and do not edit the id column.",
       "Label on your own: no model output, no asking the other labeller."]
LABEL_COLS = ["MODE", "CAUSE", "ACTION_1", "ACTION_2", "ACTION_3", "COMPONENT", "HARD", "NOTE"]


def frame(items):
    rows = []
    for d in items:
        rows.append(dict(id=d["id"], line=d.get("line", ""), machine=d.get("machine", ""),
                         downtime_min=d.get("downtime", ""),
                         fault="" if blank(d.get("fault")) else d["fault"],
                         cause_text="" if blank(d.get("cause")) else d["cause"],
                         fix_text="" if blank(d.get("fix")) else d["fix"],
                         MODE="", CAUSE="NOT_STATED" if blank(d.get("cause")) else "",
                         ACTION_1="NONE_STATED" if blank(d.get("fix")) else "",
                         ACTION_2="", ACTION_3="", COMPONENT="", HARD="", NOTE=""))
    return pd.DataFrame(rows)


def write_csv(df, opts, rules, path):
    out = df.copy()
    side = {"": [],
            "MODE OPTIONS": [f"{c} · {n} — {w}" for c, n, w in opts["mode"]],
            "CAUSE OPTIONS": [f"{c} · {n} — {w}" for c, n, w in opts["cause"]],
            "ACTION OPTIONS": [f"{c} · {n} — {w}" for c, n, w in opts["action"]],
            "COMPONENT OPTIONS": [f"{c} · {n}" for c, n, _ in opts["component"]],
            "HOW TO FILL AND RULES OF THUMB": HOW + rules}
    n = max(len(out), max(len(v) for v in side.values()))
    out = out.reindex(range(n)).fillna("")
    for k, v in side.items():
        out[k if k else " "] = v + [""] * (n - len(v))
    out.to_csv(path, index=False, encoding="utf-8-sig")


def write_xlsx(df, opts, rules, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook(); ws = wb.active; ws.title = "Label"
    ws.append(list(df.columns))
    shown = {k: {c: f"{c} · {n}" for c, n, _ in v} for k, v in opts.items()}
    for r in df.itertuples(index=False):
        r = r._asdict()
        r["CAUSE"] = shown["cause"].get(r["CAUSE"], r["CAUSE"])
        r["ACTION_1"] = shown["action"].get(r["ACTION_1"], r["ACTION_1"])
        ws.append(list(r.values()))
    # option lists on their own sheet; drop-downs point at them
    op = wb.create_sheet("Options")
    cols = {"mode": "A", "cause": "B", "action": "C", "component": "D"}
    for k, col in cols.items():
        op[f"{col}1"] = k.upper(); op[f"{col}1"].font = Font(bold=True)
        for i, (c, n, _) in enumerate(opts[k], 2):
            op[f"{col}{i}"] = f"{c} · {n}"
        op.column_dimensions[col].width = 48
    last = len(df) + 1
    targets = {"MODE": "mode", "CAUSE": "cause", "ACTION_1": "action", "ACTION_2": "action",
               "ACTION_3": "action", "COMPONENT": "component"}
    for name, k in targets.items():
        j = df.columns.get_loc(name) + 1; L = ws.cell(1, j).column_letter
        dv = DataValidation(type="list", formula1=f"=Options!${cols[k]}$2:${cols[k]}${len(opts[k]) + 1}",
                            allow_blank=True, showErrorMessage=True, errorTitle="Not an option",
                            error="Pick a value from the list.")
        ws.add_data_validation(dv); dv.add(f"{L}2:{L}{last}")
    hard = DataValidation(type="list", formula1='"1"', allow_blank=True)
    ws.add_data_validation(hard); L = ws.cell(1, df.columns.get_loc("HARD") + 1).column_letter
    hard.add(f"{L}2:{L}{last}")
    widths = dict(id=7, line=5, machine=8, downtime_min=9, fault=30, cause_text=34, fix_text=40, MODE=30,
                  CAUSE=30, ACTION_1=20, ACTION_2=20, ACTION_3=20, COMPONENT=30, HARD=6, NOTE=30)
    fill = PatternFill("solid", fgColor="FFF4CC")
    for j, c in enumerate(df.columns, 1):
        L = ws.cell(1, j).column_letter
        ws.column_dimensions[L].width = widths.get(c, 12)
        ws.cell(1, j).font = Font(bold=True)
        if c in LABEL_COLS: ws.cell(1, j).fill = fill
    for row in ws.iter_rows(min_row=2):
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "H2"
    # guide: how to fill, rules, and what each option means
    g = wb.create_sheet("Guide", 0); g.column_dimensions["A"].width = 30; g.column_dimensions["B"].width = 110
    g.append(["Breakdown log labelling: offline sheet"]); g["A1"].font = Font(bold=True, size=13)
    for h in ["Fill the yellow columns on the Label sheet. Click a cell to get its drop-down list.",
              "HARD: put 1 if the record is hard or ambiguous. NOTE: required when you pick OTHER or OTHER_CAUSE.",
              HOW[2], HOW[3]]:
        g.append([h])
    g.append([]); g.append(["Rules of thumb"]); g.cell(g.max_row, 1).font = Font(bold=True)
    for r in rules: g.append(["", r])
    for k in ("mode", "cause", "action"):
        g.append([]); g.append([f"{k.capitalize()} options"]); g.cell(g.max_row, 1).font = Font(bold=True)
        for c, n, w in opts[k]: g.append([f"{c} · {n}", w])
    for row in g.iter_rows():
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--done", required=True)
    ap.add_argument("--labeller", default=None)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    opts, rules = options()
    items = json.load(open(os.path.join(APP, "items.json"), encoding="utf-8"))
    D = pd.read_csv(a.done, dtype=str)
    if a.labeller: D = D[D.labeller == a.labeller]
    done = set(D["item"])
    first = [d for d in items if d["id"] not in done]
    second = [d for d in items if d.get("ov")]
    for name, sub in (("first_annotator_remaining", first), ("second_annotator_150", second)):
        df = frame(sub)
        write_csv(df, opts, rules, os.path.join(a.out, name + ".csv"))
        write_xlsx(df, opts, rules, os.path.join(a.out, name + ".xlsx"))
        print(f"{name}: {len(df)} records")
    print(f"queue {len(items)}, already labelled by the first annotator {len(done & {d['id'] for d in items})}")
