"""Consolidate all MTTR workbooks into one deduplicated event table.
usage: python consolidate.py <data_dir or .zip> <out_csv>

Two layout faults in the 2025 workbooks are repaired (found 15 Dec 2026):
  * March 2025: the fault text sits in a column headed JOB ID (no FAULT DESCRIPTION column).
    If a sheet has no fault column and its JOB ID values are mostly text, JOB ID is read as the fault.
  * Late April 2025: rows pasted in the newer layout (..., EFFICIENCY, FAULT, ROOT CAUSE, SOLUTION, RESOLVED)
    under the older header (..., ROOT CAUSE, FAULT AND SOLUTION, EFFICIENCY, FAULT RESOLVED). A row with no
    fault, a number under ROOT CAUSE and text under EFFICIENCY is read in the newer layout.
"""
import sys, os, re, io, datetime as dt, warnings, zipfile
warnings.filterwarnings("ignore")
import openpyxl
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
FIELDS = {
    "shift": [r"^SHIFT", r"^SFT$", r"^N[AB]$", r"SHIFT", r"^WK\d", r"^WK ", r"JANUARY|OCTOBER|NOVEMBER|DECEMBER|SEPT|MAY WK"],
    "date": [r"^DATE$", r"^START DATE$"],
    "factory": [r"^FACTORY"],
    "machine": [r"A?CHINE"],
    "downtime": [r"DOWNTI"],
    "technician": [r"^TECHNICIAN"],
    "efficiency": [r"^EFFICIENCY"],
    "fault": [r"FAULT DESCRIPTION", r"JOB DISCRIPTION"],
    "root_cause": [r"^ROOT CAUSE$"],
    "solution": [r"^SOLUTION$", r"FAULT AND SOLUTION"],
    "resolved": [r"FAULT RESOLVED"],
    "spares": [r"^SPARE"],
    "preventive": [r"PREVENTIVE"],
    "job_id": [r"^JOB ID$"],
}

def norm(v):
    return re.sub(r"\s+", " ", str(v).replace("\xa0", " ")).strip().upper() if v is not None else ""

def map_header(row):
    hdr = [norm(v) for v in row]
    j = " ".join(hdr)
    if "DATE" not in j or not re.search(r"A?CHINE", j) or "DOWNTI" not in j:
        return None
    m = {}
    for f, pats in FIELDS.items():
        for pat in pats:
            for i, h in enumerate(hdr):
                if h and re.search(pat, h) and i not in m.values():
                    m[f] = i; break
            if f in m: break
    # first column is the shift column in nearly every sheet
    if "shift" not in m and hdr and "DATE" not in hdr[0]:
        m["shift"] = 0
    return m if {"date", "machine", "downtime"} <= m.keys() else None

def to_date(v):
    if isinstance(v, dt.datetime): return v.date()
    if isinstance(v, dt.date): return v
    if isinstance(v, (int, float)) and 40000 < v < 50000:
        return (dt.datetime(1899, 12, 30) + dt.timedelta(days=float(v))).date()
    return None

def iter_sheets(path, data=None):
    # data: the workbook's bytes when it is read from inside a zip archive
    src = io.BytesIO(data) if data is not None else path
    if data is not None:
        is_zip = data[:2] == b"PK"
    else:
        with open(path, "rb") as fh:
            is_zip = fh.read(2) == b"PK"
    binary = path.endswith(".xlsb") or (is_zip and "xl/workbook.bin" in zipfile.ZipFile(src).namelist())
    if binary:
        from pyxlsb import open_workbook
        tmp = None
        if data is not None:  # pyxlsb needs a file on disk: write a temporary copy, removed afterwards
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".xlsb"); os.write(fd, data); os.close(fd)
        try:
            with open_workbook(tmp or path) as wb:
                for name in wb.sheets:
                    with wb.get_sheet(name) as sh:
                        def rows(sh=sh):
                            for r in sh.rows():
                                yield [c.v for c in r[:24]]
                        yield name, rows()
        finally:
            if tmp: os.remove(tmp)
    else:
        wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
        for ws in wb.worksheets:
            yield ws.title, ws.iter_rows(values_only=True, max_col=24)

def blank(v):
    return v is None or str(v).strip() in ("", "None", "nan")

def is_num(v):
    if isinstance(v, (int, float)): return True
    return bool(re.fullmatch(r"\s*\d+(\.\d+)?\s*%?\s*", str(v))) if v is not None else False

def is_text(v):
    return not blank(v) and not is_num(v) and bool(re.search(r"[A-Za-z]{3}", str(v)))

def shifted(rec):
    # newer column order pasted under the older header (late April 2025)
    return (blank(rec.get("fault")) and is_num(rec.get("root_cause")) and is_text(rec.get("efficiency"))
            and not blank(rec.get("solution")))

def shifted_loose(rec):
    # same layout, row with a fault but no cause or fix: efficiency (or nothing) under ROOT CAUSE, empty EFFICIENCY
    return (blank(rec.get("fault")) and (blank(rec.get("root_cause")) or is_num(rec.get("root_cause")))
            and blank(rec.get("efficiency")) and is_text(rec.get("solution")))

def unshift(rec, row, m):
    get = lambda c: row[c] if c < len(row) else None
    r0 = m["resolved"]
    rec.update(efficiency=rec["root_cause"], fault=rec["solution"], root_cause=get(m["efficiency"]),
               solution=get(r0), resolved=get(r0 + 1), spares=get(r0 + 2) if "spares" in m else rec.get("spares"))

if D.lower().endswith(".zip"):
    Z = zipfile.ZipFile(D)
    members = {os.path.basename(n): n for n in Z.namelist() if not n.startswith("__MACOSX/") and not n.endswith("/")}
    read = lambda f: Z.read(members[f])
else:
    members = {f: f for f in os.listdir(D)}
    read = lambda f: None

records, repairs = [], {"job_id_as_fault": 0, "shifted_rows": 0}
for f in sorted(members):
    if f.startswith("~$") or not f.lower().endswith((".xlsx", ".xlsb")): continue
    if f.endswith("xlsb.xlsb"):  # duplicate of the January xlsx; skip (disk space)
        continue
    p = os.path.join(D, f)
    try:
        for sname, rows in iter_sheets(p, read(f)):
            if "BREAKDOWN REPORT" in sname.upper() or "TOP 5" in sname.upper():
                continue
            m, recs, raw = None, [], []
            for i, row in enumerate(rows):
                row = list(row) if row else []
                if m is None:
                    if i > 4: break
                    m = map_header(row); continue
                d = to_date(row[m["date"]]) if m["date"] < len(row) else None
                if d is None:
                    continue
                rec = {k: (row[c] if c < len(row) else None) for k, c in m.items()}
                rec["date"] = d; rec["src_file"] = f; rec["src_sheet"] = sname
                recs.append(rec); raw.append(row)
            if m is not None and {"root_cause", "solution", "efficiency", "resolved"} <= m.keys():
                strict = [shifted(r) for r in recs]
                days = pd.Series([r["date"] for r, s in zip(recs, strict) if s]).value_counts()
                days = days[days >= 5]
                start = days.index.min() if len(days) else None    # first day of the pasted newer layout
                for r, row, s in zip(recs, raw, strict):
                    if s or (start is not None and r["date"] >= start and shifted_loose(r)):
                        unshift(r, row, m); repairs["shifted_rows"] += 1
            if m is not None and "fault" not in m and "job_id" in m and recs:
                filled = [r["job_id"] for r in recs if not blank(r["job_id"])]
                if filled and sum(is_text(v) for v in filled) / len(filled) >= 0.5:
                    for r in recs:
                        r["fault"] = r.pop("job_id")
                    repairs["job_id_as_fault"] += len(recs)
            records.extend(recs)
            if recs: print(f"  {f[:40]:40s} | {sname[:32]:32s} | {len(recs)}", flush=True)
    except Exception as e:
        print("ERROR", f, e, flush=True)

df = pd.DataFrame(records)
df["src"] = df.src_file + "::" + df.src_sheet
# per-date best source: the sheet with the most rows for that date; ties -> prefer RAW/DATA over >60
cnt = df.groupby(["date", "src"]).size().rename("n").reset_index()
cnt["is60"] = cnt.src.str.contains(">60")
cnt = cnt.sort_values(["date", "is60", "n"], ascending=[True, True, False])
best = cnt.groupby("date").head(1)[["date", "src"]]
out = df.merge(best, on=["date", "src"])
for c in ["machine", "technician", "fault", "factory", "shift", "root_cause", "solution", "resolved", "spares", "preventive"]:
    if c in out: out[c] = out[c].map(lambda v: re.sub(r"\s+", " ", str(v)).strip() if v is not None and str(v).strip() not in ("", "None", "nan") else None)
out["downtime"] = pd.to_numeric(out.downtime, errors="coerce")
out["efficiency"] = pd.to_numeric(out.efficiency, errors="coerce")
out = out.drop(columns=["src_file", "src_sheet"]).sort_values(["date", "factory", "machine"])
out.to_csv(OUT, index=False)
print("\nrows:", len(out), "dates:", out.date.nunique(), "range:", out.date.min(), "->", out.date.max())
print("layout repairs (all sheets, before de-duplication):", repairs)
print("sources used:\n", out.groupby("src").size().to_string())
