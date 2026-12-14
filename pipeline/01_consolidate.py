"""Consolidate all MTTR workbooks into one deduplicated event table.
usage: python consolidate.py <data_dir> <out_csv>
"""
import sys, os, re, datetime as dt, warnings, zipfile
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

def iter_sheets(path):
    with open(path, "rb") as fh:
        is_zip = fh.read(2) == b"PK"
    binary = path.endswith(".xlsb") or (is_zip and "xl/workbook.bin" in zipfile.ZipFile(path).namelist())
    if binary:
        from pyxlsb import open_workbook
        with open_workbook(path) as wb:
            for name in wb.sheets:
                with wb.get_sheet(name) as sh:
                    def rows(sh=sh):
                        for r in sh.rows():
                            yield [c.v for c in r[:24]]
                    yield name, rows()
    else:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for ws in wb.worksheets:
            yield ws.title, ws.iter_rows(values_only=True, max_col=24)

records = []
for f in sorted(os.listdir(D)):
    if f.startswith("~$") or not f.lower().endswith((".xlsx", ".xlsb")): continue
    if f.endswith("xlsb.xlsb"):  # duplicate of the January xlsx; skip (disk space)
        continue
    p = os.path.join(D, f)
    try:
        for sname, rows in iter_sheets(p):
            if "BREAKDOWN REPORT" in sname.upper() or "TOP 5" in sname.upper():
                continue
            m, n = None, 0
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
                records.append(rec); n += 1
            if n: print(f"  {f[:40]:40s} | {sname[:32]:32s} | {n}", flush=True)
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
print("sources used:\n", out.groupby("src").size().to_string())
