"""Clean + anonymise the consolidated MTTR events and attach rule-based (silver) failure-mode labels.

usage: python 02_clean.py <events_consolidated.csv> <out_dir>
writes:
  events_clean.csv          full clean table (PRIVATE: keeps technician codes map out, but still plant data)
  technician_map_PRIVATE.csv  real name -> code (never share)
"""
import sys, re, os, hashlib
import numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from private_terms import TERMS, brand_regex

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(SRC, parse_dates=["date"], low_memory=False)
n0 = len(df)
log = {}

# ---- dates -------------------------------------------------------------
bad_date = (df.date < "2025-01-15") | (df.date > "2026-06-30")
log["dropped_bad_dates"] = int(bad_date.sum())
df = df[~bad_date].copy()

# ---- machine id ----------------------------------------------------------
def clean_machine(v):
    if pd.isna(v): return None
    s = str(v).upper().strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", s): return None          # a date shifted into the column
    s = re.sub(r"^(MC|M/C|C)\s*[-.]?\s*", "", s)               # 'MC 572', June 'C 588'
    s = re.sub(r"\.0$", "", s).strip()
    m = re.search(r"\b(5[0-9]{2}|6[0-9]{2})\b", s)            # plant machine numbers are 5xx/6xx
    if m: return m.group(1)
    return s if s and s not in ("NAN", "NONE") else None
df["machine_id"] = df.machine.map(clean_machine)

# ---- product line (factory) -----------------------------------------------
def clean_line(v):
    s = str(v).upper()
    if re.search(r"M?ILK", s): return "MILK"
    if "EXT" in s: return "COFFEE_EXT"
    if "CHOCO" in s or "COFF" in s: return "CHOCO_COFFEE"
    if any(k in s for k in TERMS["seasoning_line"]): return "SEASONING"
    if "TEA" in s: return "TEA"
    if "CANNING" in s or any(k in s for k in TERMS["canning_line"]): return "CANNING"
    if "ELECT" in s: return "ELECTRICAL"
    return None
df["line"] = df.factory.map(clean_line)
# rows whose factory cell holds a machine number: infer line from machine's modal line
mode_line = df.dropna(subset=["line", "machine_id"]).groupby("machine_id").line.agg(lambda s: s.mode().iat[0])
miss = df.line.isna() & df.machine_id.notna()
df.loc[miss, "line"] = df.loc[miss, "machine_id"].map(mode_line)
# anonymous line codes for anything shared outside the team
LINE_CODE = {"MILK": "L1", "CHOCO_COFFEE": "L2", "SEASONING": "L3", "TEA": "L4", "CANNING": "L5",
             "COFFEE_EXT": "L6", "ELECTRICAL": "L7"}
df["line_code"] = df.line.map(LINE_CODE)

# ---- numeric fields -------------------------------------------------------
df["downtime_min"] = pd.to_numeric(df.downtime, errors="coerce")
df.loc[(df.downtime_min <= 0) | (df.downtime_min > 1440), "downtime_min"] = np.nan   # >1 day in one shift row = entry error
eff = pd.to_numeric(df.efficiency, errors="coerce")
eff = eff.where((eff >= 0) & (eff <= 100))
df["efficiency_pct"] = eff
log["efficiency_out_of_range_set_nan"] = int(pd.to_numeric(df.efficiency, errors="coerce").notna().sum() - eff.notna().sum())

# ---- shift ---------------------------------------------------------------
sh = df["shift"].astype(str).str.upper().str.strip()
df["shift_code"] = sh.where(sh.isin(["DA", "DB", "NA", "NB"]))

# ---- text ---------------------------------------------------------------
def tclean(v):
    if pd.isna(v): return None
    s = re.sub(r"\s+", " ", str(v)).strip()
    if not s or s.upper() in ("NAN", "NONE", "-", "NIL", "N/A"): return None
    if re.fullmatch(r"[\d.,\s]+", s): return None              # numbers shifted into text columns
    return s
for c in ["fault", "root_cause", "solution", "spares", "preventive"]:
    df[c] = df[c].map(tclean)
NO_EVENT = re.compile(r"NO\s*MA[JO]*R|NO MAOR|NO BREAKDOWN|NO DOWNTIME", re.I)
df["no_event_row"] = df.fault.fillna("").str.contains(NO_EVENT) | (df.downtime_min.isna() & df.fault.isna() & df.root_cause.isna())
df["is_event"] = (~df.no_event_row) & df.downtime_min.notna()

# ---- technician anonymisation --------------------------------------------
tech = df.technician.astype(str).str.upper().str.replace(r"[^A-Z ]", " ", regex=True).str.split().str[0]
tech = tech.where(~tech.isin(["NAN", "NONE"]) & tech.notna())
# shifted cells put ordinary words (VERTICAL, BELT, PRODUCTION...) in this column: a token is a person's
# name only if it is (almost) never used in the fault / cause / fix text itself
from collections import Counter
wc = Counter(re.findall(r"[A-Z]+", " ".join(df[c].dropna().astype(str).str.upper().str.cat(sep=" ")
                                               for c in ["fault", "root_cause", "solution"])))
is_name = tech.map(lambda t: isinstance(t, str) and len(t) >= 3 and wc.get(t, 0) <= 5)
tech = tech.where(is_name)
names = sorted(tech.dropna().unique())
print("technician name tokens:", len(names))
tmap = {n: f"T{int(hashlib.sha1(n.encode()).hexdigest(), 16) % 10**6:06d}" for n in names}
df["technician_code"] = tech.map(tmap)
pd.DataFrame({"name": list(tmap), "code": list(tmap.values())}).to_csv(os.path.join(OUT, "technician_map_PRIVATE.csv"), index=False)

# scrub names / brands from free text before anything is shared
BRANDS = brand_regex()   # product/brand names seen in the logs, kept in data/private_terms.json
name_re = re.compile(r"\b(" + "|".join(re.escape(n) for n in names if len(n) >= 4) + r")\b", re.I) if names else None
def scrub(s):
    if s is None: return None
    s = BRANDS.sub("[BRAND]", s)
    if name_re: s = name_re.sub("[NAME]", s)
    return s
for c in ["fault", "root_cause", "solution", "spares", "preventive"]:
    df[c + "_anon"] = df[c].map(scrub)

# ---- dedupe --------------------------------------------------------------
key = ["date", "machine_id", "downtime_min", "technician_code", "fault", "root_cause", "solution"]
dup = df.duplicated(key) & df.is_event
log["dropped_exact_duplicates"] = int(dup.sum())
df = df[~dup].copy()

# ---- silver failure-mode labels (keyword rules, fault label first, then root cause) ---------
TAXONOMY = [  # (code, description, regex) – order matters: first match wins
    ("VERT_SEAL_LEAK",   "Vertical (longitudinal) seal leakage",           r"VER?TI?CAL.*LEAK|LEAK.*VERT|LONGITUDINAL"),
    ("HORIZ_SEAL_LEAK",  "Horizontal (cross) seal leakage",                r"HORI?Z?O?N?TAL.*LEAK|LEAK.*HORI|CROSS SEAL"),
    ("SEAL_LEAK_UNSPEC", "Seal leakage, side not stated",                  r"LEAK|SEAL(ING)? FAULT|POOR SEAL"),
    ("SEAL_TEMPERATURE", "Sealing temperature / heater fault",             r"TEMP|HEATER|THERMOCOUPLE"),
    ("HORIZ_CUT_PERF",   "Horizontal cutting / perforation fault",         r"HORI?Z?O?N?TAL.*(CUT|KNI|PERF)|(CUT|KNI|PERF).*HORI"),
    ("VERT_CUT_PERF",    "Vertical cutting / perforation fault",           r"VER?TI?CAL.*(CUT|PERF)|(CUT|PERF).*VERT"),
    ("SLITTING",         "Slitting unit / blade fault",                    r"SLIT"),
    ("CUT_UNSPEC",       "Cutting / knife fault, direction not stated",    r"CUT|KNI[FV]E|BLADE|PERFORAT"),
    ("JAW_JAMMING",      "Sealing-jaw jamming",                            r"JAM"),
    ("JAW_MISALIGN",     "Sealing-jaw misalignment / jaw mechanism fault", r"JAW"),
    ("DOSING_WEIGHT",    "Dosing / fill-weight fault",                     r"DOS|DOZ|WEIGHT|FILL"),
    ("AUGER",            "Auger fault",                                    r"AUGER|AIGER"),
    ("SILO_FEED",        "Silo, hopper or product-feed fault / blockage",  r"SILO|HOPPER|FEED|BLOCKAGE|VIBRAT|STIRR"),
    ("FILM_TRACKING",    "Film tracking: overlap, eye-mark, registration, reel", r"OVER?E?LAP|EYE|REGISTR|REEL|FILM|WRINKL|SPLIC"),
    ("PRINT_CODING",     "Printer / date-coding fault",                    r"PRINT|COD(E|ING)|INK"),
    ("BELT_DRIVE",       "Belt / transmission fault",                      r"BELT|PULLEY|CHAIN|GEAR|BEARING"),
    ("CONTROL_ELEC",     "Control, electrical, servo, sensor or HMI fault", r"ALARM|HMI|PLC|SERVO|ELECTR|SENSOR|PHOTO ?CELL|DRIVE|MOTOR|RELAY|INVERTER|CABLE|POWER"),
    ("PNEU_GAS",         "Pneumatic / air / nitrogen fault",               r"PNEUMA|AIR|NITROGEN|VACUUM|CYLINDER|SOLENOID|COMPRESS"),
    ("CONTAM_CLEAN",     "Contamination, staining, cleaning, scraper",     r"CONTAM|STAIN|CLEAN|SCRAP+ER|DUST"),
    ("UPSTREAM_ACCUM",   "Upstream accumulation / factory stoppage",       r"ACCUMUL|SHORTDOWN|SHUTDOWN|NO PRODUCT|POWDER SHORTAGE"),
    ("TEABAG_HANDLING",  "Tea-bag handling (stuck / lost bags)",           r"TEA ?BAG|TAG|THREAD|STAPLE"),
    ("AUXILIARY",        "Auxiliary equipment: extractor, conveyor, blender", r"EXTRACT|CONVEY|BLENDER|LIFT|SIEVE|CASE|CARTON"),
]
TAX_DF = pd.DataFrame(TAXONOMY, columns=["code", "description", "regex"])
TAX_DF.to_csv(os.path.join(OUT, "taxonomy_v0.csv"), index=False)
def silver(fault, rc):
    for text in (fault, rc):
        if not text: continue
        t = text.upper()
        for code, _, rx in TAXONOMY:
            if re.search(rx, t): return code
    return "OTHER"
df["silver_mode"] = [silver(f, r) for f, r in zip(df.fault, df.root_cause)]

cols = ["date", "shift_code", "line", "line_code", "machine_id", "technician_code", "downtime_min", "efficiency_pct",
        "is_event", "no_event_row", "fault", "root_cause", "solution", "spares", "preventive",
        "fault_anon", "root_cause_anon", "solution_anon", "silver_mode", "src"]
df = df[cols].sort_values(["date", "line", "machine_id"])
df.to_csv(os.path.join(OUT, "events_clean.csv"), index=False)

ev = df[df.is_event]
log.update(rows_in=n0, rows_out=len(df), events=len(ev), downtime_h=round(ev.downtime_min.sum() / 60, 1),
           machines=ev.machine_id.nunique(), machines_ge50=int((ev.machine_id.value_counts() >= 50).sum()),
           events_no_machine=int(ev.machine_id.isna().sum()), technicians=ev.technician_code.nunique(),
           days=df.date.nunique(), uniq_fault=ev.fault.str.upper().nunique(), uniq_rc=ev.root_cause.str.lower().nunique(),
           uniq_sol=ev.solution.str.lower().nunique(), with_text=int((ev.fault.notna() | ev.root_cause.notna()).sum()))
for k, v in log.items(): print(f"{k:34s} {v}")
print("\nlines:", ev.line.value_counts(dropna=False).to_dict())
print("\nsilver modes:\n", ev.silver_mode.value_counts().to_string())
print("\ndowntime by mode (h):\n", (ev.groupby("silver_mode").downtime_min.sum() / 60).round(0).sort_values(ascending=False).to_string())
