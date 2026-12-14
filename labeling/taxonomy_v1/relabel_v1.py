"""Taxonomy v1 (Dec 14): 3 new causes, 7 new components. Writes labeling/labels_claude_v1.csv
(v0 stays in labels_claude.csv). Causes: hand-assigned for the records whose cause text fitted no v0 class.
Components: keyword rules for records labelled Other or not stated, first match wins."""
import json, re, shutil, os, pandas as pd
V0, P = "labeling/labels_claude.csv", "labeling/labels_claude_v1.csv"
L = pd.read_csv(V0)
T = pd.DataFrame(json.load(open("labeling/label_items.json", encoding="utf-8"))).set_index("id")

PART, UNK, OTH = "PART_FAULT", "UNKNOWN_REFERRED", "OTHER_CAUSE"
CAUSE = {  # item -> v1 cause (only records that were NOT_STATED with cause text)
 "i0055": PART, "i0114": UNK, "i0211": PART, "i0215": "BLOCKAGE", "i0230": PART, "i0246": PART,
 "i0254": "SETTINGS", "i0393": "WEAR_DAMAGE", "i0473": UNK, "i0580": OTH, "i0605": PART, "i0629": "ELECTRICAL",
 "i0650": UNK, "i0694": PART, "i0711": PART, "i0745": UNK, "i0782": PART, "i0796": PART, "i0818": PART,
 "i0825": PART, "i0938": PART, "i1035": PART, "i1037": PART, "i1082": "WEAR_DAMAGE", "i1083": PART,
 "i1099": "WEAR_DAMAGE", "i1122": PART, "i1178": "BLOCKAGE", "i1195": PART, "i1207": PART,
 "i1278": "SETTINGS", "i1303": UNK, "i1387": "ELECTRICAL", "i1393": PART, "i1418": UNK, "i1430": PART,
 "i1461": PART, "i1465": "SETTINGS",
 "i0014": PART, "i0094": UNK, "i0180": "BLOCKAGE", "i0204": PART, "i0253": OTH, "i0347": "SETTINGS",
 "i0367": "ELECTRICAL", "i0637": PART, "i0667": PART, "i0734": PART, "i0760": UNK, "i0781": "SETTINGS",
 "i0958": UNK, "i0959": OTH, "i1033": UNK, "i1166": PART, "i1459": "ELECTRICAL",
}
COMP = [  # (component, pattern on fault+cause+fix), order matters
 ("Compressor or nitrogen unit", r"compressor|nitrogen"),
 ("Scraper", r"scrap+er"),
 ("Tea-bag unit (die cut, anvil, extracting roller, guide)", r"die ?cut|anvil|tea ?bag|sponge|guide plate|web off|inserter"),
 ("Dosing head, cup or funnel", r"dos(e|ing) ?(head|cup|lever|retainer)|funnel|teflon"),
 ("Vacuum or extractor", r"vac+u?u?m|extra?ct(o|e)r|su[n]?ction"),
 ("Conveyor", r"conveyor|cartoon|carton"),
 ("Drive shaft, gear, chain or sprocket", r"shaft|sharft|gear|chain|sprocket|idler"),
]
KEEP_BLANK = {"i0100", "i0237", "i0918", "i0828", "i1241"}   # mention tea bags or cartons but name no part
txt = (T.fault.fillna("") + " | " + T.cause.fillna("") + " | " + T.fix.fillna("")).str.lower()
L = L.set_index("item")
for it, c in CAUSE.items():
    assert L.at[it, "cause"] == "NOT_STATED", it
    L.at[it, "cause"] = c
moved = []
for it in L.index[((L.component == "Other") | L.component.isna()) & ~L.index.isin(KEEP_BLANK)]:
    for comp, pat in COMP:
        if re.search(pat, txt[it]):
            moved.append((it, L.at[it, "component"], comp)); L.at[it, "component"] = comp; break
L.reset_index().to_csv(P, index=False)
M = pd.DataFrame(moved, columns=["item", "from", "to"])
M.to_csv("labeling/taxonomy_v1/component_moves.csv", index=False)
print(f"causes changed: {len(CAUSE)}; components moved: {len(M)}")
print(M.groupby(["from", "to"], dropna=False).size().to_string())
print("\ncause counts v1:", L.cause.value_counts().to_dict())
print("component Other left:", (L.component == "Other").sum(), " not stated left:", L.component.isna().sum())
