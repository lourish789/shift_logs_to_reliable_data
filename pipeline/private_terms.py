"""Plant-specific terms (product brands, line names) that would identify the plant.

They live outside git in data/private_terms.json, for example
  {"brands": ["BRANDA", "BRAND ?B"], "seasoning_line": ["BRANDA"], "canning_line": ["BRANDC"]}
Without the file, brand scrubbing is skipped (the shared text is already scrubbed) and lines are
recognised by generic words only.
"""
import json, os, re, warnings

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "private_terms.json")
TERMS = {"brands": [], "seasoning_line": [], "canning_line": []}
if os.path.exists(_PATH):
    TERMS.update(json.load(open(_PATH, encoding="utf-8")))
else:
    warnings.warn("data/private_terms.json not found: brand names will not be scrubbed")

def brand_regex():
    """Compiled, case-insensitive regex for the brand names, or one that never matches."""
    return re.compile(r"\b(" + "|".join(TERMS["brands"]) + r")\b", re.I) if TERMS["brands"] else re.compile(r"(?!x)x")
