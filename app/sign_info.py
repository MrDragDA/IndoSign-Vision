"""Sign meaning / category lookup. Source of truth: app/sign_info.json (edit it by hand)."""
import json
import re
from pathlib import Path

INFO_PATH = Path(__file__).with_name("sign_info.json")

# keyword -> category. Order matters. Heuristic only: correct it in sign_info.json.
CATEGORY_RULES = [
    ("Prohibition (Larangan)", [r"\bdilarang", r"\blarangan", r"\bno\b", r"tidak boleh", r"batas kecepatan",
                                r"speed limit", r"kecepatan", r"\bstop\b", r"\bberhenti"]),
    ("Mandatory (Perintah)", [r"\bwajib", r"\bperintah", r"mandatory", r"\bmust\b", r"\bharus", r"\bikuti"]),
    ("Warning (Peringatan)", [r"\bawas", r"hati.?hati", r"peringatan", r"warning", r"tikungan", r"persimpangan",
                              r"crossing", r"pedestrian", r"penyeberangan", r"tanjakan", r"turunan", r"licin",
                              r"rawan", r"curve", r"intersection", r"slippery", r"\bbump", r"\bhump"]),
    ("Information (Petunjuk)", [r"petunjuk", r"parkir", r"parking", r"rumah sakit", r"hospital", r"\bspbu",
                                r"masjid", r"toilet", r"informasi", r"information", r"halte", r"bus stop"]),
]
DEFAULT_CATEGORY = "Unclassified"

_cache = None


def guess_category(name: str) -> str:
    n = str(name).lower().replace("_", " ")
    for cat, pats in CATEGORY_RULES:
        if any(re.search(p, n) for p in pats):
            return cat
    return DEFAULT_CATEGORY


def _load():
    global _cache
    if _cache is None:
        raw = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}
        _cache = {k.strip().lower(): v for k, v in raw.items()}
    return _cache


def get_info(class_name: str) -> dict:
    """Always returns category/meaning/description (falls back to a keyword guess)."""
    entry = _load().get(str(class_name).strip().lower(), {})
    meaning = entry.get("meaning", "")
    desc = entry.get("description", "")
    return {
        "category": entry.get("category") or guess_category(class_name),
        "meaning": "" if meaning in ("", "TODO") else meaning,
        "description": "" if desc in ("", "TODO") else desc,
    }
