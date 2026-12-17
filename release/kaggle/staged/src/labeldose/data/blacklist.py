"""Leakage exclusion, probe source ID blacklist, and generic_root normalization."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROBE_SOURCE_IDS_PATH = PROJECT_ROOT / "discovery_probes" / "probe_source_ids.json"

# All 8 F1 discovery probe active-ingredient roots (strictly blacklisted)
F1_BLACKLISTED_GENERIC_ROOTS: frozenset[str] = frozenset(
    {
        "metformin",
        "gabapentin",
        "rivaroxaban",
        "dabigatran",
        "colchicine",
        "apixaban",
        "simvastatin",
        "allopurinol",
    }
)

# Salt / ester suffixes per SPEC §3.2 (+ common pharmaceutical salt forms)
_SALT_TOKENS = (
    "hydrochloride",
    "dihydrochloride",
    "hydrobromide",
    "hcl",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "mesylate",
    "dimesylate",
    "tartrate",
    "bitartrate",
    "fumarate",
    "hemifumarate",
    "maleate",
    "besylate",
    "phosphate",
    "succinate",
    "etexilate",
    "acetate",
    "sulfate",
    "citrate",
    "hydrate",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "tromethamine",
    "disoproxil",
    "tosylate",
    "malate",
    "bromide",
    "nitrate",
    "gluconate",
    "pamoate",
    "lactate",
    "olamine",
    "medoxomil",
    "axetil",
    "proxetil",
    "cilexetil",
    "mofetil",
    "alafenamide",
    "estolate",
    "stearate",
    "ethylsuccinate",
    "palmitate",
    "valerate",
    "propionate",
)
_SALT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in sorted(_SALT_TOKENS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

_FORM_OR_STRENGTH_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|%)\b|"
    r"\b(?:tablets?|capsules?|oral|solution|suspension|injection|extended[- ]release|"
    r"delayed[- ]release|er|xr|sr|usp|ophthalmic)\b",
    flags=re.IGNORECASE,
)


def normalize_generic_root(raw_name: str) -> str:
    """
    Deterministic split key normalization per SPEC §3.2:
    lowercase, strip salt/ester suffixes, collapse whitespace, sort '+'-joined combo ingredients.
    """
    if not raw_name:
        return ""
    text = raw_name.lower().strip()
    # Normalize common combination delimiters to '+'
    text = re.sub(r"\s+(?:and|with)\s+", " + ", text)
    text = re.sub(r"[,;/]", " + ", text)
    parts = [p.strip() for p in text.split("+") if p.strip()]
    cleaned_parts: list[str] = []
    for part in parts:
        # Remove parentheticals like (usp) or (r)
        p = re.sub(r"\([^)]*\)", " ", part)
        # Strip salt/ester suffixes and accidental dosage/form tokens
        p = _SALT_RE.sub(" ", p)
        p = _FORM_OR_STRENGTH_RE.sub(" ", p)
        p = re.sub(r"[^a-z0-9\-\s]", " ", p)
        p = re.sub(r"\s+", " ", p).strip(" -")
        if p and not p.isdigit():
            cleaned_parts.append(p)
    if not cleaned_parts:
        return re.sub(r"\s+", " ", raw_name.lower()).strip()
    # Deduplicate and sort combo components deterministically
    unique_sorted = sorted(set(cleaned_parts))
    return " + ".join(unique_sorted)


def load_excluded_source_ids(path: Path | None = None) -> set[str]:
    """Load all 45 blacklisted probe source_ids from discovery_probes/probe_source_ids.json."""
    target = path or PROBE_SOURCE_IDS_PATH
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    excluded: set[str] = set()
    for key in ("f1_excluded_source_ids", "f2_excluded_source_ids", "f3_excluded_source_ids"):
        excluded.update(str(x).strip() for x in data.get(key, []))
    return excluded


def is_blacklisted(source_id: str, generic_root: str, excluded_ids: set[str] | None = None) -> bool:
    """Return True if source_id or any component of generic_root is blacklisted."""
    ex_ids = excluded_ids if excluded_ids is not None else load_excluded_source_ids()
    if source_id in ex_ids:
        return True
    # Also check raw set_id UUID if passed without prefix
    if source_id.startswith("openfda:set_id="):
        pass
    elif f"openfda:set_id={source_id}" in ex_ids:
        return True
    components = [c.strip() for c in generic_root.split("+")]
    for comp in components:
        if comp in F1_BLACKLISTED_GENERIC_ROOTS:
            return True
    return generic_root in F1_BLACKLISTED_GENERIC_ROOTS
