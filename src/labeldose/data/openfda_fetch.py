"""openFDA CC0 Drug Label ingestion with DailyMed XML cross-check helper."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from labeldose.data.blacklist import (
    PROJECT_ROOT,
    is_blacklisted,
    load_excluded_source_ids,
    normalize_generic_root,
)

OPENFDA_ENDPOINT = "https://api.fda.gov/drug/label.json"
DAILYMED_SPL_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml"
RAW_CACHE_PATH = PROJECT_ROOT / "data" / "raw" / "openfda_labels.jsonl"

# Broad set of clinical dosing queries across renal, hepatic, CYP, and drug classes
DEFAULT_SEARCH_QUERIES: list[str] = [
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND _exists_:use_in_specific_populations AND ("creatinine clearance" OR "CrCl" OR "eGFR")',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND _exists_:use_in_specific_populations AND ("renal impairment" AND "dosage")',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND _exists_:use_in_specific_populations AND ("Child-Pugh" OR "hepatic impairment")',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND _exists_:drug_interactions AND ("CYP3A4" OR "CYP2D6" OR "CYP2C19" OR "CYP2C9")',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND _exists_:contraindications AND ("P-gp" OR "strong CYP3A")',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Fluoroquinolone Antibacterial"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Beta-Adrenergic Blocker"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Azole Antifungal"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Angiotensin 2 Receptor Blocker"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Angiotensin Converting Enzyme Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"HMG-CoA Reductase Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Proton Pump Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Serotonin Reuptake Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Calcium Channel Blocker"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Dipeptidyl Peptidase 4 Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Sodium-Glucose Cotransporter 2 Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Kinase Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"HIV Protease Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Antiarrhythmic"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Opioid Agonist"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Antiepileptic"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Histamine-2 Receptor Antagonist"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Nucleoside Reverse Transcriptase Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Phosphodiesterase 5 Inhibitor"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND openfda.pharm_class_epc:"Macrolide Antimicrobial"',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND ("mL/min" AND ("reduce" OR "contraindicated" OR "no dosage adjustment"))',
    '_exists_:openfda.generic_name AND _exists_:dosage_and_administration AND ("every 24 hours" OR "every 48 hours" OR "twice daily" OR "once daily") AND ("renal" OR "hepatic")',
]

SECTION_KEYS = (
    "dosage_and_administration",
    "use_in_specific_populations",
    "contraindications",
    "drug_interactions",
    "warnings_and_precautions",
)


def clean_spl_text(chunks: list[str] | str | None) -> str:
    if not chunks:
        return ""
    if isinstance(chunks, list):
        raw = "\n".join(str(c) for c in chunks if c)
    else:
        raw = str(chunks)
    # Collapse excess whitespace/newlines cleanly while preserving readable sentences
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def _score_record_richness(sections: dict[str, str]) -> int:
    combined = " ".join(sections.values()).lower()
    score = 0
    for kw in (
        "creatinine clearance",
        "crcl",
        "clcr",
        "egfr",
        "child-pugh",
        "hepatic impairment",
        "renal impairment",
        "cyp3a4",
        "cyp2d6",
        "cyp2c19",
        "p-gp",
        "contraindicated",
        "reduce",
        "no dosage adjustment",
        "ml/min",
        "mg",
    ):
        if kw in combined:
            score += 1
    # Prefer concise, readable SPLs over giant 100KB oncology monologues if equally rich
    if 1000 <= len(combined) <= 40000:
        score += 2
    return score


def fetch_openfda_labels(
    target_unique_roots: int = 420,
    out_path: Path = RAW_CACHE_PATH,
    max_pages_per_query: int = 1,
    page_size: int = 100,
    queries: list[str] | None = None,
    merge_existing: bool = True,
) -> list[dict[str, Any]]:
    """
    Fetch real CC0 FDA drug labels from openFDA across diverse queries and drug classes.
    Keeps one best-scored label per unique generic_root (excluding all blacklisted probe IDs/roots).
    """
    excluded_ids = load_excluded_source_ids()
    best_by_root: dict[str, tuple[int, dict[str, Any]]] = {}
    seen_set_ids: set[str] = set()
    if merge_existing and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                root = rec["generic_root"]
                if not is_blacklisted(rec["source_id"], root, excluded_ids):
                    best_by_root[root] = (int(rec.get("richness_score", 4)), rec)
                    seen_set_ids.add(rec["set_id"])
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "LabelDose-Research-Dataset-Builder/1.0 (CC0 openFDA ingestion)"}
    active_queries = queries or DEFAULT_SEARCH_QUERIES

    with httpx.Client(timeout=12.0, headers=headers) as client:
        for q_idx, query in enumerate(active_queries):
            if len(best_by_root) >= target_unique_roots:
                break
            for page in range(max_pages_per_query):
                if len(best_by_root) >= target_unique_roots:
                    break
                skip = page * page_size
                params = {"search": query, "limit": page_size, "skip": skip}
                try:
                    resp = client.get(OPENFDA_ENDPOINT, params=params)
                    if resp.status_code == 404:
                        break
                    if resp.status_code == 429:
                        time.sleep(1.5)
                        resp = client.get(OPENFDA_ENDPOINT, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
                except Exception as exc:
                    print(f"[openfda] query={q_idx} page={page} warn: {exc}", flush=True)
                    break

                results = payload.get("results") or []
                if not results:
                    break

                for rec in results:
                    set_id = str(rec.get("set_id") or "").strip()
                    if not set_id or set_id in seen_set_ids:
                        continue
                    openfda_meta = rec.get("openfda") or {}
                    gen_list = openfda_meta.get("generic_name") or []
                    if not gen_list:
                        continue
                    # Skip multi-ingredient huge combos (>2 active ingredients) or OTC/homeopathic without Rx route
                    generic_raw = str(gen_list[0]).strip()
                    if not generic_raw or len(generic_raw) > 120:
                        continue
                    generic_root = normalize_generic_root(generic_raw)
                    if not generic_root or generic_root.count("+") > 1:
                        continue

                    source_id = f"openfda:set_id={set_id}"
                    if is_blacklisted(source_id, generic_root, excluded_ids):
                        continue

                    # Require prescription or meaningful dosing + specific populations
                    prod_type = [str(x).upper() for x in (openfda_meta.get("product_type") or [])]
                    if prod_type and not any("PRESCRIPTION" in pt for pt in prod_type):
                        continue

                    sections = {k: clean_spl_text(rec.get(k)) for k in SECTION_KEYS}
                    if len(sections["dosage_and_administration"]) < 100:
                        continue
                    if (
                        len(sections["use_in_specific_populations"]) < 50
                        and len(sections["contraindications"]) < 30
                        and len(sections["drug_interactions"]) < 30
                    ):
                        continue

                    richness = _score_record_richness(sections)
                    if richness < 4:
                        continue

                    seen_set_ids.add(set_id)
                    brand_list = openfda_meta.get("brand_name") or []
                    epc_list = [str(x).strip() for x in (openfda_meta.get("pharm_class_epc") or []) if str(x).strip()]
                    record = {
                        "source_id": source_id,
                        "set_id": set_id,
                        "source_license": "CC0-1.0",
                        "retrieved_at": retrieved_at,
                        "effective_time": rec.get("effective_time"),
                        "generic_name_raw": generic_raw,
                        "generic_root": generic_root,
                        "brand_name": str(brand_list[0]).strip() if brand_list else generic_raw,
                        "pharm_class_epc": epc_list,
                        "route": openfda_meta.get("route") or [],
                        "sections": sections,
                        "richness_score": richness,
                    }
                    prev = best_by_root.get(generic_root)
                    if prev is None or richness > prev[0]:
                        best_by_root[generic_root] = (richness, record)

                print(
                    f"[openfda] q={q_idx+1}/{len(active_queries)} p={page+1}: "
                    f"unique_roots={len(best_by_root)}",
                    flush=True,
                )
                if len(results) < page_size:
                    break
                time.sleep(0.18)

    records = [item[1] for item in sorted(best_by_root.values(), key=lambda kv: kv[1]["generic_root"])]
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[openfda] Cached {len(records)} unique generic_root CC0 records to {out_path}")
    return records


def fetch_dailymed_xml_summary(set_id: str) -> str | None:
    """Optional secondary public-domain DailyMed XML lookup when openFDA table flattening is ambiguous."""
    url = DAILYMED_SPL_URL.format(set_id=set_id)
    try:
        resp = httpx.get(url, timeout=15.0)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        return None
    return None


if __name__ == "__main__":
    fetch_openfda_labels()
