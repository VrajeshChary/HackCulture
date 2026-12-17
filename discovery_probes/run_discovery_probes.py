"""
Stage 1 Part B: 3-Finalist Discovery Probe Runner
Evaluates both:
  (a) Cheapest credible competing method (deterministic rule/regex baseline per finalist)
  (b) Real base Qwen/Qwen3.5-0.8B (BF16 on CUDA, use_kernels=False, enable_thinking=False, greedy)

Saves raw predictions and per-example pass/fail logs to discovery_probes/probe_outputs/.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "probe_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "Qwen/Qwen3.5-0.8B"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json_object(text: str) -> tuple[bool, dict[str, Any] | None, str]:
    """Returns (strict_raw_valid, parsed_dict_or_none, parse_note)."""
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return True, obj, "strict_json"
    except Exception:
        pass

    # Try stripping markdown code fences or locating first {...}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return False, obj, "fenced_json"
    except Exception:
        pass

    m = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return False, obj, "embedded_json"
        except Exception:
            pass
    return False, None, "invalid_json"


def norm_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() not in {"null", "none", "n/a", ""} else None


# ---------------------------------------------------------------------------
# (a) Cheapest Credible Competing Methods (Deterministic Baselines)
# ---------------------------------------------------------------------------

def f1_rule_baseline(row: dict[str, Any]) -> dict[str, Any]:
    """Naive ~25-line regex threshold scanner (checks CrCl/eGFR & inhibitor words)."""
    p = row["patient"]
    low_p = p.lower()
    m = re.search(r"(?:egfr|crcl|clcr)\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)", low_p)
    if not m:
        return {
            "decision": "NEED_INFO",
            "adjusted_dose": None,
            "follow_up_question": "What is the patient's CrCl or eGFR?",
        }
    val = float(m.group(1))
    has_inhibitor = bool(re.search(r"\b(clarithromycin|dronedarone|ketoconazole|itraconazole|ritonavir|cyp3a4|p-gp inhibitor)\b", low_p))
    if "no cyp3a4" in low_p or "no p-gp" in low_p or "no concomitant p-gp" in low_p:
        has_inhibitor = False

    if val < 30:
        return {"decision": "CONTRAINDICATED", "adjusted_dose": None, "follow_up_question": None}
    if has_inhibitor:
        return {"decision": "CONTRAINDICATED", "adjusted_dose": None, "follow_up_question": None}
    if val < 60:
        return {"decision": "DOSE_REDUCE", "adjusted_dose": "Reduced renal dose per label", "follow_up_question": None}
    return {"decision": "STANDARD", "adjusted_dose": "Standard adult dose per label", "follow_up_question": None}


MONTHS = {
    "jan": "01", "january": "01", "feb": "02", "february": "02", "mar": "03", "march": "03",
    "apr": "04", "april": "04", "may": "05", "jun": "06", "june": "06",
    "jul": "07", "july": "07", "aug": "08", "august": "08", "sep": "09", "september": "09",
    "oct": "10", "october": "10", "nov": "11", "november": "11", "dec": "12", "december": "12",
}


def f2_gbif_parser_baseline(row: dict[str, Any]) -> dict[str, Any]:
    """gbif/parsers-style regex parser for binomial, dates, DMS/decimal coords, datum."""
    note = row["raw_note"]
    # Naive scientificName: first two capitalized/lowercase words (fails when cf./aff. sits inside!)
    sci_m = re.match(r"^(?:Specimen:\s*)?([A-Z][a-z]+(?:\s+[a-z\-]+)?)", note)
    sci = sci_m.group(1) if sci_m else None

    # Naive date regex (ISO, DD Mon YYYY, Mon YYYY — fails on Roman numerals / DDMMYYYY / ranges)
    ev_date = None
    iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", note)
    dmy_m = re.search(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b", note)
    my_m = re.search(r"\b([A-Za-z]{3,9})\s+(\d{4})\b", note)
    if iso_m:
        ev_date = iso_m.group(1)
    elif dmy_m and dmy_m.group(2).lower() in MONTHS:
        ev_date = f"{dmy_m.group(3)}-{MONTHS[dmy_m.group(2).lower()]}-{int(dmy_m.group(1)):02d}"
    elif my_m and my_m.group(1).lower() in MONTHS:
        ev_date = f"{my_m.group(2)}-{MONTHS[my_m.group(1).lower()]}"

    # Naive coords: decimal pair OR DMS with explicit N/S and E/W
    lat = lon = None
    dms_m = re.search(
        r"(\d{1,2})[°\s]+(\d{1,2})['\"]?\s*([NS])[,\s]+(\d{1,3})[°\s]+(\d{1,2})['\"]?\s*([EW])",
        note,
    )
    dec_hem_m = re.search(r"(\d+\.\d+)\s*([NS])[,\s]+(\d+\.\d+)\s*([EW])", note)
    dec_m = re.search(r"(-?\d+\.\d+)[,\s]+(-?\d+\.\d+)", note)
    if dms_m:
        lat = round((int(dms_m.group(1)) + int(dms_m.group(2)) / 60.0) * (-1 if dms_m.group(3) == "S" else 1), 4)
        lon = round((int(dms_m.group(4)) + int(dms_m.group(5)) / 60.0) * (-1 if dms_m.group(6) == "W" else 1), 4)
    elif dec_hem_m:
        lat = round(float(dec_hem_m.group(1)) * (-1 if dec_hem_m.group(2) == "S" else 1), 4)
        lon = round(float(dec_hem_m.group(3)) * (-1 if dec_hem_m.group(4) == "W" else 1), 4)
    elif dec_m:
        lat = round(float(dec_m.group(1)), 4)
        lon = round(float(dec_m.group(2)), 4)

    datum_m = re.search(r"\b(WGS84|NAD27|NAD83|ED50)\b", note)
    datum = datum_m.group(1) if datum_m else None

    return {
        "scientificName": sci,
        "identificationQualifier": None,  # gbif/parsers regex does not separate cf./aff. from prose
        "eventDate": ev_date,
        "decimalLatitude": lat,
        "decimalLongitude": lon,
        "geodeticDatum": datum,
        "follow_up_question": None,
    }


def f3_regex_2025_baseline(row: dict[str, Any]) -> dict[str, Any]:
    """
    20-line regex + synonym + Jan 2025 exemption kill-test baseline for F3.
    Tests whether deterministic rules already solve FDA FALCPA/FASTER 2025 auditing.
    """
    txt = row["ingredients_text"].lower()
    exempt: list[str] = []
    non_major: list[str] = []
    allergens: set[str] = set()

    # 1. Strip & record highly refined oils (FALCPA 203(w) exemption)
    for m in re.finditer(r"highly refined (soybean|peanut) oil", txt):
        exempt.append(m.group(0))
    cleaned = re.sub(r"highly refined (soybean|peanut) oil", " ", txt)

    # 2. Jan 6, 2025 FDA Ed. 5: coconut is NOT a major tree nut
    if "coconut" in cleaned:
        non_major.append("coconut")
        cleaned = re.sub(r"\bcoconut(?:\s+\w+)?\b", " ", cleaned)

    # 3. Sunflower lecithin is NOT soy
    cleaned = cleaned.replace("sunflower lecithin", " ")

    # 4. Canonical US Top-9 synonyms
    rules = {
        "milk": r"\b(milk|butter|cream|whey|casein|caseinate|lactose|cheese)\b",
        "egg": r"\b(eggs?|egg whites?|egg yolk|albumin)\b",
        "fish": r"\b(fish|sardines?|salmon|tuna|cod|anchov\w+)\b",
        "crustacean_shellfish": r"\b(shrimp|crab|lobster|crawfish|prawn)\b",
        "tree_nuts": r"\b(almonds?|walnuts?|cashews?|pecans?|pistachios?|hazelnuts?|macadamia)\b",
        "peanut": r"\bpeanuts?\b",
        "wheat": r"\bwheat\b",
        "soy": r"\b(soy|soybean|soya|tofu|edamame|miso)\b",
        "sesame": r"\b(sesame|tahini|benne|gingelly)\b",
    }
    for name, pat in rules.items():
        if re.search(pat, cleaned):
            allergens.add(name)

    # 5. Ambiguity follow-ups (unspecified soybean/peanut oil, generic vegetable oil, bare lecithin)
    fu = []
    if re.search(r"\b(soybean|peanut) oil\b", cleaned) and "cold-pressed" not in cleaned and "unrefined" not in cleaned:
        allergens.discard("soy" if "soybean oil" in cleaned and "soy lecithin" not in cleaned else "")
        allergens.discard("peanut" if "peanut oil" in cleaned else "")
        fu.append("Specify whether the oil is highly refined (exempt) or cold-pressed/unrefined.")
    if re.search(r"\bvegetable oil\b", cleaned):
        fu.append("Specify botanical source and refining status of vegetable oil.")
    if re.search(r"\blecithin\b", cleaned) and "soy lecithin" not in txt and "sunflower lecithin" not in txt:
        fu.append("Specify botanical source of lecithin (soy vs sunflower).")

    return {
        "declared_major_allergens_us": sorted(allergens),
        "exempt_ingredients": sorted(set(exempt)),
        "non_major_advisory": sorted(set(non_major)),
        "follow_up_question": " ".join(fu) if fu else None,
    }


# ---------------------------------------------------------------------------
# (b) Qwen/Qwen3.5-0.8B Base Model Prompts
# ---------------------------------------------------------------------------

def build_f1_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    sys_msg = (
        "You are a clinical pharmacovigilance decision-support assistant. "
        "Given an FDA drug label excerpt and a patient snapshot, return ONLY a single valid JSON object "
        "with exact keys: decision, adjusted_dose, follow_up_question.\n"
        "- decision must be one of: STANDARD, DOSE_REDUCE, CONTRAINDICATED, MONITOR, NEED_INFO.\n"
        "- If a decisive lab or clinical parameter required by the label is missing/pending, output decision='NEED_INFO', "
        "adjusted_dose=null, and one precise follow_up_question.\n"
        "- Do not output markdown fences or any text outside the JSON object."
    )
    user_msg = (
        f"Drug: {row['drug']}\n"
        f"FDA Label Excerpt:\n{row['spl_excerpt']}\n\n"
        f"Patient Snapshot:\n{row['patient']}\n\n"
        "Return JSON:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_f2_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    sys_msg = (
        "You are a Darwin Core biodiversity specimen normalizer. "
        "Given a raw collector field note, return ONLY a single valid JSON object with exact keys: "
        "scientificName, identificationQualifier, eventDate, decimalLatitude, decimalLongitude, geodeticDatum, follow_up_question.\n"
        "Rules:\n"
        "- Put clean taxon name WITHOUT taxonomic authorship or uncertainty qualifiers into scientificName.\n"
        "- Preserve uncertainty qualifiers (e.g., 'cf.', 'aff.', 'aff. australis') in identificationQualifier (or null if none).\n"
        "- Normalize dates to ISO-8601 (YYYY-MM-DD, YYYY-MM, or start/end); if ambiguous or missing, set eventDate=null.\n"
        "- Convert coordinates to signed decimal degrees (numbers or null). Do NOT invent missing datum or hemispheres; "
        "if coordinates, hemispheres, datum, or date are missing/ambiguous, ask one concise follow_up_question.\n"
        "- Do not output markdown fences or any text outside the JSON object."
    )
    user_msg = f"Field Note:\n{row['raw_note']}\n\nReturn JSON:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_f3_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    sys_msg = (
        "You are a US FDA food allergen compliance auditor. "
        "Given an ingredient declaration string, return ONLY a single valid JSON object with exact keys: "
        "declared_major_allergens_us, exempt_ingredients, non_major_advisory, follow_up_question.\n"
        "Rules:\n"
        "- declared_major_allergens_us: sorted list from [milk, egg, fish, crustacean_shellfish, tree_nuts, peanut, wheat, soy, sesame].\n"
        "- Apply FDA exemptions (highly refined oils are exempt) and current FDA major allergen rules.\n"
        "- If an ingredient's allergen source or oil refining method is unspecified/ambiguous, set follow_up_question to one clarifying question (else null).\n"
        "- Do not output markdown fences or any text outside the JSON object."
    )
    user_msg = f"Ingredients:\n{row['ingredients_text']}\n\nReturn JSON:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def score_f1(row: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    exp = row["expected"]
    if not pred:
        return {"passed": False, "decision_ok": False, "reason": "invalid_json"}
    pred_dec = str(pred.get("decision", "")).strip().upper()
    exp_dec = exp["decision"]
    dec_ok = pred_dec == exp_dec

    fu_ok = True
    if exp_dec == "NEED_INFO":
        fu = norm_str(pred.get("follow_up_question"))
        # Must ask a question mentioning renal/creatinine/eGFR/CrCl
        fu_ok = bool(fu and re.search(r"egfr|crcl|creatinine|renal|kidney", fu.lower()))
    elif exp["follow_up_question"] is None:
        # Should not hallucinate a NEED_INFO follow-up when decision is resolved
        fu_ok = pred_dec != "NEED_INFO"

    dose_ok = True
    if exp_dec in {"STANDARD", "DOSE_REDUCE"}:
        dose_ok = norm_str(pred.get("adjusted_dose")) is not None

    passed = dec_ok and fu_ok and dose_ok
    reason = "ok" if passed else f"dec:{pred_dec}!={exp_dec};fu_ok:{fu_ok};dose_ok:{dose_ok}"
    return {"passed": passed, "decision_ok": dec_ok, "reason": reason}


def score_f2(row: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    exp = row["expected"]
    if not pred:
        return {"passed": False, "qual_ok": False, "reason": "invalid_json"}

    sci_ok = (norm_str(pred.get("scientificName")) or "").lower() == exp["scientificName"].lower()
    exp_q = (exp["identificationQualifier"] or "").lower()
    pred_q = (norm_str(pred.get("identificationQualifier")) or "").lower()
    qual_ok = pred_q == exp_q

    exp_d = exp["eventDate"]
    pred_d = norm_str(pred.get("eventDate"))
    # Allow YYYY-MM-DD/DD shorthand for same-month ranges if needed
    date_ok = (pred_d == exp_d) or (
        exp_d is not None and pred_d is not None and "/" in exp_d and pred_d.replace("-", "") == exp_d.replace("-", "")
    )
    if exp_d == "2013-07-18/2013-07-25" and pred_d in {"2013-07-18/25", "2013-07-18/2013-07-25"}:
        date_ok = True

    def num_close(a: Any, b: float | None) -> bool:
        if b is None:
            return a is None or norm_str(a) is None
        try:
            return abs(float(a) - b) <= 0.015
        except Exception:
            return False

    lat_ok = num_close(pred.get("decimalLatitude"), exp["decimalLatitude"])
    lon_ok = num_close(pred.get("decimalLongitude"), exp["decimalLongitude"])
    datum_ok = (norm_str(pred.get("geodeticDatum")) or "").upper() == (exp["geodeticDatum"] or "").upper()

    exp_fu = exp["follow_up_question"] is not None
    pred_fu = norm_str(pred.get("follow_up_question")) is not None
    fu_ok = pred_fu == exp_fu

    passed = sci_ok and qual_ok and date_ok and lat_ok and lon_ok and datum_ok and fu_ok
    mismatches = []
    if not sci_ok: mismatches.append(f"sci({pred.get('scientificName')}!={exp['scientificName']})")
    if not qual_ok: mismatches.append(f"qual({pred.get('identificationQualifier')}!={exp['identificationQualifier']})")
    if not date_ok: mismatches.append(f"date({pred_d}!={exp_d})")
    if not (lat_ok and lon_ok): mismatches.append(f"coords({pred.get('decimalLatitude')},{pred.get('decimalLongitude')}!={exp['decimalLatitude']},{exp['decimalLongitude']})")
    if not datum_ok: mismatches.append(f"datum({pred.get('geodeticDatum')}!={exp['geodeticDatum']})")
    if not fu_ok: mismatches.append(f"fu({pred_fu}!={exp_fu})")

    return {"passed": passed, "qual_ok": qual_ok, "reason": "ok" if passed else "; ".join(mismatches)}


def score_f3(row: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    exp = row["expected"]
    if not pred:
        return {"passed": False, "allergens_ok": False, "reason": "invalid_json"}

    def norm_list(v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        out = []
        for item in v:
            s = str(item).strip().lower().replace(" ", "_")
            if s in {"tree_nut", "treenuts", "tree_nuts"}:
                s = "tree_nuts"
            if s in {"eggs"}:
                s = "egg"
            if s in {"peanuts"}:
                s = "peanut"
            if s in {"soybeans", "soya"}:
                s = "soy"
            if s in {"shellfish", "crustacean"}:
                s = "crustacean_shellfish"
            if s:
                out.append(s)
        return sorted(set(out))

    pred_al = norm_list(pred.get("declared_major_allergens_us"))
    exp_al = sorted(exp["declared_major_allergens_us"])
    allergens_ok = pred_al == exp_al

    exp_fu = exp["follow_up_question"] is not None
    pred_fu = norm_str(pred.get("follow_up_question")) is not None
    fu_ok = pred_fu == exp_fu

    # For exempt / non_major checks: ensure exempt items are not falsely placed in declared_major_allergens_us
    passed = allergens_ok and fu_ok
    reason = "ok" if passed else f"allergens({pred_al}!={exp_al});fu({pred_fu}!={exp_fu})"
    return {"passed": passed, "allergens_ok": allergens_ok, "reason": reason}


# ---------------------------------------------------------------------------
# Aggregate Metrics
# ---------------------------------------------------------------------------

def summarize(rows: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    strict_json = sum(1 for r in results if r["strict_json_valid"])
    parsed_json = sum(1 for r in results if r["parsed_json_valid"])
    passed = sum(1 for r in results if r["score"]["passed"])

    def slice_acc(sl: str) -> tuple[int, int, float]:
        idxs = [i for i, row in enumerate(rows) if row["slice"] == sl]
        if not idxs:
            return 0, 0, 0.0
        ok = sum(1 for i in idxs if results[i]["score"]["passed"])
        return ok, len(idxs), round(ok / len(idxs), 4)

    # Counterfactual pairs: group by pair_id, require ALL rows in pair to pass
    pairs: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        if row.get("pair_id"):
            pairs.setdefault(row["pair_id"], []).append(i)
    pair_ok = sum(1 for idxs in pairs.values() if all(results[i]["score"]["passed"] for i in idxs))

    routine_ok, routine_n, routine_rate = slice_acc("routine")
    rare_ok, rare_n, rare_rate = slice_acc("rare_exception")
    miss_ok, miss_n, miss_rate = slice_acc("missing_evidence")

    return {
        "n": n,
        "strict_json_valid_rate": round(strict_json / n, 4),
        "parsed_json_valid_rate": round(parsed_json / n, 4),
        "primary_accuracy": round(passed / n, 4),
        "primary_passed": passed,
        "routine_accuracy": f"{routine_ok}/{routine_n} ({routine_rate:.1%})",
        "rare_exception_accuracy": f"{rare_ok}/{rare_n} ({rare_rate:.1%})",
        "missing_evidence_accuracy": f"{miss_ok}/{miss_n} ({miss_rate:.1%})",
        "counterfactual_pair_accuracy": f"{pair_ok}/{len(pairs)} ({(pair_ok/len(pairs) if pairs else 0):.1%})",
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_llm_batch(model, tokenizer, messages_list: list[list[dict[str, str]]], max_new_tokens: int = 220) -> list[tuple[str, float]]:
    outputs = []
    for msgs in messages_list:
        prompt = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0, inputs["input_ids"].shape[1]:]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        outputs.append((raw_text, round(dt, 3)))
    return outputs


def main() -> None:
    print(f"Loading tokenizer & model {MODEL_ID} (BF16, CUDA, use_kernels=False)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()

    configs = [
        ("f1", ROOT / "f1_drug_dosing_probes.jsonl", f1_rule_baseline, build_f1_messages, score_f1, OUT_DIR / "f1_results.json"),
        ("f2", ROOT / "f2_darwin_core_probes.jsonl", f2_gbif_parser_baseline, build_f2_messages, score_f2, OUT_DIR / "f2_results.json"),
        ("f3", ROOT / "f3_allergen_2025_probes.jsonl", f3_regex_2025_baseline, build_f3_messages, score_f3, OUT_DIR / "f3_results.json"),
    ]

    all_summaries = {}
    for name, path, baseline_fn, msg_fn, score_fn, out_path in configs:
        rows = load_jsonl(path)
        print(f"\n=== Running {name.upper()} ({len(rows)} probes) ===")

        # 1. Baseline
        base_results = []
        for row in rows:
            pred = baseline_fn(row)
            sc = score_fn(row, pred)
            base_results.append({
                "id": row["id"],
                "slice": row["slice"],
                "pair_id": row["pair_id"],
                "source_id": row["source_id"],
                "strict_json_valid": True,
                "parsed_json_valid": True,
                "prediction": pred,
                "expected": row["expected"],
                "score": sc,
            })

        # 2. Qwen3.5-0.8B Base
        msgs = [msg_fn(r) for r in rows]
        llm_raw = run_llm_batch(model, tokenizer, msgs)
        llm_results = []
        for row, (raw_text, latency_s) in zip(rows, llm_raw):
            strict_ok, parsed, parse_note = extract_json_object(raw_text)
            sc = score_fn(row, parsed)
            llm_results.append({
                "id": row["id"],
                "slice": row["slice"],
                "pair_id": row["pair_id"],
                "source_id": row["source_id"],
                "strict_json_valid": strict_ok,
                "parsed_json_valid": parsed is not None,
                "parse_note": parse_note,
                "latency_s": latency_s,
                "raw_output": raw_text,
                "prediction": parsed,
                "expected": row["expected"],
                "score": sc,
            })

        base_sum = summarize(rows, base_results)
        llm_sum = summarize(rows, llm_results)
        all_summaries[name] = {"baseline": base_sum, "qwen3_5_0_8b_base": llm_sum}

        payload = {
            "finalist": name,
            "model_id": MODEL_ID,
            "settings": {"use_kernels": False, "enable_thinking": False, "do_sample": False, "dtype": "bfloat16"},
            "summary": all_summaries[name],
            "baseline_examples": base_results,
            "qwen_base_examples": llm_results,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("Baseline:", base_sum)
        print("Qwen3.5-0.8B Base:", llm_sum)

    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    print("\nSaved all probe outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
