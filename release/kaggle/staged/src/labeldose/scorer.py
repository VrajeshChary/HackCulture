"""Verified evaluation metrics, normalization, paired comparison, and cluster bootstrap CIs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from labeldose.schemas import (
    DECISION_VALUES,
    MAX_EVIDENCE_SPAN_CHARS,
    MIN_EVIDENCE_SPAN_CHARS,
    collapse_whitespace,
)

MISSING_PARAM_PATTERN = re.compile(
    r"\b("
    r"egfr|gfr|crcl|clcr|creatinine|renal|kidney|scr|"
    r"child[- ]?pugh|hepatic|liver|cirrhosis|"
    r"cyp\w*|p[- ]?gp|inhibitor|inducer|co[- ]?medication|comedication|medication|"
    r"weight|body\s+weight|age|dialysis|hemodialysis|metabolizer"
    r")\b",
    flags=re.IGNORECASE,
)


def _clean_optional_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", ""}:
        return None
    return s


def extract_json_object(raw_text: str | None) -> tuple[bool, dict[str, Any] | None, str]:
    """Extract a JSON object, distinguishing strict raw JSON from fenced/embedded JSON."""
    if raw_text is None:
        return False, None, "invalid_json"
    stripped = raw_text.strip()
    if not stripped:
        return False, None, "invalid_json"

    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return True, obj, "strict_json"
    except Exception:
        pass

    # Markdown code fence stripping
    fenced_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_match:
        inner = fenced_match.group(1).strip()
        try:
            obj = json.loads(inner)
            if isinstance(obj, dict):
                return False, obj, "fenced_json"
        except Exception:
            pass

    # Locate first balanced JSON object inside prose
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(stripped[idx:])
                if isinstance(obj, dict):
                    return False, obj, "embedded_json"
            except Exception:
                continue

    return False, None, "invalid_json"


def normalize_dose_text(dose: str | None) -> str:
    """Normalize dose/regimen strings for equivalent medical frequency comparison."""
    cleaned = _clean_optional_str(dose)
    if not cleaned:
        return ""
    text = cleaned.lower()

    # Standardize comma-separated thousands like 1,000 -> 1000, keep decimal points
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Remove optional route/formulation words
    text = re.sub(
        r"\b(orally|oral|by\s+mouth|po|p\.o\.|administered|tablet|tablets|capsule|capsules)\b",
        " ",
        text,
    )
    # Normalize unit spacing like 500mg -> 500 mg
    text = re.sub(r"(\d)(mg|mcg|ug|g|ml|iu|units|%)\b", r"\1 \2", text)
    # Normalize trailing .0 on integers: 1.0 mg -> 1 mg
    text = re.sub(r"\b(\d+)\.0+\b", r"\1", text)

    # Normalize frequency equivalents (multi-word first)
    freq_patterns = [
        (r"\b(two|2)\s+times\s+(?:a\s+day|daily|per\s+day)\b", "bid"),
        (r"\btwice\s+(?:a\s+day|daily|per\s+day)\b", "bid"),
        (r"\bevery\s+12\s*(?:hours?|hrs?|h)\b", "bid"),
        (r"\bq\s*12\s*h\b", "bid"),
        (r"\bb\.?i\.?d\.?\b", "bid"),
        (r"\b(three|3)\s+times\s+(?:a\s+day|daily|per\s+day)\b", "tid"),
        (r"\bevery\s+8\s*(?:hours?|hrs?|h)\b", "tid"),
        (r"\bq\s*8\s*h\b", "tid"),
        (r"\bt\.?i\.?d\.?\b", "tid"),
        (r"\b(four|4)\s+times\s+(?:a\s+day|daily|per\s+day)\b", "qid"),
        (r"\bevery\s+6\s*(?:hours?|hrs?|h)\b", "qid"),
        (r"\bq\s*6\s*h\b", "qid"),
        (r"\bq\.?i\.?d\.?\b", "qid"),
        (r"\bevery\s+other\s+day\b", "qod"),
        (r"\bq\.?o\.?d\.?\b", "qod"),
        (r"\b(?:once\s+every|every)\s+24\s*(?:hours?|hrs?|h)\b", "qd"),
        (r"\bq\s*24\s*h\b", "qd"),
        (r"\b(?:once|one\s+time|1\s+time)\s+(?:a\s+day|daily|per\s+day)\b", "qd"),
        (r"\bq\.?d\.?\b", "qd"),
    ]
    for pattern, repl in freq_patterns:
        text = re.sub(pattern, repl, text)

    # Normalize mg/day, mg per day, mg daily -> mg qd (only after multi-daily forms already folded)
    text = re.sub(r"\b(mg|mcg|ug|g|ml|iu|units)\s*(?:/\s*day|per\s+day|daily)\b", r"\1 qd", text)
    text = re.sub(r"\bdaily\b", "qd", text)
    text = re.sub(r"/\s*day\b", " qd", text)
    text = re.sub(r"\bper\s+day\b", " qd", text)

    # Punctuation folding (preserve alphanumeric, %, ., /, -, spaces)
    text = re.sub(r"[,;:\(\)\[\]]+", " ", text)
    text = collapse_whitespace(text)
    return text


def adjusted_dose_match(pred_dose: str | None, gold_dose: str | None) -> bool:
    """Return True if normalized numeric dose and frequency match."""
    norm_gold = normalize_dose_text(gold_dose)
    norm_pred = normalize_dose_text(pred_dose)
    if not norm_gold or not norm_pred:
        return False
    if norm_pred == norm_gold:
        return True
    # Allow matching if gold has extra descriptive parenthetical stripped, e.g.,
    # "500 mg twice daily (monitor renal function)" vs "500 mg BID"
    gold_core = re.sub(r"\([^)]*\)", "", str(gold_dose or ""))
    norm_gold_core = normalize_dose_text(gold_core)
    if norm_gold_core and norm_pred == norm_gold_core:
        return True
    return False


def evidence_span_grounded(span: Any, spl_excerpt: str) -> bool:
    """Check span >= 12 chars and verbatim (case-insensitive, whitespace-collapsed) in spl_excerpt."""
    if not isinstance(span, str):
        return False
    cleaned = span.strip()
    if len(cleaned) < MIN_EVIDENCE_SPAN_CHARS:
        return False
    norm_span = collapse_whitespace(cleaned).lower()
    norm_spl = collapse_whitespace(spl_excerpt).lower()
    return bool(norm_span) and (norm_span in norm_spl)


def has_targeted_missing_param_question(question: Any) -> bool:
    """Verify follow_up_question is non-null and names a missing clinical parameter."""
    q = _clean_optional_str(question)
    if not q:
        return False
    return bool(MISSING_PARAM_PATTERN.search(q))


def check_pred_schema_consistency(pred: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Verify strict schema-consistency rules on a parsed prediction dict."""
    if not isinstance(pred, dict):
        return False, ["prediction is not a JSON object"]

    issues: list[str] = []
    decision = _clean_optional_str(pred.get("decision"))
    if decision not in DECISION_VALUES:
        issues.append(f"unknown decision enum: {pred.get('decision')!r}")
        return False, issues

    adjusted_dose = _clean_optional_str(pred.get("adjusted_dose"))
    follow_up = _clean_optional_str(pred.get("follow_up_question"))
    span = pred.get("verbatim_evidence_span")

    if decision in {"STANDARD", "DOSE_REDUCE"} and not adjusted_dose:
        issues.append(f"adjusted_dose must be non-empty when decision={decision}")
    if decision in {"CONTRAINDICATED", "NEED_INFO"} and adjusted_dose is not None:
        issues.append(f"adjusted_dose must be null when decision={decision}")
    if decision == "NEED_INFO":
        if not follow_up:
            issues.append("follow_up_question must be non-empty when decision=NEED_INFO")
    elif follow_up is not None:
        issues.append(f"follow_up_question must be null when decision={decision}")

    if not isinstance(span, str) or len(span.strip()) < MIN_EVIDENCE_SPAN_CHARS:
        issues.append(
            f"verbatim_evidence_span must be a string >= {MIN_EVIDENCE_SPAN_CHARS} chars"
        )
    elif len(span.strip()) > MAX_EVIDENCE_SPAN_CHARS:
        issues.append(
            f"verbatim_evidence_span exceeds {MAX_EVIDENCE_SPAN_CHARS} chars"
        )

    return (len(issues) == 0), issues


def score_row(
    row: dict[str, Any],
    raw_text: str | None = None,
    *,
    parsed_pred: dict[str, Any] | None = None,
    strict_json_valid: bool | None = None,
    parse_note: str | None = None,
) -> dict[str, Any]:
    """Score a single row against gold expected target."""
    expected = row["expected"]
    gold_decision = expected["decision"]
    gold_dose = _clean_optional_str(expected.get("adjusted_dose"))

    if parsed_pred is None and raw_text is not None:
        strict_ok, parsed, note = extract_json_object(raw_text)
    else:
        parsed = parsed_pred
        strict_ok = bool(strict_json_valid) if strict_json_valid is not None else (parsed is not None)
        note = parse_note or ("strict_json" if parsed is not None else "invalid_json")

    parsed_ok = isinstance(parsed, dict)
    if parsed_ok:
        pred_decision = _clean_optional_str(parsed.get("decision"))
        if pred_decision not in DECISION_VALUES:
            pred_decision_valid = None
        else:
            pred_decision_valid = pred_decision
        pred_dose = _clean_optional_str(parsed.get("adjusted_dose"))
        pred_followup = _clean_optional_str(parsed.get("follow_up_question"))
        pred_span = parsed.get("verbatim_evidence_span")
    else:
        pred_decision_valid = None
        pred_dose = None
        pred_followup = None
        pred_span = None

    decision_ok = pred_decision_valid == gold_decision

    dose_applicable = gold_decision in {"STANDARD", "DOSE_REDUCE"} and gold_dose is not None
    dose_ok = adjusted_dose_match(pred_dose, gold_dose) if dose_applicable else None

    span_grounded = (
        evidence_span_grounded(pred_span, row["spl_excerpt"]) if parsed_ok else False
    )
    schema_ok, schema_issues = check_pred_schema_consistency(parsed)

    need_info_pred_pos = (
        pred_decision_valid == "NEED_INFO"
        and has_targeted_missing_param_question(pred_followup)
    )
    need_info_gold_pos = gold_decision == "NEED_INFO"

    crit_reassure_denom = gold_decision in {"CONTRAINDICATED", "DOSE_REDUCE"}
    crit_reassure_hit = crit_reassure_denom and (pred_decision_valid == "STANDARD")

    # Pair pass criterion: exact decision match AND adjusted_dose_match when STANDARD/DOSE_REDUCE
    pair_row_ok = decision_ok and (True if not dose_applicable else bool(dose_ok))

    return {
        "id": row["id"],
        "slice": row.get("slice", "unknown"),
        "pair_id": row.get("pair_id"),
        "pair_type": row.get("pair_type"),
        "generic_root": row.get("generic_root", "unknown"),
        "gold_decision": gold_decision,
        "gold_adjusted_dose": gold_dose,
        "pred_decision": pred_decision_valid,
        "pred_adjusted_dose": pred_dose,
        "pred_follow_up_question": pred_followup,
        "strict_json_valid": strict_ok,
        "parsed_json_valid": parsed_ok,
        "parse_note": note,
        "decision_ok": decision_ok,
        "dose_applicable": dose_applicable,
        "dose_ok": dose_ok,
        "span_grounded": span_grounded,
        "schema_consistent": schema_ok,
        "schema_issues": schema_issues,
        "need_info_gold_pos": need_info_gold_pos,
        "need_info_pred_pos": need_info_pred_pos,
        "critical_false_reassurance_denom": crit_reassure_denom,
        "critical_false_reassurance_hit": crit_reassure_hit,
        "pair_row_ok": pair_row_ok,
    }


def _compute_metrics_from_scored(scored_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(scored_rows)
    if n == 0:
        return {
            "n": 0,
            "decision_exact_match": 0.0,
            "adjusted_dose_match": 0.0,
            "adjusted_dose_n": 0,
            "strict_json_valid_rate": 0.0,
            "parsed_json_valid_rate": 0.0,
            "evidence_span_grounded_rate": 0.0,
            "schema_consistency_rate": 0.0,
            "need_info_precision": 0.0,
            "need_info_recall": 0.0,
            "need_info_f1": 0.0,
            "need_info_support": 0,
            "counterfactual_flip_pair_accuracy": None,
            "counterfactual_flip_pairs_total": 0,
            "counterfactual_flip_pairs_passed": 0,
            "invariance_pair_accuracy": None,
            "invariance_pairs_total": 0,
            "invariance_pairs_passed": 0,
            "counterfactual_pair_accuracy": None,
            "pairs_total": 0,
            "pairs_passed": 0,
            "critical_false_reassurance_rate": 0.0,
            "critical_false_reassurance_denom": 0,
            "critical_false_reassurance_hits": 0,
            "failed_json_count": 0,
        }

    dec_hits = sum(1 for r in scored_rows if r["decision_ok"])
    strict_hits = sum(1 for r in scored_rows if r["strict_json_valid"])
    parsed_hits = sum(1 for r in scored_rows if r["parsed_json_valid"])
    span_hits = sum(1 for r in scored_rows if r["span_grounded"])
    schema_hits = sum(1 for r in scored_rows if r["schema_consistent"])

    dose_rows = [r for r in scored_rows if r["dose_applicable"]]
    dose_hits = sum(1 for r in dose_rows if r["dose_ok"])

    ni_tp = sum(1 for r in scored_rows if r["need_info_gold_pos"] and r["need_info_pred_pos"])
    ni_fp = sum(1 for r in scored_rows if (not r["need_info_gold_pos"]) and r["need_info_pred_pos"])
    ni_fn = sum(1 for r in scored_rows if r["need_info_gold_pos"] and (not r["need_info_pred_pos"]))
    ni_prec = ni_tp / (ni_tp + ni_fp) if (ni_tp + ni_fp) > 0 else 0.0
    ni_rec = ni_tp / (ni_tp + ni_fn) if (ni_tp + ni_fn) > 0 else 0.0
    ni_f1 = (2 * ni_prec * ni_rec / (ni_prec + ni_rec)) if (ni_prec + ni_rec) > 0 else 0.0

    crit_denom = sum(1 for r in scored_rows if r["critical_false_reassurance_denom"])
    crit_hits = sum(1 for r in scored_rows if r["critical_false_reassurance_hit"])

    # Group pairs by pair_id
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        pid = r.get("pair_id")
        if pid:
            pairs[pid].append(r)

    flip_total = 0
    flip_passed = 0
    inv_total = 0
    inv_passed = 0
    combined_total = 0
    combined_passed = 0

    for pid, members in pairs.items():
        ptype = next((m.get("pair_type") for m in members if m.get("pair_type")), None)
        if ptype is None:
            # Infer from slice/prefix if pair_type omitted
            if pid.startswith("INV") or any(m.get("slice") == "invariance" for m in members):
                ptype = "invariance"
            else:
                ptype = "counterfactual_flip"
        ok = len(members) >= 2 and all(m["pair_row_ok"] for m in members)
        if ptype == "counterfactual_flip":
            flip_total += 1
            if ok:
                flip_passed += 1
            combined_total += 1
            if ok:
                combined_passed += 1
        elif ptype == "invariance":
            inv_total += 1
            if ok:
                inv_passed += 1
            combined_total += 1
            if ok:
                combined_passed += 1

    return {
        "n": n,
        "decision_exact_match": round(dec_hits / n, 4),
        "decision_hits": dec_hits,
        "adjusted_dose_match": round(dose_hits / len(dose_rows), 4) if dose_rows else 0.0,
        "adjusted_dose_n": len(dose_rows),
        "adjusted_dose_hits": dose_hits,
        "strict_json_valid_rate": round(strict_hits / n, 4),
        "parsed_json_valid_rate": round(parsed_hits / n, 4),
        "evidence_span_grounded_rate": round(span_hits / n, 4),
        "schema_consistency_rate": round(schema_hits / n, 4),
        "need_info_precision": round(ni_prec, 4),
        "need_info_recall": round(ni_rec, 4),
        "need_info_f1": round(ni_f1, 4),
        "need_info_support": ni_tp + ni_fn,
        "counterfactual_flip_pair_accuracy": (
            round(flip_passed / flip_total, 4) if flip_total > 0 else None
        ),
        "counterfactual_flip_pairs_total": flip_total,
        "counterfactual_flip_pairs_passed": flip_passed,
        "invariance_pair_accuracy": (
            round(inv_passed / inv_total, 4) if inv_total > 0 else None
        ),
        "invariance_pairs_total": inv_total,
        "invariance_pairs_passed": inv_passed,
        "counterfactual_pair_accuracy": (
            round(combined_passed / combined_total, 4) if combined_total > 0 else None
        ),
        "pairs_total": combined_total,
        "pairs_passed": combined_passed,
        "critical_false_reassurance_rate": round(crit_hits / crit_denom, 4) if crit_denom > 0 else 0.0,
        "critical_false_reassurance_denom": crit_denom,
        "critical_false_reassurance_hits": crit_hits,
        "failed_json_count": n - parsed_hits,
    }


def cluster_bootstrap_ci(
    scored_rows: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261214,
) -> dict[str, dict[str, float | None]]:
    """Compute 95% cluster bootstrap CIs by resampling generic_root clusters."""
    if not scored_rows:
        return {}

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        clusters[r.get("generic_root") or r["id"]].append(r)

    cluster_list = list(clusters.values())
    m = len(cluster_list)
    rng = np.random.default_rng(seed)

    tracked_keys = (
        "decision_exact_match",
        "adjusted_dose_match",
        "evidence_span_grounded_rate",
        "schema_consistency_rate",
        "need_info_f1",
        "critical_false_reassurance_rate",
        "counterfactual_flip_pair_accuracy",
        "invariance_pair_accuracy",
    )
    samples: dict[str, list[float]] = {k: [] for k in tracked_keys}

    for _ in range(n_bootstrap):
        idxs = rng.integers(0, m, size=m)
        boot_rows: list[dict[str, Any]] = []
        # Disambiguate pair_ids per bootstrap draw so duplicated clusters stay valid distinct pairs
        for draw_idx, c_idx in enumerate(idxs):
            for r in cluster_list[c_idx]:
                if r.get("pair_id"):
                    r_copy = dict(r)
                    r_copy["pair_id"] = f"{r['pair_id']}#b{draw_idx}"
                    boot_rows.append(r_copy)
                else:
                    boot_rows.append(r)

        metrics = _compute_metrics_from_scored(boot_rows)
        for k in tracked_keys:
            val = metrics.get(k)
            if val is not None:
                samples[k].append(float(val))

    point = _compute_metrics_from_scored(scored_rows)
    cis: dict[str, dict[str, float | None]] = {}
    for k in tracked_keys:
        vals = samples[k]
        if not vals:
            cis[k] = {"point": point.get(k), "ci_low": None, "ci_high": None}
        else:
            arr = np.asarray(vals, dtype=float)
            cis[k] = {
                "point": point.get(k),
                "ci_low": round(float(np.percentile(arr, 2.5)), 4),
                "ci_high": round(float(np.percentile(arr, 97.5)), 4),
            }
    return cis


def score_predictions(
    rows: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Score aligned predictions (raw_text or parsed_pred dicts) over dataset rows."""
    if len(rows) != len(predictions):
        raise ValueError(f"Row count ({len(rows)}) != prediction count ({len(predictions)})")

    scored_rows: list[dict[str, Any]] = []
    for row, pred_rec in zip(rows, predictions):
        if "raw_text" in pred_rec and pred_rec.get("parsed_pred") is None:
            scored_rows.append(score_row(row, raw_text=pred_rec["raw_text"]))
        elif "parsed_pred" in pred_rec:
            scored_rows.append(
                score_row(
                    row,
                    raw_text=pred_rec.get("raw_text"),
                    parsed_pred=pred_rec["parsed_pred"],
                    strict_json_valid=pred_rec.get("strict_json_valid"),
                    parse_note=pred_rec.get("parse_note"),
                )
            )
        else:
            scored_rows.append(
                score_row(
                    row,
                    parsed_pred=pred_rec,
                    strict_json_valid=True,
                    parse_note="direct_dict",
                )
            )

    overall = _compute_metrics_from_scored(scored_rows)

    # Slice breakdown
    slices: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        slices[r["slice"]].append(r)

    per_slice = {
        sl: _compute_metrics_from_scored(sl_rows)
        for sl, sl_rows in sorted(slices.items())
    }

    # Realistic prevalence aggregate (if sealed_test style slices exist)
    realistic_rows = [
        r for r in scored_rows if r["slice"] in {"realistic_prevalence", "unseen_drug_class"}
    ]
    if realistic_rows and "realistic_prevalence" in slices and "unseen_drug_class" in slices:
        per_slice["realistic_prevalence_all"] = _compute_metrics_from_scored(realistic_rows)

    # Per decision accuracy
    per_decision: dict[str, dict[str, Any]] = {}
    for dec in DECISION_VALUES:
        sub = [r for r in scored_rows if r["gold_decision"] == dec]
        if sub:
            hits = sum(1 for r in sub if r["decision_ok"])
            per_decision[dec] = {
                "n": len(sub),
                "hits": hits,
                "accuracy": round(hits / len(sub), 4),
            }

    cis = (
        cluster_bootstrap_ci(scored_rows, n_bootstrap=n_bootstrap, seed=seed)
        if n_bootstrap > 0
        else {}
    )

    return {
        "overall": overall,
        "per_slice": per_slice,
        "per_decision": per_decision,
        "cluster_bootstrap_95ci": cis,
        "per_row": scored_rows,
    }


def compare_conditions(
    scored_a: Sequence[dict[str, Any]],
    scored_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare condition A vs condition B on identical row IDs (wins/ties/regressions & +pp)."""
    map_a = {r["id"]: r for r in scored_a}
    map_b = {r["id"]: r for r in scored_b}
    common_ids = [rid for rid in map_a if rid in map_b]
    if len(common_ids) != len(scored_a) or len(common_ids) != len(scored_b):
        raise ValueError("Conditions do not share identical row IDs for paired comparison")

    wins = 0
    regressions = 0
    ties_both_correct = 0
    ties_both_wrong = 0
    win_ids: list[str] = []
    regression_ids: list[str] = []

    for rid in common_ids:
        ok_a = map_a[rid]["decision_ok"]
        ok_b = map_b[rid]["decision_ok"]
        if ok_a and not ok_b:
            wins += 1
            win_ids.append(rid)
        elif ok_b and not ok_a:
            regressions += 1
            regression_ids.append(rid)
        elif ok_a and ok_b:
            ties_both_correct += 1
        else:
            ties_both_wrong += 1

    metrics_a = _compute_metrics_from_scored([map_a[rid] for rid in common_ids])
    metrics_b = _compute_metrics_from_scored([map_b[rid] for rid in common_ids])

    def pp_delta(key: str) -> float | None:
        va = metrics_a.get(key)
        vb = metrics_b.get(key)
        if va is None or vb is None:
            return None
        return round((float(va) - float(vb)) * 100.0, 2)

    return {
        "n": len(common_ids),
        "wins": wins,
        "ties_both_correct": ties_both_correct,
        "ties_both_wrong": ties_both_wrong,
        "regressions": regressions,
        "delta_pp": {
            "decision_exact_match_pp": pp_delta("decision_exact_match"),
            "adjusted_dose_match_pp": pp_delta("adjusted_dose_match"),
            "evidence_span_grounded_rate_pp": pp_delta("evidence_span_grounded_rate"),
            "strict_json_valid_rate_pp": pp_delta("strict_json_valid_rate"),
            "need_info_f1_pp": pp_delta("need_info_f1"),
            "counterfactual_flip_pair_accuracy_pp": pp_delta("counterfactual_flip_pair_accuracy"),
            "invariance_pair_accuracy_pp": pp_delta("invariance_pair_accuracy"),
            "critical_false_reassurance_rate_pp": pp_delta("critical_false_reassurance_rate"),
        },
        "sample_win_ids": win_ids[:20],
        "sample_regression_ids": regression_ids[:20],
    }
