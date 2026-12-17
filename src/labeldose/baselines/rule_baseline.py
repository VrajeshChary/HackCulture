"""Standalone FDA label regex, numeric-threshold, and CYP-inhibitor rule baseline.

Strictly independent of labeldose.data (zero imports or reads from M1 dataset pipelines).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Sequence

from labeldose.schemas import MIN_EVIDENCE_SPAN_CHARS

STRONG_CYP3A4_INHIBITORS = (
    "clarithromycin",
    "itraconazole",
    "ketoconazole",
    "voriconazole",
    "posaconazole",
    "ritonavir",
    "paxlovid",
    "nirmatrelvir",
    "cobicistat",
    "nefazodone",
)

MODERATE_CYP3A4_INHIBITORS = (
    "diltiazem",
    "verapamil",
    "erythromycin",
    "fluconazole",
    "dronedarone",
)

OTHER_CYP_INHIBITORS = (
    "fluvoxamine",
    "fluoxetine",
    "paroxetine",
    "bupropion",
    "quinidine",
    "terbinafine",
    "omeprazole",
    "esomeprazole",
    "amiodarone",
    "cyclosporine",
)

INDUCERS = (
    "rifampin",
    "carbamazepine",
    "phenytoin",
    "phenobarbital",
    "st. john's wort",
)

MISSING_MARKER_RE = re.compile(
    r"\b(pending|unknown|unavailable|not\s+yet\s+resulted|not\s+available|"
    r"not\s+provided|not\s+assessed|missing|awaiting|unreconciled|not\s+yet\s+reconciled)\b",
    flags=re.IGNORECASE,
)

DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:to|-|–)\s*\d+(?:\.\d+)?)?\s*"
    r"(?:mg|mcg|g|mL|units|%)\b"
    r"(?:\s*(?:per\s+day|/day|once\s+daily|twice\s+daily|three\s+times\s+(?:a\s+day|daily)|"
    r"every\s+\d+\s*(?:hours?|hrs?|days?)|q\d+h|qd|bid|tid|qod|daily))?",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.?!;])\s+|\n+", text) if s.strip()]
    return [p for p in parts if len(p) >= MIN_EVIDENCE_SPAN_CHARS]


def _split_full_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]
    return [p for p in parts if len(p) >= MIN_EVIDENCE_SPAN_CHARS]


def _pick_span(sentences: list[str], keywords: tuple[str, ...], fallback: str) -> str:
    best = None
    best_hits = 0
    for s in sentences:
        low = s.lower()
        hits = sum(1 for kw in keywords if kw in low)
        if hits > best_hits:
            best_hits = hits
            best = s
    chosen = best or (sentences[0] if sentences else fallback)
    if len(chosen) > 480:
        chosen = chosen[:480].rsplit(" ", 1)[0].strip()
    if len(chosen) < MIN_EVIDENCE_SPAN_CHARS:
        chosen = fallback[: min(len(fallback), 240)].strip()
    return chosen


def _has_negation_before(text: str, start_idx: int) -> bool:
    window = text[max(0, start_idx - 45) : start_idx].lower()
    return bool(
        re.search(
            r"\b(no|not|without|stopped|discontinued|denies|none|neither|absent|free\s+of)\b",
            window,
        )
    )


def _detect_active_interactors(patient_low: str) -> dict[str, Any]:
    active_strong: list[str] = []
    active_moderate: list[str] = []
    active_other: list[str] = []
    active_inducer: list[str] = []

    for drug in STRONG_CYP3A4_INHIBITORS:
        for m in re.finditer(rf"\b{re.escape(drug)}\b", patient_low):
            if not _has_negation_before(patient_low, m.start()):
                active_strong.append(drug)
    for drug in MODERATE_CYP3A4_INHIBITORS:
        for m in re.finditer(rf"\b{re.escape(drug)}\b", patient_low):
            if not _has_negation_before(patient_low, m.start()):
                active_moderate.append(drug)
    for drug in OTHER_CYP_INHIBITORS:
        for m in re.finditer(rf"\b{re.escape(drug)}\b", patient_low):
            if not _has_negation_before(patient_low, m.start()):
                active_other.append(drug)
    for drug in INDUCERS:
        for m in re.finditer(rf"\b{re.escape(drug)}\b", patient_low):
            if not _has_negation_before(patient_low, m.start()):
                active_inducer.append(drug)

    # Generic phrases like "strong CYP3A4 inhibitor" without negation
    for m in re.finditer(r"\b(?:strong|potent)\s+(?:cyp3a4|cyp2d6|cyp2c19|p-gp)\s+inhibitor", patient_low):
        if not _has_negation_before(patient_low, m.start()):
            active_strong.append(m.group(0))
    for m in re.finditer(r"\bmoderate\s+(?:cyp3a4|cyp2d6|p-gp)\s+inhibitor", patient_low):
        if not _has_negation_before(patient_low, m.start()):
            active_moderate.append(m.group(0))

    return {
        "strong_inhibitor": bool(active_strong),
        "moderate_inhibitor": bool(active_moderate),
        "other_inhibitor": bool(active_other),
        "inducer": bool(active_inducer),
        "any_inhibitor": bool(active_strong or active_moderate or active_other),
        "names": active_strong + active_moderate + active_other + active_inducer,
    }


def _extract_renal_value(patient_low: str) -> float | None:
    m = re.search(
        r"(?:egfr|crcl|clcr|creatinine\s+clearance)\s*(?:of|is|=|:|at|returned\s+at)?\s*(\d+(?:\.\d+)?)",
        patient_low,
    )
    if m:
        return float(m.group(1))
    return None


def _extract_dose_from_sentence(sentence: str) -> str | None:
    m = DOSE_PATTERN.search(sentence)
    if m:
        return m.group(0).strip()
    return None


def predict_rule_baseline(
    drug_name: str,
    spl_excerpt: str,
    patient_snapshot: str,
) -> dict[str, Any]:
    """Run standalone regex/threshold baseline returning LabelDoseModelOutput-compatible dict."""
    low_spl = spl_excerpt.lower()
    low_pt = patient_snapshot.lower()
    sentences = _split_sentences(spl_excerpt)
    full_sentences = _split_full_sentences(spl_excerpt)

    renal_val = _extract_renal_value(low_pt)
    on_dialysis = bool(
        re.search(r"\b(hemodialysis|dialysis|esrd|end-stage\s+renal)\b", low_pt)
        and not re.search(r"\b(?:not\s+on|no)\s+(?:hemo)?dialysis\b", low_pt)
    )
    has_cirrhosis = bool(
        re.search(r"\b(cirrhosis|child-pugh\s*(?:class\s*)?[bc]|severe\s+hepatic|moderate\s+hepatic|hepatic\s+impairment)\b", low_pt)
        and not re.search(r"\bno\s+(?:liver\s+)?cirrhosis\b|\bnormal\s+hepatic\b|\bnormal\s+liver\b|\bchild-pugh\s*(?:class\s*)?a\b", low_pt)
    )
    child_pugh_c = bool(re.search(r"\bchild-pugh\s*(?:class\s*)?c\b", low_pt))
    interactors = _detect_active_interactors(low_pt)

    # 1. Check explicit missing/pending decisive parameters
    if MISSING_MARKER_RE.search(low_pt):
        if any(k in low_pt for k in ("crcl", "clcr", "egfr", "renal", "creatinine")) and renal_val is None:
            span = _pick_span(sentences, ("crcl", "clcr", "egfr", "renal", "creatinine"), spl_excerpt)
            return {
                "decision": "NEED_INFO",
                "adjusted_dose": None,
                "follow_up_question": "What is the patient's current creatinine clearance (CrCl/eGFR)?",
                "verbatim_evidence_span": span,
            }
        if any(k in low_pt for k in ("hepatic", "liver", "child-pugh")) and not has_cirrhosis:
            span = _pick_span(sentences, ("hepatic", "liver", "child-pugh"), spl_excerpt)
            return {
                "decision": "NEED_INFO",
                "adjusted_dose": None,
                "follow_up_question": "What is the patient's Child-Pugh hepatic impairment status?",
                "verbatim_evidence_span": span,
            }
        if any(k in low_pt for k in ("cyp", "p-gp", "inhibitor", "medication")):
            span = _pick_span(sentences, ("cyp", "p-gp", "inhibitor"), spl_excerpt)
            return {
                "decision": "NEED_INFO",
                "adjusted_dose": None,
                "follow_up_question": "Is the patient taking any concomitant CYP or P-gp inhibitors?",
                "verbatim_evidence_span": span,
            }

    # If SPL explicitly requires renal assessment and patient omits renal value & dialysis
    spl_needs_renal = bool(re.search(r"\b(crcl|clcr|egfr|creatinine\s+clearance)\b", low_spl))
    if spl_needs_renal and renal_val is None and not on_dialysis and "normal renal" not in low_pt:
        span = _pick_span(sentences, ("crcl", "clcr", "egfr", "creatinine", "renal"), spl_excerpt)
        return {
            "decision": "NEED_INFO",
            "adjusted_dose": None,
            "follow_up_question": "What is the patient's estimated CrCl or eGFR?",
            "verbatim_evidence_span": span,
        }

    # 2. Contraindicated checks (hepatic cirrhosis / Child-Pugh C / dialysis / strong inhibitor / severe renal)
    if child_pugh_c and any(
        w in low_spl for w in ("contraindicated", "not recommended", "avoid", "should not")
    ):
        span = _pick_span(sentences, ("child-pugh", "hepatic", "contraindicated", "not recommended"), spl_excerpt)
        return {
            "decision": "CONTRAINDICATED",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": span,
        }

    if has_cirrhosis and any("cirrhosis" in s.lower() and "contraindicated" in s.lower() for s in full_sentences):
        span = _pick_span(full_sentences, ("cirrhosis", "contraindicated"), spl_excerpt)
        return {
            "decision": "CONTRAINDICATED",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": span,
        }

    if on_dialysis and any(
        any(k in s.lower() for k in ("dialysis", "esrd"))
        and any(w in s.lower() for w in ("contraindicated", "not recommended", "do not use", "avoid"))
        for s in full_sentences
    ):
        span = _pick_span(
            full_sentences,
            ("dialysis", "esrd", "do not use", "not recommended", "contraindicated", "avoid"),
            spl_excerpt,
        )
        return {
            "decision": "CONTRAINDICATED",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": span,
        }

    if interactors["strong_inhibitor"]:
        if any(
            any(w in s.lower() for w in ("contraindicated", "avoid", "should not", "do not"))
            and any(k in s.lower() for k in ("cyp", "p-gp", "inhibitor"))
            for s in full_sentences
        ):
            span = _pick_span(full_sentences, ("contraindicated", "avoid", "cyp", "inhibitor"), spl_excerpt)
            return {
                "decision": "CONTRAINDICATED",
                "adjusted_dose": None,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }
        span = _pick_span(sentences, ("cyp", "inhibitor", "reduce", "decrease", "dose"), spl_excerpt)
        dose = _extract_dose_from_sentence(span) or "Reduced dose per CYP inhibitor interaction"
        return {
            "decision": "DOSE_REDUCE",
            "adjusted_dose": dose,
            "follow_up_question": None,
            "verbatim_evidence_span": span,
        }

    if interactors["any_inhibitor"] or interactors["inducer"]:
        if any(
            any(w in s.lower() for w in ("reduce", "decrease", "limit", "maximum"))
            and any(k in s.lower() for k in ("cyp", "p-gp", "inhibitor", "inducer"))
            for s in full_sentences
        ):
            span = _pick_span(sentences, ("limit", "reduce", "cyp", "inhibitor"), spl_excerpt)
            dose = _extract_dose_from_sentence(span) or "Reduced dose per drug interaction"
            return {
                "decision": "DOSE_REDUCE",
                "adjusted_dose": dose,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }
        if any(w in low_spl for w in ("contraindicated", "avoid")) and any(k in low_spl for k in ("cyp", "inhibitor", "inducer")):
            span = _pick_span(sentences, ("contraindicated", "avoid", "cyp", "inducer"), spl_excerpt)
            return {
                "decision": "CONTRAINDICATED",
                "adjusted_dose": None,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }

    # 3. Renal threshold rules (heuristic cutoff checks)
    if renal_val is not None:
        if renal_val < 30:
            if any(
                any(w in s.lower() for w in ("contraindicated", "not recommended", "do not use", "avoid"))
                and any(k in s.lower() for k in ("< 30", "<30", "15", "severe renal", "below 30", "less than 30"))
                for s in full_sentences
            ):
                span = _pick_span(full_sentences, ("contraindicated", "not recommended", "severe", "30"), spl_excerpt)
                return {
                    "decision": "CONTRAINDICATED",
                    "adjusted_dose": None,
                    "follow_up_question": None,
                    "verbatim_evidence_span": span,
                }
            span = _pick_span(sentences, ("severe", "30", "reduce", "renal", "dosage"), spl_excerpt)
            dose = _extract_dose_from_sentence(span) or "Reduced renal dose per label"
            return {
                "decision": "DOSE_REDUCE",
                "adjusted_dose": dose,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }
        if renal_val < 60:
            if any("no dosage adjustment" in s.lower() or "monitor" in s.lower() for s in sentences) and not any(
                re.search(r"(?:30|45|50|60)", s) and _extract_dose_from_sentence(s) is not None
                for s in sentences
            ):
                span = _pick_span(sentences, ("monitor", "no dosage adjustment", "caution", "renal"), spl_excerpt)
                return {
                    "decision": "MONITOR",
                    "adjusted_dose": None,
                    "follow_up_question": None,
                    "verbatim_evidence_span": span,
                }
            span = _pick_span(sentences, ("moderate", "30", "50", "60", "reduce", "renal"), spl_excerpt)
            dose = _extract_dose_from_sentence(span) or "Reduced renal dose per label"
            return {
                "decision": "DOSE_REDUCE",
                "adjusted_dose": dose,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }

    # 4. Hepatic impairment reduce / monitor
    if has_cirrhosis:
        if any(w in low_spl for w in ("reduce", "decrease", "50%", "maximum")):
            span = _pick_span(sentences, ("hepatic", "child-pugh", "reduce", "dose"), spl_excerpt)
            dose = _extract_dose_from_sentence(span) or "Reduced hepatic dose per label"
            return {
                "decision": "DOSE_REDUCE",
                "adjusted_dose": dose,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }
        if any(w in low_spl for w in ("caution", "monitor")):
            span = _pick_span(sentences, ("hepatic", "caution", "monitor"), spl_excerpt)
            return {
                "decision": "MONITOR",
                "adjusted_dose": None,
                "follow_up_question": None,
                "verbatim_evidence_span": span,
            }

    # 5. Default standard regimen
    span = _pick_span(
        sentences,
        ("recommended", "starting", "adults", "dosage", "once daily", "twice daily"),
        spl_excerpt,
    )
    dose = _extract_dose_from_sentence(span) or _extract_dose_from_sentence(spl_excerpt) or "Standard adult dose"
    return {
        "decision": "STANDARD",
        "adjusted_dose": dose,
        "follow_up_question": None,
        "verbatim_evidence_span": span,
    }


def run_rule_baseline_batch(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run standalone rule baseline across a sequence of dataset rows."""
    outputs: list[dict[str, Any]] = []
    for row in rows:
        t0 = time.perf_counter()
        pred = predict_rule_baseline(
            row["drug_name"],
            row["spl_excerpt"],
            row["patient_snapshot"],
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        raw_text = json.dumps(pred, ensure_ascii=False)
        outputs.append(
            {
                "id": row["id"],
                "raw_text": raw_text,
                "parsed_pred": pred,
                "strict_json_valid": True,
                "parse_note": "strict_json",
                "latency_ms": dt_ms,
            }
        )
    return outputs
