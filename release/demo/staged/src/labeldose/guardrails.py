"""Deterministic verification, span-offset localization, and safety guardrails for LabelDose."""

from __future__ import annotations

import re
from typing import Any, Literal

from labeldose.schemas import (
    CANONICAL_GUARDRAIL_FLAGS,
    DECISION_VALUES,
    DISCLAIMER_TEXT,
    MAX_EVIDENCE_SPAN_CHARS,
    MIN_EVIDENCE_SPAN_CHARS,
    LabelDoseAppResponse,
    LabelDoseInput,
    collapse_whitespace,
)
from labeldose.scorer import extract_json_object

InferenceMode = Literal["live_adapted", "live_base", "saved_replay", "rule_baseline"]

INVALID_JSON_FALLBACK_QUESTION = (
    "Model output could not be verified; please verify the label renal/hepatic/CYP criteria manually."
)


def _clean_optional_str(val: Any) -> str | None:
    if val is None or isinstance(val, (list, dict)):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", ""}:
        return None
    return s


def _build_collapsed_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace to single spaces while tracking original char indices."""
    chars: list[str] = []
    orig_indices: list[int] = []
    in_space = True
    for idx, ch in enumerate(text):
        if ch.isspace():
            if not in_space:
                chars.append(" ")
                orig_indices.append(idx)
                in_space = True
        else:
            chars.append(ch)
            orig_indices.append(idx)
            in_space = False
    if chars and chars[-1] == " ":
        chars.pop()
        orig_indices.pop()
    return "".join(chars), orig_indices


def find_span_offsets(span: str | None, spl_excerpt: str) -> tuple[int | None, int | None]:
    """Find exact (span_start, span_end) character offsets in spl_excerpt."""
    if not span:
        return None, None
    cleaned = span.strip()
    if len(cleaned) < MIN_EVIDENCE_SPAN_CHARS:
        return None, None

    # 1. Exact substring match
    idx = spl_excerpt.find(cleaned)
    if idx != -1:
        return idx, idx + len(cleaned)

    # 2. Case-insensitive exact match (tracking original char indices across length-changing .lower())
    low_chars: list[str] = []
    low_orig_map: list[int] = []
    for orig_idx, ch in enumerate(spl_excerpt):
        for lc in ch.lower():
            low_chars.append(lc)
            low_orig_map.append(orig_idx)
    low_spl = "".join(low_chars)
    low_span = cleaned.lower()
    idx = low_spl.find(low_span)
    if idx != -1 and low_span:
        start_orig = low_orig_map[idx]
        end_orig = low_orig_map[idx + len(low_span) - 1] + 1
        return start_orig, end_orig

    # 3. Whitespace-collapsed case-insensitive match mapped back to original offsets
    norm_spl, orig_map = _build_collapsed_map(spl_excerpt)
    norm_span = collapse_whitespace(cleaned)
    if not norm_span or len(norm_span) < MIN_EVIDENCE_SPAN_CHARS:
        return None, None
    low_norm_chars: list[str] = []
    low_norm_orig_map: list[int] = []
    for ch, orig_idx in zip(norm_spl, orig_map):
        for lc in ch.lower():
            low_norm_chars.append(lc)
            low_norm_orig_map.append(orig_idx)
    low_norm_spl = "".join(low_norm_chars)
    low_norm_span = norm_span.lower()
    norm_idx = low_norm_spl.find(low_norm_span)
    if norm_idx != -1 and low_norm_span:
        start_orig = low_norm_orig_map[norm_idx]
        end_norm_idx = norm_idx + len(low_norm_span) - 1
        end_orig = low_norm_orig_map[end_norm_idx] + 1
        return start_orig, end_orig

    return None, None


def _split_sentences_with_offsets(spl_excerpt: str) -> list[tuple[int, int, str]]:
    """Split spl_excerpt into candidate clauses/sentences with exact character offsets."""
    candidates: list[tuple[int, int, str]] = []
    # Split on sentence-ending punctuation or newlines while preserving exact offsets
    pattern = re.compile(r"[^\n.?!;]+(?:[.?!;]+|$)")
    for m in pattern.finditer(spl_excerpt):
        raw = m.group(0)
        left_trim = len(raw) - len(raw.lstrip())
        right_trim = len(raw.rstrip())
        start = m.start() + left_trim
        end = m.start() + right_trim
        seg = spl_excerpt[start:end]
        if len(seg) >= MIN_EVIDENCE_SPAN_CHARS:
            if len(seg) > MAX_EVIDENCE_SPAN_CHARS:
                clipped = seg[:MAX_EVIDENCE_SPAN_CHARS].rsplit(" ", 1)[0].strip()
                if len(clipped) >= MIN_EVIDENCE_SPAN_CHARS:
                    candidates.append((start, start + len(clipped), clipped))
            else:
                candidates.append((start, end, seg))
    if not candidates and len(spl_excerpt.strip()) >= MIN_EVIDENCE_SPAN_CHARS:
        s = spl_excerpt.strip()[:MAX_EVIDENCE_SPAN_CHARS]
        idx = spl_excerpt.find(s)
        candidates.append((idx, idx + len(s), s))
    return candidates


def repair_ungrounded_span(
    spl_excerpt: str,
    patient_snapshot: str,
    decision: str,
    adjusted_dose: str | None,
) -> tuple[str, int, int]:
    """Deterministically select the best matching verbatim span in spl_excerpt."""
    candidates = _split_sentences_with_offsets(spl_excerpt)
    if not candidates:
        s = spl_excerpt[: min(len(spl_excerpt), MAX_EVIDENCE_SPAN_CHARS)]
        return s, 0, len(s)

    query_tokens = set(re.findall(r"[a-z0-9]+", patient_snapshot.lower()))
    if adjusted_dose:
        query_tokens.update(re.findall(r"[a-z0-9]+", adjusted_dose.lower()))

    decision_keywords: dict[str, set[str]] = {
        "CONTRAINDICATED": {"contraindicated", "avoid", "not", "recommended", "prohibited", "do"},
        "DOSE_REDUCE": {"reduce", "decrease", "limit", "maximum", "recommended", "dosage", "crcl", "egfr", "hepatic"},
        "MONITOR": {"monitor", "caution", "cautiously", "no", "adjustment"},
        "STANDARD": {"recommended", "starting", "adults", "normal", "once", "twice", "daily"},
        "NEED_INFO": {"assess", "estimate", "creatinine", "clearance", "crcl", "egfr", "hepatic", "child", "needed"},
    }
    dec_kw = decision_keywords.get(decision, set())

    best_score = -1.0
    best_cand = candidates[0]
    for start, end, seg in candidates:
        seg_tokens = set(re.findall(r"[a-z0-9]+", seg.lower()))
        overlap = len(seg_tokens & query_tokens)
        kw_hits = len(seg_tokens & dec_kw)
        score = overlap * 1.5 + kw_hits * 2.0
        if score > best_score:
            best_score = score
            best_cand = (start, end, seg)

    start, end, seg = best_cand
    return seg, start, end


def _synthesize_followup_question(spl_excerpt: str, patient_snapshot: str) -> str:
    low_spl = spl_excerpt.lower()
    low_pt = patient_snapshot.lower()
    if any(k in low_spl for k in ("egfr", "glomerular")) and (
        "egfr" not in low_pt or any(w in low_pt for w in ("pending", "unknown", "unavailable", "missing"))
    ):
        return "What is the patient's current eGFR (mL/min/1.73 m2)?"
    if any(k in low_spl for k in ("crcl", "clcr", "creatinine clearance")) and (
        "crcl" not in low_pt and "clcr" not in low_pt
        or any(w in low_pt for w in ("pending", "unknown", "unavailable", "missing"))
    ):
        return "What is the patient's estimated creatinine clearance (CrCl in mL/min)?"
    if any(k in low_spl for k in ("child-pugh", "child pugh", "hepatic", "cirrhosis")) and any(
        w in low_pt for w in ("pending", "unknown", "unavailable", "missing", "not assessed")
    ):
        return "What is the patient's Child-Pugh hepatic impairment status?"
    if any(k in low_spl for k in ("cyp", "p-gp", "inhibitor", "inducer")):
        return "Is the patient taking any concomitant CYP or P-gp inhibitors or inducers?"
    return "What is the patient's baseline renal (CrCl/eGFR) and hepatic (Child-Pugh) status?"


def _fallback_excerpt_slice(spl_excerpt: str) -> str:
    stripped = spl_excerpt.strip()
    if len(stripped) <= 240:
        return stripped
    clipped = stripped[:240].rsplit(" ", 1)[0].strip()
    if len(clipped) < MIN_EVIDENCE_SPAN_CHARS:
        return stripped[:240]
    return clipped


def apply_guardrails(
    raw_text: str,
    inp: LabelDoseInput,
    *,
    inference_mode: InferenceMode,
    checkpoint_version: str,
    latency_ms: float = 0.0,
) -> LabelDoseAppResponse:
    """Apply deterministic verification, consistency enforcement, and span localization."""
    flags: list[str] = []

    def add_flag(flag: str) -> None:
        assert flag in CANONICAL_GUARDRAIL_FLAGS, f"Non-canonical guardrail flag: {flag}"
        if flag not in flags:
            flags.append(flag)

    _, parsed, _ = extract_json_object(raw_text)
    raw_decision = _clean_optional_str(parsed.get("decision")) if isinstance(parsed, dict) else None

    if not isinstance(parsed, dict) or raw_decision not in DECISION_VALUES:
        add_flag("invalid_json_fallback")
        return LabelDoseAppResponse(
            decision="NEED_INFO",
            adjusted_dose=None,
            follow_up_question=INVALID_JSON_FALLBACK_QUESTION,
            verbatim_evidence_span=_fallback_excerpt_slice(inp.spl_excerpt),
            request_id=inp.request_id,
            inference_mode=inference_mode,
            checkpoint_version=checkpoint_version,
            evidence_grounded=False,
            span_start=None,
            span_end=None,
            guardrail_flags=flags,
            latency_ms=round(float(latency_ms), 2),
            disclaimer=DISCLAIMER_TEXT,
        )

    decision = raw_decision
    adjusted_dose = _clean_optional_str(parsed.get("adjusted_dose"))
    follow_up_question = _clean_optional_str(parsed.get("follow_up_question"))
    raw_span = _clean_optional_str(parsed.get("verbatim_evidence_span"))

    # Consistency enforcement
    if decision == "CONTRAINDICATED":
        if adjusted_dose is not None:
            adjusted_dose = None
            add_flag("dose_cleared_for_contraindicated")
    elif decision == "NEED_INFO":
        if adjusted_dose is not None:
            adjusted_dose = None
    elif decision == "DOSE_REDUCE":
        if not adjusted_dose:
            adjusted_dose = "Reduced dose per FDA label (verify exact regimen)"
            add_flag("dose_missing_for_reduce")
    elif decision == "STANDARD":
        if not adjusted_dose:
            adjusted_dose = "Standard adult dose per FDA label"

    if decision != "NEED_INFO":
        if follow_up_question is not None:
            follow_up_question = None
            add_flag("followup_cleared_non_need_info")
    else:
        if not follow_up_question:
            follow_up_question = _synthesize_followup_question(inp.spl_excerpt, inp.patient_snapshot)
            add_flag("followup_synthesized_need_info")
        elif not follow_up_question.endswith("?"):
            follow_up_question = follow_up_question.rstrip(".!") + "?"
            add_flag("followup_synthesized_need_info")

    # Grounding & exact offset localization
    span_start, span_end = find_span_offsets(raw_span, inp.spl_excerpt)
    if (
        span_start is not None
        and span_end is not None
        and MIN_EVIDENCE_SPAN_CHARS <= (span_end - span_start) <= MAX_EVIDENCE_SPAN_CHARS
    ):
        final_span = inp.spl_excerpt[span_start:span_end]
        evidence_grounded = True
    else:
        final_span, span_start, span_end = repair_ungrounded_span(
            inp.spl_excerpt,
            inp.patient_snapshot,
            decision,
            adjusted_dose,
        )
        add_flag("ungrounded_span_repaired")
        evidence_grounded = True

    return LabelDoseAppResponse(
        decision=decision,  # type: ignore[arg-type]
        adjusted_dose=adjusted_dose,
        follow_up_question=follow_up_question,
        verbatim_evidence_span=final_span,
        request_id=inp.request_id,
        inference_mode=inference_mode,
        checkpoint_version=checkpoint_version,
        evidence_grounded=evidence_grounded,
        span_start=span_start,
        span_end=span_end,
        guardrail_flags=flags,
        latency_ms=round(float(latency_ms), 2),
        disclaimer=DISCLAIMER_TEXT,
    )
