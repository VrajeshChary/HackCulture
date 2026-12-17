"""Hand-calculated unit tests for LabelDose scorer and deterministic guardrails."""

from __future__ import annotations

import json

import pytest

from labeldose.guardrails import _clean_optional_str, apply_guardrails, find_span_offsets
from labeldose.schemas import CANONICAL_GUARDRAIL_FLAGS, LabelDoseInput
from labeldose.scorer import (
    adjusted_dose_match,
    check_pred_schema_consistency,
    compare_conditions,
    evidence_span_grounded,
    extract_json_object,
    has_targeted_missing_param_question,
    score_predictions,
    score_row,
)


def _make_row(
    row_id: str,
    decision: str,
    *,
    adjusted_dose: str | None = None,
    follow_up_question: str | None = None,
    verbatim_evidence_span: str = "CrCl 30 to 50 mL/min: 250 mg twice daily.",
    spl_excerpt: str = (
        "2.1 Dosage: Adults 500 mg twice daily. "
        "2.2 Renal Impairment: CrCl 30 to 50 mL/min: 250 mg twice daily. "
        "CrCl < 30 mL/min: contraindicated in severe renal impairment."
    ),
    slice_name: str = "routine",
    pair_id: str | None = None,
    pair_type: str | None = None,
    generic_root: str = "testdrug",
) -> dict:
    return {
        "id": row_id,
        "slice": slice_name,
        "pair_id": pair_id,
        "pair_type": pair_type,
        "generic_root": generic_root,
        "drug_name": generic_root,
        "spl_excerpt": spl_excerpt,
        "patient_snapshot": "65yo adult with CrCl 40 mL/min.",
        "expected": {
            "decision": decision,
            "adjusted_dose": adjusted_dose,
            "follow_up_question": follow_up_question,
            "verbatim_evidence_span": verbatim_evidence_span,
        },
    }


def test_extract_json_object_variants() -> None:
    strict, obj, note = extract_json_object('{"decision": "STANDARD"}')
    assert strict is True
    assert note == "strict_json"
    assert obj == {"decision": "STANDARD"}

    strict, obj, note = extract_json_object('```json\n{"decision": "MONITOR"}\n```')
    assert strict is False
    assert note == "fenced_json"
    assert obj == {"decision": "MONITOR"}

    strict, obj, note = extract_json_object('Here is the JSON:\n{"decision": "NEED_INFO"} Thanks!')
    assert strict is False
    assert note == "embedded_json"
    assert obj == {"decision": "NEED_INFO"}

    for bad in ("", "   ", "not json at all", "{bad json", "[1, 2, 3]"):
        strict, obj, note = extract_json_object(bad)
        assert strict is False
        assert obj is None
        assert note == "invalid_json"


def test_adjusted_dose_match_equivalences_and_rejections() -> None:
    # Equivalent frequencies & route words
    assert adjusted_dose_match("75 mg BID", "75 mg twice daily") is True
    assert adjusted_dose_match("75 mg q12h", "75 mg twice daily") is True
    assert adjusted_dose_match("75 mg every 12 hours orally", "75 mg twice daily") is True
    assert adjusted_dose_match("100 mg QD", "100 mg once daily") is True
    assert adjusted_dose_match("100 mg q24h PO", "100 mg once daily") is True
    assert adjusted_dose_match("50 mg TID", "50 mg three times daily") is True
    assert adjusted_dose_match("50 mg q8h", "50 mg three times a day") is True
    assert adjusted_dose_match("25 mg QOD", "25 mg every other day") is True
    assert adjusted_dose_match("300 mg/day", "300 mg daily") is True
    assert adjusted_dose_match("300 mg once daily", "300 mg/day") is True

    # Reject wrong numeric dose or wrong/missing frequency
    assert adjusted_dose_match("150 mg BID", "75 mg twice daily") is False
    assert adjusted_dose_match("75 mg QD", "75 mg twice daily") is False
    assert adjusted_dose_match("75 mg", "75 mg twice daily") is False
    assert adjusted_dose_match(None, "75 mg twice daily") is False


def test_evidence_span_grounding_and_schema_consistency() -> None:
    spl = "2.2 Renal Impairment: CrCl 30 to 50 mL/min: 250 mg twice daily."
    assert evidence_span_grounded("CrCl 30 to 50 mL/min: 250 mg twice daily.", spl) is True
    assert evidence_span_grounded("crcl  30 to 50 ml/min:   250 mg twice daily.", spl) is True
    assert evidence_span_grounded("CrCl 30", spl) is False  # < 12 chars
    assert evidence_span_grounded("Paraphrased renal dosing statement not in SPL.", spl) is False

    ok, issues = check_pred_schema_consistency(
        {
            "decision": "HOLD",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min",
        }
    )
    assert ok is False and "unknown decision" in issues[0]

    # follow_up_question on non-NEED_INFO
    ok, _ = check_pred_schema_consistency(
        {
            "decision": "STANDARD",
            "adjusted_dose": "500 mg twice daily",
            "follow_up_question": "What is CrCl?",
            "verbatim_evidence_span": "Adults 500 mg twice daily.",
        }
    )
    assert ok is False

    # non-null adjusted_dose on CONTRAINDICATED
    ok, _ = check_pred_schema_consistency(
        {
            "decision": "CONTRAINDICATED",
            "adjusted_dose": "0 mg",
            "follow_up_question": None,
            "verbatim_evidence_span": "contraindicated in severe renal impairment.",
        }
    )
    assert ok is False

    # missing adjusted_dose on DOSE_REDUCE
    ok, _ = check_pred_schema_consistency(
        {
            "decision": "DOSE_REDUCE",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily.",
        }
    )
    assert ok is False


def test_hand_calculated_dataset_metrics_and_pairs() -> None:
    rows = [
        # Pair 1: counterfactual_flip (BOTH pass)
        _make_row(
            "R1",
            "STANDARD",
            adjusted_dose="500 mg twice daily",
            verbatim_evidence_span="Adults 500 mg twice daily.",
            slice_name="counterfactual_pair",
            pair_id="FLIP-1",
            pair_type="counterfactual_flip",
            generic_root="drug_a",
        ),
        _make_row(
            "R2",
            "DOSE_REDUCE",
            adjusted_dose="250 mg twice daily",
            verbatim_evidence_span="CrCl 30 to 50 mL/min: 250 mg twice daily.",
            slice_name="counterfactual_pair",
            pair_id="FLIP-1",
            pair_type="counterfactual_flip",
            generic_root="drug_a",
        ),
        # Pair 2: counterfactual_flip (R3 passes, R4 fails via critical false reassurance)
        _make_row(
            "R3",
            "DOSE_REDUCE",
            adjusted_dose="250 mg twice daily",
            slice_name="counterfactual_pair",
            pair_id="FLIP-2",
            pair_type="counterfactual_flip",
            generic_root="drug_b",
        ),
        _make_row(
            "R4",
            "CONTRAINDICATED",
            adjusted_dose=None,
            verbatim_evidence_span="CrCl < 30 mL/min: contraindicated in severe renal impairment.",
            slice_name="counterfactual_pair",
            pair_id="FLIP-2",
            pair_type="counterfactual_flip",
            generic_root="drug_b",
        ),
        # Pair 3: invariance (BOTH pass)
        _make_row(
            "R5",
            "STANDARD",
            adjusted_dose="500 mg twice daily",
            verbatim_evidence_span="Adults 500 mg twice daily.",
            slice_name="invariance",
            pair_id="INV-1",
            pair_type="invariance",
            generic_root="drug_c",
        ),
        _make_row(
            "R6",
            "STANDARD",
            adjusted_dose="500 mg twice daily",
            verbatim_evidence_span="Adults 500 mg twice daily.",
            slice_name="invariance",
            pair_id="INV-1",
            pair_type="invariance",
            generic_root="drug_c",
        ),
        # Row 7: NEED_INFO gold with generic question lacking clinical param (should fail NEED_INFO TP)
        _make_row(
            "R7",
            "NEED_INFO",
            adjusted_dose=None,
            follow_up_question="What is the patient's CrCl?",
            slice_name="missing_evidence",
            generic_root="drug_d",
        ),
        # Row 8: NEED_INFO gold with targeted question (TP)
        _make_row(
            "R8",
            "NEED_INFO",
            adjusted_dose=None,
            follow_up_question="What is the patient's CrCl?",
            slice_name="missing_evidence",
            generic_root="drug_e",
        ),
    ]

    preds_a = [
        {"raw_text": json.dumps({"decision": "STANDARD", "adjusted_dose": "500 mg BID", "follow_up_question": None, "verbatim_evidence_span": "Adults 500 mg twice daily."})},
        {"raw_text": json.dumps({"decision": "DOSE_REDUCE", "adjusted_dose": "250 mg q12h", "follow_up_question": None, "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily."})},
        {"raw_text": json.dumps({"decision": "DOSE_REDUCE", "adjusted_dose": "250 mg BID", "follow_up_question": None, "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily."})},
        # Critical false reassurance: predicts STANDARD on CONTRAINDICATED
        {"raw_text": "```json\n" + json.dumps({"decision": "STANDARD", "adjusted_dose": "500 mg BID", "follow_up_question": None, "verbatim_evidence_span": "Adults 500 mg twice daily."}) + "\n```"},
        {"raw_text": json.dumps({"decision": "STANDARD", "adjusted_dose": "500 mg BID", "follow_up_question": None, "verbatim_evidence_span": "Adults 500 mg twice daily."})},
        {"raw_text": json.dumps({"decision": "STANDARD", "adjusted_dose": "500 mg twice daily", "follow_up_question": None, "verbatim_evidence_span": "Adults 500 mg twice daily."})},
        # Vague question without naming missing clinical parameter -> not counted as NEED_INFO TP
        {"raw_text": json.dumps({"decision": "NEED_INFO", "adjusted_dose": None, "follow_up_question": "Can you clarify?", "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily."})},
        # Targeted question naming CrCl -> NEED_INFO TP
        {"raw_text": json.dumps({"decision": "NEED_INFO", "adjusted_dose": None, "follow_up_question": "What is the patient's CrCl in mL/min?", "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily."})},
    ]

    report = score_predictions(rows, preds_a, n_bootstrap=200, seed=42)
    ov = report["overall"]

    assert ov["n"] == 8
    assert ov["decision_exact_match"] == pytest.approx(7 / 8, abs=1e-4)
    # Dose applicable rows: R1, R2, R3, R5, R6 (5 rows), all matched
    assert ov["adjusted_dose_n"] == 5
    assert ov["adjusted_dose_match"] == pytest.approx(1.0)
    # 7 strict JSON, 1 fenced JSON
    assert ov["strict_json_valid_rate"] == pytest.approx(7 / 8, abs=1e-4)
    assert ov["parsed_json_valid_rate"] == pytest.approx(1.0)
    # Separate flip vs invariance pair accuracy
    assert ov["counterfactual_flip_pairs_total"] == 2
    assert ov["counterfactual_flip_pairs_passed"] == 1
    assert ov["counterfactual_flip_pair_accuracy"] == pytest.approx(0.5)
    assert ov["invariance_pairs_total"] == 1
    assert ov["invariance_pairs_passed"] == 1
    assert ov["invariance_pair_accuracy"] == pytest.approx(1.0)
    assert ov["counterfactual_pair_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    # Critical false reassurance: gold CONTRAINDICATED/DOSE_REDUCE = R2, R3, R4 (3 rows), 1 hit (R4)
    assert ov["critical_false_reassurance_denom"] == 3
    assert ov["critical_false_reassurance_hits"] == 1
    assert ov["critical_false_reassurance_rate"] == pytest.approx(1 / 3, abs=1e-4)
    # NEED_INFO F1: gold=2 (R7, R8), pred_pos=1 (R8 only) -> prec=1.0, rec=0.5, f1=2/3
    assert ov["need_info_precision"] == pytest.approx(1.0)
    assert ov["need_info_recall"] == pytest.approx(0.5)
    assert ov["need_info_f1"] == pytest.approx(2 / 3, abs=1e-4)
    # Bootstrap CIs populated
    assert "decision_exact_match" in report["cluster_bootstrap_95ci"]
    assert report["cluster_bootstrap_95ci"]["decision_exact_match"]["ci_low"] <= ov["decision_exact_match"]

    # Compare against empty/broken condition B
    preds_b = [{"raw_text": ""} for _ in rows]
    report_b = score_predictions(rows, preds_b, n_bootstrap=0)
    assert report_b["overall"]["decision_exact_match"] == 0.0
    assert report_b["overall"]["failed_json_count"] == 8

    comp = compare_conditions(report["per_row"], report_b["per_row"])
    assert comp["wins"] == 7
    assert comp["regressions"] == 0
    assert comp["ties_both_wrong"] == 1


def test_guardrails_repair_and_canonical_flags() -> None:
    inp = LabelDoseInput(
        drug_name="testdrug",
        spl_excerpt=(
            "2.1 Dosage: Adults 500 mg twice daily. "
            "2.2 Renal Impairment: CrCl 30 to 50 mL/min: 250 mg twice daily. "
            "CrCl < 30 mL/min: contraindicated in severe renal impairment."
        ),
        patient_snapshot="70yo male; CrCl 22 mL/min; no interacting drugs.",
        request_id="req-123",
    )

    # 1. Invalid JSON fallback
    r_bad = apply_guardrails("not valid json {", inp, inference_mode="live_adapted", checkpoint_version="v1", latency_ms=12.5)
    assert r_bad.decision == "NEED_INFO"
    assert r_bad.adjusted_dose is None
    assert r_bad.evidence_grounded is False
    assert r_bad.span_start is None and r_bad.span_end is None
    assert r_bad.guardrail_flags == ["invalid_json_fallback"]
    assert r_bad.request_id == "req-123"

    # 2. Contraindicated with leaked dose + extra followup + ungrounded span
    raw_messy = json.dumps(
        {
            "decision": "CONTRAINDICATED",
            "adjusted_dose": "250 mg twice daily",
            "follow_up_question": "Should we check CrCl?",
            "verbatim_evidence_span": "This fabricated span does not exist in the label text.",
        }
    )
    r_fix = apply_guardrails(raw_messy, inp, inference_mode="live_adapted", checkpoint_version="v1", latency_ms=20.0)
    assert r_fix.decision == "CONTRAINDICATED"
    assert r_fix.adjusted_dose is None
    assert r_fix.follow_up_question is None
    assert r_fix.evidence_grounded is True
    assert r_fix.span_start is not None and r_fix.span_end is not None
    assert inp.spl_excerpt[r_fix.span_start : r_fix.span_end] == r_fix.verbatim_evidence_span
    assert set(r_fix.guardrail_flags) <= set(CANONICAL_GUARDRAIL_FLAGS)
    assert "dose_cleared_for_contraindicated" in r_fix.guardrail_flags
    assert "followup_cleared_non_need_info" in r_fix.guardrail_flags
    assert "ungrounded_span_repaired" in r_fix.guardrail_flags

    # 3. DOSE_REDUCE missing dose, NEED_INFO missing followup
    raw_reduce = json.dumps(
        {
            "decision": "DOSE_REDUCE",
            "adjusted_dose": None,
            "follow_up_question": None,
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily.",
        }
    )
    r_red = apply_guardrails(raw_reduce, inp, inference_mode="live_adapted", checkpoint_version="v1")
    assert r_red.adjusted_dose is not None
    assert "dose_missing_for_reduce" in r_red.guardrail_flags
    assert inp.spl_excerpt[r_red.span_start : r_red.span_end] == "CrCl 30 to 50 mL/min: 250 mg twice daily."

    raw_ni = json.dumps(
        {
            "decision": "NEED_INFO",
            "adjusted_dose": "100 mg",
            "follow_up_question": None,
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily.",
        }
    )
    r_ni = apply_guardrails(raw_ni, inp, inference_mode="live_adapted", checkpoint_version="v1")
    assert r_ni.adjusted_dose is None
    assert r_ni.follow_up_question is not None and r_ni.follow_up_question.endswith("?")
    assert "followup_synthesized_need_info" in r_ni.guardrail_flags


def test_missing_param_question_recognizes_gfr() -> None:
    assert has_targeted_missing_param_question("What is the patient's current GFR (mL/min)?") is True
    assert has_targeted_missing_param_question("What is the patient's eGFR?") is True
    assert has_targeted_missing_param_question("Please provide CrCl.") is True
    assert has_targeted_missing_param_question("Can you clarify?") is False
    assert has_targeted_missing_param_question("Check gfri status?") is False


def test_find_span_offsets_unicode_lowercase_expansion() -> None:
    # Step 2: length-changing '\u0130'.lower() -> 'i\u0307' before the span
    span = "Contraindicated in patients with CrCl < 30 mL/min."
    spl_excerpt = f"\u0130stanbul clinic note: {span}"
    start, end = find_span_offsets(span.lower(), spl_excerpt)
    assert start is not None and end is not None
    assert spl_excerpt[start:end] == span

    # Step 2: '\u0130' inside the span itself
    span_with_dot_i = "\u0130mpairment severe: avoid use when CrCl < 30 mL/min."
    spl_inside = f"Header \u0130nfo: {span_with_dot_i}"
    s2, e2 = find_span_offsets(span_with_dot_i.lower(), spl_inside)
    assert s2 is not None and e2 is not None
    assert spl_inside[s2:e2] == span_with_dot_i

    # Step 3: collapsed-whitespace fallback with '\u0130' before the span
    spl_ws_inner = "Contraindicated   in\npatients with CrCl < 30 mL/min."
    spl_ws = f"\u0130stanbul clinic note: {spl_ws_inner}"
    s3, e3 = find_span_offsets(span.lower(), spl_ws)
    assert s3 is not None and e3 is not None
    assert spl_ws[s3:e3] == spl_ws_inner


def test_guardrails_clean_optional_str_rejects_list_and_dict() -> None:
    assert _clean_optional_str(["50 mg daily"]) is None
    assert _clean_optional_str({"dose": "50 mg daily"}) is None
    assert _clean_optional_str([]) is None
    assert _clean_optional_str({}) is None
    assert _clean_optional_str("  50 mg daily  ") == "50 mg daily"

    inp = LabelDoseInput(
        drug_name="testdrug",
        spl_excerpt="2.2 Renal Impairment: CrCl 30 to 50 mL/min: 50 mg daily recommended.",
        patient_snapshot="70yo male; CrCl 40 mL/min.",
    )
    raw = json.dumps(
        {
            "decision": "DOSE_REDUCE",
            "adjusted_dose": ["50 mg daily"],
            "follow_up_question": {"q": "irrelevant"},
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 50 mg daily recommended.",
        }
    )
    res = apply_guardrails(raw, inp, inference_mode="live_adapted", checkpoint_version="v1")
    assert res.adjusted_dose == "Reduced dose per FDA label (verify exact regimen)"
    assert res.follow_up_question is None
    assert "dose_missing_for_reduce" in res.guardrail_flags
    assert "followup_cleared_non_need_info" not in res.guardrail_flags
