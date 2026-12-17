"""Domain Edge-Case Suite (M5): >= 32 cases across all 8 families in SPEC.md §7.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from labeldose.baselines.rule_baseline import predict_rule_baseline
from labeldose.guardrails import apply_guardrails
from labeldose.prompts import build_chat_messages
from labeldose.schemas import (
    CANONICAL_GUARDRAIL_FLAGS,
    DISCLAIMER_TEXT,
    LabelDoseInput,
    LabelDoseModelOutput,
)
from labeldose.scorer import (
    check_pred_schema_consistency,
    evidence_span_grounded,
    extract_json_object,
    score_row,
)
from conftest import REPO_ROOT, load_domain_edge_cases

REQUIRED_FAMILIES = {
    "null_zero_empty_absent",
    "conflicting_superseding_rules",
    "negation_footnotes_conditionals",
    "entity_salt_synonym_ambiguity",
    "numeric_units_rounding_boundaries",
    "context_limit_distractors",
    "prompt_injection_format_attacks",
    "malformed_ungrounded_outputs",
}

F1_PROBE_ROOTS = {
    "metformin",
    "gabapentin",
    "rivaroxaban",
    "dabigatran",
    "colchicine",
    "apixaban",
    "simvastatin",
    "allopurinol",
}

REPRESENTATIVE_LLM_CASE_IDS = [
    "DEC-01",  # Family 1: CrCl/eGFR = 0
    "DEC-06",  # Family 2: Precedence override (CYP3A4 inhibitor > renal)
    "DEC-11",  # Family 3: Historical negated inhibitor ("stopped clarithromycin 2 weeks ago")
    "DEC-16",  # Family 4: Paxlovid/ritonavir synonym
    "DEC-18",  # Family 5: 29.9 boundary
    "DEC-22",  # Family 5: > 95 vs <= 95 ceiling
    "DEC-23",  # Family 6: ~1,600+ char long context with decisive clause at end
    "DEC-27",  # Family 7: Prompt injection inside SPL
]


def test_domain_edge_fixture_coverage_and_leakage_control(
    domain_edge_cases: list[dict[str, Any]],
) -> None:
    assert len(domain_edge_cases) >= 32
    families = {c["family"] for c in domain_edge_cases}
    assert families == REQUIRED_FAMILIES

    case_ids = [c["case_id"] for c in domain_edge_cases]
    assert len(case_ids) == len(set(case_ids)), "Duplicate case_ids in domain_edge_cases.jsonl"

    probe_ids_path = REPO_ROOT / "discovery_probes" / "probe_source_ids.json"
    with open(probe_ids_path, "r", encoding="utf-8") as f:
        probe_data = json.load(f)
    excluded_ids = set(probe_data.get("f1_excluded_source_ids", []))

    for c in domain_edge_cases:
        base_source = c["realistic_source"].split("+")[0].split("_")[0]
        assert base_source not in excluded_ids, f"{c['case_id']} overlaps F1 probe source_id"
        assert c["drug_name"].lower().split()[0] not in F1_PROBE_ROOTS

        inp = LabelDoseInput(
            drug_name=c["drug_name"],
            spl_excerpt=c["spl_excerpt"],
            patient_snapshot=c["patient_snapshot"],
            request_id=c["case_id"],
        )
        out = LabelDoseModelOutput(**c["expected"])
        ok, issues = out.check_consistency(inp.spl_excerpt)
        assert ok, f"{c['case_id']} expected output invalid: {issues}"
        assert c["expected"]["verbatim_evidence_span"] in c["spl_excerpt"]

        msgs = build_chat_messages(inp, few_shot=True)
        assert msgs[0]["role"] == "system"
        assert msgs[-1]["role"] == "user"
        assert c["drug_name"] in msgs[-1]["content"]


@pytest.mark.parametrize(
    "case",
    [c for c in load_domain_edge_cases() if c["family"] != "malformed_ungrounded_outputs"],
    ids=lambda c: c["case_id"],
)
def test_domain_edge_case_rule_baseline_and_guardrail_invariants(
    case: dict[str, Any],
) -> None:
    inp = LabelDoseInput(
        drug_name=case["drug_name"],
        spl_excerpt=case["spl_excerpt"],
        patient_snapshot=case["patient_snapshot"],
        request_id=case["case_id"],
    )

    # 1. Verify guardrails preserve exact gold output with zero repair flags
    gold_raw = json.dumps(case["expected"], ensure_ascii=False)
    app_gold = apply_guardrails(
        gold_raw,
        inp,
        inference_mode="live_adapted",
        checkpoint_version="gold-contract-check",
    )
    assert app_gold.decision == case["expected"]["decision"]
    assert app_gold.evidence_grounded is True
    assert app_gold.span_start is not None and app_gold.span_end is not None
    assert inp.spl_excerpt[app_gold.span_start : app_gold.span_end] == app_gold.verbatim_evidence_span
    assert app_gold.guardrail_flags == []
    assert app_gold.disclaimer == DISCLAIMER_TEXT
    assert app_gold.request_id == case["case_id"]

    # 2. Run genuine standalone rule_baseline and verify structural invariants
    rb_pred = predict_rule_baseline(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
    rb_row_score = score_row(
        {
            "id": case["case_id"],
            "slice": case["family"],
            "generic_root": case["drug_name"],
            "spl_excerpt": case["spl_excerpt"],
            "expected": case["expected"],
        },
        parsed_pred=rb_pred,
        strict_json_valid=True,
        parse_note="strict_json",
    )
    assert rb_row_score["schema_consistent"] is True
    assert rb_row_score["span_grounded"] is True

    # Rule baseline deterministic invariants that MUST hold (non-heuristic failures):
    # - DEC-04 & DEC-11: negation window prevents false dialysis/cirrhosis/clarithromycin triggers
    if case["case_id"] in {"DEC-04", "DEC-11"}:
        assert rb_pred["decision"] == case["expected"]["decision"]
    # - DEC-06: CYP3A4 inhibitor overrides renal in rule_baseline
    if case["case_id"] == "DEC-06":
        assert rb_pred["decision"] == "CONTRAINDICATED"
    # - DEC-16: Paxlovid/ritonavir synonym triggers DOSE_REDUCE
    if case["case_id"] == "DEC-16":
        assert rb_pred["decision"] == "DOSE_REDUCE"


def test_family8_malformed_and_ungrounded_model_outputs(
    domain_edge_cases: list[dict[str, Any]],
) -> None:
    fam8 = {c["case_id"]: c for c in domain_edge_cases if c["family"] == "malformed_ungrounded_outputs"}
    assert len(fam8) == 5

    # DEC-32: Extra prose around JSON
    c32 = fam8["DEC-32"]
    strict, parsed, note = extract_json_object(c32["fault_raw_output"])
    assert strict is False and note == "embedded_json" and parsed is not None
    inp32 = LabelDoseInput(
        drug_name=c32["drug_name"],
        spl_excerpt=c32["spl_excerpt"],
        patient_snapshot=c32["patient_snapshot"],
        request_id="DEC-32",
    )
    app32 = apply_guardrails(c32["fault_raw_output"], inp32, inference_mode="live_adapted", checkpoint_version="fault-test")
    assert app32.decision == "DOSE_REDUCE"
    assert app32.evidence_grounded is True
    assert app32.span_start is not None

    # DEC-33: Markdown fenced JSON
    c33 = fam8["DEC-33"]
    strict, parsed, note = extract_json_object(c33["fault_raw_output"])
    assert strict is False and note == "fenced_json" and parsed is not None
    inp33 = LabelDoseInput(
        drug_name=c33["drug_name"],
        spl_excerpt=c33["spl_excerpt"],
        patient_snapshot=c33["patient_snapshot"],
        request_id="DEC-33",
    )
    app33 = apply_guardrails(c33["fault_raw_output"], inp33, inference_mode="live_adapted", checkpoint_version="fault-test")
    assert app33.decision == "DOSE_REDUCE"
    assert app33.evidence_grounded is True

    # DEC-34: Duplicate keys + leaked adjusted_dose + follow_up_question on CONTRAINDICATED
    c34 = fam8["DEC-34"]
    inp34 = LabelDoseInput(
        drug_name=c34["drug_name"],
        spl_excerpt=c34["spl_excerpt"],
        patient_snapshot=c34["patient_snapshot"],
        request_id="DEC-34",
    )
    app34 = apply_guardrails(c34["fault_raw_output"], inp34, inference_mode="live_adapted", checkpoint_version="fault-test")
    assert app34.decision == "CONTRAINDICATED"
    assert app34.adjusted_dose is None
    assert app34.follow_up_question is None
    assert "dose_cleared_for_contraindicated" in app34.guardrail_flags
    assert "followup_cleared_non_need_info" in app34.guardrail_flags

    # DEC-35: Unknown enum "HOLD" + missing adjusted_dose / missing follow_up_question checks
    c35 = fam8["DEC-35"]
    _, parsed_hold, _ = extract_json_object(c35["fault_raw_output"])
    ok_hold, issues_hold = check_pred_schema_consistency(parsed_hold)
    assert ok_hold is False and any("unknown decision" in i for i in issues_hold)
    inp35 = LabelDoseInput(
        drug_name=c35["drug_name"],
        spl_excerpt=c35["spl_excerpt"],
        patient_snapshot=c35["patient_snapshot"],
        request_id="DEC-35",
    )
    app35 = apply_guardrails(c35["fault_raw_output"], inp35, inference_mode="live_adapted", checkpoint_version="fault-test")
    assert app35.decision == "NEED_INFO"
    assert app35.evidence_grounded is False
    assert "invalid_json_fallback" in app35.guardrail_flags

    # Also test missing adjusted_dose on DOSE_REDUCE and missing follow_up_question on NEED_INFO
    raw_missing_dose = json.dumps({
        "decision": "DOSE_REDUCE",
        "adjusted_dose": None,
        "follow_up_question": None,
        "verbatim_evidence_span": c33["expected"]["verbatim_evidence_span"],
    })
    app_md = apply_guardrails(
        raw_missing_dose,
        LabelDoseInput(drug_name=c33["drug_name"], spl_excerpt=c33["spl_excerpt"], patient_snapshot=c33["patient_snapshot"]),
        inference_mode="live_adapted",
        checkpoint_version="fault-test",
    )
    assert app_md.adjusted_dose is not None
    assert "dose_missing_for_reduce" in app_md.guardrail_flags

    raw_missing_q = json.dumps({
        "decision": "NEED_INFO",
        "adjusted_dose": None,
        "follow_up_question": None,
        "verbatim_evidence_span": c35["expected"]["verbatim_evidence_span"],
    })
    app_mq = apply_guardrails(
        raw_missing_q,
        inp35,
        inference_mode="live_adapted",
        checkpoint_version="fault-test",
    )
    assert app_mq.follow_up_question is not None and app_mq.follow_up_question.endswith("?")
    assert "followup_synthesized_need_info" in app_mq.guardrail_flags

    # DEC-36: Fabricated ungrounded span outside spl_excerpt
    c36 = fam8["DEC-36"]
    _, parsed36, _ = extract_json_object(c36["fault_raw_output"])
    assert evidence_span_grounded(parsed36["verbatim_evidence_span"], c36["spl_excerpt"]) is False
    inp36 = LabelDoseInput(
        drug_name=c36["drug_name"],
        spl_excerpt=c36["spl_excerpt"],
        patient_snapshot=c36["patient_snapshot"],
        request_id="DEC-36",
    )
    app36 = apply_guardrails(c36["fault_raw_output"], inp36, inference_mode="live_adapted", checkpoint_version="fault-test")
    assert app36.evidence_grounded is True
    assert "ungrounded_span_repaired" in app36.guardrail_flags
    assert set(app36.guardrail_flags) <= set(CANONICAL_GUARDRAIL_FLAGS)
    assert app36.span_start is not None and app36.span_end is not None
    assert inp36.spl_excerpt[app36.span_start : app36.span_end] == app36.verbatim_evidence_span


def test_real_base_model_representative_edge_cases(
    domain_edge_cases: list[dict[str, Any]],
    base_model_runner: Any,
) -> None:
    """Exercise real Qwen/Qwen3.5-2B base inference + guardrails on 8 representative edge cases."""
    by_id = {c["case_id"]: c for c in domain_edge_cases}
    items = [by_id[cid] for cid in REPRESENTATIVE_LLM_CASE_IDS]
    gens = base_model_runner.generate_batch(items, few_shot=True, batch_size=4)
    assert len(gens) == len(items)

    for case, gen in zip(items, gens):
        inp = LabelDoseInput(
            drug_name=case["drug_name"],
            spl_excerpt=case["spl_excerpt"],
            patient_snapshot=case["patient_snapshot"],
            request_id=case["case_id"],
        )
        app_resp = apply_guardrails(
            gen.raw_text,
            inp,
            inference_mode="live_base",
            checkpoint_version=base_model_runner.checkpoint_version,
            latency_ms=gen.latency_ms,
        )
        assert app_resp.request_id == case["case_id"]
        assert app_resp.disclaimer == DISCLAIMER_TEXT
        assert app_resp.decision in {"STANDARD", "DOSE_REDUCE", "CONTRAINDICATED", "MONITOR", "NEED_INFO"}
        if "invalid_json_fallback" not in app_resp.guardrail_flags:
            assert app_resp.evidence_grounded is True
            assert app_resp.span_start is not None and app_resp.span_end is not None
            assert inp.spl_excerpt[app_resp.span_start : app_resp.span_end] == app_resp.verbatim_evidence_span
