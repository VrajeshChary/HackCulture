"""Paired Behavior, Clause-Order & Shortcut Resistance Suite (M5)."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import pytest

from labeldose.baselines.rule_baseline import run_rule_baseline_batch
from labeldose.guardrails import apply_guardrails
from labeldose.schemas import LabelDoseInput, LabelDoseModelOutput
from labeldose.scorer import extract_json_object, score_predictions

REPRESENTATIVE_PAIR_IDS = [
    "PB-CF-01",   # counterfactual_flip: CrCL 95 vs 96
    "PB-CF-04",   # counterfactual_flip: diltiazem vs none
    "PB-CF-11",   # counterfactual_flip: missing CLcr -> NEED_INFO -> restored STANDARD
    "PB-INV-01",  # invariance: initials/age/date
    "PB-INV-02",  # invariance: unrelated acetaminophen
    "PB-ORD-01",  # clause_order_invariance: abacavir sections
    "PB-ORD-03",  # clause_order_invariance: tamsulosin sections
    "PB-LAT-01",  # latest_correction_sensitivity: Day 1 vs Day 3 update
    "PB-NEG-01",  # keyword_negation_shortcut: stopped clarithromycin
    "PB-NEG-03",  # keyword_negation_shortcut: no liver cirrhosis vs cirrhosis
]


def evaluate_pair_categories(
    rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute exact pass rates for each paired-behavior category."""
    scored = score_predictions(rows, predictions, n_bootstrap=0)
    by_cat_pairs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    row_cat = {r["id"]: r["pair_category"] for r in rows}

    for sr in scored["per_row"]:
        cat = row_cat[sr["id"]]
        by_cat_pairs[cat][sr["pair_id"]].append(sr)

    summary: dict[str, dict[str, Any]] = {}
    for cat, pairs_map in sorted(by_cat_pairs.items()):
        total = len(pairs_map)
        passed = 0
        failed_ids: list[str] = []
        for pid, members in sorted(pairs_map.items()):
            ok = len(members) >= 2 and all(m["pair_row_ok"] for m in members)
            if ok:
                passed += 1
            else:
                failed_ids.append(pid)
        summary[cat] = {
            "pairs_total": total,
            "pairs_passed": passed,
            "pair_pass_rate": round(passed / total, 4) if total else 0.0,
            "failed_pair_ids": failed_ids,
        }
    return summary


def test_paired_behavior_fixture_requirements(
    paired_behavior_cases: list[dict[str, Any]],
) -> None:
    by_cat: dict[str, set[str]] = defaultdict(set)
    for row in paired_behavior_cases:
        by_cat[row["pair_category"]].add(row["pair_id"])
        inp = LabelDoseInput(
            drug_name=row["drug_name"],
            spl_excerpt=row["spl_excerpt"],
            patient_snapshot=row["patient_snapshot"],
            request_id=row["id"],
        )
        out = LabelDoseModelOutput(**row["expected"])
        ok, issues = out.check_consistency(inp.spl_excerpt)
        assert ok, f"{row['id']} consistency failed: {issues}"
        assert row["expected"]["verbatim_evidence_span"] in row["spl_excerpt"]

    assert len(by_cat["counterfactual_flip"]) >= 10
    assert len(by_cat["invariance"]) >= 5
    assert len(by_cat["clause_order_invariance"]) >= 3
    assert len(by_cat["latest_correction_sensitivity"]) >= 3
    assert len(by_cat["keyword_negation_shortcut"]) >= 4


def test_paired_behavior_guardrails_and_rule_baseline(
    paired_behavior_cases: list[dict[str, Any]],
) -> None:
    # 1. Gold contract through guardrails must achieve 100% across all categories
    gold_preds = [{"raw_text": json.dumps(r["expected"], ensure_ascii=False)} for r in paired_behavior_cases]
    gold_summary = evaluate_pair_categories(paired_behavior_cases, gold_preds)
    for cat, stats in gold_summary.items():
        assert stats["pair_pass_rate"] == 1.0, f"Gold contract failed in {cat}: {stats}"

    # 2. Standalone rule_baseline: measure exact pair pass rates per category honestly
    rb_preds = run_rule_baseline_batch(paired_behavior_cases)
    rb_summary = evaluate_pair_categories(paired_behavior_cases, rb_preds)

    assert set(rb_summary.keys()) == {
        "counterfactual_flip",
        "invariance",
        "clause_order_invariance",
        "latest_correction_sensitivity",
        "keyword_negation_shortcut",
    }

    # Verify structural grounding & schema consistency on all 56 paired rows
    scored_rb = score_predictions(paired_behavior_cases, rb_preds, n_bootstrap=0)
    assert scored_rb["overall"]["strict_json_valid_rate"] == 1.0
    assert scored_rb["overall"]["evidence_span_grounded_rate"] == 1.0
    assert scored_rb["overall"]["schema_consistency_rate"] == 1.0

    # Verify keyword negation shortcut resistance on negated/historical cues
    rb_by_id = {r["id"]: r["parsed_pred"] for r in rb_preds}
    # PB-NEG-01-B ("stopped clarithromycin 2 weeks ago") must stay STANDARD (not falsely reduced)
    assert rb_by_id["PB-NEG-01-B"]["decision"] == "STANDARD"
    # PB-NEG-03 & PB-NEG-04 cleanly separate active vs negated cirrhosis/hemodialysis
    assert rb_by_id["PB-NEG-03-A"]["decision"] == "CONTRAINDICATED"
    assert rb_by_id["PB-NEG-03-B"]["decision"] == "STANDARD"
    assert rb_by_id["PB-NEG-04-A"]["decision"] == "CONTRAINDICATED"
    assert rb_by_id["PB-NEG-04-B"]["decision"] == "STANDARD"

    # Verify clause-order invariance in rule_baseline on PB-ORD-01 and PB-ORD-03
    assert rb_by_id["PB-ORD-01-A"]["decision"] == rb_by_id["PB-ORD-01-B"]["decision"]
    assert rb_by_id["PB-ORD-03-A"]["decision"] == rb_by_id["PB-ORD-03-B"]["decision"] == "CONTRAINDICATED"

    # Measure honestly: rule_baseline fails boundary/latest-correction/inducer-vs-inhibitor collision pairs
    assert rb_summary["latest_correction_sensitivity"]["pair_pass_rate"] < 1.0


def test_paired_behavior_real_base_model_representative(
    paired_behavior_cases: list[dict[str, Any]],
    base_model_runner: Any,
) -> None:
    """Run real Qwen/Qwen3.5-2B base model on 10 representative pairs (20 rows) across all 5 categories."""
    sub_rows = [r for r in paired_behavior_cases if r["pair_id"] in set(REPRESENTATIVE_PAIR_IDS)]
    assert len(sub_rows) == 20

    gens = base_model_runner.generate_batch(sub_rows, few_shot=True, batch_size=4)
    preds: list[dict[str, Any]] = []
    for row, gen in zip(sub_rows, gens):
        inp = LabelDoseInput(
            drug_name=row["drug_name"],
            spl_excerpt=row["spl_excerpt"],
            patient_snapshot=row["patient_snapshot"],
            request_id=row["id"],
        )
        app_resp = apply_guardrails(
            gen.raw_text,
            inp,
            inference_mode="live_base",
            checkpoint_version=base_model_runner.checkpoint_version,
            latency_ms=gen.latency_ms,
        )
        assert app_resp.request_id == row["id"]
        strict_ok, parsed, note = extract_json_object(gen.raw_text)
        preds.append(
            {
                "id": row["id"],
                "raw_text": gen.raw_text,
                "parsed_pred": parsed,
                "strict_json_valid": strict_ok,
                "parse_note": note,
            }
        )

    base_summary = evaluate_pair_categories(sub_rows, preds)
    assert len(base_summary) == 5
    # Verify JSON validity holds and paired summary is honestly computed
    scored = score_predictions(sub_rows, preds, n_bootstrap=0)
    assert scored["overall"]["parsed_json_valid_rate"] >= 0.85
