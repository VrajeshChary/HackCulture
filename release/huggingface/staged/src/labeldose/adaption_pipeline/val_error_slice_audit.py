"""Validation error-slice audit and targeted remediation report for LabelDose (before unsealing sealed_test)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from labeldose.scorer import score_predictions, score_row

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VAL_PATH = REPO_ROOT / "data" / "splits" / "val.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "checkpoints" / "val_error_slice_audit.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _extract_error_slices(row: dict[str, Any], pred_rec: dict[str, Any], scored: dict[str, Any]) -> list[str]:
    slices: list[str] = []
    if not scored["parsed_json_valid"] or not scored["strict_json_valid"]:
        slices.append("invalid_json")
    if scored["parsed_json_valid"] and not scored["decision_ok"]:
        slices.append("wrong_decision")
    if scored["dose_applicable"] and not scored["dose_ok"]:
        slices.append("dose_mismatch")
    if (scored["need_info_gold_pos"] and not scored["need_info_pred_pos"]) or (
        scored["pred_decision"] == "NEED_INFO" and not scored["need_info_gold_pos"]
    ):
        slices.append("missing_need_info")
    if scored["parsed_json_valid"] and not scored["span_grounded"]:
        slices.append("ungrounded_span")
    if scored["parsed_json_valid"] and not scored["schema_consistent"]:
        slices.append("schema_violation")
    return slices


def audit_validation_predictions(
    val_rows: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    *,
    condition_name: str = "adapted_model",
    examples_per_slice: int = 4,
) -> dict[str, Any]:
    """Inspect validation mistakes across orthogonal error slices and dataset slices."""
    if len(val_rows) != len(predictions):
        raise ValueError(
            f"Validation rows ({len(val_rows)}) != prediction rows ({len(predictions)})"
        )

    pred_by_id = {p["id"]: p for p in predictions if "id" in p}
    aligned_preds = (
        [pred_by_id[r["id"]] for r in val_rows]
        if len(pred_by_id) == len(val_rows)
        else list(predictions)
    )

    overall_report = score_predictions(val_rows, aligned_preds, n_bootstrap=0)
    error_counts: Counter[str] = Counter()
    confusion_pairs: Counter[str] = Counter()
    slice_error_matrix: dict[str, Counter[str]] = defaultdict(Counter)
    slice_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    critical_false_reassurance_examples: list[dict[str, Any]] = []

    for row, pred_rec in zip(val_rows, aligned_preds):
        if "raw_text" in pred_rec and pred_rec.get("parsed_pred") is None:
            sc = score_row(row, raw_text=pred_rec["raw_text"])
        elif "parsed_pred" in pred_rec:
            sc = score_row(
                row,
                raw_text=pred_rec.get("raw_text"),
                parsed_pred=pred_rec["parsed_pred"],
                strict_json_valid=pred_rec.get("strict_json_valid"),
                parse_note=pred_rec.get("parse_note"),
            )
        else:
            sc = score_row(row, parsed_pred=pred_rec, strict_json_valid=True, parse_note="direct_dict")

        err_slices = _extract_error_slices(row, pred_rec, sc)
        dataset_slice = row.get("slice", "unknown")

        if sc["parsed_json_valid"] and not sc["decision_ok"]:
            confusion_pairs[f"{sc['gold_decision']}->{sc['pred_decision']}"] += 1

        parsed_pred = pred_rec.get("parsed_pred") or {}
        example_payload = {
            "id": row["id"],
            "drug_name": row["drug_name"],
            "generic_root": row["generic_root"],
            "dataset_slice": dataset_slice,
            "pair_id": row.get("pair_id"),
            "gold_decision": sc["gold_decision"],
            "pred_decision": sc["pred_decision"],
            "gold_adjusted_dose": sc["gold_adjusted_dose"],
            "pred_adjusted_dose": sc["pred_adjusted_dose"],
            "pred_follow_up_question": sc["pred_follow_up_question"],
            "patient_snapshot": row["patient_snapshot"][:240],
            "parse_note": sc["parse_note"],
            "schema_issues": sc["schema_issues"],
            "pred_span_preview": str(parsed_pred.get("verbatim_evidence_span", ""))[:180],
            "error_slices": err_slices,
        }

        if sc["critical_false_reassurance_hit"] and len(critical_false_reassurance_examples) < 6:
            critical_false_reassurance_examples.append(example_payload)

        for es in err_slices:
            error_counts[es] += 1
            slice_error_matrix[dataset_slice][es] += 1
            if len(slice_examples[es]) < examples_per_slice:
                slice_examples[es].append(example_payload)

    n = len(val_rows)
    remediations: list[dict[str, Any]] = []
    if error_counts["invalid_json"] > 0:
        remediations.append(
            {
                "error_slice": "invalid_json",
                "count": error_counts["invalid_json"],
                "priority": "HIGH",
                "diagnosis": "Model emitted prose, markdown fences, or truncated JSON.",
                "action": "Check max_new_tokens=512 truncation and verify prompt_rephrase=False + strict JSON completion formatting in Adaption upload.",
            }
        )
    if error_counts["missing_need_info"] > 0:
        remediations.append(
            {
                "error_slice": "missing_need_info",
                "count": error_counts["missing_need_info"],
                "priority": "HIGH",
                "diagnosis": "Model either guessed MONITOR/STANDARD when a decisive parameter was missing or over-triggered NEED_INFO.",
                "action": "Inspect missing_evidence examples; emphasize Rule 4 (missing decisive CrCl/eGFR/Child-Pugh/CYP status -> NEED_INFO) or upsample missing_evidence rows in a single targeted iteration.",
            }
        )
    if error_counts["wrong_decision"] > 0:
        top_confusions = confusion_pairs.most_common(3)
        remediations.append(
            {
                "error_slice": "wrong_decision",
                "count": error_counts["wrong_decision"],
                "priority": "HIGH",
                "diagnosis": f"Top decision confusion pairs: {top_confusions}.",
                "action": "Inspect worst dataset slices (renal_exception, hepatic_exception, interaction_precedence) and verify boundary inequalities / precedence rules in training rows.",
            }
        )
    if error_counts["dose_mismatch"] > 0:
        remediations.append(
            {
                "error_slice": "dose_mismatch",
                "count": error_counts["dose_mismatch"],
                "priority": "MEDIUM",
                "diagnosis": "Decision matched or dose was applicable, but exact label dose/frequency string diverged.",
                "action": "Verify completion adjusted_dose matches verbatim label regimen strings and check datasets.adapt did not paraphrase numeric regimens.",
            }
        )
    if error_counts["ungrounded_span"] > 0:
        remediations.append(
            {
                "error_slice": "ungrounded_span",
                "count": error_counts["ungrounded_span"],
                "priority": "MEDIUM",
                "diagnosis": "Predicted verbatim_evidence_span was paraphrased or truncated outside spl_excerpt.",
                "action": "Ensure brand_controls.blueprint forbids paraphrasing verbatim_evidence_span and confirm datasets.adapt integrity gate passed >= 98%.",
            }
        )
    if error_counts["schema_violation"] > 0:
        remediations.append(
            {
                "error_slice": "schema_violation",
                "count": error_counts["schema_violation"],
                "priority": "MEDIUM",
                "diagnosis": "Null/non-null invariants violated (e.g., adjusted_dose set on CONTRAINDICATED or follow_up_question set on non-NEED_INFO).",
                "action": "Verify training completions obey LabelDoseModelOutput invariants and confirm guardrail alignment.",
            }
        )

    ov = overall_report["overall"]
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "condition": condition_name,
        "val_row_count": n,
        "overall_metrics": ov,
        "per_slice_metrics": overall_report["per_slice"],
        "error_slice_summary": {
            key: {
                "count": int(error_counts[key]),
                "rate": round(error_counts[key] / n, 4) if n else 0.0,
            }
            for key in (
                "wrong_decision",
                "dose_mismatch",
                "missing_need_info",
                "ungrounded_span",
                "invalid_json",
                "schema_violation",
            )
        },
        "top_confusion_pairs": [
            {"pair": pair, "count": cnt} for pair, cnt in confusion_pairs.most_common(10)
        ],
        "dataset_slice_error_breakdown": {
            ds_slice: dict(cnts) for ds_slice, cnts in sorted(slice_error_matrix.items())
        },
        "critical_false_reassurance_examples": critical_false_reassurance_examples,
        "slice_examples": dict(slice_examples),
        "targeted_remediations": remediations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit validation error slices for LabelDose.")
    parser.add_argument("--val-path", type=str, default=str(DEFAULT_VAL_PATH))
    parser.add_argument(
        "--predictions",
        type=str,
        default=str(REPO_ROOT / "results" / "predictions" / "val_well_prompted_base.jsonl"),
        help="Prediction JSONL path (e.g., val_adapted_model.jsonl or val_well_prompted_base.jsonl).",
    )
    parser.add_argument("--condition", type=str, default="well_prompted_base")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()

    val_rows = _load_jsonl(Path(args.val_path))
    preds = _load_jsonl(Path(args.predictions))
    report = audit_validation_predictions(
        val_rows,
        preds,
        condition_name=args.condition,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Audit written to {out_path} ({report['condition']}, n={report['val_row_count']})")
    for k, v in report["error_slice_summary"].items():
        print(f"  {k}: {v['count']} ({v['rate']:.1%})")


if __name__ == "__main__":
    main()
