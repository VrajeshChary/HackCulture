"""Dataset canonicalization, Adaption SDK payload builders, and post-adapt integrity gate."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from labeldose.prompts import BASE_MODEL_ID, SYSTEM_PROMPT, format_sft_example
from labeldose.schemas import DECISION_VALUES, DatasetRow, LabelDoseModelOutput
from labeldose.scorer import adjusted_dose_match

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_SPLIT = REPO_ROOT / "data" / "splits" / "train.jsonl"
DEFAULT_VAL_SPLIT = REPO_ROOT / "data" / "splits" / "val.jsonl"
DEFAULT_STAGING_DIR = REPO_ROOT / "checkpoints" / "staging"

MIN_AUTOSCIENTIST_SFT_ROWS = 1000
INTEGRITY_PASS_THRESHOLD = 0.98

ADAPTION_BRAND_BLUEPRINT: str = (
    "Preserve exact clinical dosing numbers, renal/hepatic thresholds (CrCl, eGFR, Child-Pugh), "
    "CYP/P-gp drug interaction contraindications, strict JSON schema (decision, adjusted_dose, "
    "follow_up_question, verbatim_evidence_span), and exact verbatim_evidence_span substrings copied "
    "character-for-character from the FDA SPL Excerpt. Never paraphrase numeric thresholds, "
    "never alter decision labels, and never add prose outside the JSON object."
)

DEFAULT_ADAPT_PARAMS: dict[str, Any] = {
    "column_mapping": {"prompt": "prompt", "completion": "completion"},
    "training_type": "instruction_dataset",
    "brand_controls": {
        "length": "concise",
        "hallucination_mitigation": False,
        "blueprint": ADAPTION_BRAND_BLUEPRINT,
    },
    "recipe_specification": {
        "recipes": {
            "deduplication": True,
            "prompt_rephrase": False,
            "reasoning_traces": False,
        }
    },
}

DEFAULT_AUTOSCIENTIST_PARAMS: dict[str, Any] = {
    "model": BASE_MODEL_ID,
    "training_method": "instruction",
    "data_format": "instruction",
    "hyperparams": {
        "training_type": "lora",
        "batch_size": "max",
        "lora_r": 16,
        "lora_alpha": 32,
    },
    "max_iterations": 3,
    "target_win_rate": 0.75,
}

VAL_CUSTOM_EVAL_RUBRIC: str = (
    "Evaluate whether the assistant completion is a single raw JSON object with exact keys "
    "(decision, adjusted_dose, follow_up_question, verbatim_evidence_span), applies strict precedence "
    "(CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD, or NEED_INFO when decisive renal/hepatic/CYP "
    "evidence is missing), preserves exact label dosing regimens, and copies verbatim_evidence_span "
    "character-for-character from the FDA SPL Excerpt without hallucination. "
    "Score the completion on a 0 to 10 integer scale, where 10 means it fully meets all these criteria "
    "and 0 means it meets none of them."
)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def save_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def validate_sft_jsonl(
    sft_path: str | Path,
    *,
    source_rows: Sequence[dict[str, Any]] | None = None,
    min_rows: int = 1,
) -> dict[str, Any]:
    """Validate formatted prompt/completion JSONL against Adaption SFT & LabelDose invariants."""
    path = Path(sft_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT JSONL file not found: {path}")

    sft_rows = load_jsonl(path)
    if len(sft_rows) < min_rows:
        raise ValueError(f"{path} has {len(sft_rows)} rows, below minimum {min_rows}")

    if source_rows is not None and len(source_rows) != len(sft_rows):
        raise ValueError(
            f"Source row count ({len(source_rows)}) != SFT row count ({len(sft_rows)})"
        )

    errors: list[dict[str, Any]] = []
    decision_counts: dict[str, int] = {d: 0 for d in DECISION_VALUES}

    for idx, rec in enumerate(sft_rows):
        if set(rec.keys()) != {"prompt", "completion"}:
            errors.append({"index": idx, "reason": f"unexpected keys: {sorted(rec.keys())}"})
            continue
        prompt = rec["prompt"]
        completion = rec["completion"]
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append({"index": idx, "reason": "empty prompt"})
            continue
        if SYSTEM_PROMPT not in prompt:
            errors.append({"index": idx, "reason": "missing canonical SYSTEM_PROMPT in prompt"})
            continue
        if not isinstance(completion, str) or not completion.strip():
            errors.append({"index": idx, "reason": "empty completion"})
            continue

        try:
            comp_obj = json.loads(completion)
        except Exception as exc:
            errors.append({"index": idx, "reason": f"completion invalid JSON: {exc}"})
            continue

        if not isinstance(comp_obj, dict) or set(comp_obj.keys()) != {
            "decision",
            "adjusted_dose",
            "follow_up_question",
            "verbatim_evidence_span",
        }:
            errors.append({"index": idx, "reason": f"completion keys mismatch: {comp_obj!r}"})
            continue

        try:
            model_out = LabelDoseModelOutput.model_validate(comp_obj)
        except Exception as exc:
            errors.append({"index": idx, "reason": f"schema validation failed: {exc}"})
            continue

        spl_excerpt = source_rows[idx]["spl_excerpt"] if source_rows is not None else None
        ok, issues = model_out.check_consistency(spl_excerpt)
        if not ok:
            errors.append({"index": idx, "reason": "; ".join(issues)})
            continue

        if spl_excerpt is not None and model_out.verbatim_evidence_span not in spl_excerpt:
            errors.append(
                {
                    "index": idx,
                    "reason": "verbatim_evidence_span is not an exact substring of spl_excerpt",
                }
            )
            continue

        decision_counts[model_out.decision] += 1

    return {
        "path": str(path),
        "row_count": len(sft_rows),
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "errors_sample": errors[:10],
        "decision_counts": decision_counts,
        "meets_autoscientist_min_rows": len(sft_rows) >= MIN_AUTOSCIENTIST_SFT_ROWS,
    }


def prepare_sft_upload_files(
    *,
    train_path: str | Path = DEFAULT_TRAIN_SPLIT,
    val_path: str | Path = DEFAULT_VAL_SPLIT,
    staging_dir: str | Path = DEFAULT_STAGING_DIR,
) -> dict[str, Any]:
    """Validate train/val splits and write canonical Adaption prompt/completion JSONL files."""
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)

    # Validate raw dataset rows against DatasetRow schema
    for row in train_rows:
        DatasetRow.model_validate(row)
    for row in val_rows:
        DatasetRow.model_validate(row)

    train_sft = [format_sft_example(row) for row in train_rows]
    val_sft = [format_sft_example(row) for row in val_rows]

    out_dir = Path(staging_dir)
    train_sft_path = out_dir / "train_sft.jsonl"
    val_sft_path = out_dir / "val_sft.jsonl"
    save_jsonl(train_sft_path, train_sft)
    save_jsonl(val_sft_path, val_sft)

    train_report = validate_sft_jsonl(
        train_sft_path,
        source_rows=train_rows,
        min_rows=MIN_AUTOSCIENTIST_SFT_ROWS,
    )
    val_report = validate_sft_jsonl(
        val_sft_path,
        source_rows=val_rows,
        min_rows=150,
    )

    if not train_report["valid"]:
        raise ValueError(f"train_sft.jsonl failed validation: {train_report['errors_sample']}")
    if not val_report["valid"]:
        raise ValueError(f"val_sft.jsonl failed validation: {val_report['errors_sample']}")

    return {
        "train_sft_path": str(train_sft_path),
        "val_sft_path": str(val_sft_path),
        "train_validation": train_report,
        "val_validation": val_report,
    }


def build_adaption_payloads(
    *,
    train_sft_path: str | Path,
    idempotency_prefix: str = "labeldose-v1",
) -> dict[str, Any]:
    """Construct exact Adaption SDK 0.21.0 call payloads for raw upload, adapt, and AutoScientist."""
    return {
        "upload_raw": {
            "path": str(train_sft_path),
            "name": "labeldose-train-raw",
            "processing_mode": "raw",
            "column_mapping": {"prompt": "prompt", "completion": "completion"},
        },
        "upload_adapt_source": {
            "path": str(train_sft_path),
            "name": "labeldose-train-adapt-src",
            "processing_mode": "adapt",
        },
        "adapt_estimate": {
            **DEFAULT_ADAPT_PARAMS,
            "estimate": True,
        },
        "adapt_run": {
            **DEFAULT_ADAPT_PARAMS,
            "job_specification": {"idempotency_key": f"{idempotency_prefix}-adapt"},
            "estimate": False,
        },
        "custom_eval": {
            "name": "labeldose-clinical-grounding-rubric",
            "judge_prompt": VAL_CUSTOM_EVAL_RUBRIC,
        },
        "autoscientist_create": {
            **DEFAULT_AUTOSCIENTIST_PARAMS,
            "idempotency_key": f"{idempotency_prefix}-autoscientist",
        },
    }


def _extract_prompt_and_completion(rec: dict[str, Any]) -> tuple[str | None, str | None]:
    prompt: str | None = None
    for key in ("enhanced_prompt", "adapted_prompt", "prompt", "instruction", "input"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            prompt = val
            break

    completion: str | None = None
    for key in ("enhanced_completion", "adapted_completion", "completion", "response", "output"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            completion = val
            break

    return prompt, completion


def _normalize_key_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_adapted_dataset_integrity(
    adapted_jsonl_path: str | Path,
    source_rows: Sequence[dict[str, Any]],
    *,
    filtered_output_path: str | Path | None = None,
    pass_threshold: float = INTEGRITY_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Mandatory post-adapt integrity gate before training on adapted_dataset_id.

    Verifies for every downloaded adapted row:
      1. Valid strict JSON completion matching LabelDoseModelOutput schema.
      2. Exact preservation of gold `decision` and `adjusted_dose`.
      3. Exact character-for-character substring match of `verbatim_evidence_span` in `spl_excerpt`.
    """
    adapted_rows = load_jsonl(adapted_jsonl_path)

    # Index source rows by canonical formatted prompt AND normalized (spl_excerpt, patient_snapshot)
    prompt_index: dict[str, dict[str, Any]] = {}
    spl_patient_index: list[tuple[str, str, dict[str, Any]]] = []
    for row in source_rows:
        sft = format_sft_example(row)
        prompt_index[_normalize_key_text(sft["prompt"])] = row
        spl_patient_index.append(
            (
                _normalize_key_text(row["spl_excerpt"]),
                _normalize_key_text(row["patient_snapshot"]),
                row,
            )
        )

    total = len(adapted_rows)
    passed_records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    counts = {
        "json_valid": 0,
        "schema_valid": 0,
        "decision_preserved": 0,
        "dose_preserved": 0,
        "exact_span_match": 0,
        "matched_to_source": 0,
        "all_checks_passed": 0,
    }

    for idx, rec in enumerate(adapted_rows):
        prompt_raw, comp_raw = _extract_prompt_and_completion(rec)
        if not prompt_raw or not comp_raw:
            failures.append({"index": idx, "reason": "missing_prompt_or_completion"})
            continue

        norm_prompt = _normalize_key_text(prompt_raw)
        src_row = prompt_index.get(norm_prompt)
        if src_row is None:
            for norm_spl, norm_pt, cand in spl_patient_index:
                if norm_spl in norm_prompt and norm_pt in norm_prompt:
                    src_row = cand
                    break

        if src_row is None:
            failures.append({"index": idx, "reason": "unmatched_source_row"})
            continue
        counts["matched_to_source"] += 1

        try:
            comp_obj = json.loads(comp_raw.strip())
        except Exception as exc:
            failures.append(
                {"index": idx, "source_id": src_row["id"], "reason": f"invalid_json: {exc}"}
            )
            continue
        if not isinstance(comp_obj, dict):
            failures.append({"index": idx, "source_id": src_row["id"], "reason": "json_not_object"})
            continue
        counts["json_valid"] += 1

        try:
            parsed = LabelDoseModelOutput.model_validate(comp_obj)
        except Exception as exc:
            failures.append(
                {"index": idx, "source_id": src_row["id"], "reason": f"schema_error: {exc}"}
            )
            continue

        schema_ok, issues = parsed.check_consistency(src_row["spl_excerpt"])
        if not schema_ok:
            failures.append(
                {
                    "index": idx,
                    "source_id": src_row["id"],
                    "reason": f"consistency_error: {'; '.join(issues)}",
                }
            )
            continue
        counts["schema_valid"] += 1

        gold = src_row["expected"]
        decision_ok = parsed.decision == gold["decision"]
        if decision_ok:
            counts["decision_preserved"] += 1

        if gold["decision"] in {"STANDARD", "DOSE_REDUCE"} and gold.get("adjusted_dose"):
            dose_ok = adjusted_dose_match(parsed.adjusted_dose, gold["adjusted_dose"])
        elif gold["decision"] in {"CONTRAINDICATED", "NEED_INFO"}:
            dose_ok = parsed.adjusted_dose is None
        else:
            # MONITOR: allow None or matching dose
            dose_ok = (parsed.adjusted_dose is None) or adjusted_dose_match(
                parsed.adjusted_dose, gold.get("adjusted_dose")
            )
        if dose_ok:
            counts["dose_preserved"] += 1

        exact_span_ok = parsed.verbatim_evidence_span in src_row["spl_excerpt"]
        if exact_span_ok:
            counts["exact_span_match"] += 1

        if decision_ok and dose_ok and exact_span_ok:
            counts["all_checks_passed"] += 1
            passed_records.append(
                {
                    "prompt": prompt_raw,
                    "completion": json.dumps(
                        {
                            "decision": parsed.decision,
                            "adjusted_dose": parsed.adjusted_dose,
                            "follow_up_question": parsed.follow_up_question,
                            "verbatim_evidence_span": parsed.verbatim_evidence_span,
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        else:
            reasons: list[str] = []
            if not decision_ok:
                reasons.append(f"decision_changed:{gold['decision']}->{parsed.decision}")
            if not dose_ok:
                reasons.append(
                    f"dose_changed:{gold.get('adjusted_dose')!r}->{parsed.adjusted_dose!r}"
                )
            if not exact_span_ok:
                reasons.append("span_not_exact_substring")
            failures.append(
                {
                    "index": idx,
                    "source_id": src_row["id"],
                    "reason": ";".join(reasons),
                }
            )

    pass_rate = round(counts["all_checks_passed"] / total, 4) if total > 0 else 0.0
    selected = (
        pass_rate >= pass_threshold
        and len(passed_records) >= MIN_AUTOSCIENTIST_SFT_ROWS
    )

    if filtered_output_path is not None and passed_records:
        save_jsonl(filtered_output_path, passed_records)

    return {
        "adapted_jsonl_path": str(adapted_jsonl_path),
        "total_adapted_rows": total,
        "counts": counts,
        "integrity_pass_rate": pass_rate,
        "pass_threshold": pass_threshold,
        "meets_autoscientist_min_rows": len(passed_records) >= MIN_AUTOSCIENTIST_SFT_ROWS,
        "gate_passed": selected,
        "recommended_dataset": "adapted" if selected else "raw_fallback",
        "filtered_row_count": len(passed_records),
        "filtered_output_path": str(filtered_output_path) if filtered_output_path else None,
        "failures_sample": failures[:15],
    }
