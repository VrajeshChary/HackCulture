"""4-Condition Benchmark Harness and Showcase Replay Generator for LabelDose."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from labeldose.baselines.rule_baseline import run_rule_baseline_batch
from labeldose.guardrails import apply_guardrails
from labeldose.inference import LabelDoseModelRunner, verify_batched_parity
from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION, DEFAULT_MAX_NEW_TOKENS
from labeldose.schemas import LabelDoseInput
from labeldose.scorer import compare_conditions, extract_json_object, score_predictions

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

ALL_CONDITIONS = (
    "simple_domain_method",
    "well_prompted_base",
    "adapted_model",
    "complete_application",
)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def save_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_saved_predictions(path: Path, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Saved predictions file not found for --reuse-saved-base: {path}")
    saved_rows = load_jsonl(path)
    by_id = {rec["id"]: rec for rec in saved_rows}
    missing = [row["id"] for row in rows if row["id"] not in by_id]
    if missing:
        raise ValueError(
            f"Saved predictions in {path} missing {len(missing)} row IDs (first: {missing[:3]})"
        )
    aligned: list[dict[str, Any]] = []
    for row in rows:
        rec = by_id[row["id"]]
        aligned.append(
            {
                "id": rec["id"],
                "raw_text": rec.get("raw_text"),
                "parsed_pred": rec.get("parsed_pred"),
                "strict_json_valid": rec.get("strict_json_valid"),
                "parse_note": rec.get("parse_note"),
                "latency_ms": float(rec.get("latency_ms", 0.0)),
            }
        )
    return aligned


def _summarize_latency(preds: Sequence[dict[str, Any]]) -> dict[str, float]:
    lats = [float(p.get("latency_ms", 0.0)) for p in preds]
    if not lats:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "total_s": 0.0}
    sorted_lats = sorted(lats)
    p95_idx = min(len(sorted_lats) - 1, int(0.95 * (len(sorted_lats) - 1)))
    return {
        "mean_ms": round(statistics.mean(lats), 2),
        "median_ms": round(statistics.median(lats), 2),
        "p95_ms": round(sorted_lats[p95_idx], 2),
        "total_s": round(sum(lats) / 1000.0, 2),
    }


def _run_llm_condition(
    runner: LabelDoseModelRunner,
    rows: Sequence[dict[str, Any]],
    *,
    few_shot: bool,
    batch_size: int,
    progress_label: str | None = None,
) -> list[dict[str, Any]]:
    gens = runner.generate_batch(
        rows,
        few_shot=few_shot,
        batch_size=batch_size,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        progress_label=progress_label,
    )
    records: list[dict[str, Any]] = []
    for row, gen in zip(rows, gens):
        strict_ok, parsed, parse_note = extract_json_object(gen.raw_text)
        records.append(
            {
                "id": row["id"],
                "raw_text": gen.raw_text,
                "parsed_pred": parsed,
                "strict_json_valid": strict_ok,
                "parse_note": parse_note,
                "latency_ms": gen.latency_ms,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
            }
        )
    return records


def _apply_complete_app(
    rows: Sequence[dict[str, Any]],
    raw_records: Sequence[dict[str, Any]],
    *,
    checkpoint_version: str,
) -> list[dict[str, Any]]:
    app_records: list[dict[str, Any]] = []
    for row, rec in zip(rows, raw_records):
        inp = LabelDoseInput(
            drug_name=row["drug_name"],
            spl_excerpt=row["spl_excerpt"],
            patient_snapshot=row["patient_snapshot"],
            request_id=row["id"],
        )
        resp = apply_guardrails(
            rec["raw_text"],
            inp,
            inference_mode="live_adapted",
            checkpoint_version=checkpoint_version,
            latency_ms=float(rec.get("latency_ms", 0.0)),
        )
        parsed = {
            "decision": resp.decision,
            "adjusted_dose": resp.adjusted_dose,
            "follow_up_question": resp.follow_up_question,
            "verbatim_evidence_span": resp.verbatim_evidence_span,
        }
        app_records.append(
            {
                "id": row["id"],
                "raw_text": rec["raw_text"],
                "parsed_pred": parsed,
                "strict_json_valid": rec["strict_json_valid"],
                "parse_note": rec["parse_note"],
                "latency_ms": rec.get("latency_ms", 0.0),
                "app_response": resp.model_dump(),
            }
        )
    return app_records


def _save_condition_predictions(
    out_path: Path,
    rows: Sequence[dict[str, Any]],
    preds: Sequence[dict[str, Any]],
    scored_rows: Sequence[dict[str, Any]],
) -> None:
    enriched: list[dict[str, Any]] = []
    for row, pred, sc in zip(rows, preds, scored_rows):
        enriched.append(
            {
                "id": row["id"],
                "split": row.get("split"),
                "slice": row.get("slice"),
                "pair_id": row.get("pair_id"),
                "pair_type": row.get("pair_type"),
                "generic_root": row.get("generic_root"),
                "drug_name": row.get("drug_name"),
                "raw_text": pred.get("raw_text"),
                "parsed_pred": pred.get("parsed_pred"),
                "strict_json_valid": sc["strict_json_valid"],
                "parsed_json_valid": sc["parsed_json_valid"],
                "parse_note": sc["parse_note"],
                "latency_ms": pred.get("latency_ms", 0.0),
                "expected": row["expected"],
                "score": {
                    "decision_ok": sc["decision_ok"],
                    "dose_ok": sc["dose_ok"],
                    "span_grounded": sc["span_grounded"],
                    "schema_consistent": sc["schema_consistent"],
                    "critical_false_reassurance_hit": sc["critical_false_reassurance_hit"],
                },
            }
        )
    save_jsonl(out_path, enriched)


def generate_showcase_replay(
    *,
    base_runner: LabelDoseModelRunner | None,
    adapted_runner: LabelDoseModelRunner | None,
    output_path: Path,
    batch_size: int = 8,
    saved_base_items: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate real saved replay predictions for all 17 rows of showcase.jsonl."""
    showcase_rows = load_jsonl(SPLITS_DIR / "showcase.jsonl")
    rule_preds = run_rule_baseline_batch(showcase_rows)
    base_preds = (
        _run_llm_condition(
            base_runner,
            showcase_rows,
            few_shot=True,
            batch_size=batch_size,
            progress_label="showcase:well_prompted_base",
        )
        if base_runner is not None
        else None
    )
    adapted_preds = (
        _run_llm_condition(
            adapted_runner,
            showcase_rows,
            few_shot=False,
            batch_size=batch_size,
            progress_label="showcase:adapted_model",
        )
        if adapted_runner is not None
        else None
    )

    items: list[dict[str, Any]] = []
    for idx, row in enumerate(showcase_rows):
        inp = LabelDoseInput(
            drug_name=row["drug_name"],
            spl_excerpt=row["spl_excerpt"],
            patient_snapshot=row["patient_snapshot"],
            request_id=row["id"],
        )
        rule_rec = rule_preds[idx]
        rule_app = apply_guardrails(
            rule_rec["raw_text"],
            inp,
            inference_mode="rule_baseline",
            checkpoint_version="rule-baseline-v1.0",
            latency_ms=float(rule_rec["latency_ms"]),
        )

        base_app = None
        base_raw = None
        if base_preds is not None:
            b_rec = base_preds[idx]
            base_raw = b_rec["raw_text"]
            base_app = apply_guardrails(
                b_rec["raw_text"],
                inp,
                inference_mode="live_base",
                checkpoint_version=base_runner.checkpoint_version if base_runner else f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION[:8]}",
                latency_ms=float(b_rec["latency_ms"]),
            ).model_dump()
        elif saved_base_items and row["id"] in saved_base_items:
            prev = saved_base_items[row["id"]]
            base_app = prev.get("well_prompted_base")
            base_raw = prev.get("well_prompted_base_raw")

        adapted_app = None
        adapted_raw = None
        if adapted_preds is not None:
            a_rec = adapted_preds[idx]
            adapted_raw = a_rec["raw_text"]
            adapted_app = apply_guardrails(
                a_rec["raw_text"],
                inp,
                inference_mode="live_adapted",
                checkpoint_version=adapted_runner.checkpoint_version if adapted_runner else "adapted-lora",
                latency_ms=float(a_rec["latency_ms"]),
            ).model_dump()

        story_step = "Additional"
        if row["id"].startswith("SC-CASE1"):
            story_step = "Case 1: Ordinary Workflow"
        elif row["id"].startswith("SC-CASE2"):
            story_step = "Case 2: Single Decisive Fact Reversal"
        elif row["id"].startswith("SC-CASE3"):
            story_step = "Case 3: Missing-Evidence NEED_INFO"

        items.append(
            {
                "id": row["id"],
                "story_step": story_step,
                "slice": row["slice"],
                "pair_id": row.get("pair_id"),
                "pair_type": row.get("pair_type"),
                "generic_root": row["generic_root"],
                "drug_name": row["drug_name"],
                "spl_excerpt": row["spl_excerpt"],
                "patient_snapshot": row["patient_snapshot"],
                "expected": row["expected"],
                "rule_baseline": rule_app.model_dump(),
                "well_prompted_base": base_app,
                "well_prompted_base_raw": base_raw,
                "adapted_complete_app": adapted_app,
                "adapted_raw": adapted_raw,
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "showcase",
        "row_count": len(items),
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "adapter_checkpoint": adapted_runner.checkpoint_version if adapted_runner else None,
        "items": items,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def run_benchmark(
    *,
    splits: Sequence[str] = ("val",),
    conditions: Sequence[str] = ("simple_domain_method", "well_prompted_base"),
    adapter_dir: str | Path | None = None,
    batch_size: int = 8,
    n_bootstrap: int = 2000,
    unseal_test: bool = False,
    include_showcase: bool = True,
    reuse_saved_base: bool = False,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for sp in splits:
        if sp == "sealed_test" and not unseal_test:
            raise PermissionError(
                "sealed_test.jsonl is frozen until the final adapted checkpoint is locked. "
                "Pass --unseal-test only when evaluating the final locked checkpoint."
            )

    for cond in conditions:
        if cond not in ALL_CONDITIONS:
            raise ValueError(f"Unknown condition {cond!r}; expected one of {ALL_CONDITIONS}")
        if cond in {"adapted_model", "complete_application"} and adapter_dir is None:
            raise ValueError(f"Condition {cond!r} requires --adapter-dir")

    base_runner: LabelDoseModelRunner | None = None
    adapted_runner: LabelDoseModelRunner | None = None
    parity_report: dict[str, Any] | None = None

    if "well_prompted_base" in conditions and not reuse_saved_base:
        base_runner = LabelDoseModelRunner(adapter_dir=None)
    if "adapted_model" in conditions or "complete_application" in conditions:
        adapted_runner = LabelDoseModelRunner(adapter_dir=adapter_dir)

    if reuse_saved_base and parity_report is None and adapted_runner is None:
        existing_bench = out_dir / "benchmark_results.json"
        if existing_bench.exists():
            with open(existing_bench, "r", encoding="utf-8") as f:
                parity_report = json.load(f).get("batched_parity_check")

    results_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_verification": adapted_runner.adapter_verification if adapted_runner else None,
        "inference_settings": {
            "dtype": "bfloat16",
            "use_kernels": False,
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "batch_size": batch_size,
            "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET", "1"),
        },
        "sealed_test_status": (
            "evaluated_with_locked_checkpoint"
            if "sealed_test" in splits
            else "frozen_pending_adapted_checkpoint"
        ),
        "batched_parity_check": parity_report,
        "splits": {},
    }

    for sp in splits:
        rows = load_jsonl(SPLITS_DIR / f"{sp}.jsonl")

        # 3-row batched vs batch_size=1 parity check on first loaded LLM runner
        if parity_report is None and (base_runner is not None or adapted_runner is not None):
            check_runner = adapted_runner or base_runner
            check_few_shot = adapted_runner is None
            assert check_runner is not None
            parity_rows = rows[1:4] if len(rows) >= 4 else rows[:3]
            parity_report = verify_batched_parity(
                check_runner,
                parity_rows,
                few_shot=check_few_shot,
                batch_size=batch_size,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            )
            parity_report["checked_row_ids"] = [r["id"] for r in parity_rows]
            results_payload["batched_parity_check"] = parity_report

        split_conditions: dict[str, Any] = {}
        scored_by_condition: dict[str, list[dict[str, Any]]] = {}
        adapted_raw_cache: list[dict[str, Any]] | None = None

        for cond in conditions:
            if cond == "simple_domain_method":
                preds = run_rule_baseline_batch(rows)
            elif cond == "well_prompted_base":
                if reuse_saved_base:
                    preds = _load_saved_predictions(preds_dir / f"{sp}_well_prompted_base.jsonl", rows)
                else:
                    assert base_runner is not None
                    preds = _run_llm_condition(
                        base_runner,
                        rows,
                        few_shot=True,
                        batch_size=batch_size,
                        progress_label=f"{sp}:well_prompted_base",
                    )
            elif cond == "adapted_model":
                assert adapted_runner is not None
                preds = _run_llm_condition(
                    adapted_runner,
                    rows,
                    few_shot=False,
                    batch_size=batch_size,
                    progress_label=f"{sp}:adapted_model",
                )
                adapted_raw_cache = preds
            elif cond == "complete_application":
                assert adapted_runner is not None
                if adapted_raw_cache is None:
                    adapted_raw_cache = _run_llm_condition(
                        adapted_runner,
                        rows,
                        few_shot=False,
                        batch_size=batch_size,
                        progress_label=f"{sp}:adapted_model",
                    )
                preds = _apply_complete_app(
                    rows,
                    adapted_raw_cache,
                    checkpoint_version=adapted_runner.checkpoint_version,
                )
            else:
                raise AssertionError(cond)

            scored = score_predictions(rows, preds, n_bootstrap=n_bootstrap)
            if not (reuse_saved_base and cond == "well_prompted_base"):
                _save_condition_predictions(
                    preds_dir / f"{sp}_{cond}.jsonl",
                    rows,
                    preds,
                    scored["per_row"],
                )
            scored_by_condition[cond] = scored["per_row"]
            split_conditions[cond] = {
                "overall": scored["overall"],
                "per_slice": scored["per_slice"],
                "per_decision": scored["per_decision"],
                "cluster_bootstrap_95ci": scored["cluster_bootstrap_95ci"],
                "latency_summary": _summarize_latency(preds),
            }

        paired_comparisons: dict[str, Any] = {}
        if "well_prompted_base" in scored_by_condition and "simple_domain_method" in scored_by_condition:
            paired_comparisons["well_prompted_base_vs_simple_domain_method"] = compare_conditions(
                scored_by_condition["well_prompted_base"],
                scored_by_condition["simple_domain_method"],
            )
        if "adapted_model" in scored_by_condition and "well_prompted_base" in scored_by_condition:
            paired_comparisons["adapted_model_vs_well_prompted_base"] = compare_conditions(
                scored_by_condition["adapted_model"],
                scored_by_condition["well_prompted_base"],
            )
        if "adapted_model" in scored_by_condition and "simple_domain_method" in scored_by_condition:
            paired_comparisons["adapted_model_vs_simple_domain_method"] = compare_conditions(
                scored_by_condition["adapted_model"],
                scored_by_condition["simple_domain_method"],
            )
        if "complete_application" in scored_by_condition and "adapted_model" in scored_by_condition:
            paired_comparisons["complete_application_vs_adapted_model"] = compare_conditions(
                scored_by_condition["complete_application"],
                scored_by_condition["adapted_model"],
            )
        if "complete_application" in scored_by_condition and "well_prompted_base" in scored_by_condition:
            paired_comparisons["complete_application_vs_well_prompted_base"] = compare_conditions(
                scored_by_condition["complete_application"],
                scored_by_condition["well_prompted_base"],
            )

        results_payload["splits"][sp] = {
            "row_count": len(rows),
            "unique_generic_roots": len({r["generic_root"] for r in rows}),
            "conditions": split_conditions,
            "paired_comparisons": paired_comparisons,
        }

    if include_showcase:
        showcase_path = preds_dir / "showcase_replay.json"
        saved_base_items: dict[str, dict[str, Any]] | None = None
        if reuse_saved_base and base_runner is None and showcase_path.exists():
            with open(showcase_path, "r", encoding="utf-8") as f:
                existing_showcase = json.load(f)
            saved_base_items = {
                item["id"]: item for item in existing_showcase.get("items", []) if "id" in item
            }
        showcase_payload = generate_showcase_replay(
            base_runner=base_runner,
            adapted_runner=adapted_runner,
            output_path=showcase_path,
            batch_size=batch_size,
            saved_base_items=saved_base_items,
        )
        has_rule = any(item.get("rule_baseline") is not None for item in showcase_payload["items"])
        has_base = any(item.get("well_prompted_base") is not None for item in showcase_payload["items"])
        has_adapted = any(
            item.get("adapted_complete_app") is not None for item in showcase_payload["items"]
        )
        results_payload["showcase_replay_summary"] = {
            "path": "results/predictions/showcase_replay.json",
            "row_count": showcase_payload["row_count"],
            "conditions_included": [
                c
                for c, present in (
                    ("rule_baseline", has_rule),
                    ("well_prompted_base", has_base),
                    ("adapted_complete_app", has_adapted),
                )
                if present
            ],
        }

    out_json = out_dir / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    return results_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LabelDose benchmark conditions.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        choices=["val", "sealed_test"],
        help="Splits to evaluate (default: val; sealed_test requires --unseal-test).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["simple_domain_method", "well_prompted_base"],
        choices=list(ALL_CONDITIONS),
        help="Benchmark conditions to execute.",
    )
    parser.add_argument("--adapter-dir", type=str, default=None, help="Path to LoRA adapter dir.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for greedy LLM inference.")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Cluster bootstrap iterations.")
    parser.add_argument("--unseal-test", action="store_true", help="Allow evaluating sealed_test.jsonl.")
    parser.add_argument("--skip-showcase", action="store_true", help="Skip generating showcase_replay.json.")
    parser.add_argument(
        "--reuse-saved-base",
        action="store_true",
        help="Reuse saved well_prompted_base predictions and showcase_replay.json base outputs instead of running GPU inference.",
    )
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    payload = run_benchmark(
        splits=args.splits,
        conditions=args.conditions,
        adapter_dir=args.adapter_dir,
        batch_size=args.batch_size,
        n_bootstrap=args.bootstrap,
        unseal_test=args.unseal_test,
        include_showcase=not args.skip_showcase,
        reuse_saved_base=args.reuse_saved_base,
        output_dir=args.output_dir,
    )
    for sp, sp_data in payload["splits"].items():
        print(f"\n=== Split: {sp} (n={sp_data['row_count']}) ===")
        for cond, c_data in sp_data["conditions"].items():
            ov = c_data["overall"]
            print(
                f"  {cond}: decision={ov['decision_exact_match']:.1%}, "
                f"dose={ov['adjusted_dose_match']:.1%}, "
                f"span={ov['evidence_span_grounded_rate']:.1%}, "
                f"strict_json={ov['strict_json_valid_rate']:.1%}, "
                f"flip_pair={ov['counterfactual_flip_pair_accuracy']}, "
                f"inv_pair={ov['invariance_pair_accuracy']}, "
                f"need_info_f1={ov['need_info_f1']:.3f}, "
                f"crit_reassure={ov['critical_false_reassurance_rate']:.1%}"
            )


if __name__ == "__main__":
    main()
