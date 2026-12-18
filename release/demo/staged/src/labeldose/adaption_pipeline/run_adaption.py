"""End-to-end Adaption SDK pipeline + local dual-layout validation for LabelDose (M3)."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from labeldose.adaption_pipeline.export_and_verify import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_RELOAD_JSON,
    DEFAULT_TGZ_PATH,
    download_autoscientist_archive,
    extract_autoscientist_archive,
    verify_adapter_reload_subprocess,
)
from labeldose.adaption_pipeline.prepare_upload import (
    ADAPTION_BRAND_BLUEPRINT,
    DEFAULT_ADAPT_PARAMS,
    DEFAULT_AUTOSCIENTIST_PARAMS,
    DEFAULT_STAGING_DIR,
    DEFAULT_TRAIN_SPLIT,
    DEFAULT_VAL_SPLIT,
    VAL_CUSTOM_EVAL_RUBRIC,
    build_adaption_payloads,
    load_jsonl,
    prepare_sft_upload_files,
    save_jsonl,
    verify_adapted_dataset_integrity,
)
from labeldose.adaption_pipeline.val_error_slice_audit import audit_validation_predictions
from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
DEFAULT_STATE_JSON = ARTIFACTS_DIR / "adaption_state.json"
DEFAULT_R4_MD = ARTIFACTS_DIR / "R4_PENDING_ACTIONS.md"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def _build_visualize_checklist(
    *,
    train_raw_id: str | None = None,
    adapted_dataset_id: str | None = None,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "item_id": "viz_1_adapted_dataset",
            "title": "Adaption Visualize: Adapted Dataset Quality & Row Comparison",
            "target_id": adapted_dataset_id or "<adapted_dataset_id>",
            "captured": False,
            "evidence_path": "artifacts/visualize_adapted_dataset.png",
            "instructions": (
                "Open Adaption web app -> Datasets -> select adapted dataset -> open Visualize tab. "
                "Capture before/after quality grade, evaluation metrics, and side-by-side row diff showing "
                "preserved numeric thresholds and verbatim_evidence_span."
            ),
        },
        {
            "item_id": "viz_2_raw_vs_adapt_rows",
            "title": "Adaption Visualize: Row Pattern Inspection (Drug Interaction / NEED_INFO)",
            "target_id": train_raw_id or "<train_raw_id>",
            "captured": False,
            "evidence_path": "artifacts/visualize_row_patterns.png",
            "instructions": (
                "In Visualize, inspect clustered failure/pattern views across renal, hepatic, CYP3A4/P-gp, "
                "and NEED_INFO slices; capture screenshot linking cluster summary to exact training rows."
            ),
        },
        {
            "item_id": "viz_3_autoscientist_iterations",
            "title": "Adaption AutoScientist: Iteration Win-Rate Progression & Export",
            "target_id": run_id or "<autoscientist_run_id>",
            "captured": False,
            "evidence_path": "artifacts/visualize_autoscientist_run.png",
            "instructions": (
                "Open AutoScientist -> select run -> capture iteration progression (best_win_rate, "
                "selected hyperparams, and downloadable .tgz confirmation)."
            ),
        },
    ]


def write_r4_pending_actions_md(
    path: Path,
    *,
    state: dict[str, Any],
    reload_report: dict[str, Any] | None = None,
) -> None:
    """Write single batched R4 credential & Visualize capture checklist."""
    local_status = "VERIFIED" if (reload_report and reload_report.get("local_dual_layout_status") == "verified") else "PENDING"
    train_count = state.get("dataset_preparation", {}).get("train_row_count", 1276)
    val_count = state.get("dataset_preparation", {}).get("val_row_count", 295)

    lines = [
        "# R4 Pending External Actions — LabelDose (Adaption Cloud & Release)",
        "",
        f"- **Generated (UTC)**: `{_utc_now()}`",
        f"- **Cloud Training Status**: `{state.get('cloud_training_status', 'pending_r4_adaption_api_key')}`",
        f"- **Local Dual-Layout Smoke Verification**: `{local_status}`",
        f"- **Prepared SFT Dataset**: `train_sft.jsonl` (`{train_count}` rows >= 1,000 AutoScientist min), `val_sft.jsonl` (`{val_count}` rows)",
        f"- **Pinned Base Model**: `{BASE_MODEL_ID}` (`revision={BASE_MODEL_REVISION}`)",
        "",
        "## 1. Credential Required (Batched R4 Gate)",
        "",
        "Add `ADAPTION_API_KEY` to `.env` (never committed) or export in your PowerShell session:",
        "```powershell",
        "$env:ADAPTION_API_KEY = \"<your_adaption_api_key>\"",
        "```",
        "",
        "## 2. Exact Execution Commands (Credit-Checked First)",
        "",
        "### Step A — Dry-Run Credit & Duration Estimate (`estimate=True`, 0 credits spent)",
        "```powershell",
        "& \".\\.venv\\Scripts\\python.exe\" -m labeldose.adaption_pipeline.run_adaption --estimate-only",
        "```",
        "Inspect `artifacts/adaption_state.json` -> `adapt_estimate` (`estimated_credits_consumed`, `estimated_minutes`) against the hackathon's `1,000 + 250` credit budget.",
        "",
        "### Step B — Full Cloud Adaption Pipeline (Upload Raw+Adapt, Integrity Gate, AutoScientist, Export & Clean-Env Reload)",
        "```powershell",
        "& \".\\.venv\\Scripts\\python.exe\" -m labeldose.adaption_pipeline.run_adaption",
        "```",
        "This executes:",
        f"1. `client.autoscientist.list_models()` (confirms `{BASE_MODEL_ID}`) & `list()` (idempotent retry guard).",
        "2. `client.datasets.upload_file(..., processing_mode=\"raw\", column_mapping={\"prompt\": \"prompt\", \"completion\": \"completion\"})` -> `train_raw_id`.",
        "3. `client.datasets.upload_file(..., processing_mode=\"adapt\")` -> `train_adapt_src_id`.",
        "4. `client.datasets.adapt(..., prompt_rephrase=False, hallucination_mitigation=False, estimate=True -> False)` + `wait_for_completion` + `get_evaluation` + `custom_evals.create`.",
        "5. **Post-Adapt Integrity Gate (`datasets.download`)**: verifies JSON validity, `decision` & `adjusted_dose` preservation, and exact `verbatim_evidence_span` substring match (`>= 98%` required; otherwise falls back cleanly to `train_raw_id`).",
        f"6. `client.autoscientist.recommend_hyperparams(...)` + `autoscientist.create(model=\"{BASE_MODEL_ID}\", training_method=\"instruction\", data_format=\"instruction\", hyperparams={{\"training_type\": \"lora\", \"batch_size\": \"max\", \"lora_r\": 16, \"lora_alpha\": 32}}, max_iterations=3, target_win_rate=0.75)`.",
        "7. Streams `.tgz` via `client.autoscientist.with_streaming_response.download(run.id)` -> `checkpoints/labeldose_lora/` and runs clean-env CUDA reload + 3-row smoke inference -> `artifacts/reload_verification.json`.",
        "8. Evaluates `val.jsonl` (`adapted_model` + `complete_application`) and runs `val_error_slice_audit` BEFORE unsealing `sealed_test.jsonl`.",
        "",
        "### Step C — Targeted Validation Audit & Final Sealed Test Lock",
        "```powershell",
        "& \".\\.venv\\Scripts\\python.exe\" -m labeldose.adaption_pipeline.val_error_slice_audit --predictions results/predictions/val_adapted_model.jsonl --condition adapted_model --output checkpoints/val_error_slice_audit_adapted.json",
        "# Only after val checkpoint is frozen (before 2026-12-16 18:00 IST cutoff):",
        "& \".\\.venv\\Scripts\\python.exe\" -m labeldose.eval.run_benchmark --splits val sealed_test --conditions simple_domain_method well_prompted_base adapted_model complete_application --adapter-dir checkpoints/labeldose_lora --unseal-test",
        "```",
        "",
        "## 3. Adaption `Visualize` Evidence Capture Checklist (Required for Judging)",
        "",
    ]
    for item in state.get("visualize_checklist", []):
        lines.append(f"- [ ] **{item['title']}** (`{item['target_id']}`)")
        lines.append(f"  - Save screenshot to: `{item['evidence_path']}`")
        lines.append(f"  - Action: {item['instructions']}")

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _create_deterministic_mock_lora(
    *,
    layout: str,
    out_dir: Path,
    seed: int = 20261214,
) -> Path:
    """Create a tiny deterministic PEFT LoRA adapter for CausalLM or ImageTextToText layout."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION)

    loader_cls = (
        AutoModelForImageTextToText
        if layout == "image_text_to_text"
        else AutoModelForCausalLM
    )
    base_model = loader_cls.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="cpu",
        use_kernels=False,
    )

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    # Set tiny deterministic non-zero weights on BOTH lora_A and lora_B so every tensor is non-zero
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_A" in name:
                param.copy_(torch.full_like(param, 1e-4))
            elif "lora_B" in name:
                param.copy_(torch.full_like(param, 1e-4))

    peft_model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Ensure trainer_state.json is also staged to mirror AutoScientist export layout check
    with open(out_dir / "trainer_state.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mock_smoke_adapter": True,
                "layout": layout,
                "base_model_id": BASE_MODEL_ID,
                "base_model_revision": BASE_MODEL_REVISION,
            },
            f,
            indent=2,
        )

    del peft_model
    del base_model
    return out_dir


def _run_integrity_gate_self_check(train_rows: list[dict[str, Any]], staging_dir: Path) -> dict[str, Any]:
    """Run deterministic self-check of post-adapt integrity gate on synthetic clean & corrupted rows."""
    subset = train_rows[:1000] if len(train_rows) >= 1000 else train_rows
    from labeldose.prompts import format_sft_example

    clean_sft = [format_sft_example(r) for r in subset]
    clean_path = staging_dir / "_integrity_check_clean.jsonl"
    save_jsonl(clean_path, clean_sft)
    clean_res = verify_adapted_dataset_integrity(clean_path, subset)

    # Corrupt 30 rows (>2%) across decision drift, dose drift, and non-verbatim span
    corrupt_sft = [dict(x) for x in clean_sft]
    for i in range(min(30, len(corrupt_sft))):
        obj = json.loads(corrupt_sft[i]["completion"])
        if i % 3 == 0:
            obj["decision"] = "MONITOR" if obj["decision"] != "MONITOR" else "STANDARD"
        elif i % 3 == 1:
            obj["verbatim_evidence_span"] = "Paraphrased span not present verbatim in FDA SPL text."
        else:
            obj["adjusted_dose"] = "999 mg every 4 hours"
        corrupt_sft[i]["completion"] = json.dumps(obj, ensure_ascii=False)
    corrupt_path = staging_dir / "_integrity_check_corrupt.jsonl"
    save_jsonl(corrupt_path, corrupt_sft)
    corrupt_res = verify_adapted_dataset_integrity(corrupt_path, subset)

    if not clean_res["gate_passed"]:
        raise RuntimeError(f"Integrity gate failed on clean SFT rows: {clean_res}")
    if corrupt_res["gate_passed"]:
        raise RuntimeError(f"Integrity gate unexpectedly passed on corrupted rows: {corrupt_res}")

    return {
        "clean_pass_rate": clean_res["integrity_pass_rate"],
        "clean_gate_passed": clean_res["gate_passed"],
        "corrupt_pass_rate": corrupt_res["integrity_pass_rate"],
        "corrupt_gate_passed": corrupt_res["gate_passed"],
        "corrupt_recommended_dataset": corrupt_res["recommended_dataset"],
    }


def _verify_sdk_contracts(payloads: dict[str, Any]) -> dict[str, Any]:
    """Verify Adaption 0.21.0 client methods and parameter shapes locally without network calls."""
    import adaption
    from adaption import Adaption

    client = Adaption(api_key="local-contract-check")
    required_callables = {
        "datasets.upload_file": getattr(client.datasets, "upload_file", None),
        "datasets.adapt": getattr(client.datasets, "adapt", None),
        "datasets.wait_for_completion": getattr(client.datasets, "wait_for_completion", None),
        "datasets.get_evaluation": getattr(client.datasets, "get_evaluation", None),
        "datasets.wait_for_evaluation": getattr(client.datasets, "wait_for_evaluation", None),
        "datasets.download": getattr(client.datasets, "download", None),
        "datasets.custom_evals.create": getattr(client.datasets.custom_evals, "create", None),
        "autoscientist.list_models": getattr(client.autoscientist, "list_models", None),
        "autoscientist.list": getattr(client.autoscientist, "list", None),
        "autoscientist.recommend_hyperparams": getattr(
            client.autoscientist, "recommend_hyperparams", None
        ),
        "autoscientist.create": getattr(client.autoscientist, "create", None),
        "autoscientist.wait_for_completion": getattr(
            client.autoscientist, "wait_for_completion", None
        ),
        "autoscientist.with_streaming_response.download": getattr(
            client.autoscientist.with_streaming_response, "download", None
        ),
    }
    missing = [k for k, fn in required_callables.items() if not callable(fn)]
    if missing:
        raise RuntimeError(f"Missing expected adaption SDK callables: {missing}")

    return {
        "adaption_version": getattr(adaption, "__version__", "unknown"),
        "verified_callables": sorted(required_callables.keys()),
        "payload_keys": sorted(payloads.keys()),
    }


def run_validate_local(
    *,
    train_path: Path = DEFAULT_TRAIN_SPLIT,
    val_path: Path = DEFAULT_VAL_SPLIT,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    state_path: Path = DEFAULT_STATE_JSON,
    reload_path: Path = DEFAULT_RELOAD_JSON,
    r4_md_path: Path = DEFAULT_R4_MD,
) -> dict[str, Any]:
    """Run full local M3 validation without ADAPTION_API_KEY."""
    print("[M3 --validate-local] Step 1/5: Preparing & validating train/val SFT JSONL...")
    prep = prepare_sft_upload_files(
        train_path=train_path,
        val_path=val_path,
        staging_dir=staging_dir,
    )
    train_rows = load_jsonl(train_path)
    payloads = build_adaption_payloads(train_sft_path=prep["train_sft_path"])
    sdk_check = _verify_sdk_contracts(payloads)

    print("[M3 --validate-local] Step 2/5: Testing post-adapt integrity gate logic...")
    integrity_self_check = _run_integrity_gate_self_check(train_rows, staging_dir)

    print("[M3 --validate-local] Step 3/5: Building deterministic dual-layout mock PEFT adapters...")
    causal_dir = _create_deterministic_mock_lora(
        layout="causal_lm",
        out_dir=CHECKPOINTS_DIR / "_local_smoke_causal",
    )
    vlm_dir = _create_deterministic_mock_lora(
        layout="image_text_to_text",
        out_dir=CHECKPOINTS_DIR / "_local_smoke_vlm",
    )

    print("[M3 --validate-local] Step 4/5: Running clean-env .venv CUDA reload + 3-row smoke inference (CausalLM & VLM)...")
    causal_reload = verify_adapter_reload_subprocess(
        causal_dir,
        val_path=val_path,
        num_smoke_rows=3,
        expected_layout="causal_lm",
    )
    vlm_reload = verify_adapter_reload_subprocess(
        vlm_dir,
        val_path=val_path,
        num_smoke_rows=3,
        expected_layout="image_text_to_text",
    )

    print("[M3 --validate-local] Step 5/5: Running validation error-slice audit on baseline val predictions...")
    val_rows = load_jsonl(val_path)
    base_val_preds_path = REPO_ROOT / "results" / "predictions" / "val_well_prompted_base.jsonl"
    audit_summary: dict[str, Any] | None = None
    if base_val_preds_path.is_file():
        base_preds = load_jsonl(base_val_preds_path)
        audit_report = audit_validation_predictions(
            val_rows,
            base_preds,
            condition_name="well_prompted_base",
        )
        audit_out = CHECKPOINTS_DIR / "val_error_slice_audit_base.json"
        _write_json(audit_out, audit_report)
        audit_summary = {
            "source_predictions": str(base_val_preds_path),
            "report_path": str(audit_out),
            "error_slice_summary": audit_report["error_slice_summary"],
            "top_confusion_pairs": audit_report["top_confusion_pairs"][:5],
        }

    reload_payload = {
        "generated_at": _utc_now(),
        "cloud_training_status": "pending_r4_adaption_api_key",
        "local_dual_layout_status": "verified",
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "cuda_runtime_invariants": {
            "use_kernels": False,
            "hf_hub_disable_xet": "1",
            "enable_thinking": False,
            "dtype": "torch.bfloat16",
        },
        "dual_layout_smoke_checks": {
            "causal_lm": causal_reload,
            "image_text_to_text": vlm_reload,
        },
        "production_checkpoint": None,
    }
    _write_json(reload_path, reload_payload)

    state_payload = {
        "generated_at": _utc_now(),
        "cloud_training_status": "pending_r4_adaption_api_key",
        "local_validation_status": "verified",
        "adaption_sdk_contract": sdk_check,
        "dataset_preparation": {
            "train_sft_path": prep["train_sft_path"],
            "val_sft_path": prep["val_sft_path"],
            "train_row_count": prep["train_validation"]["row_count"],
            "val_row_count": prep["val_validation"]["row_count"],
            "train_decision_counts": prep["train_validation"]["decision_counts"],
            "val_decision_counts": prep["val_validation"]["decision_counts"],
            "meets_autoscientist_min_rows": prep["train_validation"][
                "meets_autoscientist_min_rows"
            ],
        },
        "integrity_gate_self_check": integrity_self_check,
        "planned_sdk_payloads": payloads,
        "cloud_run": {
            "train_raw_id": None,
            "train_adapt_src_id": None,
            "adapted_dataset_id": None,
            "adapt_estimate": None,
            "adapt_evaluation": None,
            "custom_eval": None,
            "post_adapt_integrity_gate": None,
            "selected_dataset_id": None,
            "recommended_hyperparams": None,
            "autoscientist_run": None,
        },
        "val_error_slice_audit_baseline": audit_summary,
        "visualize_checklist": _build_visualize_checklist(),
    }
    _write_json(state_path, state_payload)
    write_r4_pending_actions_md(r4_md_path, state=state_payload, reload_report=reload_payload)

    print("[M3 --validate-local] Complete. Dual-layout reload verified; state & R4 checklist saved.")
    return {"state": state_payload, "reload": reload_payload}


def _poll_custom_eval(client: Any, dataset_id: str, custom_eval_id: str, timeout_s: float = 900.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_obj: Any = None
    while time.time() < deadline:
        last_obj = client.datasets.custom_evals.get(custom_eval_id, dataset_id=dataset_id)
        status = getattr(last_obj, "status", None)
        if status in {"succeeded", "failed", "skipped"}:
            break
        time.sleep(5.0)
    return last_obj.model_dump() if hasattr(last_obj, "model_dump") else {"raw": str(last_obj)}


def run_cloud_adaption(
    *,
    api_key: str,
    estimate_only: bool = False,
    reuse_run_id: str | None = None,
    reuse_train_raw_id: str | None = None,
    reuse_train_adapt_src_id: str | None = None,
    reuse_adapted_dataset_id: str | None = None,
    idempotency_prefix: str = "labeldose-v1",
    skip_custom_eval: bool = False,
    run_val_benchmark: bool = True,
    train_path: Path = DEFAULT_TRAIN_SPLIT,
    val_path: Path = DEFAULT_VAL_SPLIT,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    state_path: Path = DEFAULT_STATE_JSON,
    reload_path: Path = DEFAULT_RELOAD_JSON,
    r4_md_path: Path = DEFAULT_R4_MD,
) -> dict[str, Any]:
    """Execute Adaption cloud workflow (raw + adapt + estimate + integrity gate + AutoScientist + export)."""
    from adaption import Adaption

    prep = prepare_sft_upload_files(
        train_path=train_path,
        val_path=val_path,
        staging_dir=staging_dir,
    )
    train_rows = load_jsonl(train_path)
    payloads = build_adaption_payloads(
        train_sft_path=prep["train_sft_path"],
        idempotency_prefix=idempotency_prefix,
    )

    existing_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing_state = loaded
        except Exception:
            existing_state = {}
    existing_cloud = dict(existing_state.get("cloud_run") or {})

    client = Adaption(api_key=api_key)

    # 1. Preflight model availability & existing runs check
    models_resp = client.autoscientist.list_models()
    model_ids = [m.id for m in models_resp.models]
    if BASE_MODEL_ID not in model_ids:
        raise RuntimeError(
            f"Pinned base model {BASE_MODEL_ID!r} not in autoscientist.list_models(): {model_ids}"
        )

    existing_runs = list(client.autoscientist.list(limit=20))
    state: dict[str, Any] = {
        "generated_at": _utc_now(),
        "cloud_training_status": "running",
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "available_models": model_ids,
        "existing_runs_count": len(existing_runs),
        "dataset_preparation": {
            "train_sft_path": prep["train_sft_path"],
            "val_sft_path": prep["val_sft_path"],
            "train_row_count": prep["train_validation"]["row_count"],
            "val_row_count": prep["val_validation"]["row_count"],
        },
        "cloud_run": dict(existing_cloud) if reuse_run_id else {},
    }

    resolved_raw_id = reuse_train_raw_id or (existing_cloud.get("train_raw_id") if reuse_run_id else None)
    resolved_adapt_src_id = reuse_train_adapt_src_id or (
        existing_cloud.get("train_adapt_src_id") if reuse_run_id else None
    )
    resolved_adapted_id = reuse_adapted_dataset_id or (
        existing_cloud.get("adapted_dataset_id") if reuse_run_id else None
    )

    if reuse_run_id:
        print(f"[M3 Cloud] Reusing AutoScientist run {reuse_run_id}...")
        run = client.autoscientist.get(reuse_run_id)
        train_raw_id = resolved_raw_id
        train_adapt_src_id = resolved_adapt_src_id
        adapted_dataset_id = resolved_adapted_id
        selected_dataset_id = (
            existing_cloud.get("selected_dataset_id")
            or getattr(run, "dataset_id", None)
            or train_raw_id
        )
        state["cloud_run"]["train_raw_id"] = train_raw_id
        state["cloud_run"]["train_adapt_src_id"] = train_adapt_src_id
        state["cloud_run"]["adapted_dataset_id"] = adapted_dataset_id
        state["cloud_run"]["selected_dataset_id"] = selected_dataset_id
        state["cloud_run"]["autoscientist_run_id"] = run.id
    else:
        # 2. Upload raw dataset (for guaranteed numeric/verbatim integrity) + adapt source copy
        if resolved_raw_id:
            print(f"[M3 Cloud] Reusing existing raw dataset train_raw_id={resolved_raw_id}...")
            train_raw_id = resolved_raw_id
        else:
            print("[M3 Cloud] Uploading raw SFT dataset (processing_mode='raw')...")
            raw_up = client.datasets.upload_file(
                prep["train_sft_path"],
                name="labeldose-train-raw",
                processing_mode="raw",
                column_mapping={"prompt": "prompt", "completion": "completion"},
            )
            train_raw_id = raw_up.dataset_id
            raw_status = client.datasets.wait_for_completion(train_raw_id)
            if raw_status.status != "succeeded":
                raise RuntimeError(f"Raw dataset {train_raw_id} failed: {raw_status}")

        state["cloud_run"]["train_raw_id"] = train_raw_id

        if resolved_adapted_id:
            train_adapt_src_id = resolved_adapt_src_id
            adapted_dataset_id = resolved_adapted_id
            state["cloud_run"]["train_adapt_src_id"] = train_adapt_src_id
            state["cloud_run"]["adapted_dataset_id"] = adapted_dataset_id
        else:
            if resolved_adapt_src_id:
                print(
                    f"[M3 Cloud] Reusing existing adapt source dataset train_adapt_src_id={resolved_adapt_src_id}..."
                )
                train_adapt_src_id = resolved_adapt_src_id
            else:
                print("[M3 Cloud] Uploading Adaptive Data source dataset (processing_mode='adapt')...")
                adapt_up = client.datasets.upload_file(
                    prep["train_sft_path"],
                    name="labeldose-train-adapt-src",
                    processing_mode="adapt",
                )
                train_adapt_src_id = adapt_up.dataset_id

            # 3. Mandatory estimate=True preview before spending credits
            print("[M3 Cloud] Running datasets.adapt(..., estimate=True) credit preview...")
            est_resp = client.datasets.adapt(
                train_adapt_src_id,
                **payloads["adapt_estimate"],
            )
            est_dict = est_resp.model_dump() if hasattr(est_resp, "model_dump") else dict(est_resp)
            state["cloud_run"]["train_adapt_src_id"] = train_adapt_src_id
            state["cloud_run"]["adapt_estimate"] = est_dict
            state["visualize_checklist"] = _build_visualize_checklist(
                train_raw_id=train_raw_id,
                adapted_dataset_id=train_adapt_src_id,
            )

            if estimate_only:
                state["cloud_training_status"] = "estimate_completed"
                _write_json(state_path, state)
                write_r4_pending_actions_md(r4_md_path, state=state)
                print(
                    f"[M3 Estimate] estimated_credits={est_dict.get('estimated_credits_consumed')}, "
                    f"estimated_minutes={est_dict.get('estimated_minutes')}"
                )
                return {"state": state}

            # 4. Execute datasets.adapt + wait_for_completion + get_evaluation
            print("[M3 Cloud] Running datasets.adapt(..., estimate=False)...")
            adapt_resp = client.datasets.adapt(
                train_adapt_src_id,
                **payloads["adapt_run"],
            )
            adapted_dataset_id = adapt_resp.dataset_id or train_adapt_src_id
            adapt_status = client.datasets.wait_for_completion(adapted_dataset_id)
            if adapt_status.status != "succeeded":
                raise RuntimeError(f"datasets.adapt failed for {adapted_dataset_id}: {adapt_status}")

            eval_resp = client.datasets.wait_for_evaluation(adapted_dataset_id)
            eval_dict = eval_resp.model_dump() if hasattr(eval_resp, "model_dump") else str(eval_resp)
            state["cloud_run"]["adapted_dataset_id"] = adapted_dataset_id
            state["cloud_run"]["adapt_evaluation"] = eval_dict

            if not skip_custom_eval:
                print("[M3 Cloud] Creating custom-rubric evaluation on adapted dataset...")
                try:
                    ce = client.datasets.custom_evals.create(
                        adapted_dataset_id,
                        judge_prompt=VAL_CUSTOM_EVAL_RUBRIC,
                        name="labeldose-clinical-grounding-rubric",
                    )
                    ce_id = getattr(ce, "id", None) or getattr(ce, "eval_id", None) or getattr(ce, "custom_eval_id", None)
                    if ce_id:
                        state["cloud_run"]["custom_eval"] = _poll_custom_eval(client, adapted_dataset_id, ce_id)
                    else:
                        state["cloud_run"]["custom_eval"] = ce.model_dump() if hasattr(ce, "model_dump") else str(ce)
                except Exception as exc:
                    print(f"[M3 Cloud] Warning: custom_eval skipped due to error: {exc}")
                    state["cloud_run"]["custom_eval"] = {"error": str(exc)}

        # 5. Mandatory post-adapt download integrity gate
        print("[M3 Cloud] Downloading adapted dataset for mandatory integrity gate...")
        adapted_dl_path = staging_dir / "adapted_train_download.jsonl"
        with client.datasets.with_streaming_response.download(
            adapted_dataset_id, file_format="jsonl"
        ) as dl_resp:
            dl_resp.stream_to_file(adapted_dl_path)

        filtered_adapted_path = staging_dir / "filtered_adapted_sft.jsonl"
        gate = verify_adapted_dataset_integrity(
            adapted_dl_path,
            train_rows,
            filtered_output_path=filtered_adapted_path,
        )
        state["cloud_run"]["post_adapt_integrity_gate"] = gate

        if gate["gate_passed"]:
            if gate["integrity_pass_rate"] >= 0.9999:
                selected_dataset_id = adapted_dataset_id
            else:
                # Upload filtered clean subset as raw so zero corrupted rows enter SFT
                filt_up = client.datasets.upload_file(
                    filtered_adapted_path,
                    name="labeldose-train-adapted-filtered",
                    processing_mode="raw",
                    column_mapping={"prompt": "prompt", "completion": "completion"},
                )
                filt_status = client.datasets.wait_for_completion(filt_up.dataset_id)
                selected_dataset_id = (
                    filt_up.dataset_id if filt_status.status == "succeeded" else train_raw_id
                )
        else:
            print(
                f"[M3 Cloud] Integrity gate below threshold ({gate['integrity_pass_rate']:.2%} < 98%). "
                f"Falling back to train_raw_id={train_raw_id} while preserving adapt/eval evidence."
            )
            selected_dataset_id = train_raw_id

        state["cloud_run"]["selected_dataset_id"] = selected_dataset_id

        # 6. AutoScientist hyperparam recommendation + create (or resume)
        rec = client.autoscientist.recommend_hyperparams(
            dataset_id=selected_dataset_id,
            model=BASE_MODEL_ID,
        )
        state["cloud_run"]["recommended_hyperparams"] = (
            rec.model_dump() if hasattr(rec, "model_dump") else str(rec)
        )

        matching_active = next(
            (
                r
                for r in existing_runs
                if r.dataset_id == selected_dataset_id
                and r.model == BASE_MODEL_ID
                and r.status in {"pending", "running"}
            ),
            None,
        )
        if matching_active is not None:
            run = matching_active
        else:
            as_params = dict(payloads["autoscientist_create"])
            as_params.pop("column_mapping", None)
            run = client.autoscientist.create(
                dataset_id=selected_dataset_id,
                **as_params,
            )
        state["cloud_run"]["autoscientist_run_id"] = run.id

    print(f"[M3 Cloud] Waiting for AutoScientist run {run.id}...")
    final_run = client.autoscientist.wait_for_completion(run.id)
    run_dict = final_run.model_dump() if hasattr(final_run, "model_dump") else str(final_run)
    state["cloud_run"]["autoscientist_run_id"] = final_run.id
    state["cloud_run"]["autoscientist_run"] = run_dict
    state["visualize_checklist"] = _build_visualize_checklist(
        train_raw_id=train_raw_id,
        adapted_dataset_id=adapted_dataset_id,
        run_id=final_run.id,
    )

    if final_run.status != "succeeded" or not final_run.download_available:
        state["cloud_training_status"] = f"failed:{final_run.status}"
        _write_json(state_path, state)
        raise RuntimeError(f"AutoScientist run {final_run.id} did not succeed: {final_run.error}")

    # 7. Export .tgz + clean-env CUDA reload verification
    print(f"[M3 Cloud] Downloading & verifying checkpoint from run {final_run.id}...")
    tgz = download_autoscientist_archive(client, final_run.id, tgz_path=DEFAULT_TGZ_PATH)
    extract_info = extract_autoscientist_archive(tgz, extract_dir=DEFAULT_ADAPTER_DIR)
    prod_reload = verify_adapter_reload_subprocess(
        DEFAULT_ADAPTER_DIR,
        val_path=val_path,
        num_smoke_rows=3,
    )

    reload_payload = {
        "generated_at": _utc_now(),
        "cloud_training_status": "succeeded",
        "local_dual_layout_status": "verified",
        "autoscientist_run_id": final_run.id,
        "best_win_rate": final_run.best_win_rate,
        "extract_info": extract_info,
        "production_checkpoint": prod_reload,
    }
    _write_json(reload_path, reload_payload)

    # 8. Validation evaluation + error-slice audit BEFORE unsealing sealed_test
    if run_val_benchmark:
        from labeldose.eval.run_benchmark import run_benchmark

        print("[M3 Cloud] Running validation benchmark (adapted_model & complete_application)...")
        run_benchmark(
            splits=("val",),
            conditions=(
                "simple_domain_method",
                "well_prompted_base",
                "adapted_model",
                "complete_application",
            ),
            adapter_dir=DEFAULT_ADAPTER_DIR,
            unseal_test=False,
        )
        adapted_val_preds = load_jsonl(
            REPO_ROOT / "results" / "predictions" / "val_adapted_model.jsonl"
        )
        val_rows = load_jsonl(val_path)
        audit_report = audit_validation_predictions(
            val_rows,
            adapted_val_preds,
            condition_name="adapted_model",
        )
        audit_out = CHECKPOINTS_DIR / "val_error_slice_audit_adapted.json"
        _write_json(audit_out, audit_report)
        state["val_error_slice_audit_adapted"] = {
            "report_path": str(audit_out),
            "error_slice_summary": audit_report["error_slice_summary"],
            "targeted_remediations": audit_report["targeted_remediations"],
        }

    state["cloud_training_status"] = "succeeded"
    _write_json(state_path, state)
    write_r4_pending_actions_md(r4_md_path, state=state, reload_report=reload_payload)
    print(f"[M3 Cloud] Completed cleanly. Best win rate: {final_run.best_win_rate}")
    return {"state": state, "reload": reload_payload}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="LabelDose Adaption SDK & Local Validation Pipeline.")
    parser.add_argument(
        "--validate-local",
        action="store_true",
        help="Validate upload JSONL, SDK contracts, and dual-layout CUDA LoRA reload without ADAPTION_API_KEY.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Run upload + datasets.adapt(estimate=True) credit/duration preview without launching training.",
    )
    parser.add_argument(
        "--reuse-run-id",
        type=str,
        default=None,
        help="Resume polling/exporting an existing AutoScientist run ID.",
    )
    parser.add_argument(
        "--train-raw-id",
        type=str,
        default=None,
        help="Optional already-uploaded raw dataset ID to record/reuse.",
    )
    parser.add_argument(
        "--train-adapt-src-id",
        type=str,
        default=None,
        help="Optional already-uploaded adapt source dataset ID to record/reuse.",
    )
    parser.add_argument(
        "--adapted-dataset-id",
        type=str,
        default=None,
        help="Optional already-completed adapted dataset ID to record/reuse.",
    )
    parser.add_argument(
        "--idempotency-prefix",
        type=str,
        default="labeldose-v1",
        help="Prefix for Adaption idempotency keys.",
    )
    parser.add_argument(
        "--skip-custom-eval",
        action="store_true",
        help="Skip optional datasets.custom_evals rubric run.",
    )
    parser.add_argument(
        "--skip-val-benchmark",
        action="store_true",
        help="Skip automatic val benchmark after cloud checkpoint export.",
    )
    parser.add_argument(
        "--require-api-key",
        action="store_true",
        help="Exit with non-zero status if ADAPTION_API_KEY is missing in cloud mode.",
    )
    args = parser.parse_args()

    if args.validate_local:
        run_validate_local()
        return

    api_key = os.environ.get("ADAPTION_API_KEY", "").strip()
    if not api_key:
        print(
            "[M3 R4 Gate] ADAPTION_API_KEY is not set. Running local validation and writing "
            "artifacts/R4_PENDING_ACTIONS.md instead of calling Adaption Cloud."
        )
        run_validate_local()
        if args.require_api_key:
            raise SystemExit(2)
        return

    run_cloud_adaption(
        api_key=api_key,
        estimate_only=args.estimate_only,
        reuse_run_id=args.reuse_run_id,
        reuse_train_raw_id=args.train_raw_id,
        reuse_train_adapt_src_id=args.train_adapt_src_id,
        reuse_adapted_dataset_id=args.adapted_dataset_id,
        idempotency_prefix=args.idempotency_prefix,
        skip_custom_eval=args.skip_custom_eval,
        run_val_benchmark=not args.skip_val_benchmark,
    )


if __name__ == "__main__":
    main()
