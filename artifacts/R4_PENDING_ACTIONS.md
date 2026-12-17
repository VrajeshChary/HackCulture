# R4 Pending External Actions — LabelDose (Adaption Cloud & Release)

- **Generated (UTC)**: `2026-12-17T13:51:48Z`
- **Cloud Training Status**: `estimate_completed`
- **Local Dual-Layout Smoke Verification**: `PENDING`
- **Prepared SFT Dataset**: `train_sft.jsonl` (`1459` rows >= 1,000 AutoScientist min), `val_sft.jsonl` (`342` rows)
- **Pinned Base Model**: `Qwen/Qwen3.5-2B` (`revision=15852e8c16360a2fea060d615a32b45270f8a8fc`)

## 1. Credential Required (Batched R4 Gate)

Add `ADAPTION_API_KEY` to `.env` (never committed) or export in your PowerShell session:
```powershell
$env:ADAPTION_API_KEY = "<your_adaption_api_key>"
```

## 2. Exact Execution Commands (Credit-Checked First)

### Step A — Dry-Run Credit & Duration Estimate (`estimate=True`, 0 credits spent)
```powershell
& ".\.venv\Scripts\python.exe" -m labeldose.adaption_pipeline.run_adaption --estimate-only
```
Inspect `artifacts/adaption_state.json` -> `adapt_estimate` (`estimated_credits_consumed`, `estimated_minutes`) against the hackathon's `1,000 + 250` credit budget.

### Step B — Full Cloud Adaption Pipeline (Upload Raw+Adapt, Integrity Gate, AutoScientist, Export & Clean-Env Reload)
```powershell
& ".\.venv\Scripts\python.exe" -m labeldose.adaption_pipeline.run_adaption
```
This executes:
1. `client.autoscientist.list_models()` (confirms `Qwen/Qwen3.5-2B`) & `list()` (idempotent retry guard).
2. `client.datasets.upload_file(..., processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"})` -> `train_raw_id`.
3. `client.datasets.upload_file(..., processing_mode="adapt")` -> `train_adapt_src_id`.
4. `client.datasets.adapt(..., prompt_rephrase=False, hallucination_mitigation=False, estimate=True -> False)` + `wait_for_completion` + `get_evaluation` + `custom_evals.create`.
5. **Post-Adapt Integrity Gate (`datasets.download`)**: verifies JSON validity, `decision` & `adjusted_dose` preservation, and exact `verbatim_evidence_span` substring match (`>= 98%` required; otherwise falls back cleanly to `train_raw_id`).
6. `client.autoscientist.recommend_hyperparams(...)` + `autoscientist.create(model="Qwen/Qwen3.5-2B", training_method="instruction", data_format="instruction", hyperparams={"training_type": "lora", "batch_size": "max", "lora_r": 16, "lora_alpha": 32}, max_iterations=3, target_win_rate=0.75)`.
7. Streams `.tgz` via `client.autoscientist.with_streaming_response.download(run.id)` -> `checkpoints/labeldose_lora/` and runs clean-env CUDA reload + 3-row smoke inference -> `artifacts/reload_verification.json`.
8. Evaluates `val.jsonl` (`adapted_model` + `complete_application`) and runs `val_error_slice_audit` BEFORE unsealing `sealed_test.jsonl`.

### Step C — Targeted Validation Audit & Final Sealed Test Lock
```powershell
& ".\.venv\Scripts\python.exe" -m labeldose.adaption_pipeline.val_error_slice_audit --predictions results/predictions/val_adapted_model.jsonl --condition adapted_model --output checkpoints/val_error_slice_audit_adapted.json
# Only after val checkpoint is frozen (before 2026-12-16 18:00 IST cutoff):
& ".\.venv\Scripts\python.exe" -m labeldose.eval.run_benchmark --splits val sealed_test --conditions simple_domain_method well_prompted_base adapted_model complete_application --adapter-dir checkpoints/labeldose_lora --unseal-test
```

## 3. Adaption `Visualize` Evidence Capture Checklist (Required for Judging)

- [ ] **Adaption Visualize: Adapted Dataset Quality & Row Comparison** (`d7e3afe0-8ace-49cd-8dc4-16708d4216d6`)
  - Save screenshot to: `artifacts/visualize_adapted_dataset.png`
  - Action: Open Adaption web app -> Datasets -> select adapted dataset -> open Visualize tab. Capture before/after quality grade, evaluation metrics, and side-by-side row diff showing preserved numeric thresholds and verbatim_evidence_span.
- [ ] **Adaption Visualize: Row Pattern Inspection (Drug Interaction / NEED_INFO)** (`ab4c1573-4a79-4e42-a109-5ffb9b26855c`)
  - Save screenshot to: `artifacts/visualize_row_patterns.png`
  - Action: In Visualize, inspect clustered failure/pattern views across renal, hepatic, CYP3A4/P-gp, and NEED_INFO slices; capture screenshot linking cluster summary to exact training rows.
- [ ] **Adaption AutoScientist: Iteration Win-Rate Progression & Export** (`<autoscientist_run_id>`)
  - Save screenshot to: `artifacts/visualize_autoscientist_run.png`
  - Action: Open AutoScientist -> select run -> capture iteration progression (best_win_rate, selected hyperparams, and downloadable .tgz confirmation).
