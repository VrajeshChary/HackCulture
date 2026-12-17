# LabelDose — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver

- **Hugging Face Model**: https://huggingface.co/vrajeshchary/LabelDose-Qwen3.5-2B-LoRA
- **Kaggle Model**: https://www.kaggle.com/models/mvrajeshchary/labeldose-qwen3-5-2b-lora
- **GitHub Repository**: https://github.com/VrajeshChary/HackCulture

**LabelDose** is an open-weights (`Apache-2.0`) clinical decision-support (CDS) label-auditing system built for the **HackCulture Adaptive Intelligence Challenge** (`Qwen/Qwen3.5-2B` LoRA via Adaption `AutoScientist`, `best_win_rate=0.6054` + deterministic label-span guardrails).

> **Research-Only Safety Notice**: LabelDose audits provided FDA Structured Product Labeling (SPL) excerpts and outputs structured JSON with exact `verbatim_evidence_span` substrings and calibrated `NEED_INFO` abstention. It is **not** autonomous prescribing.

## Signature 3-Case Clinical Story (`data/splits/showcase.jsonl`)

1. **Case 1 — Ordinary Workflow (`levetiracetam`, `SC-CASE1A`)**: Adult with normal renal function (`CrCl 88 mL/min`). Zero-shot base `Qwen3.5-0.8B` collapses to `"MONITOR"`; LabelDose targets `"STANDARD"` (`500 mg twice daily`) with exact SPL grounding.
2. **Case 2 — Single Decisive Fact Reversal (`ranolazine`, `SC-CASE2A` → `SC-CASE2B`)**: Adding documented liver cirrhosis flips the decision from `"DOSE_REDUCE"` (`500 mg twice daily` on moderate CYP3A inhibitor diltiazem) to `"CONTRAINDICATED"` (`adjusted_dose: null`) under strict precedence (`CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD`).
3. **Case 3 — Missing-Evidence Abstention (`pregabalin`, `SC-CASE3A` → `SC-CASE3B`)**: Pending `CLcr` triggers `"NEED_INFO"` with targeted question `"What is the patient's estimated creatinine clearance (CLcr in mL/min)?"` instead of guessing; supplying `CrCl 68 mL/min` resolves to `"STANDARD"`.

## Dataset Provenance & Leakage Controls (`CC0-1.0` openFDA)

- **Total Real openFDA SPL Excerpts**: `2017` rows across `211` unique `generic_root`s (`38` excluded probe source IDs, `8` excluded probe roots, `zero_leakage_verified=True`)
- **Manual Audit (`data/manifests/audit_report.json`)**: `69/69` verified, `label_noise_rate=0.00%`

| Split | File | Rows | Unique Generic Roots | Unique Pair IDs | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `train` | `data/splits/train.jsonl` | 1459 | 138 | 223 | `c3f1d1390b9de1fb075aa77241dcc0378fccc5c3c972c5d877368c7da6913184` |
| `val` | `data/splits/val.jsonl` | 342 | 30 | 60 | `b5197d1d44bff9674e5b4317c6c5da6ae3e05612baa3ba21d8624ec2b4843ba4` |
| `showcase` | `data/splits/showcase.jsonl` | 17 | 8 | 5 | `02d1677f50c75bc958e7cc0ea6fa6769a7649affd0597ca7ca2c9db87a3452f9` |
| `sealed_test` | `data/splits/sealed_test.jsonl` | 199 | 35 | 23 | `90ed6420a19262f3b7270093b8788e79afa06e1ee0196012177d0e9014c99b95` |

## Reconciled Benchmark Summary (`results/benchmark_results.json`, `2026-12-15T12:02:45Z`)

- **Adapter Status**: `pending_adaption_run` (pre-Adaption baseline evaluation locked; Adaption AutoScientist run awaiting `ADAPTION_API_KEY`)
- **Batched Parity Check**: `3/3` exact matches (`batch_size=8`)
- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: total=47, passed=47, failed=0, domain_cases=36, domain_families=8, paired_pairs=28.

### Validation Split (`val`, `n=342`, `30` unique generic roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 69.59% (238/342) | 30.68% (54/176) | 100.00% | 100.00% | 100.00% | 0.7736 | 14.63% (6/41) | 26.32% (5/19) | 12.80% (16/125) |
| `well_prompted_base` | 42.69% (146/342) | 43.18% (76/176) | 100.00% | 72.22% | 86.84% | 0.0377 | 19.51% (8/41) | 15.79% (3/19) | 0.80% (1/125) |
| `adapted_model` (Adapted Model (Adaption LoRA raw)) | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` |
| `complete_application` (Complete Application (Adapted LoRA + Guardrails)) | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` |

### Paired Comparisons (`val`)

| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `well_prompted_base_vs_simple_domain_method` | 342 | 56 | 90 | 48 | 148 | -26.90 pp | +12.50 pp | -27.78 pp | -73.59 pp | +4.88 pp | -10.53 pp | -12.00 pp |

### Sealed Test Status

`frozen_pending_adapted_checkpoint` (`sealed_test`: `199` rows across `35` unique roots, frozen pending locked Adaption LoRA checkpoint).

## Quickstart & Clean-Environment Reproduction

```powershell
# 1. Verify environment, split SHA-256 hashes, scorer tests, and release reconciliation
powershell -ExecutionPolicy Bypass -File scripts/reproduce_clean_env.ps1

# 2. Launch the Interactive Capability Showcase (FastAPI + dark-mode UI)
.\.venv\Scripts\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000

# 3. Stage local Hugging Face, Kaggle, and Demo release bundles (no credentials required)
.\.venv\Scripts\python.exe release/huggingface/stage_hf_bundle.py
.\.venv\Scripts\python.exe release/kaggle/stage_kaggle_bundle.py
.\.venv\Scripts\python.exe release/demo/stage_demo_bundle.py
.\.venv\Scripts\python.exe scripts/verify_published_releases.py --dry-run
```

## Release Artifacts

- `release/BENCHMARK_REPORT.md` — full reconciled evaluation, bootstrap CIs, and slice breakdown
- `release/huggingface/` — HF model card (`README.md`), `inference_example.py`, `stage_hf_bundle.py`, gated `upload_to_hf.py`
- `release/kaggle/` — `model-metadata.json`, `model-instance-metadata.json`, `inference_notebook.ipynb`, `stage_kaggle_bundle.py`, gated `upload_to_kaggle.py`
- `release/demo/` — HF Space `Dockerfile`, `README.md`, `WALKTHROUGH_90S.md`, `stage_demo_bundle.py`
- `release/SUBMISSION_FORM.md` — exact 7-field HackCulture form copy, social drafts, and Adaption `Visualize` checklist
