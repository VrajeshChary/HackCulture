---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
base_model_revision: 2fc06364715b967f1860aea9cf38778875588b17
library_name: peft
tags:
  - medical
  - clinical-nlp
  - fda-labels
  - adaption
  - autoscientist
  - qwen3.5
language:
  - en
---

# LabelDose — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver

**LabelDose** adapts [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (pinned commit `2fc06364715b967f1860aea9cf38778875588b17`, `Apache-2.0`, ungated) via **Adaption** (`Adaptive Data` + `AutoScientist`) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions into strict verifiable JSON.

> **Research-Only Clinical Decision-Support (CDS) Notice**: LabelDose is an ambulatory pharmacist / CDS label-auditing research tool requiring verbatim SPL evidence spans (`verbatim_evidence_span`) and calibrated `NEED_INFO` abstention. It is **not** an autonomous prescribing system.

## Model & Release Provenance

- **Base Model**: `Qwen/Qwen3.5-0.8B` (`revision=2fc06364715b967f1860aea9cf38778875588b17`, `bfloat16`)
- **Adapter Status**: `pending_adaption_run` (pre-Adaption baseline evaluation locked; Adaption AutoScientist run awaiting `ADAPTION_API_KEY`)
- **License**: `Apache-2.0` (model/adapter weights & code); `CC0-1.0` (openFDA Drug Label API splits)
- **Inference Settings**: `use_kernels=False`, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`, `HF_HUB_DISABLE_XET=1`
- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: total=47, passed=47, failed=0, domain_cases=36, domain_families=8, paired_pairs=28.

## Dataset Provenance & Leakage Controls

- **Primary Source**: `openFDA Drug Label API` (`CC0-1.0`)
- **Total Real openFDA SPL Excerpts**: `2017` rows across `211` unique `generic_root`s
- **Leakage Controls**: `38` excluded discovery-probe IDs and `8` excluded probe roots; `0` cross-split generic-root overlaps; `0` exact hash overlaps; `zero_leakage_verified=True`
- **Manual Audit (`data/manifests/audit_report.json`)**: `69/69` verified, `label_noise_rate=0.00%`, `unresolved_disputes_showcase_or_sealed=0`

| Split | File | Rows | Unique Generic Roots | Unique Pair IDs | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `train` | `data/splits/train.jsonl` | 1459 | 138 | 223 | `c3f1d1390b9de1fb075aa77241dcc0378fccc5c3c972c5d877368c7da6913184` |
| `val` | `data/splits/val.jsonl` | 342 | 30 | 60 | `b5197d1d44bff9674e5b4317c6c5da6ae3e05612baa3ba21d8624ec2b4843ba4` |
| `showcase` | `data/splits/showcase.jsonl` | 17 | 8 | 5 | `02d1677f50c75bc958e7cc0ea6fa6769a7649affd0597ca7ca2c9db87a3452f9` |
| `sealed_test` | `data/splits/sealed_test.jsonl` | 199 | 35 | 23 | `90ed6420a19262f3b7270093b8788e79afa06e1ee0196012177d0e9014c99b95` |

## Evaluation Results (`results/benchmark_results.json`, `2026-12-15T12:02:45Z`)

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

### Sealed Test Status (`sealed_test`)

`frozen_pending_adapted_checkpoint` (`sealed_test` holds 199 rows / 35 unique roots, frozen pending locked Adaption LoRA checkpoint).

## Quickstart Inference

Use the canonical repository script `release/huggingface/inference_example.py`:

```powershell
python release/huggingface/inference_example.py --adapter-dir checkpoints/labeldose_lora
```

Or run the standalone pure-`transformers` + `peft` snippet (`--pure-peft`) after installing `transformers>=4.57.0`, `peft>=0.14.0`, `torch`, and `safetensors`, ensuring `enable_thinking=False` and `use_kernels=False` on Windows.

## Known Limitations

- Zero-shot `well_prompted_base` fails `NEED_INFO` calibration (`F1 = 0.0377`) and counterfactual edits (`19.51%` flip pair accuracy), while regex `simple_domain_method` exhibits `12.80%` critical false reassurance and `14.63%` flip pair accuracy on `val` (`n=342`).
- Inputs exceeding `8,000` SPL excerpt characters or requiring full-document multi-table cross-references outside the provided excerpt must trigger `NEED_INFO` or manual pharmacist verification.
