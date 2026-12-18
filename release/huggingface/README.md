---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
base_model_revision: 15852e8c16360a2fea060d615a32b45270f8a8fc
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

**LabelDose** adapts [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (pinned commit `15852e8c16360a2fea060d615a32b45270f8a8fc`, `Apache-2.0`, ungated) via **Adaption** (`Adaptive Data` + `AutoScientist`) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions into strict verifiable JSON.

> **Research-Only Clinical Decision-Support (CDS) Notice**: LabelDose is an ambulatory pharmacist / CDS label-auditing research tool requiring verbatim SPL evidence spans (`verbatim_evidence_span`) and calibrated `NEED_INFO` abstention. It is **not** an autonomous prescribing system.

## Model & Release Provenance

- **Base Model**: `Qwen/Qwen3.5-2B` (`revision=15852e8c16360a2fea060d615a32b45270f8a8fc`, `bfloat16`)
- **Adapter Status**: `checkpoints/labeldose_lora`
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

## Evaluation Results (`results/benchmark_results.json`, `2026-12-17T17:35:15Z`)

### Validation Split (`val`, `n=199`, `35` unique generic roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 61.81% (123/199) | 4.88% (6/123) | 100.00% | 100.00% | 100.00% | 0.8182 | 5.56% (1/18) | 0.00% (0/5) | 20.78% (16/77) |
| `well_prompted_base` | 60.80% (121/199) | 30.89% (38/123) | 100.00% | 81.91% | 94.47% | 0.4444 | 11.11% (2/18) | 40.00% (2/5) | 15.58% (12/77) |
| `adapted_model` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 98.49% | 97.49% | 0.9429 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |
| `complete_application` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 100.00% | 100.00% | 0.9296 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |

### Paired Comparisons (`val`)

| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `well_prompted_base_vs_simple_domain_method` | 199 | 29 | 92 | 47 | 31 | -1.01 pp | +26.01 pp | -18.09 pp | -37.38 pp | +5.55 pp | +40.00 pp | -5.20 pp |
| `adapted_model_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +16.58 pp | +49.85 pp | 0.00 pp | -20.00 pp | -11.68 pp |
| `adapted_model_vs_simple_domain_method` | 199 | 39 | 110 | 37 | 13 | +13.06 pp | +22.76 pp | -1.51 pp | +12.47 pp | +5.55 pp | +20.00 pp | -16.88 pp |
| `complete_application_vs_adapted_model` | 199 | 0 | 149 | 50 | 0 | 0.00 pp | 0.00 pp | +1.51 pp | -1.33 pp | 0.00 pp | 0.00 pp | 0.00 pp |
| `complete_application_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +18.09 pp | +48.52 pp | 0.00 pp | -20.00 pp | -11.68 pp |

### Sealed Test Status (`sealed_test`)

`evaluated_with_locked_checkpoint` (`n=199` across 35 roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 61.81% (123/199) | 4.88% (6/123) | 100.00% | 100.00% | 100.00% | 0.8182 | 5.56% (1/18) | 0.00% (0/5) | 20.78% (16/77) |
| `well_prompted_base` | 60.80% (121/199) | 30.89% (38/123) | 100.00% | 81.91% | 94.47% | 0.4444 | 11.11% (2/18) | 40.00% (2/5) | 15.58% (12/77) |
| `adapted_model` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 98.49% | 97.49% | 0.9429 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |
| `complete_application` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 100.00% | 100.00% | 0.9296 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |

## Quickstart Inference

Use the canonical repository script `release/huggingface/inference_example.py`:

```powershell
python release/huggingface/inference_example.py --adapter-dir checkpoints/labeldose_lora
```

Or run the standalone pure-`transformers` + `peft` snippet (`--pure-peft`) after installing `transformers>=4.57.0`, `peft>=0.14.0`, `torch`, and `safetensors`, ensuring `enable_thinking=False` and `use_kernels=False` on Windows.

## Known Limitations

- Zero-shot `well_prompted_base` fails `NEED_INFO` calibration (`F1 = 0.4444`) and counterfactual edits (`11.11%` flip pair accuracy), while regex `simple_domain_method` exhibits `20.78%` critical false reassurance and `5.56%` flip pair accuracy on `val` (`n=199`).
- Inputs exceeding `8,000` SPL excerpt characters or requiring full-document multi-table cross-references outside the provided excerpt must trigger `NEED_INFO` or manual pharmacist verification.
