# LabelDose — Kaggle Models & CC0 Dataset Release

**LabelDose** adapts `Qwen/Qwen3.5-2B` (`revision: 15852e8c16360a2fea060d615a32b45270f8a8fc`, `Apache-2.0`) on leakage-controlled `CC0-1.0` openFDA Drug Label SPL dosing rules using Adaption (`Adaptive Data` + `AutoScientist`) and deterministic guardrail verification.

## Package Contents

- `model-metadata.json` & `model-instance-metadata.json` (`framework: Transformers`, `licenseName: Apache 2.0`)
- `inference_notebook.ipynb` — verified executable notebook (depends on `kaggle`, `six`, `transformers`, `peft`, `torch`, `labeldose`)
- `data/splits/*.jsonl` + `data/manifests/split_manifest.json` + `data/manifests/audit_report.json` (`CC0-1.0` openFDA splits)
- `results/benchmark_results.json` — single source of truth for all reported metrics

## Provenance & Audit Summary

- **Adapter Status**: `checkpoints/labeldose_lora`
- **Total Real openFDA SPL Rows**: `2017` across `211` unique `generic_root`s
- **Leakage Controls**: `38` excluded probe IDs, `8` excluded probe roots, `zero_leakage_verified=True`
- **Manual Audit**: `69/69` verified, `label_noise_rate=0.00%`
- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: total=47, passed=47, failed=0, domain_cases=36, domain_families=8, paired_pairs=28.

| Split | File | Rows | Unique Generic Roots | Unique Pair IDs | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `train` | `data/splits/train.jsonl` | 1459 | 138 | 223 | `c3f1d1390b9de1fb075aa77241dcc0378fccc5c3c972c5d877368c7da6913184` |
| `val` | `data/splits/val.jsonl` | 342 | 30 | 60 | `b5197d1d44bff9674e5b4317c6c5da6ae3e05612baa3ba21d8624ec2b4843ba4` |
| `showcase` | `data/splits/showcase.jsonl` | 17 | 8 | 5 | `02d1677f50c75bc958e7cc0ea6fa6769a7649affd0597ca7ca2c9db87a3452f9` |
| `sealed_test` | `data/splits/sealed_test.jsonl` | 199 | 35 | 23 | `90ed6420a19262f3b7270093b8788e79afa06e1ee0196012177d0e9014c99b95` |

## Reconciled Validation Results (`val`, `n=199`)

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

### Sealed Test Status

`evaluated_with_locked_checkpoint` (`n=199`)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 61.81% (123/199) | 4.88% (6/123) | 100.00% | 100.00% | 100.00% | 0.8182 | 5.56% (1/18) | 0.00% (0/5) | 20.78% (16/77) |
| `well_prompted_base` | 60.80% (121/199) | 30.89% (38/123) | 100.00% | 81.91% | 94.47% | 0.4444 | 11.11% (2/18) | 40.00% (2/5) | 15.58% (12/77) |
| `adapted_model` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 98.49% | 97.49% | 0.9429 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |
| `complete_application` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 100.00% | 100.00% | 0.9296 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |

## Intended Use & Limitations

- Research-only clinical decision-support (CDS) label-auditing tool; not autonomous prescribing.
- Pre-Adaption baselines show `well_prompted_base` `NEED_INFO` F1 `0.4444` and `simple_domain_method` critical false reassurance `20.78%` on `val` (`n=199`).
