# LabelDose — Kaggle Models & CC0 Dataset Release

**LabelDose** adapts `Qwen/Qwen3.5-0.8B` (`revision: 2fc06364715b967f1860aea9cf38778875588b17`, `Apache-2.0`) on leakage-controlled `CC0-1.0` openFDA Drug Label SPL dosing rules using Adaption (`Adaptive Data` + `AutoScientist`) and deterministic guardrail verification.

## Package Contents

- `model-metadata.json` & `model-instance-metadata.json` (`framework: Transformers`, `licenseName: Apache 2.0`)
- `inference_notebook.ipynb` — verified executable notebook (depends on `kaggle`, `six`, `transformers`, `peft`, `torch`, `labeldose`)
- `data/splits/*.jsonl` + `data/manifests/split_manifest.json` + `data/manifests/audit_report.json` (`CC0-1.0` openFDA splits)
- `results/benchmark_results.json` — single source of truth for all reported metrics

## Provenance & Audit Summary

- **Adapter Status**: `pending_adaption_run` (pre-Adaption baseline evaluation locked; Adaption AutoScientist run awaiting `ADAPTION_API_KEY`)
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

## Reconciled Validation Results (`val`, `n=342`)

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

`frozen_pending_adapted_checkpoint` (`sealed_test` contains 199 rows / 35 roots, frozen pending locked Adaption checkpoint).

## Intended Use & Limitations

- Research-only clinical decision-support (CDS) label-auditing tool; not autonomous prescribing.
- Pre-Adaption baselines show `well_prompted_base` `NEED_INFO` F1 `0.0377` and `simple_domain_method` critical false reassurance `12.80%` on `val` (`n=342`).
