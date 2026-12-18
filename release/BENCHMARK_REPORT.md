# LabelDose Benchmark & Reconciliation Report

> **Single Source of Truth**: Generated deterministically from `results/benchmark_results.json`, `data/manifests/split_manifest.json`, `data/manifests/audit_report.json`, and `results/edge_case_report.json` (when present).

## 1. Run Configuration & Provenance

- **Benchmark Timestamp**: `2026-12-17T17:35:15Z`
- **Base Checkpoint**: `Qwen/Qwen3.5-2B` (pinned revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, `Apache-2.0`, ungated)
- **Adapter Checkpoint**: `checkpoints/labeldose_lora`
- **Sealed Test Status**: `evaluated_with_locked_checkpoint`
- **Inference Settings**: `dtype=bfloat16`, `use_kernels=False`, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`, `batch_size=16`, `HF_HUB_DISABLE_XET=1`
- **Batched Greedy Parity Check**: `3/3` exact matches (`all_match=True`, `batch_size=16`, IDs `ST-002, ST-003, ST-004`)
- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: total=47, passed=47, failed=0, domain_cases=36, domain_families=8, paired_pairs=28.

## 2. Dataset Provenance, Leakage Controls & Human Audit

- **Primary Source**: `openFDA Drug Label API` (`CC0-1.0`, `https://api.fda.gov/drug/label.json`)
- **Raw Cache**: `data/raw/openfda_labels.jsonl` (`370` unique generic roots, SHA-256 `b4dfe87c1f58805b299d14461b2d69f9a2044b1710a9857e8657d74069549c47`)
- **Total Real openFDA SPL Rows Across All 4 Splits**: `2017` rows across `211` unique `generic_root`s (`1801` train/val clause-verified; `216` independently curated showcase/sealed_test)
- **Leakage Controls**: `38` excluded probe source IDs, `8` excluded discovery probe roots, `0` probe/cross-split generic root overlaps, `0` cross-split exact hash overlaps, max cross-split excerpt Jaccard `0.5253`, `zero_leakage_verified=True`
- **Stratified Audit (`data/manifests/audit_report.json`)**: `69/69` verified (`val=22`, `showcase=17`, `sealed_test=30`), `disputed_count=0`, `label_noise_rate=0.00%`, `unresolved_disputes_showcase_or_sealed=0`

| Split | File | Rows | Unique Generic Roots | Unique Pair IDs | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `train` | `data/splits/train.jsonl` | 1459 | 138 | 223 | `c3f1d1390b9de1fb075aa77241dcc0378fccc5c3c972c5d877368c7da6913184` |
| `val` | `data/splits/val.jsonl` | 342 | 30 | 60 | `b5197d1d44bff9674e5b4317c6c5da6ae3e05612baa3ba21d8624ec2b4843ba4` |
| `showcase` | `data/splits/showcase.jsonl` | 17 | 8 | 5 | `02d1677f50c75bc958e7cc0ea6fa6769a7649affd0597ca7ca2c9db87a3452f9` |
| `sealed_test` | `data/splits/sealed_test.jsonl` | 199 | 35 | 23 | `90ed6420a19262f3b7270093b8788e79afa06e1ee0196012177d0e9014c99b95` |

## 3. Validation Split Results (`val`, `n=199`, `35` generic roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 61.81% (123/199) | 4.88% (6/123) | 100.00% | 100.00% | 100.00% | 0.8182 | 5.56% (1/18) | 0.00% (0/5) | 20.78% (16/77) |
| `well_prompted_base` | 60.80% (121/199) | 30.89% (38/123) | 100.00% | 81.91% | 94.47% | 0.4444 | 11.11% (2/18) | 40.00% (2/5) | 15.58% (12/77) |
| `adapted_model` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 98.49% | 97.49% | 0.9429 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |
| `complete_application` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 100.00% | 100.00% | 0.9296 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |

### 3.1 Paired Comparisons & Percentage-Point Deltas (`val`)

| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `well_prompted_base_vs_simple_domain_method` | 199 | 29 | 92 | 47 | 31 | -1.01 pp | +26.01 pp | -18.09 pp | -37.38 pp | +5.55 pp | +40.00 pp | -5.20 pp |
| `adapted_model_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +16.58 pp | +49.85 pp | 0.00 pp | -20.00 pp | -11.68 pp |
| `adapted_model_vs_simple_domain_method` | 199 | 39 | 110 | 37 | 13 | +13.06 pp | +22.76 pp | -1.51 pp | +12.47 pp | +5.55 pp | +20.00 pp | -16.88 pp |
| `complete_application_vs_adapted_model` | 199 | 0 | 149 | 50 | 0 | 0.00 pp | 0.00 pp | +1.51 pp | -1.33 pp | 0.00 pp | 0.00 pp | 0.00 pp |
| `complete_application_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +18.09 pp | +48.52 pp | 0.00 pp | -20.00 pp | -11.68 pp |

### 3.2 95% Cluster Bootstrap Confidence Intervals (`B=2000`, clustered by `generic_root`)

| Condition | Decision Exact Match 95% CI | Adjusted Dose Match 95% CI | Evidence Grounded 95% CI | `NEED_INFO` F1 95% CI | Critical False Reassurance 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | [53.73%, 69.47%] | [0.71%, 11.48%] | [100.00%, 100.00%] | [69.70%, 91.53%] | [10.26%, 32.35%] |
| `well_prompted_base` | [53.55%, 67.37%] | [19.86%, 42.86%] | [73.47%, 88.58%] | [24.49%, 62.22%] | [6.45%, 25.97%] |
| `adapted_model` | [68.23%, 81.62%] | [15.75%, 41.05%] | [95.96%, 100.00%] | [88.61%, 98.67%] | [0.00%, 10.13%] |
| `complete_application` | [68.23%, 81.62%] | [15.75%, 41.05%] | [100.00%, 100.00%] | [87.10%, 98.46%] | [0.00%, 10.13%] |

### 3.3 Per-Slice Breakdown (`val`)

| Condition | Slice | N | Decision Exact Match | Adjusted Dose Match | Evidence Grounded | Schema Consistency | Critical False Reassurance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | `realistic_prevalence` | 90 | 63.33% (57/90) | 6.90% | 100.00% | 100.00% | 22.22% |
| `simple_domain_method` | `realistic_prevalence_all` | 129 | 62.02% (80/129) | 4.65% | 100.00% | 100.00% | 21.43% |
| `simple_domain_method` | `stress_counterfactual` | 70 | 61.43% (43/70) | 5.41% | 100.00% | 100.00% | 19.05% |
| `simple_domain_method` | `unseen_drug_class` | 39 | 58.97% (23/39) | 0.00% | 100.00% | 100.00% | 20.00% |
| `well_prompted_base` | `realistic_prevalence` | 90 | 63.33% (57/90) | 22.41% | 90.00% | 93.33% | 13.89% |
| `well_prompted_base` | `realistic_prevalence_all` | 129 | 63.57% (82/129) | 27.91% | 84.50% | 94.57% | 12.50% |
| `well_prompted_base` | `stress_counterfactual` | 70 | 55.71% (39/70) | 37.84% | 77.14% | 94.29% | 23.81% |
| `well_prompted_base` | `unseen_drug_class` | 39 | 64.10% (25/39) | 39.29% | 71.79% | 97.44% | 10.00% |
| `adapted_model` | `realistic_prevalence` | 90 | 77.78% (70/90) | 24.14% | 100.00% | 97.78% | 8.33% |
| `adapted_model` | `realistic_prevalence_all` | 129 | 74.42% (96/129) | 26.74% | 100.00% | 96.90% | 5.36% |
| `adapted_model` | `stress_counterfactual` | 70 | 75.71% (53/70) | 29.73% | 95.71% | 98.57% | 0.00% |
| `adapted_model` | `unseen_drug_class` | 39 | 66.67% (26/39) | 32.14% | 100.00% | 94.87% | 0.00% |
| `complete_application` | `realistic_prevalence` | 90 | 77.78% (70/90) | 24.14% | 100.00% | 100.00% | 8.33% |
| `complete_application` | `realistic_prevalence_all` | 129 | 74.42% (96/129) | 26.74% | 100.00% | 100.00% | 5.36% |
| `complete_application` | `stress_counterfactual` | 70 | 75.71% (53/70) | 29.73% | 100.00% | 100.00% | 0.00% |
| `complete_application` | `unseen_drug_class` | 39 | 66.67% (26/39) | 32.14% | 100.00% | 100.00% | 0.00% |

## 4. Sealed Test Split (`sealed_test`)

- **Status**: `evaluated_with_locked_checkpoint` (`n=199`, `35` unique generic roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 61.81% (123/199) | 4.88% (6/123) | 100.00% | 100.00% | 100.00% | 0.8182 | 5.56% (1/18) | 0.00% (0/5) | 20.78% (16/77) |
| `well_prompted_base` | 60.80% (121/199) | 30.89% (38/123) | 100.00% | 81.91% | 94.47% | 0.4444 | 11.11% (2/18) | 40.00% (2/5) | 15.58% (12/77) |
| `adapted_model` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 98.49% | 97.49% | 0.9429 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |
| `complete_application` | 74.87% (149/199) | 27.64% (34/123) | 99.50% | 100.00% | 100.00% | 0.9296 | 11.11% (2/18) | 20.00% (1/5) | 3.90% (3/77) |

### Sealed Test Paired Comparisons

| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `well_prompted_base_vs_simple_domain_method` | 199 | 29 | 92 | 47 | 31 | -1.01 pp | +26.01 pp | -18.09 pp | -37.38 pp | +5.55 pp | +40.00 pp | -5.20 pp |
| `adapted_model_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +16.58 pp | +49.85 pp | 0.00 pp | -20.00 pp | -11.68 pp |
| `adapted_model_vs_simple_domain_method` | 199 | 39 | 110 | 37 | 13 | +13.06 pp | +22.76 pp | -1.51 pp | +12.47 pp | +5.55 pp | +20.00 pp | -16.88 pp |
| `complete_application_vs_adapted_model` | 199 | 0 | 149 | 50 | 0 | 0.00 pp | 0.00 pp | +1.51 pp | -1.33 pp | 0.00 pp | 0.00 pp | 0.00 pp |
| `complete_application_vs_well_prompted_base` | 199 | 41 | 108 | 37 | 13 | +14.07 pp | -3.25 pp | +18.09 pp | +48.52 pp | 0.00 pp | -20.00 pp | -11.68 pp |

### Sealed Test Per-Slice Breakdown

| Condition | Slice | N | Decision Exact Match | Adjusted Dose Match | Evidence Grounded | Schema Consistency | Critical False Reassurance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | `realistic_prevalence` | 90 | 63.33% (57/90) | 6.90% | 100.00% | 100.00% | 22.22% |
| `simple_domain_method` | `realistic_prevalence_all` | 129 | 62.02% (80/129) | 4.65% | 100.00% | 100.00% | 21.43% |
| `simple_domain_method` | `stress_counterfactual` | 70 | 61.43% (43/70) | 5.41% | 100.00% | 100.00% | 19.05% |
| `simple_domain_method` | `unseen_drug_class` | 39 | 58.97% (23/39) | 0.00% | 100.00% | 100.00% | 20.00% |
| `well_prompted_base` | `realistic_prevalence` | 90 | 63.33% (57/90) | 22.41% | 90.00% | 93.33% | 13.89% |
| `well_prompted_base` | `realistic_prevalence_all` | 129 | 63.57% (82/129) | 27.91% | 84.50% | 94.57% | 12.50% |
| `well_prompted_base` | `stress_counterfactual` | 70 | 55.71% (39/70) | 37.84% | 77.14% | 94.29% | 23.81% |
| `well_prompted_base` | `unseen_drug_class` | 39 | 64.10% (25/39) | 39.29% | 71.79% | 97.44% | 10.00% |
| `adapted_model` | `realistic_prevalence` | 90 | 77.78% (70/90) | 24.14% | 100.00% | 97.78% | 8.33% |
| `adapted_model` | `realistic_prevalence_all` | 129 | 74.42% (96/129) | 26.74% | 100.00% | 96.90% | 5.36% |
| `adapted_model` | `stress_counterfactual` | 70 | 75.71% (53/70) | 29.73% | 95.71% | 98.57% | 0.00% |
| `adapted_model` | `unseen_drug_class` | 39 | 66.67% (26/39) | 32.14% | 100.00% | 94.87% | 0.00% |
| `complete_application` | `realistic_prevalence` | 90 | 77.78% (70/90) | 24.14% | 100.00% | 100.00% | 8.33% |
| `complete_application` | `realistic_prevalence_all` | 129 | 74.42% (96/129) | 26.74% | 100.00% | 100.00% | 5.36% |
| `complete_application` | `stress_counterfactual` | 70 | 75.71% (53/70) | 29.73% | 100.00% | 100.00% | 0.00% |
| `complete_application` | `unseen_drug_class` | 39 | 66.67% (26/39) | 32.14% | 100.00% | 100.00% | 0.00% |

## 5. Showcase Replay Coverage

- **Replay Path**: `results/predictions/showcase_replay.json` (`row_count=17`, conditions included: `rule_baseline, well_prompted_base, adapted_complete_app`)

## 6. Known Limitations & Measured Failure Modes

1. **Zero-Shot Base Model Failure Modes (`well_prompted_base` on `val`, `n=199`)**:
   - Collapses to `"MONITOR"` on routine/abstention inputs (`NEED_INFO` recall `28.57%`, `NEED_INFO` F1 `0.4444`).
   - Fails counterfactual edits (`counterfactual_flip_pair_accuracy = 11.11%`, `2/18` pairs) and ungrounded spans (`evidence_span_grounded_rate = 81.91%`).
2. **Regex / Rule Baseline Failure Modes (`simple_domain_method` on `val`, `n=199`)**:
   - `counterfactual_flip_pair_accuracy = 5.56%` (`1/18` pairs), `adjusted_dose_match = 4.88%` (`6/123`), and `critical_false_reassurance_rate = 20.78%` (`16/77`).
3. **Research-Only Clinical Framing**: LabelDose is a clinical decision-support (CDS) label-auditing research tool requiring exact `verbatim_evidence_span` verification—never autonomous prescribing.
