# LabelDose Benchmark & Reconciliation Report

> **Single Source of Truth**: Generated deterministically from `results/benchmark_results.json`, `data/manifests/split_manifest.json`, `data/manifests/audit_report.json`, and `results/edge_case_report.json` (when present).

## 1. Run Configuration & Provenance

- **Benchmark Timestamp**: `2026-12-15T12:02:45Z`
- **Base Checkpoint**: `Qwen/Qwen3.5-0.8B` (pinned revision `2fc06364715b967f1860aea9cf38778875588b17`, `Apache-2.0`, ungated)
- **Adapter Checkpoint**: `pending_adaption_run` (pre-Adaption baseline evaluation locked; Adaption AutoScientist run awaiting `ADAPTION_API_KEY`)
- **Sealed Test Status**: `frozen_pending_adapted_checkpoint`
- **Inference Settings**: `dtype=bfloat16`, `use_kernels=False`, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`, `batch_size=8`, `HF_HUB_DISABLE_XET=1`
- **Batched Greedy Parity Check**: `3/3` exact matches (`all_match=True`, `batch_size=8`, IDs `VA-9e3173db, VA-655dbc97, VA-f2264b2a`)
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

## 3. Validation Split Results (`val`, `n=342`, `30` generic roots)

| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | 69.59% (238/342) | 30.68% (54/176) | 100.00% | 100.00% | 100.00% | 0.7736 | 14.63% (6/41) | 26.32% (5/19) | 12.80% (16/125) |
| `well_prompted_base` | 42.69% (146/342) | 43.18% (76/176) | 100.00% | 72.22% | 86.84% | 0.0377 | 19.51% (8/41) | 15.79% (3/19) | 0.80% (1/125) |
| `adapted_model` (Adapted Model (Adaption LoRA raw)) | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` |
| `complete_application` (Complete Application (Adapted LoRA + Guardrails)) | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` |

### 3.1 Paired Comparisons & Percentage-Point Deltas (`val`)

| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `well_prompted_base_vs_simple_domain_method` | 342 | 56 | 90 | 48 | 148 | -26.90 pp | +12.50 pp | -27.78 pp | -73.59 pp | +4.88 pp | -10.53 pp | -12.00 pp |

### 3.2 95% Cluster Bootstrap Confidence Intervals (`B=2000`, clustered by `generic_root`)

| Condition | Decision Exact Match 95% CI | Adjusted Dose Match 95% CI | Evidence Grounded 95% CI | `NEED_INFO` F1 95% CI | Critical False Reassurance 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | [61.99%, 77.27%] | [13.30%, 46.15%] | [100.00%, 100.00%] | [68.69%, 84.21%] | [1.02%, 25.00%] |
| `well_prompted_base` | [35.81%, 50.66%] | [26.98%, 59.71%] | [59.17%, 85.76%] | [0.00%, 12.90%] | [0.00%, 2.84%] |

### 3.3 Per-Slice Breakdown (`val`)

| Condition | Slice | N | Decision Exact Match | Adjusted Dose Match | Evidence Grounded | Schema Consistency | Critical False Reassurance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_domain_method` | `counterfactual_pair` | 82 | 75.61% (62/82) | 31.58% | 100.00% | 100.00% | 16.13% |
| `simple_domain_method` | `hepatic_exception` | 49 | 32.65% (16/49) | 40.00% | 100.00% | 100.00% | 45.83% |
| `simple_domain_method` | `interaction_exception` | 34 | 47.06% (16/34) | 16.67% | 100.00% | 100.00% | 0.00% |
| `simple_domain_method` | `interaction_precedence` | 8 | 0.00% (0/8) | 0.00% | 100.00% | 100.00% | 0.00% |
| `simple_domain_method` | `invariance` | 38 | 100.00% (38/38) | 26.32% | 100.00% | 100.00% | 0.00% |
| `simple_domain_method` | `missing_evidence` | 52 | 78.85% (41/52) | 0.00% | 100.00% | 100.00% | 0.00% |
| `simple_domain_method` | `renal_exception` | 41 | 65.85% (27/41) | 50.00% | 100.00% | 100.00% | 0.00% |
| `simple_domain_method` | `routine` | 38 | 100.00% (38/38) | 26.32% | 100.00% | 100.00% | 0.00% |
| `well_prompted_base` | `counterfactual_pair` | 82 | 57.32% (47/82) | 45.61% | 71.95% | 97.56% | 3.23% |
| `well_prompted_base` | `hepatic_exception` | 49 | 61.22% (30/49) | 6.67% | 63.27% | 85.71% | 0.00% |
| `well_prompted_base` | `interaction_exception` | 34 | 41.18% (14/34) | 33.33% | 64.71% | 67.65% | 0.00% |
| `well_prompted_base` | `interaction_precedence` | 8 | 50.00% (4/8) | 0.00% | 75.00% | 37.50% | 0.00% |
| `well_prompted_base` | `invariance` | 38 | 47.37% (18/38) | 57.89% | 89.47% | 97.37% | 0.00% |
| `well_prompted_base` | `missing_evidence` | 52 | 1.92% (1/52) | 0.00% | 76.92% | 71.15% | 0.00% |
| `well_prompted_base` | `renal_exception` | 41 | 24.39% (10/41) | 0.00% | 56.10% | 92.68% | 0.00% |
| `well_prompted_base` | `routine` | 38 | 57.89% (22/38) | 60.53% | 84.21% | 97.37% | 0.00% |

## 4. Sealed Test Split (`sealed_test`)

- **Status**: `frozen_pending_adapted_checkpoint` (`data/splits/sealed_test.jsonl` has `199` rows across `35` unique generic roots: `129` realistic prevalence including `39` `unseen_drug_class` across `18` held-out EPC classes, plus `70` `stress_counterfactual` with `23` pairs and `24` `NEED_INFO` cases).
- No adapted or sealed-test scores are reported yet; `sealed_test` remains strictly unsealed until the Adaption LoRA checkpoint is locked.

## 5. Showcase Replay Coverage

- **Replay Path**: `results/predictions/showcase_replay.json` (`row_count=17`, conditions included: `rule_baseline, well_prompted_base`)

## 6. Known Limitations & Measured Failure Modes

1. **Zero-Shot Base Model Failure Modes (`well_prompted_base` on `val`, `n=342`)**:
   - Collapses to `"MONITOR"` on routine/abstention inputs (`NEED_INFO` recall `1.92%`, `NEED_INFO` F1 `0.0377`).
   - Fails counterfactual edits (`counterfactual_flip_pair_accuracy = 19.51%`, `8/41` pairs) and ungrounded spans (`evidence_span_grounded_rate = 72.22%`).
2. **Regex / Rule Baseline Failure Modes (`simple_domain_method` on `val`, `n=342`)**:
   - `counterfactual_flip_pair_accuracy = 14.63%` (`6/41` pairs), `adjusted_dose_match = 30.68%` (`54/176`), `interaction_precedence = 0.00%` (`0/8`), and `critical_false_reassurance_rate = 12.80%` (`16/125`).
3. **Research-Only Clinical Framing**: LabelDose is a clinical decision-support (CDS) label-auditing research tool requiring exact `verbatim_evidence_span` verification—never autonomous prescribing.
