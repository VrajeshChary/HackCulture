# HackCulture Adaptive Intelligence Challenge — Submission Form Copy

> **Non-Editable Policy Warning (`allow_multiple_submissions = false`)**: Verify every URL is live & signed-out accessible (`200 OK`) and re-run `scripts/generate_release_report.py --verify-reconciliation` after the cloud Adaption run and external uploads **before** submitting on HackCulture (`2026-12-17 23:59 IST` cutoff).

---

## 1. Exact HackCulture Form Fields (`phases[1].submission_questions`)

### Field 1 — `question_1794751921772` (`Briefly describe your idea`, `textarea`, **REQUIRED**)

```text
LabelDose is an open-weights (Apache-2.0) clinical decision-support (CDS) label-auditing system that adapts Qwen/Qwen3.5-2B (revision 15852e8c16360a2fea060d615a32b45270f8a8fc) with Adaption (Adaptive Data + AutoScientist) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions.

Given a drug name, an FDA SPL excerpt, and a patient clinical snapshot, LabelDose outputs strict JSON with: (1) decision (STANDARD, DOSE_REDUCE, CONTRAINDICATED, MONITOR, or NEED_INFO under strict precedence CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD), (2) exact adjusted_dose, (3) a targeted follow_up_question when decisive clinical parameters are missing, and (4) an exact verbatim_evidence_span substring highlighted directly in the source label.

Dataset & Leakage Controls: Built from 2017 real CC0-1.0 openFDA SPL excerpts across 211 unique generic roots (train=1459, val=342, showcase=17, sealed_test=199), with 38 probe source IDs and 8 probe drug roots excluded, zero cross-split overlap (zero_leakage_verified=True), and 69/69 human-audited samples (0.00% label noise).

Reconciled Evaluation Status: On the frozen validation split (n=199, 35 generic roots), adapted_model reaches 74.87% decision exact match (+14.07 pp vs. well_prompted_base 60.80%; rule baseline 61.81%), with complete_application reaching 74.87% and 100.00% grounded spans.
- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: total=47, passed=47, failed=0, domain_cases=36, domain_families=8, paired_pairs=28.

Note: LabelDose is strictly a research-only CDS label-auditing tool requiring source-span verification—not autonomous prescribing.
```

### Field 2 — `question_1794751921909` (`Project GitHub repository`, `url`, optional)
- Value: `[PENDING_R4_URL: https://github.com/<username>/LabelDose]`

### Field 3 — `question_1794751922183` (`Social Media post link (LinkedIn)`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://www.linkedin.com/posts/<post-id>]`

### Field 4 — `question_1794751922320` (`Social Media post link (X)`, `url`, optional)
- Value: `[PENDING_R4_URL: https://x.com/<username>/status/<post-id>]`

### Field 5 — `question_1794751922457` (`Kaggle Link`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://www.kaggle.com/models/<username>/labeldose-qwen3-5-2b-lora]`

### Field 6 — `question_1794751922594` (`Hugging Face Link`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://huggingface.co/<username>/LabelDose-Qwen3.5-2B-LoRA]`

### Field 7 — `question_1794751922731` (`Additional URL (any additional work or research done)`, `url`, optional)
- Value: `[PENDING_R4_URL: https://huggingface.co/spaces/<username>/LabelDose]`

---

## 2. Social Media Post Drafts (Update Pending URLs & Adapted Numbers After R4)

### LinkedIn Post Draft
```text
Built LabelDose for the @Adaption @HackCulture Adaptive Intelligence Challenge — a clinical decision-support (CDS) label-auditing tool that resolves FDA drug label renal, hepatic, and CYP/P-gp dosing exceptions from real CC0-1.0 openFDA SPL text.

Why small models & regex struggle here:
- Zero-shot Qwen/Qwen3.5-2B on our val split (n=199, 35 drugs) achieved 60.80% decision exact match, 0.4444 NEED_INFO F1, and 11.11% counterfactual flip accuracy.
- A regex/rule baseline scored 61.81% overall but 5.56% on counterfactual flips and 20.78% critical false reassurance.

What we built:
- 2017 leakage-controlled CC0 openFDA SPL examples across 211 unique generic roots (0% audit noise across 69 sampled rows)
- Adaption Adaptive Data + AutoScientist fine-tuning on Qwen/Qwen3.5-2B (status: adapted)
- Deterministic span-grounding guardrails + interactive FastAPI capability showcase with live counterfactual editing

Links (Apache-2.0 / CC0-1.0):
- Hugging Face: [PENDING_R4_URL]
- Kaggle: [PENDING_R4_URL]
- Interactive Demo: [PENDING_R4_URL]
#AdaptiveIntelligence #OpenSourceAI #ClinicalNLP #Qwen #Adaption
```

### X (Twitter) Post Draft
```text
Built LabelDose for the Adaption x HackCulture Adaptive Intelligence Challenge: adapting Qwen/Qwen3.5-2B on 2017 leakage-controlled CC0 openFDA SPL dosing cases with verbatim span grounding & NEED_INFO abstention.
HF: [PENDING_R4_URL] | Kaggle: [PENDING_R4_URL] | Demo: [PENDING_R4_URL]
```

---

## 3. Adaption `Visualize` Evidence Checklist (Complete During R4 Cloud Run)

- [ ] Open the Adaption web app `Visualize` tab for the `labeldose-train` dataset and adapted output (`client.datasets.adapt` / `autoscientist` run).
- [ ] Capture screenshot 1: **Dataset Overview & Cluster Patterns** showing renal/hepatic/CYP dosing clause groupings and `NEED_INFO` abstention clusters.
- [ ] Capture screenshot 2: **Row-Level Pattern Inspection** linking a cluster directly to exact `openFDA` SPL rows (confirming numeric boundary thresholds `< 30`, `<= 60` and verbatim spans were preserved intact).
- [ ] Capture screenshot 3: **AutoScientist Iteration & Evaluation Curve** showing `run.id`, `best_win_rate`, and `datasets.get_evaluation` quality check.
- [ ] Save screenshots under `artifacts/visualize/` (or link in `question_1794751922731`) before submitting the non-editable HackCulture form.
