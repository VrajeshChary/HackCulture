# LabelDose Progress Ledger

- **Goal**: Build, train, evaluate, verify, and stage **LabelDose** (F1 — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver) for the HackCulture Adaptive Intelligence Challenge (`https://hackculture.io/hackathons/adaptive-intelligence-challenge`).
- **Live Clock (Updated)**: `2026-12-15 17:48:23 +05:30` (`Asia/Kolkata`)
- **Official Deadline**: `2026-12-17 23:59 IST` (`Asia/Kolkata`) | **6h Early Target**: `2026-12-17 17:59 IST`
- **Latest Safe Final Training Start**: `2026-12-16 18:00 IST` | **Last Safe Pivot**: `2026-12-15 20:00 IST`
- **Current Phase**: `Local Build & Verification Complete (M1–M6) -> R4 Batched Credential & Confirmation Gate`
- **Pinned Base Checkpoint**: `Qwen/Qwen3.5-0.8B` (`revision: 2fc06364715b967f1860aea9cf38778875588b17`, Apache-2.0, ungated, BF16)
- **Key Decisions**:
  - Selected **F1 (LabelDose)** (`92.6 / 100`) over F2 (`83.0 / 100`, fallback) and F3 (`61.0 / 100`, killed by `93.3%` regex baseline). See `docs/PROBE_RESULTS_AND_DECISION.md`.
  - Pinned `use_kernels=False`, `HF_HUB_DISABLE_XET=1`, `enable_thinking=False`, `max_new_tokens=512` for Windows RTX 3050 6GB execution (`docs/ENV_VERIFICATION.md`).
  - Excluded all `discovery_probes/probe_source_ids.json` IDs (`38` unique IDs covering all 45 probe rows) and all 8 F1 probe `generic_root`s prior to splitting.
  - Built 4 strictly disjoint CC0 openFDA splits (`2,017` total rows across `211` unique `generic_root`s, `0` singleton `pair_id`s): `train=1,459` (`138` roots, `223` pairs), `val=342` (`30` roots, `60` pairs), `showcase=17` (`8` roots, `5` pairs), `sealed_test=199` (`35` roots, `129` realistic including `39` `unseen_drug_class` across `18` held-out EPCs + `70` `stress_counterfactual` with `23` pairs & `24` `NEED_INFO`).
- **Pre-Adaption Validation Baseline (`val`, `n=342`, `30` clusters, `sealed_test` frozen)**:
  - `simple_domain_method`: `69.59%` (`238/342`) decision EM, `30.68%` (`54/176`) dose match, `14.63%` (`6/41`) counterfactual flip pair, `26.32%` (`5/19`) invariance pair, `0.7736` `NEED_INFO` F1, `12.80%` (`16/125`) critical false reassurance.
  - `well_prompted_base` (`Qwen/Qwen3.5-0.8B` 3-shot): `42.69%` (`146/342`) decision EM, `43.18%` (`76/176`) dose match, `100.00%` strict JSON, `72.22%` grounded span, `19.51%` (`8/41`) counterfactual flip pair, `15.79%` (`3/19`) invariance pair, `0.0377` `NEED_INFO` F1, `0.80%` (`1/125`) critical false reassurance.
- **Evidence Paths**:
  - `docs/RULES_AND_CONSTRAINTS.md`, `docs/ENV_VERIFICATION.md`, `docs/DISCOVERY_LOG.md`, `docs/PROBE_RESULTS_AND_DECISION.md`, `docs/ANNOTATION_GUIDELINES.md`
  - `discovery_probes/probe_outputs/summary.json`
  - `data/manifests/split_manifest.json`, `data/manifests/audit_report.json` (`69/69` verified, `0.00%` noise, `0` unresolved disputes)
  - `results/benchmark_results.json`, `results/predictions/showcase_replay.json`
  - `artifacts/adaption_state.json`, `artifacts/reload_verification.json`, `artifacts/R4_PENDING_ACTIONS.md`
  - `results/edge_case_report.json`, `results/edge_case_matrix.md`
  - `release/BENCHMARK_REPORT.md`, `release/SUBMISSION_FORM.md`, `release/huggingface/`, `release/kaggle/`, `release/demo/`
- **Adaption Job IDs**: `blocked (pending R4 ADAPTION_API_KEY; SDK contracts & 1,459-row SFT upload verified locally)`
- **Best Checkpoint**: `blocked (pending R4 ADAPTION_API_KEY; dual-layout CUDA LoRA reload verified locally in artifacts/reload_verification.json)`
- **Remaining Credits**: `pending live Adaption check (1,000 + 250 event credits per verified rules)`
- **Failed Attempts**: `None` (3 Gate 2 Challenger regressions in `tests/test_challenger_regressions.py` + `PB-NEG-04-A` semicolon rule bug diagnosed and fixed locally before final Gate 1/2 pass)
- **Release URLs**: `blocked (pending R4 HF_TOKEN, KAGGLE_USERNAME/KAGGLE_KEY, GitHub/Space/LinkedIn URLs & user confirmation)`
- **Blockers**: `R4 External Credentials & User Confirmation Required (ADAPTION_API_KEY, HF_TOKEN, KAGGLE_USERNAME/KAGGLE_KEY, and final HackCulture submission confirmation)`
- **Next Executable Action**: `Run final Gate 1 + Gate 2 on local tree, then send single batched R4 credential & confirmation request.`

---

## Completion Ledger (Goal Mode §10)

Allowed states: `pending | running | failed | blocked | verified | inapplicable`

| # | Requirement | Status | Evidence Needed | Observed Evidence / Path |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Eligibility and deadline** | `verified` | Official source and cutoff or documented uncertainty | `docs/RULES_AND_CONSTRAINTS.md` (HackCulture API `phases[1]`: individual `1-1`, cutoff `2026-12-17 23:59 IST`, `allow_multiple_submissions=false`) |
| 2 | **Originality** | `verified` | Closest alternatives, differentiator and decisive probe | `docs/DISCOVERY_LOG.md` (27 ideas/9 domains, 8 competitive checks) + `docs/PROBE_RESULTS_AND_DECISION.md` (`discovery_probes/probe_outputs/summary.json`: F1 base `6.7%`, regex `46.7%`, `0/3` counterfactual pairs) |
| 3 | **Working model** | `blocked` | Adaption run and successful reload | Local adapter-aware loader & dual-layout CUDA LoRA reload (`causal_lm` + `image_text_to_text`) verified in `artifacts/reload_verification.json`; cloud Adaption AutoScientist run & `.tgz` export blocked on `ADAPTION_API_KEY` (R4) |
| 4 | **Honest comparison** | `blocked` | Frozen split, raw predictions, scorer and results | `data/manifests/split_manifest.json` (`0` overlap, `0` singletons), `audit_report.json` (`0.00%` noise), `test_scorer.py` passed; `simple_domain_method` & `well_prompted_base` measured on `val` (`n=342`); `adapted_model`/`complete_application` & `sealed_test` (`n=199`) blocked on R4 `ADAPTION_API_KEY` |
| 5 | **Quality** | `verified` | Executed edge cases, regression results and limitations | `results/edge_case_report.json` + `results/edge_case_matrix.md` + `tests/test_{domain_edge_cases,paired_behavior,product_failures,challenger_regressions}.py` |
| 6 | **Working product** | `verified` | Fresh end-to-end test and demo URL or accepted runnable delivery | FastAPI + UI (`src/labeldose/api/server.py`, `app/*`) verified via `TestClient` + live `uvicorn` HTTP smoke checks on Case 1/2/3/Custom + `showcase_replay.json`; public Space deploy staged in `release/demo/staged/` pending R4 confirmation |
| 7 | **Public releases** | `blocked` | Verified Hugging Face and Kaggle artifact links | Locally staged & verified (`release/huggingface/staged/`, `release/kaggle/staged/`, `release/demo/staged/`, `verify_published_releases.py --dry-run`); external upload blocked on R4 credentials & `--confirm-upload` |
| 8 | **Reproduction** | `verified` | Clean-environment inference and evaluation results | `scripts/reproduce_clean_env.ps1` (`import six, kaggle, labeldose`, split SHA-256 hashes, scorer tests, single-source reconciliation, `--dry-run`) + standalone `--pure-peft` & Kaggle notebook execution |
| 9 | **Submission** | `blocked` | Official confirmation or dashboard record | Form-ready 7-field copy & social drafts reconciled in `release/SUBMISSION_FORM.md`; final submission blocked on R4 cloud training, external uploads, and user confirmation (`allow_multiple_submissions=false`) |
