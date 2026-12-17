# Stage 1 Part B: 3-Finalist Discovery Probe Results & 100-Point Decision

**Evaluation Date**: `2026-12-14` (`Asia/Kolkata`)  
**Base Checkpoint Evaluated**: `Qwen/Qwen3.5-0.8B` (`BF16`, CUDA `RTX 3050 6GB`, `use_kernels=False`, `enable_thinking=False`, greedy `do_sample=False`)  
**Probe Artifacts**: `discovery_probes/` (`f1_drug_dosing_probes.jsonl`, `f2_darwin_core_probes.jsonl`, `f3_allergen_2025_probes.jsonl`, `run_discovery_probes.py`, `probe_source_ids.json`, `probe_outputs/{f1,f2,f3}_results.json`)

> **Leakage Control**: All 45 probe source IDs (`openFDA` `set_id`s, `GBIF` `gbifKey`s, `USDA FoodData Central` `fdcId`s, and `openFDA` recall numbers) are logged in `discovery_probes/probe_source_ids.json` and strictly excluded from all future training, validation, showcase, and sealed test splits.

---

## 1. Exact Observed Probe Results Across F1, F2, F3

Each finalist was evaluated on **15 independently labeled examples** grounded in real public API records (`openFDA`, `GBIF CC0/CC-BY`, `USDA FoodData Central`), covering routine cases (`3`), rare exceptions (`3–5`), missing-evidence follow-ups (`3`), and minimally changed counterfactual pairs (`2–3` pairs = `4–6` examples).

| Finalist | Method | `n` | Strict JSON Valid | Primary Accuracy | Routine | Rare Exception | Missing Evidence / Follow-Up | Counterfactual Pair Flip (Both Correct) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1: FDA Drug Label Dosing & CYP Resolver** | Simple Rule/Regex Baseline (`f1_rule_baseline`) | 15 | 100.0% (15/15) | **46.7%** (7/15) | 3/3 (100.0%) | **0/3 (0.0%)** | 3/3 (100.0%) | **0/3 (0.0%)** |
| **F1: FDA Drug Label Dosing & CYP Resolver** | `Qwen/Qwen3.5-0.8B` Base (zero-shot) | 15 | **100.0%** (15/15) | **6.7%** (1/15) | 0/3 (0.0%) | **0/3 (0.0%)** | **0/3 (0.0%)** | **0/3 (0.0%)** |
| **F2: Darwin Core Field-Note Normalizer** | `gbif/parsers`-Style Regex Baseline | 15 | 100.0% (15/15) | **26.7%** (4/15) | 3/3 (100.0%) | **0/5 (0.0%)** | **0/3 (0.0%)** | **0/2 (0.0%)** |
| **F2: Darwin Core Field-Note Normalizer** | `Qwen/Qwen3.5-0.8B` Base (zero-shot) | 15 | **100.0%** (15/15) | **0.0%** (0/15) | 0/3 (0.0%) | **0/5 (0.0%)** | **0/3 (0.0%)** | **0/2 (0.0%)** |
| **F3: FDA FALCPA/FASTER 2025 Allergen Auditor** | 20-Line Regex + Exemption Baseline | 15 | 100.0% (15/15) | **93.3%** (14/15) | 3/3 (100.0%) | **4/5 (80.0%)** | 3/3 (100.0%) | **2/2 (100.0%)** |
| **F3: FDA FALCPA/FASTER 2025 Allergen Auditor** | `Qwen/Qwen3.5-0.8B` Base (zero-shot) | 15 | 86.7% (13/15) | **0.0%** (0/15) | 0/3 (0.0%) | **0/5 (0.0%)** | **0/3 (0.0%)** | **0/2 (0.0%)** |

### Exact Recurring Failure Slices (from `discovery_probes/probe_outputs/`)

- **F1 (`f1_results.json`)**:
  - **`Qwen/Qwen3.5-0.8B` Base**: Achieves `100%` strict JSON validity, proving schema adherence, **but collapses into `"decision": "MONITOR"` on `15/15` examples**! Even on `F1-09` (colchicine + clarithromycin with moderate renal impairment, explicitly `CONTRAINDICATED` in the excerpt) and `F1-13`/`F1-14`/`F1-15` (missing `eGFR`/`SCr`/`CrCl`), it predicts `"MONITOR"` with `adjusted_dose: null` instead of `CONTRAINDICATED`, `DOSE_REDUCE`, `STANDARD`, or `NEED_INFO`.
  - **Rule Baseline (`f1_rule_baseline`)**: Handles routine (`CrCl >= 60`) and missing `CrCl/eGFR` (`3/3`), **but fails `0/3` rare exceptions and `0/3` counterfactual pairs**: treats `dabigatran` `CrCl 28 mL/min` (`F1-05`) as `CONTRAINDICATED` instead of `DOSE_REDUCE` (`75 mg BID`); treats `dabigatran` `CrCl 42 + dronedarone` (`F1-07`) as `CONTRAINDICATED` instead of `DOSE_REDUCE` (`75 mg BID`); treats `apixaban` `Age 82, Weight 72 kg, SCr 1.4` (`F1-10`, only 1 of 3 criteria) as `NEED_INFO` instead of `STANDARD`; and misses `colchicine` moderate renal without CYP inhibitor (`F1-08` `MONITOR`, not `DOSE_REDUCE`).
- **F2 (`f2_results.json`)**:
  - **`Qwen/Qwen3.5-0.8B` Base**: `100%` strict JSON valid, **`0/15` primary accuracy**. Reproduces the exact errors documented in Guralnick et al. (2024): (1) **authorship/epithet leakage into `identificationQualifier`** on `13/15` rows (e.g., `"Müll.Arg., 29 Jan 1985"` on `F2-01`, `"Cresson, 1878"` on `F2-05`, `"monspessulana"` on `F2-09`); (2) **species-epithet truncation** on `5/6` qualified specimens (`"Diadasia aff. australis"` → `"scientificName": "Diadasia"` on `F2-04`, `"Rubus cf. pedemontanus"` → `"Rubus"` on `F2-13`); (3) **follow-up miscalibration** (`"None"` string instead of `null`, or assuming `+158.0` East and `1985-04-05` on ambiguous `F2-15`).
  - **`gbif/parsers`-style Baseline**: Gets `3/3` routine + `1/2` of P1, **but fails `0/5` rare exceptions, `0/3` missing evidence, `0/2` counterfactual pairs** (truncates `"Diadasia aff. australis"` to `"Diadasia aff"`, drops `identificationQualifier`, fails on Roman-numeral date `20/ I /1985`, `01011985`, date ranges, and missing-datum/hemisphere follow-ups).
- **F3 (`f3_results.json`) — KILL TEST CONFIRMED**:
  - **20-line Regex + Exemption Baseline**: Achieves **`14/15` (`93.3%`)**, passing `3/3` routine, `3/3` missing evidence, `2/2` counterfactual pairs (`coconut` vs `almond`, `highly refined` vs `cold-pressed soybean oil`), and `4/5` rare exceptions (only failing `F3-09` where `cocoa butter` matched `\bbutter\b`, a 1-token negative-lookbehind fix to `100%`).
  - **`Qwen/Qwen3.5-0.8B` Base**: `0/15` (`86.7%` JSON valid), hallucinating all 9 major allergens into `declared_major_allergens_us` on `F3-04`/`F3-14`/`F3-15` and looping on `"sulfur"` on `F3-06`.

---

## 2. Six Kill-Test Questions (Backed by Observed Artifacts)

1. **What exact action does a real user take differently after receiving the output?**
   - **F1**: An ambulatory care pharmacist / clinical CDS builder immediately selects the safe action: dispenses standard dose (`STANDARD`), halves/adjusts dose (`DOSE_REDUCE`, e.g., dabigatran `75 mg BID` at `CrCl 28` or `CrCl 42 + dronedarone`), **blocks dispensing** (`CONTRAINDICATED`, e.g., colchicine + clarithromycin in CKD), or **holds prescribing to order the decisive missing lab** (`NEED_INFO` -> `eGFR` or `SCr`) instead of guessing.
   - **F2**: A herbarium curator routes `cf.`/`aff.` into `identificationQualifier` without corrupting `scientificName` and flags missing datum/hemispheres before GBIF ingestion.
   - **F3**: A food QA specialist checks allergen declarations — **already solved at `93.3%–100%` by 20 lines of regex (`f3_results.json`)**.

2. **What is the closest working alternative? Can a competent engineer reproduce our advantage in a few hours with a prompt or ten lines of rules?**
   - **F3**: **YES** — our 20-line Python regex (`f3_regex_2025_baseline`) hit **93.3% (`14/15`)** with `100%` counterfactual pair accuracy (`F3-P1`, `F3-P2`). F3 fails this test outright.
   - **F2**: **NO** — `gbif/parsers`-style regex scored **26.7% (`4/15`)**, `0/5` rare exceptions, `0/2` counterfactual pairs. Prompted `Qwen3.5-0.8B` scored **0.0% (`0/15`)**.
   - **F1**: **NO** — regex threshold rules scored **46.7% (`7/15`)**, `0/3` rare exceptions, `0/3` counterfactual pairs because each FDA label encodes distinct renal cutoffs, multi-criteria rules (`apixaban` 2-of-3), and drug-drug-renal interaction inversions (`colchicine`, `dabigatran`, `simvastatin`). Zero-shot `Qwen3.5-0.8B` scored **6.7% (`1/15`)**.

3. **Which failures recur across independent examples? Would more context solve them? What behavior could training plausibly teach?**
   - **F1**: The SPL excerpt is already provided in full (`<400` tokens), so **more context does NOT solve it**. Base `Qwen3.5-0.8B` collapses 15/15 predictions into `"MONITOR"`. SFT on 1,500–2,500 real openFDA drug labels directly teaches label-conditioned threshold comparison, interaction precedence (`CONTRAINDICATED` > `DOSE_REDUCE` > `MONITOR` > `STANDARD`), exact `adjusted_dose` extraction, and `NEED_INFO` calibration when decisive labs are absent.
   - **F2**: Base `Qwen3.5-0.8B` leaks authors into `identificationQualifier` (`13/15`) and drops epithets (`5/6` qualified names). SFT teaches strict Darwin Core slot separation and datum/hemisphere abstention.
   - **F3**: Base `Qwen3.5-0.8B` fails, but training only approaches a `93.3%–100%` regex ceiling.

4. **Which part is surprising even to someone familiar with the domain? Can a generalist follow it in 20 seconds?**
   - **F1**: Even clinicians miss that **Colchicine + Clarithromycin** is tolerated/monitorable in normal renal function (`MONITOR` in mild-moderate CKD *without* inhibitor, `F1-08`), **but flips to fatal `CONTRAINDICATED` (`F1-09`)** in renal impairment + CYP3A4/P-gp inhibitor; or that **Apixaban** at `Age 82, Weight 72 kg, SCr 1.4` (`F1-10`) stays at full **`5 mg BID` (`STANDARD`)** while dropping `SCr` from `1.4` to *missing* at `Age 81, Weight 68` (`F1-14`) forces **`NEED_INFO`** (whereas `Age 81, Weight 58` already meets 2-of-3!). Any generalist grasps `CrCl 32 -> 28` or missing `eGFR` in under 20 seconds.
   - **F2**: Stripping `aff.` out of `scientificName` into `identificationQualifier` while keeping the species epithet intact (`Diadasia aff. australis` -> `scientificName="Diadasia australis"`, `identificationQualifier="aff. australis"`) is crisp, though slightly more specialized for non-biologists.

5. **Can we legally obtain enough varied labels and publish the resulting model? Can a judge evaluate a fresh input?**
   - **F1**: **YES**. `openFDA` Drug Labels (`https://api.fda.gov/drug/label.json`) are **CC0 1.0 Public Domain**, unauthenticated, with >200,000 labels. `Qwen/Qwen3.5-0.8B` is **Apache-2.0** (ungated). Splitting strictly by `generic_name` / active ingredient prevents brand-formulation leakage, and a judge can paste any drug SPL excerpt + patient lab snapshot (or edit `CrCl` live) to test fresh inputs.
   - **F2**: **YES**, via `GBIF` filtered strictly to `CC0_1_0` / `CC_BY_4_0`, though historical `/verbatim` records with rich `identificationQualifier` + `verbatimCoordinates` require heavier targeted crawling (only `11/79` fetched records had `identificationQualifier`).
   - **F3**: **YES** (`USDA FoodData Central` CC0), but fails the baseline non-triviality test.

6. **What single finding would kill this concept? Actively run that test now.**
   - **F3 Kill Test (RUN & TRIGGERED)**: *"Does a 15–20 line regex + synonym/exemption baseline already match or beat an adapted model?"* -> **YES (`14/15 = 93.3%`, `100%` counterfactual pairs)**. **F3 is killed.**
   - **F1 Kill Test (RUN & PASSED)**: *"Does base `Qwen3.5-0.8B` already solve >85% zero-shot, OR does a simple threshold regex match it?"* -> **NO (`6.7%` base `Qwen3.5-0.8B`, `46.7%` regex baseline with `0/3` rare exceptions and `0/3` counterfactual pairs)**.
   - **F2 Kill Test (RUN & PASSED WITH CAVEAT)**: *"Does `gbif/parsers` regex or base `Qwen3.5-0.8B` already solve it, AND do real CC0 GBIF records exist?"* -> Regex gets `26.7%` and base LLM gets `0.0%` (strong adaptation gap!), **but** raw GBIF CC0 searches yield sparse `identificationQualifier`/`verbatimCoordinates` without targeted `/verbatim` herbarium filtering.

---

## 3. 100-Point Decision Matrix

Scoring scale `0–5` (speculative ratings capped at `2/5`; every high score `>=4/5` anchored to observed evidence).

| Factor | Weight | F1 (Drug Dosing) | F2 (Darwin Core) | F3 (Allergen 2025) | Evidence Attached |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Distinct capability vs. strongest substitute** | **22** | **4 / 5** (`17.6`) | **5 / 5** (`22.0`) | **1 / 5** (`4.4`) | `f1_results.json` (regex `46.7%`, `0/3` rare/pairs; 0 HF renal dosing models); `f2_results.json` (regex `26.7%`, `0/5` rare, `0/2` pairs; 0 HF DwC models); `f3_results.json` (**20-line regex hits `93.3%` — F3 killed**). |
| **Measurable adaptation opportunity & platform fit** | **22** | **5 / 5** (`22.0`) | **5 / 5** (`22.0`) | **2 / 5** (`8.8`) | `Qwen3.5-0.8B` base gets `100%` JSON validity on F1 & F2 with **`6.7%`** (F1) and **`0.0%`** (F2) accuracy (`ENV_VERIFICATION.md`: BF16 `1.44 GB` VRAM, ungated Apache-2.0, `1,000`-row Adaption SFT min). F3 ceiling capped by `93.3%` regex. |
| **Consequence & frequency of the user problem** | **14** | **5 / 5** (`14.0`) | **3 / 5** (`8.4`) | **4 / 5** (`11.2`) | Clinical renal/CYP dosing errors cause fatal toxicity & hospitalizations (`colchicine` `set_id=0f69b9c6`, `dabigatran` `set_id=13649035`, `FDARxBench` 2026); F2 curation error is real but lower acute harm. |
| **Evaluation credibility & data quality** | **15** | **4 / 5** (`12.0`) | **3 / 5** (`9.0`) | **4 / 5** (`12.0`) | `openFDA` provides unlimited **CC0 1.0** SPL labels with clean `generic_name` split keys; F2 `/verbatim` qualifiers are sparse (`11/79` in broad search) and need extra institutional filtering. |
| **Memorable demonstration understandable to generalists** | **12** | **5 / 5** (`12.0`) | **4 / 5** (`9.6`) | **4 / 5** (`9.6`) | Editing `CrCl 32 -> 28` or adding `clarithromycin` or deleting `eGFR` to trigger `NEED_INFO` is unmistakable to any judge in <20 seconds. |
| **Probability of a complete reproducible release on time** | **15** | **5 / 5** (`15.0`) | **4 / 5** (`12.0`) | **5 / 5** (`15.0`) | `openFDA` API verified unauthenticated; `.venv` + `Qwen3.5-0.8B` verified at `7.8–9.1 tok/s`; `15` probes built; ~73 hours left to `2026-12-17 23:59 IST`. |
| **TOTAL SCORE** | **100** | **92.6 / 100** | **83.0 / 100** | **61.0 / 100** | **Winner: F1 (`92.6`)** · **Fallback: F2 (`83.0`)** · **Rejected: F3 (`61.0`)** |

### Weight-Sensitivity Check
If we shift weights heavily toward technical differentiation (`Distinct capability: 30`, `Adaptation opportunity: 28`, `Consequence: 8`, `Data quality: 13`, `Demo: 8`, `On-time release: 13`):
- **F1**: `(4/5)*30 + (5/5)*28 + (5/5)*8 + (4/5)*13 + (5/5)*8 + (5/5)*13 = 24.0 + 28.0 + 8.0 + 10.4 + 8.0 + 13.0 = 91.4 / 100`
- **F2**: `(5/5)*30 + (5/5)*28 + (3/5)*8 + (3/5)*13 + (4/5)*8 + (4/5)*13 = 30.0 + 28.0 + 4.8 + 7.8 + 6.4 + 10.4 = 87.4 / 100`
**Result**: **F1 remains #1 (`91.4` vs `87.4`)** across reasonable weight perturbations.

---

## 4. Decision, Commitments & USP

- **Winner**: **F1 — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver** (`openFDA` CC0 + `Qwen/Qwen3.5-0.8B`)
- **Fallback**: **F2 — Darwin Core Biodiversity Field-Note Qualifier-Preserving Normalizer** (`GBIF CC0/CC-BY` + `Qwen/Qwen3.5-0.8B`)
- **Rejected**: **F3 — FDA FALCPA/FASTER 2025 Food Allergen Auditor** (killed by `93.3%` 20-line regex baseline)

### One-Paragraph Decision
We commit to **F1 (FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver)** as our primary entry, with **F2 (Darwin Core Qualifier-Preserving Normalizer)** held as our prepared fallback and **F3** retired. Live discovery probes (`n=15` per finalist) showed that F3 is trivially solved by a 20-line regex (`93.3%` accuracy, `100%` counterfactual pairs), whereas F1 defeats both regex threshold rules (`46.7%`, `0/3` rare exceptions, `0/3` counterfactual pairs) and zero-shot `Qwen/Qwen3.5-0.8B` (`6.7%`, collapsing `15/15` predictions into `"MONITOR"`). Backed by unlimited CC0 `openFDA` drug labels, zero Hugging Face renal-dosing models, universal clinical urgency, and a sub-2GB local footprint on RTX 3050 6GB, F1 offers the highest credible adaptation delta (`+60` to `+80` pp target) and cleanest judge-verifiable demo before `2026-12-17 23:59 IST`.

### Strongest Objection & Evidence-Backed Response
- **Strongest Objection**: *"If the FDA SPL excerpt is already in the prompt, can't a frontier model (or a slightly bigger prompt with few-shot examples on Qwen3.5-0.8B) solve this without fine-tuning—and isn't clinical dosing unsafe for a 0.8B model?"*
- **Response**: First, the product is strictly framed as a **pharmacist/CDS auditing & decision-support research tool** requiring grounded verbatim evidence spans (`verbatim_evidence_span`) and deterministic `NEED_INFO` abstention—never autonomous prescribing. Second, zero-shot `Qwen/Qwen3.5-0.8B` with explicit enum & `NEED_INFO` instructions collapsed `15/15` predictions to `"MONITOR"` (`6.7%` accuracy), and clinical CDS often must run **locally/on-premise without sending PHI to cloud APIs** (`1.44 GB` BF16 VRAM). We will directly test a **few-shot prompted `Qwen/Qwen3.5-0.8B` baseline** alongside our deterministic rule baseline on the exact same frozen split in Stage 5 to prove SFT's causal contribution.

### Kill Condition & Last Safe Pivot Time
- **Kill Condition**: Pivot to **F2** if (a) openFDA SPL extraction cannot cleanly produce `>= 1,000` leak-free, independently verified `generic_name`-split rows with `< 5%` label noise, OR (b) our Stage 6 Adaption SFT pilot fails to beat both the rule baseline and few-shot `Qwen/Qwen3.5-0.8B` by `>= +15` percentage points on validation counterfactual pairs & rare exceptions.
- **Last Safe Pivot Time**: **`2026-12-15 20:00 IST`** (46 hours before our `2026-12-17 17:59 IST` 6-hour-early target).

### One-Sentence USP
> *"For ambulatory care pharmacists and local clinical CDS builders, our fine-tuned 0.8B offline model converts messy FDA drug-label renal/hepatic/CYP sections and patient snapshots into strict, evidence-grounded dosing decisions (`STANDARD`, `DOSE_REDUCE`, `CONTRAINDICATED`, `MONITOR`, or targeted `NEED_INFO` lab requests), reversing `0%` counterfactual boundary/interaction accuracy on regex and base `Qwen/Qwen3.5-0.8B` into verified threshold sensitivity."*

### Skeptical Judge Dismissal & Decisive Settling Experiment
- **Skeptical Judge Dismissal**: *"This is just reading a 200-word drug label paragraph—any decent few-shot prompt on a small LLM or a slightly smarter regex extractor could match your fine-tuned 0.8B model without training."*
- **Decisive Settling Experiment**: Freeze a **brand-new, ingredient-disjoint blind test set** (`generic_name` never seen in train/val, `n >= 150` including `>= 30` minimal counterfactual boundary/CYP pairs and `>= 25` missing-lab `NEED_INFO` cases), and evaluate **4 matched conditions** under identical excerpts and strict scorer: (1) expanded regex/rule extractor, (2) well-tuned few-shot `Qwen/Qwen3.5-0.8B` base, (3) Adaption-trained `Qwen/Qwen3.5-0.8B` LoRA, and (4) complete app (model + deterministic evidence-span & schema verifier). If Condition (3) beats (1) and (2) cleanly on **Counterfactual Pair Flip Accuracy** and **`NEED_INFO` Calibration** on unseen generic drugs, the objection is settled empirically.
