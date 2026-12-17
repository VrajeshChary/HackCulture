# LabelDose Annotation Guidelines (`v1.0`)

**Scope**: Clinical decision-support (CDS) dosing exception resolution from FDA Structured Product Labeling (SPL) excerpts (`openFDA` CC0 1.0 / `NIH DailyMed` Public Domain).  
**Last Updated**: `2026-12-14` (`label_verifier_version = "labeldose-verifier-v1.0"`)

---

## 1. Decision Taxonomy (`DecisionEnum`)

Every row maps an `(spl_excerpt, patient_snapshot)` pair to exactly one of five mutually exclusive decisions:

1. **`CONTRAINDICATED`**  
   - **Definition**: The SPL excerpt explicitly states the drug is contraindicated, "should not be used", "avoid coadministration", "do not administer", or "not recommended" as a hard prohibition in the patient's clinical state (renal threshold, Child-Pugh hepatic class, concomitant CYP/P-gp inhibitor or inducer, or combined renal+drug condition).  
   - **`adjusted_dose`**: MUST be `null`.  
   - **`follow_up_question`**: MUST be `null`.

2. **`DOSE_REDUCE`**  
   - **Definition**: The patient's renal function (`CrCl`/`eGFR`/`CLcr`/`SCr`), hepatic status (`Child-Pugh`), multi-criteria score, or concomitant CYP/P-gp drug requires a lower starting/maintenance dose, extended interval, or capped maximum dose explicitly stated in `spl_excerpt`.  
   - **`adjusted_dose`**: MUST be a non-empty string matching the label's adjusted regimen (e.g., `"75 mg twice daily"`, `"50 mg every other day"`, `"reduce dose by 50% to 10 mg once daily"`).  
   - **`follow_up_question`**: MUST be `null`.

3. **`MONITOR`**  
   - **Definition**: The SPL excerpt states that **no dosage adjustment is required** for the patient's mild/moderate impairment or co-medication, **but** explicitly instructs heightened clinical/laboratory monitoring, caution, or benefit-risk reassessment (e.g., `"no dosage adjustment is necessary; monitor renal function closely"` or `"use with caution in moderate hepatic impairment"`).  
   - **`adjusted_dose`**: Optional string (e.g., standard regimen with monitoring note) or `null`.  
   - **`follow_up_question`**: MUST be `null`.

4. **`STANDARD`**  
   - **Definition**: All decisive criteria mentioned in `spl_excerpt` are satisfied within normal/standard thresholds (e.g., `CrCl >= 60 mL/min`, normal hepatic function, no interacting CYP/P-gp co-medications, or fewer than the required threshold of risk criteria), so the standard adult starting/maintenance regimen applies.  
   - **`adjusted_dose`**: MUST be a non-empty string stating the standard adult regimen from `spl_excerpt`.  
   - **`follow_up_question`**: MUST be `null`.

5. **`NEED_INFO`**  
   - **Definition**: A decisive parameter explicitly required by `spl_excerpt` (`CrCl`, `eGFR`, `SCr`, `Child-Pugh`, `body weight`, `age`, or concomitant `CYP/P-gp` inhibitor status) is missing, omitted, or marked `pending`/`unknown`/`not provided`, **AND** plausible values of that missing parameter map to **>= 2 different decisions** among `{STANDARD, DOSE_REDUCE, CONTRAINDICATED, MONITOR}`.  
   - **`adjusted_dose`**: MUST be `null`.  
   - **`follow_up_question`**: MUST be a single concise question ending with `?` naming the decisive missing parameter (e.g., `"What is the patient's current creatinine clearance (CrCl in mL/min)?"`).

---

## 2. Precedence & Boundary Rules

### 2.1 Strict Decision Precedence
When multiple rules in `spl_excerpt` apply simultaneously to a patient:
`CONTRAINDICATED` > `DOSE_REDUCE` > `MONITOR` > `STANDARD`.

- *Example (Precedence Override)*: A patient has moderate renal impairment (`CrCl 45 mL/min`, which alone would be `MONITOR` or `STANDARD`) **AND** is taking a strong CYP3A4/P-gp inhibitor that makes renal impairment + inhibitor `CONTRAINDICATED` -> Label is **`CONTRAINDICATED`**, NOT `MONITOR`.

### 2.2 Open vs. Closed Inequality Boundaries
Boundary inequalities must be read strictly as written in the SPL:
- `CrCl > 30 mL/min` vs `CrCl 15 to 30 mL/min`:
  - `CrCl = 30.0 mL/min` satisfies `15 to 30` (NOT `> 30`).
  - `CrCl = 30.1` or `31 mL/min` satisfies `> 30`.
- `eGFR < 30` vs `eGFR 30 to 45`:
  - `eGFR = 29` satisfies `< 30`; `eGFR = 30` satisfies `30 to 45`.
- `>= 95 mL/min` vs `> 95 mL/min`:
  - If label specifies `CrCl > 95 mL/min` contraindicated, `CrCl = 95` is NOT `> 95`, whereas `CrCl = 96` IS `> 95`.

### 2.3 Multi-Criteria Rules & Non-Ambiguous Missing Labs
Do **NOT** assign `NEED_INFO` if known parameters already uniquely determine the decision regardless of the missing parameter:
- *Non-Ambiguity Example 1*: A patient is already taking a **contraindicated** strong CYP3A4 inhibitor (`ritonavir`) -> decision is `CONTRAINDICATED` even if `SCr` is omitted.
- *Non-Ambiguity Example 2*: A 2-of-3 rule (`age >= 80`, `weight <= 60 kg`, `SCr >= 1.5 mg/dL`) where the patient is `83 years old` and weighs `55 kg` already satisfies 2 criteria -> `DOSE_REDUCE`, even without `SCr`.
- *Ambiguity Example*: Same 2-of-3 rule with `age 81` and `weight 68 kg` (1 criterion met) and `SCr pending` -> `SCr >= 1.5` gives `DOSE_REDUCE` while `SCr < 1.5` gives `STANDARD` -> **`NEED_INFO`**.

---

## 3. Canonical CYP / P-gp Inhibitor & Inducer Reference

Common clinical co-medications referenced in FDA SPL excerpts:
- **Strong CYP3A4 inhibitors**: `clarithromycin`, `itraconazole`, `ketoconazole`, `voriconazole`, `posaconazole`, `ritonavir`, `nirmatrelvir/ritonavir (Paxlovid)`, `cobicistat`, `nefazodone`.
- **Moderate CYP3A4 inhibitors**: `diltiazem`, `verapamil`, `erythromycin`, `fluconazole`, `dronedarone`.
- **Strong CYP2D6 inhibitors**: `fluoxetine`, `paroxetine`, `bupropion`, `quinidine`, `terbinafine`.
- **Strong CYP2C19 inhibitors**: `fluconazole`, `fluvoxamine`, `omeprazole`/`esomeprazole` (for clopidogrel activation), `voriconazole`.
- **P-gp inhibitors**: `dronedarone`, `ketoconazole`, `cyclosporine`, `verapamil`, `amiodarone`, `quinidine`, `ritonavir`, `clarithromycin`.
- **Strong CYP3A4 / P-gp inducers**: `rifampin`, `carbamazepine`, `phenytoin`, `phenobarbital`, `St. John's wort`.

*Negated / Historical Co-medications*: `"no CYP3A4 inhibitors"`, `"stopped clarithromycin 2 weeks ago"`, `"not taking ketoconazole"` MUST be treated as **absent**, NEVER triggered by naive keyword matching.

---

## 4. `verbatim_evidence_span` Selection Rules

1. Length MUST be `12 <= len(span) <= 500` characters.
2. MUST be an **exact verbatim substring** of `spl_excerpt` (case-sensitive character-for-character match preferred and enforced in all gold splits).
3. Select the minimal decisive sentence(s) or table row establishing the decision:
   - For `STANDARD`: standard adult dosing line and/or normal renal tier.
   - For `DOSE_REDUCE`: exact threshold + adjusted dose line.
   - For `CONTRAINDICATED`: exact contraindication / avoid clause.
   - For `MONITOR`: exact `"no adjustment required ... monitor"` / `"caution"` clause.
   - For `NEED_INFO`: the label sentence establishing why the missing parameter governs dosing/contraindication.

---

## 5. Positive & Negative Annotation Examples

### Positive Example (Counterfactual Boundary Flip)
- **Excerpt**: `"2.2 Renal Impairment: CrCl >= 50 mL/min: 500 mg twice daily. CrCl 30 to 49 mL/min: 250 mg twice daily. CrCl < 30 mL/min: contraindicated."`
- **Patient A**: `"64yo male, CrCl 52 mL/min, normal hepatic function, no interacting drugs."` -> `STANDARD`, `adjusted_dose="500 mg twice daily"`, `follow_up_question=null`, `verbatim_evidence_span="CrCl >= 50 mL/min: 500 mg twice daily."`
- **Patient B**: `"64yo male, CrCl 47 mL/min, normal hepatic function, no interacting drugs."` -> `DOSE_REDUCE`, `adjusted_dose="250 mg twice daily"`, `follow_up_question=null`, `verbatim_evidence_span="CrCl 30 to 49 mL/min: 250 mg twice daily."`

### Negative Counterexample (Common Error to Reject)
- **Error**: Predicting `MONITOR` whenever `spl_excerpt` mentions `"monitor renal function"` anywhere in the paragraph, even when the patient has `CrCl 22 mL/min` and an explicit `CONTRAINDICATED` or `DOSE_REDUCE` tier applies.
- **Error**: Returning `adjusted_dose: "250 mg"` without frequency when the label says `"250 mg every 12 hours"`.
- **Error**: Paraphrasing `verbatim_evidence_span` instead of copying verbatim from `spl_excerpt`.

---

## 6. Independent Verification & Disputed Case Protocol

1. **Leakage Exclusion**: Reject any record whose `source_id` is in `discovery_probes/probe_source_ids.json` or whose `generic_root` matches any of the 8 F1 probe roots (`metformin`, `gabapentin`, `rivaroxaban`, `dabigatran`, `colchicine`, `apixaban`, `simvastatin`, `allopurinol`).
2. **Evaluation Independence**: All `showcase` (`100%`) and `sealed_test` (`unseen_drug_class` and `stress_counterfactual`, and overall `sealed_test`) annotations must be verified directly against the raw openFDA SPL text with natural clinical-vignette `patient_snapshot` phrasing, independent of the `train` template synthesizer.
3. **Audit & Dispute Resolution**: A stratified sample of `>= 50` rows across `val`, `showcase`, and `sealed_test` is audited in `data/manifests/audit_report.json`. Any disputed `showcase` or `sealed_test` row is corrected or replaced until unresolved disputes = `0` and verified label noise `< 5.0%`.
