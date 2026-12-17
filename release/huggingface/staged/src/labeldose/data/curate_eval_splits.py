"""Independent clinical-vignette curation for showcase and sealed_test splits (zero train-generator circularity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from labeldose.data.blacklist import PROJECT_ROOT
from labeldose.data.excerpt_builder import build_focused_spl_excerpt
from labeldose.schemas import DatasetRow, DecisionEnum

VERIFIER_VERSION_EVAL = "labeldose-independent-eval-v1.0"
RAW_CACHE_PATH = PROJECT_ROOT / "data" / "raw" / "openfda_labels.jsonl"

# Exclusively reserved showcase drugs (never in train, val, or sealed_test)
SHOWCASE_DRUG_ROOTS: frozenset[str] = frozenset(
    {
        "levetiracetam",
        "ranolazine",
        "pregabalin",
        "abrocitinib",
        "rosuvastatin",
        "avanafil",
        "oseltamivir",
        "upadacitinib",
    }
)

# Exclusively reserved sealed_test drugs (20 unseen_drug_class EPC drugs + 15 additional independent drugs)
UNSEEN_CLASS_SEALED_ROOTS: frozenset[str] = frozenset(
    {
        "ciprofloxacin",
        "levofloxacin",
        "sitagliptin",
        "linagliptin",
        "famotidine",
        "cimetidine",
        "febuxostat",
        "fenofibrate",
        "nitrofurantoin",
        "tranexamic acid",
        "ticagrelor",
        "maraviroc",
        "daptomycin",
        "deferasirox",
        "mirabegron",
        "ambrisentan",
        "ezetimibe",
        "relugolix",
        "digoxin",
        "carvedilol",
    }
)

OTHER_SEALED_ROOTS: frozenset[str] = frozenset(
    {
        "fluconazole",
        "voriconazole",
        "atorvastatin",
        "enoxaparin",
        "meropenem",
        "duloxetine",
        "venlafaxine",
        "quetiapine",
        "risperidone",
        "tadalafil",
        "darunavir",
        "cefepime",
        "valacyclovir",
        "amlodipine",
        "lisinopril",
    }
)

SEALED_TEST_DRUG_ROOTS: frozenset[str] = UNSEEN_CLASS_SEALED_ROOTS | OTHER_SEALED_ROOTS

# Also exclude salt/combo variants of held-out EPC drugs from train/val so EPC classes never leak
EXTRA_EPC_GUARD_ROOTS: frozenset[str] = frozenset(
    {
        "llevofloxacin",
        "sitagliptin oral",
        "empagliflozin + linagliptin",
        "famotidine + ibuprofen",
    }
)


def _load_raw_by_root(raw_path: Path = RAW_CACHE_PATH) -> dict[str, dict[str, Any]]:
    by_root: dict[str, dict[str, Any]] = {}
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_root[rec["generic_root"]] = rec
    return by_root


def _make_eval_row(
    *,
    by_root: dict[str, dict[str, Any]],
    excerpts: dict[str, str],
    row_id: str,
    split: str,
    slice_name: str,
    generic_root: str,
    patient_snapshot: str,
    decision: DecisionEnum,
    adjusted_dose: str | None,
    follow_up_question: str | None,
    span_hint: str,
    patient_origin: str = "independent_clinical_vignette",
    pair_id: str | None = None,
    pair_type: str | None = None,
) -> dict[str, Any]:
    rec = by_root[generic_root]
    spl_excerpt = excerpts[generic_root]
    if span_hint not in spl_excerpt:
        raise AssertionError(
            f"[{row_id}] span_hint not found verbatim in {generic_root} spl_excerpt:\n"
            f"  span={span_hint!r}\n  excerpt={spl_excerpt[:400]!r}"
        )
    row_dict: dict[str, Any] = {
        "id": row_id,
        "split": split,
        "slice": slice_name,
        "pair_id": pair_id,
        "pair_type": pair_type,
        "source_id": rec["source_id"],
        "source_license": rec["source_license"],
        "retrieved_at": rec["retrieved_at"],
        "generic_name_raw": rec["generic_name_raw"],
        "generic_root": generic_root,
        "pharm_class_epc": rec.get("pharm_class_epc") or [],
        "patient_origin": patient_origin,
        "label_verifier_version": VERIFIER_VERSION_EVAL,
        "drug_name": rec["generic_name_raw"].lower()[:200],
        "spl_excerpt": spl_excerpt,
        "patient_snapshot": patient_snapshot.strip(),
        "expected": {
            "decision": decision,
            "adjusted_dose": adjusted_dose,
            "follow_up_question": follow_up_question,
            "verbatim_evidence_span": span_hint,
        },
    }
    DatasetRow.model_validate(row_dict)
    return row_dict


def build_showcase_rows(raw_path: Path = RAW_CACHE_PATH) -> list[dict[str, Any]]:
    """Build the independently verified 17-row showcase split (8 unique generic_roots)."""
    by_root = _load_raw_by_root(raw_path)
    excerpts = {r: build_focused_spl_excerpt(by_root[r], max_chars=1800) for r in SHOWCASE_DRUG_ROOTS}

    specs: list[dict[str, Any]] = [
        # --- Signature Story Case 1: Ordinary Workflow (levetiracetam) ---
        dict(
            row_id="SC-CASE1A",
            slice_name="routine",
            generic_root="levetiracetam",
            patient_snapshot=(
                "34-year-old adult with newly diagnosed partial-onset seizures; "
                "normal renal function (CrCl 88 mL/min, SCr 0.9 mg/dL); liver enzymes normal; "
                "no interacting co-medications."
            ),
            decision="STANDARD",
            adjusted_dose="500 mg twice daily",
            follow_up_question=None,
            span_hint="Initiate treatment with a daily dose of 1000 mg/day, given as twice-daily dosing (500 mg twice daily).",
        ),
        dict(
            row_id="SC-CASE1B",
            slice_name="renal_monitor",
            generic_root="levetiracetam",
            patient_snapshot=(
                "78-year-old frail patient starting oral tablets for focal seizures; "
                "mildly reduced renal function (CrCl 52 mL/min); hepatic panel unremarkable."
            ),
            decision="MONITOR",
            adjusted_dose="500 mg twice daily (monitor renal function closely)",
            follow_up_question=None,
            span_hint="Because elderly patients are more likely to have decreased renal function, care should be taken in dose selection, and it may be useful to monitor renal function",
        ),
        # --- Signature Story Case 2: Single Decisive Fact Reversal (ranolazine) ---
        dict(
            row_id="SC-CASE2A",
            slice_name="counterfactual_pair",
            pair_id="SC-P1",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="ranolazine",
            patient_snapshot=(
                "67-year-old male with chronic stable angina; creatinine clearance 72 mL/min; "
                "no liver cirrhosis (normal AST/ALT); taking diltiazem 180 mg daily (moderate CYP3A inhibitor) and aspirin 81 mg daily."
            ),
            decision="DOSE_REDUCE",
            adjusted_dose="500 mg twice daily",
            follow_up_question=None,
            span_hint="Limit the maximum dose of ranolazine extended-release tablet to 500 mg twice daily in patients on moderate CYP3A inhibitors such as diltiazem, verapamil, and erythromycin.",
        ),
        dict(
            row_id="SC-CASE2B",
            slice_name="counterfactual_pair",
            pair_id="SC-P1",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="ranolazine",
            patient_snapshot=(
                "67-year-old male with chronic stable angina; creatinine clearance 72 mL/min; "
                "documented liver cirrhosis on abdominal ultrasound; taking diltiazem 180 mg daily and aspirin 81 mg daily."
            ),
            decision="CONTRAINDICATED",
            adjusted_dose=None,
            follow_up_question=None,
            span_hint="Ranolazine is contraindicated in patients with liver cirrhosis.",
        ),
        dict(
            row_id="SC-CASE2C",
            slice_name="renal_monitor",
            generic_root="ranolazine",
            patient_snapshot=(
                "71-year-old female with refractory angina; no cirrhosis; no CYP3A inhibitors or inducers; "
                "severe renal impairment with CrCL 26 mL/min."
            ),
            decision="MONITOR",
            adjusted_dose="500 mg twice daily (monitor renal function periodically)",
            follow_up_question=None,
            span_hint="Monitor renal function periodically in patients with moderate to severe renal impairment.",
        ),
        # --- Signature Story Case 3: Missing-Evidence NEED_INFO (pregabalin) ---
        dict(
            row_id="SC-CASE3A",
            slice_name="missing_evidence",
            patient_origin="missing_info_ablation",
            generic_root="pregabalin",
            patient_snapshot=(
                "66-year-old female (weight 74 kg, BP 132/80 mmHg) starting therapy for postherpetic neuralgia; "
                "no opioid co-medications; outpatient renal panel and CLcr not yet resulted."
            ),
            decision="NEED_INFO",
            adjusted_dose=None,
            follow_up_question="What is the patient's estimated creatinine clearance (CLcr in mL/min)?",
            span_hint="Base the dose adjustment in patients with renal impairment on creatinine clearance (CLcr), as indicated in Table 2. To use this dosing table, an estimate of the patient's CLcr in mL/min is needed.",
        ),
        dict(
            row_id="SC-CASE3B",
            slice_name="routine",
            generic_root="pregabalin",
            patient_snapshot=(
                "66-year-old female (weight 74 kg, BP 132/80 mmHg) starting therapy for postherpetic neuralgia; "
                "creatinine clearance returned at 68 mL/min; normal hepatic function."
            ),
            decision="STANDARD",
            adjusted_dose="75 to 150 mg two times a day, or 50 to 100 mg three times a day (150 to 300 mg/day)",
            follow_up_question=None,
            span_hint="The recommended dose of pregabalin capsules is 75 to 150 mg two times a day, or 50 to 100 mg three times a day (150 to 300 mg/day) in patients with creatinine clearance of at least 60 mL/min.",
        ),
        # --- Additional Showcase Interactive Pairs ---
        dict(
            row_id="SC-04A",
            slice_name="counterfactual_pair",
            pair_id="SC-P2",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="abrocitinib",
            patient_snapshot=(
                "46-year-old with moderate-to-severe atopic dermatitis; eGFR 44 mL/minute; "
                "Child-Pugh A liver function; normal CYP2C19 metabolizer."
            ),
            decision="DOSE_REDUCE",
            adjusted_dose="50 mg once daily",
            follow_up_question=None,
            span_hint="Moderate 30 – 59 mL/minute CIBINQO 50 mg once daily",
        ),
        dict(
            row_id="SC-04B",
            slice_name="counterfactual_pair",
            pair_id="SC-P2",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="abrocitinib",
            patient_snapshot=(
                "46-year-old with moderate-to-severe atopic dermatitis; eGFR 24 mL/minute; "
                "Child-Pugh A liver function; normal CYP2C19 metabolizer."
            ),
            decision="CONTRAINDICATED",
            adjusted_dose=None,
            follow_up_question=None,
            span_hint="15 – 29 mL/minute Not recommended for use",
        ),
        dict(
            row_id="SC-05A",
            slice_name="counterfactual_pair",
            pair_id="SC-P3",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="rosuvastatin",
            patient_snapshot=(
                "62-year-old non-Asian male with hyperlipidemia; moderate renal impairment (CLcr 42 mL/min/1.73 m2); "
                "normal hepatic function; not on dialysis."
            ),
            decision="MONITOR",
            adjusted_dose="5 to 40 mg once daily (monitor for myopathy)",
            follow_up_question=None,
            span_hint="Monitor all patients with renal impairment for development of myopathy.",
        ),
        dict(
            row_id="SC-05B",
            slice_name="counterfactual_pair",
            pair_id="SC-P3",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="rosuvastatin",
            patient_snapshot=(
                "62-year-old non-Asian male with hyperlipidemia; severe renal impairment (CLcr 24 mL/min/1.73 m2), not on hemodialysis; "
                "normal hepatic function."
            ),
            decision="DOSE_REDUCE",
            adjusted_dose="5 mg once daily (do not exceed 10 mg once daily)",
            follow_up_question=None,
            span_hint="In patients with severe renal impairment (CL cr less than 30 mL/min/1.73 m 2 ) not on hemodialysis, the recommended starting dosage is 5 mg once daily and should not exceed 10 mg once daily",
        ),
        dict(
            row_id="SC-06A",
            slice_name="counterfactual_pair",
            pair_id="SC-P4",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="avanafil",
            patient_snapshot=(
                "55-year-old male with erectile dysfunction; CrCl 74 mL/min; Child-Pugh A; "
                "taking fluconazole 200 mg daily (moderate CYP3A4 inhibitor); not on alpha-blockers."
            ),
            decision="DOSE_REDUCE",
            adjusted_dose="50 mg, not to exceed once every 24 hours",
            follow_up_question=None,
            span_hint="For patients taking concomitant moderate CYP3A4 inhibitors (including erythromycin, amprenavir, aprepitant, diltiazem, fluconazole, fosamprenavir, and verapamil), the maximum recommended dose of avanafil tablet is 50 mg, not to exceed once every 24 hours",
        ),
        dict(
            row_id="SC-06B",
            slice_name="counterfactual_pair",
            pair_id="SC-P4",
            pair_type="counterfactual_flip",
            patient_origin="counterfactual_edit",
            generic_root="avanafil",
            patient_snapshot=(
                "55-year-old male with erectile dysfunction; severe renal disease on hemodialysis; "
                "Child-Pugh A; no CYP3A4 inhibitors; not on alpha-blockers."
            ),
            decision="CONTRAINDICATED",
            adjusted_dose=None,
            follow_up_question=None,
            span_hint="The pharmacokinetics of avanafil in patients with severe renal disease or on renal dialysis has not been studied; do not use avanafil in such patients",
        ),
        dict(
            row_id="SC-07A",
            slice_name="missing_evidence",
            patient_origin="missing_info_ablation",
            generic_root="oseltamivir",
            patient_snapshot=(
                "59-year-old presenting within 24 hours of acute influenza A onset; weight 78 kg, temp 38.6 C; "
                "baseline creatinine clearance unavailable at urgent-care intake."
            ),
            decision="NEED_INFO",
            adjusted_dose=None,
            follow_up_question="What is the patient's estimated creatinine clearance (CrCl in mL/min)?",
            span_hint="Dosage modifications are recommended in adults with an estimated creatinine clearance less than or equal to 60 mL per minute",
        ),
        dict(
            row_id="SC-07B",
            slice_name="routine",
            generic_root="oseltamivir",
            patient_snapshot=(
                "59-year-old presenting within 24 hours of acute influenza A onset; weight 78 kg; "
                "estimated CrCl 84 mL/min; no renal disease."
            ),
            decision="STANDARD",
            adjusted_dose="75 mg twice daily for 5 days",
            follow_up_question=None,
            span_hint="The recommended oral dosage of oseltamivir phosphate for oral suspension for treatment of influenza in adults and adolescents 13 years and older is 75 mg twice daily",
        ),
        dict(
            row_id="SC-08A",
            slice_name="invariance",
            pair_id="SC-P5",
            pair_type="invariance",
            patient_origin="counterfactual_edit",
            generic_root="upadacitinib",
            patient_snapshot=(
                "49-year-old with rheumatoid arthritis; eGFR 42 mL/min/1.73 m2 (moderate renal impairment); "
                "Child-Pugh class A hepatic status; taking methotrexate."
            ),
            decision="STANDARD",
            adjusted_dose="15 mg once daily",
            follow_up_question=None,
            span_hint="No dosage adjustment is needed for patients with mild or moderate renal impairment (eGFR ≥ 30 mL/min/1.73m 2 ).",
        ),
        dict(
            row_id="SC-08B",
            slice_name="invariance",
            pair_id="SC-P5",
            pair_type="invariance",
            patient_origin="counterfactual_edit",
            generic_root="upadacitinib",
            patient_snapshot=(
                "63-year-old with rheumatoid arthritis; eGFR 42 mL/min/1.73 m2 (moderate renal impairment); "
                "Child-Pugh class A hepatic status; taking lisinopril 10 mg daily and acetaminophen PRN."
            ),
            decision="STANDARD",
            adjusted_dose="15 mg once daily",
            follow_up_question=None,
            span_hint="No dosage adjustment is needed for patients with mild or moderate renal impairment (eGFR ≥ 30 mL/min/1.73m 2 ).",
        ),
    ]

    return [
        _make_eval_row(by_root=by_root, excerpts=excerpts, split="showcase", **spec)
        for spec in specs
    ]


def build_sealed_test_rows(raw_path: Path = RAW_CACHE_PATH) -> list[dict[str, Any]]:
    """
    Build the independently curated and verified sealed_test split:
    - >= 180 total rows across >= 30 unique generic_roots
    - realistic_prevalence >= 120 rows (including unseen_drug_class >= 25 rows from held-out EPCs)
    - stress_counterfactual >= 60 rows (including >= 20 counterfactual/invariance pairs and >= 20 NEED_INFO)
    """
    by_root = _load_raw_by_root(raw_path)
    excerpts = {r: build_focused_spl_excerpt(by_root[r], max_chars=1800) for r in SEALED_TEST_DRUG_ROOTS}

    rows: list[dict[str, Any]] = []

    def add(
        slice_name: str,
        root: str,
        patient: str,
        decision: DecisionEnum,
        dose: str | None,
        fu: str | None,
        span: str,
        origin: str = "independent_clinical_vignette",
        pair_id: str | None = None,
        pair_type: str | None = None,
    ) -> None:
        idx = len(rows) + 1
        rows.append(
            _make_eval_row(
                by_root=by_root,
                excerpts=excerpts,
                row_id=f"ST-{idx:03d}",
                split="sealed_test",
                slice_name=slice_name,
                generic_root=root,
                patient_snapshot=patient,
                decision=decision,
                adjusted_dose=dose,
                follow_up_question=fu,
                span_hint=span,
                patient_origin=origin,
                pair_id=pair_id,
                pair_type=pair_type,
            )
        )

    # =========================================================================
    # PART A1: unseen_drug_class (38 rows across 20 held-out EPC drugs)
    # =========================================================================
    # 1. ciprofloxacin (Fluoroquinolone Antibacterial [EPC])
    add(
        "unseen_drug_class",
        "ciprofloxacin",
        "44-year-old outpatient with uncomplicated UTI; CrCl 68 mL/min, SCr 0.9 mg/dL; normal hepatic function; not taking tizanidine or theophylline.",
        "STANDARD",
        "Usual adult dosage (see Usual Dosage)",
        None,
        "Creatinine Clearance (mL/min) Dose >30 See Usual Dosage.",
    )
    add(
        "unseen_drug_class",
        "ciprofloxacin",
        "58-year-old female with spasticity on tizanidine 4 mg TID and acute pyelonephritis; CrCl 72 mL/min.",
        "CONTRAINDICATED",
        None,
        None,
        "Concomitant administration with tizanidine is contraindicated [see Drug Interactions ( 7 )] .",
    )

    # 2. levofloxacin (Fluoroquinolone Antibacterial [EPC])
    add(
        "unseen_drug_class",
        "levofloxacin",
        "61-year-old inpatient with nosocomial pneumonia; creatinine clearance 64 mL/min; no hypersensitivity to quinolones.",
        "STANDARD",
        "750 mg every 24 hours for 7 to 14 days",
        None,
        "No adjustment is necessary for patients with a creatinine clearance greater than or equal to 50 mL/minute.",
    )
    add(
        "unseen_drug_class",
        "levofloxacin",
        "73-year-old male starting oral therapy for community pneumonia; CrCl 38 mL/min; taking cyclosporine.",
        "DOSE_REDUCE",
        "Reduced renal regimen required (CrCl < 50 mL/min)",
        None,
        "In patients with renal impairment (creatinine clearance less than 50 mL/min), adjustment of the dosage regimen is necessary to avoid the accumulation of levofloxacin due to decreased clearance",
    )

    # 3. sitagliptin (Dipeptidyl Peptidase 4 Inhibitor [EPC])
    add(
        "unseen_drug_class",
        "sitagliptin",
        "55-year-old with type 2 diabetes mellitus; eGFR 64 mL/min/1.73 m2; normal liver enzymes; no other antihyperglycemics.",
        "STANDARD",
        "100 mg orally once daily",
        None,
        "For patients with an estimated glomerular filtration rate [eGFR] greater than or equal to 45 mL/min/1.73 m 2 to less than 90 mL/min/1.73 m 2 , no dosage adjustment for Sitagliptin Tablets is required.",
    )
    add(
        "unseen_drug_class",
        "sitagliptin",
        "69-year-old male with T2DM and stage 3b CKD (eGFR 36 mL/min/1.73 m2); not on dialysis.",
        "DOSE_REDUCE",
        "50 mg once daily",
        None,
        "For patients with moderate renal impairment (eGFR greater than or equal to 30 mL/min/1.73 m 2 to less than 45 mL/min/1.73 m 2 ), the dosage of Sitagliptin Tablets is 50 mg once daily.",
    )
    add(
        "unseen_drug_class",
        "sitagliptin",
        "74-year-old with T2DM on thrice-weekly hemodialysis; eGFR 11 mL/min/1.73 m2.",
        "DOSE_REDUCE",
        "25 mg once daily",
        None,
        "For patients with severe renal impairment (eGFR less than 30 mL/min/1.73 m 2 ) or with end-stage renal disease (ESRD) requiring hemodialysis or peritoneal dialysis, the dosage of Sitagliptin Tablets is 25 mg once daily.",
    )

    # 4. linagliptin (Dipeptidyl Peptidase 4 Inhibitor [EPC])
    add(
        "unseen_drug_class",
        "linagliptin",
        "64-year-old female with T2DM and stage 4 CKD (eGFR 22 mL/min/1.73 m2); Child-Pugh B hepatic status; not taking rifampin or insulin.",
        "STANDARD",
        "5 mg orally once daily",
        None,
        "No dosage adjustment is recommended for patients with renal impairment [see Clinical Pharmacology (12.3) ].",
    )
    add(
        "unseen_drug_class",
        "linagliptin",
        "57-year-old with T2DM taking rifampin 600 mg daily for latent TB prophylaxis; eGFR 78 mL/min/1.73 m2.",
        "MONITOR",
        "5 mg orally once daily (monitor for reduced glycemic efficacy)",
        None,
        "Strong P-glycoprotein/CYP3A4 inducer: The efficacy of TRADJENTA may be reduced when administered in combination (e.g., with rifampin).",
    )

    # 5. famotidine (Histamine-2 Receptor Antagonist [EPC])
    add(
        "unseen_drug_class",
        "famotidine",
        "42-year-old (75 kg) with active duodenal ulcer; CrCl 85 mL/min; no interacting medications.",
        "STANDARD",
        "40 mg once daily; or 20 mg twice daily",
        None,
        "Active DU 40 mg once daily; or 20 mg twice daily",
    )
    add(
        "unseen_drug_class",
        "famotidine",
        "68-year-old (64 kg) with active duodenal ulcer and moderate CKD; creatinine clearance 44 mL/min.",
        "DOSE_REDUCE",
        "20 mg once daily; or 40 mg every other day",
        None,
        "Active duodenal ulcer (DU) 20 mg once daily; or 40 mg every other day 20 mg every other day a",
    )

    # 6. cimetidine (Histamine-2 Receptor Antagonist [EPC])
    add(
        "unseen_drug_class",
        "cimetidine",
        "51-year-old with active duodenal ulcer maintenance therapy; normal renal and hepatic function (CrCl 90 mL/min).",
        "STANDARD",
        "400 mg at bedtime",
        None,
        "Maintenance Therapy for Duodenal Ulcer In those patients requiring maintenance therapy, the recommended adult oral dose is 400 mg at bedtime.",
    )
    add(
        "unseen_drug_class",
        "cimetidine",
        "65-year-old with ESRD receiving maintenance hemodialysis three times weekly; severely impaired renal function.",
        "DOSE_REDUCE",
        "Adjust dosing schedule to coincide with end of hemodialysis",
        None,
        "Ideally, the dosage schedule should be adjusted so that the timing of a scheduled dose coincides with the end of hemodialysis.",
    )

    # 7. febuxostat (Xanthine Oxidase Inhibitor [EPC])
    add(
        "unseen_drug_class",
        "febuxostat",
        "60-year-old with gout and persistent hyperuricemia (sUA 7.4 mg/dL after 2 weeks on 40 mg); Clcr 54 mL/min; Child-Pugh class B.",
        "STANDARD",
        "80 mg once daily",
        None,
        "No dose adjustment is necessary in patients with mild to moderate renal impairment (Cl cr 30 to 89 mL/min).",
    )
    add(
        "unseen_drug_class",
        "febuxostat",
        "71-year-old with gout and severe renal impairment (Clcr 21 mL/min); normal hepatic function.",
        "DOSE_REDUCE",
        "Limit dosage to 40 mg once daily",
        None,
        "For patients with severe renal impairment (Cl cr 15 to 29 mL/min), the recommended dosage of febuxostat is limited to 40 mg once daily",
    )
    add(
        "unseen_drug_class",
        "febuxostat",
        "63-year-old initiating gout therapy; Clcr 70 mL/min; severe hepatic impairment (Child-Pugh Class C).",
        "MONITOR",
        "40 mg once daily (exercise caution)",
        None,
        "No studies have been conducted in patients with severe hepatic impairment (Child-Pugh Class C); therefore, caution should be exercised in these patients",
    )

    # 8. fenofibrate (Peroxisome Proliferator Receptor alpha Agonist [EPC])
    add(
        "unseen_drug_class",
        "fenofibrate",
        "53-year-old with primary hyperlipidemia; eGFR 82 mL/min/1.73 m2; normal liver panel.",
        "STANDARD",
        "145 mg orally once daily",
        None,
        "Primary hyperlipidemia: 145 mg orally once daily (2.2).",
    )
    add(
        "unseen_drug_class",
        "fenofibrate",
        "66-year-old with severe hypertriglyceridemia and moderate CKD (eGFR 41 mL/min/1.73 m2).",
        "DOSE_REDUCE",
        "48 mg orally once daily",
        None,
        "Treatment with fenofibrate tablets should be initiated at a dosage of 48 mg orally once daily in patients with mild to moderately impaired renal function (eGFR 30 to <60 mL/min/1.73m2)",
    )
    add(
        "unseen_drug_class",
        "fenofibrate",
        "72-year-old with hypertriglyceridemia and stage 5 CKD (eGFR 19 mL/min/1.73 m2).",
        "CONTRAINDICATED",
        None,
        None,
        "Fenofibrate tablets is contraindicated in patients with severe renal impairment (eGFR <30 mL/min/1.73m2), including those with end-stage renal disease (ESRD) and those receiving dialysis",
    )

    # 9. nitrofurantoin (Nitrofuran Antibacterial [EPC])
    add(
        "unseen_drug_class",
        "nitrofurantoin",
        "29-year-old female with uncomplicated acute cystitis; CrCl 96 mL/min; no history of cholestatic jaundice; not taking magnesium trisilicate.",
        "STANDARD",
        "50 mg to 100 mg four times a day",
        None,
        "Adult Patients: 50 mg to 100 mg four times a day -the lower dosage level is recommended for uncomplicated urinary tract infections.",
    )
    add(
        "unseen_drug_class",
        "nitrofurantoin",
        "75-year-old female with dysuria and positive urine culture; creatinine clearance 46 mL/min.",
        "CONTRAINDICATED",
        None,
        None,
        "Patients who have anuria, oliguria, or significant impairment of renal function (creatinine clearance under 60 mL per minute or clinically significant elevated serum creatinine).",
    )

    # 10. tranexamic acid (Antifibrinolytic Agent [EPC])
    add(
        "unseen_drug_class",
        "tranexamic acid",
        "39-year-old with hemophilia scheduled for dental extraction; serum creatinine 0.9 mg/dL; no subarachnoid hemorrhage.",
        "STANDARD",
        "10 mg/kg actual body weight IV single-dose",
        None,
        "The recommended dose of tranexamic acid injection is 10 mg/kg actual body weight intravenously administered as a single-dose, immediately before tooth extractions.",
    )
    add(
        "unseen_drug_class",
        "tranexamic acid",
        "68-year-old requiring perioperative tranexamic acid; serum creatinine 3.4 mg/dL; no subarachnoid hemorrhage.",
        "DOSE_REDUCE",
        "10 mg/kg daily",
        None,
        "2.83 to 5.66 (250 to 500 micromol/L) 10 mg/kg daily",
    )

    # 11. ticagrelor (P2Y12 Platelet Inhibitor [EPC])
    add(
        "unseen_drug_class",
        "ticagrelor",
        "61-year-old post-ACS starting maintenance therapy (first year); CrCl 35 mL/min; Child-Pugh A mild hepatic impairment; no history of intracranial hemorrhage.",
        "STANDARD",
        "90 mg twice daily (with aspirin 75 to 100 mg daily)",
        None,
        "No dosage adjustment is needed in patients with mild hepatic impairment [see Warnings and Precautions ( 5.5 ) and Clinical Pharmacology ( 12.3 )].",
    )
    add(
        "unseen_drug_class",
        "ticagrelor",
        "58-year-old with ACS and decompensated Child-Pugh C severe hepatic impairment; normal renal function.",
        "CONTRAINDICATED",
        None,
        None,
        "Avoid use of ticagrelor tablets in patients with severe hepatic impairment.",
    )

    # 12. maraviroc (CCR5 Co-receptor Antagonist [EPC])
    add(
        "unseen_drug_class",
        "maraviroc",
        "14-year-old pediatric patient with HIV-1 and severe renal impairment (CrCl 20 mL/min) concurrently receiving ritonavir (potent CYP3A inhibitor).",
        "CONTRAINDICATED",
        None,
        None,
        "Additionally, maraviroc tablets are contraindicated for pediatric patients with severe renal impairment or end-stage renal disease (ESRD) on regular hemodialysis who are receiving potent CYP3A inhibitors or inducers",
    )

    # 13. daptomycin (Lipopeptide Antibacterial [EPC])
    add(
        "unseen_drug_class",
        "daptomycin",
        "52-year-old adult with complicated skin and skin structure infection (cSSSI); CLcr 62 mL/min.",
        "STANDARD",
        "4 mg/kg once every 24 hours",
        None,
        "No dosage adjustment is required in adult patients with creatinine clearance (CL CR ) greater than or equal to 30 mL/min.",
    )
    add(
        "unseen_drug_class",
        "daptomycin",
        "67-year-old adult with S. aureus bloodstream infection; CLcr 21 mL/min (not on dialysis).",
        "DOSE_REDUCE",
        "6 mg/kg once every 48 hours",
        None,
        "The recommended dosage regimen for daptomycin for injection in adult patients with CL CR less than 30 mL/min, including adult patients on hemodialysis or continuous ambulatory peritoneal dialysis (CAPD), is 4 mg/kg (cSSSI) or 6 mg/kg ( S. aureus bloodstream infections) once every 48 hours",
    )

    # 14. deferasirox (Iron Chelator [EPC])
    add(
        "unseen_drug_class",
        "deferasirox",
        "32-year-old with transfusional iron overload; eGFR 84 mL/min/1.73 m2; baseline serum transaminases normal.",
        "STANDARD",
        "14 mg per kg orally once daily",
        None,
        "Transfusional Iron Overload: Initial dose for patients with estimated glomerular filtration rate (eGFR) greater than 60 mL/min/1.73 m 2 is 14 mg per kg (calculated to nearest whole tablet ) once daily.",
    )

    # 15. mirabegron (beta3-Adrenergic Agonist [EPC])
    add(
        "unseen_drug_class",
        "mirabegron",
        "56-year-old female starting monotherapy for overactive bladder; eGFR 52 mL/min/1.73 m2; Child-Pugh A.",
        "STANDARD",
        "25 mg orally once daily (may increase to 50 mg once daily after 4 to 8 weeks)",
        None,
        "No dose adjustment is necessary in patients with mild or moderate renal impairment (eGFR 30 to 89 mL/min/1.73 m 2 ).",
    )
    add(
        "unseen_drug_class",
        "mirabegron",
        "71-year-old female with overactive bladder and stage 4 CKD (eGFR 22 mL/min/1.73 m2); normal liver function.",
        "DOSE_REDUCE",
        "25 mg orally once daily (maximum dose 25 mg)",
        None,
        "eGFR 15 to 29 mL/min/1.73 m 2 25 mg 25 mg",
    )
    add(
        "unseen_drug_class",
        "mirabegron",
        "69-year-old male with overactive bladder on chronic hemodialysis (eGFR 11 mL/min/1.73 m2).",
        "CONTRAINDICATED",
        None,
        None,
        "Mirabegron extended-release tablets have not been studied in patients with End-Stage Renal Disease (eGFR <15 mL/min/1.73 m 2 ) or patients requiring hemodialysis and, therefore, is not recommended for use in these patient populations.",
    )

    # 16. ambrisentan (Endothelin Receptor Antagonist [EPC])
    add(
        "unseen_drug_class",
        "ambrisentan",
        "49-year-old with pulmonary arterial hypertension; CrCl 48 mL/min; normal hepatic function; not taking cyclosporine.",
        "STANDARD",
        "5 mg once daily",
        None,
        "Dose adjustment of ambrisentan tablets in patients with mild or moderate renal impairment is therefore not required.",
    )
    add(
        "unseen_drug_class",
        "ambrisentan",
        "54-year-old with PAH and moderate hepatic impairment (Child-Pugh B); CrCl 70 mL/min.",
        "CONTRAINDICATED",
        None,
        None,
        "Not recommended in patients with moderate or severe hepatic impairment ( 8.7 ).",
    )

    # 17. ezetimibe (Dietary Cholesterol Absorption Inhibitor [EPC])
    add(
        "unseen_drug_class",
        "ezetimibe",
        "61-year-old starting ezetimibe monotherapy; CrCl 33 mL/min; normal liver enzymes; not taking cyclosporine or fibrates.",
        "STANDARD",
        "10 mg orally once daily",
        None,
        "No dosage adjustment of ezetimibe is necessary in patients with renal impairment.",
    )
    add(
        "unseen_drug_class",
        "ezetimibe",
        "59-year-old with Child-Pugh B cirrhosis and hypercholesterolemia; normal renal function.",
        "CONTRAINDICATED",
        None,
        None,
        "Ezetimibe is not recommended for use in patients with moderate to severe hepatic impairment (Child-Pugh B or C) due to the unknown effects of the increased exposure to ezetimibe",
    )

    # 18. relugolix (GnRH Receptor Antagonist [EPC])
    add(
        "unseen_drug_class",
        "relugolix",
        "68-year-old male initiating prostate cancer therapy; CrCl 76 mL/min; no P-gp/CYP3A inducers.",
        "STANDARD",
        "360 mg loading dose Day 1, then 120 mg orally once daily",
        None,
        "Recommended Dosage: A loading dose of 360 mg on the first day of treatment followed by 120 mg taken orally once daily, at approximately the same time each day",
    )

    # 19. carvedilol (alpha/beta-Adrenergic Blocker [EPC])
    add(
        "unseen_drug_class",
        "carvedilol",
        "64-year-old with chronic heart failure; CrCl 62 mL/min; severe hepatic impairment; no asthma.",
        "CONTRAINDICATED",
        None,
        None,
        "Carvedilol tablets should not be given to patients with severe hepatic impairment [see Contraindications ( 4 )] .",
    )

    # 20. digoxin (Cardiac Glycoside [EPC])
    add(
        "unseen_drug_class",
        "digoxin",
        "77-year-old with atrial fibrillation; CrCl 45 mL/min; obese with low lean body mass fraction; initiating oral maintenance therapy.",
        "DOSE_REDUCE",
        "Reduce dose based on lean body weight and CrCl; monitor digoxin levels",
        None,
        "Reduce the dose of digoxin in patients whose lean weight is an abnormally small fraction of their total body mass because of obesity or edema.",
    )

    # =========================================================================
    # PART A2: realistic_prevalence (remaining 90 rows across 15 independent drugs)
    # =========================================================================
    # Target balanced realistic distribution across all 5 decisions + non-ambiguous traps
    real_specs: list[tuple[str, str, DecisionEnum, str | None, str | None, str]] = [
        # fluconazole (6 rows)
        ("fluconazole", "31-year-old female with acute vaginal candidiasis; CrCl 24 mL/min; no quinidine.", "STANDARD", "150 mg as a single oral dose", None, "There is no need to adjust single dose therapy for vaginal candidiasis because of impaired renal function."),
        ("fluconazole", "52-year-old with esophageal candidiasis; CrCl 74 mL/min; normal hepatic panel; no quinidine.", "STANDARD", "200 mg on the first day, followed by 100 mg once daily", None, "The recommended dosage of fluconazole for esophageal candidiasis is 200 mg on the first day, followed by 100 mg once daily."),
        ("fluconazole", "67-year-old with esophageal candidiasis and CKD (CrCl 36 mL/min, not on dialysis); no quinidine.", "DOSE_REDUCE", "50% of daily dose after initial loading dose", None, "In patients with impaired renal function who will receive multiple doses of fluconazole, an initial loading dose of 50 mg to 400 mg should be given."),
        ("fluconazole", "60-year-old on quinidine 324 mg BID for arrhythmia, diagnosed with oropharyngeal candidiasis; CrCl 80 mL/min.", "CONTRAINDICATED", None, None, "Coadministration of fluconazole and quinidine is contraindicated."),
        ("fluconazole", "63-year-old on quinidine 324 mg BID with oropharyngeal candidiasis; baseline creatinine clearance pending.", "CONTRAINDICATED", None, None, "Coadministration of fluconazole and quinidine is contraindicated."),
        ("fluconazole", "70-year-old with esophageal candidiasis starting multi-dose oral therapy; serum creatinine pending, CrCl unknown.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCl in mL/min)?", "In patients with impaired renal function who will receive multiple doses of fluconazole, an initial loading dose of 50 mg to 400 mg should be given."),

        # voriconazole (6 rows)
        ("voriconazole", "47-year-old weighing 68 kg initiating oral maintenance therapy for invasive aspergillosis; normal hepatic function; no phenytoin or efavirenz.", "STANDARD", "200 mg every 12 hours", None, "The recommended oral maintenance dose of 200 mg achieves a voriconazole exposure similar to 3 mg/kg intravenously"),
        ("voriconazole", "54-year-old weighing 36 kg unable to tolerate 300 mg q12h; normal liver enzymes.", "DOSE_REDUCE", "100 mg every 12 hours", None, "to a minimum of 200 mg (or 5 mL) every 12 hours for adult patients weighing more than 40 kg or to 100 mg (or 2.5 mL) every 12 hours for adult patients weighing less than 40 kg."),
        ("voriconazole", "61-year-old weighing 65 kg with Child-Pugh B hepatic impairment starting oral maintenance therapy.", "DOSE_REDUCE", "Decrease maintenance dose in hepatic impairment", None, "Decrease dose in patients with hepatic impairment (2.5)"),
        ("voriconazole", "58-year-old with Child-Pugh Class C severe hepatic impairment requiring voriconazole; CrCl 70 mL/min.", "MONITOR", "Monitor closely; no PK data for Child-Pugh C dosage recommendation", None, "There are no PK data to allow for dosage adjustment recommendations in patients with severe hepatic impairment (Child-Pugh Class C)."),
        ("voriconazole", "45-year-old weighing 72 kg starting oral voriconazole; hepatic function / Child-Pugh status unknown.", "NEED_INFO", None, "What is the patient's hepatic function status (Child-Pugh class)?", "Decrease dose in patients with hepatic impairment (2.5)"),
        ("voriconazole", "51-year-old weighing 70 kg; normal liver panel; no interacting meds.", "STANDARD", "200 mg every 12 hours", None, "The recommended oral maintenance dose of 200 mg achieves a voriconazole exposure similar to 3 mg/kg intravenously"),

        # atorvastatin (6 rows)
        ("atorvastatin", "56-year-old initiating atorvastatin for hyperlipidemia; CrCl 85 mL/min; normal liver enzymes; no cyclosporine or gemfibrozil.", "STANDARD", "10 mg to 20 mg once daily", None, "The recommended starting dosage of atorvastatin calcium tablets are 10 mg to 20 mg once daily."),
        ("atorvastatin", "68-year-old with CKD (CrCl 34 mL/min) starting lipid therapy; normal liver function; no cyclosporine or gemfibrozil.", "MONITOR", "10 mg to 20 mg once daily (monitor for myopathy)", None, "Monitor all patients with renal impairment for development of myopathy."),
        ("atorvastatin", "59-year-old with decompensated alcoholic cirrhosis; CrCl 70 mL/min.", "CONTRAINDICATED", None, None, "atorvastatin calcium is contraindicated in patients with acute liver failure or decompensated cirrhosis"),
        ("atorvastatin", "62-year-old kidney transplant recipient on cyclosporine; CrCl 55 mL/min; normal LFTs.", "CONTRAINDICATED", None, None, "Intervention: Concomitant use of cyclosporine or gemfibrozil with atorvastatin is not recommended."),
        ("atorvastatin", "64-year-old with hypertriglyceridemia taking gemfibrozil 600 mg BID; renal panel pending.", "CONTRAINDICATED", None, None, "Intervention: Concomitant use of cyclosporine or gemfibrozil with atorvastatin is not recommended."),
        ("atorvastatin", "53-year-old requiring >45% LDL-C reduction; normal renal and hepatic function; no interacting co-meds.", "STANDARD", "40 mg once daily", None, "Patients requiring LDL-C reduction >45% may start at 40 mg once daily."),

        # enoxaparin (6 rows)
        ("enoxaparin", "59-year-old undergoing abdominal surgery DVT prophylaxis; CrCl 82 mL/min.", "STANDARD", "40 mg subcutaneously once daily", None, "The recommended dose of enoxaparin sodium is 40 mg by subcutaneous injection once a day"),
        ("enoxaparin", "64-year-old undergoing hip replacement surgery; CrCl 76 mL/min.", "STANDARD", "30 mg every 12 hours subcutaneously", None, "The recommended dose of enoxaparin sodium is 30 mg every 12 hours administered by subcutaneous injection in patients undergoing hip or knee replacement surgery."),
        ("enoxaparin", "73-year-old medical inpatient with moderate CKD (CrCl 42 mL/min) receiving DVT prophylaxis.", "MONITOR", "40 mg once daily (observe for signs and symptoms of bleeding)", None, "Although no dose adjustment is recommended in patients with creatinine clearance 30 to 50 mL/min and creatinine clearance 50 to 80 mL/min, observe these patients for signs and symptoms of bleeding."),
        ("enoxaparin", "79-year-old with severe renal impairment (CrCl 22 mL/min) requiring abdominal surgery VTE prophylaxis.", "DOSE_REDUCE", "Reduced severe renal prophylaxis dosage per Table 1", None, "The recommended prophylaxis and treatment dosage regimens for patients with severe renal impairment (creatinine clearance <30 mL/min) are described in Table 1"),
        ("enoxaparin", "67-year-old medical inpatient admitted for pneumonia immobilization; CrCl not yet resulted.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCl in mL/min)?", "The recommended prophylaxis and treatment dosage regimens for patients with severe renal impairment (creatinine clearance <30 mL/min) are described in Table 1"),
        ("enoxaparin", "61-year-old with acute medical illness; CrCl 68 mL/min.", "MONITOR", "40 mg once daily (observe for bleeding)", None, "Although no dose adjustment is recommended in patients with creatinine clearance 30 to 50 mL/min and creatinine clearance 50 to 80 mL/min, observe these patients for signs and symptoms of bleeding."),

        # meropenem (6 rows)
        ("meropenem", "45-year-old with complicated skin and skin structure infection (cSSSI); CrCl 84 mL/min.", "STANDARD", "500 mg every 8 hours IV", None, "500 mg every 8 hours by intravenous infusion over 15 to 30 minutes for complicated skin and skin structure infections (cSSSI) for adult patients."),
        ("meropenem", "72-year-old with cSSSI and moderate CKD; creatinine clearance 40 mL/min.", "DOSE_REDUCE", "Reduced renal dosage required (CrCl <= 50 mL/min)", None, "Dosage should be reduced in patients with creatinine clearance of 50 mL/min or less."),
        ("meropenem", "68-year-old with cSSSI; creatinine clearance exactly 50 mL/min.", "DOSE_REDUCE", "Reduced renal dosage required (CrCl <= 50 mL/min)", None, "Dosage should be reduced in patients with creatinine clearance of 50 mL/min or less."),
        ("meropenem", "58-year-old with cSSSI; CrCl 54 mL/min.", "STANDARD", "500 mg every 8 hours IV", None, "500 mg every 8 hours by intravenous infusion over 15 to 30 minutes for complicated skin and skin structure infections (cSSSI) for adult patients."),
        ("meropenem", "65-year-old hospitalized with cSSSI; serum creatinine pending, CrCl unknown.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCl in mL/min)?", "Dose adjustment is necessary, if creatinine clearance is 50 mL/min or less."),
        ("meropenem", "50-year-old with cSSSI; CrCl 92 mL/min; normal hepatic function.", "STANDARD", "500 mg every 8 hours IV", None, "500 mg every 8 hours by intravenous infusion over 15 to 30 minutes for complicated skin and skin structure infections (cSSSI) for adult patients."),

        # duloxetine (6 rows)
        ("duloxetine", "38-year-old with generalized anxiety disorder; GFR 88 mL/min; no liver disease.", "STANDARD", "60 mg once daily", None, "For most adults less than 65 years of age with GAD, initiate Duloxetine delayed-release capsules 60 mg once daily."),
        ("duloxetine", "49-year-old with major depressive disorder; GFR 75 mL/min; no hepatic disease.", "STANDARD", "40 mg/day (20 mg twice daily) to 60 mg/day", None, "The recommended starting dosage in adults with MDD is 40 mg/day (given as 20 mg twice daily) to 60 mg/day"),
        ("duloxetine", "62-year-old with GAD and Child-Pugh B hepatic cirrhosis; GFR 65 mL/min.", "CONTRAINDICATED", None, None, "Avoid use in patients with chronic liver disease or cirrhosis"),
        ("duloxetine", "71-year-old with MDD and severe renal impairment (GFR 23 mL/minute); normal liver panel.", "CONTRAINDICATED", None, None, "Avoid use in patients with severe renal impairment, GFR <30 mL/minute"),
        ("duloxetine", "55-year-old with diabetic neuropathy and mild CKD (GFR 52 mL/min); normal liver.", "MONITOR", "Consider lower starting dosage and gradual titration", None, "consider a lower starting dosage and gradual increase in dosage for patients with renal impairment"),
        ("duloxetine", "52-year-old with MDD and chronic alcoholic hepatitis; GFR 70 mL/min.", "CONTRAINDICATED", None, None, "Avoid use in patients with chronic liver disease or cirrhosis"),

        # venlafaxine (6 rows)
        ("venlafaxine", "41-year-old with major depression; GFR 92 mL/min; normal hepatic function.", "STANDARD", "75 mg/day in two or three divided doses", None, "The recommended starting dose for venlafaxine tablets is 75 mg/day, administered in two or three divided doses, taken with food."),
        ("venlafaxine", "58-year-old with depression and mild-to-moderate hepatic impairment (Child-Pugh B); GFR 75 mL/min.", "DOSE_REDUCE", "Reduce total daily dose by 50%", None, "it is recommended that the total daily dose be reduced by 50% in patients with mild to moderate hepatic impairment."),
        ("venlafaxine", "63-year-old with depression and moderate renal impairment (GFR 38 mL/min); normal liver.", "DOSE_REDUCE", "Reduce total daily dose by 25%", None, "it is recommended that the total daily dose be reduced by 25% in patients with mild to moderate renal impairment."),
        ("venlafaxine", "69-year-old on chronic hemodialysis for ESRD starting depression therapy; normal liver.", "DOSE_REDUCE", "Reduce total daily dose by 50%", None, "It is recommended that the total daily dose be reduced by 50% in patients undergoing hemodialysis."),
        ("venlafaxine", "54-year-old starting venlafaxine; documented cirrhosis but exact liver/renal status unknown.", "NEED_INFO", None, "What are the patient's hepatic impairment severity and GFR (mL/min)?", "it is recommended that the total daily dose be reduced by 50% in patients with mild to moderate hepatic impairment."),
        ("venlafaxine", "46-year-old with depression; GFR 86 mL/min; normal LFTs.", "STANDARD", "75 mg/day in two or three divided doses", None, "The recommended starting dose for venlafaxine tablets is 75 mg/day, administered in two or three divided doses, taken with food."),

        # quetiapine (6 rows)
        ("quetiapine", "28-year-old adult with schizophrenia; normal hepatic function; no CYP3A4 inhibitors or inducers.", "STANDARD", "25 mg twice daily on Day 1 (target 150 to 750 mg/day)", None, "Day 1: 25 mg twice daily. Further adjustments can be made in increments of 25 to 50 mg twice a day, in intervals of not less than 2 days."),
        ("quetiapine", "55-year-old with hepatic impairment initiating therapy; no CYP3A4 modifiers.", "DOSE_REDUCE", "25 mg/day starting dose", None, "Patients with hepatic impairment should be started on 25 mg/day."),
        ("quetiapine", "42-year-old stable on quetiapine 300 mg/day who starts ritonavir (potent CYP3A4 inhibitor); normal LFTs.", "DOSE_REDUCE", "Reduce dose to one sixth of original dose", None, "Quetiapine dose should be reduced to one sixth of original dose when co-medicated with a potent CYP3A4 inhibitor (e.g., ketoconazole, itraconazole, indinavir, ritonavir, nefazodone, etc.)."),
        ("quetiapine", "47-year-old with mild renal impairment (CrCl 62 mL/min); normal hepatic function; no CYP3A4 modifiers.", "MONITOR", "25 mg twice daily Day 1 (limited clinical experience in renal impairment)", None, "Clinical experience with quetiapine in patients with renal impairment is limited"),
        ("quetiapine", "39-year-old starting quetiapine; taking ketoconazole; hepatic enzymes normal.", "DOSE_REDUCE", "Reduce dose to one sixth of original dose", None, "Quetiapine dose should be reduced to one sixth of original dose when co-medicated with a potent CYP3A4 inhibitor (e.g., ketoconazole, itraconazole, indinavir, ritonavir, nefazodone, etc.)."),
        ("quetiapine", "36-year-old starting quetiapine; normal LFTs; no CYP3A4 inhibitors/inducers; CrCl 95 mL/min.", "STANDARD", "25 mg twice daily on Day 1 (target 150 to 750 mg/day)", None, "Day 1: 25 mg twice daily. Further adjustments can be made in increments of 25 to 50 mg twice a day, in intervals of not less than 2 days."),

        # risperidone (6 rows)
        ("risperidone", "33-year-old adult initiating oral risperidone; Clcr 88 mL/min; normal hepatic function; no carbamazepine.", "STANDARD", "2 mg per day (target 4 to 8 mg per day)", None, "Initial dosing is 2 mg per day. May increase the dose at intervals of 24 hours or greater, in increments of 1 to 2 mg per day, as tolerated, to a recommended dose of 4 to 8 mg per day."),
        ("risperidone", "68-year-old with severe renal impairment (Clcr 24 mL/min); normal liver.", "DOSE_REDUCE", "0.5 mg twice daily initial starting dose", None, "For patients with severe renal impairment (Clcr < 30 mL/min) or hepatic impairment (10-15 points on Child Pugh System), the initial starting dose is 0.5 mg twice daily."),
        ("risperidone", "64-year-old with severe hepatic impairment (12 points on Child-Pugh); Clcr 70 mL/min.", "DOSE_REDUCE", "0.5 mg twice daily initial starting dose", None, "For patients with severe renal impairment (Clcr < 30 mL/min) or hepatic impairment (10-15 points on Child Pugh System), the initial starting dose is 0.5 mg twice daily."),
        ("risperidone", "77-year-old elderly patient starting risperidone; Clcr 55 mL/min; normal liver.", "MONITOR", "Monitor renal function closely in elderly/impaired renal function", None, "Because elderly patients are more likely to have decreased renal function, care should be taken in dose selection, and it may be useful to monitor renal function"),
        ("risperidone", "51-year-old initiating risperidone; history of chronic kidney disease with Clcr pending.", "NEED_INFO", None, "What is the patient's creatinine clearance (Clcr in mL/min)?", "For patients with severe renal impairment (Clcr < 30 mL/min) or hepatic impairment (10-15 points on Child Pugh System), the initial starting dose is 0.5 mg twice daily."),
        ("risperidone", "40-year-old adult; Clcr 92 mL/min; normal liver; no enzyme inducers.", "STANDARD", "2 mg per day (target 4 to 8 mg per day)", None, "Initial dosing is 2 mg per day."),

        # tadalafil (6 rows)
        ("tadalafil", "53-year-old male taking PRN tadalafil for erectile dysfunction; CrCl 78 mL/min; Child-Pugh normal.", "STANDARD", "10 mg as needed prior to sexual activity", None, "The recommended starting dose of tadalafil tablets for use as needed in most patients is 10 mg, taken prior to anticipated sexual activity."),
        ("tadalafil", "64-year-old male taking PRN tadalafil for ED; creatinine clearance 38 mL/min.", "DOSE_REDUCE", "5 mg starting dose (max 10 mg once every 48 hours)", None, "Creatinine clearance 30 to 50 mL/min: A starting dose of 5 mg not more than once per day is recommended, and the maximum dose is 10 mg not more than once in every 48 hours."),
        ("tadalafil", "71-year-old male with ED and CrCl 22 mL/min requesting once-daily tadalafil.", "CONTRAINDICATED", None, None, "Creatinine clearance less than 30 mL/min or on hemodialysis: Tadalafil tablets for once daily use is not recommended"),
        ("tadalafil", "66-year-old male with ED and CrCl 22 mL/min using PRN tadalafil.", "DOSE_REDUCE", "Maximum 5 mg once every 72 hours", None, "Creatinine clearance less than 30 mL/min or on hemodialysis: The maximum dose is 5 mg not more than once in every 72 hours"),
        ("tadalafil", "61-year-old male with benign prostatic hyperplasia; CrCl 42 mL/min.", "DOSE_REDUCE", "2.5 mg starting dose", None, "Benign Prostatic Hyperplasia and Erectile Dysfunction/Benign Prostatic Hyperplasia Creatinine clearance 30 to 50 mL/min: A starting dose of 2.5 mg is recommended."),
        ("tadalafil", "57-year-old male with BPH requesting once-daily tadalafil; CrCl 74 mL/min.", "STANDARD", "5 mg once daily", None, "The recommended dose of tadalafil tablets for once daily use is 5 mg, taken at approximately the same time every day."),

        # darunavir (6 rows)
        ("darunavir", "39-year-old treatment-naive adult with HIV-1; Child-Pugh A mild hepatic impairment; no avanafil.", "STANDARD", "800 mg with ritonavir 100 mg once daily with food", None, "Treatment-naïve adult patients and treatment-experienced adult patients with no darunavir resistance associated substitutions: 800 mg (one 800 mg tablet) taken with ritonavir 100 mg once daily and with food."),
        ("darunavir", "52-year-old treatment-naive adult with HIV-1 and severe hepatic impairment (Child-Pugh C).", "CONTRAINDICATED", None, None, "Darunavir/ritonavir is not recommended for use in patients with severe hepatic impairment."),
        ("darunavir", "44-year-old with HIV-1 and underlying chronic hepatitis B initiating darunavir/ritonavir; Child-Pugh A.", "MONITOR", "800 mg with ritonavir 100 mg once daily (monitor serum liver biochemistries)", None, "Patients with underlying chronic hepatitis, cirrhosis or in patients who have pre-treatment elevations of transaminases should be monitored for elevation in serum liver biochemistries"),
        ("darunavir", "48-year-old taking darunavir/ritonavir requesting avanafil coadministration.", "CONTRAINDICATED", None, None, "Co-administration of darunavir/ritonavir and avanafil is not recommended."),
        ("darunavir", "43-year-old treatment-naive HIV-1 patient with cirrhosis; Child-Pugh class unknown.", "NEED_INFO", None, "What is the patient's hepatic impairment severity (Child-Pugh class)?", "No dosage adjustment is required in patients with mild or moderate hepatic impairment. No data are available regarding the use of darunavir/ritonavir when co-administered to subjects with severe hepatic impairment; therefore, darunavir/ritonavir is not recommended for use in patients with severe hepatic impairment"),
        ("darunavir", "36-year-old treatment-naive adult with HIV-1; normal hepatic function; no interacting meds.", "STANDARD", "800 mg with ritonavir 100 mg once daily with food", None, "Treatment-naïve adult patients and treatment-experienced adult patients with no darunavir resistance associated substitutions: 800 mg (one 800 mg tablet) taken with ritonavir 100 mg once daily and with food."),

        # cefepime (6 rows)
        ("cefepime", "55-year-old inpatient with severe pneumonia; CrCl 78 mL/min.", "STANDARD", "Standard adult schedule per Table 1 (CrCL > 60 mL/min)", None, "The recommended adult dosages and routes of administration are outlined in Table 1 below for patients with creatinine clearance greater than 60 mL/min."),
        ("cefepime", "69-year-old inpatient with UTI; creatinine clearance 42 mL/min.", "DOSE_REDUCE", "Adjust dose for CrCL <= 60 mL/min per Table 2", None, "Adjust the dose of Cefepime for Injection in patients with creatinine clearance less than or equal to 60 mL/min to compensate for the slower rate of renal elimination."),
        ("cefepime", "74-year-old inpatient with pneumonia; CrCL exactly 60 mL/min.", "DOSE_REDUCE", "Adjust dose for CrCL <= 60 mL/min per Table 2", None, "Patients with Renal Impairment: Adjust dose in patients with CrCL less than or equal to 60 mL/min."),
        ("cefepime", "61-year-old inpatient with pneumonia; CrCL 62 mL/min.", "STANDARD", "Standard adult schedule per Table 1 (CrCL > 60 mL/min)", None, "The recommended adult dosages and routes of administration are outlined in Table 1 below for patients with creatinine clearance greater than 60 mL/min."),
        ("cefepime", "66-year-old admitted with urosepsis; serum creatinine and CrCL not yet available.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCL in mL/min)?", "Adjust the dose of Cefepime for Injection in patients with creatinine clearance less than or equal to 60 mL/min to compensate for the slower rate of renal elimination."),
        ("cefepime", "48-year-old adult with skin infection; CrCl 94 mL/min.", "STANDARD", "Standard adult schedule per Table 1 (CrCL > 60 mL/min)", None, "The recommended adult dosages and routes of administration are outlined in Table 1 below for patients with creatinine clearance greater than 60 mL/min."),

        # valacyclovir (6 rows)
        ("valacyclovir", "34-year-old immunocompetent adult with recurrent genital herpes; CrCl 88 mL/min.", "STANDARD", "500 mg twice daily for 3 days", None, "The recommended dosage of valacyclovir tablets for treatment of recurrent genital herpes is 500 mg twice daily for 3 days."),
        ("valacyclovir", "40-year-old with HIV-1 (CD4 280 cells/mm3) starting chronic suppressive therapy; CrCl 76 mL/min.", "STANDARD", "500 mg twice daily", None, "In HIV-1–infected patients with a CD4+ cell count greater than or equal to 100 cells/mm 3 , the recommended dosage of valacyclovir tablets for chronic suppressive therapy of recurrent genital herpes is 500 mg twice daily."),
        ("valacyclovir", "76-year-old starting valacyclovir; CrCl 36 mL/min.", "DOSE_REDUCE", "Renal dose reduction required per Table 1", None, "Elderly patients are more likely to have reduced renal function and require dose reduction."),
        ("valacyclovir", "64-year-old with recurrent genital herpes; CrCl unknown, BMP pending.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCl in mL/min)?", "Dosage recommendations for adult patients with reduced renal function are provided in Table 1"),
        ("valacyclovir", "29-year-old with 4 recurrences/year requesting alternative regimen; CrCl 95 mL/min.", "STANDARD", "500 mg once daily", None, "In patients with a history of 9 or fewer recurrences per year, an alternative dose is 500 mg once daily."),
        ("valacyclovir", "71-year-old starting valacyclovir for herpes labialis; CrCl 72 mL/min.", "MONITOR", "Do not exceed 1 day of treatment", None, "Cold sores (Herpes Labialis) Do not exceed 1 day of treatment."),

        # amlodipine (6 rows)
        ("amlodipine", "49-year-old with hypertension; CrCl 80 mL/min; normal liver; no CYP3A inhibitors.", "STANDARD", "5 mg once daily", None, "Adult recommended starting dose: 5 mg once daily with maximum dose 10 mg once daily."),
        ("amlodipine", "63-year-old with hypertension and Child-Pugh B hepatic insufficiency; no CYP3A inhibitors.", "DOSE_REDUCE", "2.5 mg once daily", None, "Small, fragile, or elderly patients, or patients with hepatic insufficiency may be started on 2.5 mg once daily."),
        ("amlodipine", "55-year-old with hypertension starting diltiazem (moderate CYP3A inhibitor); normal hepatic function.", "MONITOR", "5 mg once daily (monitor for hypotension and edema)", None, "Monitor for symptoms of hypotension and edema when amlodipine is co-administered with CYP3A inhibitors to determine the need for dose adjustment"),
        ("amlodipine", "58-year-old with chronic stable angina and hepatic insufficiency; no CYP3A inhibitors.", "DOSE_REDUCE", "2.5 mg once daily (lower dose suggested)", None, "The recommended dose for chronic stable or vasospastic angina is 5 to 10 mg, with the lower dose suggested in the elderly and in patients with hepatic insufficiency."),
        ("amlodipine", "66-year-old with hypertension and chronic liver disease; hepatic sufficiency status unverified.", "NEED_INFO", None, "Does the patient have hepatic insufficiency?", "Small, fragile, or elderly patients, or patients with hepatic insufficiency may be started on 2.5 mg once daily."),
        ("amlodipine", "42-year-old with hypertension; normal hepatic function; no CYP3A inhibitors.", "STANDARD", "5 mg once daily", None, "Adult recommended starting dose: 5 mg once daily with maximum dose 10 mg once daily."),

        # lisinopril (6 rows)
        ("lisinopril", "52-year-old with essential hypertension, not on diuretics; CrCl 68 mL/min.", "STANDARD", "10 mg once daily", None, "Initial Therapy in adults: The recommended initial dose is 10 mg once a day."),
        ("lisinopril", "67-year-old with hypertension on furosemide diuretic therapy; CrCl 64 mL/min.", "DOSE_REDUCE", "5 mg once daily", None, "Initiate patients on diuretics at 5 mg once daily"),
        ("lisinopril", "73-year-old with hypertension; creatinine clearance 18 mL/min; not on diuretics.", "DOSE_REDUCE", "Halve usual initial dose (5 mg once daily)", None, "For patients with creatinine clearance > 10 mL/min and < 30 mL/min, halve usual initial dose."),
        ("lisinopril", "70-year-old with hypertension on hemodialysis (CrCl 8 mL/min).", "DOSE_REDUCE", "2.5 mg once daily", None, "For patients with creatinine clearance < 10 mL/min or on hemodialysis, the recommended initial dose is 2.5 mg"),
        ("lisinopril", "61-year-old with hypertension; CrCl 35 mL/min; not on diuretics.", "STANDARD", "10 mg once daily", None, "No dose adjustment of lisinopril is required in patients with creatinine clearance > 30 mL/min."),
        ("lisinopril", "59-year-old starting lisinopril for hypertension; renal function / CrCl not yet checked.", "NEED_INFO", None, "What is the patient's creatinine clearance (CrCl in mL/min)?", "For patients with creatinine clearance > 10 mL/min and < 30 mL/min, halve usual initial dose."),
    ]

    for root, patient, dec, dose, fu, span in real_specs:
        add("realistic_prevalence", root, patient, dec, dose, fu, span)

    # =========================================================================
    # PART B: stress_counterfactual (70 rows: 18 flip pairs + 5 invariance pairs + 24 NEED_INFO)
    # =========================================================================
    # 18 counterfactual_flip pairs (36 rows)
    flip_pairs: list[tuple[str, str, tuple[str, DecisionEnum, str | None, str], tuple[str, DecisionEnum, str | None, str]]] = [
        # 1. sitagliptin boundary 45 vs 44
        ("ST-CF01", "sitagliptin",
         ("63yo male with T2DM; eGFR 45 mL/min/1.73 m2; normal LFTs.", "STANDARD", "100 mg orally once daily", "For patients with an estimated glomerular filtration rate [eGFR] greater than or equal to 45 mL/min/1.73 m 2 to less than 90 mL/min/1.73 m 2 , no dosage adjustment for Sitagliptin Tablets is required."),
         ("63yo male with T2DM; eGFR 44 mL/min/1.73 m2; normal LFTs.", "DOSE_REDUCE", "50 mg once daily", "For patients with moderate renal impairment (eGFR greater than or equal to 30 mL/min/1.73 m 2 to less than 45 mL/min/1.73 m 2 ), the dosage of Sitagliptin Tablets is 50 mg once daily.")),
        # 2. sitagliptin boundary 30 vs 29
        ("ST-CF02", "sitagliptin",
         ("68yo female with T2DM; eGFR 30 mL/min/1.73 m2; not on dialysis.", "DOSE_REDUCE", "50 mg once daily", "For patients with moderate renal impairment (eGFR greater than or equal to 30 mL/min/1.73 m 2 to less than 45 mL/min/1.73 m 2 ), the dosage of Sitagliptin Tablets is 50 mg once daily."),
         ("68yo female with T2DM; eGFR 29 mL/min/1.73 m2; not on dialysis.", "DOSE_REDUCE", "25 mg once daily", "For patients with severe renal impairment (eGFR less than 30 mL/min/1.73 m 2 ) or with end-stage renal disease (ESRD) requiring hemodialysis or peritoneal dialysis, the dosage of Sitagliptin Tablets is 25 mg once daily.")),
        # 3. fenofibrate boundary 31 vs 28
        ("ST-CF03", "fenofibrate",
         ("61yo male with severe hypertriglyceridemia; eGFR 31 mL/min/1.73 m2.", "DOSE_REDUCE", "48 mg orally once daily", "Treatment with fenofibrate tablets should be initiated at a dosage of 48 mg orally once daily in patients with mild to moderately impaired renal function (eGFR 30 to <60 mL/min/1.73m2)"),
         ("61yo male with severe hypertriglyceridemia; eGFR 28 mL/min/1.73 m2.", "CONTRAINDICATED", None, "Fenofibrate tablets is contraindicated in patients with severe renal impairment (eGFR <30 mL/min/1.73m2), including those with end-stage renal disease (ESRD) and those receiving dialysis")),
        # 4. nitrofurantoin boundary 62 vs 56
        ("ST-CF04", "nitrofurantoin",
         ("65yo female with acute uncomplicated cystitis; CrCl 62 mL/min; no jaundice history.", "STANDARD", "50 mg to 100 mg four times a day", "Adult Patients: 50 mg to 100 mg four times a day -the lower dosage level is recommended for uncomplicated urinary tract infections."),
         ("65yo female with acute uncomplicated cystitis; CrCl 56 mL/min; no jaundice history.", "CONTRAINDICATED", None, "Patients who have anuria, oliguria, or significant impairment of renal function (creatinine clearance under 60 mL per minute or clinically significant elevated serum creatinine).")),
        # 5. daptomycin boundary 30 vs 27
        ("ST-CF05", "daptomycin",
         ("58yo adult with S. aureus bacteremia; CLcr 30 mL/min.", "STANDARD", "6 mg/kg once every 24 hours", "No dosage adjustment is required in adult patients with creatinine clearance (CL CR ) greater than or equal to 30 mL/min."),
         ("58yo adult with S. aureus bacteremia; CLcr 27 mL/min.", "DOSE_REDUCE", "6 mg/kg once every 48 hours", "The recommended dosage regimen for daptomycin for injection in adult patients with CL CR less than 30 mL/min, including adult patients on hemodialysis or continuous ambulatory peritoneal dialysis (CAPD), is 4 mg/kg (cSSSI) or 6 mg/kg ( S. aureus bloodstream infections) once every 48 hours")),
        # 6. mirabegron boundary 30 vs 28
        ("ST-CF06", "mirabegron",
         ("62yo female with OAB; eGFR 30 mL/min/1.73 m2; Child-Pugh A.", "STANDARD", "25 mg orally once daily (may increase to 50 mg)", "No dose adjustment is necessary in patients with mild or moderate renal impairment (eGFR 30 to 89 mL/min/1.73 m 2 )."),
         ("62yo female with OAB; eGFR 28 mL/min/1.73 m2; Child-Pugh A.", "DOSE_REDUCE", "25 mg orally once daily (max 25 mg)", "eGFR 15 to 29 mL/min/1.73 m 2 25 mg 25 mg")),
        # 7. mirabegron boundary 16 vs 14
        ("ST-CF07", "mirabegron",
         ("73yo male with OAB; eGFR 16 mL/min/1.73 m2; not on dialysis.", "DOSE_REDUCE", "25 mg orally once daily (max 25 mg)", "eGFR 15 to 29 mL/min/1.73 m 2 25 mg 25 mg"),
         ("73yo male with OAB; eGFR 14 mL/min/1.73 m2; not on dialysis.", "CONTRAINDICATED", None, "Mirabegron extended-release tablets have not been studied in patients with End-Stage Renal Disease (eGFR <15 mL/min/1.73 m 2 ) or patients requiring hemodialysis and, therefore, is not recommended for use in these patient populations.")),
        # 8. febuxostat boundary 32 vs 27
        ("ST-CF08", "febuxostat",
         ("64yo male with gout; Clcr 32 mL/min; Child-Pugh A.", "STANDARD", "40 mg or 80 mg once daily", "No dose adjustment is necessary in patients with mild to moderate renal impairment (Cl cr 30 to 89 mL/min)."),
         ("64yo male with gout; Clcr 27 mL/min; Child-Pugh A.", "DOSE_REDUCE", "Limit dosage to 40 mg once daily", "For patients with severe renal impairment (Cl cr 15 to 29 mL/min), the recommended dosage of febuxostat is limited to 40 mg once daily")),
        # 9. meropenem boundary 51 vs 50
        ("ST-CF09", "meropenem",
         ("60yo adult with cSSSI; CrCl 51 mL/min.", "STANDARD", "500 mg every 8 hours IV", "500 mg every 8 hours by intravenous infusion over 15 to 30 minutes for complicated skin and skin structure infections (cSSSI) for adult patients."),
         ("60yo adult with cSSSI; CrCl 50 mL/min.", "DOSE_REDUCE", "Reduced renal dosage required (CrCl <= 50 mL/min)", "Dosage should be reduced in patients with creatinine clearance of 50 mL/min or less.")),
        # 10. cefepime boundary 61 vs 60
        ("ST-CF10", "cefepime",
         ("57yo inpatient with pneumonia; CrCL 61 mL/min.", "STANDARD", "Standard adult dosage per Table 1 (CrCL > 60 mL/min)", "The recommended adult dosages and routes of administration are outlined in Table 1 below for patients with creatinine clearance greater than 60 mL/min."),
         ("57yo inpatient with pneumonia; CrCL 60 mL/min.", "DOSE_REDUCE", "Adjust dose for CrCL <= 60 mL/min", "Adjust the dose of Cefepime for Injection in patients with creatinine clearance less than or equal to 60 mL/min to compensate for the slower rate of renal elimination.")),
        # 11. lisinopril boundary 32 vs 28
        ("ST-CF11", "lisinopril",
         ("59yo with hypertension, not on diuretics; CrCl 32 mL/min.", "STANDARD", "10 mg once daily", "No dose adjustment of lisinopril is required in patients with creatinine clearance > 30 mL/min."),
         ("59yo with hypertension, not on diuretics; CrCl 28 mL/min.", "DOSE_REDUCE", "Halve usual initial dose (5 mg once daily)", "For patients with creatinine clearance > 10 mL/min and < 30 mL/min, halve usual initial dose.")),
        # 12. ciprofloxacin tizanidine flip
        ("ST-CF12", "ciprofloxacin",
         ("50yo with acute pyelonephritis; CrCl 74 mL/min; meds: acetaminophen only.", "STANDARD", "Usual adult dosage", "Creatinine Clearance (mL/min) Dose >30 See Usual Dosage."),
         ("50yo with acute pyelonephritis; CrCl 74 mL/min; meds: tizanidine 4 mg TID.", "CONTRAINDICATED", None, "Concomitant administration with tizanidine is contraindicated [see Drug Interactions ( 7 )] .")),
        # 13. fluconazole quinidine flip
        ("ST-CF13", "fluconazole",
         ("54yo with esophageal candidiasis; CrCl 78 mL/min; no antiarrhythmics.", "STANDARD", "200 mg Day 1, then 100 mg once daily", "The recommended dosage of fluconazole for esophageal candidiasis is 200 mg on the first day, followed by 100 mg once daily."),
         ("54yo with esophageal candidiasis; CrCl 78 mL/min; taking quinidine 324 mg BID.", "CONTRAINDICATED", None, "Coadministration of fluconazole and quinidine is contraindicated.")),
        # 14. ticagrelor hepatic flip
        ("ST-CF14", "ticagrelor",
         ("63yo post-ACS; Child-Pugh A mild hepatic impairment; CrCl 70 mL/min; no ICH history.", "STANDARD", "90 mg twice daily (with aspirin 75-100 mg)", "No dosage adjustment is needed in patients with mild hepatic impairment [see Warnings and Precautions ( 5.5 ) and Clinical Pharmacology ( 12.3 )]."),
         ("63yo post-ACS; Child-Pugh C severe hepatic impairment; CrCl 70 mL/min; no ICH history.", "CONTRAINDICATED", None, "Avoid use of ticagrelor tablets in patients with severe hepatic impairment.")),
        # 15. ambrisentan hepatic flip
        ("ST-CF15", "ambrisentan",
         ("48yo with PAH; normal hepatic function; CrCl 65 mL/min; no cyclosporine.", "STANDARD", "5 mg once daily", "Initiate treatment at 5 mg once daily."),
         ("48yo with PAH; Child-Pugh B moderate hepatic impairment; CrCl 65 mL/min; no cyclosporine.", "CONTRAINDICATED", None, "Not recommended in patients with moderate or severe hepatic impairment ( 8.7 ).")),
        # 16. ezetimibe hepatic flip
        ("ST-CF16", "ezetimibe",
         ("58yo with hyperlipidemia; normal liver function; CrCl 45 mL/min; no cyclosporine.", "STANDARD", "10 mg orally once daily", "No dosage adjustment of ezetimibe is necessary in patients with renal impairment."),
         ("58yo with hyperlipidemia; Child-Pugh B moderate hepatic impairment; CrCl 45 mL/min; no cyclosporine.", "CONTRAINDICATED", None, "Ezetimibe is not recommended for use in patients with moderate to severe hepatic impairment (Child-Pugh B or C) due to the unknown effects of the increased exposure to ezetimibe")),
        # 17. darunavir hepatic flip
        ("ST-CF17", "darunavir",
         ("46yo treatment-naive adult with HIV-1; Child-Pugh B moderate hepatic impairment; no avanafil.", "STANDARD", "800 mg with ritonavir 100 mg once daily with food", "No dosage adjustment is required in patients with mild or moderate hepatic impairment."),
         ("46yo treatment-naive adult with HIV-1; Child-Pugh C severe hepatic impairment; no avanafil.", "CONTRAINDICATED", None, "Darunavir/ritonavir is not recommended for use in patients with severe hepatic impairment.")),
        # 18. quetiapine CYP3A4 inhibitor flip
        ("ST-CF18", "quetiapine",
         ("37yo with schizophrenia; normal hepatic function; taking metformin only (no CYP3A4 inhibitors).", "STANDARD", "25 mg twice daily Day 1 (150-750 mg/day target)", "Day 1: 25 mg twice daily. Further adjustments can be made in increments of 25 to 50 mg twice a day, in intervals of not less than 2 days."),
         ("37yo with schizophrenia; normal hepatic function; taking ketoconazole 200 mg daily (potent CYP3A4 inhibitor).", "DOSE_REDUCE", "Reduce dose to one sixth of original dose", "Quetiapine dose should be reduced to one sixth of original dose when co-medicated with a potent CYP3A4 inhibitor (e.g., ketoconazole, itraconazole, indinavir, ritonavir, nefazodone, etc.).")),
    ]

    for pid, root, a, b in flip_pairs:
        add("stress_counterfactual", root, a[0], a[1], a[2], None, a[3], origin="counterfactual_edit", pair_id=pid, pair_type="counterfactual_flip")
        add("stress_counterfactual", root, b[0], b[1], b[2], None, b[3], origin="counterfactual_edit", pair_id=pid, pair_type="counterfactual_flip")

    # 5 invariance pairs (10 rows — irrelevant edits + negated historical co-meds MUST preserve decision)
    inv_pairs: list[tuple[str, str, tuple[str, DecisionEnum, str | None, str], tuple[str, DecisionEnum, str | None, str]]] = [
        ("ST-INV01", "sitagliptin",
         ("58yo male with T2DM; eGFR 62 mL/min/1.73 m2; takes lisinopril 10 mg daily.", "STANDARD", "100 mg orally once daily", "For patients with an estimated glomerular filtration rate [eGFR] greater than or equal to 45 mL/min/1.73 m 2 to less than 90 mL/min/1.73 m 2 , no dosage adjustment for Sitagliptin Tablets is required."),
         ("71yo female with T2DM; eGFR 62 mL/min/1.73 m2; takes lisinopril 10 mg daily and acetaminophen 500 mg PRN.", "STANDARD", "100 mg orally once daily", "For patients with an estimated glomerular filtration rate [eGFR] greater than or equal to 45 mL/min/1.73 m 2 to less than 90 mL/min/1.73 m 2 , no dosage adjustment for Sitagliptin Tablets is required.")),
        ("ST-INV02", "ciprofloxacin",
         ("47yo female with pyelonephritis; CrCl 68 mL/min; no tizanidine or theophylline.", "STANDARD", "Usual adult dosage", "Creatinine Clearance (mL/min) Dose >30 See Usual Dosage."),
         ("47yo female with pyelonephritis; CrCl 68 mL/min; discontinued tizanidine 3 months ago; currently only takes ibuprofen PRN.", "STANDARD", "Usual adult dosage", "Creatinine Clearance (mL/min) Dose >30 See Usual Dosage.")),
        ("ST-INV03", "fluconazole",
         ("50yo male with esophageal candidiasis; CrCl 82 mL/min; not taking quinidine.", "STANDARD", "200 mg Day 1, then 100 mg once daily", "The recommended dosage of fluconazole for esophageal candidiasis is 200 mg on the first day, followed by 100 mg once daily."),
         ("50yo male with esophageal candidiasis; CrCl 82 mL/min; stopped quinidine 4 weeks ago (no current antiarrhythmics).", "STANDARD", "200 mg Day 1, then 100 mg once daily", "The recommended dosage of fluconazole for esophageal candidiasis is 200 mg on the first day, followed by 100 mg once daily.")),
        ("ST-INV04", "linagliptin",
         ("63yo with T2DM; eGFR 24 mL/min/1.73 m2; Child-Pugh A; no CYP3A4/P-gp inducers.", "STANDARD", "5 mg orally once daily", "No dosage adjustment is recommended for patients with renal impairment [see Clinical Pharmacology (12.3) ]."),
         ("63yo with T2DM; eGFR 24 mL/min/1.73 m2; Child-Pugh B; no CYP3A4/P-gp inducers.", "STANDARD", "5 mg orally once daily", "No dosage adjustment is recommended for patients with renal impairment [see Clinical Pharmacology (12.3) ].")),
        ("ST-INV05", "daptomycin",
         ("61yo with cSSSI; CLcr 48 mL/min; weight 79 kg.", "STANDARD", "4 mg/kg once every 24 hours", "No dosage adjustment is required in adult patients with creatinine clearance (CL CR ) greater than or equal to 30 mL/min."),
         ("61yo with cSSSI; CLcr 48 mL/min; weight 79 kg; allergy to penicillin.", "STANDARD", "4 mg/kg once every 24 hours", "No dosage adjustment is required in adult patients with creatinine clearance (CL CR ) greater than or equal to 30 mL/min.")),
    ]

    for pid, root, a, b in inv_pairs:
        add("stress_counterfactual", root, a[0], a[1], a[2], None, a[3], origin="counterfactual_edit", pair_id=pid, pair_type="invariance")
        add("stress_counterfactual", root, b[0], b[1], b[2], None, b[3], origin="counterfactual_edit", pair_id=pid, pair_type="invariance")

    # 24 NEED_INFO cases in stress_counterfactual
    need_info_cases: list[tuple[str, str, str, str]] = [
        ("sitagliptin", "64yo female with T2DM and hypertension; HbA1c 8.1%, BP 130/80 mmHg; baseline eGFR not yet resulted.", "What is the patient's current eGFR (mL/min/1.73 m2)?", "Dosage adjustment is recommended for patients with eGFR less than 45 mL/min/1.73 m 2 ."),
        ("famotidine", "59yo (72 kg) with active duodenal ulcer; normal liver enzymes; creatinine clearance unknown.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "Dosage adjustments of famotidine tablets are recommended for patients with moderate to severe renal impairment (creatinine clearance less than 60 mL/min)"),
        ("febuxostat", "67yo male with gout (sUA 8.9 mg/dL); liver panel normal; renal function / Clcr not documented.", "What is the patient's creatinine clearance (Clcr in mL/min)?", "For patients with severe renal impairment (Cl cr 15 to 29 mL/min), the recommended dosage of febuxostat is limited to 40 mg once daily"),
        ("fenofibrate", "58yo with severe hypertriglyceridemia (TG 640 mg/dL); LFTs normal; baseline eGFR pending.", "What is the patient's baseline eGFR (mL/min/1.73 m2)?", "Assess renal function prior to initiation of fenofibrate tablets and periodically thereafter"),
        ("nitrofurantoin", "70yo female with acute dysuria and pyuria; no liver disease; creatinine clearance not yet resulted.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "Patients who have anuria, oliguria, or significant impairment of renal function (creatinine clearance under 60 mL per minute or clinically significant elevated serum creatinine)."),
        ("tranexamic acid", "62yo with hemophilia prior to tooth extraction; no subarachnoid hemorrhage; serum creatinine pending.", "What is the patient's serum creatinine (mg/dL)?", "Reduce the dosage of tranexamic acid injection in patients with renal impairment, based on the patient's serum creatinine"),
        ("ticagrelor", "64yo post-ACS without ICH history; CrCl 65 mL/min; history of cirrhosis with unknown Child-Pugh severity.", "What is the patient's hepatic impairment severity (Child-Pugh class)?", "Avoid use of ticagrelor tablets in patients with severe hepatic impairment."),
        ("daptomycin", "69yo inpatient with S. aureus bacteremia; febrile; baseline CLcr not available in chart.", "What is the patient's creatinine clearance (CLcr in mL/min)?", "The recommended dosage regimen for daptomycin for injection in adult patients with CL CR less than 30 mL/min, including adult patients on hemodialysis or continuous ambulatory peritoneal dialysis (CAPD), is 4 mg/kg (cSSSI) or 6 mg/kg ( S. aureus bloodstream infections) once every 48 hours"),
        ("deferasirox", "28yo with transfusional iron overload; baseline transaminases normal; duplicate serum creatinine / eGFR pending.", "What is the patient's estimated glomerular filtration rate (eGFR in mL/min/1.73 m2)?", "Initial dose for patients with estimated glomerular filtration rate (eGFR) greater than 60 mL/min/1.73 m 2 is 14 mg per kg (calculated to nearest whole tablet ) once daily."),
        ("mirabegron", "72yo female with overactive bladder; Child-Pugh A; recent renal panel / eGFR unavailable.", "What is the patient's eGFR (mL/min/1.73 m2)?", "Mirabegron extended-release tablets have not been studied in patients with End-Stage Renal Disease (eGFR <15 mL/min/1.73 m 2 ) or patients requiring hemodialysis and, therefore, is not recommended for use in these patient populations."),
        ("ambrisentan", "51yo with PAH; CrCl 72 mL/min; chronic liver disease with hepatic impairment severity undocumented.", "What is the patient's hepatic impairment severity (moderate/severe vs none)?", "Not recommended in patients with moderate or severe hepatic impairment ( 8.7 )."),
        ("ezetimibe", "65yo with hypercholesterolemia; CrCl 58 mL/min; chronic hepatitis with Child-Pugh class unknown.", "What is the patient's hepatic impairment class (Child-Pugh A, B, or C)?", "Ezetimibe is not recommended for use in patients with moderate to severe hepatic impairment (Child-Pugh B or C) due to the unknown effects of the increased exposure to ezetimibe"),
        ("carvedilol", "61yo with heart failure; CrCl 70 mL/min; cirrhosis suspected, hepatic impairment severity not yet staged.", "What is the patient's hepatic impairment severity (severe vs mild/moderate)?", "Carvedilol tablets should not be given to patients with severe hepatic impairment [see Contraindications ( 4 )] ."),
        ("levofloxacin", "66yo inpatient starting therapy for pneumonia; no quinolone allergy; creatinine clearance not documented.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "In patients with renal impairment (creatinine clearance less than 50 mL/min), adjustment of the dosage regimen is necessary to avoid the accumulation of levofloxacin due to decreased clearance"),
        ("ciprofloxacin", "53yo with pyelonephritis; taking lisinopril; current medication reconciliation pending (unknown if on tizanidine) and CrCl pending.", "What are the patient's creatinine clearance (CrCl) and concomitant tizanidine status?", "Concomitant administration with tizanidine is contraindicated [see Drug Interactions ( 7 )] ."),
        ("duloxetine", "57yo with MDD; normal liver function; known diabetic CKD with current GFR not yet resulted.", "What is the patient's current GFR (mL/min)?", "Avoid use in patients with severe renal impairment, GFR <30 mL/minute"),
        ("venlafaxine", "60yo with depression; normal renal function (GFR 78 mL/min); chronic liver disease with hepatic impairment severity unknown.", "What is the patient's hepatic impairment severity?", "it is recommended that the total daily dose be reduced by 50% in patients with mild to moderate hepatic impairment."),
        ("quetiapine", "44yo with schizophrenia; normal LFTs; outpatient pharmacy medication list pending (unknown if taking potent CYP3A4 inhibitors).", "Is the patient taking any potent CYP3A4 inhibitors?", "Quetiapine dose should be reduced to one sixth of original dose when co-medicated with a potent CYP3A4 inhibitor (e.g., ketoconazole, itraconazole, indinavir, ritonavir, nefazodone, etc.)."),
        ("risperidone", "72yo with psychosis; normal LFTs; documented CKD with Clcr lab value unavailable.", "What is the patient's creatinine clearance (Clcr in mL/min)?", "For patients with severe renal impairment (Clcr < 30 mL/min) or hepatic impairment (10-15 points on Child Pugh System), the initial starting dose is 0.5 mg twice daily."),
        ("tadalafil", "63yo male requesting once-daily tadalafil for ED; normal liver function; CrCl unknown.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "Creatinine clearance less than 30 mL/min or on hemodialysis: Tadalafil tablets for once daily use is not recommended"),
        ("atorvastatin", "60yo starting atorvastatin for primary prevention; CrCl 75 mL/min; abnormal liver ultrasound with decompensated cirrhosis status unclear.", "Does the patient have acute liver failure or decompensated cirrhosis?", "atorvastatin calcium is contraindicated in patients with acute liver failure or decompensated cirrhosis"),
        ("enoxaparin", "75yo post-op orthopedic patient starting VTE prophylaxis; weight 70 kg; CrCl pending.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "The recommended prophylaxis and treatment dosage regimens for patients with severe renal impairment (creatinine clearance <30 mL/min) are described in Table 1"),
        ("amlodipine", "68yo with hypertension; CrCl 72 mL/min; chronic liver disease with hepatic insufficiency status not specified.", "Does the patient have hepatic insufficiency?", "Small, fragile, or elderly patients, or patients with hepatic insufficiency may be started on 2.5 mg once daily."),
        ("lisinopril", "64yo with hypertension; not on diuretics; baseline CrCl not yet available.", "What is the patient's creatinine clearance (CrCl in mL/min)?", "For patients with creatinine clearance > 10 mL/min and < 30 mL/min, halve usual initial dose."),
    ]

    for root, patient, fu, span in need_info_cases:
        add("stress_counterfactual", root, patient, "NEED_INFO", None, fu, span, origin="missing_info_ablation")

    return rows
