"""Canonical prompts, pinned checkpoint constants, and chat formatting for LabelDose."""

from __future__ import annotations

import json
from typing import Any

from labeldose.schemas import LabelDoseInput

BASE_MODEL_ID: str = "Qwen/Qwen3.5-2B"
BASE_MODEL_REVISION: str = "15852e8c16360a2fea060d615a32b45270f8a8fc"
BASE_MODEL_SHORT: str = "Qwen3.5-2B"
DEFAULT_MAX_NEW_TOKENS: int = 512

SYSTEM_PROMPT: str = (
    "You are LabelDose, a clinical decision-support assistant for FDA drug label dosing evaluation. "
    "Given a drug name, an FDA Structured Product Labeling (SPL) excerpt, and a patient clinical snapshot, "
    "return ONLY a single valid JSON object with exact keys: "
    '"decision", "adjusted_dose", "follow_up_question", "verbatim_evidence_span".\n'
    "Rules:\n"
    '1. "decision" MUST be exactly one of: "STANDARD", "DOSE_REDUCE", "CONTRAINDICATED", "MONITOR", "NEED_INFO".\n'
    "2. Apply strict precedence: CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD.\n"
    "3. Check exact numeric boundary inequalities (<, <=, >, >=), multi-criteria rules, and renal/hepatic/CYP/P-gp drug interactions.\n"
    '4. If a decisive clinical parameter required by the SPL excerpt is missing, unknown, or pending such that plausible values change the decision, set "decision": "NEED_INFO", "adjusted_dose": null, and ask one targeted "follow_up_question" ending with "?" naming the missing parameter.\n'
    '5. Set "adjusted_dose" to the exact label-recommended dose/regimen string when decision is "STANDARD" or "DOSE_REDUCE" (and optionally for "MONITOR" if no reduction is needed), or null when decision is "CONTRAINDICATED" or "NEED_INFO".\n'
    '6. Set "follow_up_question" to null for all decisions other than "NEED_INFO".\n'
    '7. Copy "verbatim_evidence_span" (12 to 500 characters) verbatim as an exact substring from the SPL excerpt supporting your decision.\n'
    "8. Output raw JSON only. Do NOT include markdown fences, explanations, or extra keys."
)


def format_user_prompt(
    drug_name: str,
    spl_excerpt: str,
    patient_snapshot: str,
) -> str:
    """Format the canonical user message for LabelDose."""
    return (
        f"Drug: {drug_name.strip()}\n\n"
        f"FDA SPL Excerpt:\n{spl_excerpt.strip()}\n\n"
        f"Patient Snapshot:\n{patient_snapshot.strip()}\n\n"
        "Return JSON:"
    )


# Three compact, diverse few-shot examples modeled strictly on excluded discovery-probe drugs
# (dabigatran, colchicine, metformin) so there is zero overlap with train/val/showcase/sealed_test.
WELL_PROMPTED_FEW_SHOT_MESSAGES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": format_user_prompt(
            drug_name="dabigatran etexilate",
            spl_excerpt=(
                "2.2 Non-valvular Atrial Fibrillation: CrCl >30 mL/min: 150 mg twice daily. "
                "CrCl 15 to 30 mL/min: 75 mg twice daily. "
                "CrCl <15 mL/min or on dialysis: Dosing recommendations cannot be provided."
            ),
            patient_snapshot="71-year-old with NVAF; CrCl 28 mL/min; no concomitant P-gp inhibitors.",
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "decision": "DOSE_REDUCE",
                "adjusted_dose": "75 mg twice daily",
                "follow_up_question": None,
                "verbatim_evidence_span": "CrCl 15 to 30 mL/min: 75 mg twice daily.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": format_user_prompt(
            drug_name="colchicine",
            spl_excerpt=(
                "2 Prophylaxis of Gout Flares: 0.6 mg once or twice daily. "
                "4 CONTRAINDICATIONS: Patients with renal or hepatic impairment should not be given "
                "colchicine tablets in conjunction with P-gp or strong CYP3A4 inhibitors. "
                "8.6 Mild to moderate renal impairment: monitor closely."
            ),
            patient_snapshot=(
                "62-year-old starting gout prophylaxis; CrCl 45 mL/min; "
                "taking clarithromycin (strong CYP3A4 and P-gp inhibitor)."
            ),
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "decision": "CONTRAINDICATED",
                "adjusted_dose": None,
                "follow_up_question": None,
                "verbatim_evidence_span": (
                    "Patients with renal or hepatic impairment should not be given "
                    "colchicine tablets in conjunction with P-gp or strong CYP3A4 inhibitors."
                ),
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": format_user_prompt(
            drug_name="metformin hydrochloride",
            spl_excerpt=(
                "2.3 Renal Impairment: Prior to initiation, assess renal function with eGFR. "
                "Contraindicated in patients with an eGFR below 30 mL/minute/1.73 m2. "
                "Initiation is not recommended in patients with eGFR between 30 to 45 mL/minute/1.73 m2."
            ),
            patient_snapshot="54-year-old starting therapy for T2DM; BP 128/78 mmHg; baseline eGFR pending.",
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "decision": "NEED_INFO",
                "adjusted_dose": None,
                "follow_up_question": "What is the patient's current eGFR (mL/min/1.73 m2)?",
                "verbatim_evidence_span": (
                    "Prior to initiation, assess renal function with eGFR. "
                    "Contraindicated in patients with an eGFR below 30 mL/minute/1.73 m2."
                ),
            },
            ensure_ascii=False,
        ),
    },
]


def _unpack_input(
    input_or_drug: LabelDoseInput | str,
    spl_excerpt: str | None = None,
    patient_snapshot: str | None = None,
) -> tuple[str, str, str]:
    if isinstance(input_or_drug, LabelDoseInput):
        return (
            input_or_drug.drug_name,
            input_or_drug.spl_excerpt,
            input_or_drug.patient_snapshot,
        )
    if spl_excerpt is None or patient_snapshot is None:
        raise ValueError("spl_excerpt and patient_snapshot are required when passing drug_name string")
    return input_or_drug, spl_excerpt, patient_snapshot


def build_chat_messages(
    input_or_drug: LabelDoseInput | str,
    spl_excerpt: str | None = None,
    patient_snapshot: str | None = None,
    *,
    few_shot: bool = False,
) -> list[dict[str, str]]:
    """Build canonical chat messages for base/adapted inference or SFT."""
    drug, spl, patient = _unpack_input(input_or_drug, spl_excerpt, patient_snapshot)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        messages.extend(WELL_PROMPTED_FEW_SHOT_MESSAGES)
    messages.append({"role": "user", "content": format_user_prompt(drug, spl, patient)})
    return messages


def format_chat_prompt(
    tokenizer: Any,
    input_or_drug: LabelDoseInput | str,
    spl_excerpt: str | None = None,
    patient_snapshot: str | None = None,
    *,
    few_shot: bool = False,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Apply the Qwen3.5 chat template with explicit enable_thinking=False by default."""
    messages = build_chat_messages(
        input_or_drug,
        spl_excerpt,
        patient_snapshot,
        few_shot=few_shot,
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def format_sft_example(row: dict[str, Any]) -> dict[str, str]:
    """Canonical prompt/completion formatting for Adaption instruction SFT."""
    user_text = format_user_prompt(
        drug_name=row["drug_name"],
        spl_excerpt=row["spl_excerpt"],
        patient_snapshot=row["patient_snapshot"],
    )
    prompt_text = f"{SYSTEM_PROMPT}\n\n{user_text}"
    expected = row["expected"]
    completion_text = json.dumps(
        {
            "decision": expected["decision"],
            "adjusted_dose": expected.get("adjusted_dose"),
            "follow_up_question": expected.get("follow_up_question"),
            "verbatim_evidence_span": expected["verbatim_evidence_span"],
        },
        ensure_ascii=False,
    )
    return {"prompt": prompt_text, "completion": completion_text}
