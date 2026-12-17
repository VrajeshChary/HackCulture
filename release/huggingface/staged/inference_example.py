"""Official inference example for LabelDose (Qwen/Qwen3.5-0.8B + Adaption LoRA).

Uses the canonical `labeldose.inference.LabelDoseModelRunner` (which enforces
`HF_HUB_DISABLE_XET=1`, `use_kernels=False` on Windows, `dtype=torch.bfloat16`,
`enable_thinking=False`, `max_new_tokens=512`, and adapter-aware causal/VLM
layout detection) together with `labeldose.guardrails.apply_guardrails`.

For clean external environments without the `labeldose` package installed, a
standalone pure-`transformers` + `peft` reference helper is also included below.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json
from pathlib import Path
from typing import Any

import torch

BASE_MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
BASE_MODEL_REVISION: str = "2fc06364715b967f1860aea9cf38778875588b17"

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


DEFAULT_SAMPLE_DATA: dict[str, str] = {
    "drug_name": "ranolazine",
    "spl_excerpt": (
        "2.1 Dosing Information: Initiate ranolazine extended-release tablet dosing at "
        "500 mg twice daily and increase to 1000 mg twice daily, as needed, based on clinical symptoms. "
        "Limit the maximum dose of ranolazine extended-release tablet to 500 mg twice daily in patients "
        "on moderate CYP3A inhibitors such as diltiazem, verapamil, and erythromycin. "
        "8.6 Use in Patients with Hepatic Impairment: Ranolazine is contraindicated in patients with liver cirrhosis."
    ),
    "patient_snapshot": (
        "67-year-old male with chronic stable angina; CrCl 72 mL/min; no liver cirrhosis; "
        "taking diltiazem 180 mg daily (moderate CYP3A inhibitor)."
    ),
    "request_id": "hf-example-001",
}


def _resolve_prompt_helpers() -> tuple[str, str, str, Any]:
    """Use canonical `labeldose.prompts` when installed, else standalone fallbacks."""
    try:
        from labeldose import prompts as _prompts

        return (
            _prompts.BASE_MODEL_ID,
            _prompts.BASE_MODEL_REVISION,
            _prompts.SYSTEM_PROMPT,
            _prompts.format_user_prompt,
        )
    except ImportError:
        return BASE_MODEL_ID, BASE_MODEL_REVISION, SYSTEM_PROMPT, format_user_prompt


def run_canonical_example(adapter_dir: str | None = None, few_shot: bool = False) -> dict:
    """Run LabelDose using the canonical adapter-aware runner and deterministic guardrails."""
    from labeldose.guardrails import apply_guardrails
    from labeldose.inference import LabelDoseModelRunner
    from labeldose.prompts import BASE_MODEL_ID as _BASE_MODEL_ID
    from labeldose.prompts import BASE_MODEL_REVISION as _BASE_MODEL_REVISION
    from labeldose.schemas import LabelDoseInput

    sample = LabelDoseInput(**DEFAULT_SAMPLE_DATA)
    runner = LabelDoseModelRunner(
        base_model_id=_BASE_MODEL_ID,
        base_model_revision=_BASE_MODEL_REVISION,
        adapter_dir=adapter_dir,
    )
    gen = runner.generate_one(sample, few_shot=few_shot)
    app_resp = apply_guardrails(
        gen.raw_text,
        sample,
        inference_mode="live_adapted" if adapter_dir else "live_base",
        checkpoint_version=runner.checkpoint_version,
        latency_ms=gen.latency_ms,
    )
    return {
        "checkpoint_version": runner.checkpoint_version,
        "layout": runner.layout,
        "adapter_verification": runner.adapter_verification,
        "raw_output": gen.raw_text,
        "verified_response": app_resp.model_dump(),
    }


def run_pure_peft_snippet(adapter_dir: str | None = None) -> str:
    """Standalone reference snippet using only `transformers`, `peft`, and `torch`."""
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    base_model_id, base_model_revision, system_prompt, user_prompt_fn = _resolve_prompt_helpers()
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=base_model_revision)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt_fn(
                DEFAULT_SAMPLE_DATA["drug_name"],
                DEFAULT_SAMPLE_DATA["spl_excerpt"],
                DEFAULT_SAMPLE_DATA["patient_snapshot"],
            ),
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    loader_cls = AutoModelForCausalLM
    if adapter_dir:
        st_path = Path(adapter_dir) / "adapter_model.safetensors"
        if st_path.is_file():
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                if any("language_model." in k for k in f.keys()):
                    loader_cls = AutoModelForImageTextToText

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = loader_cls.from_pretrained(
        base_model_id,
        revision=base_model_revision,
        dtype=torch.bfloat16,
        device_map=device,
        use_kernels=False,
    )
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LabelDose Hugging Face inference example.")
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=None,
        help="Path to extracted Adaption LoRA checkpoint directory (e.g., checkpoints/labeldose_lora).",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Use 3-shot prompt (recommended only when running unadapted base Qwen/Qwen3.5-0.8B).",
    )
    parser.add_argument(
        "--pure-peft",
        action="store_true",
        help="Run the standalone pure-transformers+peft reference snippet instead of LabelDoseModelRunner.",
    )
    parser.add_argument(
        "--dry-run-prompt",
        action="store_true",
        help="Print pinned model constants and sample input without loading model weights.",
    )
    args = parser.parse_args()

    if args.dry_run_prompt:
        base_model_id, base_model_revision, _, _ = _resolve_prompt_helpers()
        try:
            from labeldose.schemas import LabelDoseInput

            sample_payload = LabelDoseInput(**DEFAULT_SAMPLE_DATA).model_dump()
        except ImportError:
            sample_payload = dict(DEFAULT_SAMPLE_DATA)
        print(
            json.dumps(
                {
                    "base_model_id": base_model_id,
                    "base_model_revision": base_model_revision,
                    "adapter_dir": args.adapter_dir,
                    "sample_input": sample_payload,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.pure_peft:
        raw = run_pure_peft_snippet(adapter_dir=args.adapter_dir)
        print(raw)
        return

    result = run_canonical_example(
        adapter_dir=args.adapter_dir,
        few_shot=args.few_shot or (args.adapter_dir is None),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
