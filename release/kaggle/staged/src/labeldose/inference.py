"""Adapter-aware inference and model loader for LabelDose (Qwen/Qwen3.5-0.8B)."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from labeldose.prompts import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DEFAULT_MAX_NEW_TOKENS,
    format_chat_prompt,
)
from labeldose.schemas import LabelDoseInput

AdapterLayout = Literal["causal_lm", "image_text_to_text"]


@dataclass(frozen=True)
class AdapterInspection:
    adapter_dir: Path
    layout: AdapterLayout
    lora_keys: tuple[str, ...]
    all_keys: tuple[str, ...]
    adapter_config: dict[str, Any]


@dataclass(frozen=True)
class GenerationResult:
    raw_text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def inspect_adapter(adapter_dir: str | Path) -> AdapterInspection:
    """Inspect adapter_config.json and adapter_model.safetensors to determine model layout."""
    path = Path(adapter_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {path}")

    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"adapter_config.json missing in {path}")
    with open(config_path, "r", encoding="utf-8") as f:
        adapter_config = json.load(f)

    safetensors_path = path / "adapter_model.safetensors"
    bin_path = path / "adapter_model.bin"

    all_keys: list[str] = []
    if safetensors_path.is_file():
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            all_keys = sorted(f.keys())
    elif bin_path.is_file():
        state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        all_keys = sorted(state.keys())
    else:
        raise FileNotFoundError(
            f"Neither adapter_model.safetensors nor adapter_model.bin found in {path}"
        )

    lora_keys = tuple(k for k in all_keys if "lora_" in k)
    if not lora_keys:
        raise ValueError(f"No lora_ keys found in adapter weights at {path}")

    has_vlm_layers = any("model.language_model.layers" in k or "language_model." in k for k in all_keys)
    has_causal_layers = any(
        ("model.layers." in k and "language_model" not in k) for k in all_keys
    )

    if has_vlm_layers and not has_causal_layers:
        layout: AdapterLayout = "image_text_to_text"
    elif has_causal_layers and not has_vlm_layers:
        layout = "causal_lm"
    elif has_vlm_layers:
        layout = "image_text_to_text"
    else:
        arch_hint = " ".join(adapter_config.get("architectures", []) or [])
        if "ConditionalGeneration" in arch_hint or "ImageText" in arch_hint:
            layout = "image_text_to_text"
        else:
            layout = "causal_lm"

    return AdapterInspection(
        adapter_dir=path,
        layout=layout,
        lora_keys=lora_keys,
        all_keys=tuple(all_keys),
        adapter_config=adapter_config,
    )


def _normalize_adapter_key(key: str) -> str:
    return key.replace(".default.", ".")


def verify_adapter_binding(model: PeftModel, inspection: AdapterInspection) -> dict[str, Any]:
    """Assert that non-zero lora_ adapter parameters are bound with zero missing/unexpected keys."""
    model_peft_state = get_peft_model_state_dict(model)
    model_lora_keys = {_normalize_adapter_key(k) for k in model_peft_state if "lora_" in k}
    saved_lora_keys = {_normalize_adapter_key(k) for k in inspection.lora_keys}

    missing = sorted(saved_lora_keys - model_lora_keys)
    unexpected = sorted(model_lora_keys - saved_lora_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"LoRA key mismatch for {inspection.adapter_dir} (layout={inspection.layout}): "
            f"missing={missing[:5]} (total {len(missing)}), "
            f"unexpected={unexpected[:5]} (total {len(unexpected)})"
        )

    lora_params = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    if not lora_params:
        raise RuntimeError(f"No lora_ parameters registered in PeftModel from {inspection.adapter_dir}")

    nonzero_tensors = 0
    total_abs_sum = 0.0
    total_elements = 0
    for _, param in lora_params:
        val = float(param.detach().float().abs().sum().item())
        total_elements += param.numel()
        total_abs_sum += val
        if val > 0.0:
            nonzero_tensors += 1

    if total_abs_sum <= 0.0 or nonzero_tensors == 0:
        raise RuntimeError(
            f"All lora_ adapter parameters have zero weight sum in {inspection.adapter_dir}"
        )

    return {
        "layout": inspection.layout,
        "lora_tensor_count": len(lora_params),
        "nonzero_lora_tensors": nonzero_tensors,
        "total_lora_elements": total_elements,
        "total_lora_abs_sum": round(total_abs_sum, 6),
        "missing_keys": 0,
        "unexpected_keys": 0,
    }


class LabelDoseModelRunner:
    """Adapter-aware batched greedy inference runner for Qwen/Qwen3.5-0.8B."""

    def __init__(
        self,
        *,
        base_model_id: str = BASE_MODEL_ID,
        base_model_revision: str = BASE_MODEL_REVISION,
        adapter_dir: str | Path | None = None,
        layout_override: AdapterLayout | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.base_model_id = base_model_id
        self.base_model_revision = base_model_revision
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or torch.bfloat16
        self.adapter_inspection: AdapterInspection | None = None
        self.adapter_verification: dict[str, Any] | None = None

        if self.adapter_dir is not None:
            self.adapter_inspection = inspect_adapter(self.adapter_dir)
            chosen_layout: AdapterLayout = layout_override or self.adapter_inspection.layout
        else:
            chosen_layout = layout_override or "causal_lm"

        self.layout: AdapterLayout = chosen_layout
        self.checkpoint_version = (
            f"{self.adapter_dir.name}@{base_model_revision[:8]}"
            if self.adapter_dir is not None
            else f"{base_model_id}@{base_model_revision[:8]}"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_id,
            revision=base_model_revision,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        loader_cls = (
            AutoModelForImageTextToText
            if chosen_layout == "image_text_to_text"
            else AutoModelForCausalLM
        )

        load_kwargs: dict[str, Any] = {
            "revision": base_model_revision,
            "dtype": self.dtype,
            "device_map": self.device,
            "use_kernels": False,
        }
        base_model = loader_cls.from_pretrained(base_model_id, **load_kwargs)

        if self.adapter_dir is not None and self.adapter_inspection is not None:
            model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
            self.adapter_verification = verify_adapter_binding(model, self.adapter_inspection)
            self.model = model
        else:
            self.model = base_model

        self.model.eval()

    def build_prompt(
        self,
        item: LabelDoseInput | dict[str, Any],
        *,
        few_shot: bool = False,
    ) -> str:
        if isinstance(item, LabelDoseInput):
            inp = item
        else:
            inp = LabelDoseInput(
                drug_name=item["drug_name"],
                spl_excerpt=item["spl_excerpt"],
                patient_snapshot=item["patient_snapshot"],
                request_id=item.get("request_id") or item.get("id"),
            )
        return format_chat_prompt(
            self.tokenizer,
            inp,
            few_shot=few_shot,
            enable_thinking=False,
            add_generation_prompt=True,
        )

    def generate_batch(
        self,
        items: Sequence[LabelDoseInput | dict[str, Any]],
        *,
        few_shot: bool = False,
        batch_size: int = 8,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        progress_label: str | None = None,
    ) -> list[GenerationResult]:
        if not items:
            return []

        prompts = [self.build_prompt(item, few_shot=few_shot) for item in items]
        results: list[GenerationResult] = []
        self.tokenizer.padding_side = "left"
        total_batches = (len(prompts) + batch_size - 1) // batch_size

        for batch_idx, start in enumerate(range(0, len(prompts), batch_size), start=1):
            batch_prompts = prompts[start : start + batch_size]
            encoded = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
            prompt_seq_len = int(encoded["input_ids"].shape[1])
            prompt_tok_counts = encoded["attention_mask"].sum(dim=1).tolist()
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_dt_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = round(batch_dt_ms / len(batch_prompts), 2)

            for i in range(len(batch_prompts)):
                gen_ids = out_ids[i, prompt_seq_len:]
                # Count non-pad completion tokens
                if self.tokenizer.pad_token_id is not None:
                    non_pad = gen_ids[gen_ids != self.tokenizer.pad_token_id]
                    comp_tokens = int(non_pad.numel())
                else:
                    comp_tokens = int(gen_ids.numel())
                raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                results.append(
                    GenerationResult(
                        raw_text=raw_text,
                        latency_ms=per_item_ms,
                        prompt_tokens=int(prompt_tok_counts[i]),
                        completion_tokens=comp_tokens,
                    )
                )

            if progress_label and (batch_idx % 5 == 0 or batch_idx == total_batches):
                print(
                    f"[{progress_label}] batch {batch_idx}/{total_batches} "
                    f"({len(results)}/{len(prompts)} rows, {batch_dt_ms/1000:.1f}s)",
                    flush=True,
                )

        return results

    def generate_one(
        self,
        item: LabelDoseInput | dict[str, Any],
        *,
        few_shot: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> GenerationResult:
        return self.generate_batch(
            [item],
            few_shot=few_shot,
            batch_size=1,
            max_new_tokens=max_new_tokens,
        )[0]


def verify_batched_parity(
    runner: LabelDoseModelRunner,
    items: Sequence[LabelDoseInput | dict[str, Any]],
    *,
    few_shot: bool = False,
    batch_size: int = 8,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Verify batched greedy inference matches batch_size=1 outputs on the supplied rows."""
    single_outputs = [
        runner.generate_one(item, few_shot=few_shot, max_new_tokens=max_new_tokens).raw_text
        for item in items
    ]
    batched_outputs = [
        res.raw_text
        for res in runner.generate_batch(
            items,
            few_shot=few_shot,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
    ]
    mismatches = [
        {
            "index": idx,
            "single": single_outputs[idx],
            "batched": batched_outputs[idx],
        }
        for idx in range(len(items))
        if single_outputs[idx] != batched_outputs[idx]
    ]
    return {
        "checked_rows": len(items),
        "batch_size": batch_size,
        "exact_match_count": len(items) - len(mismatches),
        "all_match": len(mismatches) == 0,
        "mismatches": mismatches,
    }
