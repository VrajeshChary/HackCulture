"""FastAPI server and inference/replay runtime for the LabelDose Interactive Showcase."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from labeldose.baselines.rule_baseline import predict_rule_baseline
from labeldose.guardrails import apply_guardrails
from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION, BASE_MODEL_SHORT, format_user_prompt
from labeldose.schemas import (
    DISCLAIMER_TEXT,
    MAX_DRUG_NAME_CHARS,
    MAX_HTTP_BODY_BYTES,
    MAX_LIMITS,
    MAX_PATIENT_SNAPSHOT_CHARS,
    MAX_PROMPT_TOKENS,
    MAX_SPL_EXCERPT_CHARS,
    AnalyzeCompareResponse,
    LabelDoseAppResponse,
    LabelDoseErrorResponse,
    LabelDoseInput,
    collapse_whitespace,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_APP_DIR = REPO_ROOT / "app"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "checkpoints" / "labeldose_lora"
DEFAULT_SHOWCASE_PATH = REPO_ROOT / "data" / "splits" / "showcase.jsonl"
DEFAULT_REPLAY_PATH = REPO_ROOT / "results" / "predictions" / "showcase_replay.json"
DEFAULT_BENCHMARK_PATH = REPO_ROOT / "results" / "benchmark_results.json"
DEFAULT_EDGE_CASE_PATH = REPO_ROOT / "results" / "edge_case_report.json"

DEFAULT_TIMEOUT_SECONDS = 15.0
RULE_BASELINE_CHECKPOINT_VERSION = "rule-baseline-v1.0"


class AnalyzeRequest(LabelDoseInput):
    """HTTP payload for POST /api/analyze."""

    mode: Literal["auto", "live", "replay"] = Field(default="auto")
    compare_base: bool = Field(default=True)


def _compute_input_hash(drug_name: str, spl_excerpt: str, patient_snapshot: str) -> str:
    canonical = (
        f"{drug_name.strip().lower()}||"
        f"{spl_excerpt.strip()}||"
        f"{patient_snapshot.strip()}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compute_normalized_hash(drug_name: str, spl_excerpt: str, patient_snapshot: str) -> str:
    canonical = (
        f"{collapse_whitespace(drug_name).lower()}||"
        f"{collapse_whitespace(spl_excerpt).lower()}||"
        f"{collapse_whitespace(patient_snapshot).lower()}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _adapter_files_present(adapter_dir: Path | None) -> bool:
    if adapter_dir is None or not adapter_dir.is_dir():
        return False
    cfg = adapter_dir / "adapter_config.json"
    weights = (adapter_dir / "adapter_model.safetensors").is_file() or (
        adapter_dir / "adapter_model.bin"
    ).is_file()
    return cfg.is_file() and weights


def _error_response(
    status_code: int,
    error_code: Literal[
        "EMPTY_INPUT",
        "INPUT_TOO_LARGE",
        "INVALID_ENCODING",
        "MALFORMED_REQUEST",
        "MODEL_UNAVAILABLE",
        "INFERENCE_TIMEOUT",
        "INVALID_MODEL_OUTPUT",
    ],
    message: str,
    *,
    recoverable: bool = True,
) -> JSONResponse:
    payload = LabelDoseErrorResponse(
        error_code=error_code,
        message=message,
        max_limits=dict(MAX_LIMITS),
        recoverable=recoverable,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _build_impact_summary(
    *,
    adapted: LabelDoseAppResponse,
    base: LabelDoseAppResponse | None,
    rule_baseline: LabelDoseAppResponse | None,
    is_adapted_pending: bool = False,
) -> str:
    parts: list[str] = []
    if adapted.inference_mode == "live_adapted":
        parts.append(
            f"LabelDose (live adapted {adapted.checkpoint_version}) resolved {adapted.decision}"
            + (f" ({adapted.adjusted_dose})" if adapted.adjusted_dose else "")
            + "."
        )
    elif adapted.inference_mode == "saved_replay":
        if is_adapted_pending:
            parts.append(
                f"Saved showcase replay returned {adapted.decision}"
                + (f" ({adapted.adjusted_dose})" if adapted.adjusted_dose else "")
                + " via deterministic Rule Baseline replay (adapted LoRA checkpoint pending M3 export)."
            )
        else:
            parts.append(
                f"LabelDose (saved replay of {adapted.checkpoint_version}) resolved {adapted.decision}"
                + (f" ({adapted.adjusted_dose})" if adapted.adjusted_dose else "")
                + "."
            )
    else:
        parts.append(
            f"Live adapted checkpoint is offline; deterministic Rule Baseline fallback returned {adapted.decision}"
            + (f" ({adapted.adjusted_dose})" if adapted.adjusted_dose else "")
            + "."
        )

    if base is not None:
        if adapted.decision != base.decision:
            if adapted.decision == "NEED_INFO" and base.decision in {"MONITOR", "STANDARD"}:
                parts.append(
                    f"Unlike Base {BASE_MODEL_SHORT} (which guessed {base.decision}), LabelDose abstained safely "
                    "and asked for the missing decisive clinical parameter."
                )
            elif adapted.decision == "CONTRAINDICATED" and base.decision in {"STANDARD", "MONITOR", "DOSE_REDUCE"}:
                parts.append(
                    f"Critical safety divergence: Base {BASE_MODEL_SHORT} predicted {base.decision}, "
                    "whereas LabelDose flagged CONTRAINDICATED from the label rule."
                )
            elif adapted.decision == "STANDARD" and base.decision == "MONITOR":
                parts.append(
                    f"Base {BASE_MODEL_SHORT} collapsed to MONITOR despite normal/adequate patient criteria, "
                    "whereas LabelDose resolved STANDARD dosing."
                )
            else:
                parts.append(
                    f"Decision diverged from Base {BASE_MODEL_SHORT} ({base.decision} vs {adapted.decision})."
                )
        else:
            parts.append(f"Agreed with Base {BASE_MODEL_SHORT} on {adapted.decision}.")

    if rule_baseline is not None and rule_baseline.decision != adapted.decision:
        parts.append(
            f"Rule Baseline regex diverged with {rule_baseline.decision}"
            + (f" ({rule_baseline.adjusted_dose})" if rule_baseline.adjusted_dose else "")
            + "."
        )

    if adapted.guardrail_flags:
        parts.append(f"Guardrails active: {', '.join(adapted.guardrail_flags)}.")

    return " ".join(parts)


class LabelDoseRuntime:
    """Thread-safe runtime managing replay data, benchmark artifacts, and optional live runners."""

    def __init__(
        self,
        *,
        app_dir: Path = DEFAULT_APP_DIR,
        adapter_dir: Path | None = None,
        showcase_path: Path = DEFAULT_SHOWCASE_PATH,
        replay_path: Path = DEFAULT_REPLAY_PATH,
        benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
        edge_case_path: Path = DEFAULT_EDGE_CASE_PATH,
        enable_live: bool | None = None,
        preload_live: bool = False,
        inference_timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
        base_runner: Any | None = None,
        adapted_runner: Any | None = None,
    ) -> None:
        self.app_dir = Path(app_dir)
        env_adapter = os.environ.get("LABELDOSE_ADAPTER_DIR")
        self.adapter_dir = (
            Path(adapter_dir)
            if adapter_dir is not None
            else (Path(env_adapter) if env_adapter else DEFAULT_ADAPTER_DIR)
        )
        self.showcase_path = Path(showcase_path)
        self.replay_path = Path(replay_path)
        self.benchmark_path = Path(benchmark_path)
        self.edge_case_path = Path(edge_case_path)

        if enable_live is None:
            env_live = os.environ.get("LABELDOSE_ENABLE_LIVE", "1").strip().lower()
            self.enable_live = env_live not in {"0", "false", "no", "off"}
        else:
            self.enable_live = bool(enable_live)

        self.inference_timeout_s = float(
            os.environ.get("LABELDOSE_TIMEOUT_S", str(inference_timeout_s))
        )

        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="labeldose-infer")

        self.base_runner: Any | None = base_runner
        self.adapted_runner: Any | None = adapted_runner
        self._base_load_failed = False
        self._adapted_load_failed = False

        # Keyed cache: (input_hash, checkpoint_version) -> LabelDoseAppResponse
        self._response_cache: dict[tuple[str, str], LabelDoseAppResponse] = {}
        self._cache_lock = threading.Lock()

        # Loaded replay index
        self._replay_mtime: float | None = None
        self._replay_payload: dict[str, Any] | None = None
        self._replay_by_id: dict[str, dict[str, Any]] = {}
        self._replay_by_hash: dict[str, dict[str, Any]] = {}
        self._replay_by_norm_hash: dict[str, dict[str, Any]] = {}

        self._reload_replay_if_needed()

        if preload_live and self.enable_live:
            self.ensure_adapted_runner()
            self.ensure_base_runner()

    def _reload_replay_if_needed(self) -> None:
        if not self.replay_path.is_file():
            self._replay_payload = None
            self._replay_by_id = {}
            self._replay_by_hash = {}
            self._replay_by_norm_hash = {}
            return
        mtime = self.replay_path.stat().st_mtime
        if self._replay_mtime == mtime and self._replay_payload is not None:
            return
        with open(self.replay_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        by_id: dict[str, dict[str, Any]] = {}
        by_hash: dict[str, dict[str, Any]] = {}
        by_norm: dict[str, dict[str, Any]] = {}
        for item in payload.get("items", []):
            by_id[item["id"]] = item
            h = _compute_input_hash(
                item["drug_name"], item["spl_excerpt"], item["patient_snapshot"]
            )
            nh = _compute_normalized_hash(
                item["drug_name"], item["spl_excerpt"], item["patient_snapshot"]
            )
            by_hash[h] = item
            by_norm[nh] = item
        self._replay_payload = payload
        self._replay_by_id = by_id
        self._replay_by_hash = by_hash
        self._replay_by_norm_hash = by_norm
        self._replay_mtime = mtime

    def is_live_adapted_available(self) -> bool:
        if self.adapted_runner is not None:
            return True
        return (
            self.enable_live
            and not self._adapted_load_failed
            and _adapter_files_present(self.adapter_dir)
        )

    def is_live_base_available(self) -> bool:
        if self.base_runner is not None:
            return True
        return self.enable_live and not self._base_load_failed

    def active_checkpoint_version(self) -> str:
        if self.adapted_runner is not None:
            return str(self.adapted_runner.checkpoint_version)
        if _adapter_files_present(self.adapter_dir):
            return f"{self.adapter_dir.name}@{BASE_MODEL_REVISION[:8]}"
        self._reload_replay_if_needed()
        if self._replay_payload and self._replay_payload.get("adapter_checkpoint"):
            return str(self._replay_payload["adapter_checkpoint"])
        return f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION[:8]}"

    def ensure_adapted_runner(self) -> Any | None:
        if self.adapted_runner is not None:
            return self.adapted_runner
        if not self.enable_live or self._adapted_load_failed:
            return None
        if not _adapter_files_present(self.adapter_dir):
            return None
        with self._load_lock:
            if self.adapted_runner is not None:
                return self.adapted_runner
            try:
                from labeldose.inference import LabelDoseModelRunner

                self.adapted_runner = LabelDoseModelRunner(adapter_dir=self.adapter_dir)
                return self.adapted_runner
            except Exception:
                self._adapted_load_failed = True
                return None

    def ensure_base_runner(self) -> Any | None:
        if self.base_runner is not None:
            return self.base_runner
        if not self.enable_live or self._base_load_failed:
            return None
        with self._load_lock:
            if self.base_runner is not None:
                return self.base_runner
            try:
                from labeldose.inference import LabelDoseModelRunner

                self.base_runner = LabelDoseModelRunner(adapter_dir=None)
                return self.base_runner
            except Exception:
                self._base_load_failed = True
                return None

    def get_health_payload(self) -> dict[str, Any]:
        self._reload_replay_if_needed()
        items = (self._replay_payload or {}).get("items", [])
        adapted_replay_count = sum(1 for it in items if it.get("adapted_complete_app") is not None)
        return {
            "status": "ok",
            "checkpoint_version": self.active_checkpoint_version(),
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "live_base_available": self.is_live_base_available(),
            "live_base_loaded": self.base_runner is not None,
            "live_adapted_available": self.is_live_adapted_available(),
            "live_adapted_loaded": self.adapted_runner is not None,
            "replay_available": bool(items),
            "replay_row_count": len(items),
            "adapted_replay_available": adapted_replay_count > 0,
            "adapter_dir_present": _adapter_files_present(self.adapter_dir),
            "disclaimer": DISCLAIMER_TEXT,
        }

    def get_showcase_payload(self) -> dict[str, Any]:
        self._reload_replay_if_needed()
        showcase_rows: list[dict[str, Any]] = []
        if self.showcase_path.is_file():
            with open(self.showcase_path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        showcase_rows.append(json.loads(s))

        if not showcase_rows and self._replay_payload:
            showcase_rows = list(self._replay_payload.get("items", []))

        enriched_items: list[dict[str, Any]] = []
        for row in showcase_rows:
            rid = row["id"]
            replay_item = self._replay_by_id.get(rid, {})
            story_step = replay_item.get("story_step")
            if not story_step:
                if rid.startswith("SC-CASE1"):
                    story_step = "Case 1: Ordinary Workflow"
                elif rid.startswith("SC-CASE2"):
                    story_step = "Case 2: Single Decisive Fact Reversal"
                elif rid.startswith("SC-CASE3"):
                    story_step = "Case 3: Missing-Evidence NEED_INFO"
                else:
                    story_step = "Additional"

            base_rec = replay_item.get("well_prompted_base")
            if isinstance(base_rec, dict):
                base_rec = dict(base_rec)
                base_rec["inference_mode"] = "saved_replay"

            adapted_rec = replay_item.get("adapted_complete_app")
            if isinstance(adapted_rec, dict):
                adapted_rec = dict(adapted_rec)
                adapted_rec["inference_mode"] = "saved_replay"

            enriched_items.append(
                {
                    "id": rid,
                    "story_step": story_step,
                    "slice": row.get("slice"),
                    "pair_id": row.get("pair_id"),
                    "pair_type": row.get("pair_type"),
                    "source_id": row.get("source_id"),
                    "source_license": row.get("source_license", "CC0-1.0"),
                    "generic_root": row.get("generic_root"),
                    "drug_name": row["drug_name"],
                    "spl_excerpt": row["spl_excerpt"],
                    "patient_snapshot": row["patient_snapshot"],
                    "expected": row.get("expected"),
                    "rule_baseline": replay_item.get("rule_baseline"),
                    "well_prompted_base": base_rec,
                    "adapted_complete_app": adapted_rec,
                }
            )

        story_cases = [
            {
                "case_key": "case1",
                "title": "Case 1: Routine Workflow & Elderly Monitor",
                "drug_name": "levetiracetam",
                "primary_id": "SC-CASE1A",
                "variant_ids": ["SC-CASE1A", "SC-CASE1B"],
                "summary": (
                    f"Base {BASE_MODEL_SHORT} collapses to MONITOR even for normal renal function (CrCl 88); "
                    "LabelDose cleanly separates STANDARD (500 mg BID) from elderly MONITOR (CrCl 52)."
                ),
            },
            {
                "case_key": "case2",
                "title": "Case 2: Single Decisive Fact Reversal",
                "drug_name": "ranolazine",
                "primary_id": "SC-CASE2A",
                "variant_ids": ["SC-CASE2A", "SC-CASE2B", "SC-CASE2C"],
                "summary": (
                    "Editing a single decisive clinical fact (no cirrhosis + diltiazem -> liver cirrhosis) "
                    "reverses the decision from DOSE_REDUCE (max 500 mg BID) to CONTRAINDICATED."
                ),
            },
            {
                "case_key": "case3",
                "title": "Case 3: Missing-Evidence NEED_INFO Abstention",
                "drug_name": "pregabalin",
                "primary_id": "SC-CASE3A",
                "variant_ids": ["SC-CASE3A", "SC-CASE3B"],
                "summary": (
                    "When CLcr is not yet resulted, LabelDose abstains with NEED_INFO and asks for CLcr; "
                    "once CLcr 68 mL/min is supplied, it resolves STANDARD PHN dosing."
                ),
            },
        ]

        return {
            "split": "showcase",
            "row_count": len(enriched_items),
            "generated_at": (self._replay_payload or {}).get("generated_at"),
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "adapter_checkpoint": (self._replay_payload or {}).get("adapter_checkpoint"),
            "replay_available": bool(self._replay_payload),
            "story_cases": story_cases,
            "items": enriched_items,
            "disclaimer": DISCLAIMER_TEXT,
        }

    def get_benchmark_payload(self) -> dict[str, Any]:
        if not self.benchmark_path.is_file():
            return {
                "available": False,
                "message": "Benchmark results artifact not found yet.",
                "splits": {},
                "known_limitations": [
                    "Run src/labeldose/eval/run_benchmark.py to populate results/benchmark_results.json."
                ],
                "edge_case_report": None,
            }

        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            bench = json.load(f)

        edge_report: dict[str, Any] | None = None
        if self.edge_case_path.is_file():
            with open(self.edge_case_path, "r", encoding="utf-8") as f:
                edge_report = json.load(f)

        splits = bench.get("splits", {})
        active_split = "sealed_test" if "sealed_test" in splits else ("val" if "val" in splits else None)

        limitations: list[str] = []
        if bench.get("sealed_test_status") != "evaluated_with_locked_checkpoint":
            val_n = (splits.get("val") or {}).get("row_count", 0)
            limitations.append(
                f"sealed_test.jsonl remains frozen pending final locked Adaption LoRA checkpoint; current metrics reflect val (n={val_n})."
            )
        if active_split and active_split in splits:
            conds = splits[active_split].get("conditions", {})
            if "adapted_model" not in conds:
                limitations.append(
                    "Adapted LoRA checkpoint metrics (adapted_model / complete_application) are pending M3 Adaption training/export."
                )
            base_ov = (conds.get("well_prompted_base") or {}).get("overall", {})
            if base_ov:
                limitations.append(
                    f"Zero-shot {BASE_MODEL_SHORT} struggles on NEED_INFO (F1={base_ov.get('need_info_f1', 0):.3f}) "
                    f"and counterfactual flips ({(base_ov.get('counterfactual_flip_pair_accuracy') or 0)*100:.1f}%)."
                )
            rule_ov = (conds.get("simple_domain_method") or {}).get("overall", {})
            if rule_ov:
                limitations.append(
                    f"Rule Baseline achieves {(rule_ov.get('counterfactual_flip_pair_accuracy') or 0)*100:.1f}% on counterfactual flip pairs and has "
                    f"{rule_ov.get('critical_false_reassurance_rate', 0)*100:.1f}% critical false reassurance rate."
                )
        limitations.append(
            "Research-only CDS scope: evaluates provided SPL excerpts and patient snapshots without full-EHR reconciliation."
        )

        return {
            "available": True,
            "generated_at": bench.get("generated_at"),
            "base_model_id": bench.get("base_model_id", BASE_MODEL_ID),
            "base_model_revision": bench.get("base_model_revision", BASE_MODEL_REVISION),
            "adapter_dir": bench.get("adapter_dir"),
            "adapter_verification": bench.get("adapter_verification"),
            "sealed_test_status": bench.get("sealed_test_status"),
            "batched_parity_check": bench.get("batched_parity_check"),
            "active_split": active_split,
            "splits": splits,
            "showcase_replay_summary": bench.get("showcase_replay_summary"),
            "known_limitations": limitations,
            "edge_case_report": edge_report,
        }

    def _run_rule_baseline_response(self, inp: LabelDoseInput) -> LabelDoseAppResponse:
        t0 = time.perf_counter()
        pred = predict_rule_baseline(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return apply_guardrails(
            json.dumps(pred, ensure_ascii=False),
            inp,
            inference_mode="rule_baseline",
            checkpoint_version=RULE_BASELINE_CHECKPOINT_VERSION,
            latency_ms=dt_ms,
        )

    def _lookup_replay_item(self, inp: LabelDoseInput) -> dict[str, Any] | None:
        self._reload_replay_if_needed()
        h = _compute_input_hash(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
        if h in self._replay_by_hash:
            return self._replay_by_hash[h]
        nh = _compute_normalized_hash(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
        return self._replay_by_norm_hash.get(nh)

    def _check_prompt_token_limit(self, inp: LabelDoseInput, runner: Any | None) -> None:
        if runner is not None and hasattr(runner, "tokenizer") and runner.tokenizer is not None:
            try:
                if hasattr(runner, "build_prompt"):
                    prompt_text = runner.build_prompt(inp, few_shot=False)
                else:
                    prompt_text = format_user_prompt(
                        inp.drug_name, inp.spl_excerpt, inp.patient_snapshot
                    )
                tok_ids = runner.tokenizer.encode(prompt_text, add_special_tokens=True)
                if len(tok_ids) > MAX_PROMPT_TOKENS:
                    raise ValueError(
                        f"Tokenized prompt ({len(tok_ids)} tokens) exceeds MAX_PROMPT_TOKENS={MAX_PROMPT_TOKENS}"
                    )
            except ValueError:
                raise
            except Exception:
                pass

    def _run_runner_sync(
        self,
        runner: Any,
        inp: LabelDoseInput,
        *,
        few_shot: bool,
        inference_mode: Literal["live_adapted", "live_base"],
    ) -> LabelDoseAppResponse:
        self._check_prompt_token_limit(inp, runner)
        ckpt_ver = str(getattr(runner, "checkpoint_version", f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION[:8]}"))
        input_hash = _compute_input_hash(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
        cache_key = (input_hash, ckpt_ver)
        with self._cache_lock:
            cached = self._response_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"request_id": inp.request_id})

        acquired = self._inference_lock.acquire(timeout=self.inference_timeout_s)
        if not acquired:
            raise TimeoutError("Timed out waiting for inference lock")
        try:
            gen = runner.generate_one(inp, few_shot=few_shot)
        finally:
            self._inference_lock.release()

        resp = apply_guardrails(
            gen.raw_text,
            inp,
            inference_mode=inference_mode,
            checkpoint_version=ckpt_ver,
            latency_ms=float(gen.latency_ms),
        )
        with self._cache_lock:
            if len(self._response_cache) > 512:
                self._response_cache.clear()
            self._response_cache[cache_key] = resp
        return resp

    async def _run_runner_with_timeout(
        self,
        runner: Any,
        inp: LabelDoseInput,
        *,
        few_shot: bool,
        inference_mode: Literal["live_adapted", "live_base"],
    ) -> LabelDoseAppResponse:
        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(
                self._executor,
                lambda: self._run_runner_sync(
                    runner,
                    inp,
                    few_shot=few_shot,
                    inference_mode=inference_mode,
                ),
            ),
            timeout=self.inference_timeout_s,
        )

    def _replay_to_app_response(
        self,
        rec: dict[str, Any],
        inp: LabelDoseInput,
        *,
        force_saved_replay: bool = True,
        checkpoint_override: str | None = None,
    ) -> LabelDoseAppResponse:
        data = dict(rec)
        data["request_id"] = inp.request_id
        if force_saved_replay:
            data["inference_mode"] = "saved_replay"
        if checkpoint_override is not None:
            data["checkpoint_version"] = checkpoint_override
        return LabelDoseAppResponse(**data)

    async def analyze(self, req: AnalyzeRequest) -> AnalyzeCompareResponse:
        inp = LabelDoseInput(
            drug_name=req.drug_name,
            spl_excerpt=req.spl_excerpt,
            patient_snapshot=req.patient_snapshot,
            request_id=req.request_id,
        )
        rule_resp = self._run_rule_baseline_response(inp)
        replay_item = self._lookup_replay_item(inp)

        # Mode: REPLAY
        if req.mode == "replay":
            input_hash = _compute_input_hash(inp.drug_name, inp.spl_excerpt, inp.patient_snapshot)
            ckpt_ver = self.active_checkpoint_version()
            with self._cache_lock:
                cached = self._response_cache.get((input_hash, ckpt_ver))

            if cached is not None:
                adapted_resp = cached.model_copy(
                    update={"request_id": inp.request_id, "inference_mode": "saved_replay"}
                )
                base_resp = None
                if req.compare_base and replay_item and replay_item.get("well_prompted_base"):
                    base_resp = self._replay_to_app_response(
                        replay_item["well_prompted_base"], inp, force_saved_replay=True
                    )
                return AnalyzeCompareResponse(
                    request_id=inp.request_id,
                    adapted=adapted_resp,
                    base=base_resp,
                    rule_baseline=rule_resp,
                    decision_changed=(base_resp is not None and adapted_resp.decision != base_resp.decision),
                    impact_summary=_build_impact_summary(
                        adapted=adapted_resp,
                        base=base_resp,
                        rule_baseline=rule_resp,
                        is_adapted_pending=False,
                    ),
                )

            if replay_item is None:
                raise LookupError(
                    "No saved replay record matches this input in showcase_replay.json or keyed cache."
                )

            is_pending = replay_item.get("adapted_complete_app") is None
            if not is_pending:
                adapted_resp = self._replay_to_app_response(
                    replay_item["adapted_complete_app"], inp, force_saved_replay=True
                )
            else:
                adapted_resp = self._replay_to_app_response(
                    replay_item["rule_baseline"],
                    inp,
                    force_saved_replay=True,
                    checkpoint_override=f"{RULE_BASELINE_CHECKPOINT_VERSION} (adapted-pending)",
                )

            base_resp = None
            if req.compare_base and replay_item.get("well_prompted_base"):
                base_resp = self._replay_to_app_response(
                    replay_item["well_prompted_base"], inp, force_saved_replay=True
                )

            return AnalyzeCompareResponse(
                request_id=inp.request_id,
                adapted=adapted_resp,
                base=base_resp,
                rule_baseline=rule_resp,
                decision_changed=(base_resp is not None and adapted_resp.decision != base_resp.decision),
                impact_summary=_build_impact_summary(
                    adapted=adapted_resp,
                    base=base_resp,
                    rule_baseline=rule_resp,
                    is_adapted_pending=is_pending,
                ),
            )

        # Mode: LIVE
        if req.mode == "live":
            adapted_runner = self.ensure_adapted_runner()
            if adapted_runner is None:
                raise RuntimeError(
                    "Live adapted checkpoint is unavailable (checkpoints/labeldose_lora missing or live inference disabled)."
                )
            adapted_resp = await self._run_runner_with_timeout(
                adapted_runner, inp, few_shot=False, inference_mode="live_adapted"
            )
            base_resp = None
            if req.compare_base:
                base_runner = self.ensure_base_runner()
                if base_runner is not None:
                    base_resp = await self._run_runner_with_timeout(
                        base_runner, inp, few_shot=True, inference_mode="live_base"
                    )
                elif replay_item and replay_item.get("well_prompted_base"):
                    base_resp = self._replay_to_app_response(
                        replay_item["well_prompted_base"], inp, force_saved_replay=True
                    )
            return AnalyzeCompareResponse(
                request_id=inp.request_id,
                adapted=adapted_resp,
                base=base_resp,
                rule_baseline=rule_resp,
                decision_changed=(base_resp is not None and adapted_resp.decision != base_resp.decision),
                impact_summary=_build_impact_summary(
                    adapted=adapted_resp,
                    base=base_resp,
                    rule_baseline=rule_resp,
                    is_adapted_pending=False,
                ),
            )

        # Mode: AUTO
        adapted_runner = self.ensure_adapted_runner()
        if adapted_runner is not None:
            adapted_resp = await self._run_runner_with_timeout(
                adapted_runner, inp, few_shot=False, inference_mode="live_adapted"
            )
            base_resp = None
            if req.compare_base:
                base_runner = self.ensure_base_runner()
                if base_runner is not None:
                    base_resp = await self._run_runner_with_timeout(
                        base_runner, inp, few_shot=True, inference_mode="live_base"
                    )
                elif replay_item and replay_item.get("well_prompted_base"):
                    base_resp = self._replay_to_app_response(
                        replay_item["well_prompted_base"], inp, force_saved_replay=True
                    )
            return AnalyzeCompareResponse(
                request_id=inp.request_id,
                adapted=adapted_resp,
                base=base_resp,
                rule_baseline=rule_resp,
                decision_changed=(base_resp is not None and adapted_resp.decision != base_resp.decision),
                impact_summary=_build_impact_summary(
                    adapted=adapted_resp,
                    base=base_resp,
                    rule_baseline=rule_resp,
                    is_adapted_pending=False,
                ),
            )

        # Fallback 1: Showcase replay match when live adapted checkpoint is unavailable
        if replay_item is not None:
            is_pending = replay_item.get("adapted_complete_app") is None
            if not is_pending:
                adapted_resp = self._replay_to_app_response(
                    replay_item["adapted_complete_app"], inp, force_saved_replay=True
                )
            else:
                adapted_resp = rule_resp.model_copy(
                    update={
                        "inference_mode": "rule_baseline",
                        "checkpoint_version": f"{RULE_BASELINE_CHECKPOINT_VERSION} (adapted-pending)",
                    }
                )
            base_resp = None
            if req.compare_base and replay_item.get("well_prompted_base"):
                base_resp = self._replay_to_app_response(
                    replay_item["well_prompted_base"], inp, force_saved_replay=True
                )
            return AnalyzeCompareResponse(
                request_id=inp.request_id,
                adapted=adapted_resp,
                base=base_resp,
                rule_baseline=rule_resp,
                decision_changed=(base_resp is not None and adapted_resp.decision != base_resp.decision),
                impact_summary=_build_impact_summary(
                    adapted=adapted_resp,
                    base=base_resp,
                    rule_baseline=rule_resp,
                    is_adapted_pending=is_pending,
                ),
            )

        # Fallback 2: Fresh custom input when live adapted checkpoint is offline
        base_resp = None
        if req.compare_base and self.base_runner is not None:
            base_resp = await self._run_runner_with_timeout(
                self.base_runner, inp, few_shot=True, inference_mode="live_base"
            )

        adapted_fallback = rule_resp.model_copy(
            update={
                "inference_mode": "rule_baseline",
                "checkpoint_version": f"{RULE_BASELINE_CHECKPOINT_VERSION} (live-adapted-offline)",
            }
        )
        return AnalyzeCompareResponse(
            request_id=inp.request_id,
            adapted=adapted_fallback,
            base=base_resp,
            rule_baseline=rule_resp,
            decision_changed=(base_resp is not None and adapted_fallback.decision != base_resp.decision),
            impact_summary=_build_impact_summary(
                adapted=adapted_fallback,
                base=base_resp,
                rule_baseline=rule_resp,
                is_adapted_pending=True,
            ),
        )


def create_app(
    *,
    app_dir: Path = DEFAULT_APP_DIR,
    adapter_dir: Path | None = None,
    showcase_path: Path = DEFAULT_SHOWCASE_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    edge_case_path: Path = DEFAULT_EDGE_CASE_PATH,
    enable_live: bool | None = None,
    preload_live: bool = False,
    inference_timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
    base_runner: Any | None = None,
    adapted_runner: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI showcase application."""
    runtime = LabelDoseRuntime(
        app_dir=app_dir,
        adapter_dir=adapter_dir,
        showcase_path=showcase_path,
        replay_path=replay_path,
        benchmark_path=benchmark_path,
        edge_case_path=edge_case_path,
        enable_live=enable_live,
        preload_live=preload_live,
        inference_timeout_s=inference_timeout_s,
        base_runner=base_runner,
        adapted_runner=adapted_runner,
    )

    fastapi_app = FastAPI(
        title="LabelDose Showcase API",
        version="0.1.0",
        description="FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver",
    )
    fastapi_app.state.runtime = runtime

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "MALFORMED_REQUEST",
            f"Request validation error: {exc.errors()}",
        )

    if runtime.app_dir.is_dir():
        fastapi_app.mount(
            "/static",
            StaticFiles(directory=str(runtime.app_dir)),
            name="static",
        )

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def serve_index() -> Any:
        index_path = runtime.app_dir / "index.html"
        if not index_path.is_file():
            return HTMLResponse(
                "<html><body><h1>LabelDose Showcase</h1><p>Frontend not found.</p></body></html>",
                status_code=200,
            )
        return FileResponse(str(index_path), media_type="text/html")

    @fastapi_app.get("/health")
    async def get_health() -> dict[str, Any]:
        return runtime.get_health_payload()

    @fastapi_app.get("/api/showcase")
    async def get_showcase() -> dict[str, Any]:
        return runtime.get_showcase_payload()

    @fastapi_app.get("/api/benchmark")
    async def get_benchmark() -> dict[str, Any]:
        return runtime.get_benchmark_payload()

    @fastapi_app.post("/api/analyze", response_model=AnalyzeCompareResponse)
    async def post_analyze(request: Request) -> Any:
        raw_body = await request.body()
        if len(raw_body) > MAX_HTTP_BODY_BYTES:
            return _error_response(
                413,
                "INPUT_TOO_LARGE",
                f"HTTP request body ({len(raw_body)} bytes) exceeds MAX_HTTP_BODY_BYTES={MAX_HTTP_BODY_BYTES}.",
            )
        if not raw_body or not raw_body.strip():
            return _error_response(
                400,
                "EMPTY_INPUT",
                "Request body must not be empty.",
            )

        try:
            text_body = raw_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _error_response(
                400,
                "INVALID_ENCODING",
                f"Request body must be valid UTF-8: {exc}",
            )

        try:
            raw_json = json.loads(text_body)
        except json.JSONDecodeError as exc:
            return _error_response(
                400,
                "MALFORMED_REQUEST",
                f"Malformed JSON body: {exc}",
            )

        if not isinstance(raw_json, dict):
            return _error_response(
                400,
                "MALFORMED_REQUEST",
                "JSON request body must be an object.",
            )

        # Pre-Pydantic checks for exact 400 EMPTY_INPUT vs 413 INPUT_TOO_LARGE semantics
        for field_name, max_chars in (
            ("drug_name", MAX_DRUG_NAME_CHARS),
            ("spl_excerpt", MAX_SPL_EXCERPT_CHARS),
            ("patient_snapshot", MAX_PATIENT_SNAPSHOT_CHARS),
        ):
            val = raw_json.get(field_name)
            if isinstance(val, str):
                if not val.strip():
                    return _error_response(
                        400,
                        "EMPTY_INPUT",
                        f"Field '{field_name}' must not be empty or whitespace-only.",
                    )
                if len(val) > max_chars:
                    return _error_response(
                        413,
                        "INPUT_TOO_LARGE",
                        f"Field '{field_name}' ({len(val)} chars) exceeds maximum {max_chars} characters.",
                    )

        try:
            req_model = AnalyzeRequest(**raw_json)
        except ValidationError as exc:
            return _error_response(
                422,
                "MALFORMED_REQUEST",
                f"Input validation failed: {exc.errors()}",
            )

        try:
            result = await runtime.analyze(req_model)
            return result.model_dump()
        except ValueError as exc:
            return _error_response(413, "INPUT_TOO_LARGE", str(exc))
        except LookupError as exc:
            return _error_response(503, "MODEL_UNAVAILABLE", str(exc))
        except RuntimeError as exc:
            return _error_response(503, "MODEL_UNAVAILABLE", str(exc))
        except (asyncio.TimeoutError, TimeoutError):
            return _error_response(
                504,
                "INFERENCE_TIMEOUT",
                f"Live model inference exceeded {runtime.inference_timeout_s:.1f}s timeout.",
            )

    return fastapi_app


app = create_app()
