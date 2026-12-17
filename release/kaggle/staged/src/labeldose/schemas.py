"""Typed input/output contracts, validation helpers, and provenance schemas for LabelDose."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DecisionEnum = Literal[
    "STANDARD",
    "DOSE_REDUCE",
    "CONTRAINDICATED",
    "MONITOR",
    "NEED_INFO",
]

DECISION_VALUES: tuple[str, ...] = (
    "STANDARD",
    "DOSE_REDUCE",
    "CONTRAINDICATED",
    "MONITOR",
    "NEED_INFO",
)

DISCLAIMER_TEXT: str = (
    "Research-only clinical decision-support (CDS) label-auditing output. "
    "Not autonomous prescribing; verify all dosing decisions against the complete "
    "FDA Prescribing Information and patient clinical record."
)

MAX_DRUG_NAME_CHARS = 200
MAX_SPL_EXCERPT_CHARS = 8000
MAX_PATIENT_SNAPSHOT_CHARS = 2000
MAX_HTTP_BODY_BYTES = 65536
MAX_PROMPT_TOKENS = 4096
MIN_EVIDENCE_SPAN_CHARS = 12
MAX_EVIDENCE_SPAN_CHARS = 500

MAX_LIMITS: dict[str, int] = {
    "drug_name": MAX_DRUG_NAME_CHARS,
    "spl_excerpt": MAX_SPL_EXCERPT_CHARS,
    "patient_snapshot": MAX_PATIENT_SNAPSHOT_CHARS,
    "http_body_bytes": MAX_HTTP_BODY_BYTES,
    "prompt_tokens": MAX_PROMPT_TOKENS,
}

CANONICAL_GUARDRAIL_FLAGS: tuple[str, ...] = (
    "ungrounded_span_repaired",
    "invalid_json_fallback",
    "dose_cleared_for_contraindicated",
    "dose_missing_for_reduce",
    "followup_cleared_non_need_info",
    "followup_synthesized_need_info",
)


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class LabelDoseInput(BaseModel):
    """Canonical input contract for LabelDose inference and evaluation."""

    drug_name: str = Field(..., min_length=1, max_length=MAX_DRUG_NAME_CHARS)
    spl_excerpt: str = Field(..., min_length=20, max_length=MAX_SPL_EXCERPT_CHARS)
    patient_snapshot: str = Field(..., min_length=5, max_length=MAX_PATIENT_SNAPSHOT_CHARS)
    request_id: str | None = Field(default=None, max_length=128)

    @field_validator("drug_name", mode="before")
    @classmethod
    def _validate_drug_name(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("drug_name must be a string")
        stripped = v.strip()
        if not stripped:
            raise ValueError("drug_name must not be empty or whitespace-only")
        if len(stripped) > MAX_DRUG_NAME_CHARS:
            raise ValueError(f"drug_name exceeds {MAX_DRUG_NAME_CHARS} characters")
        return stripped

    @field_validator("spl_excerpt", mode="before")
    @classmethod
    def _validate_spl_excerpt(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("spl_excerpt must be a string")
        if len(v) > MAX_SPL_EXCERPT_CHARS:
            raise ValueError(f"spl_excerpt exceeds {MAX_SPL_EXCERPT_CHARS} characters")
        stripped = v.strip()
        if not stripped or len(stripped) < 20:
            raise ValueError("spl_excerpt must contain at least 20 non-whitespace characters")
        return stripped

    @field_validator("patient_snapshot", mode="before")
    @classmethod
    def _validate_patient_snapshot(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("patient_snapshot must be a string")
        if len(v) > MAX_PATIENT_SNAPSHOT_CHARS:
            raise ValueError(f"patient_snapshot exceeds {MAX_PATIENT_SNAPSHOT_CHARS} characters")
        stripped = v.strip()
        if not stripped or len(stripped) < 5:
            raise ValueError("patient_snapshot must contain at least 5 non-whitespace characters")
        return stripped

    @field_validator("request_id", mode="before")
    @classmethod
    def _validate_request_id(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s or None


class LabelDoseModelOutput(BaseModel):
    """Raw JSON target emitted by the fine-tuned or base LLM."""

    decision: DecisionEnum
    adjusted_dose: str | None = None
    follow_up_question: str | None = None
    verbatim_evidence_span: str = Field(
        ...,
        min_length=MIN_EVIDENCE_SPAN_CHARS,
        max_length=MAX_EVIDENCE_SPAN_CHARS,
    )

    @field_validator("adjusted_dose", "follow_up_question", mode="before")
    @classmethod
    def _clean_optional_str(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s.lower() in {"null", "none", "n/a"}:
            return None
        return s

    @field_validator("verbatim_evidence_span", mode="before")
    @classmethod
    def _clean_span(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("verbatim_evidence_span must be a string")
        return v.strip()

    def check_consistency(self, spl_excerpt: str | None = None) -> tuple[bool, list[str]]:
        """Verify strict schema-consistency rules and optional verbatim grounding."""
        issues: list[str] = []
        if self.decision in {"STANDARD", "DOSE_REDUCE"} and not self.adjusted_dose:
            issues.append(f"adjusted_dose must be non-empty when decision={self.decision}")
        if self.decision in {"CONTRAINDICATED", "NEED_INFO"} and self.adjusted_dose is not None:
            issues.append(f"adjusted_dose must be null when decision={self.decision}")
        if self.decision == "NEED_INFO":
            if not self.follow_up_question:
                issues.append("follow_up_question must be non-empty when decision=NEED_INFO")
            elif not self.follow_up_question.endswith("?"):
                issues.append("follow_up_question must end with '?' when decision=NEED_INFO")
        elif self.follow_up_question is not None:
            issues.append(f"follow_up_question must be null when decision={self.decision}")

        if spl_excerpt is not None:
            if self.verbatim_evidence_span not in spl_excerpt:
                norm_span = collapse_whitespace(self.verbatim_evidence_span).lower()
                norm_spl = collapse_whitespace(spl_excerpt).lower()
                if norm_span not in norm_spl:
                    issues.append("verbatim_evidence_span is not grounded in spl_excerpt")
        return (len(issues) == 0), issues


class LabelDoseAppResponse(LabelDoseModelOutput):
    """Complete verified application response with provenance and guardrail flags."""

    request_id: str | None = None
    inference_mode: Literal["live_adapted", "live_base", "saved_replay", "rule_baseline"]
    checkpoint_version: str
    evidence_grounded: bool
    span_start: int | None = None
    span_end: int | None = None
    guardrail_flags: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    disclaimer: str = DISCLAIMER_TEXT


class AnalyzeCompareResponse(BaseModel):
    """Side-by-side showcase comparison response."""

    request_id: str | None = None
    adapted: LabelDoseAppResponse
    base: LabelDoseAppResponse | None = None
    rule_baseline: LabelDoseAppResponse | None = None
    decision_changed: bool = False
    impact_summary: str


class LabelDoseErrorResponse(BaseModel):
    """Structured HTTP error contract."""

    error_code: Literal[
        "EMPTY_INPUT",
        "INPUT_TOO_LARGE",
        "INVALID_ENCODING",
        "MALFORMED_REQUEST",
        "MODEL_UNAVAILABLE",
        "INFERENCE_TIMEOUT",
        "INVALID_MODEL_OUTPUT",
    ]
    message: str
    max_limits: dict[str, int] = Field(default_factory=lambda: dict(MAX_LIMITS))
    recoverable: bool = True


class DatasetRow(BaseModel):
    """Tracked provenance + input + verified gold target for dataset splits."""

    id: str = Field(..., min_length=1)
    split: Literal["train", "val", "showcase", "sealed_test"]
    slice: str = Field(..., min_length=1)
    pair_id: str | None = None
    pair_type: Literal["counterfactual_flip", "invariance", "need_info_ablation"] | None = None
    source_id: str = Field(..., min_length=1)
    source_license: str = Field(default="CC0-1.0")
    retrieved_at: str = Field(..., min_length=1)
    generic_name_raw: str = Field(..., min_length=1)
    generic_root: str = Field(..., min_length=1)
    pharm_class_epc: list[str] = Field(default_factory=list)
    patient_origin: Literal[
        "curated_template",
        "counterfactual_edit",
        "missing_info_ablation",
        "independent_clinical_vignette",
    ]
    label_verifier_version: str = Field(..., min_length=1)
    drug_name: str = Field(..., min_length=1, max_length=MAX_DRUG_NAME_CHARS)
    spl_excerpt: str = Field(..., min_length=20, max_length=MAX_SPL_EXCERPT_CHARS)
    patient_snapshot: str = Field(..., min_length=5, max_length=MAX_PATIENT_SNAPSHOT_CHARS)
    expected: LabelDoseModelOutput

    @model_validator(mode="after")
    def _validate_gold_row(self) -> "DatasetRow":
        ok, issues = self.expected.check_consistency(self.spl_excerpt)
        if not ok:
            raise ValueError(f"Row {self.id} failed gold consistency check: {'; '.join(issues)}")
        if self.expected.verbatim_evidence_span not in self.spl_excerpt:
            raise ValueError(
                f"Row {self.id} gold verbatim_evidence_span must be an exact substring of spl_excerpt"
            )
        return self
