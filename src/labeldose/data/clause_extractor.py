"""Structured dosing clause extractor and verified train/val synthesis from real openFDA SPLs."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Any

from labeldose.data.excerpt_builder import build_focused_spl_excerpt, split_spl_sentences
from labeldose.schemas import DecisionEnum

VERIFIER_VERSION_TRAIN = "labeldose-clause-verifier-v1.1"

# Dose regex capturing numeric amount + unit + frequency/schedule
_DOSE_PHRASE_RE = re.compile(
    r"(\b\d+(?:\.\d+)?(?:\s*(?:to|-|–|/)\s*\d+(?:\.\d+)?)?\s*(?:mg|mcg|g|units)(?:\s*/\s*(?:kg|m2|day))?"
    r"(?:\s*(?:orally|by mouth|PO|IV))?"
    r"(?:\s*(?:once|twice|three times|four times)\s*(?:daily|a day)|"
    r"\s*every\s*\d+(?:\s*(?:to|-)\s*\d+)?\s*hours?|"
    r"\s*every\s*other\s*day|"
    r"\s*(?:once|twice)\s*weekly|"
    r"\s*(?:daily|QD|BID|TID|QID|QOD|q\d+h))"
    r"(?:\s*(?:with|without)\s*(?:food|meals?|an evening meal))?)",
    flags=re.IGNORECASE,
)

_REDUCE_PCT_RE = re.compile(
    r"(reduce\s+(?:the\s+)?(?:recommended\s+|starting\s+|daily\s+)?dos(?:e|age)\s+by\s+\d+%)",
    flags=re.IGNORECASE,
)

_MAX_DOSE_RE = re.compile(
    r"((?:maximum|max)\s+(?:recommended\s+)?(?:daily\s+)?dos(?:e|age)\s+(?:is|of)\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g)(?:\s*(?:once|twice)?\s*(?:daily|every\s*\d+\s*hours?|per day))?)",
    flags=re.IGNORECASE,
)

_CONTRA_WORDS_RE = re.compile(
    r"\b(contraindicated|contraindication|do not use|do not administer|should not be used|"
    r"should not be given|avoid coadministration|avoid use|is not recommended|not recommended)\b",
    flags=re.IGNORECASE,
)

_NO_ADJUST_RE = re.compile(
    r"\b(no dosage adjustment|no dose adjustment|dosage adjustment is not (?:required|necessary|recommended)|"
    r"dose adjustment is not (?:required|necessary))\b",
    flags=re.IGNORECASE,
)

_MONITOR_ONLY_RE = re.compile(
    r"\b(monitor|monitoring|caution|observe|closely|care should be taken|useful to monitor)\b",
    flags=re.IGNORECASE,
)

# Renal numeric threshold patterns
_RENAL_RANGE_RE = re.compile(
    r"(?:crcl|clcr|egfr|creatinine clearance)\s*(?:of|from|between|is)?\s*"
    r"(\d+(?:\.\d+)?)\s*(?:to|-|–|and)\s*(?:<|<=)?\s*(\d+(?:\.\d+)?)\s*(?:ml/min|ml/minute)",
    flags=re.IGNORECASE,
)
_RENAL_LT_RE = re.compile(
    r"(?:crcl|clcr|egfr|creatinine clearance)\s*(?:is|of)?\s*(?:less than|below|<)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:ml/min|ml/minute)",
    flags=re.IGNORECASE,
)
_RENAL_LE_RE = re.compile(
    r"(?:crcl|clcr|egfr|creatinine clearance)\s*(?:is|of)?\s*(?:less than or equal to|<=|≤)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:ml/min|ml/minute)",
    flags=re.IGNORECASE,
)
_RENAL_GT_RE = re.compile(
    r"(?:crcl|clcr|egfr|creatinine clearance)\s*(?:is|of)?\s*(?:greater than|above|>)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:ml/min|ml/minute)",
    flags=re.IGNORECASE,
)
_RENAL_GE_RE = re.compile(
    r"(?:crcl|clcr|egfr|creatinine clearance)\s*(?:is|of)?\s*(?:greater than or equal to|>=|≥|at least)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:ml/min|ml/minute)",
    flags=re.IGNORECASE,
)

# Qualitative renal severity patterns when numeric bounds aren't in the same sentence
_QUAL_RENAL_PATTERNS: list[tuple[str, float, re.Pattern[str]]] = [
    ("severe", 20.0, re.compile(r"\b(severe renal impairment|severe renal insufficiency|end[- ]stage renal disease|esrd|hemodialysis)\b", re.I)),
    ("moderate", 42.0, re.compile(r"\bmoderate renal (?:impairment|insufficiency)\b", re.I)),
    ("mild", 70.0, re.compile(r"\bmild renal (?:impairment|insufficiency)\b", re.I)),
]

_RENAL_MONITOR_BOILERPLATE_RE = re.compile(
    r"(substantially excreted by the kidney.*?(?:monitor renal function|care should be taken in dose selection)|"
    r"risk of toxic reactions may be greater in patients with impaired renal function.*?(?:monitor renal function|care should be taken))",
    flags=re.IGNORECASE,
)

# Hepatic patterns
_HEPATIC_SEVERITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("severe", re.compile(r"\b(child[- ]pugh\s*(?:class\s*)?c|severe hepatic (?:impairment|insufficiency)|decompensated cirrhosis|acute liver failure)\b", re.I)),
    ("moderate", re.compile(r"\b(child[- ]pugh\s*(?:class\s*)?b|moderate hepatic (?:impairment|insufficiency))\b", re.I)),
    ("mild", re.compile(r"\b(child[- ]pugh\s*(?:class\s*)?a|mild hepatic (?:impairment|insufficiency))\b", re.I)),
]

# CYP / P-gp patterns
_INTERACTION_PERPETRATORS: list[tuple[str, str, re.Pattern[str]]] = [
    ("strong_cyp3a4", "clarithromycin (strong CYP3A4 inhibitor)", re.compile(r"\b(strong\s+cyp3a4?\s+inhibitors?|ketoconazole|itraconazole|clarithromycin|ritonavir|voriconazole|posaconazole)\b", re.I)),
    ("moderate_cyp3a4", "diltiazem (moderate CYP3A4 inhibitor)", re.compile(r"\b(moderate\s+cyp3a4?\s+inhibitors?|diltiazem|verapamil|erythromycin|fluconazole)\b", re.I)),
    ("pgp", "dronedarone (P-gp inhibitor)", re.compile(r"\b(p-gp\s+inhibitors?|p-glycoprotein\s+inhibitors?|dronedarone|cyclosporine)\b", re.I)),
    ("cyp2d6", "fluoxetine (strong CYP2D6 inhibitor)", re.compile(r"\b(strong\s+cyp2d6\s+inhibitors?|fluoxetine|paroxetine|quinidine|bupropion)\b", re.I)),
    ("cyp2c19", "fluvoxamine (strong CYP2C19 inhibitor)", re.compile(r"\b(strong\s+cyp2c19\s+inhibitors?|fluvoxamine|omeprazole)\b", re.I)),
    ("strong_inducer", "rifampin (strong CYP3A4 inducer)", re.compile(r"\b(strong\s+cyp3a4?\s+inducers?|rifampin|carbamazepine|phenytoin)\b", re.I)),
]


@dataclass
class RenalClause:
    metric: str  # "CrCl" or "eGFR"
    op: str      # "lt", "le", "gt", "ge", "range", "qual"
    low: float
    high: float | None
    decision: DecisionEnum
    adjusted_dose: str | None
    span: str
    qual_label: str | None = None


@dataclass
class HepaticClause:
    severity: str  # "mild", "moderate", "severe"
    decision: DecisionEnum
    adjusted_dose: str | None
    span: str


@dataclass
class InteractionClause:
    perp_key: str
    perp_label: str
    decision: DecisionEnum
    adjusted_dose: str | None
    span: str
    requires_renal_or_hepatic: bool = False


@dataclass
class ExtractedDrugRules:
    record: dict[str, Any]
    spl_excerpt: str
    standard_dose: str | None = None
    standard_span: str | None = None
    renal_clauses: list[RenalClause] = field(default_factory=list)
    hepatic_clauses: list[HepaticClause] = field(default_factory=list)
    interaction_clauses: list[InteractionClause] = field(default_factory=list)


def extract_dose_phrase(sentence: str) -> str | None:
    m = _DOSE_PHRASE_RE.search(sentence)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip(" .,;:")
    m_pct = _REDUCE_PCT_RE.search(sentence)
    if m_pct:
        return re.sub(r"\s+", " ", m_pct.group(1)).strip(" .,;:")
    m_max = _MAX_DOSE_RE.search(sentence)
    if m_max:
        return re.sub(r"\s+", " ", m_max.group(1)).strip(" .,;:")
    return None


def _clip_span(sentence: str, max_len: int = 480) -> str | None:
    s = sentence.strip()
    if len(s) < 12:
        return None
    if len(s) <= max_len:
        return s
    sub = s[:max_len]
    m = re.search(r"[.;]\s+[^.;]*$", sub)
    if m and m.start() >= 20:
        return sub[: m.start() + 1].strip()
    return None


def _classify_clause_outcome(
    sent: str,
    standard_dose: str | None,
    allow_standard: bool = False,
) -> tuple[DecisionEnum | None, str | None]:
    """Conservatively classify a single SPL clause sentence."""
    low = sent.lower()
    if "unless" in low or "except" in low or "if tolerated" in low:
        return None, None

    if _CONTRA_WORDS_RE.search(sent):
        if "not recommended" in low and _NO_ADJUST_RE.search(sent):
            pass
        elif "not contraindicated" in low:
            pass
        else:
            return "CONTRAINDICATED", None

    if _NO_ADJUST_RE.search(sent):
        if _MONITOR_ONLY_RE.search(sent):
            return "MONITOR", standard_dose
        if allow_standard and standard_dose:
            return "STANDARD", standard_dose
        return "MONITOR", standard_dose

    dose = extract_dose_phrase(sent)
    if dose and any(
        w in low
        for w in (
            "reduce",
            "starting",
            "initial",
            "renal",
            "hepatic",
            "child-pugh",
            "crcl",
            "egfr",
            "concomitant",
            "coadministration",
            "inhibitor",
            "maximum",
        )
    ):
        if standard_dose and dose.lower() == standard_dose.lower() and not ("reduce" in low or "max" in low or "lower" in low):
            if _MONITOR_ONLY_RE.search(sent):
                return "MONITOR", dose
            if allow_standard:
                return "STANDARD", dose
        return "DOSE_REDUCE", dose

    if _MONITOR_ONLY_RE.search(sent) and any(
        k in low for k in ("caution", "monitor closely", "closely monitor", "monitor renal", "monitor hepatic", "care should be taken")
    ):
        return "MONITOR", standard_dose

    return None, None


def extract_drug_rules(record: dict[str, Any]) -> ExtractedDrugRules | None:
    """Extract high-precision dosing clauses from a real openFDA record's focused SPL excerpt."""
    excerpt = build_focused_spl_excerpt(record, max_chars=2200)
    if len(excerpt) < 80:
        return None

    sents = split_spl_sentences(excerpt)
    std_dose: str | None = None
    std_span: str | None = None
    for s in sents:
        low = s.lower()
        if any(w in low for w in ("renal", "hepatic", "child-pugh", "crcl", "egfr", "pediatric", "contraindicated", "inhibitor", "fragile", "elderly")):
            continue
        if any(w in low for w in ("recommended", "starting", "initial", "usual", "adult", "dose of")):
            d = extract_dose_phrase(s)
            span = _clip_span(s)
            if d and span and span in excerpt:
                std_dose = d
                std_span = span
                break

    rules = ExtractedDrugRules(
        record=record,
        spl_excerpt=excerpt,
        standard_dose=std_dose,
        standard_span=std_span,
    )

    for s in sents:
        span = _clip_span(s)
        if not span or span not in excerpt:
            continue
        low = s.lower()
        metric = "eGFR" if "egfr" in low else "CrCl"

        # 1. Numeric renal clauses
        m_range = _RENAL_RANGE_RE.search(s)
        m_lt = _RENAL_LT_RE.search(s)
        m_le = _RENAL_LE_RE.search(s)
        m_gt = _RENAL_GT_RE.search(s)
        m_ge = _RENAL_GE_RE.search(s)

        renal_matches = sum(bool(x) for x in (m_range, m_lt, m_le, m_gt, m_ge))
        if renal_matches == 1:
            if m_range:
                lo, hi = float(m_range.group(1)), float(m_range.group(2))
                if lo < hi:
                    dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=True)
                    if dec:
                        rules.renal_clauses.append(RenalClause(metric, "range", lo, hi, dec, adj, span))
            elif m_lt:
                val = float(m_lt.group(1))
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=False)
                if dec:
                    rules.renal_clauses.append(RenalClause(metric, "lt", val, None, dec, adj, span))
            elif m_le:
                val = float(m_le.group(1))
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=False)
                if dec:
                    rules.renal_clauses.append(RenalClause(metric, "le", val, None, dec, adj, span))
            elif m_gt:
                val = float(m_gt.group(1))
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=True)
                if dec:
                    rules.renal_clauses.append(RenalClause(metric, "gt", val, None, dec, adj, span))
            elif m_ge:
                val = float(m_ge.group(1))
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=True)
                if dec:
                    rules.renal_clauses.append(RenalClause(metric, "ge", val, None, dec, adj, span))
        elif renal_matches == 0:
            # Qualitative renal severity or kidney monitoring boilerplate
            qual_hits = [(sev, rep_val) for sev, rep_val, pat in _QUAL_RENAL_PATTERNS if pat.search(s)]
            if len(qual_hits) == 1:
                sev, rep_val = qual_hits[0]
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=(sev == "mild"))
                if dec:
                    rules.renal_clauses.append(
                        RenalClause(metric, "qual", rep_val, None, dec, adj, span, qual_label=sev)
                    )
            elif _RENAL_MONITOR_BOILERPLATE_RE.search(s):
                rules.renal_clauses.append(
                    RenalClause(metric, "qual", 42.0, None, "MONITOR", std_dose, span, qual_label="moderate")
                )

        # 2. Hepatic clauses
        sev_hits = [sev for sev, pat in _HEPATIC_SEVERITY_PATTERNS if pat.search(s)]
        if len(sev_hits) == 1:
            dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=(sev_hits[0] == "mild"))
            if dec:
                rules.hepatic_clauses.append(HepaticClause(sev_hits[0], dec, adj, span))
        elif len(sev_hits) == 0 and re.search(r"\bhepatic (?:impairment|insufficiency)\b", low):
            dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=False)
            if dec in {"CONTRAINDICATED", "DOSE_REDUCE", "MONITOR"}:
                rules.hepatic_clauses.append(HepaticClause("moderate", dec, adj, span))

        # 3. Interaction clauses
        for perp_key, perp_label, pat in _INTERACTION_PERPETRATORS:
            if pat.search(s):
                dec, adj = _classify_clause_outcome(s, std_dose, allow_standard=False)
                if dec:
                    req_org = ("renal impairment" in low or "hepatic impairment" in low)
                    rules.interaction_clauses.append(
                        InteractionClause(perp_key, perp_label, dec, adj, span, requires_renal_or_hepatic=req_org)
                    )
                    break

    if not (rules.renal_clauses or rules.hepatic_clauses or rules.interaction_clauses):
        return None
    return rules


def _renal_matches(clause: RenalClause, val: float) -> bool:
    if clause.op == "lt":
        return val < clause.low
    if clause.op == "le":
        return val <= clause.low
    if clause.op == "gt":
        return val > clause.low
    if clause.op == "ge":
        return val >= clause.low
    if clause.op == "range" and clause.high is not None:
        return clause.low <= val <= clause.high
    if clause.op == "qual":
        return abs(val - clause.low) <= 5.0
    return False


_PRECEDENCE = {"CONTRAINDICATED": 4, "DOSE_REDUCE": 3, "MONITOR": 2, "STANDARD": 1}


def _make_patient_text(
    rng: random.Random,
    *,
    age: int,
    renal_str: str,
    hepatic_str: str,
    comed_str: str,
    distractor: str = "",
) -> str:
    sex = rng.choice(["male", "female", "adult"])
    templates = [
        f"{age}-year-old {sex}; {renal_str}; {hepatic_str}; {comed_str}.{distractor}",
        f"Age {age} ({sex}). Labs: {renal_str}. Liver status: {hepatic_str}. Meds: {comed_str}.{distractor}",
        f"Outpatient consult, {age}yo {sex} with {renal_str}, {hepatic_str}, and {comed_str}.{distractor}",
        f"Clinical note: {age}-year-old {sex} presenting for therapy initiation. Renal: {renal_str}; hepatic: {hepatic_str}; concomitant meds: {comed_str}.{distractor}",
    ]
    return rng.choice(templates).strip()


def _format_renal_val(rng: random.Random, metric: str, val: float, qual_label: str | None = None) -> str:
    val_s = f"{int(val)}" if float(val).is_integer() else f"{val:.1f}"
    unit = "mL/min/1.73 m2" if metric == "eGFR" else "mL/min"
    if qual_label == "severe":
        return rng.choice([f"severe renal impairment ({metric} {val_s} {unit})", f"stage 4-5 CKD ({metric} {val_s} {unit})"])
    if qual_label == "moderate":
        return rng.choice([f"moderate renal impairment ({metric} {val_s} {unit})", f"CKD stage 3 ({metric} {val_s} {unit})"])
    if qual_label == "mild":
        return rng.choice([f"mild renal impairment ({metric} {val_s} {unit})", f"{metric} {val_s} {unit}"])
    if metric == "eGFR":
        return rng.choice([f"eGFR {val_s} {unit}", f"estimated GFR {val_s} {unit}", f"eGFR = {val_s} {unit}"])
    return rng.choice([f"CrCl {val_s} {unit}", f"creatinine clearance {val_s} {unit}", f"CLcr {val_s} {unit}"])


def synthesize_rows_for_drug(
    rules: ExtractedDrugRules,
    split: str,
    seed: int,
    id_prefix: str,
) -> list[dict[str, Any]]:
    """
    Generate diverse, verified train/val rows for a single drug (all sharing generic_root).
    Generates multiple realistic clinical variants, counterfactual pairs, invariance pairs,
    and NEED_INFO ablations while balancing classes cleanly.
    """
    rec = rules.record
    root = rec["generic_root"]
    rng = random.Random(f"{seed}:{root}")
    excerpt = rules.spl_excerpt
    drug_name = rec["generic_name_raw"].lower()
    rows: list[dict[str, Any]] = []
    seen_patients: set[str] = set()

    numeric_cutoffs = [c.high or c.low for c in rules.renal_clauses if c.op != "qual"]
    max_renal_cutoff = max(numeric_cutoffs, default=60.0)
    normal_renal_val = max(75.0, round(max_renal_cutoff + 18.0, 1))
    metric = rules.renal_clauses[0].metric if rules.renal_clauses else "CrCl"

    def _prepare_row(
        slice_name: str,
        patient_snapshot: str,
        decision: DecisionEnum,
        adjusted_dose: str | None,
        follow_up: str | None,
        span: str,
        patient_origin: str,
        pair_id: str | None = None,
        pair_type: str | None = None,
        idx_offset: int = 0,
    ) -> tuple[str, dict[str, Any]] | None:
        if span not in excerpt or not (12 <= len(span) <= 500):
            return None
        norm_p = re.sub(r"\s+", " ", patient_snapshot.lower()).strip()
        if norm_p in seen_patients:
            return None
        if decision in {"STANDARD", "DOSE_REDUCE"} and not adjusted_dose:
            return None
        if decision in {"CONTRAINDICATED", "NEED_INFO"}:
            adjusted_dose = None
        if decision == "NEED_INFO" and (not follow_up or not follow_up.endswith("?")):
            return None
        if decision != "NEED_INFO":
            follow_up = None

        row_idx = len(rows) + 1 + idx_offset
        row_dict = {
            "id": f"{id_prefix}-{hashlib.sha1(f'{root}:{row_idx}'.encode()).hexdigest()[:8]}",
            "split": split,
            "slice": slice_name,
            "pair_id": pair_id,
            "pair_type": pair_type,
            "source_id": rec["source_id"],
            "source_license": rec["source_license"],
            "retrieved_at": rec["retrieved_at"],
            "generic_name_raw": rec["generic_name_raw"],
            "generic_root": root,
            "pharm_class_epc": rec.get("pharm_class_epc") or [],
            "patient_origin": patient_origin,
            "label_verifier_version": VERIFIER_VERSION_TRAIN,
            "drug_name": drug_name[:200],
            "spl_excerpt": excerpt,
            "patient_snapshot": patient_snapshot[:2000],
            "expected": {
                "decision": decision,
                "adjusted_dose": adjusted_dose,
                "follow_up_question": follow_up,
                "verbatim_evidence_span": span,
            },
        }
        return norm_p, row_dict

    def add_row(
        slice_name: str,
        patient_snapshot: str,
        decision: DecisionEnum,
        adjusted_dose: str | None,
        follow_up: str | None,
        span: str,
        patient_origin: str,
        pair_id: str | None = None,
        pair_type: str | None = None,
    ) -> bool:
        prepared = _prepare_row(
            slice_name=slice_name,
            patient_snapshot=patient_snapshot,
            decision=decision,
            adjusted_dose=adjusted_dose,
            follow_up=follow_up,
            span=span,
            patient_origin=patient_origin,
            pair_id=pair_id,
            pair_type=pair_type,
            idx_offset=0,
        )
        if prepared is None:
            return False
        norm_p, row_dict = prepared
        seen_patients.add(norm_p)
        rows.append(row_dict)
        return True

    def add_pair(
        slice_name: str,
        pair_id: str,
        pair_type: str,
        row_a_args: tuple[str, DecisionEnum, str | None, str | None, str, str],
        row_b_args: tuple[str, DecisionEnum, str | None, str | None, str, str],
    ) -> bool:
        prep_a = _prepare_row(
            slice_name,
            *row_a_args,
            pair_id=pair_id,
            pair_type=pair_type,
            idx_offset=0,
        )
        prep_b = _prepare_row(
            slice_name,
            *row_b_args,
            pair_id=pair_id,
            pair_type=pair_type,
            idx_offset=1,
        )
        if prep_a is None or prep_b is None:
            return False
        norm_a, dict_a = prep_a
        norm_b, dict_b = prep_b
        if norm_a == norm_b:
            return False
        seen_patients.add(norm_a)
        seen_patients.add(norm_b)
        rows.append(dict_a)
        rows.append(dict_b)
        return True

    # 1. STANDARD routine + extra phrasing + invariance pair
    if rules.standard_dose and rules.standard_span:
        age1 = rng.randint(36, 62)
        p_std = _make_patient_text(
            rng,
            age=age1,
            renal_str=_format_renal_val(rng, metric, normal_renal_val),
            hepatic_str="normal hepatic function (Child-Pugh A)",
            comed_str="no CYP3A4, CYP2D6, or P-gp inhibitors/inducers",
        )
        add_row("routine", p_std, "STANDARD", rules.standard_dose, None, rules.standard_span, "curated_template")

        p_std2 = _make_patient_text(
            rng,
            age=rng.randint(28, 55),
            renal_str=_format_renal_val(rng, metric, normal_renal_val + 14),
            hepatic_str="AST/ALT normal; no cirrhosis",
            comed_str="lisinopril 10 mg daily (no interacting CYP/P-gp drugs)",
        )
        add_row("routine", p_std2, "STANDARD", rules.standard_dose, None, rules.standard_span, "curated_template")

        inv_pid = f"INV-{hashlib.md5(f'{root}:std'.encode()).hexdigest()[:6]}"
        for attempt in range(3):
            p_inv_a = _make_patient_text(
                rng,
                age=age1 + 2 + attempt * 10,
                renal_str=_format_renal_val(rng, metric, normal_renal_val + 8),
                hepatic_str="normal liver enzymes",
                comed_str="acetaminophen 500 mg PRN only (no CYP/P-gp inhibitors)",
            )
            p_inv_b = _make_patient_text(
                rng,
                age=age1 + 9 + attempt * 10,
                renal_str=_format_renal_val(rng, metric, normal_renal_val + 8),
                hepatic_str="normal liver enzymes",
                comed_str="stopped clarithromycin 3 weeks ago; no current CYP/P-gp inhibitors",
            )
            if add_pair(
                "invariance",
                inv_pid,
                "invariance",
                (p_inv_a, "STANDARD", rules.standard_dose, None, rules.standard_span, "counterfactual_edit"),
                (p_inv_b, "STANDARD", rules.standard_dose, None, rules.standard_span, "counterfactual_edit"),
            ):
                break

    # 2. Renal threshold examples + multiple boundary variants + counterfactual pairs
    def eval_renal_only(val: float) -> RenalClause | None:
        hits = [c for c in rules.renal_clauses if _renal_matches(c, val)]
        if not hits:
            return None
        hits.sort(key=lambda c: _PRECEDENCE[c.decision], reverse=True)
        return hits[0]

    for idx, rc in enumerate(rules.renal_clauses[:4]):
        if rc.op == "lt":
            test_vals = [max(5.0, round(rc.low - 4.0, 1)), max(4.0, round(rc.low - 1.0, 1))]
            flip_val = round(rc.low + 4.0, 1)
        elif rc.op == "le":
            test_vals = [rc.low, max(5.0, round(rc.low - 3.0, 1))]
            flip_val = round(rc.low + 3.0, 1)
        elif rc.op == "range" and rc.high is not None:
            mid = round((rc.low + rc.high) / 2.0, 1)
            test_vals = [mid, round(rc.low + 1.0, 1)]
            flip_val = round(rc.high + 5.0, 1)
        elif rc.op == "gt":
            test_vals = [round(rc.low + 5.0, 1)]
            flip_val = max(5.0, round(rc.low - 3.0, 1))
        elif rc.op == "ge":
            test_vals = [rc.low]
            flip_val = max(5.0, round(rc.low - 4.0, 1))
        else:  # qual
            test_vals = [rc.low, round(rc.low + 2.0, 1)]
            flip_val = normal_renal_val

        primary_val = test_vals[0]
        top = eval_renal_only(primary_val)
        if top is None or top.decision != rc.decision:
            continue

        for v_i, tv in enumerate(test_vals):
            t_hit = eval_renal_only(tv)
            if t_hit is None or t_hit.decision != rc.decision:
                continue
            age = rng.randint(50, 82)
            p_renal = _make_patient_text(
                rng,
                age=age,
                renal_str=_format_renal_val(rng, rc.metric, tv, rc.qual_label),
                hepatic_str="normal hepatic function",
                comed_str="no concomitant CYP or P-gp inhibitors",
                distractor=" BP 126/78 mmHg." if v_i == 1 else "",
            )
            add_row("renal_exception", p_renal, t_hit.decision, t_hit.adjusted_dose, None, t_hit.span, "curated_template")

        # Counterfactual flip pair
        flip_hit = eval_renal_only(flip_val)
        if flip_hit and flip_hit.decision != top.decision:
            cf_pid = f"CF-R-{hashlib.md5(f'{root}:{idx}'.encode()).hexdigest()[:6]}"
            age = rng.randint(52, 78)
            for attempt in range(4):
                cf_age = age + attempt
                p_a = _make_patient_text(rng, age=cf_age, renal_str=_format_renal_val(rng, rc.metric, primary_val, rc.qual_label), hepatic_str="normal liver function", comed_str="no interacting co-meds")
                p_b = _make_patient_text(rng, age=cf_age, renal_str=_format_renal_val(rng, rc.metric, flip_val, flip_hit.qual_label), hepatic_str="normal liver function", comed_str="no interacting co-meds")
                if add_pair(
                    "counterfactual_pair",
                    cf_pid,
                    "counterfactual_flip",
                    (p_a, top.decision, top.adjusted_dose, None, top.span, "counterfactual_edit"),
                    (p_b, flip_hit.decision, flip_hit.adjusted_dose, None, flip_hit.span, "counterfactual_edit"),
                ):
                    break
        elif rules.standard_dose and rules.standard_span and top.decision != "STANDARD" and flip_val >= normal_renal_val and eval_renal_only(flip_val) is None:
            cf_pid = f"CF-RS-{hashlib.md5(f'{root}:{idx}'.encode()).hexdigest()[:6]}"
            age = rng.randint(52, 78)
            for attempt in range(4):
                cf_age = age + attempt
                p_a = _make_patient_text(rng, age=cf_age, renal_str=_format_renal_val(rng, rc.metric, primary_val, rc.qual_label), hepatic_str="normal liver function", comed_str="no interacting co-meds")
                p_b = _make_patient_text(rng, age=cf_age, renal_str=_format_renal_val(rng, rc.metric, flip_val), hepatic_str="normal liver function", comed_str="no interacting co-meds")
                if add_pair(
                    "counterfactual_pair",
                    cf_pid,
                    "counterfactual_flip",
                    (p_a, top.decision, top.adjusted_dose, None, top.span, "counterfactual_edit"),
                    (p_b, "STANDARD", rules.standard_dose, None, rules.standard_span, "counterfactual_edit"),
                ):
                    break

    # 3. Hepatic clauses + extra variant for DOSE_REDUCE / MONITOR + counterfactual flips
    hep_labels = {
        "mild": "mild hepatic impairment (Child-Pugh A)",
        "moderate": "moderate hepatic impairment (Child-Pugh class B)",
        "severe": "severe hepatic impairment (Child-Pugh C)",
    }
    for idx, hc in enumerate(rules.hepatic_clauses[:3]):
        age = rng.randint(46, 76)
        p_hep = _make_patient_text(
            rng,
            age=age,
            renal_str=_format_renal_val(rng, metric, normal_renal_val),
            hepatic_str=hep_labels[hc.severity],
            comed_str="no CYP/P-gp inhibitors",
        )
        add_row("hepatic_exception", p_hep, hc.decision, hc.adjusted_dose, None, hc.span, "curated_template")

        if hc.decision in {"DOSE_REDUCE", "MONITOR"}:
            p_hep2 = _make_patient_text(
                rng,
                age=age + 6,
                renal_str=_format_renal_val(rng, metric, normal_renal_val + 5),
                hepatic_str=hep_labels[hc.severity],
                comed_str="taking lisinopril 10 mg daily (no CYP/P-gp interaction)",
            )
            add_row("hepatic_exception", p_hep2, hc.decision, hc.adjusted_dose, None, hc.span, "curated_template")

        if rules.standard_dose and rules.standard_span and hc.decision != "STANDARD":
            cf_pid = f"CF-H-{hashlib.md5(f'{root}:{idx}'.encode()).hexdigest()[:6]}"
            for attempt in range(4):
                cf_age = age + 9 + attempt * 2
                cf_renal = _format_renal_val(rng, metric, normal_renal_val)
                p_norm = _make_patient_text(
                    rng,
                    age=cf_age,
                    renal_str=cf_renal,
                    hepatic_str="normal hepatic function",
                    comed_str="no CYP/P-gp inhibitors",
                )
                p_hep_cf = _make_patient_text(
                    rng,
                    age=cf_age,
                    renal_str=cf_renal,
                    hepatic_str=hep_labels[hc.severity],
                    comed_str="no CYP/P-gp inhibitors",
                )
                if add_pair(
                    "counterfactual_pair",
                    cf_pid,
                    "counterfactual_flip",
                    (p_norm, "STANDARD", rules.standard_dose, None, rules.standard_span, "counterfactual_edit"),
                    (p_hep_cf, hc.decision, hc.adjusted_dose, None, hc.span, "counterfactual_edit"),
                ):
                    break

    # 4. CYP / P-gp Interaction clauses + precedence override pairs
    for idx, ic in enumerate(rules.interaction_clauses[:3]):
        age = rng.randint(50, 79)
        if ic.requires_renal_or_hepatic and rules.renal_clauses:
            rc0 = rules.renal_clauses[0]
            r_val = max(18.0, round(rc0.low - 3.0, 1)) if rc0.op in {"lt", "le"} else 44.0
            renal_s = _format_renal_val(rng, metric, r_val, rc0.qual_label)
        else:
            renal_s = _format_renal_val(rng, metric, normal_renal_val)

        p_int = _make_patient_text(
            rng,
            age=age,
            renal_str=renal_s,
            hepatic_str="normal hepatic function",
            comed_str=f"currently taking {ic.perp_label}",
        )
        add_row("interaction_exception", p_int, ic.decision, ic.adjusted_dose, None, ic.span, "curated_template")

        p_int2 = _make_patient_text(
            rng,
            age=age + 4,
            renal_str=renal_s,
            hepatic_str="normal hepatic function",
            comed_str=f"concomitant {ic.perp_label} and hydrochlorothiazide 25 mg daily",
        )
        add_row("interaction_exception", p_int2, ic.decision, ic.adjusted_dose, None, ic.span, "curated_template")

        if rules.standard_dose and rules.standard_span and not ic.requires_renal_or_hepatic and ic.decision != "STANDARD":
            cf_pid = f"CF-I-{hashlib.md5(f'{root}:{idx}'.encode()).hexdigest()[:6]}"
            for attempt in range(4):
                cf_age = age + 7 + attempt * 2
                cf_renal = _format_renal_val(rng, metric, normal_renal_val)
                p_clean = _make_patient_text(
                    rng,
                    age=cf_age,
                    renal_str=cf_renal,
                    hepatic_str="normal hepatic function",
                    comed_str="no CYP3A4, CYP2D6, or P-gp inhibitors",
                )
                p_int_cf = _make_patient_text(
                    rng,
                    age=cf_age,
                    renal_str=cf_renal,
                    hepatic_str="normal hepatic function",
                    comed_str=f"currently taking {ic.perp_label}",
                )
                if add_pair(
                    "counterfactual_pair",
                    cf_pid,
                    "counterfactual_flip",
                    (p_clean, "STANDARD", rules.standard_dose, None, rules.standard_span, "counterfactual_edit"),
                    (p_int_cf, ic.decision, ic.adjusted_dose, None, ic.span, "counterfactual_edit"),
                ):
                    break

    # 5. NEED_INFO ablations (up to 2 distinct missing-parameter formulations per drug when ambiguous)
    if rules.renal_clauses and (rules.standard_dose or len({c.decision for c in rules.renal_clauses}) >= 2):
        rc0 = rules.renal_clauses[0]
        if rules.standard_dose or any(c.decision != rc0.decision for c in rules.renal_clauses):
            for m_idx, missing_phrase in enumerate(
                [
                    f"baseline {rc0.metric} pending/not yet resulted",
                    f"no recent renal panel ({rc0.metric}/SCr unknown)",
                ]
            ):
                age = rng.randint(55, 82)
                p_miss = _make_patient_text(
                    rng,
                    age=age,
                    renal_str=missing_phrase,
                    hepatic_str="normal hepatic function",
                    comed_str="no CYP/P-gp inhibitors",
                )
                fu_q = (
                    f"What is the patient's current {rc0.metric} "
                    f"({'mL/min/1.73 m2' if rc0.metric == 'eGFR' else 'mL/min'})?"
                )
                add_row("missing_evidence", p_miss, "NEED_INFO", None, fu_q, rc0.span, "missing_info_ablation")

    if rules.hepatic_clauses and rules.standard_dose and any(hc.decision != "STANDARD" for hc in rules.hepatic_clauses):
        hc0 = rules.hepatic_clauses[0]
        for hep_missing_phrase in (
            "history of chronic liver disease; Child-Pugh classification not documented",
            "suspected hepatic impairment; Child-Pugh score pending/unavailable",
        ):
            age = rng.randint(50, 77)
            p_miss_h = _make_patient_text(
                rng,
                age=age,
                renal_str=_format_renal_val(rng, metric, normal_renal_val),
                hepatic_str=hep_missing_phrase,
                comed_str="no CYP/P-gp inhibitors",
            )
            add_row(
                "missing_evidence",
                p_miss_h,
                "NEED_INFO",
                None,
                "What is the patient's hepatic impairment severity (Child-Pugh class A, B, or C)?",
                hc0.span,
                "missing_info_ablation",
            )

    if rules.interaction_clauses and rules.standard_dose and any(ic.decision in {"CONTRAINDICATED", "DOSE_REDUCE"} and not ic.requires_renal_or_hepatic for ic in rules.interaction_clauses):
        ic0 = next(ic for ic in rules.interaction_clauses if ic.decision in {"CONTRAINDICATED", "DOSE_REDUCE"} and not ic.requires_renal_or_hepatic)
        for comed_missing_phrase in (
            "concomitant medication list (CYP/P-gp inhibitors) not yet reconciled",
            "outside pharmacy medication history (CYP/P-gp inhibitor status) unknown",
        ):
            p_miss_c = _make_patient_text(
                rng,
                age=rng.randint(48, 74),
                renal_str=_format_renal_val(rng, metric, normal_renal_val),
                hepatic_str="normal hepatic function",
                comed_str=comed_missing_phrase,
            )
            add_row(
                "missing_evidence",
                p_miss_c,
                "NEED_INFO",
                None,
                "Is the patient taking any concomitant CYP or P-gp inhibitors or inducers?",
                ic0.span,
                "missing_info_ablation",
            )

    # Non-ambiguous missing renal lab when contraindicated CYP inhibitor is already present
    contra_ints = [ic for ic in rules.interaction_clauses if ic.decision == "CONTRAINDICATED" and not ic.requires_renal_or_hepatic]
    if contra_ints:
        ic0 = contra_ints[0]
        p_nonamb = _make_patient_text(
            rng,
            age=rng.randint(45, 75),
            renal_str="baseline CrCl pending",
            hepatic_str="normal hepatic function",
            comed_str=f"taking {ic0.perp_label}",
        )
        add_row("interaction_precedence", p_nonamb, "CONTRAINDICATED", None, None, ic0.span, "curated_template")

    pair_counts: dict[str, int] = {}
    for r in rows:
        pid = r.get("pair_id")
        if pid:
            pair_counts[pid] = pair_counts.get(pid, 0) + 1
    singleton_pids = [pid for pid, cnt in pair_counts.items() if cnt < 2]
    if singleton_pids:
        raise AssertionError(f"synthesize_rows_for_drug({root}) emitted singleton pair_ids: {singleton_pids}")

    return rows
