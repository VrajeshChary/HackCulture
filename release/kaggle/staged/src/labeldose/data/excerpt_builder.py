"""Clean verbatim SPL excerpt extraction from raw openFDA drug label records."""

from __future__ import annotations

import re
from typing import Any

# Split sentences carefully without breaking section numbers (2.1, 8.6), decimals (1.5), or e.g./vs.
_SENT_SPLIT_RE = re.compile(
    r"(?<!\d)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bDr)(?<!\bapprox)(?<=[\.\?\!])\s+(?=[A-Z0-9\(•\-])|\n+"
)

_DOSAGE_RE = re.compile(
    r"\b(recommended|starting|initial|usual|adult|maintenance|maximum)\b.{0,120}\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|units|ml)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg)\s*(?:once|twice|three times|every|daily|orally|bid|tid|qd|q\d+h)\b",
    flags=re.IGNORECASE,
)

_RENAL_RE = re.compile(
    r"\b(crcl|clcr|egfr|creatinine clearance|glomerular filtration|renal impairment|"
    r"renal function|renal insufficiency|kidney|hemodialysis|dialysis|esrd|serum creatinine|"
    r"ml/min|ml/minute)\b",
    flags=re.IGNORECASE,
)

_HEPATIC_RE = re.compile(
    r"\b(child[- ]pugh|hepatic impairment|hepatic insufficiency|liver failure|cirrhosis|hepatic function)\b",
    flags=re.IGNORECASE,
)

_INTERACTION_RE = re.compile(
    r"\b(cyp3a4?|cyp2d6|cyp2c19|cyp2c9|cyp2c8|cyp1a2|p-gp|p-glycoprotein|oatp|bcrp|ugt|"
    r"strong.*inhibitor|moderate.*inhibitor|strong.*inducer|concomitant|coadministration|"
    r"ketoconazole|itraconazole|clarithromycin|ritonavir|rifampin|dronedarone|cyclosporine|"
    r"fluconazole|verapamil|diltiazem|amiodarone|carbamazepine|phenytoin|gemfibrozil)\b",
    flags=re.IGNORECASE,
)

_CONTRA_RE = re.compile(
    r"\b(contraindicated|contraindications|do not use|should not be|avoid coadministration|"
    r"not recommended|must not)\b",
    flags=re.IGNORECASE,
)

_NOISE_RE = re.compile(
    r"\b(pregnancy|pregnant|lactation|breastfeeding|lactating|nursing mothers|carcinogenesis|mutagenesis|"
    r"animal data|reproductive|teratogenic|embryo-fetal|infertility|how supplied|storage|"
    r"clinical studies|pharmacokinetics in healthy|prepare the oral suspension|reconstitution|"
    r"rats|mice|rabbits|fetuses|gestation|maternal|pediatric patients?\s+(?:weighing|aged))\b",
    flags=re.IGNORECASE,
)

_HARD_ANIMAL_RE = re.compile(
    r"\b(rats|mice|rabbits|fetuses|gestation|pregnancy|pregnant|breastfeeding|lactating)\b",
    flags=re.IGNORECASE,
)


def split_spl_sentences(text: str) -> list[str]:
    if not text:
        return []
    raw_parts = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    for part in raw_parts:
        s = re.sub(r"\s+", " ", part).strip()
        if len(s) >= 12:
            out.append(s)
    return out


def build_focused_spl_excerpt(record: dict[str, Any], max_chars: int = 2200) -> str:
    """
    Build a concise, 100%-verbatim clinical dosing excerpt from raw openFDA SPL sections.
    Combines adult dosing, renal impairment, hepatic impairment, contraindications, and
    CYP/P-gp interaction sentences while filtering pregnancy/animal/storage noise.
    """
    sections = record.get("sections") or {}
    dosage_sents = split_spl_sentences(sections.get("dosage_and_administration", ""))
    pop_sents = split_spl_sentences(sections.get("use_in_specific_populations", ""))
    contra_sents = split_spl_sentences(sections.get("contraindications", ""))
    inter_sents = split_spl_sentences(sections.get("drug_interactions", ""))
    warn_sents = split_spl_sentences(sections.get("warnings_and_precautions", ""))

    selected: list[str] = []
    seen_norm: set[str] = set()

    def add_sent(s: str, limit: int = 420) -> bool:
        if len(s) > limit:
            # Trim long sentences cleanly at clause boundaries if needed? Better: keep verbatim <= 420,
            # or skip ultra-long multi-page dumps unless truncated at a clean semicolon/period.
            cut = s[:limit]
            m = re.search(r"[.;]\s+[^.;]*$", cut)
            if m and m.start() >= 40:
                s = cut[: m.start() + 1].strip()
            else:
                return False
        norm = re.sub(r"\s+", " ", s.lower()).strip()
        if norm in seen_norm:
            return False
        if _HARD_ANIMAL_RE.search(s):
            return False
        if _NOISE_RE.search(s) and not (_RENAL_RE.search(s) or _HEPATIC_RE.search(s) or _INTERACTION_RE.search(s)):
            return False
        if sum(len(x) + 1 for x in selected) + len(s) > max_chars:
            return False
        seen_norm.add(norm)
        selected.append(s)
        return True

    # 1. Core adult/standard dosage sentences (up to 4)
    dosage_added = 0
    for s in dosage_sents:
        if _DOSAGE_RE.search(s) and not _NOISE_RE.search(s):
            if add_sent(s):
                dosage_added += 1
            if dosage_added >= 4:
                break

    # 2. Renal & hepatic dosing sentences from dosage_and_administration & specific_populations
    renal_hepatic_added = 0
    for s in dosage_sents + pop_sents:
        if _RENAL_RE.search(s) or _HEPATIC_RE.search(s):
            if add_sent(s):
                renal_hepatic_added += 1
            if renal_hepatic_added >= 8:
                break

    # 3. Contraindications (excluding generic hypersensitivity-only boilerplate unless informative)
    contra_added = 0
    for s in contra_sents:
        if _RENAL_RE.search(s) or _HEPATIC_RE.search(s) or _INTERACTION_RE.search(s) or _CONTRA_RE.search(s):
            if ("hypersensitivity" in s.lower() or "hypersensitive" in s.lower()) and not (
                _RENAL_RE.search(s) or _HEPATIC_RE.search(s) or _INTERACTION_RE.search(s)
            ):
                continue
            if add_sent(s):
                contra_added += 1
            if contra_added >= 4:
                break

    # 4. Drug interactions (CYP / P-gp / dose adjustment / avoid)
    inter_added = 0
    for s in dosage_sents + inter_sents + warn_sents:
        if _INTERACTION_RE.search(s) and (
            _CONTRA_RE.search(s) or "reduce" in s.lower() or "dose" in s.lower() or "adjust" in s.lower() or "monitor" in s.lower()
        ):
            if add_sent(s):
                inter_added += 1
            if inter_added >= 5:
                break

    return " ".join(selected).strip()
