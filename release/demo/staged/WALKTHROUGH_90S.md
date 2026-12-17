# LabelDose — 90-Second Judge Walkthrough Script

**Launch Locally**:
```powershell
.\.venv\Scripts\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` (or the public Hugging Face Space URL once deployed from `release/demo/staged/`).

---

## 0:00 – 0:15 | Provenance Header & Case 1: Ordinary Workflow (`levetiracetam`, `SC-CASE1A`)
1. Point out the explicit provenance pill in the header (`LIVE INFERENCE` vs. `SAVED REPLAY`), the pinned checkpoint badge (`Qwen/Qwen3.5-0.8B@2fc06364` or adapted LoRA version), and the persistent research-only CDS disclaimer.
2. The showcase opens directly on **Case 1 (`SC-CASE1A`)**: a 34-year-old adult with newly diagnosed partial-onset seizures, normal renal function (`CrCl 88 mL/min`), and no interacting co-medications.
3. Highlight the side-by-side comparison:
   - **Well-Prompted Base `Qwen/Qwen3.5-0.8B`** collapses to `"MONITOR"` with `adjusted_dose: "1000 mg twice daily"` and cites the renal-impairment warning clause.
   - **Rule Baseline** grabs `"7 mg"` from the pediatric `1 Month to < 6 Months: 7 mg/kg twice daily` sentence.
   - **Expected / LabelDose Target**: `"STANDARD"`, `"500 mg twice daily"`, grounded verbatim to `"Initiate treatment with a daily dose of 1000 mg/day, given as twice-daily dosing (500 mg twice daily)."` in the `<mark>` Evidence Span Inspector.

## 0:15 – 0:45 | Case 2: Single Decisive Fact Reversal (`ranolazine`, `SC-CASE2A` → `SC-CASE2B`)
1. Click **Case 2 (Fact Reversal)** (`SC-CASE2A`): 67-year-old male with chronic stable angina, `CrCl 72 mL/min`, **no liver cirrhosis**, taking **diltiazem 180 mg daily** (moderate CYP3A inhibitor).
   - Correct decision: **`DOSE_REDUCE`** (`"500 mg twice daily"`), citing `"Limit the maximum dose of ranolazine extended-release tablet to 500 mg twice daily in patients on moderate CYP3A inhibitors such as diltiazem, verapamil, and erythromycin."`
2. Now toggle the single decisive clinical fact (**documented liver cirrhosis** on abdominal ultrasound, `SC-CASE2B`) in the editable patient controls and re-run:
   - Strict precedence (`CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD`) flips the decision cleanly from **`DOSE_REDUCE`** to **`CONTRAINDICATED`** (`adjusted_dose: null`), and updates the `<mark>` highlight to `"Ranolazine is contraindicated in patients with liver cirrhosis."`
   - Contrast against brittle regex rules that ignore precedence or fail counterfactual flips (`0.00%` flip pair accuracy on `val`).

## 0:45 – 1:10 | Case 3: Missing-Evidence `NEED_INFO` (`pregabalin`, `SC-CASE3A` → `SC-CASE3B`)
1. Click **Case 3 (Missing Evidence)** (`SC-CASE3A`): 66-year-old female starting pregabalin for postherpetic neuralgia; weight & BP provided, but **outpatient renal panel and CLcr not yet resulted**.
   - Base `Qwen/Qwen3.5-0.8B` frequently guesses instead of abstaining (`NEED_INFO` F1 `0.057` on `val`).
   - **LabelDose** returns **`NEED_INFO`**, `adjusted_dose: null`, and a targeted `follow_up_question`: `"What is the patient's estimated creatinine clearance (CLcr in mL/min)?"`, grounded to `"To use this dosing table, an estimate of the patient's CLcr in mL/min is needed."`
2. Click the quick edit control to supply `CrCl 68 mL/min` (`SC-CASE3B`): the decision resolves cleanly to **`STANDARD`** (`"75 to 150 mg two times a day, or 50 to 100 mg three times a day (150 to 300 mg/day)"`).

## 1:10 – 1:30 | Benchmark Drawer & Guardrail Audit
1. Open the **Benchmark & Limitations** drawer (backed live by `GET /api/benchmark` from `results/benchmark_results.json`).
2. Highlight matched sample counts (`val n=295` across `30` generic roots; `sealed_test n=199` across `35` roots), `95%` cluster bootstrap CIs, `+pp` deltas, `critical_false_reassurance_rate`, and the deterministic guardrail flags (`ungrounded_span_repaired`, `invalid_json_fallback`, schema consistency enforcement).
