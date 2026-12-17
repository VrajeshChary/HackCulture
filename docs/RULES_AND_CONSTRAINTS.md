# Rules, Constraints & Release Requirements — HackCulture Adaptive Intelligence Challenge

**Verification Date**: `2026-12-14` (Live Clock at Verification: `2026-12-14 20:15 IST` / `Asia/Kolkata`, UTC+05:30)  
**Event**: Adaptive Intelligence Challenge by Adaption  
**Official Event Page**: `https://hackculture.io/hackathons/adaptive-intelligence-challenge`  
**Official Event API (Primary Source)**: `https://api.hackculture.io/api/v1/hackathon?slug=adaptive-intelligence-challenge`  
**Organizer Guide**: `https://hackculture.io/blog/build-your-own-ai-model-adaptive-intelligence-challenge` (published `2026-11-27`)  

---

## 1. Eligibility & Participation Rules

| Rule Item | Verified Value | Primary Source |
| :--- | :--- | :--- |
| **Team Size / Participation Type** | Individual only (`min_team_size = 1`, `max_team_size = 1`). Each participant registers and submits on their own. | HackCulture API (`min_team_size`, `max_team_size`, `rules` §1) |
| **Geographic & Profile Eligibility** | Global, online, `profile_type = "any"`; aimed at builders, researchers, engineers, and domain experts (working professionals). | HackCulture API (`eligibility.details`) |
| **Mandatory Platform Registration** | 1. Register on HackCulture.<br>2. Sign up on Adaption via the official hackathon referral link (`https://adaptionlabs.ai/app/auth/referral?ref=4e76f83e0a2f39bc8a15d5c2`) to claim **1,000 + 250 free credits** (*"No additional credits will be provided"*). | HackCulture API (`about`, `rules` §1, Nov 25 & Dec 14 announcements) |
| **Original Work & Third-Party Rights** | Solution must be original and created by the participant for this hackathon. Third-party tools, libraries, APIs, and datasets are permitted **only in accordance with their applicable terms and licenses**. Plagiarism, falsification, or misrepresentation leads to disqualification. | HackCulture API (`rules` §2, §7) |
| **Weekly Challenges vs. Final Submission** | Weekly challenges (top Adaption token/credit usage + LinkedIn post) are separate from the final HackCulture submission. Only the final HackCulture submission counts as the official hackathon entry. | HackCulture API (`about` NOTE) |

---

## 2. Official Timeline & Critical Deadlines (Asia/Kolkata, IST)

| Phase / Milestone | Start (IST) | End (IST) | UTC Equivalent | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Registration** | `2026-11-19 17:59 IST` | `2026-12-17 23:59 IST` | `2026-11-19T12:30:00Z` → `2026-12-17T18:29:00Z` | HackCulture API `phases[0]` |
| **Build & Final Submission** | `2026-12-10 17:59 IST` | **`2026-12-17 23:59 IST`** | `2026-12-10T12:30:00Z` → `2026-12-17T18:29:00Z` | HackCulture API `phases[1]` + Dec 14 Announcement (`"Submission deadline: 17 December, 11:59 PM IST"`) |
| **Evaluations & Judging** | `2026-12-18 10:00 IST` | `2026-12-19 22:00 IST` | `2026-12-18T04:30:00Z` → `2026-12-19T16:30:00Z` | HackCulture API `phases[2]` |
| **Top 10 Performers Announcement** | `2026-12-19 11:00 IST` | `2026-12-19 18:00 IST` | `2026-12-19T05:30:00Z` → `2026-12-19T12:30:00Z` | HackCulture API `phases[3]` |
| **Winner Announcement / Event End** | `2026-12-21 10:00 IST` | `2026-12-21 22:00 IST` (`23:59 IST` event end) | `2026-12-21T04:30:00Z` → `2026-12-21T16:30:00Z` (`18:29:00Z`) | HackCulture API `phases[4]`, `end_datetime` |

### Internal Operational Cutoffs
- **Remaining Build Time (from `2026-12-14 20:15 IST`)**: ~75h 44m to official cutoff (`2026-12-17 23:59 IST`); ~69h 44m to 6-hour-early target.
- **Last Safe Concept Pivot Time**: **`2026-12-15 20:00 IST`** (leaves 46 hours before early-entry target).
- **Latest Safe Start Time for Final AutoScientist Training**: **`2026-12-16 18:00 IST`** (reserves ~24 hours before the 6-hour-early target for: up to 4h AutoScientist training + 1 retry buffer, `.tgz` checkpoint export, local reload & sealed test evaluation, Hugging Face & Kaggle model/dataset uploads, clean-environment verification, LinkedIn showcase post, and final form submission).
- **Target Verified Entry (6 hours early)**: **`2026-12-17 17:59 IST`**.

---

## 3. Submission Form, Edit Policy & Judging Criteria

### Edit Policy (Critical!)
- **`allow_multiple_submissions = false`** (HackCulture API `phases[1].allow_multiple_submissions`).
- **Non-Editable Policy**: *"Once submitted, Solutions cannot be modified. No changes will be accepted after the deadline."* (HackCulture API `about`).
- **Operational Rule**: All links (`Hugging Face`, `Kaggle`, `LinkedIn`, `GitHub`, `Additional URL`) MUST be live, signed-out accessible, and reconciled against final saved benchmark results **before** clicking final submit.

### Exact Submission Form Fields (`phases[1].submission_questions`)
1. **`Briefly describe your idea`** (`textarea`, **REQUIRED**, ID `question_1794751921772`)
2. **`Project GitHub repository`** (`url`, optional, ID `question_1794751921909`)
3. **`Social Media post link (LinkedIn)`** (`url`, **REQUIRED**, ID `question_1794751922183`)
4. **`Social Media post link (X)`** (`url`, optional, ID `question_1794751922320`)
5. **`Kaggle Link`** (`url`, **REQUIRED**, ID `question_1794751922457`)
6. **`Hugging Face Link`** (`url`, **REQUIRED**, ID `question_1794751922594`)
7. **`Additional URL (any additional work or research done)`** (`url`, optional, ID `question_1794751922731`)

### Official Judging Criteria (`rules` §4)
1. **Measurable performance improvement** over baseline
2. **Quality and originality** of the adapted training dataset
3. **Real-world applicability** and impact
4. **Technical implementation** and use of **Adaptive Data**, **AutoScientist**, and **Visualize**
5. **Open release quality** (model card, documentation, reproducibility) and submission on **Kaggle** and **Hugging Face**

### Prizes (`prizes`)
- **Cash Pool**: ₹3,00,000 INR (Winner: ₹1,50,000; 1st Runner Up: ₹1,00,000; 2nd Runner Up: ₹50,000).
- **Platform Credits & Weekly Goodies**: 1,000 + 250 Adaption credits per participant; 3 weekly goodies winners.

---

## 4. Adaption SDK, Platform Workflow & Export Constraints

**Verified Sources**:
- PyPI `adaption` package: **`v0.21.0`** (`https://pypi.org/pypi/adaption/json`, checked `2026-12-14`)
- Official Python SDK & API Reference: `https://github.com/adaptionlabs/adaption-python` (`README.md`, `api.md`, `src/adaption/types/autoscientist_create_params.py`)
- Official Documentation: `https://docs.adaptionlabs.ai/` (`/adaptive-data/overview/`, `/adaptive-data/invent-a-dataset/`, `/autoscientist/overview/`, `/autoscientist/supported-models/`, `/autoscientist/running-autoscientist/`, `/autoscientist/download-the-model/`, `/autoscientist/interpreting-results/`, `/resources/faq/`)

### End-to-End Adaption Stack Requirements
1. **Adaptive Data / Invent a Dataset**:
   - Supports local upload (CSV, JSON, JSONL, Parquet, PDF, DOCX, PPTX, XLSX, HTML, ZIP, TXT), Hugging Face dataset URL, or Kaggle dataset URL (`datasets.create` / `datasets.upload.*` / `datasets.invent`).
   - Supports `datasets.adapt` with `brand_controls` (`length`, `safety_categories`, `hallucination_mitigation`, `blueprint` system prompt), `recipe_specification` (`reasoning_traces`, deduplication, rephrasing), `datasets.augment`, `datasets.translate`, `datasets.localize`, `datasets.combine`, and `datasets.get_evaluation`.
   - `estimate=True` previews credit cost and duration before spending credits.
   - `datasets.invent` Free plan generation cap: up to 5,000 rows per request (50,000 Builder, 500,000 Enterprise).
   - `datasets.publish(dataset_id, target="huggingface" | "kaggle", target_spec=...)` publishes datasets directly when HF/Kaggle keys are configured.
2. **AutoScientist (`client.autoscientist`)**:
   - **Minimum Effective Dataset Size (Base + Augmentation)**:
     - **SFT (`training_method="instruction"`)**: **1,000 rows** minimum for small/mid models (`< 26B`); **10,000 rows** minimum for Gemma ≥ 26B, Qwen ≥ 35B, and NVIDIA models. (`20,000` rows is a recommended quality target, not a hard launch minimum.)
     - **DPO (`training_method="alignment"`)**: **12,000 preference pairs** minimum across *all* models (plus ≥ 1,000 rows per active stage if `alignment_dpo_fraction` splits SFT+DPO).
   - **Constraint on Multimodal**: Multimodal datasets cannot currently be augmented to meet row minimums.
   - **Batch Size & LoRA**: `batch_size` defaults to `"max"` (passing a wrong integer causes launch failure after acceptance). `lora_r` max is `64`; `lora_alpha` must be `1×` or `2×` `lora_r`.
   - **Loop Control**: `max_iterations` (1–5, default 3), `target_win_rate` (0.5–1.0, default 0.7 small / 0.8 large), `idempotency_key` for safe retries, `wait_for_completion` default timeout 4 hours.
3. **Visualize**:
   - Interactive dataset/row pattern inspection in the Adaption web app (linked to exact rows driving patterns). Should be captured with screenshots/evidence during the cloud run stage.
4. **Checkpoint Export & Reload (`autoscientist.download`)**:
   - `client.autoscientist.with_streaming_response.download(run.id)` streams a compressed `.tgz` archive of the **best** iteration (`best_win_rate`), containing `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `trainer_state.json`, etc.
   - **Hugging Face & Kaggle Model Release**: Extract `.tgz`, verify clean reload against exact base revision, attach model card (intended use, limitations, training workflow, data provenance, evaluation conditions, sample counts, slice results, known regressions, license), tested inference example, and upload to **both** Hugging Face Model Hub and Kaggle Models (plus dataset artifacts where license permits).

---

## 5. Candidate Base Models & Local Reproducibility Constraints

From `https://docs.adaptionlabs.ai/autoscientist/supported-models/` (verified `2026-12-14`, authoritative runtime list via `client.autoscientist.list_models()`):

| Model ID | Size | Methods | Training Types | Min Rows | Warm Start | Max Context (SFT) | Max Batch (SFT) | Gating / License & Local Hardware Fit (`RTX 3050 6GB`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen3.5-0.8B`** | 0.8B | SFT, DPO | `lora` | 1,000 | No | 131,072 | 8 | **Ungated Apache-2.0**. Fits easily in 6GB VRAM (BF16/FP16 ~1.6GB + LoRA). Requires `transformers >= 4.57` (`Qwen3_5ForConditionalGeneration`). |
| **`meta-llama/Llama-3.2-3B-Instruct`** | 3B | SFT, DPO | `lora`, `full` | 1,000 | No | 131,072 | 8 | **Gated** (Llama 3.2 Community License; requires HF access token). Needs 4-bit QLoRA / FP16 CPU offload on 6GB VRAM. |
| **`google/gemma-3-4b-it`** | 4B | SFT, DPO | `lora`, `full` | 1,000 | No | 131,072 | 8 | **Gated** (Gemma Terms of Use; requires HF access token). Needs 4-bit QLoRA on 6GB VRAM. |
| **`Qwen/Qwen3.5-4B`** *(multimodal list)* | 4B | SFT, DPO | `lora` | 1,000 | Yes | 131,072 | 8 | **Ungated Apache-2.0** (confirm `list_models()` text eligibility at runtime). Needs 4-bit QLoRA on 6GB VRAM. |

**Local Verification Environment (checked `2026-12-14`)**:
- GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` VRAM, driver `616.92`)
- Python: `3.13.11`
- **Design Implication**: Selecting **`Qwen/Qwen3.5-0.8B`** (Apache-2.0, ungated, 1,000-row SFT minimum, ~1.6GB FP16) guarantees zero gating blockers for signed-out judges, fast local probe & sealed-test inference on RTX 3050 6GB, and straightforward LoRA export/reload—while leaving `Qwen/Qwen3.5-4B` or `google/gemma-3-4b-it` as an optional upgrade if runtime `list_models()` and credit budget allow.
