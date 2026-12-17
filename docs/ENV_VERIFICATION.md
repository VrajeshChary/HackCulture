# Environment Verification Report

Verified on **2026-12-14** in `d:\Hacksmiths United\HackCulture\.venv`.

## 1. Host & GPU Inspection

- **OS**: Windows (x86_64)
- **Global Python**: `3.13.11` (`C:\Program Files\Python313\python.exe`) — global `torch` was `2.10.0+cpu` (`cuda_available=False`), so an isolated `.venv` with CUDA PyTorch was created.
- **`uv` Check**: Not on system `PATH` globally (`uv-receipt.json` pointed to a missing path), so `uv==0.13.15` was installed inside `.venv` to manage fast wheel downloads cleanly.
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (6144 MiB VRAM, Driver `616.92`, CUDA UMD `13.4`)
- **`bfloat16` Support**: `torch.cuda.is_bf16_supported() == True`

## 2. Isolated Environment & Pinned Versions

Created isolated virtual environment at `d:\Hacksmiths United\HackCulture\.venv` (Python `3.13.11`) with CUDA 13.0 PyTorch wheels (`https://download.pytorch.org/whl/cu130`).

| Package | Verified Version |
|---|---|
| `torch` | `2.14.1+cu130` |
| `torchvision` | `0.29.1+cu130` |
| `adaption` | `0.21.0` |
| `transformers` | `5.27.1` |
| `peft` | `0.22.0` |
| `accelerate` | `1.16.0` |
| `datasets` | `5.2.0` |
| `huggingface-hub` | `2.7.0` |
| `safetensors` | `0.8.0` |
| `tokenizers` | `0.23.3` |
| `kaggle` | `2.2.5` |
| `fastapi` | `0.168.0` |
| `uvicorn` | `0.57.0` |
| `pytest` | `9.2.0` |
| `pydantic` | `2.14.4` |
| `scipy` | `1.18.1` |
| `python-dotenv` | `1.2.4` |
| `httpx` | `0.29.0` |
| `pillow` | `13.0.0` |

CUDA sanity check inside `.venv`:
```
torch: 2.14.1+cu130 | cuda_available: True | device: NVIDIA GeForce RTX 3050 6GB Laptop GPU
```

## 3. `adaption` SDK Verification

- `import adaption; from adaption import Adaption` succeeds cleanly with **no API key error on import** (`adaption.__version__ == "0.21.0"`).
- `Adaption.__init__` accepts `api_key`, `base_url`, `timeout`, `max_retries`, `default_headers`, `default_query`, `http_client`, etc., deferring credential checks until client calls.

## 4. `Qwen/Qwen3.5-0.8B` Architecture & Loading Verification

### Model Config & AutoModel Classes (`transformers==5.27.1`)
- `config.json` specifies:
  - `architectures`: `["Qwen3_5ForConditionalGeneration"]`
  - `model_type`: `"qwen3_5"`
  - `text_config.model_type`: `"qwen3_5_text"`
  - Hybrid layout: 24 layers (`6 × (3 × linear_attention [Gated DeltaNet] → FFN, 1 × full_attention [Gated Attention] → FFN)`), `hidden_size=1024`, `vocab_size=248320`, `max_position_embeddings=262144`, native `dtype="bfloat16"`, plus `vision_config` (`depth=12`, `hidden_size=768`).
- Both AutoModel mappings are present in `transformers==5.27.1`:
  - `AutoModelForImageTextToText` → `Qwen3_5ForConditionalGeneration` (473 tensors, full multimodal model)
  - `AutoModelForCausalLM` → `Qwen3_5ForCausalLM` (320 tensors, loads text backbone only and skips vision encoder, saving ~184 MiB VRAM)

### Important Windows / Runtime Findings
1. **Hub Kernelization (`use_kernels=False` required on Windows)**:
   - Because `kernels==0.19.1` is installed, calling `from_pretrained(..., device_map="cuda")` with default `use_kernels=True` downloads `kernels-community/fla` and fails with `ModuleNotFoundError: No module named 'triton'` on Windows.
   - Passing **`use_kernels=False`** cleanly disables hub kernelization and falls back to `transformers`' reference PyTorch implementations (`causal_conv1d_fn`, `chunk_gated_delta_rule`, `causal_conv1d_update`, `fused_recurrent_gated_delta_rule`).
2. **HF Hub Xet Fallback (`HF_HUB_DISABLE_XET=1`)**:
   - `hf-xet==1.8.2` failed with a `CAS Client Error` connecting to `cas-server.xethub.hf.co` in this environment. Setting `HF_HUB_DISABLE_XET=1` uses standard HTTPS downloads reliably.

### GPU Load & Generation Smoke Test (`torch.bfloat16`, `device_map="cuda"`, `use_kernels=False`)

| Loader Class | Weights Loaded | Load Time | VRAM Allocated (Idle) | Peak VRAM (Gen) | Throughput (Greedy) |
|---|---|---|---|---|---|
| `AutoModelForImageTextToText` (`Qwen3_5ForConditionalGeneration`) | 473 / 473 | `3.65 s` | `1627.0 MiB` (`1644.0 MiB` reserved) | `1664.0 MiB` | `9.06 tok/s` (`44 tok` in `4.86 s`) |
| `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`) | 320 / 320 | ~`1.5 s` | `1443.2 MiB` | — | `7.80 tok/s` (`32 tok` in `4.10 s`) |

Both configurations fit comfortably within the 6144 MiB VRAM budget of the RTX 3050 Laptop GPU (~4.4–4.7 GiB free headroom for LoRA/QLoRA fine-tuning and batching).

- **Smoke test output (`enable_thinking=False`, greedy)**:
  > `"Cultural adaptation is essential in AI because it ensures that the model's outputs are not only technically accurate but also culturally resonant, preventing the generation of content that alienates or misrepresents diverse communities.<|im_end|>\n<|endoftext|>"`

## 5. Chat Template & Thinking Mode Findings

Inspected `Qwen/Qwen3.5-0.8B` `tokenizer_config.json` / `chat_template.jinja` and verified empirically with `AutoTokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`:

- **Default (omitting `enable_thinking`)**:
  Appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` — **thinking mode is OFF by default**.
- **`enable_thinking=False`**:
  Appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` — explicitly enforces non-thinking mode (ideal for low-latency structured cultural adaptation / classification / JSON outputs).
- **`enable_thinking=True`**:
  Appends `<|im_start|>assistant\n<think>\n` — activates explicit step-by-step reasoning (`Thinking Process: ... </think>`) before the final answer.
- **No `/think` or `/nothink` soft switches**:
  Per `Qwen/Qwen3.5-0.8B`'s `README.md`, Qwen3.5 does **not** support Qwen3-style `/think` / `/nothink` text tags; `enable_thinking` in `apply_chat_template` must be used instead.
