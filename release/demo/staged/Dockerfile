# LabelDose Interactive Capability Showcase (Hugging Face Space / Docker)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    PORT=7860

WORKDIR /app

# Install runtime dependencies (CPU/GPU-compatible FastAPI + Transformers/PEFT)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "fastapi>=0.115.0" \
      "uvicorn>=0.30.0" \
      "pydantic>=2.0" \
      "httpx>=0.27" \
      "python-dotenv>=1.0" \
      "torch>=2.4.0" \
      "transformers>=4.57.0" \
      "peft>=0.14.0" \
      "accelerate>=1.0.0" \
      "safetensors>=0.4.5" \
      "huggingface-hub>=0.25.0" \
      "scipy>=1.13.0" \
      "numpy>=1.26.0"

COPY pyproject.toml ./
COPY src ./src
COPY app ./app
COPY scripts/run_app.py ./scripts/run_app.py
COPY data/splits/showcase.jsonl ./data/splits/showcase.jsonl
COPY data/manifests/split_manifest.json ./data/manifests/split_manifest.json
COPY results/benchmark_results.json ./results/benchmark_results.json
COPY results/edge_case_report.json ./results/edge_case_report.json
COPY results/predictions/showcase_replay.json ./results/predictions/showcase_replay.json

# Optional: include exported Adaption LoRA adapter if staged alongside bundle
COPY checkpoints ./checkpoints

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 7860

CMD ["python", "scripts/run_app.py", "--host", "0.0.0.0", "--port", "7860"]
