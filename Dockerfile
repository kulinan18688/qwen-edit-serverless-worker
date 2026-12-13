# RunPod Serverless Worker Image for Qwen-Image-Edit-2511
FROM ostris/aitoolkit:latest

LABEL org.opencontainers.image.source="https://github.com/kulinan18688/qwen-edit-serverless-worker"
LABEL org.opencontainers.image.description="Serverless inference worker for Qwen-Image-Edit-2511"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

RUN set -eux; \
    PY=""; \
    for cand in /usr/bin/python3 /opt/venv/bin/python /venv/main/bin/python /app/ai-toolkit/venv/bin/python $(find / -maxdepth 4 -path "*/bin/python3" 2>/dev/null); do \
        if [ -x "$cand" ] && "$cand" -c "import torch, diffusers; from diffusers import QwenImageEditPlusPipeline" >/dev/null 2>&1; then \
            PY="$cand"; break; \
        fi; \
    done; \
    [ -n "$PY" ]; \
    printf '#!/bin/sh\nexec "%s" "$@"\n' "$PY" > /usr/local/bin/worker-python; \
    chmod +x /usr/local/bin/worker-python; \
    command -v openssl >/dev/null || (apt-get update && apt-get install -y --no-install-recommends openssl && rm -rf /var/lib/apt/lists/*); \
    PIP_BREAK_SYSTEM_PACKAGES=1 /usr/local/bin/worker-python -m pip install --no-cache-dir "runpod>=1.7.7"; \
    /usr/local/bin/worker-python -c "import torch, diffusers, peft, transformers, runpod; from diffusers import QwenImageEditPlusPipeline; print('Worker runtime verified OK:', torch.__version__, diffusers.__version__)"

COPY weights/ /app/weights/
COPY handler.py /app/handler.py

ENTRYPOINT []
CMD ["/usr/local/bin/worker-python", "-u", "/app/handler.py"]
