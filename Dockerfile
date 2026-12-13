# RunPod Serverless Worker Image for Qwen-Image-Edit-2511
FROM ostris/aitoolkit:latest

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

RUN /app/ai-toolkit/venv/bin/pip install --no-cache-dir "runpod>=1.7.7" && \
    /app/ai-toolkit/venv/bin/python -c "import torch, diffusers, peft, transformers, runpod; from diffusers import QwenImageEditPlusPipeline; print('Worker runtime verified OK')"

COPY weights/ /app/weights/
COPY handler.py /app/handler.py

ENTRYPOINT []
CMD ["/app/ai-toolkit/venv/bin/python", "-u", "/app/handler.py"]
