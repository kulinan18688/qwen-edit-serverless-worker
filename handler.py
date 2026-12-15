"""RunPod Serverless Single-Seed Worker Handler for `smartBean` `9899` (`Qwen V4.1@step-831`).

Designed for RunPod Serverless (`FROM ostris/aitoolkit:latest`) with:
- `workers.min = 0` (`Active Workers = 0` -> $0.00/hr idle compute)
- `Cached Models` enabled for `Qwen/Qwen-Image-Edit-2511` (`6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9`) -> $0.00/month Network Volume fee
- Supports both plaintext `/app/weights/step-831.safetensors` and AES-256-CBC encrypted `/app/weights/step-831.safetensors.enc`
  (decrypted in-memory to `/dev/shm/step-831.safetensors` via `QWEN_LORA_DECRYPT_KEY` and SHA-256 verified against
  `1e9c29cba963c553151a133d78c009cbe7453308b3f9f409118b572e4b68ba65` with 840 active LoRA matrices).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from PIL import Image

MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
MODEL_REV = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
EXPECTED_LORA_SHA256 = "1e9c29cba963c553151a133d78c009cbe7453308b3f9f409118b572e4b68ba65"
ADAPTER_NAME = "v41r137_831_locked"
MAX_CONTROL_BYTES = 10 * 1024 * 1024
MAX_CAPTION_CHARS = 1200

_PIPE = None
_COLD_LOAD_SECONDS: float = 0.0
_RESOLVED_REV: str = MODEL_REV


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _decrypt_lora_to_ram(enc_path: Path, out_dir: Path | None = None) -> Path:
    if not os.environ.get("QWEN_LORA_DECRYPT_KEY", "").strip():
        raise RuntimeError("Encrypted LoRA found but QWEN_LORA_DECRYPT_KEY is not set in environment")
    shm = out_dir or (Path("/dev/shm") if Path("/dev/shm").is_dir() else Path("/tmp"))
    target = shm / "step-831.safetensors"
    if target.is_file() and _sha256_file(target) == EXPECTED_LORA_SHA256:
        return target
    tmp = shm / f"step-831.{os.getpid()}.safetensors.tmp"
    proc = subprocess.run(
        [
            "openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "100000",
            "-pass", "env:QWEN_LORA_DECRYPT_KEY",
            "-in", str(enc_path),
            "-out", str(tmp),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Failed decrypting step-831.safetensors.enc (check QWEN_LORA_DECRYPT_KEY)")
    actual = _sha256_file(tmp)
    if actual != EXPECTED_LORA_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Decrypted LoRA SHA-256 mismatch: expected {EXPECTED_LORA_SHA256}, got {actual}")
    os.chmod(tmp, 0o600)
    os.replace(tmp, target)
    return target


def resolve_lora_path() -> Path:
    plain_candidates = [
        os.environ.get("QWEN_LORA_WEIGHT_PATH", "").strip(),
        "/dev/shm/step-831.safetensors",
        "/app/weights/step-831.safetensors",
        str(Path(__file__).resolve().parent / "weights/step-831.safetensors"),
    ]
    for raw in plain_candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.is_file():
            actual = _sha256_file(p)
            if actual != EXPECTED_LORA_SHA256:
                raise RuntimeError(f"LoRA step-831 SHA-256 mismatch: expected {EXPECTED_LORA_SHA256}, got {actual}")
            return p

    enc_candidates = [
        os.environ.get("QWEN_LORA_ENCRYPTED_PATH", "").strip(),
        "/app/weights/step-831.safetensors.enc",
        str(Path(__file__).resolve().parent / "weights/step-831.safetensors.enc"),
    ]
    for raw in enc_candidates:
        if not raw:
            continue
        ep = Path(raw)
        if ep.is_file():
            return _decrypt_lora_to_ram(ep)

    raise FileNotFoundError("Missing verified step-831.safetensors (or .enc) LoRA weight file")


def _valid_qwen_snapshot(directory: Path) -> bool:
    idx = directory / "model_index.json"
    if not idx.is_file():
        return False
    try:
        meta = json.loads(idx.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return meta.get("_class_name") == "QwenImageEditPlusPipeline"


def resolve_base_snapshot() -> tuple[Path, str]:
    explicit = os.environ.get("QWEN_BASE_SNAPSHOT_DIR", "").strip()
    if explicit:
        p = Path(explicit).resolve()
        if _valid_qwen_snapshot(p):
            return p, p.name

    cache_roots = [
        Path("/runpod-volume/huggingface-cache/hub"),
        Path("/runpod-volume/huggingface/hub"),
        Path("/cache/huggingface/hub"),
        Path(os.environ.get("HF_HUB_CACHE", "/nonexistent")),
        Path(os.environ.get("HF_HOME", "/workspace/hf")) / "hub",
        Path.home() / ".cache/huggingface/hub",
    ]
    repo_folder = "models--Qwen--Qwen-Image-Edit-2511"
    for root in cache_roots:
        if not root.is_dir():
            continue
        pinned = root / repo_folder / "snapshots" / MODEL_REV
        if _valid_qwen_snapshot(pinned):
            return pinned.resolve(), MODEL_REV
        snaps_dir = root / repo_folder / "snapshots"
        if snaps_dir.is_dir():
            for child in sorted(snaps_dir.iterdir()):
                if child.is_dir() and _valid_qwen_snapshot(child):
                    return child.resolve(), child.name

    if os.environ.get("ALLOW_HF_DOWNLOAD_FALLBACK", "1").strip() == "1":
        from huggingface_hub import snapshot_download

        cache_dir = Path("/tmp/hf_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        print("[worker] Cached snapshot not mounted on this host; downloading pinned revision to /tmp/hf_cache ...", flush=True)
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                downloaded = Path(
                    snapshot_download(
                        MODEL_ID,
                        revision=MODEL_REV,
                        cache_dir=str(cache_dir),
                        ignore_patterns=[".gitattributes", "README.md"],
                        max_workers=8,
                    )
                ).resolve()
                if _valid_qwen_snapshot(downloaded):
                    return downloaded, downloaded.name
            except Exception as exc:
                last_exc = exc
                time.sleep(10 * (attempt + 1))
        if last_exc is not None:
            raise last_exc

    raise FileNotFoundError(
        "Cached Qwen/Qwen-Image-Edit-2511 snapshot not found under /runpod-volume/huggingface-cache or HF_HOME."
    )


def get_pipeline():
    global _PIPE, _COLD_LOAD_SECONDS, _RESOLVED_REV
    if _PIPE is not None:
        return _PIPE, 0.0, _RESOLVED_REV

    import torch
    from diffusers import QwenImageEditPlusPipeline

    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA GPU with bfloat16 support is required")

    t0 = time.monotonic()
    lora_path = resolve_lora_path()
    snapshot_dir, rev = resolve_base_snapshot()

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        str(snapshot_dir),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.load_lora_weights(
        str(lora_path.parent),
        weight_name=lora_path.name,
        adapter_name=ADAPTER_NAME,
        local_files_only=True,
    )
    pipe.set_adapters([ADAPTER_NAME], adapter_weights=[1.0])
    mats = [p for name, p in pipe.transformer.named_parameters() if f".lora_B.{ADAPTER_NAME}." in name]
    if pipe.get_active_adapters() != [ADAPTER_NAME] or len(mats) != 840:
        raise RuntimeError(f"Expected 840 active LoRA matrices, got {len(mats)}")
    if not any(bool(p.detach().ne(0).any().item()) for p in mats):
        raise RuntimeError("Loaded LoRA matrices are all zero")
    del mats

    _COLD_LOAD_SECONDS = round(time.monotonic() - t0, 2)
    _RESOLVED_REV = rev
    _PIPE = pipe
    return _PIPE, _COLD_LOAD_SECONDS, _RESOLVED_REV


def _parse_and_validate_input(payload: dict[str, Any]) -> tuple[Image.Image, str, str, int, int, float]:
    if not isinstance(payload, dict):
        raise ValueError("input payload must be a JSON object")

    b64 = payload.get("control_png_b64")
    if not isinstance(b64, str) or not b64.strip():
        raise ValueError("control_png_b64 is required")
    try:
        raw_bytes = base64.b64decode(b64, validate=True)
    except Exception as exc:
        raise ValueError("control_png_b64 is not valid base64") from exc
    if not (64 <= len(raw_bytes) <= MAX_CONTROL_BYTES):
        raise ValueError("control_png_b64 size out of allowed bounds")

    ctrl_sha = _sha256_bytes(raw_bytes)
    expected_ctrl_sha = payload.get("control_sha256")
    if expected_ctrl_sha is not None and str(expected_ctrl_sha).strip().lower() != ctrl_sha:
        raise ValueError("control_sha256 mismatch")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.size != (1024, 1024):
                raise ValueError(f"control image must be 1024x1024, got {im.size}")
            ctrl_rgb = im.convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("control_png_b64 is not a valid 1024x1024 image") from exc

    caption = str(payload.get("caption") or "").strip()
    if not (16 <= len(caption) <= MAX_CAPTION_CHARS):
        raise ValueError("caption length must be between 16 and 1200 characters")

    seed = payload.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= 2**31 - 1):
        raise ValueError("seed must be an integer in [0, 2^31 - 1]")

    steps = payload.get("steps", 25)
    if isinstance(steps, bool) or not isinstance(steps, int) or not (8 <= steps <= 40):
        raise ValueError("steps must be an integer in [8, 40]")

    cfg = payload.get("true_cfg_scale", 3.0)
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not (1.0 <= float(cfg) <= 8.0):
        raise ValueError("true_cfg_scale must be a number in [1.0, 8.0]")

    return ctrl_rgb, ctrl_sha, caption, int(seed), int(steps), float(cfg)


def handler(event: dict[str, Any]) -> dict[str, Any]:
    """RunPod Serverless entry point. Never logs raw base64 payloads or credentials."""
    try:
        ctrl_rgb, ctrl_sha, caption, seed, steps, cfg = _parse_and_validate_input((event or {}).get("input") or {})
    except ValueError as exc:
        return {"status": "failed", "error_code": "invalid_input", "error": str(exc)}

    import torch

    pipe, cold_sec, rev = get_pipeline()
    t_infer = time.monotonic()
    with torch.inference_mode():
        output = pipe(
            image=[ctrl_rgb],
            prompt=caption,
            negative_prompt=" ",
            width=1024,
            height=1024,
            num_inference_steps=steps,
            true_cfg_scale=cfg,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
    infer_sec = round(time.monotonic() - t_infer, 2)

    if output.mode != "RGB" or output.size != (1024, 1024):
        raise RuntimeError(f"Unexpected model output shape/mode: {output.size} {output.mode}")

    buf = io.BytesIO()
    output.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    out_sha = _sha256_bytes(png_bytes)

    return {
        "status": "succeeded",
        "raw_png_b64": base64.b64encode(png_bytes).decode("ascii"),
        "raw_sha256": out_sha,
        "control_sha256": ctrl_sha,
        "lora_sha256": EXPECTED_LORA_SHA256,
        "revision": rev,
        "seed": seed,
        "steps": steps,
        "true_cfg_scale": cfg,
        "cold_load_seconds": cold_sec,
        "elapsed_seconds": infer_sec,
    }


if __name__ == "__main__":  # pragma: no cover
    import runpod

    runpod.serverless.start({"handler": handler})
