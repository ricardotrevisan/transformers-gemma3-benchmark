#!/usr/bin/env python3
"""Minimal example of running Gemma 3 locally with Hugging Face Transformers."""

from __future__ import annotations

import argparse
import os

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer


def _resolve_device(requested: str | None) -> str:
    """Return preferred device: CUDA, then MPS, otherwise CPU unless overridden."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    # Apple Silicon / Metal Performance Shaders
    mps_available = getattr(torch.backends, "mps", None)
    if mps_available and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


def load_model(
    model_id: str,
    device: str | None,
    dtype: str,
    token: str | None,
) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    Download (if needed) and load the tokenizer and model for the requested Gemma 3 checkpoint.

    The `dtype` argument is forwarded to Transformers so you can choose `auto`,
    `float32`, `bfloat16`, or `float16`. The default (`bfloat16`) matches what
    Gemma 3 was trained with while still working on recent consumer GPUs.
    """

    if dtype == "auto":
        resolved_dtype = "auto"
    elif dtype == "float32":
        resolved_dtype = torch.float32
    elif dtype == "bfloat16":
        resolved_dtype = torch.bfloat16
    elif dtype == "float16":
        resolved_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    try:
        local_model_path = snapshot_download(
            repo_id=model_id,
            token=token,
            local_files_only=False,
            local_dir_use_symlinks=False,
        )
    except GatedRepoError as exc:
        raise SystemExit(
            "Gemma 3 is gated on Hugging Face. Accept the license and authenticate via "
            "`huggingface-cli login`, set `HUGGINGFACEHUB_API_TOKEN` in `.env`, or pass `--hf-token`."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise SystemExit(
            f"Could not find repository '{model_id}'. Double-check the model id."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    resolved_device = _resolve_device(device)
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        dtype=resolved_dtype,
        device_map=resolved_device,
    )
    return tokenizer, model


def run_inference(tokenizer: AutoTokenizer, model: AutoModelForCausalLM, prompt: str, max_new_tokens: int) -> str:
    """Generate text from the prompt with sampling tuned for a conversational assistant."""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.05,
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def ensure_local_weights(model_id: str, target_dir: Path, token: str | None) -> Path:
    """
    Ensure the Gemma 3 weights exist at `target_dir`, downloading them if needed.

    Transformers can stream from the cache automatically, but for repeatable setups
    or air-gapped machines it is useful to pin the snapshot locally.
    """

    target_dir = target_dir.expanduser().resolve()
    if target_dir.exists() and any(target_dir.iterdir()):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
            token=token,
        )
    except GatedRepoError as exc:
        raise SystemExit(
            "Gemma 3 is gated on Hugging Face. Accept the license and authenticate via "
            "`huggingface-cli login` or pass `--hf-token <token>`."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise SystemExit(
            f"Could not find repository '{model_id}'. Double-check the model id or path."
        ) from exc
    return target_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local Gemma 3 model with Transformers.")
    parser.add_argument(
        "--model-id",
        default="google/gemma-3-4b-it",
        help="Hugging Face model ID or local path to the Gemma 3 checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain in simple terms how transformers work.",
        help="Prompt to feed into the model.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("auto", "float32", "bfloat16", "float16"),
        help="Computation dtype to use for the model weights.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device preference (e.g. 'cuda', 'mps', 'cpu'). Defaults to prefer GPU (CUDA, then MPS) if available.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token to use for gated models if not already logged in.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    load_dotenv()  
    hf_token = args.hf_token or os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")

    tokenizer, model = load_model(args.model_id, args.device, args.dtype, hf_token)
    result = run_inference(tokenizer, model, args.prompt, args.max_new_tokens)
    print(result)


if __name__ == "__main__":
    torch.set_grad_enabled(False)  # inference-only
    main()
