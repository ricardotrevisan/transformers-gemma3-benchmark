# Gemma 3 Local Example

Run a Gemma 3 checkpoint locally via Hugging Face Transformers. The script downloads from the Hugging Face Hub by default, but you can also point it at weights you have already saved on disk.

## Prerequisites

- Python 3.10 or newer.
- Enough VRAM or system RAM to hold the Gemma 3 variant you choose (the 4B model fits on recent consumer GPUs when using `bfloat16`).
- Access to the Gemma 3 weights (accept the license at https://ai.google.dev/gemma before downloading).

## Setup

```bash
cd /home/trevisan/repositories/gemma3-local-example
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

Run the script directly to generate a response. Make sure you have accepted the Gemma 3 license on Hugging Face **and** you are authenticated via `huggingface-cli login` (or provide `--hf-token`).

You can store your Hugging Face token in `.env`:

```bash
echo 'HUGGINGFACEHUB_API_TOKEN=hf_xxx' >> .env
```

The script loads `.env` automatically; it also checks `HF_TOKEN`.

```bash
python main.py \
  --prompt "Outline a meal plan for a weeknight dinner." \
  --model-id google/gemma-3-4b-it
```

Additional useful flags:

- `--dtype`: `auto`, `float32`, `bfloat16`, or `float16` (default `bfloat16`).
- `--device`: override device placement (e.g. `cuda`, `mps`, `cpu`). Defaults to prefer GPU automatically (CUDA, then MPS).
- `--max-new-tokens`: control the length of the generation (default `256`).
- `--hf-token`: override the token from `.env`/environment if needed.

The first call downloads the model snapshot automatically; subsequent runs reuse the cached copy.

## Notes

- For CPU-only inference, set `--dtype float32 --device cpu`. Expect slower responses.
- If you see out-of-memory errors, lower `--max-new-tokens`, switch to a smaller Gemma 3 variant, or enable 4-bit loading with `bitsandbytes` (not covered here).
