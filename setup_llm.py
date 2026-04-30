#!/usr/bin/env python3
"""
Download a Llama GGUF from HuggingFace and register it as an Ollama model.

Usage:
    python setup_llm.py                        # Download default model (Llama-3.2-3B Q4_K_M)
    python setup_llm.py --repo bartowski/Llama-3.2-3B-Instruct-GGUF \\
                        --file Llama-3.2-3B-Instruct-Q4_K_M.gguf \\
                        --name llama3.2
    python setup_llm.py --list                 # List recommended GGUF options
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import truststore
truststore.inject_into_ssl()  # use macOS/Windows native trust store — handles Zscaler CA

from huggingface_hub import hf_hub_download

# ── Recommended GGUF models ────────────────────────────────────────────────────
MODELS = {
    "llama3.2-3b-q4":  {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "name": "llama3.2",
        "ram":  "~3 GB",
        "desc": "Llama 3.2 3B — fast, low RAM (recommended for most machines)",
    },
    "llama3.2-3b-q8":  {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "file": "Llama-3.2-3B-Instruct-Q8_0.gguf",
        "name": "llama3.2",
        "ram":  "~4.5 GB",
        "desc": "Llama 3.2 3B — higher quality, more RAM",
    },
    "llama3.2-1b-q4":  {
        "repo": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "name": "llama3.2-1b",
        "ram":  "~1 GB",
        "desc": "Llama 3.2 1B — very fast, minimal RAM (weaker reasoning)",
    },
    "llama3.1-8b-q4":  {
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "name": "llama3.1",
        "ram":  "~6 GB",
        "desc": "Llama 3.1 8B — best quality, needs 8+ GB RAM",
    },
    "mistral-7b-q4":   {
        "repo": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "file": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "name": "mistral",
        "ram":  "~5.5 GB",
        "desc": "Mistral 7B — great quality, 8 GB RAM",
    },
}

DEFAULT_MODEL_KEY = "llama3.2-3b-q4"
GGUF_DIR = Path.home() / ".ollama" / "gguf_cache"

MODELFILE_TEMPLATE = """\
FROM {gguf_path}

# Chat template for Llama 3 Instruct
TEMPLATE \"\"\"{{{{ if .System }}}}<|start_header_id|>system<|end_header_id|>

{{{{ .System }}}}<|eot_id|>{{{{ end }}}}{{{{ range .Messages }}}}{{{{ if eq .Role "user" }}}}<|start_header_id|>user<|end_header_id|>

{{{{ .Content }}}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{{{ else if eq .Role "assistant" }}}}{{{{ .Content }}}}<|eot_id|>{{{{ end }}}}{{{{ end }}}}\"\"\"

PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|start_header_id|>"
PARAMETER stop "<|end_header_id|>"
PARAMETER temperature 0.3
PARAMETER num_ctx 4096
"""


# ── Helpers ────────────────────────────────────────────────────────────────────
def list_models() -> None:
    print("\nRecommended GGUF models:\n")
    for key, m in MODELS.items():
        print(f"  {key:<22}  {m['ram']:<10}  {m['desc']}")
        print(f"  {'':22}  HuggingFace: {m['repo']}  →  {m['file']}\n")


def download_gguf(repo: str, filename: str) -> Path:
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    dest = GGUF_DIR / filename
    if dest.exists():
        print(f"✓  GGUF already cached at {dest}")
        return dest

    print(f"Downloading '{filename}' from '{repo}'...")
    print("(HuggingFace Hub — system keychain certs used for Zscaler SSL)\n")
    local = hf_hub_download(
        repo_id=repo,
        filename=filename,
        local_dir=str(GGUF_DIR),
    )
    dest = Path(local)
    print(f"\n✓  Saved to {dest}")
    return dest


def write_modelfile(gguf_path: Path, model_key: str) -> Path:
    """Write Ollama Modelfile next to the GGUF."""
    modelfile_path = GGUF_DIR / f"Modelfile.{model_key}"
    content = MODELFILE_TEMPLATE.format(gguf_path=gguf_path.resolve())
    modelfile_path.write_text(content)
    print(f"✓  Modelfile written to {modelfile_path}")
    return modelfile_path


def register_with_ollama(modelfile_path: Path, model_name: str) -> None:
    """Run `ollama create` to register the model."""
    print(f"\nRegistering '{model_name}' with Ollama...")
    print("Make sure Ollama is running:  ollama serve\n")
    result = subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile_path)],
        capture_output=False,
    )
    if result.returncode != 0:
        print(
            "\n⚠️  ollama create failed.\n"
            "Try manually:\n"
            f"  ollama create {model_name} -f {modelfile_path}\n"
        )
        sys.exit(result.returncode)
    print(f"\n✅  Model '{model_name}' is ready in Ollama.")
    print(f"Test it:  ollama run {model_name} 'What is photosynthesis?'\n")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download a GGUF from HuggingFace and register it with Ollama"
    )
    parser.add_argument(
        "--repo",
        help="HuggingFace repo ID (e.g. bartowski/Llama-3.2-3B-Instruct-GGUF)",
    )
    parser.add_argument(
        "--file",
        help="GGUF filename inside the repo (e.g. Llama-3.2-3B-Instruct-Q4_K_M.gguf)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Name to register in Ollama (default: llama3.2)",
    )
    parser.add_argument(
        "--key",
        default=DEFAULT_MODEL_KEY,
        choices=list(MODELS.keys()),
        help=f"Preset model to use (default: {DEFAULT_MODEL_KEY})",
    )
    parser.add_argument("--list", action="store_true", help="List recommended models")
    args = parser.parse_args()

    if args.list:
        list_models()
        sys.exit(0)

    # Resolve repo/file/name from preset or explicit args
    if args.repo and args.file:
        repo = args.repo
        filename = args.file
        model_name = args.name or "llama3.2"
        model_key = "custom"
    else:
        preset = MODELS[args.key]
        repo = preset["repo"]
        filename = preset["file"]
        model_name = args.name or preset["name"]
        model_key = args.key
        print(f"Using preset: {args.key}  —  {preset['desc']}")

    print(f"\n{'─' * 60}")
    gguf_path = download_gguf(repo, filename)
    modelfile_path = write_modelfile(gguf_path, model_key)
    register_with_ollama(modelfile_path, model_name)
    print(f"{'─' * 60}")
    print("\nNext steps:")
    print(f"  python ingest.py          # build the knowledge base")
    print(f"  streamlit run app.py      # start the chatbot")
    print(f"\nThe chatbot is pre-configured to use model: '{model_name}'\n")
