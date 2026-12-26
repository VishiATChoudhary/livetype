#!/bin/sh
# One command: installs dependencies, fetches weights on first run, starts the demo.
set -e
cd "$(dirname "$0")"
get() { # repo, folder, files...
  repo=$1; dir=models/$2; shift 2; mkdir -p "$dir"
  for f in "$@"; do
    [ -f "$dir/$f" ] || { echo "downloading $repo/$f"; curl -fL --progress-bar -o "$dir/$f.part" "https://huggingface.co/$repo/resolve/main/$f" && mv "$dir/$f.part" "$dir/$f"; }
  done
}
get dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 mdlm config.json tokenizer.json model.safetensors
get Qwen/Qwen3-0.6B ar config.json tokenizer.json model.safetensors
exec uv run --python 3.11 server.py
