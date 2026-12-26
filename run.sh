#!/bin/sh
# One command: installs dependencies, fetches weights on first run, starts the demo.
set -e
cd "$(dirname "$0")"
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "livetype needs an Apple silicon Mac."; exit 1; }
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
get() { # repo, revision, folder, files...
  repo=$1; rev=$2; dir=models/$3; shift 3; mkdir -p "$dir"
  for f in "$@"; do
    [ -f "$dir/$f" ] || { echo "downloading $repo/$f"; curl -fL --progress-bar -o "$dir/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f" && mv "$dir/$f.part" "$dir/$f"; }
  done
}
get dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 c8d24a3f4adaeef46881b450e1bf7d1005203bd7 mdlm config.json tokenizer.json model.safetensors
get Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca ar config.json tokenizer.json model.safetensors
exec uv run --python 3.11 server.py
