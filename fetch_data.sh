#!/bin/bash
# Fetch graph data (icybawss/wikipedia-graph-data, CC BY-SA) + models
set -e
B=https://huggingface.co/datasets/icybawss/wikipedia-graph-data/resolve/main
for f in adjacency_csr.bin.gz adjacency_csr_rev.bin.gz titles.bin metadata.csv; do
  [ -f "$f" ] || curl -L -o "$f" "$B/$f"
done
[ -f Qwen3-4B-Q4_K_M.gguf ] || curl -L -o Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
[ -f nomic-embed.Q4_K_M.gguf ] || curl -L -o nomic-embed.Q4_K_M.gguf https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf
echo done
