#!/bin/bash
set -eu
fetch(){
 mkdir -p models/$1
 for name in config.json tokenizer.json tokenizer_config.json model.safetensors; do
   target=models/$1/$name
   [ -s "$target" ] || (curl --retry 2 -fsSL "https://huggingface.co/$2/resolve/$3/$name" -o "$target.tmp" && mv "$target.tmp" "$target")
 done
}
fetch bert cointegrated/rubert-tiny2 e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae
[ "${1:-all}" = bert ] && exit 0
fetch qwen Qwen/Qwen2.5-0.5B-Instruct 7ae557604adf67be50417f59c2c2f167def9a775
