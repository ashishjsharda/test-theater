#!/usr/bin/env bash
# Downloads the EvalPlus releases used as function + reference-input sources.
set -euo pipefail
mkdir -p "$(dirname "$0")/../raw" && cd "$(dirname "$0")/../raw"
curl -sSL -o HumanEvalPlus.jsonl.gz https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz
curl -sSL -o MbppPlus.jsonl.gz https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz
echo "raw data ready"
