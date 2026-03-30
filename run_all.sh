#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$PACKAGE_ROOT/output"

mkdir -p "$OUTPUT_DIR"

cp "$PACKAGE_ROOT/artifacts/prediction.txt" "$OUTPUT_DIR/prediction.txt"
cp "$PACKAGE_ROOT/artifacts/model.json" "$OUTPUT_DIR/model.json"

if [[ -n "${PYTHON_CMD:-}" ]]; then
  eval "$PYTHON_CMD \"$PACKAGE_ROOT/make_result_zip.py\" --prediction \"$OUTPUT_DIR/prediction.txt\" --model \"$OUTPUT_DIR/model.json\" --output \"$OUTPUT_DIR/result.zip\""
else
  PY="${PYTHON_BIN:-python}"
  "$PY" "$PACKAGE_ROOT/make_result_zip.py" \
    --prediction "$OUTPUT_DIR/prediction.txt" \
    --model "$OUTPUT_DIR/model.json" \
    --output "$OUTPUT_DIR/result.zip"
fi

printf '[done] prediction=%s\n' "$OUTPUT_DIR/prediction.txt"
printf '[done] model=%s\n' "$OUTPUT_DIR/model.json"
printf '[done] result_zip=%s\n' "$OUTPUT_DIR/result.zip"
