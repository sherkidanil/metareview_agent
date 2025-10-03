#!/usr/bin/env bash
# batch_pdf2md.sh — batch run for pdf2md_annotate_figures.py
# Usage (defaults are fine):
#   bash batch_pdf2md.sh
# Customize via env vars:
#   IN_DIR=eval/pdfs OUT_ROOT=eval/md_granite VLM=granite bash batch_pdf2md.sh
#   FORCE=1 bash batch_pdf2md.sh                 # перезаписать существующие .md
#   VLM=repo REPO_ID="HuggingFaceTB/SmolVLM-Instruct" bash batch_pdf2md.sh
#   EMBED_IMAGES=false ADD_PAGE_IMAGES=false SCALE=2.5 bash batch_pdf2md.sh
# Доп. шаг (после конвертации) — запустить экстрактор:
#   RUN_EXTRACTOR=1 bash batch_pdf2md.sh

set -Eeuo pipefail

# --- Config (override via env) ---
IN_DIR="${IN_DIR:-eval/pdfs}"
OUT_ROOT="${OUT_ROOT:-eval/md_granite}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLM="${VLM:-granite}"                # smolvlm | granite | repo
REPO_ID="${REPO_ID:-}"               # нужен, если VLM=repo
SCALE="${SCALE:-2.5}"
EMBED_IMAGES="${EMBED_IMAGES:-false}"         # true | false
ADD_PAGE_IMAGES="${ADD_PAGE_IMAGES:-false}"   # true | false
FORCE="${FORCE:-0}"                           # 1 = перегенерировать, даже если .md уже есть
RUN_EXTRACTOR="${RUN_EXTRACTOR:-0}"           # 1 = запустить extract.py после конвертации

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="$SCRIPT_DIR/pdf2md_annotate_figures.py"

# --- Checks ---
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON_BIN not found" >&2
  exit 1
fi
if [ ! -f "$PY_SCRIPT" ]; then
  echo "ERROR: Cannot find pdf2md_annotate_figures.py at $PY_SCRIPT" >&2
  exit 1
fi
mkdir -p "$OUT_ROOT"

echo "Input PDFs : $IN_DIR"
echo "Output root: $OUT_ROOT"
echo "VLM        : $VLM ${REPO_ID:+(repo-id=$REPO_ID)}"
echo "Scale      : $SCALE"
echo "Embed imgs : $EMBED_IMAGES"
echo "Page imgs  : $ADD_PAGE_IMAGES"
echo "Force      : $FORCE"
echo

# --- Main loop (robust to spaces/newlines) ---
have_any=0
ok=0
fail=0

while IFS= read -r -d '' pdf; do
  have_any=1
  stem="$(basename "${pdf%.*}")"
  out_dir="$OUT_ROOT/$stem"
  md_path="$out_dir/$stem.md"
  mkdir -p "$out_dir"

  if [ -f "$md_path" ] && [ "$FORCE" != "1" ]; then
    echo "SKIP (exists): $md_path"
    continue
  fi

  echo ">>> Converting: $pdf"
  set +e
  "$PYTHON_BIN" "$PY_SCRIPT" "$pdf" \
    --out-dir "$out_dir" \
    --out-name "$stem.md" \
    --vlm "$VLM" \
    ${REPO_ID:+--repo-id "$REPO_ID"} \
    --scale "$SCALE" \
    --embed-images "$EMBED_IMAGES" \
    --add-page-images "$ADD_PAGE_IMAGES" \
    >"$out_dir/run.log" 2>&1
  status=$?
  set -e

  if [ $status -ne 0 ]; then
    echo "FAIL: $pdf (see $out_dir/run.log)"
    fail=$((fail+1))
  else
    echo "OK  : $md_path"
    ok=$((ok+1))
  fi
done < <(find "$IN_DIR" -type f -name '*.pdf' -print0)

if [ "$have_any" -eq 0 ]; then
  echo "No PDFs found under $IN_DIR"
fi

echo
echo "Summary: OK=$ok, FAIL=$fail. Output: $OUT_ROOT/<paper>/<paper>.md"

# --- Optional: run extractor right away ---
if [ "$RUN_EXTRACTOR" = "1" ]; then
  if [ -f "$SCRIPT_DIR/extract.py" ]; then
    echo
    echo "Running extractor on $OUT_ROOT ..."
    ARTICLES_DIR="$OUT_ROOT" "$PYTHON_BIN" "$SCRIPT_DIR/extract.py"
  else
    echo "NOTE: extract.py not found next to this script; skipping extractor."
  fi
else
  echo
  echo "Next step:"
  echo "  ARTICLES_DIR=\"$OUT_ROOT\" OUT_CSV_MIN=\"chemistry_meta_nmc811_min.csv\" $PYTHON_BIN extract.py"
fi
