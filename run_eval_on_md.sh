#!/usr/bin/env bash
# run_eval_on_md.sh
# Создаёт плоское зеркало Markdown и запускает eval/run_eval.py на нём.
# По умолчанию ждёт вложенные MD тут: eval/md_granite/<stem>/<stem>.md
# Можно переопределить:
#   MD_NESTED=eval/md_smol      # где лежат "вложенные" MD
#   MD_FLAT=eval/md_flat        # куда класть плоские ссылки (.md)
#   EVAL_DATASET=eval/eval_dataset.yml
#   EVAL_PDFS=eval/pdfs
#   ANSWERS_OUT=eval/eval_answers.yml
#   RAW_CSV_OUT=eval/eval_raw.csv
#   CLEAN=1  # предварительно очистить MD_FLAT

set -Eeuo pipefail

# --- Параметры (переопределяй через env) ---
MD_NESTED="${MD_NESTED:-eval/md_granite}"
MD_FLAT="${MD_FLAT:-eval/md_flat}"
EVAL_DATASET="${EVAL_DATASET:-eval/eval_dataset.yml}"
EVAL_PDFS="${EVAL_PDFS:-eval/pdfs}"
ANSWERS_OUT="${ANSWERS_OUT:-eval/eval_answers.yml}"
RAW_CSV_OUT="${RAW_CSV_OUT:-eval/eval_raw.csv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CLEAN="${CLEAN:-0}"

# --- Проверки ---
[ -f "$EVAL_DATASET" ] || { echo "ERROR: dataset not found: $EVAL_DATASET" >&2; exit 1; }
[ -d "$EVAL_PDFS" ]    || { echo "ERROR: pdf dir not found: $EVAL_PDFS" >&2; exit 1; }
[ -d "$MD_NESTED" ]    || { echo "ERROR: nested MD dir not found: $MD_NESTED" >&2; exit 1; }
[ -f "eval/run_eval.py" ] || { echo "ERROR: eval/run_eval.py not found" >&2; exit 1; }
[ -f "extract.py" ] || [ -f "eval/extract.py" ] || true  # просто предупредим ниже

# --- Подготовка плоской папки ---
if [ "$CLEAN" = "1" ] && [ -d "$MD_FLAT" ]; then
  rm -rf "$MD_FLAT"
fi
mkdir -p "$MD_FLAT"

echo "Linking Markdown from nested structure:"
echo "  MD_NESTED: $MD_NESTED"
echo "  MD_FLAT  : $MD_FLAT"
echo

linked=0
missing=0

# Пробегаем по всем PDF, чтобы имена точно совпали (stem = имя без .pdf)
while IFS= read -r -d '' pdf; do
  stem="$(basename "${pdf%.*}")"

  # Ищем два варианта: <nested>/<stem>/<stem>.md или <nested>/<stem>.md
  src1="$MD_NESTED/$stem/$stem.md"
  src2="$MD_NESTED/$stem.md"

  if   [ -f "$src1" ]; then src="$src1"
  elif [ -f "$src2" ]; then src="$src2"
  else
    echo "WARN: MD not found for: $stem"
    missing=$((missing+1))
    continue
  fi

  # Создаём символическую ссылку вида md_flat/<stem>.md -> src
  ln -sfn "$(realpath --relative-to="$MD_FLAT" "$src")" "$MD_FLAT/$stem.md"
  echo "OK   $stem.md"
  linked=$((linked+1))
done < <(find "$EVAL_PDFS" -type f -name '*.pdf' -print0)

echo
echo "Linked: $linked, Missing MD: $missing"
echo

# --- Запуск run_eval.py с плоской папкой ---
echo "Running eval/run_eval.py ..."
EVAL_DATASET="$EVAL_DATASET" \
EVAL_PDFS="$EVAL_PDFS" \
MD_OUT="$MD_FLAT" \
ANSWERS_OUT="$ANSWERS_OUT" \
RAW_CSV_OUT="$RAW_CSV_OUT" \
"$PYTHON_BIN" eval/run_eval.py

echo
echo "Done."
echo "Answers YAML: $ANSWERS_OUT"
echo "Raw CSV     : $RAW_CSV_OUT"

