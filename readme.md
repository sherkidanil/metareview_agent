# Meta Review Agent

## Idea

![](basic_idea.jpeg)

## ToDo

- [x] Download and convert the dataset to markdown files
- [x] Parse the dataset with LLM and fetch several parameters
- [ ] Build small evaluation of the current pipeline
- [ ] Verify, that current pipeline works approximately the same as it was for the manual histograms
- [ ] Run the same pipeline for another molecules
- [ ] Build a small matrix completion problem for the collected dataset 

## Downloading and parsing the NMC811 dataset

The dataset has already been downloaded to `/mnt/local/data/bratishka/raw_papers`.

To (re)download from a public link, use `download.py`:

```bash
python download.py --public-url "https://disk.360.yandex.ru/d/xRneyPLHDwiOMQ" --download-dir /mnt/local/data/bratishka/raw_papers
```

To parse the downloaded files into Markdown, use `parse.py`:

```bash
python parse.py --input-dir /mnt/local/data/bratishka/raw_papers --output-dir ./output
```

Link to the NMC811 dataset: [https://disk.360.yandex.ru/d/xRneyPLHDwiOMQ](https://disk.360.yandex.ru/d/xRneyPLHDwiOMQ)

Link to another molecules: [https://disk.yandex.ru/d/loAFIha_MmgUHw](https://disk.yandex.ru/d/loAFIha_MmgUHw)

## Parse dataset with LLM

Run `extract.py` to parse the dataset with LLM and fetch several parameters.


## Uploading dataset

```bash

PUBLIC="https://disk.360.yandex.ru/d/xRneyPLHDwiOMQ"
API="https://cloud-api.yandex.net/v1/disk/public/resources/download"

HREF=$(curl -sG --data-urlencode public_key="$PUBLIC" "$API" \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["href"])')

curl -L "$HREF" -o yandex_folder.zip
unzip -d ./yandex_folder yandex_folder.zip

```

## Images

![Test1](imgs/test1.png)

![Test2](imgs/test2.png)

## Evaluation

- Prepare a small eval subset and run the pipeline to compute metrics.

1) prepare_eval.py — build eval dataset and download PDFs

```bash
python prepare_eval.py \
  --size 20 \
  --pdf-dir ./eval/pdfs \
  --output-yaml ./eval/eval_dataset.yml \
  --input-csv ./tables/human_table_formatted.csv
```

- Does: samples rows from CSV (unique DOIs), downloads PDFs via PyPaperBot, writes `eval/eval_dataset.yml` with tasks: `doi`, `voltage`, `voltage_min`, `voltage_max`, `capacity`, `coulombic_efficiency`.

2) eval_dataset.yml — fields

- `doi`: canonical DOI
- `file`: relative path to the article PDF under `eval/pdfs`
- `tasks`: list of task objects:
  - `type`: one of `doi`, `voltage`, `voltage_min`, `voltage_max`, `capacity`, `coulombic_efficiency`
  - `question`: human-readable prompt
  - `correct_answer`: ground-truth value

3) run_eval.py — convert PDFs, extract answers, write eval_answers.yml

```bash
python eval/run_eval.py
```

- Env (optional): `EVAL_DATASET` (default `eval/eval_dataset.yml`), `EVAL_PDFS` (`eval/pdfs`), `MD_OUT` (`eval/md`), `ANSWERS_OUT` (`eval/eval_answers.yml`), `RAW_CSV_OUT` (`eval/eval_raw.csv`).
- Does: converts PDFs→Markdown if missing, runs `extract.py` to get predicted values, writes `eval/eval_answers.yml` with `answer` added per task.

4) evaluate.py — compute accuracies and examples

```bash
python eval/evaluate.py eval/eval_answers.yml --examples 5
```

- Metrics: `doi` exact after normalization; `voltage`/`voltage_min`/`voltage_max` within 0.05 V; `capacity` within 1.0 mAh/g.
- Output: per-type accuracy, up to K examples of correct/incorrect answers, and overall accuracy.