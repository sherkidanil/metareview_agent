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
