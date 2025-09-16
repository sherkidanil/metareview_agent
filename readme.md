# Meta Review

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
