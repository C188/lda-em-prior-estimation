#!/bin/bash
# Download MedMNIST+ v3.0 (224px) datasets from Zenodo record 10519652 (CC BY 4.0),
# verify MD5 checksums, and unpack .npz archives into raw/<dataset>/ for fast mmap loading.
set -euo pipefail

OUT="${MEDMNIST_DIR:-./data/medmnist}"
mkdir -p "$OUT"
cd "$OUT"

for f in breastmnist_224 retinamnist_224 pneumoniamnist_224 organcmnist_224 dermamnist_224 bloodmnist_224; do
  for t in 1 2 3; do
    echo "$(date +%T) start $f try $t"
    curl -fL --retry 3 -C - -o "$f.npz" "https://zenodo.org/records/10519652/files/$f.npz?download=1" && {
      echo "$(date +%T) DONE $f $(du -h "$f.npz" | cut -f1)"
      break
    }
    echo "$(date +%T) FAIL $f try $t"
    sleep 20
  done
done

curl -s https://zenodo.org/api/records/10519652 | python3 -c "
import json, sys, hashlib, os
d = json.load(sys.stdin)
for f in d['files']:
    k = f['key']
    if os.path.exists(k):
        h = hashlib.md5(open(k, 'rb').read()).hexdigest()
        print(k, 'md5 ok' if 'md5:' + h == f['checksum'] else 'MD5 MISMATCH ' + f['checksum'] + ' vs ' + h)
"

# Unpack .npz files so feature-extraction scripts can memory-map .npy arrays directly.
for f in breastmnist_224 retinamnist_224 pneumoniamnist_224 organcmnist_224 dermamnist_224 bloodmnist_224; do
  ds="${f%_224}"
  mkdir -p "raw/$ds"
  if [ ! -f "raw/$ds/test_images.npy" ]; then
    unzip -qo "$f.npz" -d "raw/$ds"
  fi
done

echo ALL_DL_FINISHED
