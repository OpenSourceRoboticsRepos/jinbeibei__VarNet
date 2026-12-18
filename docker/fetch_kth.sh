#!/bin/bash
# Download the KTH action dataset from its official site (~1.15 GB of zips,
# ~1.6 GB unpacked) plus the train/test clip lists published with MCnet
# (rubenvillegas/iclr2017mcnet), which VarNet's data loader expects.
# Usage: docker/fetch_kth.sh <target dir>
set -euo pipefail
dest=${1:?usage: fetch_kth.sh <target dir>}
mkdir -p "$dest"
cd "$dest"
lists=https://raw.githubusercontent.com/rubenvillegas/iclr2017mcnet/master/data/KTH
curl -sSfL -o test_data_list.txt "$lists/test_data_list.txt"
curl -sSfL -o train.txt "$lists/train_data_list_trimmed.txt"
for a in walking jogging running boxing handwaving handclapping; do
  if [ ! -f "$a.done" ]; then
    curl -sSfL -o "$a.zip" "https://www.csc.kth.se/cvap/actions/$a.zip"
    unzip -q -o "$a.zip" && rm "$a.zip" && touch "$a.done"
  fi
done
echo "KTH videos: $(ls ./*_uncomp.avi | wc -l)"
