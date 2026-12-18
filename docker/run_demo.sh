#!/bin/bash
# Headless demo: train VarNet briefly with the upstream train_kth.py (unless a
# checkpoint already exists under /work/checkpoint), then evaluate it on a
# subset of the KTH test clips against the copy-last-frame baseline.
# Env: DEMO_ITERS (default 510; upstream saves every 500 iterations), DEMO_CLIPS (default 100), DEMO_T (default 20).
set -euo pipefail
iters=${DEMO_ITERS:-510}
clips=${DEMO_CLIPS:-100}
T=${DEMO_T:-20}
data=/opt/varnet/data/KTH
if [ ! -f "$data/train.txt" ] || [ ! -f "$data/test_data_list.txt" ]; then
  echo "[demo] KTH data not mounted at $data (see docker/fetch_kth.sh)"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
mkdir -p /work/checkpoint /work/temp /work/logs
prefix="KTH_NETWORK_image_size=128_K=10_T=10_batch_size=8_alpha=1.0_beta=0.002_lr=0.0001"
ckpt=/work/checkpoint/$prefix
cd /opt/varnet/models
if [ ! -f "$ckpt/checkpoint" ]; then
  echo "[demo] training $iters iterations with the upstream train_kth.py"
  python train_kth.py --gpu 0 --num_iter "$iters" | grep -E "Iters: \[ *[0-9]*00\]|Number of parameters|Load" || true
fi
if [ ! -f "$ckpt/checkpoint" ]; then
  echo "[demo] no checkpoint written"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
python /opt/varnet/docker/eval_kth.py --checkpoint_dir "$ckpt" --T "$T" \
  --max_clips "$clips" --clip_stride 7 | tee /work/demo_eval.txt
if grep -q "\[eval\] RESULT: PASS" /work/demo_eval.txt; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] RESULT: FAIL"
  exit 1
fi
