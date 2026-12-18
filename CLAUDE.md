# CLAUDE.md

## What this is

Code for "VarNet: Exploring Variations for Unsupervised Video Prediction" (Jin et al., IROS 2018).
VarNet predicts the inter-frame variation map (difference between adjacent frames) instead of raw
pixels: a VGG-style encoder reads the K-1 difference maps of the observed frames, a convolutional
LSTM accumulates them, a deconvolutional decoder with skip connections outputs a tanh variation map
that is added to the last frame. Training is adversarial (MCnet-style discriminator on the full
input+future sequence) plus an L2 + gradient-difference image loss.

The released code is the VGG variant on KTH (no ResNet encoder, no re-weighting loss, no KITTI
loader, no test script, no pretrained weights).

## Layout

- `models/network.py`: `NETWORK` (generator `forward`, `encoder_vgg`, `decoder_vgg`, `discriminator`).
- `models/train_kth.py`: training loop (K=10, T=10, 128x128 gray, batch 8, Adam lr 1e-4,
  alpha=1, beta=0.002, 300k iterations by default; checkpoints every 500 iterations to
  `../checkpoint/<prefix>/`).
- `models/utils.py`: KTH clip loader (`load_kth_data`, reads `../data/KTH/train.txt` entries
  `<video> <first> <last>`), image helpers. `models/operations.py`, `models/BasicConvLSTMCell.py`:
  layers taken from MCnet.
- `data/KTH`, `data/KITTI`, `logs`: empty placeholders.

## Upstream bugs / rot

- `encoder_vgg(self, diff_in, xt, reuse)` is called with one positional input, so the graph does
  not build as released; the fix drops the unused parameter (`docker/varnet_py3.patch`).
- Python 2 only (`xrange`, `/` integer division in shapes, `scipy.misc.imsave`); TF 1.2 has no
  Ampere kernels.
- The train/test clip lists are not included; they are MCnet's lists (`train_data_list_trimmed.txt`
  as `train.txt`, `test_data_list.txt`).

## Docker

- `Dockerfile`: `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15, Python 3.8, CUDA 12), copies
  `models/` to `/opt/varnet/models` and applies `docker/varnet_py3.patch` to the copy.
  `/opt/varnet/{checkpoint,temp,logs}` are symlinks into the `/work` volume; KTH is mounted at
  `/opt/varnet/data/KTH`.
- `docker/fetch_kth.sh <dir>`: official KTH zips + MCnet lists.
- `docker/run_demo.sh` (default CMD): short training (510 iterations) then evaluation on a subset of
  test clips; prints `[demo] RESULT: PASS|FAIL`.
- `docker/eval_kth.py`: MCnet KTH protocol (persons 17-25, K=10 -> T=20), per-step PSNR/SSIM for
  VarNet and the copy-last-frame baseline.

```
docker build -t osrr/jinbeibei__varnet:demo .
docker/fetch_kth.sh <data>/KTH
docker run --rm --gpus all -v <data>/KTH:/opt/varnet/data/KTH:ro -v <work>:/work osrr/jinbeibei__varnet:demo
```

GPU is required in practice (the training script pins `/gpu:N`; soft placement would fall back to
CPU but is far too slow).
