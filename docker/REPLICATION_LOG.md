---
venue: IROS
year: 2018
repo: jinbeibei__VarNet
url: https://github.com/jinbeibei/VarNet
commit: 7e10725
paper: "VarNet: Exploring Variations for Unsupervised Video Prediction"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/varnet_py3.patch, docker/eval_kth.py, docker/run_demo.sh, docker/fetch_kth.sh
base_image: nvcr.io/nvidia/tensorflow:23.03-tf1-py3
gpu_required: "yes"
data: downloaded KTH actions (official site, 1.15 GB zips) + MCnet train/test clip lists
demo: train VarNet on KTH with the upstream train_kth.py (short), then evaluate K=10 -> T=20 PSNR/SSIM on test persons 17-25 vs copy-last baseline
run_command: docker build -t osrr/jinbeibei__varnet:demo . && docker/fetch_kth.sh <data>/KTH && docker run --rm --gpus all -v <data>/KTH:/opt/varnet/data/KTH:ro -v <work>:/work osrr/jinbeibei__varnet:demo
result: partial
6000-iter run (2% of 300k, 3.5 GPU-h): KTH 10->20 on 3559 test clips, PSNR 30.83/24.08/22.30 dB at steps 1/10/20 vs paper Fig. 2 ~33.9/25.9/24.0; beats copy-last PSNR to step 18, SSIM below copy-last after step 7
fixes: Python 3 / TF 1.15 port (xrange, integer shape division, scipy.misc.imsave, imageio count_frames); encoder_vgg called without its xt argument; ConvLSTM width 256 -> 512 to match the 512-channel decoder skip; missing train/test lists taken from MCnet; short-clip guard in the loader; KTH evaluation script written (none released)
image_size: 16.6 GB
build_minutes: 25
work_minutes: 300
date: "2026-12-18"
---

## Summary

VarNet predicts inter-frame variation maps (frame differences) with a VGG encoder, a ConvLSTM and a
deconvolutional decoder, adds them to the last frame and trains adversarially (MCnet-style). The
repository releases only the KTH training code of the VGG variant: no test script, no weights, no
ResNet encoder, no re-weighting loss (RWL), no KITTI code. As released the graph does not build (two
bugs). After a minimal Python 3 / TF 1.15 port and the two fixes it trains on an RTX 3080 Laptop.
The paper schedule (300k iterations, batch 8) would take about 7 days here (~2 s/iteration even with
mixed precision), so a reduced 6000-iteration run (3.5 GPU-hours, 2% of the schedule) was trained and
evaluated on the full KTH test protocol (3559 clips, 10 -> 20 frames). The model learns real motion
prediction (PSNR above copy-last for 18 of 20 steps, +1.5 dB averaged over steps 1-10), but it stays
well below the paper's Fig. 2 curve for the same variant (30.8 vs ~33.9 dB at step 1, 24.1 vs ~25.9
at step 10, 22.3 vs ~24.0 at step 20), and its SSIM drops below copy-last after step 7. 2% of the
schedule does not reproduce the paper's numbers, and the MCNet comparison (the main claim) could not
be tested.

## Repository

- `models/train_kth.py` (K=10, T=10, 128x128 gray, batch 8, Adam 1e-4, alpha=1, beta=0.002,
  300k iterations), `models/network.py`, `models/utils.py`, `models/operations.py`,
  `models/BasicConvLSTMCell.py` (the latter two from MCnet). Data folders only hold READMEs.
- Paper KTH results are only plotted (Fig. 2, long-term 40-step curves). Digitised from the figure,
  VarNet(VGG) (the released variant): PSNR ~33.9 / 25.9 / 24.0 / 21.5 dB at steps 1 / 10 / 20 / 40,
  SSIM ~0.947 / 0.798 / 0.746 at steps 1 / 10 / 20; MCNet: PSNR ~33.1 / 25.7 / 22.9 / 21.3, SSIM
  ~0.936 / 0.792 / 0.724.

## Steps

1. Read README/code and the paper (PDF from the lab page). No weights and no test code are released.
2. KTH downloaded from the official site (www.csc.kth.se/cvap/actions, 6 zips, ~1.15 GB, 599 videos).
   The loader needs `data/KTH/train.txt`, which is not in the repo; VarNet reuses MCnet's code and
   split (persons 1-16 / 17-25), so MCnet's `train_data_list_trimmed.txt` (as `train.txt`) and
   `test_data_list.txt` are used (`docker/fetch_kth.sh`).
3. Base image: TF 1.2 has no Ampere kernels, so `nvcr.io/nvidia/tensorflow:23.03-tf1-py3`
   (TF 1.15.5, Python 3.8, CUDA 12, public). `models/` is copied into the image and
   `docker/varnet_py3.patch` is applied to the copy (tracked files untouched): `xrange` -> `range`,
   `/` -> `//` in shapes, `scipy.misc.imsave` -> `imageio.imwrite`, `get_length()` ->
   `count_frames()` (imageio 2.9 returns inf).
4. First build of the graph: `TypeError` because `encoder_vgg(self, diff_in, xt, reuse)` is called
   with a single input; the unused parameter was dropped (the input is the variation map).
5. Next: `Dimensions must be equal, but are 256 and 512 for 'Add' ... [8,32,32,256], [8,32,32,512]`
   in `decoder_vgg`: the ConvLSTM has 256 features but the decoder adds its output to the
   512-channel `conv5_3` skip. Set the ConvLSTM to 512 features (state 1024). The generator then has
   48.3M parameters.
6. Speed test (batch 8, 128x128): fp32 ~3.5 s/iteration (TF grabs 14.6 GB, GPU 100%), with
   `TF_ENABLE_AUTO_MIXED_PRECISION=1` ~2.0 s/iteration. Video loading is negligible (0.07 s per
   count, 0.03 s per 20 frames). One joblib worker raised `ValueError: low >= high` in
   `load_kth_data` (not reproducible with a full scan of the list); a guard that clamps the start
   index was added to the patch.
7. Wrote `docker/eval_kth.py` (MCnet KTH test protocol: persons 17-25, K=10 -> T=20, clips every 20
   frames, every 3 for running/jogging; PSNR and Gaussian SSIM per step on uint8 frames, plus the
   copy-last-frame baseline) and `docker/run_demo.sh` (510 training iterations, then evaluation on a
   subset of test clips, `[demo] RESULT: PASS|FAIL`).
8. Reduced training 2026-12-18 16:15-19:50 CET in detached container `osrr_varnet_train`:
   6000 iterations with AMP (the loop finishes the epoch: last iteration 6079, 12733 s), then full
   T=20 evaluation of the last checkpoint (`NETWORK.model-6002`), `EXIT 0`. The short-clip guard
   fired 128 times during training (one ffmpeg frame count per sample sometimes came back short
   under parallel load), so the clamp was needed.

## Result

`docker/eval_kth.py`, MCnet KTH protocol, persons 17-25, 3559 clips, 10 observed -> 20 predicted
frames, 128x128 gray, checkpoint at iteration 6002:

| step | PSNR VarNet | PSNR copy-last | SSIM VarNet | SSIM copy-last | paper Fig. 2 VarNet(VGG) PSNR / SSIM (approx.) |
|---|---|---|---|---|---|
| 1 | 30.83 | 30.66 | 0.929 | 0.929 | ~33.9 / ~0.947 |
| 2 | 29.00 | 27.43 | 0.898 | 0.887 | ~31.9 / ~0.929 |
| 3 | 27.86 | 25.92 | 0.873 | 0.860 | |
| 4 | 26.84 | 24.99 | 0.849 | 0.839 | |
| 5 | 26.26 | 24.35 | 0.830 | 0.821 | - / ~0.871 |
| 6 | 25.78 | 23.89 | 0.813 | 0.806 | |
| 7 | 25.01 | 23.57 | 0.794 | 0.793 | |
| 8 | 24.65 | 23.32 | 0.780 | 0.782 | |
| 9 | 24.49 | 23.12 | 0.769 | 0.772 | |
| 10 | 24.08 | 22.96 | 0.756 | 0.763 | ~25.9 / ~0.798 |
| 11 | 23.63 | 22.84 | 0.744 | 0.756 | |
| 12 | 23.30 | 22.72 | 0.734 | 0.749 | |
| 13 | 23.07 | 22.62 | 0.726 | 0.743 | |
| 14 | 22.88 | 22.55 | 0.719 | 0.738 | |
| 15 | 22.73 | 22.47 | 0.712 | 0.733 | ~24.6 / ~0.775 |
| 16 | 22.61 | 22.42 | 0.707 | 0.729 | |
| 17 | 22.52 | 22.40 | 0.702 | 0.725 | |
| 18 | 22.43 | 22.38 | 0.697 | 0.722 | |
| 19 | 22.35 | 22.36 | 0.691 | 0.720 | |
| 20 | 22.30 | 22.36 | 0.686 | 0.718 | ~24.0 / ~0.746 |

```
[eval] mean steps 1-10: VarNet PSNR 26.48 SSIM 0.829 | copy-last PSNR 25.02 SSIM 0.825
[eval] mean steps 1-20: VarNet PSNR 24.63 SSIM 0.771 | copy-last PSNR 23.77 SSIM 0.779
[eval] VarNet beats copy-last on steps 1-10 PSNR: True
[eval] RESULT: PASS
```

What this shows:
- The released (fixed) code learns video prediction on KTH. It beats copy-last on PSNR for steps
  2-18 (+1.9 dB at step 3), and on SSIM up to step 7.
- It does not reproduce the paper's numbers. It is 2-3 dB below the digitised VarNet(VGG) curve at
  every step, and also below the paper's MCNet curve (~33.1 / 25.7 / 22.9 dB at steps 1 / 10 / 20).
  So the paper's claim that VarNet beats MCNet is not tested by this run. The gap fits a run with
  2% of the 300k-iteration schedule. The other differences also count: the T=10 model instead of the
  long-term model, our ConvLSTM fix, and MCnet's lists instead of the authors' lists.
- The `[demo] RESULT: PASS` line only means the pipeline runs and the metrics are finite.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jinbeibei__VarNet.git
cd jinbeibei__VarNet
docker build -t osrr/jinbeibei__varnet:demo .
docker/fetch_kth.sh <data>/KTH
# short demo (510 iterations + evaluation on a subset of test clips)
docker run --rm --gpus all --shm-size=2g -v <data>/KTH:/opt/varnet/data/KTH:ro -v <work>:/work osrr/jinbeibei__varnet:demo
# reduced schedule used here, then the full evaluation
docker run --rm --gpus all --shm-size=2g -e TF_ENABLE_AUTO_MIXED_PRECISION=1 \
  -v <data>/KTH:/opt/varnet/data/KTH:ro -v <work>:/work osrr/jinbeibei__varnet:demo \
  bash -c 'mkdir -p /work/checkpoint /work/temp /work/logs && python -u train_kth.py --gpu 0 --num_iter 6000'
docker run --rm --gpus all -v <data>/KTH:/opt/varnet/data/KTH:ro -v <work>:/work osrr/jinbeibei__varnet:demo \
  python /opt/varnet/docker/eval_kth.py --T 20 --out /work/eval_T20.npz \
  --checkpoint_dir "/work/checkpoint/KTH_NETWORK_image_size=128_K=10_T=10_batch_size=8_alpha=1.0_beta=0.002_lr=0.0001"
```

## Limitations / notes

- Only the VGG variant without RWL is released, so the paper's best KTH variant
  (VarNet(ResNet)+RWL, +11.9% PSNR / +9.5% SSIM over MCNet) cannot be reproduced; the code's GAN
  weight is 0.002 while the paper states 0.02 for KTH.
- The ConvLSTM width change (256 -> 512) is a guess needed to make the released graph build; the
  authors' actual network may differ.
- Reduced schedule (6000 of 300k iterations, ~2%, 3.5 GPU-hours) with automatic mixed precision; the paper used
  fp32 on a GTX 1080. Paper Fig. 2 is the long-term (40-frame) model; here the short-term T=10 model
  of the released script is evaluated for 20 steps.
- MCnet's train/test lists are used because VarNet's are not released. SSIM uses scikit-image with
  Gaussian weights (sigma 1.5) instead of pyssim.
- No CPU path in practice (graph is pinned to `/gpu:N`; on CPU it would be far too slow).
