# VarNet (IROS 2018) - TF1 replication image for Ampere-class GPUs.
#
# The upstream code targets Python 2.7 + TensorFlow 1.2 (no sm_80/sm_86 kernels).
# This image uses NVIDIA's maintained TF 1.15 build (Python 3.8, CUDA 12) and
# applies docker/varnet_py3.patch to a copy of models/ at build time (Python 3
# port: xrange, integer division, scipy.misc.imsave; plus the encoder_vgg
# signature fix and the ConvLSTM width 256 -> 512 so that the decoder skip
# addition has matching channels; without both the released graph does not build).
#
# Build:
#   docker build -t osrr/jinbeibei__varnet:demo .
# Data (official KTH site, ~1.15 GB zips; test/train lists from MCnet):
#   docker/fetch_kth.sh <data>/KTH
# Demo (short training + evaluation on a test subset, prints [demo] RESULT):
#   docker run --rm --gpus all -v <data>/KTH:/opt/varnet/data/KTH:ro \
#     -v <work>:/work osrr/jinbeibei__varnet:demo
# Full training with the upstream script (paper schedule: 300k iterations):
#   docker run --rm --gpus all -v <data>/KTH:/opt/varnet/data/KTH:ro \
#     -v <work>:/work osrr/jinbeibei__varnet:demo \
#     python train_kth.py --gpu 0 --num_iter 300000
# Evaluation (MCnet protocol, K=10 -> T=20, persons 17-25):
#   docker run ... osrr/jinbeibei__varnet:demo python /opt/varnet/docker/eval_kth.py \
#     --checkpoint_dir /work/checkpoint/<prefix> --T 20
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

RUN apt-get update && apt-get install -y --no-install-recommends patch \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "imageio==2.9.0" "imageio-ffmpeg==0.4.9" \
        "opencv-python-headless==4.8.1.78" "scikit-image==0.19.3"

COPY models /opt/varnet/models
COPY docker /opt/varnet/docker
RUN cd /opt/varnet && patch -p1 < docker/varnet_py3.patch \
    && mkdir -p /opt/varnet/data /work \
    && ln -s /work/checkpoint /opt/varnet/checkpoint \
    && ln -s /work/temp /opt/varnet/temp \
    && ln -s /work/logs /opt/varnet/logs \
    && chmod +x /opt/varnet/docker/run_demo.sh \
    && useradd -m -u 1000 varnet && chown varnet /work

ENV VARNET_MODELS=/opt/varnet/models
WORKDIR /opt/varnet/models
USER varnet
CMD ["/opt/varnet/docker/run_demo.sh"]
