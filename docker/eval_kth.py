"""KTH evaluation for VarNet (replication helper, not part of the upstream code).

Follows the MCnet test protocol (rubenvillegas/iclr2017mcnet src/test_kth.py),
which the VarNet paper cites for its KTH setup: persons 17-25, 128x128 gray
frames, K observed frames, T predicted frames, clips every T frames (every 3
frames for running/jogging). PSNR and SSIM are computed per predicted frame on
uint8 images, for VarNet and for the copy-last-frame baseline.

Usage: python eval_kth.py --checkpoint_dir DIR [--data_dir DIR] [--K 10]
       [--T 20] [--max_clips N] [--out results.npz]
"""
import os
import sys
from argparse import ArgumentParser

import cv2
import imageio
import numpy as np
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, os.environ.get("VARNET_MODELS", "/opt/varnet/models"))
from network import NETWORK  # noqa: E402  (path set above)


def to_model(img):
    return img / 127.5 - 1.0


def to_uint8(x):
    return np.clip((x + 1.0) / 2.0 * 255.0, 0, 255).astype("uint8")


def read_video(path, size):
    reader = imageio.get_reader(path, "ffmpeg")
    frames = [cv2.cvtColor(cv2.resize(f, (size, size)), cv2.COLOR_RGB2GRAY)
              for f in reader]
    reader.close()
    return np.stack(frames).astype("float32")


def metrics(pred, target):
    psnr = peak_signal_noise_ratio(target, pred, data_range=255)
    ssim = structural_similarity(target, pred, data_range=255,
                                 gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)
    return psnr, ssim


def main():
    ap = ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--data_dir", default="/opt/varnet/data/KTH")
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--max_clips", type=int, default=0,
                    help="0 = all clips of the protocol")
    ap.add_argument("--clip_stride", type=int, default=1,
                    help="keep every n-th clip of the protocol")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    K, T, size = args.K, args.T, args.image_size

    with open(os.path.join(args.data_dir, "test_data_list.txt")) as f:
        testfiles = [line.split() for line in f if line.strip()]

    model = NETWORK(image_size=[size, size], batch_size=1, K=K, T=T,
                    c_dim=1, is_train=False)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as sess:
        sess.run(tf.global_variables_initializer())
        loaded, name = model.load(sess, args.checkpoint_dir)
        if not loaded:
            print("[eval] ERROR: no checkpoint in " + args.checkpoint_dir)
            sys.exit(2)
        print("[eval] loaded " + name)

        psnr_v, ssim_v, psnr_c, ssim_c = [], [], [], []
        cache_name, frames = None, None
        clip_idx = 0
        for tokens in testfiles:
            vid = tokens[0]
            n_skip = 3 if vid.split("_")[1] in ("running", "jogging") else T
            if vid != cache_name:
                frames = read_video(os.path.join(
                    args.data_dir, vid + "_uncomp.avi"), size)
                cache_name = vid
            for j in range(int(tokens[1]), int(tokens[2]) - K - T - 1, n_skip):
                if j + K + T > len(frames):
                    break
                clip_idx += 1
                if (clip_idx - 1) % args.clip_stride:
                    continue
                seq = to_model(frames[j:j + K + T])  # (K+T, H, W)
                diff = (seq[1:K] - seq[:K - 1]) / 2.0  # [0,1]-scale diffs
                diff_in = diff.transpose(1, 2, 0)[None, :, :, :, None]
                xt = seq[K - 1][None, :, :, None]
                pred = sess.run(model.G, feed_dict={model.diff_in: diff_in,
                                                    model.xt: xt})[0]
                pv, sv, pc, sc = [], [], [], []
                last = to_uint8(seq[K - 1])
                for t in range(T):
                    target = to_uint8(seq[K + t])
                    p, s = metrics(to_uint8(pred[:, :, t, 0]), target)
                    pv.append(p)
                    sv.append(s)
                    p, s = metrics(last, target)
                    pc.append(p)
                    sc.append(s)
                psnr_v.append(pv)
                ssim_v.append(sv)
                psnr_c.append(pc)
                ssim_c.append(sc)
                if args.max_clips and len(psnr_v) >= args.max_clips:
                    break
            if args.max_clips and len(psnr_v) >= args.max_clips:
                break

    # identical frames give infinite PSNR; cap at 100 dB like common practice
    psnr_v = np.minimum(np.array(psnr_v), 100.0)
    psnr_c = np.minimum(np.array(psnr_c), 100.0)
    ssim_v, ssim_c = np.array(ssim_v), np.array(ssim_c)
    print("[eval] clips evaluated: %d" % len(psnr_v))
    print("[eval] step  PSNR_varnet PSNR_copylast  SSIM_varnet SSIM_copylast")
    for t in range(T):
        print("[eval] %4d  %11.2f %13.2f  %11.3f %13.3f" % (
            t + 1, psnr_v[:, t].mean(), psnr_c[:, t].mean(),
            ssim_v[:, t].mean(), ssim_c[:, t].mean()))
    for lo, hi in ((0, min(10, T)), (0, T)):
        print("[eval] mean steps %d-%d: VarNet PSNR %.2f SSIM %.3f | "
              "copy-last PSNR %.2f SSIM %.3f" % (
                  lo + 1, hi, psnr_v[:, lo:hi].mean(), ssim_v[:, lo:hi].mean(),
                  psnr_c[:, lo:hi].mean(), ssim_c[:, lo:hi].mean()))
    if args.out:
        np.savez(args.out, psnr=psnr_v, ssim=ssim_v,
                 psnr_copylast=psnr_c, ssim_copylast=ssim_c)
        print("[eval] saved " + args.out)
    ok = np.isfinite(psnr_v).all() and np.isfinite(ssim_v).all()
    better = psnr_v[:, :min(10, T)].mean() > psnr_c[:, :min(10, T)].mean()
    print("[eval] VarNet beats copy-last on steps 1-10 PSNR: %s" % better)
    print("[eval] RESULT: %s" % ("PASS" if ok else "FAIL"))


if __name__ == "__main__":
    main()
