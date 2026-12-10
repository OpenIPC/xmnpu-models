# lpr_eval.py rects <out>: the rectified crops the int8 STN asks for, from its
#                          simulator outputs, for the recognizer's simulation
# lpr_eval.py report <out>: the int8 plate pipeline against FP32 on the eval
#                          set; writes <out>/lpr_eval.md, non-zero on a failure
#
# The int8 side is the networks' xmnpu_x86 builds (sim_lpr.py), bit-identical
# to the NPU C-model and so to the chip, through the same steps the camera
# takes -- the STN's head in float, as majestic runs it; the FP32 side is
# onnxruntime on the same inputs, the spotter's from the same NV21 window. The
# gate, on synthetic plates the FP32 models were never trained on: the
# spotter finds the plate where it was pasted (IoU >= 0.5) on at least FIND
# of them in FP32, and int8 finds it on at least PASS of those; int8 reads
# the same text on at least READ of the ones FP32 reads right (on the rest
# FP32 is unsure, and an unsure read flipping is not quantization error); and
# the recognizer's features keep a mean cosine similarity of at least COS.
#
# PASS is 0.92 here, where svpnpu-models and sgsnpu-models hold 0.95: this
# NPU's int8 spotter (v8's) kept 182 to 184 of the 194 FP32 finds over
# different calibration sets (measured before the first release with plates),
# and the plates it lost were ones FP32 itself scores 0.11 to 0.37, under the
# 0.40 the camera reads from; 0.92 was 179, three plates of room for the
# calibration drifting, which the release cannot pin. lpr-spotter-v13b keeps
# 202 of 218 (0.92 is 201), and at the camera's 0.40 148 of 161 (v8's: 121 to
# 123 of 135); CAMERA_PASS there is a floor for gross breakage. And FP32 has
# to read READ_FP of the plates right, or the recognizer's agreement is
# measured on too few to mean anything (lpr-world-v2 reads 199 of 300, v8's
# 103).
import glob
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lpr  # noqa: E402

FIND, PASS, READ, COS = 0.60, 0.92, 0.90, 0.98
CAMERA_PASS, READ_FP = 0.85, 0.25
CAMERA_SCORE = 0.40  # the score majestic reads a plate from
# The camera takes plates from 0.40; synthetic ones score lower in FP32 too
# (a font and finish the spotter was not trained on), so here any plate the
# spotter rates at all is compared.
SPOT_SCORE = 0.10
mode, out = sys.argv[1], sys.argv[2]
ev, raw = f"{out}/lpr/eval", f"{out}/raw/lpr"
G = lpr.tps_matrix()
sess = lambda n: ort.InferenceSession(f"{out}/onnx/{n}.onnx", providers=["CPUExecutionProvider"])  # noqa: E731
norm = lambda u8: ((u8.astype(np.float32) - 128) / 128).transpose(2, 0, 1)[None]  # noqa: E731
ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f"{ev}/stn/*.npy"))]

if mode == "rects":
    os.makedirs(f"{ev}/rec_q", exist_ok=True)
    for i in ids:
        crop = np.load(f"{ev}/stn/{i}.npy")
        np.save(f"{ev}/rec_q/{i}.npy", lpr.rectify(crop, G, np.load(f"{raw}/stn/{i}.npy")))
    sys.exit(0)


def box_iou(a, b):
    ax0, ay0 = a.min(0); ax1, ay1 = a.max(0)
    bx0, by0 = b.min(0); bx1, by1 = b.max(0)
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - i)


def nv21_rgb(a, w=416, h=256):
    """What the spotter's fused conversion makes of an NV21 window (BT.709
    full range), as XMTVMC computes it."""
    y = a[:w * h].reshape(h, w).astype(np.float64)
    vu = a[w * h:].reshape(h // 2, w // 2, 2).astype(np.float64) - 128
    v = vu[..., 0].repeat(2, 0).repeat(2, 1)
    u = vu[..., 1].repeat(2, 0).repeat(2, 1)
    return np.clip(np.stack([y + 1.575 * v, y - 0.187 * u - 0.468 * v, y + 1.856 * u], -1), 0, 255)


spot, stn, rec = sess("lpr_spotter"), sess("lpr_stn"), sess("lpr_rec")
dec = lpr.Decoder(f"{out}/lpr_dec.bin")
truth = open(f"{ev}/plates.txt").read().split()
where = np.load(f"{ev}/quads.npy")
fp_found = both_found = same_text = fp_ok = q_ok = kept = 0
cam_fp = cam_both = 0
cos = []
for k, i in enumerate(ids):
    q = np.load(f"{raw}/spot/{i}.npz")
    x = nv21_rgb(np.fromfile(f"{out}/lpr/raw/eval/spot/{i}.nv21", np.uint8)).astype(np.float32)
    o8, o16 = spot.run(None, {"image": x.transpose(2, 0, 1)[None]})
    a = lpr.spot_best(o8[0], o16[0], SPOT_SCORE)
    b = lpr.spot_best(q["obb_s8"], q["obb_s16"], SPOT_SCORE)
    hit = lambda d: d is not None and box_iou(d, where[k]) >= 0.5  # noqa: E731
    fp_found += hit(a)
    both_found += hit(a) and hit(b)
    ca = lpr.spot_best(o8[0], o16[0], CAMERA_SCORE)
    cb = lpr.spot_best(q["obb_s8"], q["obb_s16"], CAMERA_SCORE)
    cam_fp += hit(ca)
    cam_both += hit(ca) and hit(cb)

    crop = np.load(f"{ev}/stn/{i}.npy")
    r = stn.run(None, {"image": norm(crop)})[0].reshape(-1)
    feat, proj = rec.run(None, {"image": norm(lpr.rectify(crop, G, r))})
    t_fp = dec(feat[0, :, 0, :].T, proj[0, :, 0, :].T)
    z = np.load(f"{raw}/rec/{i}.npz")
    t_q = dec(z["feat"], z["proj"])
    same_text += t_fp == t_q
    fp_ok += t_fp == truth[k]
    q_ok += t_q == truth[k]
    kept += t_fp == truth[k] and t_q == t_fp
    f = feat[0, :, 0, :].T.ravel()
    g = z["feat"].ravel()
    cos.append(float(f @ g / (np.linalg.norm(f) * np.linalg.norm(g) + 1e-12)))
n = len(ids)
rows = ["| check | FP32 against int8 (NPU C-model) |", "|---|---|",
        f"| spotter: the pasted plate found, FP32 | {fp_found}/{n} |",
        f"| spotter: int8 finds it too | {both_found}/{fp_found} |",
        f"| spotter at the camera's {CAMERA_SCORE:.2f}: FP32, and int8 too | "
        f"{cam_fp}/{n}, {cam_both}/{cam_fp} |",
        f"| recognizer: the same text where FP32 reads it right | {kept}/{fp_ok} |",
        f"| recognizer: features, mean cosine similarity | {np.mean(cos):.4f} |",
        f"| recognizer: the same text, all | {same_text}/{n} |",
        f"| synthetic plates read right, FP32 / int8 | {fp_ok}/{n} / {q_ok}/{n} |"]
ok = (fp_found >= FIND * n and both_found >= PASS * fp_found
      and cam_both >= CAMERA_PASS * cam_fp and fp_ok >= READ_FP * n
      and kept >= READ * fp_ok and np.mean(cos) >= COS)
open(f"{out}/lpr_eval.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
sys.exit(0 if ok else 1)
