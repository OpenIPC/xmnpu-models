# lpr_raw.py <set-dir> <raw-dir>: a set lpr_cal.py made (uint8 .npy) as the
# raw files XMTVMC calibrates and is run on, which are what the camera gives
# each network:
#   spot/<id>.nv21    the spotter's 416x256 window as NV21, BT.709 full range
#                     (the GK7205V5x0's VPSS: luma 0 to 255, measured)
#   stn/<id>.rgb      the 130x70 crop, its three bytes a pixel as they are
#   rech/<id>t.rgb    the 128x64 rectified crop's top and bottom 32 rows:
#   rech/<id>b.rgb    the recognizer here is one half (rec_xm.py)
# Runs in the XMTVMC environment.
import glob
import os
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]


def nv21(rgb):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u, v = (b - y) / 1.8556, (r - y) / 1.5748
    h, w = y.shape
    sub = lambda c: c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))  # noqa: E731
    vu = np.stack([sub(v), sub(u)], -1).reshape(h // 2, w) + 128
    to8 = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)  # noqa: E731
    return to8(y).tobytes() + to8(vu).tobytes()


for d in ("spot", "stn", "rech"):
    os.makedirs(f"{dst}/{d}", exist_ok=True)
for f in sorted(glob.glob(f"{src}/spot/*.npy")):
    open(f"{dst}/spot/{os.path.basename(f)[:-4]}.nv21", "wb").write(nv21(np.load(f)))
for f in sorted(glob.glob(f"{src}/stn/*.npy")):
    np.load(f).astype(np.uint8).tofile(f"{dst}/stn/{os.path.basename(f)[:-4]}.rgb")
for f in sorted(glob.glob(f"{src}/rec/*.npy")):
    a, i = np.load(f).astype(np.uint8), os.path.basename(f)[:-4]
    a[:32].tofile(f"{dst}/rech/{i}t.rgb")
    a[32:].tofile(f"{dst}/rech/{i}b.rgb")
print(f"{src}: {len(os.listdir(f'{dst}/spot'))} windows, {len(os.listdir(f'{dst}/stn'))} crops, "
      f"{len(os.listdir(f'{dst}/rech'))} recognizer halves in {dst}")
