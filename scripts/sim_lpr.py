# sim_lpr.py <out> spot-stn | rec: the plate networks' xmnpu_x86 builds --
# bit-identical to the NPU C-model, and so to the chip -- on the eval set, in
# the <out>/raw/lpr layout lpr_eval.py reads (svpnpu-models' and
# sgsnpu-models' too):
#   spot-stn  checks every build against the C-model runs compile_lpr.sh
#             made, then the spotter on <out>/lpr/raw/eval/spot ->
#             raw/lpr/spot/<id>.npz, and the STN, its head in float as
#             majestic runs it (stn_xm.py), on raw/eval/stn -> raw/lpr/stn
#   rec       the recognizer on the crops the int8 STN asked for
#             (<out>/lpr/eval/rec_q, from lpr_eval.py rects): once a crop,
#             feat and proj split into their channel blocks, a block a
#             stream, laid one after another along the steps as the camera
#             lays them (rec_xm.py)
# Runs in the XMTVMC environment.
import glob
import os
import struct
import sys

import numpy as np
import tvm
import tvm.contrib.graph_executor
import xmtvmc.io as io
from xmtvmc.hooks import POSTPROCESS_RUNNER, _running_hook

out, stage = sys.argv[1], sys.argv[2]
raw = f"{out}/raw/lpr"


class Net:
    def __init__(self, name):
        lib = f"{out}/{name}.x86.so"
        self.name = name
        self.params = io.load_tensor_info(lib + ".params")
        self.mod = tvm.contrib.graph_executor.GraphModule(io.load_module(lib)["default"](tvm.cpu(0)))

    def __call__(self, **inputs):
        for k, v in inputs.items():
            self.mod.set_input(k, v)
        self.mod.run()
        outs = [self.mod.get_output(i).asnumpy() for i in range(self.mod.get_num_outputs())]
        return _running_hook(POSTPROCESS_RUNNER, outs, self.params, output_dtype="float")[0]

    def check(self, feed):
        """The C-model's runs (compile_lpr.sh), against this build: exactly."""
        dirs = sorted(glob.glob(f"{out}/work/{self.name}/eval/*"))
        if not dirs:
            sys.exit(f"sim_lpr: no C-model runs for {self.name}")
        for d in dirs:
            ref = np.load(f"{d}/outputs.npy", allow_pickle=True).item()
            for i, o in enumerate(self(**feed(d))):
                if not np.array_equal(np.asarray(ref[f"output_{i}"]), o):
                    sys.exit(f"sim_lpr: {self.name} x86 differs from the C-model on {d}, output {i}")
        print(f"sim_lpr: {self.name} x86 equals the C-model on {len(dirs)} inputs")


def steps(a, streams=3):
    """[1, streams*C, 1, W] -> [streams*W, C]: channel block k is steps k*W.."""
    _, kc, _, w = a.shape
    return np.asarray(a)[0, :, 0, :].reshape(streams, kc // streams, w).transpose(0, 2, 1).reshape(-1, kc // streams)


def plane(d, k, shape):
    return np.fromfile(glob.glob(f"{d}/input_data{k}_*.bin")[0], np.uint8).reshape(shape)


def planar(a, h, w):
    return np.ascontiguousarray(a.reshape(h, w, 3).transpose(2, 0, 1)[None])


if stage == "spot-stn":
    spot, stn, rec = Net("lpr_spotter"), Net("lpr_stn"), Net("lpr_rec")
    spot.check(lambda d: {"Y": plane(d, 0, (256, 416)), "UV": plane(d, 1, (128, 416))})
    stn.check(lambda d: {"data": plane(d, 0, (1, 3, 70, 130))})
    rec.check(lambda d: {"data": plane(d, 0, (1, 3, 64, 128))})
    b = open(f"{out}/lpr_stn_head.bin", "rb").read()
    assert b[:4] == b"LPRS"
    _, n_in, hidden, n_out = struct.unpack("<4I", b[4:20])
    a = np.frombuffer(b, "<f4", offset=20)
    sizes = [(hidden, n_in), (hidden,), (n_out, hidden), (n_out,)]
    o, parts = 0, []
    for s in sizes:
        n = int(np.prod(s))
        parts.append(a[o:o + n].reshape(s))
        o += n
    W1, b1, W2, b2 = parts
    for d in ("spot", "stn", "rec"):
        os.makedirs(f"{raw}/{d}", exist_ok=True)
    for f in sorted(glob.glob(f"{out}/lpr/raw/eval/spot/*.nv21")):
        a = np.fromfile(f, np.uint8)
        o = spot(Y=a[:416 * 256].reshape(256, 416), UV=a[416 * 256:].reshape(128, 416))
        big, small = sorted((r[0] for r in o), key=lambda m: -m.shape[1])
        np.savez(f"{raw}/spot/{os.path.basename(f)[:-5]}.npz", obb_s8=big, obb_s16=small)
    for f in sorted(glob.glob(f"{out}/lpr/raw/eval/stn/*.rgb")):
        maps = np.asarray(stn(data=planar(np.fromfile(f, np.uint8), 70, 130))[0])
        x = maps.reshape(maps.shape[1], -1).mean(1)
        ctrl = W2 @ np.maximum(W1 @ x + b1, 0) + b2
        np.save(f"{raw}/stn/{os.path.basename(f)[:-4]}.npy", ctrl.astype(np.float32))
elif stage == "rec":
    rec = Net("lpr_rec")
    for f in sorted(glob.glob(f"{out}/lpr/eval/rec_q/*.npy")):
        a = np.load(f).astype(np.uint8)
        feat, proj = rec(data=planar(a, 64, 128))
        np.savez(f"{raw}/rec/{os.path.basename(f)[:-4]}.npz", feat=steps(feat), proj=steps(proj))
else:
    sys.exit(f"sim_lpr: no stage {stage}")
print(f"sim_lpr: {stage} done")
