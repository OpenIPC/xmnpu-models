# rec_xm.py <lpr_rec.onnx, simplified> <out.onnx>: the recognizer rewritten
# into what the XMedia NPU computes, with the same arithmetic, checked against
# the original in FP32 at the end. Runs in the XMTVMC environment.
#
# 0. Whole, two outputs. lpr_rec reads its 64-row input as streams of 128
#    columns -- the top and the bottom 32-row half through the same layers,
#    and for a model that reads the whole plate too (lpr-world-v2), the input
#    averaged two rows into one through layers of its own -- and joins them
#    side by side (feat), then a 1x1 convolution (proj). The NPU's code
#    generator takes a join along the width for one along the channels, so
#    the streams are joined along the channels instead: feat is
#    [1, streams*C, 1, 128] and proj [1, streams*P, 1, 128], channel block k
#    stream k in the order the original joins them, column t of block k its
#    step t, and the caller lays block k at steps k*128.. -- the same
#    arithmetic, as a 1x1 convolution works column by column. Two outputs of
#    different shapes, not one a stream: the GK7205V510's runtime binds
#    output buffers to the wrong outputs' metadata when several share a
#    shape (measured: v9's six [C,1,128] outputs came back permuted, their
#    scales in ONNX order). One run a plate.
# 1. Slices over all four axes: the NPU's strided slice wants every axis
#    named (XMTVMC's quantizer takes the op with patches/strided_slice.patch).
# 2. A convolution at stride (2, 1): the NPU computes an uneven stride as 1,
#    unlike its own C-model. It runs at stride 1 and its even rows are kept
#    by a strided slice, after the ReLU that follows it (ReLU works value by
#    value). The input's two-row average (the whole plate's stream) is the
#    same: a depthwise 3x3 convolution at stride 1 halving each row and the
#    one below it, and its even rows.
# 3. The 4x1 average over the last four rows: the NPU pools 2x2 or 3x3
#    windows only, and its mean over rows breaks the addition before it. It
#    is two depthwise convolutions at stride 1 -- each row with the next
#    halved, then each with the one two below halved, which leaves the mean
#    of all four in row 0 -- and row 0 taken by a slice. The weights are 0.5
#    and 0, which int8 holds exactly.
# 4. The 1x13 convolutions: the NPU's kernels are square and at most 7 wide,
#    and a 1xN kernel is widened to NxN, so a wide row kernel costs N times
#    over. Each is 1x1 convolutions over thirteen copies of its input, moved
#    -6..6 columns by chains of depthwise 3x3 convolutions holding a single
#    one; the NPU joins at most eleven tensors at once, so in two groups,
#    added.
# 5. XMTVMC reads an output's scale off the operation that makes it and has
#    none for a join, so each output is its join through a depthwise identity
#    1x1 convolution (weight 1 a channel): feat the streams', proj that of
#    the original proj convolution on each stream. A grouped convolution
#    (groups = streams) over the joined feat would be one op fewer, but the
#    NPU's strategy takes groups of 1 or depthwise only (xm_conv2d_strategy).
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inf = shape_inference.infer_shapes(m)
dims = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in list(inf.graph.value_info) + list(inf.graph.output) + list(inf.graph.input)}
g = m.graph
inits = {i.name: i for i in g.initializer}
consts = {n.output[0]: nh.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
val = lambda x: nh.to_array(inits[x]) if x in inits else consts[x]
attr = lambda n: {a.name: helper.get_attribute_value(a) for a in n.attribute}
users = {}
for n in g.node:
    for x in n.input:
        users.setdefault(x, []).append(n)


def const(v, name):
    g.initializer.append(nh.from_array(np.array(v, np.int64), name))
    return name


def slice4(src_t, dst_t, name, begin, end, steps):
    return helper.make_node("Slice", [src_t, const(begin, name + "_b"), const(end, name + "_e"),
                                      const([0, 1, 2, 3], name + "_a"),
                                      const(steps, name + "_s")], [dst_t], name=name)


out, after = [], {}
slice_params = {x for n in g.node if n.op_type == "Slice" for x in n.input[1:]}
for n in g.node:
    a = attr(n)
    if n.op_type == "Constant" and n.output[0] in slice_params:
        continue  # a slice's bounds, made into initializers below
    if n.op_type == "Slice":  # 1
        shape = dims[n.input[0]]
        st, en, ax = val(n.input[1]), val(n.input[2]), val(n.input[3])
        steps = val(n.input[4]) if len(n.input) > 4 and n.input[4] else np.ones_like(ax)
        b, e, s = [0, 0, 0, 0], list(shape), [1, 1, 1, 1]
        for i, x in enumerate(ax):
            b[x], e[x], s[x] = int(st[i]), min(int(en[i]), shape[x]), int(steps[i])
        out.append(slice4(n.input[0], n.output[0], n.name + "_4d", b, e, s))
        continue
    if n.name in after:  # the ReLU of a convolution run at stride 1
        rows, shape = after.pop(n.name)
        full = n.output[0] + "_full"
        out.append(helper.make_node("Relu", [rows], [full], name=n.name))
        out.append(slice4(full, n.output[0], n.name + "_even", [0, 0, 0, 0], shape, [1, 1, 2, 1]))
        continue
    if n.op_type == "Conv" and list(a.get("strides", [1, 1])) == [2, 1]:  # 2
        _, c, h, w = dims[n.output[0]]
        shape = [1, c, 2 * h, w]
        a["strides"] = [1, 1]
        rows = n.output[0] + "_rows"
        out.append(helper.make_node("Conv", list(n.input), [rows], name=n.name, **a))
        nxt = users.get(n.output[0], [])
        if len(nxt) == 1 and nxt[0].op_type == "Relu":
            after[nxt[0].name] = (rows, shape)
        else:
            out.append(slice4(rows, n.output[0], n.name + "_even", [0, 0, 0, 0], shape,
                              [1, 1, 2, 1]))
        continue
    if n.op_type == "AveragePool" and list(a["kernel_shape"]) == [2, 1]:  # 2, the input's
        assert list(a.get("strides", [1, 1])) == [2, 1] and not any(a.get("pads", [0] * 4)), a
        _, c, h, w = dims[n.input[0]]
        k = np.zeros((c, 1, 3, 3), np.float32)
        k[:, 0, 1:, 1] = 0.5  # rows r and r+1
        g.initializer.append(nh.from_array(k, n.name + "_k"))
        rows = n.output[0] + "_rows"
        out.append(helper.make_node("Conv", [n.input[0], n.name + "_k"], [rows], name=n.name,
                                    group=c, kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        out.append(slice4(rows, n.output[0], n.name + "_even", [0, 0, 0, 0], [1, c, h, w],
                          [1, 1, 2, 1]))
        continue
    if n.op_type == "AveragePool":  # 3
        assert list(a["kernel_shape"]) == [4, 1] and list(a["strides"]) == [4, 1], a
        assert dims[n.input[0]][2] == 4, dims[n.input[0]]
        _, c, _, w = dims[n.input[0]]
        k1 = np.zeros((c, 1, 3, 3), np.float32)
        k1[:, 0, 1:, 1] = 0.5  # rows r and r+1
        k2 = np.zeros((c, 1, 5, 5), np.float32)
        k2[:, 0, 2, 2] = k2[:, 0, 4, 2] = 0.5  # rows r and r+2
        g.initializer.extend([nh.from_array(k1, n.name + "_k1"), nh.from_array(k2, n.name + "_k2")])
        s1, s2 = n.name + "_pairs", n.name + "_fours"
        out.append(helper.make_node("Conv", [n.input[0], n.name + "_k1"], [s1], name=s1, group=c,
                                    kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        out.append(helper.make_node("Conv", [s1, n.name + "_k2"], [s2], name=s2, group=c,
                                    kernel_shape=[5, 5], pads=[2, 2, 2, 2]))
        out.append(slice4(s2, n.output[0], n.name + "_row0", [0, 0, 0, 0], [1, c, 1, w],
                          [1, 1, 1, 1]))
        continue
    if n.op_type == "Conv" and list(a["kernel_shape"]) == [1, 13]:  # 4
        assert list(a["pads"]) == [0, 6, 0, 6] and a.get("group", 1) == 1, a
        w = val(n.input[1])
        i_ = w.shape[1]
        x = n.input[0]
        moved = {0: x}
        for d in (1, -1):  # x[j+d]: +1 reads the column to the right
            k = np.zeros((i_, 1, 3, 3), np.float32)
            k[:, 0, 1, 1 + d] = 1
            kn = f"{n.name}_move{'r' if d > 0 else 'l'}"
            g.initializer.append(nh.from_array(k, kn))
            prev = x
            for step in range(1, 7):
                o = f"{kn}{step}"
                out.append(helper.make_node("Conv", [prev, kn], [o], name=o, group=i_,
                                            kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
                moved[d * step] = prev = o
        parts = []
        for g_, taps in enumerate((range(0, 7), range(7, 13))):
            cn = f"{n.name}_copies{g_}"
            out.append(helper.make_node("Concat", [moved[t - 6] for t in taps], [cn], name=cn,
                                        axis=1))
            k1 = np.concatenate([w[:, :, :, t] for t in taps], axis=1)[..., None]
            kn = f"{n.name}_w{g_}"
            g.initializer.append(nh.from_array(k1.astype(np.float32), kn))
            bias = list(n.input[2:]) if g_ == 0 else []
            o = f"{n.name}_part{g_}"
            out.append(helper.make_node("Conv", [cn, kn] + bias, [o], name=o, kernel_shape=[1, 1]))
            parts.append(o)
        out.append(helper.make_node("Add", parts, list(n.output), name=n.name + "_sum"))
        continue
    out.append(n)

# 0, 5
cat = next(n for n in out if n.output[0] == "feat")
assert cat.op_type == "Concat" and attr(cat)["axis"] == 3, "the streams are joined along the width"
proj = next(n for n in out if n.op_type == "Conv" and n.input[0] == "feat")
out = [n for n in out if n is not cat and n is not proj]
streams = list(cat.input)
ns = len(streams)
c, w = dims[streams[0]][1], dims[streams[0]][3]
pc = dims[proj.output[0]][1]
pa = attr(proj)


def joined(parts, name, ch):
    """parts along the channels, through a depthwise identity 1x1 convolution (5)"""
    out.append(helper.make_node("Concat", parts, [name + "_cat"], name=name + "_cat", axis=1))
    g.initializer.append(nh.from_array(np.ones((ch, 1, 1, 1), np.float32), name + "_one"))
    out.append(helper.make_node("Conv", [name + "_cat", name + "_one"], [name], name=name,
                                group=ch, kernel_shape=[1, 1]))


for k, s_ in enumerate(streams):  # the original proj convolution on each stream
    out.append(helper.make_node("Conv", [s_] + list(proj.input[1:]), [f"proj{k}"],
                                name=f"proj{k}", **pa))
joined(streams, "feat", ns * c)
joined([f"proj{k}" for k in range(ns)], "proj", ns * pc)
del g.output[:]
g.output.extend([helper.make_tensor_value_info("feat", onnx.TensorProto.FLOAT, [1, ns * c, 1, w]),
                 helper.make_tensor_value_info("proj", onnx.TensorProto.FLOAT, [1, ns * pc, 1, w])])
del g.node[:]
g.node.extend(out)
used = {x for n in out for x in n.input}
keep = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(keep)
del g.value_info[:]
onnx.checker.check_model(m)
onnx.save(m, dst)


def unstack(a, k):
    """[1, k*C, 1, W] -> [1, C, 1, k*W]: channel block j laid at columns j*W.., the camera's join."""
    _, kc, _, w_ = a.shape
    return a.reshape(1, k, kc // k, 1, w_).transpose(0, 2, 3, 1, 4).reshape(1, kc // k, 1, k * w_)


# Check: the channel blocks laid side by side are the original's outputs.
import onnxruntime as ort  # noqa: E402
x = np.random.RandomState(0).uniform(-1, 1, (1, 3, 64, 128)).astype(np.float32)
whole = ort.InferenceSession(src).run(None, {"image": x})
sess = ort.InferenceSession(dst)
assert [o.name for o in sess.get_outputs()] == ["feat", "proj"]
new = sess.run(None, {"image": x})
for j, name in enumerate(["feat", "proj"]):
    u, v = whole[j], unstack(new[j], ns)
    err = float(np.abs(u - v).max() / np.abs(u).max())
    print(name, ns, "streams", new[j].shape, "->", v.shape, "max error, relative:", err)
    assert u.shape == v.shape and err < 1e-5
