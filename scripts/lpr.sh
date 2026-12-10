#!/bin/bash
# lpr.sh <wheels> <out> <cache>: the licence-plate model majestic reads plates
# with, a named set (lpr_set.py) -- lpr-world-v2.json, its manifest, naming
# lpr-world-v2-stn.xmm with lpr-world-v2-stn_head.bin, lpr-world-v2-rec.xmm,
# the decoder it runs on the CPU (lpr-world-v2-dec.bin), its country head
# (lpr-world-v2-region.bin) and the spotter lpr-spotter-v13b.xmm -- from
# lpr-world-v2-onnx in sources.txt, the same networks OpenIPC/sgsnpu-models
# and svpnpu-models compile for their NPUs; called by build.sh. Built under
# working names (lpr_rec.xmm, ...), handed back under the set's at the end.
#
# They are calibrated on synthetic plates pasted into COCO128 pictures
# (lpr_cal.py), not on photographs of real ones, and checked against FP32 on a
# second synthetic set (lpr_eval.md, which fails the build).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
wheels=$(readlink -f "$1") out=$(readlink -f "$2") cache=$(readlink -f "$3")
mkdir -p "$out/onnx"
tar -xzf "$cache/lpr-world-v2-onnx.tar.gz" -C "$out/onnx"
python3 "$src/scripts/lpr_set.py" in "$out"
# The recognizer's convolutions take their weights through Identity nodes;
# folding them changes no arithmetic, and the rewrites after expect it.
for m in lpr_spotter lpr_stn lpr_rec; do
	python3 -c "import onnx, onnxsim, sys; s, ok = onnxsim.simplify(onnx.load(sys.argv[1])); assert ok; onnx.save(s, sys.argv[1])" \
		"$out/onnx/$m.onnx"
done
unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
	'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
font=$cache/DejaVuSansCondensed-Bold.ttf coco=$cache/coco128/images/train2017
rm -rf "${out:?}/lpr" "${out:?}/raw/lpr"
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" 300 1
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" 300 2
docker run --rm --security-opt seccomp=unconfined -v "$src:/src:ro" -v "$wheels:/wheels:ro" -v "$out:/out" \
	ubuntu:20.04 bash -c "bash /src/scripts/compile_lpr.sh /wheels /out; \
	rc=\$?; chown -R $(id -u):$(id -g) /out; exit \$rc"
python3 "$src/scripts/lpr_set.py" out "$out" .xmm
