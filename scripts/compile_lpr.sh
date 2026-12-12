#!/bin/bash
# compile_lpr.sh <wheels> <out>
#
# The licence-plate networks for the NPU, in ubuntu:20.04 like compile.sh
# (scripts/lpr.sh runs it): <out>/onnx/lpr_{spotter,stn,rec}.onnx, simplified,
# and the synthetic sets in <out>/lpr/{cal,eval} -> <out>/lpr_spotter.xmm,
# lpr_stn.xmm, lpr_stn_head.bin, lpr_rec.xmm, and <out>/lpr_eval.md, which
# fails the build when int8 strays too far from FP32 (lpr_eval.py).
#
# What XMTVMC and the NPU need of them first (each script says why):
#   lpr_spotter  as it is, its NV21 input converted inside it (full range)
#   lpr_stn      its convolutions only; the head is lpr_stn_head.bin, for
#                majestic to run in float (stn_xm.py)
#   lpr_rec      whole, the streams joined along the channels, uneven
#                strides as strided slices, the 1x13 convolutions as 1x1
#                ones over moved copies (rec_xm.py)
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
wheels=$(readlink -f "$1") out=$(readlink -f "$2")
source "$src/scripts/xmtvmc-env.sh" "$wheels"
py() { "$venv/bin/python" "$@"; }
xmtvmc() { setarch "$(uname -m)" -R "$venv/bin/xmtvmc" "$@"; }

py "$src/scripts/rec_xm.py" "$out/onnx/lpr_rec.onnx" "$out/onnx/lpr_rec_xm.onnx"
py "$src/scripts/stn_xm.py" "$out/onnx/lpr_stn.onnx" "$out/onnx/lpr_stn_xm.onnx" "$out/lpr_stn_head.bin"
py "$src/scripts/lpr_raw.py" "$out/lpr/cal" "$out/lpr/raw/cal"
py "$src/scripts/lpr_raw.py" "$out/lpr/eval" "$out/lpr/raw/eval"
# Not every calibration plate: XMTVMC's calibrator holds every intermediate
# tensor of every sample at once (calibrate_chunk_by changes nothing), so
# memory goes with the count, and a GitHub runner has 16 GB. v8's spotter on
# 200 of the 300 windows peaked at 12.3 GB (300: 18.8) and found 182 of
# FP32's 194 (300: 184); lpr-spotter-v13b on the same 200 at 14.0 GB, 202 of
# 218. The recognizer takes the whole crop, three streams of a half's size,
# so the first 80 plates: 11.8 GB, and it reads 188 of the 199 FP32 reads
# right the same (189 with v9's six outputs) (v8's half on 120 plates' halves, 11 GB: 95 of 103). The
# detectors already need 11 GB there.
mkdir -p "$out/lpr/raw/cal/spot200" "$out/lpr/raw/cal/rec80"
ls "$out/lpr/raw/cal/spot"/*.nv21 | sort | head -200 | xargs cp -t "$out/lpr/raw/cal/spot200"
ls "$out/lpr/raw/cal/rec"/*.rgb | sort | head -80 | xargs cp -t "$out/lpr/raw/cal/rec80"

# name  onnx  H  W  input_format  mean  scale  raw set  calibrated on  extension  output floor
while read -r name onnx h w fmt mean std set cal ext floor; do
	work=$out/work/$name && rm -rf "${work:?}" && mkdir -p "$work" && cd "$work"
	cat > cfg.yaml <<-Y
	input_shape:
	  image: [1, 3, $h, $w]
	input_normalize:
	  image:
	    - [$mean, $mean, $mean]
	    - [$std, $std, $std]
	input_layout: NCHW
	input_format: $fmt
	input_dtype: uint8
	model_format: RGB
	quantize:
	  calibrate_mode: xm_kl_divergence_input
	  weight_scale: xm_kl_divergence_weight
	  do_hBC: True
	  do_SQuant: True
	  calibrate_chunk_by: 32
	compile:
	  group_partition: True
	  memory_mode: 0
	Y
	# The outputs keep their observed range, the spotter's objectness at
	# least to a logit of 8 (patches/_calibrate.patch, compile.sh).
	export XM_CALIB_OUTPUT_MINMAX=$floor
	cp "$out/onnx/$onnx.onnx" $name.onnx
	echo "== $name: import, quantize, compile"
	xmtvmc import --framework onnx-float --model $name.onnx --config-file cfg.yaml > log.txt 2>&1
	xmtvmc quantize --model $name.json --weight $name.params \
		--calibrate-dataset "$out/lpr/raw/cal/$cal" --config-file cfg.yaml >> log.txt 2>&1
	xmtvmc compile --model $name.qnn.json --weight $name.qnn.params \
		--target xmnpu_npu --config-file cfg.yaml >> log.txt 2>&1
	first=
	for f in $(ls "$out/lpr/raw/eval/$set"/*.$ext | head -3); do
		id=$(basename "$f" .$ext)
		first=${first:-$f}
		echo "== $name: C-model on $id"
		xmtvmc run --lib $name.qnn.xmnpu_npu.so --params $name.qnn.xmnpu_npu.so.params \
			--target xmnpu_npu --input-data "$f" --config-file cfg.yaml >> log.txt 2>&1
		mkdir -p eval/$id && mv "$id.$ext.xmnpu_npu.npy" eval/$id/outputs.npy
		unzip -qo -d eval/$id $name.qnn.xmnpu_npu.zip 'input_data*'
	done
	unzip -qo -p $name.qnn.xmnpu_npu.zip neuron_network.xmm > a.xmm
	xmtvmc compile --model $name.qnn.json --weight $name.qnn.params \
		--target xmnpu_x86 --config-file cfg.yaml >> log.txt 2>&1
	cp $name.qnn.xmnpu_x86.so "$out/$name.x86.so"
	cp $name.qnn.xmnpu_x86.so.params "$out/$name.x86.so.params"
	echo "== $name: second build, for the host-pointer fields"
	mkdir -p aslr && (cd aslr && cp ../cfg.yaml ../$name.qnn.json ../$name.qnn.params . &&
		"$venv/bin/xmtvmc" compile --model $name.qnn.json --weight $name.qnn.params \
			--target xmnpu_npu --config-file cfg.yaml > log.txt 2>&1 &&
		"$venv/bin/xmtvmc" run --lib $name.qnn.xmnpu_npu.so \
			--params $name.qnn.xmnpu_npu.so.params --target xmnpu_npu \
			--input-data "$first" --config-file cfg.yaml >> log.txt 2>&1 &&
		unzip -qo -p $name.qnn.xmnpu_npu.zip neuron_network.xmm > ../b.xmm)
	py "$src/scripts/sanitize.py" a.xmm b.xmm "$out/$name.xmm"
done <<-M
	lpr_spotter  lpr_spotter  256 416 NV21_BT709_FULL 0   1   spot spot200 nv21 8
	lpr_stn      lpr_stn_xm   70  130 RGB             128 128 stn  stn     rgb  0.000001
	lpr_rec      lpr_rec_xm   64  128 RGB             128 128 rec  rec80   rgb  0.000001
M

cd "$out"
py "$src/scripts/sim_lpr.py" "$out" spot-stn
py "$src/scripts/lpr_eval.py" rects "$out"
py "$src/scripts/sim_lpr.py" "$out" rec
py "$src/scripts/lpr_eval.py" report "$out"
