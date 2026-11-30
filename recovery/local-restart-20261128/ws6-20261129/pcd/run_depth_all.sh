#!/usr/bin/env bash
# Fast-FoundationStereo depth for every fridge take (on-device data; sensor-only, independent of the retarget).
# usage: run_depth_all.sh <WORKER> <NWORKERS>     (takes k with (k-1) % NWORKERS == WORKER)
# Output: pcd/depth/<tag>/<left_capture_ts_ns>.npy  (512x512 float32 metres, rectified slam-front-left, focal x1.25),
#         pcd/depth/<tag>/DONE when the take finished.
set -uo pipefail
W=$1; N=$2
ROOT=/media/czhang883/PORTABLE_SSD/warp_extension_ws
FS=$ROOT/third_party/Fast-FoundationStereo
CKPT=$FS/weights/weights/23-36-37/model_best_bp2_serialize.pth
A2=$ROOT/aria_gen2_scripts            # Chuye's clone; the driver is identical on main and rby_mobile_manip
OUT=$ROOT/fix1124repro_ws6/pcd/depth
MAN=$ROOT/sep07_ws6/sep07_fridge_open_1126/tag_manifest.tsv
VRSD=$ROOT/download_all_1126
mkdir -p "$OUT"
while IFS=$'\t' read -r tag group vrs status; do
  k=${tag##*_}; [ $(( (k - 1) % N )) -eq "$W" ] || continue
  d=$OUT/$tag; [ -f "$d/DONE" ] && { echo "[$tag] cached"; continue; }
  mkdir -p "$d"; t0=$(date +%s)
  ( cd "$A2" && "$FS/.venv/bin/python" src/run_fast_stereo_depth_to_npy.py --vrs "$VRSD/$vrs" --fs-home "$FS" --ckpt "$CKPT" \
      --output-dir "$d" --frame-step 1 --output-width 512 --output-height 512 --focal-scale 1.25 --valid-iters 8 --max-disp 192 ) \
      > "$d.log" 2>&1 && { echo "$(ls "$d" | wc -l) frames $(( $(date +%s) - t0 )) s" > "$d/DONE"; echo "[$tag] $(cat "$d/DONE")"; } \
      || echo "[$tag] FAILED (see $d.log)"
done < "$MAN"
