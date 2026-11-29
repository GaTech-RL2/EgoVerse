#!/usr/bin/env bash
# Reproduce the Sep 7 Aria -> EgoPoser -> WARP -> HDF5 run on the 72 open-fridge recordings (2026-11-26).
#
# usage: run_fridge_sep07.sh <VRS_DIR> <OUT_DIR>
# env:   SEW_REPO      checkout of kczttm/SEW-Geometric-Teleop @ proj_func_retarget/aria_perception_pipeline
#        ARIA_PY, EGOPOSER_PY, RBY1_PY, EGOPOSER_ROOT   (see HANDOFF.md sections 2-3)
#        NJOBS (default 8), VIDEO=1 to also render one 4-panel mp4 (extracts 512 px RGB for every take)
# Steps: verify checksums -> vrs_to_all.sh --firm (preflight first; resumable) -> stage-A QC table.
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,9p "$0"; exit 1; }
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
VRS_DIR=$(readlink -f "$1"); OUT=$(readlink -m "$2")
: "${SEW_REPO:?set SEW_REPO}" "${ARIA_PY:?set ARIA_PY}" "${EGOPOSER_PY:?set EGOPOSER_PY}"
: "${RBY1_PY:?set RBY1_PY}" "${EGOPOSER_ROOT:?set EGOPOSER_ROOT}"
export SEW_REPO ARIA_PY EGOPOSER_PY RBY1_PY EGOPOSER_ROOT MUJOCO_GL=${MUJOCO_GL:-egl}

echo "== 1/3 checksums ($VRS_DIR)"
(cd "$VRS_DIR" && sha256sum -c --quiet "$HERE/../inventory/chuye-download_all_1126.sha256")
echo "   all $(wc -l < "$HERE/../inventory/chuye-download_all_1126.sha256") recordings match"

echo "== 2/3 pipeline"
extra=(--firm); [ "${VIDEO:-0}" = 1 ] && extra+=(--video)
bash "$SEW_REPO/projects/xhand_teleop/aria_egoposer/vrs_to_all.sh" "$VRS_DIR" "$OUT" \
     --njobs "${NJOBS:-8}" --name fridge_open_1126_sep07 "${extra[@]}"

echo "== 3/3 stage-A QC"
awk -F'\t' '{print $1"\t"$3}' "$OUT/_manifest.tsv" > "$OUT/_qc_manifest.tsv"
"$ARIA_PY" -I "$HERE/qc_stageA.py" "$OUT/_qc_manifest.tsv" "$OUT/work" "$OUT/stageA_qc.tsv"
echo "tag_manifest: $(grep -c $'\tok$' "$OUT/tag_manifest.tsv" || true) ok of $(wc -l < "$OUT/tag_manifest.tsv")"
ls -la "$OUT"/*.hdf5
