"""Export the glasses' on-device eye gaze (stream 373-1) per take, in the MPS general_eye_gaze column layout the hd2 builder reads.

Same extraction as recovery/snapshots/cart-drawer-nola-fix-bs-20261125/drawer_extract.py (ondevice_eye_gaze-v2.csv):
valid combined gaze only; yaw / pitch in CPF radians; combined gaze origin in CPF metres; DEVICE_TIME microseconds.
usage: python export_ondevice_gaze.py <tag_manifest.tsv> <vrs_dir> <out_dir>    -> <out_dir>/<vrs file name>.csv
"""
import csv
import os
import sys

import numpy as np
from projectaria_tools.core import data_provider

man, vrs_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for line in open(man):
    tag, _, vrs, *_ = line.rstrip("\n").split("\t")
    dst = os.path.join(out, vrs + ".csv")
    if os.path.exists(dst):
        continue
    dp = data_provider.create_vrs_data_provider(os.path.join(vrs_dir, vrs))
    sid = dp.get_stream_id_from_label("eyegaze")
    rows, total = [], dp.get_num_data(sid)
    for i in range(total):
        g = dp.get_eye_gaze_data_by_index(sid, i)
        v = np.r_[g.yaw, g.pitch, np.asarray(g.combined_gaze_origin_in_cpf)]
        if g.combined_gaze_valid and np.isfinite(v).all():
            rows.append([int(round(g.tracking_timestamp.total_seconds() * 1e6)), *v])
    with open(dst + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tracking_timestamp_us", "yaw_rads_cpf", "pitch_rads_cpf", "origin_x_cpf", "origin_y_cpf", "origin_z_cpf"])
        w.writerows(rows)
    os.replace(dst + ".tmp", dst)
    ts = np.array([r[0] for r in rows], float)
    rate = len(rows) / ((ts[-1] - ts[0]) / 1e6) if len(rows) > 1 else 0
    print(f"{tag} {vrs}: {len(rows)}/{total} valid gaze samples, {rate:.1f} Hz", flush=True)
