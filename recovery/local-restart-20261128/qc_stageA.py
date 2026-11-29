"""Summarize Stage-A (aria_vrs_reader.py) outputs into a QC table.

usage: python -I qc_stageA.py <manifest.tsv: tag<TAB>vrs> <npz_dir> <out.tsv>
Gate used by the Nov fixed-retarget runner (drawer_retarget.py):
    left_valid.all() and right_valid.all() and duration > 1 s
"""
import sys
from pathlib import Path

import numpy as np


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


man, npz_dir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
rows = []
for line in open(man):
    tag, vrs = line.rstrip("\n").split("\t")
    f = npz_dir / f"{tag}_aria60.npz"
    if not f.exists():
        rows.append([tag, Path(vrs).name, "READER_FAIL"] + [""] * 9)
        continue
    a = np.load(f)
    n, ts = int(a["n"]), a["ts"]
    dur = (ts[-1] - ts[0]) * 1e-6
    hp = a["head_p"]
    walked = float(np.linalg.norm(hp[-1, :2] - hp[0, :2]))
    path = float(np.linalg.norm(np.diff(hp[:, :2], axis=0), axis=1).sum())
    lv, rv = a["left_valid"], a["right_valid"]
    gate = bool(lv.all() and rv.all() and dur > 1.0)
    rows.append([tag, Path(vrs).name, "ok", n, f"{dur:.2f}", f"{lv.mean() * 100:.1f}", f"{rv.mean() * 100:.1f}",
                 f"{longest_run(~lv) / 60:.2f}", f"{longest_run(~rv) / 60:.2f}", f"{walked:.2f}", f"{path:.2f}",
                 "pass" if gate else "FAIL"])

hdr = ["tag", "vrs", "reader", "frames60", "dur_s", "left_valid_pct", "right_valid_pct",
       "left_max_gap_s", "right_max_gap_s", "net_walk_m", "path_m", "nov_gate_both_hands_100pct"]
with open(out, "w") as fh:
    fh.write("\t".join(hdr) + "\n")
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")

ok = [r for r in rows if r[2] == "ok"]
d = np.array([float(r[4]) for r in ok]); lvp = np.array([float(r[5]) for r in ok]); rvp = np.array([float(r[6]) for r in ok])
print(f"recordings {len(rows)}  reader ok {len(ok)}  total {d.sum() / 60:.1f} min  dur {d.min():.1f}-{d.max():.1f}s (median {np.median(d):.1f})")
print(f"left valid  min {lvp.min():.1f}%  median {np.median(lvp):.1f}%   right valid min {rvp.min():.1f}%  median {np.median(rvp):.1f}%")
print(f"Nov gate (both hands valid every frame): {sum(r[-1] == 'pass' for r in ok)}/{len(rows)} pass")
for r in rows:
    if r[2] != "ok" or r[-1] != "pass":
        print("  ", "\t".join(map(str, r)))
print("wrote", out)
