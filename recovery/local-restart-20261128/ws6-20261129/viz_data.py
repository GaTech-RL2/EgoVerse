"""Collect per-take numbers + downsampled base paths / headings for the comparison page.

usage: python viz_data.py <sep07_out_dir> <fix_out_dir> <out.json>
  sep07_out_dir: run_fridge_sep07.sh output (download_all_1126_firm.hdf5, work/)
  fix_out_dir:   vrs_to_all.sh --fix1124 output (download_all_1126_firm.hdf5, download_all_1126_bs_firm.hdf5,
                 gate_basefix_*.json, trim_report_*.json, logs/basefix-checks_*.jsonl, work/)
Paths are in the solver world (frame-0 shoulder heading), each aligned at its own start: the BS file's
robot_base_pose is relative to ITS initial heading, so it is rotated back by base_yaw0_world_rad.
"""
import json
import os
import sys

import h5py
import numpy as np

G = "download_all_1126"
DS = 6                                   # 60 Hz -> 10 Hz for plotted series


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rz2(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s], [s, c]])


def demos(path):
    out = {}
    with h5py.File(path, "r") as f:
        for dk in f["data"]:
            g = f["data"][dk]
            tag = g.attrs["source_tag"]; tag = tag.decode() if isinstance(tag, bytes) else str(tag)
            bp = g["obs/robot_base_pose"][:].astype(float)
            out[tag] = dict(bp=bp, yaw0=float(g.attrs.get("base_yaw0_world_rad", 0.0)), n=len(bp),
                            ts=g["obs/robot_ts"][:].astype(float))
    return out


def world_path(d):
    xy = d["bp"][:, :2] - d["bp"][0, :2]
    return xy @ rz2(d["yaw0"]).T


def path_len(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def shoulder_yaw(P):
    yv = P[:, 16] - P[:, 17]; yv /= np.linalg.norm(yv, axis=1, keepdims=True)
    tv = (P[:, 16] + P[:, 17]) / 2 - P[:, 6]
    xv = np.cross(-tv, yv); xv /= np.linalg.norm(xv, axis=1, keepdims=True)
    rb = np.stack([xv, yv, np.cross(xv, yv)], axis=2); u, _, vt = np.linalg.svd(rb); rb = u @ vt
    return np.arctan2(rb[:, 1, 0], rb[:, 0, 0])


def main():
    s7_dir, fx_dir, out = sys.argv[1:4]
    s7 = demos(os.path.join(s7_dir, f"{G}_firm.hdf5"))
    fx = demos(os.path.join(fx_dir, f"{G}_firm.hdf5"))
    bs = demos(os.path.join(fx_dir, f"{G}_bs_firm.hdf5"))
    gate = json.load(open(os.path.join(fx_dir, f"gate_basefix_{G}.json")))
    gate_by_tag = {v["tag"]: v for v in gate["demos"].values()}
    trim = {r["tag"]: r for r in json.load(open(os.path.join(fx_dir, f"trim_report_{G}.json")))["demos"]}
    bslog = {}
    for line in open(os.path.join(fx_dir, "logs", f"basefix-checks_{G}.jsonl")):
        d = json.loads(line); bslog[d["tag"]] = d
    man = {}
    for line in open(os.path.join(fx_dir, "tag_manifest.tsv")):
        t, _, vrs, st = line.rstrip("\n").split("\t"); man[t] = dict(vrs=vrs, status=st)

    takes = []
    for tag in sorted(man, key=lambda t: int(t.rsplit("_", 1)[1])):
        k = int(tag.rsplit("_", 1)[1])
        rec = dict(take=k, tag=tag, vrs=man[tag]["vrs"], status=man[tag]["status"])
        if tag in s7:
            rec["frames_sep07"] = s7[tag]["n"]; rec["path_sep07"] = round(path_len(world_path(s7[tag])), 3)
        if tag in fx and tag in bs:
            pf, pb = world_path(fx[tag]), world_path(bs[tag])
            rec.update(frames_fix=fx[tag]["n"], path_fix=round(path_len(pf), 3), path_bs=round(path_len(pb), 3))
            tr = trim.get(tag, {})
            rec["strict_cut_frames"] = int(max(0, tr.get("trim_end", 0) - tr.get("strict_end", tr.get("trim_end", 0))))
            gt = gate_by_tag.get(tag, {})
            rec["hand_p999_mm"] = [round(gt["hand_left_world_disp"]["p999_cm"] * 10, 4),
                                   round(gt["hand_right_world_disp"]["p999_cm"] * 10, 4)] if gt.get("hand_left_world_disp") else None
            rec["fk_frames_gt20mm"] = max(gt["fk_bs"][s]["frames_gt20mm"] for s in ("left", "right")) if gt.get("fk_bs") else None
            rec["gate"] = "pass" if gt and not gt.get("fails") else ("fail" if gt else "n/a")
            b = bslog.get(tag, {})
            rec["yaw_change_max_deg"] = round(b.get("yaw_change_max_deg", float("nan")), 1)
            rec["walking_frac"] = round(b.get("walking_frac", float("nan")), 2)
            # measured-wrist shift: EgoPoser wrist vs tracked wrist (landmark 5), mean over frames, fix work dir
            sm = np.load(os.path.join(fx_dir, "work", f"{tag}_smpl.npz"))
            P = sm["positions"]
            rec["wrist_shift_mm"] = [round(float(np.linalg.norm(P[:, 20] - sm["left_landmarks"][:, 5], axis=1).mean() * 1000), 1),
                                     round(float(np.linalg.norm(P[:, 21] - sm["right_landmarks"][:, 5], axis=1).mean() * 1000), 1)]
            # series for the page (10 Hz): base paths + headings (solver world, frame-0 shoulder heading)
            ser = dict(fix=np.round(pf[::DS], 3).tolist(), bs=np.round(pb[::DS], 3).tolist())
            if tag in s7:
                ser["sep07"] = np.round(world_path(s7[tag])[::DS], 3).tolist()
            n = fx[tag]["n"]
            yaw_fix = fx[tag]["bp"][:, 2]
            yaw_bs = bs[tag]["bp"][:, 2] + bs[tag]["yaw0"]
            a = np.load(os.path.join(fx_dir, "work", f"{tag}_aria60.npz"))
            gf = np.clip(np.round(fx[tag]["ts"] * 60).astype(int), 0, len(a["head_R"]) - 1)
            yh = np.arctan2(a["head_R"][gf, 1, 0], a["head_R"][gf, 0, 0])
            ys = shoulder_yaw(P[np.clip(gf, 0, len(P) - 1)])
            d = wrap(yaw_fix - ys); off = float(np.arctan2(np.sin(d).mean(), np.cos(d).mean()))
            head = np.unwrap(yaw_fix + wrap(yh + off - yaw_fix))
            hd = dict(t=np.round(np.arange(n)[::DS] / 60.0, 2).tolist(),
                      fix=np.round(np.degrees(yaw_fix[::DS]), 2).tolist(),
                      bs=np.round(np.degrees(np.unwrap(yaw_bs)[::DS]), 2).tolist(),
                      head=np.round(np.degrees(head[::DS]), 2).tolist())
            if tag in s7:
                hd["sep07"] = np.round(np.degrees(s7[tag]["bp"][::DS, 2]), 2).tolist()
            rec["series"] = dict(path=ser, heading=hd)
        takes.append(rec)

    ok = [t for t in takes if "path_bs" in t]
    red = [100 * (t["path_bs"] / t["path_sep07"] - 1) for t in ok if t.get("path_sep07")]
    hand = [max(t["hand_p999_mm"]) for t in ok if t.get("hand_p999_mm")]
    summary = dict(n_recordings=len(takes), n_ok=sum(t["status"] == "ok" for t in takes),
                   n_gate_pass=sum(t.get("gate") == "pass" for t in ok), n_built=len(ok),
                   path_change_median_pct=round(float(np.median(red)), 1) if red else None,
                   path_change_range_pct=[round(float(min(red)), 1), round(float(max(red)), 1)] if red else None,
                   hand_p999_max_mm=round(float(max(hand)), 3) if hand else None,
                   frames_sep07=int(sum(t.get("frames_sep07", 0) for t in takes)),
                   frames_fix=int(sum(t.get("frames_fix", 0) for t in ok)),
                   strict_cut_takes=int(sum(t.get("strict_cut_frames", 0) > 0 for t in ok)),
                   wrist_shift_mean_mm=[round(float(np.mean([t["wrist_shift_mm"][i] for t in ok])), 1) for i in (0, 1)] if ok else None,
                   yaw_change_median_deg=round(float(np.median([t["yaw_change_max_deg"] for t in ok])), 1) if ok else None,
                   gate_criteria=gate["criteria"])
    with open(out, "w") as f:
        json.dump(dict(summary=summary, takes=takes), f, separators=(",", ":"))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out} ({os.path.getsize(out) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
