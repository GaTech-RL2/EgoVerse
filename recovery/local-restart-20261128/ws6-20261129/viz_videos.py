"""Side-by-side robot comparison videos: Sep 7 | fix1124-repro | fix1124-repro + base smoothing | egocentric.

usage: python viz_videos.py <sep07_out_dir> <fix_out_dir> <vrs_dir> <viz_dir> TAKE [TAKE ...]
Renders render_four_panel.py (worktree) once per version with ONE shared camera (the BS render's automatic
camera is reused for the other two via --cam_azimuth/--cam_distance/--cam_lookat), crops the robot panel of
each and the egocentric panel, and writes <viz_dir>/take<NN>.mp4 (H.264, yuv420p) + take<NN>.jpg (poster).
Runs in the rby1 env (needs SEW_REPO = the fix1124-repro worktree); 512 px RGB is extracted with ARIA_PY.
"""
import os
import re
import subprocess
import sys

import cv2
import imageio.v2 as iio
import numpy as np

S = 360
ZOOM = 0.72                       # camera distance = ZOOM x the renderer's automatic distance (min 2.8 m)
G = "download_all_1126"
WT = os.environ.get("SEW_REPO", "/media/czhang883/PORTABLE_SSD/warp_extension_ws/SEW-aria-fix1124repro")
AE = os.path.join(WT, "projects/xhand_teleop/aria_egoposer")
ARIA_PY = os.environ.get("ARIA_PY", "/home/czhang883/miniconda3/envs/aria2/bin/python")
RBY1_PY = sys.executable
LABELS = ("Sep 7 pipeline", "fix1124-repro", "fix1124-repro + base smoothing", "Egocentric view")


def sh(cmd, env):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])}... failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def link(src, dst_dir):
    dst = os.path.join(dst_dir, os.path.basename(src))
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def main():
    s7_dir, fx_dir, vrs_dir, V = sys.argv[1:5]
    takes = [int(t) for t in sys.argv[5:]]
    man = {}
    for line in open(os.path.join(fx_dir, "tag_manifest.tsv")):
        t, _, vrs, st = line.rstrip("\n").split("\t"); man[t] = vrs
    for sub in ("rgb512", "sep07", "fix"):
        os.makedirs(os.path.join(V, "work", sub), exist_ok=True)
    W = {k: os.path.join(V, "work", k) for k in ("rgb512", "sep07", "fix")}
    env = dict(os.environ, SEW_REPO=WT, MUJOCO_GL="egl")
    for k in takes:
        tag = f"{G}_{k}"
        vrs = os.path.join(vrs_dir, man[tag])
        # 512 px RGB (identical for every version: same VRS, same 60 Hz grid)
        link(os.path.join(s7_dir, "work", f"{tag}_aria60.npz"), W["rgb512"])
        rgb = os.path.join(W["rgb512"], f"{tag}_rgb512.npz")
        if not os.path.exists(rgb):
            sh([ARIA_PY, os.path.join(AE, "extract_aria_rgb.py"), "--vrs", vrs, "--tag", tag, "--res", "512"],
               dict(env, ARIA_ARTIFACTS=W["rgb512"]))
        for ver, d in (("sep07", s7_dir), ("fix", fx_dir)):
            for f in (f"{tag}_aria60.npz", f"{tag}_smpl.npz"):
                link(os.path.join(d, "work", f), W[ver])
            link(rgb, W[ver])
        jobs = [("bs", W["fix"], os.path.join(fx_dir, f"{G}_bs_firm.hdf5")),
                ("fix", W["fix"], os.path.join(fx_dir, f"{G}_firm.hdf5")),
                ("sep07", W["sep07"], os.path.join(s7_dir, f"{G}_firm.hdf5"))]
        # one shared camera: the BS render's automatic one (from a cheap preview), moved in to ZOOM x distance
        log = sh([RBY1_PY, os.path.join(AE, "render_four_panel.py"), "--tag", tag, "--hdf5", jobs[0][2],
                  "--size", str(S), "--no_text", "--preview_frame", "0"], dict(env, ARIA_ARTIFACTS=W["fix"]))
        os.remove(os.path.join(W["fix"], f"{tag}_fourpanel_preview.png"))
        m = re.search(r"camera: lookat \(([-\d.]+),([-\d.]+),[-\d.]+\) dist ([-\d.]+) azim ([-\d.]+)", log)
        dist = max(2.8, ZOOM * float(m.group(3)))
        cam = ["--cam_lookat", m.group(1), m.group(2), "--cam_distance", f"{dist:.2f}", "--cam_azimuth", m.group(4)]
        vids = {}
        for ver, wdir, h5 in jobs:
            out = os.path.join(V, "work", f"{tag}_{ver}.mp4")
            sh([RBY1_PY, os.path.join(AE, "render_four_panel.py"), "--tag", tag, "--hdf5", h5,
                "--size", str(S), "--no_text", "--out", out] + cam, dict(env, ARIA_ARTIFACTS=wdir))
            vids[ver] = iio.mimread(out, memtest=False)
        n = min(len(v) for v in vids.values())
        hdr = 44
        frames = []
        for i in range(n):
            robots = [vids[v][i][:, 2 * S:3 * S] for v in ("sep07", "fix", "bs")]
            ego = vids["bs"][i][:, 3 * S:]
            ego = cv2.resize(ego, (S, S)) if ego.shape[:2] != (S, S) else ego
            row = np.hstack(robots + [ego])
            bar = np.full((hdr, row.shape[1], 3), 255, np.uint8)
            for j, lab in enumerate(LABELS):
                sz = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
                cv2.putText(bar, lab, (j * S + (S - sz) // 2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
            fr = np.vstack([bar, row])
            t = i * 2 / 60.0
            cv2.putText(fr, f"take {k}   t = {t:5.2f} s", (10, fr.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (90, 90, 90), 1, cv2.LINE_AA)
            for j in range(1, 4):                      # 2 px separators between panels
                fr[hdr:, j * S - 1:j * S + 1] = 225
            frames.append(fr)
        mp4 = os.path.join(V, f"take{k:02d}.mp4")
        wr = iio.get_writer(mp4, fps=30, codec="libx264", quality=None, pixelformat="yuv420p",
                            output_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"],
                            macro_block_size=8)
        for fr in frames:
            wr.append_data(fr)
        wr.close()
        cv2.imwrite(os.path.join(V, f"take{k:02d}.jpg"), cv2.cvtColor(frames[min(len(frames) - 1, int(7.0 * 30))], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"take {k}: {mp4} {frames[0].shape[1]}x{frames[0].shape[0]} {n} frames, "
              f"{os.path.getsize(mp4) / 1e6:.1f} MB; camera {' '.join(cam)}", flush=True)


if __name__ == "__main__":
    main()
