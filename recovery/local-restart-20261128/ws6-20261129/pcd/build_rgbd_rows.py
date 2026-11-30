"""RGB-D rows for the hd2 cloud builder (ws6 rebuild, 2026-11-29; the Skynet "human_rgbd" stage was lost).

For every row of a retarget HDF5 (60 Hz, obs/aria_ts = Aria DEVICE_TIME ns) this writes, in the RECTIFIED slam-front-left
camera of run_fast_stereo_depth_to_npy.py (scanline-rectified pair, linear model, 512x512, focal x1.25):
    obs/aria_depth (224, 224) float32 metres  = the nearest Fast-FoundationStereo depth frame (<= 17 ms), nearest-pixel resized
    obs/aria_image (224, 224, 3) uint8        = colour of each depth pixel from the RGB camera frame nearest in time; the
                                                 head motion between the depth and RGB capture times is removed with the VIO
                                                 device poses (stage-A npz dev_R / dev_p). No colour -> 0 (the builder greys it).
    attrs source_rect_K224 (3x3)               = intrinsics of the 224 grid (pixel-centre correct)
Same geometry as real_dp3c_tri_gz_vis_hd2.py rect_T: T_device_rect = T_device_left @ [R_left_rect].
One shard per demo: <out>/shard_<demo>.hdf5 with data/<demo>/... (the builder merges shard_*.hdf5 into TOY_MRG).

usage: python build_rgbd_rows.py <retarget.hdf5> <tag_manifest.tsv> <vrs_dir> <depth_dir> <work_dir> <out_dir> [--workers 6] [--demos demo_0 ...]
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import h5py
import numpy as np

A2 = os.environ.get("ARIA_GEN2_SCRIPTS", "/media/czhang883/PORTABLE_SSD/warp_extension_ws/aria_gen2_scripts")
sys.path.insert(0, A2)
N224, N512, FOCAL_SCALE = 224, 512, 1.25
RGB_LIN, RGB_F = 768, 380.0              # undistorted RGB used for colour lookup (pinhole, 768^2)
MAX_DEPTH_DT_NS, MAX_RGB_DT_NS = 17_000_000, 40_000_000


def rect_geometry(dp):
    from src.utils.stereo_utils import create_scanline_rectified_cameras, fisheye_to_linear_calib
    dc = dp.get_device_calibration()
    lc, rc = dc.get_camera_calib("slam-front-left"), dc.get_camera_calib("slam-front-right")
    Tl, Tr = lc.get_transform_device_camera().inverse(), rc.get_transform_device_camera().inverse()
    lin = fisheye_to_linear_calib(lc, FOCAL_SCALE, N512, N512)
    fx, fy, cx, cy = [float(v) for v in lin.get_projection_params()[:4]]
    Rl, _ = create_scanline_rectified_cameras(Tl, Tr)
    T_dev_left = np.asarray(lc.get_transform_device_camera().to_matrix(), float)
    T_dev_rect = T_dev_left.copy(); T_dev_rect[:3, :3] = T_dev_left[:3, :3] @ np.asarray(Rl.to_matrix(), float)
    s = N224 / N512                        # pixel-centre exact: x224 = (x512 + 0.5) * s - 0.5
    K224 = np.array([[fx * s, 0, (cx + 0.5) * s - 0.5], [0, fy * s, (cy + 0.5) * s - 0.5], [0, 0, 1.0]])
    return K224, T_dev_rect


def rgb_geometry(dp):
    from projectaria_tools.core.calibration import get_linear_camera_calibration
    rc = dp.get_device_calibration().get_camera_calib("camera-rgb")
    lin = get_linear_camera_calibration(RGB_LIN, RGB_LIN, RGB_F, "camera-rgb", rc.get_transform_device_camera())
    K = np.array([[RGB_F, 0, (RGB_LIN - 1) / 2], [0, RGB_F, (RGB_LIN - 1) / 2], [0, 0, 1.0]])
    pp = lin.get_projection_params(); K[0, 2], K[1, 2] = float(pp[2]), float(pp[3])
    return rc, lin, K, np.asarray(rc.get_transform_device_camera().to_matrix(), float)


class PoseInterp:
    """Device pose (4x4, world <- device) at any time, from the stage-A 60 Hz VIO grid (slerp + linear position)."""
    def __init__(self, grid_us, R, p):
        from scipy.spatial.transform import Rotation, Slerp
        self.g, self.p, self.s = grid_us, p, Slerp(grid_us, Rotation.from_matrix(R))

    def __call__(self, ts_us):
        t = float(np.clip(ts_us, self.g[0], self.g[-1])); T = np.eye(4)
        T[:3, :3] = self.s(t).as_matrix(); T[:3, 3] = [np.interp(t, self.g, self.p[:, k]) for k in range(3)]
        return T


def bilinear(img, u, v):
    """Sample img (H, W, 3) at float pixel coords (u = column, v = row), all inside [0, W-1] x [0, H-1]."""
    u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, img.shape[1] - 1); v1 = np.minimum(v0 + 1, img.shape[0] - 1)
    wu = (u - u0)[:, None]; wv = (v - v0)[:, None]
    c = (img[v0, u0] * (1 - wu) * (1 - wv) + img[v0, u1] * wu * (1 - wv) + img[v1, u0] * (1 - wu) * wv + img[v1, u1] * wu * wv)
    return np.clip(np.round(c), 0, 255).astype(np.uint8)


def one_demo(job):
    h5p, demo, tag, vrs, depth_dir, work, out = job
    dst = os.path.join(out, f"shard_{demo}.hdf5")
    if os.path.exists(dst):
        return demo, "cached"
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.calibration import distort_by_calibration
    with h5py.File(h5p, "r") as f:
        ts = f["data"][demo]["obs/aria_ts"][:].astype(np.int64)
    a = np.load(os.path.join(work, f"{tag}_aria60.npz"))
    grid_us, dR, dpos = a["ts"].astype(float), a["dev_R"], a["dev_p"]
    dfiles = sorted(glob.glob(os.path.join(depth_dir, tag, "*.npy")))
    dts = np.array([int(os.path.basename(x)[:-4]) for x in dfiles], np.int64)
    dp = data_provider.create_vrs_data_provider(vrs)
    K224, T_dev_rect = rect_geometry(dp)
    rc, rlin, Krgb, T_dev_rgb = rgb_geometry(dp)
    from projectaria_tools.core.sensor_data import TimeDomain
    sid = dp.get_stream_id_from_label("camera-rgb")
    rgb_ts = np.asarray(dp.get_timestamps_ns(sid, TimeDomain.DEVICE_TIME), np.int64)   # index order, no decoding
    pose = PoseInterp(grid_us, dR, dpos)
    n = len(ts)
    img_out = np.zeros((n, N224, N224, 3), np.uint8); dep_out = np.zeros((n, N224, N224), np.float32)
    d_used = np.zeros(n, np.int64); c_used = np.zeros(n, np.int64)
    # 224 grid -> 512 source pixel (nearest, pixel-centre exact) and the 224 ray directions in the rect frame
    src = np.clip(np.round((np.arange(N224) + 0.5) * (N512 / N224) - 0.5).astype(int), 0, N512 - 1)
    uu, vv = np.meshgrid(np.arange(N224), np.arange(N224))
    rays = np.stack([(uu - K224[0, 2]) / K224[0, 0], (vv - K224[1, 2]) / K224[1, 1], np.ones_like(uu, float)], -1)
    cache = {}
    for r in range(n):
        j = int(np.argmin(np.abs(dts - ts[r])))
        if abs(dts[j] - ts[r]) > MAX_DEPTH_DT_NS:
            continue
        d512 = np.load(dfiles[j]); d = d512[np.ix_(src, src)].astype(np.float32)
        d[~np.isfinite(d)] = 0; dep_out[r] = d; d_used[r] = dts[j]
        k = int(np.argmin(np.abs(rgb_ts - dts[j])))
        if abs(rgb_ts[k] - dts[j]) > MAX_RGB_DT_NS:
            continue
        if k not in cache:
            if len(cache) > 4:
                cache.pop(next(iter(cache)))
            raw = dp.get_image_data_by_index(sid, k)[0].to_numpy_array()
            cache[k] = np.asarray(distort_by_calibration(raw, rlin, rc))
        und = cache[k]; c_used[r] = rgb_ts[k]
        m = d > 0.05
        P = rays[m] * d[m, None]                                                     # rect frame at depth time
        Td, Tr = pose(dts[j] / 1000.0), pose(rgb_ts[k] / 1000.0)
        T_rgb_rect = np.linalg.inv(T_dev_rgb) @ np.linalg.inv(Tr) @ Td @ T_dev_rect    # rect(t_depth) -> rgb cam(t_rgb)
        Q = P @ T_rgb_rect[:3, :3].T + T_rgb_rect[:3, 3]
        ok = Q[:, 2] > 0.05
        u = Krgb[0, 0] * Q[:, 0] / np.where(ok, Q[:, 2], 1) + Krgb[0, 2]
        v = Krgb[1, 1] * Q[:, 1] / np.where(ok, Q[:, 2], 1) + Krgb[1, 2]
        ok &= (u >= 0) & (u <= RGB_LIN - 1) & (v >= 0) & (v <= RGB_LIN - 1)
        col = np.zeros((len(P), 3), np.uint8)
        if ok.any():
            col[ok] = bilinear(und, u[ok], v[ok])
            col[ok & (col.astype(int).sum(1) == 0)] = 1                                # keep true black distinct from "no colour"
        img_out[r][m] = col
    tmp = dst + ".tmp"
    with h5py.File(tmp, "w") as f:
        g = f.create_group(f"data/{demo}")
        g.create_dataset("obs/aria_image", data=img_out, compression="lzf", chunks=(1, N224, N224, 3))
        g.create_dataset("obs/aria_depth", data=dep_out, compression="lzf", chunks=(1, N224, N224))
        g.create_dataset("obs/depth_ts_ns", data=d_used); g.create_dataset("obs/rgb_ts_ns", data=c_used)
        g.attrs["source_rect_K224"] = K224; g.attrs["T_device_rect"] = T_dev_rect; g.attrs["source_tag"] = tag
        g.attrs["recipe"] = "ws6 rebuild 2026-11-29: FastFS 23-36-37 rect 512 f1.25 -> 224 nearest; RGB colour, VIO motion-compensated"
    os.replace(tmp, dst)
    return demo, f"{n} rows, depth {int((d_used > 0).sum())}, colour {int((c_used > 0).sum())}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5"); ap.add_argument("manifest"); ap.add_argument("vrs_dir"); ap.add_argument("depth_dir")
    ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--demos", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = {}
    for line in open(a.manifest):
        t, _, vrs, *_ = line.rstrip("\n").split("\t"); man[t] = vrs
    with h5py.File(a.h5, "r") as f:
        demos = [(d, f["data"][d].attrs["source_tag"]) for d in f["data"]]
    jobs = [(a.h5, d, str(t), os.path.join(a.vrs_dir, man[str(t)]), a.depth_dir, a.work, a.out)
            for d, t in demos if not a.demos or d in a.demos]
    with ProcessPoolExecutor(a.workers) as ex:
        for demo, msg in ex.map(one_demo, jobs):
            print(demo, msg, flush=True)


if __name__ == "__main__":
    main()
