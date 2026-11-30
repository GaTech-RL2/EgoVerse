"""On-device replacement for mps_adapter.poses_and_correspondences (ws6 rebuild, 2026-11-29; new collections use no MPS).

Same signature and return contract as the recovered mps_adapter.py (EgoVerse recovery/snapshots/cloth-new2-preprocess-20261121
/scripts/mps_adapter.py), which reads MPS closed-loop poses and MPS device-frame wrists. Here both come from the glasses:
  poses: T_world_device per row from the on-device VIO (371-3) as resampled by stage A (aria_vrs_reader.py --head cpf stores
         dev_R / dev_p on its 60 Hz grid), interpolated at the row timestamps (slerp + linear position).
  hands: on-device hand tracking (371-1) wrist positions, already lifted to the same VIO world by stage A
         (left_wrist_p / right_wrist_p), at the nearest grid frame.
  correspondences: every 4th row, (world wrist, robot eef origin) for both hands -> the builder's Kabsch fit (unchanged recipe).
The MPS adapter's strictness is kept: every selected row must have both hands tracked (left_valid / right_valid).
`root` is the stage-A npz of the take (<work>/<tag>_aria60.npz) instead of an MPS folder.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def poses_and_correspondences(root, ts, eefR, eefL):
    a = np.load(root)
    g = a["ts"].astype(np.float64)                      # stage-A grid, microseconds (DEVICE_TIME)
    qts = np.asarray(ts, np.float64) / 1000.0           # row timestamps ns -> us
    assert np.all(np.diff(g) > 0) and qts.min() >= g[0] - 1 and qts.max() <= g[-1] + 1, "rows outside the VIO grid"
    j = np.clip(np.searchsorted(g, qts), 1, len(g) - 1)
    assert (g[j] - g[j - 1]).max() <= 34000, "VIO grid gap"
    q = np.clip(qts, g[0], g[-1])
    R = Slerp(g, Rotation.from_matrix(a["dev_R"]))(q).as_matrix()
    p = np.column_stack([np.interp(q, g, a["dev_p"][:, k]) for k in range(3)])
    poses = np.broadcast_to(np.eye(4), (len(ts), 4, 4)).copy(); poses[:, :3, :3] = R; poses[:, :3, 3] = p
    near = np.where(np.abs(g[j] - qts) < np.abs(g[j - 1] - qts), j, j - 1)
    gap = np.abs(g[near] - qts)
    assert gap.max() <= 34000, "hand gap"
    X, Y, valid = [], [], {}
    for side, eef in (("right", eefR), ("left", eefL)):
        wrist = a[f"{side}_wrist_p"][near]
        v = a[f"{side}_valid"][near].astype(bool) & np.isfinite(wrist).all(1)
        valid[side] = int(v.sum())
        assert v.all(), "Selected window has invalid " + side + " hand"
        for r in range(0, len(ts), 4):
            X.append(wrist[r]); Y.append(eef[r, :3, 3])
    assert np.isfinite(poses).all()
    return poses, X, Y, dict(source="on-device VIO device pose (371-3) and on-device hand-tracking wrists (371-1) via stage A",
                             rows=len(ts), correspondences=len(X), valid_hand_rows=valid,
                             max_nearest_hand_gap_us=float(gap.max()), max_pose_bracket_gap_us=float((g[j] - g[j - 1]).max()))
