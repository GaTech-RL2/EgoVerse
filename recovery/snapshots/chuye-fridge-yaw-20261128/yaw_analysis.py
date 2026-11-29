"""Per-row yaw (dyaw) statistics of the 72 open-fridge takes vs. the inherited source yaw normalizer.

usage: python yaw_analysis.py <stageA_npz_dir> <out_json>

Input: Stage-A outputs (<tag>_aria60.npz from aria_vrs_reader.py, 60 Hz grid, head_R = world<-head, FLU).
Heading = yaw of the head's forward (x) axis on the ground plane, unwrapped.
"bs" = zero-phase 2nd-order Butterworth low-pass at 0.5 Hz of that heading: an approximation of the
base_fix_1124 rule "base heading = measured head heading (lag-free 0.5 Hz)"; the exact filter was not recovered.
Normalizer fit = scripts/fit_normalizer.py rule (q01/q99, min/max fallback when q99-q01 < 5% of max-min).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

HZ = 60.0                      # campaign/data.py asserts recording_hz == 60, horizon 64 rows
H = 64
SOURCE = dict(center=0.021663665771484375, scale=0.2730485796928406,
              min=-0.2513849139213562, max=0.29471123218536377)          # inherited by Cart BS FT
CART_1108 = dict(center=0.0005847476422786713, scale=0.010029194876551628,
                 min=-0.04793645069003105, max=0.042137667536735535)    # Cart target-only fit, 97 rec


def fit(x):
    low, high = np.quantile(x, [.01, .99]); lo, hi = x.min(), x.max()
    sparse = bool((high - low) < .05 * (hi - lo))
    L, Hh = (lo, hi) if sparse else (low, high)
    return dict(center=float((L + Hh) / 2), scale=float((Hh - L) / 2), q01=float(low), q99=float(high),
                min=float(lo), max=float(hi), sparse_fallback=sparse)


def heading(R):
    f = R[:, :, 0]
    return np.unwrap(np.arctan2(f[:, 1], f[:, 0]))


def window_sums(d, h=H):
    c = np.concatenate([[0.0], np.cumsum(d)])
    return c[h:] - c[:-h]


deg = np.rad2deg
b, a = butter(2, 0.5 / (HZ / 2))
files = sorted(glob.glob(f"{sys.argv[1]}/*_aria60.npz"), key=lambda s: int(Path(s).stem.split("_")[-2]))
takes, pooled = [], {"raw": [], "bs": []}
win = {"raw": [], "bs": []}
for f in files:
    z = np.load(f)
    yaw = heading(z["head_R"])
    yaw_bs = filtfilt(b, a, yaw)
    d = {"raw": np.diff(yaw), "bs": np.diff(yaw_bs)}
    for k in d:
        pooled[k].append(d[k]); win[k].append(window_sums(d[k]))
    takes.append(dict(tag=Path(f).stem.replace("_aria60", ""), seconds=round(len(yaw) / HZ, 2),
                      net_turn_deg_bs=round(float(deg(yaw_bs[-1] - yaw_bs[0])), 1),
                      max_rate_deg_s_raw=round(float(deg(np.abs(d["raw"]).max()) * HZ), 1),
                      max_rate_deg_s_bs=round(float(deg(np.abs(d["bs"]).max()) * HZ), 1),
                      max_abs_64row_turn_deg_bs=round(float(deg(np.abs(win["bs"][-1]).max())), 1)))

out = dict(n_takes=len(takes), rows=int(sum(len(x) for x in pooled["raw"])), hz=HZ, horizon_rows=H, per_take=takes)
for k in ("raw", "bs"):
    x = np.concatenate(pooled[k]); w = np.abs(np.concatenate(win[k]))
    st = fit(x)
    st.update(scale_deg_per_row=float(deg(st["scale"])), max_abs_rate_deg_s=float(deg(np.abs(x).max()) * HZ),
              p99_abs_rate_deg_s=float(deg(np.quantile(np.abs(x), .99)) * HZ),
              abs_64row_turn_deg=dict(p50=float(deg(np.quantile(w, .5))), p95=float(deg(np.quantile(w, .95))),
                                      max=float(deg(w.max()))),
              source_scale_over_this=float(SOURCE["scale"] / st["scale"]))
    zs = (x - SOURCE["center"]) / SOURCE["scale"]
    st["normalized_by_source"] = dict(q01=float(np.quantile(zs, .01)), q99=float(np.quantile(zs, .99)),
                                      min=float(zs.min()), max=float(zs.max()),
                                      physical_zero=float(-SOURCE["center"] / SOURCE["scale"]))
    out[k] = st

net = np.array([t["net_turn_deg_bs"] for t in takes])
out["net_turn_bs"] = dict(mean_deg=float(net.mean()), std_deg=float(net.std()), n_cw_negative=int((net < 0).sum()),
                          n_ccw_positive=int((net > 0).sum()))
eps = 0.01
out["sensitivity_eps_0.01_sustained"] = {
    name: dict(deg_per_row=float(deg(eps * s)), deg_per_s=float(deg(eps * s) * HZ), deg_per_64rows=float(deg(eps * s) * H))
    for name, s in [("source", SOURCE["scale"]), ("cart_target_1108", CART_1108["scale"]), ("fridge_bs_fit", out["bs"]["scale"])]}
out["source_extremes_deg_s"] = dict(min=float(deg(SOURCE["min"]) * HZ), max=float(deg(SOURCE["max"]) * HZ),
                                    center=float(deg(SOURCE["center"]) * HZ))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))

r, s = out["raw"], out["bs"]
print(f"{out['n_takes']} takes, {out['rows']} rows @ {HZ:.0f} Hz")
print(f"{'':28s}{'q01':>9s}{'q99':>9s}{'min':>9s}{'max':>9s}{'scale':>9s} fallback  (rad/row)")
for name, st in [("head heading (raw)", r), ("BS-style heading (0.5 Hz)", s)]:
    print(f"{name:28s}{st['q01']:9.4f}{st['q99']:9.4f}{st['min']:9.4f}{st['max']:9.4f}{st['scale']:9.4f} {st['sparse_fallback']}")
print(f"{'source (inherited)':28s}{'?':>9s}{'?':>9s}{SOURCE['min']:9.4f}{SOURCE['max']:9.4f}{SOURCE['scale']:9.4f} True")
print(f"{'cart target 11-08':28s}{-0.0094:9.4f}{0.0106:9.4f}{CART_1108['min']:9.4f}{CART_1108['max']:9.4f}{CART_1108['scale']:9.4f} False")
print(f"\nmax |rate|: raw head {r['max_abs_rate_deg_s']:.0f} deg/s, BS {s['max_abs_rate_deg_s']:.0f} deg/s; p99 raw {r['p99_abs_rate_deg_s']:.0f}, BS {s['p99_abs_rate_deg_s']:.0f} deg/s")
print(f"source extremes = {out['source_extremes_deg_s']['min']:.0f} / +{out['source_extremes_deg_s']['max']:.0f} deg/s; source 'zero' (center) = {out['source_extremes_deg_s']['center']:.0f} deg/s")
print(f"source scale / fridge-BS scale = {s['source_scale_over_this']:.0f}x  (raw head: {r['source_scale_over_this']:.0f}x)")
nb = s["normalized_by_source"]
print(f"fridge BS dyaw under the source normalizer: q01..q99 = {nb['q01']:.3f}..{nb['q99']:.3f}, min..max = {nb['min']:.3f}..{nb['max']:.3f} (physical 0 -> {nb['physical_zero']:.3f})")
print(f"|64-row turn| BS: p50 {s['abs_64row_turn_deg']['p50']:.1f}, p95 {s['abs_64row_turn_deg']['p95']:.1f}, max {s['abs_64row_turn_deg']['max']:.1f} deg")
for k, v in out["sensitivity_eps_0.01_sustained"].items():
    print(f"normalized bias 0.01 under {k:17s}: {v['deg_per_s']:6.2f} deg/s, {v['deg_per_64rows']:6.2f} deg per 64-row chunk")
n2 = out["net_turn_bs"]
print(f"net turn per take (BS): mean {n2['mean_deg']:.1f} +- {n2['std_deg']:.1f} deg; negative(CW) {n2['n_cw_negative']}, positive(CCW) {n2['n_ccw_positive']}")
