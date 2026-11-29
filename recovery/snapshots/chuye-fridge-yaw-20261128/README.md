# Fridge yaw-rate evidence — 2026-11-28

Offline analysis on Chuye's home PC; no robot, training or Skynet access. It adds
real per-row yaw statistics to [yaw-findings.md](../robotpc-normalizer-audit-20261126/yaw-findings.md)
(step 3, a physical yaw scale). It does not test rollout causality.

## Input and method

- 72 open-fridge takes recorded 2026-11-26 (glasses `1M0YDC5H8M0282`, 55,549 rows).
  Stage A outputs come from the Sep 7 `aria_vrs_reader.py`: head pose from on-device
  VIO on a 60 Hz grid.
- Heading = yaw of the head's forward axis on the ground plane, unwrapped.
  "BS-style" = zero-phase 2nd-order Butterworth low-pass at 0.5 Hz. This approximates
  the base_fix_1124 rule "base heading = measured head heading (lag-free 0.5 Hz)";
  the exact filter was not recovered.
- Per-row dyaw at 60 Hz rows (`campaign/data.py` asserts `recording_hz == 60`),
  fitted with the `scripts/fit_normalizer.py` rule.
- Files: [yaw_analysis.py](yaw_analysis.py) → [yaw_analysis.json](yaw_analysis.json);
  [yaw_ranges_figure.py](yaw_ranges_figure.py) → [yaw_ranges.png](yaw_ranges.png).

## Results (rad/row; deg/s = rad/row × 57.3 × 60)

| Data | q01 | q99 | min | max | scale | fallback |
|---|---|---|---|---|---|---|
| Fridge head heading, raw | −0.0162 | 0.0114 | −0.0250 | 0.0200 | 0.0138 | no |
| Fridge, BS-style 0.5 Hz | −0.0119 | 0.0089 | −0.0146 | 0.0111 | 0.0104 | no |
| Cart target fit 11-08 (archived) | −0.0094 | 0.0106 | −0.0479 | 0.0421 | 0.0100 | no |
| Source normalizer (inherited) | n/a | n/a | −0.2514 | 0.2947 | 0.2730 | yes |

- The fastest raw head rotation in the 72 takes is 86 deg/s. The source extremes are
  −864 and +1,013 deg/s, and its center (normalized 0) is +74 deg/s.
- Fridge (BS-style) and Cart target scales agree (0.0104 vs 0.0100 rad/row). The
  source scale is 26× larger.
- Under the source normalizer, every fridge BS-style dyaw falls in normalized
  [−0.133, −0.039]. A sustained normalized error of 0.01 is 9.4 deg/s (10.0 deg per
  64 rows) under the source scale and 0.36 deg/s under the fridge fit. The median
  true |64-row turn| is 6.2 deg (p95 29.3, max 44.5).
- Net turn per take (BS-style) is +1.4 ± 7.7 deg: 33 negative and 39 positive. These
  demonstrations have no systematic turning direction.

## Reading

The source extremes are about 10× faster than any head rotation observed here, which
supports treating them as artifacts rather than turns. That remains unverified
without the source arrays. One candidate in the converter: `_compute_base_deltas_from_world_pose`
skips rows with no base pose, and the next valid row absorbs the whole rotation over
the gap. Wrapping is handled (`wrap_to_pi`), and the first row's dyaw is 0.
Head-heading statistics are a proxy for BS base heading, not the released BS arrays.
