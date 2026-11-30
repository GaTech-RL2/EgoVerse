# Handoff: set up a backup workstation for the fridge hd2 point-cloud policy

State as of 2026-11-29 21:40 EST, from ws6 (rl2-ws6, RTX 3090 24 GB, 16 threads, Ubuntu 20.04). Skynet has been down
since about 2026-11-27, and its NFS mount hangs on ws6. Read [README.md](README.md) for results and
[pcd/](pcd/) for the point-cloud code. Chuye's decisions are in section 5; follow them.

## 0. What exists and what to do first

| Item | State |
|---|---|
| Sep 7 pipeline (baseline) | Reproduced bit-for-bit; all 72 fridge takes done (`sep07_*`) |
| fix1124-repro (lost Nov 24 fixes rebuilt, without the arm fix) | 1.60 m run done (gate 72/72). The **1.63 m run**, which training uses, is running on ws6 |
| hd2 clouds: depth, gaze, RGB-D, builder | Depth and gaze running on ws6. RGB-D and builder tested on take 1 |
| DINOv3 B targets, release, normaliser, crop/body augmentation, 180k training | To do (section 4, steps g–i) |

On a new machine: install section 1–3, copy the payloads (section 2), run `recovery.verify` (12/12), then run section 4
in order. Each stage is resumable.

## 1. Code (repos and commits)

| What | Where | Commit |
|---|---|---|
| This branch (trainer `campaign/`, recovery docs, ws6 code) | `GaTech-RL2/EgoVerse` branch `rby1_local_chendong` | this commit or later |
| Sep 7 pipeline | `kczttm/SEW-Geometric-Teleop` branch `proj_func_retarget/aria_perception_pipeline` | `a3a4c81f` |
| fix1124-repro on top of it | [sew-fix1124-repro.patch](sew-fix1124-repro.patch) (that repo is archived and read-only) | `git checkout a3a4c81f && git am sew-fix1124-repro.patch` |
| aria_gen2_scripts (stereo utils, `export_frames_as_csv.py`) | `GaTech-RL2/aria_gen2_scripts` branch `rby_mobile_manip` | `ca40147` (only 2 of its 60 Skynet commits were pushed; the depth driver is identical on `main`) |
| Fast-FoundationStereo (stereo depth) | `NVlabs/Fast-FoundationStereo` | `476f4249561f7c79ca707326954f9255643412a6` |
| Original hd2 builder, `rgbd.py`, `glitch_scan.py`, DINO extractors, from-scratch `campaign/train.py` | `GaTech-RL2/egoverse-warp-rby1-backup` (robot-laptop code backup): `shared_sources/7731f40788/`, bundle `policy_bundles/basket113_bs_scratch180k/campaign/` | `4ffd86c` |
| Release writer, normaliser fit | this branch: `recovery/snapshots/cloth-new2-preprocess-20261121/scripts/assemble_release.py`, `scripts/fit_normalizer.py` | |
| DINOv3 B-objective handoff (Chendong) | [dinov3-b-objective-handoff/](dinov3-b-objective-handoff/); its trainer files are identical to this branch's | |

## 2. Payloads (not in Git)

| Payload | Size | Get it from | Check |
|---|---|---|---|
| 72 open-fridge VRS, 2026-11-26 | 12.55 GB | ws6 `/media/czhang883/PORTABLE_SSD/warp_extension_ws/download_all_1126/`, or Chuye's Mac `/Users/chuye/aria_gen2_scripts/data/download_all_1126/` | `sha256sum -c ../../inventory/chuye-download_all_1126.sha256` |
| EgoPoser checkpoint + SMPL-H (male `model.npz`) | ~0.3 GB | ws6 `/media/czhang883/PORTABLE_SSD/EgoPoser/` (`model_zoo/egoposer.pth`, `support_data/body_models/smplh/`) | egoposer.pth sha256 `a05f0600…067f` (see [../HANDOFF.md](../HANDOFF.md)). SMPL-H is licence-gated: never commit it |
| Fast-FoundationStereo weights `23-36-37` | 71 MB | public research Drive folder (in [pcd/setup_pcd_env.sh](pcd/setup_pcd_env.sh)) | sha256 in the script |
| DINOv3 ViT-B/16 teacher | 0.35 GB | timm `vit_base_patch16_dinov3.lvd1689m` (HF mirror, not gated) | downloads on first use |
| ws6 outputs (optional, to skip recompute) | depth ~30 GB; retarget ~16 GB per run | ws6 paths in section 8 | |

Copy from ws6, for example:
```bash
rsync -a czhang883@rl2-ws6.cc.gatech.edu:/media/czhang883/PORTABLE_SSD/warp_extension_ws/download_all_1126/ <dst>/download_all_1126/
rsync -a czhang883@rl2-ws6.cc.gatech.edu:/media/czhang883/PORTABLE_SSD/EgoPoser/ <dst>/EgoPoser/
```
From a Mac on the GT VPN, ws6 answers at 130.207.121.45 with `ssh -o ProxyJump=none`.

## 3. Environments

| Env | Used for | Build |
|---|---|---|
| conda `aria2` (py3.12, projectaria-tools 2.1.3, numpy 2.4.6) | stage A reader, RGB | SEW `projects/xhand_teleop/aria_egoposer/envs/aria2.environment.yml` |
| conda `egoposer` (py3.10, torch 2.8 cu128) | stage B EgoPoser | `envs/egoposer.environment.yml` |
| conda `rby1` (py3.10, mujoco 3.6.0, robosuite 1.5.1, numpy 1.26.4, h5py, scipy, pyyaml, mink, quadprog, imageio-ffmpeg) | stages C–G, retarget | `envs/rby1.environment.yml` + the SEW README. On ws6 it holds an editable install of the SEW checkout; the scripts put `SEW_REPO` first on `sys.path`, so a worktree still wins |
| `pcd` uv venv (py3.11, torch 2.6.0+cu124, triton 3.2.0, projectaria-tools 2.1.3, mujoco 3.6.0) | depth, gaze, RGB-D, hd2 clouds | [pcd/setup_pcd_env.sh](pcd/setup_pcd_env.sh), freeze [pcd/pcd-env.lock.txt](pcd/pcd-env.lock.txt) |
| `.venv` in this repo (py3.12, `requirements-local.lock.txt`, torch 2.6.0+cu124) | `python -m recovery.verify` (12/12 on ws6), the campaign trainer | `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-local.lock.txt` |
| `emimic` (route A image policy; not the current plan) | — | see [README.md](README.md) §3 and [emimic-constraints.txt](emimic-constraints.txt) |

Native BF16 needs compute capability ≥ 8.0 (Ampere or newer).

## 4. Stages and commands

`W` is the workspace root (ws6: `/media/czhang883/PORTABLE_SSD/warp_extension_ws`). Every stage is resumable.

**a. Sep 7 baseline (optional):**
`SEW_REPO=… ARIA_PY=… EGOPOSER_PY=… RBY1_PY=… EGOPOSER_ROOT=… bash ../run_fridge_sep07.sh $W/download_all_1126 $W/sep07_ws6/sep07_fridge_open_1126`
(27 min on ws6).

**b. fix1124-repro at 1.63 m, the training input:**
```bash
cd <SEW worktree with the patch> && FIX_HEAD_HEIGHT=1.63 bash projects/xhand_teleop/aria_egoposer/vrs_to_all.sh \
    $W/download_all_1126 $W/fix1124repro_ws6/fix1124repro_fridge_open_1126_h163 --firm --fix1124 --bs_shards 8
```
Output: `download_all_1126{,_bs}{,_firm}.hdf5`, `gate_basefix_*.json`, `trim_report_*.json`, `work/` (stage A npz with
VIO `dev_R`/`dev_p`, wrists, `smpl.npz`). Gate must be 72/72. 27 min alone, longer next to depth.

**c. Stereo depth:** `pcd/run_depth_all.sh <worker> <nworkers>` (paths at the top). Output: `pcd/depth/<tag>/<left_ts_ns>.npy`
(512² float32 m, rectified slam-front-left, focal ×1.25). About 3 min per take per worker; CPU-bound, so run 3 workers.
Take 1: 368 frames at 30 Hz, 91–100% valid.

**d. On-device gaze:** `python -I pcd/export_ondevice_gaze.py <tag_manifest.tsv> $W/download_all_1126 <pcd/gaze>`, giving one CSV
per VRS in the MPS column layout.

**e. RGB-D rows:** use the **original** `rgbd.py` (backup `shared_sources/7731f40788/rgbd.py`, "validated colour<->depth
alignment"). Its only Skynet path is `sys.path` for aria_gen2_scripts; point it at the `rby_mobile_manip` copy.
- Env: `TOY_SRC` = the fixes-only `download_all_1126_firm.hdf5` (h163), `TOY_MAN` = its `tag_manifest.tsv`,
  `TOY_VRSD`, `DEPD` (expects one depth folder per **VRS stem**, so symlink `pcd/depth/<tag>` → `<DEPD>/<vrs stem>`),
  `OUTD`, `SHARD`, `NSHARD`.
- Output: `OUTD/shard_<i>.hdf5`.
- [pcd/build_rgbd_rows.py](pcd/build_rgbd_rows.py) is an independent rebuild written before `rgbd.py` was found. Take 1:
  colour on 85% of valid depth pixels.

**f. hd2 clouds:** [pcd/build_hd2_clouds_ondevice.py](pcd/build_hd2_clouds_ondevice.py), the canonical builder with on-device
inputs. Run with `PYTHONPATH=<pcd>:<EgoVerse root>` (for `ondevice_adapter`, `virtual_view`, `hd_sampling`, `egomimic`):
```bash
ARIA_GEN2_SCRIPTS=<rby_mobile_manip copy> SEW_XML=<SEW>/projects/xhand_teleop/rby1_with_xhand/model_v1.3_xhand_act.xml \
TOY_H5=<h163>/download_all_1126_firm.hdf5 TOY_MAN=<h163>/tag_manifest.tsv TOY_VRSD=$W/download_all_1126 \
TOY_SHARDS=<rgbd OUTD> TOY_MRG=<merged rgbd .hdf5> TOY_OUTD=<clouds dir> TOY_CUTS=<cuts.json> TOY_WORK=<h163>/work \
GAZE_DIR=<pcd/gaze> TOY_HR=0.30 TOY_NEUT=0.30 TOY_LAT=1.0 TOY_GZR=1.0 TOY_ZMAX=2.5 EP_STRIDE=<n> EP_OFF=<i> \
  <pcd env python> pcd/build_hd2_clouds_ondevice.py
```
- Settings are the hd2 launcher's: 0.30 m hand balls and grey zone at the TCP, 1.0 m crops, depth ≤ 2.5 m.
- `cuts.json` is `{"cuts": {"<episode index>": <rows>}}`. Use every row; the HDF5 is already trimmed.
- Clouds come from the **pre-smoothing** file, as in November ("Preserve fixed pre-BS three clouds",
  `bs-pdf-reference-audit.json`). The builder's FK check assumes the frame-0 shoulder heading, which smoothing re-zeroes.
- The builder's own checks must pass: FK certificate (right < 5 mm, left < 20 mm), at least 12 correspondences, the
  grey-zone check, and at least 80% colourful mid-frames.
- Not yet run past take 1.

**g. DINOv3 targets:** `dino_hdf5.py` (handoff or backup) on the **base-smoothed** `download_all_1126_bs_firm.hdf5`
(`obs/aria_image`, 224 fisheye). Gives 16×768 per row; the loader uses row t+10.

**h. Release + normaliser (to do).**
- Adapt `assemble_release.py` (cloth snapshot) to the `campaign/data.py` contract: `recording_hz` 60,
  `horizon_rows` 64, `dino_offset_rows` 10, `quality_passed`, `split_frozen`.
- Per episode: `action` (n, 49), `action_valid`, `timestamp`, `front_pcd_1` (2048×6), `front_pcd_2/3` (1024×6),
  `state_robot0_joint_pos` (22), `state_eef_pose_glass` (9), hand qpos 12+12, and `dino` (16×768) for arm B.
- Actions and states come from the **base-smoothed** file; clouds from step f.
- Normaliser recipe `hd2_quantile_sparse_minmax_eps1e-6`, fit on the train split only (`scripts/fit_normalizer.py`).

**i. Training (to do):** from scratch, arm B, 180k steps, using the from-scratch `campaign/train.py` of bundle
`basket113_bs_scratch180k`. Recipe (`recovery/snapshots/bs-fixed-target-scratch180k-20261125/*/configs/*.json`):
- Batch 32, AdamW lr 1e-4, wd 1e-4, cosine per update to 1e-5, bf16.
- Proprio dropout 0.9; auxiliary (DINO) weight 1.0.
- Photometric `pointcept_msc` strong: brightness 0.6, contrast 0.6, saturation 0.3, hue 0.03, p 0.8, colour noise
  std 0.075 (p 0.95), shared across clouds.
- `cloud_crop`: p 0.5, ρ 0.5–1.0 m, shifts 0.5/0.3 m, `min_keep` 64.
- `body_p` 0.5 (body-removal code missing, section 6). Check it does not erase the door handle; crop only if it does.

The formal configs assert Skynet GPU types; on another GPU, override that explicitly and record it. Expect about 16–20 h
on a 3090. Checkpoints every 10k steps; package 60k / 120k / 180k.

## 5. Chuye's decisions and rules

- Policy: hd2 point clouds (ptf encoder), **not RGB**. From scratch, **180k** steps. DINOv3 B objective.
- Fridge data: **on-device only, no MPS**. New collections never use MPS (daily quota); collections already processed
  keep their MPS results.
- Head height **1.63 m** (the real glasses height).
- Base smoothing keeps the recovered head heading: on fridge it moves the hands at most 3.5 mm. A shoulder-heading
  variant is cheap if wanted (less waist twist).
- Push often. Pipeline code changes go to this branch as patches. After changing `recovery/`, update
  `file-manifest.json` and run `recovery.verify`, which must pass 12/12. Push only as a fast-forward; Chendong also
  uses this branch.
- Never present fix1124-repro as the Skynet fix1124/BS releases. Name Sep 7 runs `sep07_*` and the rebuild
  `fix1124repro_*`.
- Up to 4 trainings at once; ask before more.

## 6. Missing (ask Chuye; he may find it on the hardware laptop)

- **Body-removal augmentation** from `egoa_ft_cartbody_1125`: `tools/hand_body.py`, `tools/make_aug_body.py`,
  `tools/test_cropbody.py`, and its `campaign/data.py` (`cloud_crop` with `body=`). It is not in the laptop backup.
  Only crop and hand removal survive (cart `crop`/`crophand` bundles).
- `make_aug_tcp.py` (per-row TCPs for crop/removal): easy to rebuild from FK.
- The Nov 26 four-worker loader (tested batch-identical for 1 vs 4 workers, resume-exact): rebuild it. With the cloud
  augmentation, the single-process loader was the bottleneck (2.87 vs 4.73 it/s on an L40S).
- The arm fix (`*_bsaf`): lost. Fridge has an arm joint at a limit in only 2.4% of frames, so it matters little here.

## 7. Pitfalls

- On ws6, `/coc -> /net` is a hung NFS hard mount. Don't touch `/coc` or `/net`, or run plain `df`/`find /`. Use
  `df <path>` and `timeout`.
- `uv pip install -e external/lerobot` after `requirements.txt` upgrades huggingface-hub to 2.x and opencv to 5.x,
  which breaks transformers 4.57.3. Use `emimic-constraints.txt`.
- uv venvs have no setuptools; triton needs it (FastFS compiles with `torch.compile`).
- The rby1 env's editable install maps `projects` to the SSD SEW checkout. Always pass `SEW_REPO` (the stage scripts
  put it first).
- `pkill -f <pattern>` can kill your own shell when the pattern is in its command line.
- Labels: the campaign trainer uses 60 Hz rows (horizon 64 = 1.07 s). Route A labelled 60 Hz rows as 10 fps.

## 8. ws6 locations (`/media/czhang883/PORTABLE_SSD/warp_extension_ws/`)

- `download_all_1126/`: VRS.
- `sep07_ws6/sep07_fridge_open_1126/`: Sep 7 outputs.
- `fix1124repro_ws6/fix1124repro_fridge_open_1126{,_h163}/`: fix1124-repro at 1.60 and 1.63 m.
- `fix1124repro_ws6/pcd/{depth,gaze,code}/`: point-cloud stages.
- `fix1124repro_ws6/viz/`: comparison page.
- `SEW-aria-fix1124repro/`: worktree, branch `repro/fix1124-20261129`.
- `third_party/{Fast-FoundationStereo,aria_gen2_scripts_rby_mobile_manip}/`.
- `EgoVerse/`: this repo, with `.venv` and `emimic/`.
- `egoverse-warp-rby1-backup/`: the laptop backup.
- `handoffs/dinov3_b_objective/`: Chendong's handoff zip.
