# ws6 run of the local-restart handoff, 2026-11-29

Machine: rl2-ws6 (RTX 3090 24 GB, native BF16, 16 threads, Ubuntu 20.04). This follows
[../HANDOFF.md](../HANDOFF.md). Payloads (VRS, npz, HDF5, videos) stay on ws6 and are listed with their paths below;
nothing large is in Git.

## 1. Sep 7 pipeline: reproduced

- The Sep 7 sample (`04_sample/pick_place_only_33`) reproduces the saved HDF5 bit-for-bit: all 44 datasets identical.
- All 72 fridge recordings were copied from Chuye's Mac and match [../../inventory/chuye-download_all_1126.sha256](../../inventory/chuye-download_all_1126.sha256).
- `run_fridge_sep07.sh` gave 72/72 ok in 27.5 min. The stage A QC table is identical to the home PC's on all 72 rows.
- Output: `/media/czhang883/PORTABLE_SSD/warp_extension_ws/sep07_ws6/sep07_fridge_open_1126/`
  (`download_all_1126{,_firm}.hdf5`, 54,467 frames).

## 2. fix1124-repro: the lost Nov 24 fixes, rebuilt

The CPF head, measured wrists, fixed head height, base smoothing with its gate, and strict hand validity were
re-implemented from the records in `../../snapshots/`. Exact versus reconstructed parts are listed in the patch's
`docs/ai/FIX1124_REPRO.md`. **It is a re-implementation; never present it as the Skynet fix1124/BS releases.** The arm
fix (limit-aware arm re-solve, `*_bsaf`) is not included; it was lost with Skynet.

- Code: [sew-fix1124-repro.patch](sew-fix1124-repro.patch), one commit on top of SEW-Geometric-Teleop `a3a4c81f`.
  Apply it with `git checkout a3a4c81f && git am sew-fix1124-repro.patch`. It lives here because
  `kczttm/SEW-Geometric-Teleop` is archived and read-only. On ws6 it is branch `repro/fix1124-20261129` in
  `/media/czhang883/PORTABLE_SSD/warp_extension_ws/SEW-aria-fix1124repro`.
- Run: `vrs_to_all.sh <VRS_DIR> <OUT> --firm --fix1124` (on-device hands, no MPS, head height 1.60 m).
- Results on the 72 fridge takes ([fix1124repro_fridge_summary.json](fix1124repro_fridge_summary.json)):
  - 72/72 ok; base-smoothing gate 72/72 pass; worst hand drift 3.45 mm at p99.9.
  - CPF moves the head 68.6 mm and rotates it 2.83°.
  - Base path median −19% against Sep 7; the base turns up to 49° away from the shoulder heading.
  - Arm joint at a limit in 2.4% of frames (Sep 7: 5.1%).
  - Strict validity trims 16 takes.
- Output: `/media/czhang883/PORTABLE_SSD/warp_extension_ws/fix1124repro_ws6/fix1124repro_fridge_open_1126/`. The
  training input is `download_all_1126_bs_firm.hdf5` (72 demos, 54,344 frames).
- Comparison page (videos and charts): https://claude.ai/artifact/WzR5ar6LfxWDLbDq7Aeet1 (private to Chuye). Built
  with [viz_data.py](viz_data.py) and [viz_videos.py](viz_videos.py).

## 3. Training environments

- Image route A: the `emimic` uv venv with Python 3.11 and `requirements.txt`. The lerobot install upgrades
  huggingface-hub to 2.x and opencv to 5.x, which breaks transformers 4.57.3; re-resolve with
  [emimic-constraints.txt](emimic-constraints.txt). [run_wb_img_training_ws6.sh](run_wb_img_training_ws6.sh) is
  `submit_wb_img_training.sbatch` with a local REPO_DIR. Don't run the original on ws6: there `/coc -> /net` is the
  hung Skynet NFS mount and the job would freeze. Smoke-tested, 7.7 it/s. **Not used:** Chuye wants the hd2
  point-cloud policy instead.
- Point-cloud route B (hd2, campaign trainer): `.venv` from `requirements-local.lock.txt`.

## 4. hd2 point-cloud policy for the fridge takes (in progress)

Chuye's decisions on 2026-11-29:
- Point-cloud hd2 policy, not RGB.
- On-device only (no MPS), built and tested on ws6.
- Head height 1.63 m (the retarget rerun is `fix1124repro_fridge_open_1126_h163`).
- From scratch, 180k steps.
- B objective with DINOv3 ViT-B/16 targets, +10 rows ahead (handoff `egoverse-dinov3-b-objective`; its trainer code is
  byte-identical to this branch's `campaign/`).
- Body-removal augmentation, checked so it does not erase the door handle; crop only if it does.

Env: [pcd/setup_pcd_env.sh](pcd/setup_pcd_env.sh), freeze [pcd/pcd-env.lock.txt](pcd/pcd-env.lock.txt). This is
Fast-FoundationStereo `476f4249` with the research checkpoint `23-36-37` (the one the Nov Skynet pipeline used; sha256 in
the script), torch 2.6.0+cu124, triton 3.2.0, projectaria-tools 2.1.3, mujoco 3.6.0.

Original code that survives (use it unchanged where possible):
- hd2 cloud builder `real_dp3c_tri_gz_vis_hd2.py`, RGB-D stage `rgbd.py`, `glitch_scan.py`, the DINO extractors and the
  from-scratch `campaign/train.py`: robot-laptop backup (egoverse-warp-rby1-backup `shared_sources/`, scratch bundles).
- `recovery/snapshots/cloth-new2-preprocess-20261121/scripts/assemble_release.py` and `scripts/fit_normalizer.py`.

New for on-device data ([pcd/](pcd/)):
- [pcd/ondevice_adapter.py](pcd/ondevice_adapter.py): same contract as `mps_adapter.py`, from VIO and on-device hands.
- [pcd/export_ondevice_gaze.py](pcd/export_ondevice_gaze.py): on-device eye gaze in the MPS column layout.
- [pcd/build_hd2_clouds_ondevice.py](pcd/build_hd2_clouds_ondevice.py): the canonical builder plus 9 asserted
  replacements, generated by [pcd/make_ondevice_builder.py](pcd/make_ondevice_builder.py).
- [pcd/run_depth_all.sh](pcd/run_depth_all.sh): depth for every take.
- [pcd/build_rgbd_rows.py](pcd/build_rgbd_rows.py): a rebuild of the RGB-D stage, written before `rgbd.py` was found;
  kept for reference.

Results so far:
- Depth on take 1: 368 frames at 30 Hz, 91–100% valid.
- RGB-D on take 1: colour on 85% of valid depth pixels.

As in November ("Preserve fixed pre-BS three clouds", `bs-pdf-reference-audit.json`), clouds are built from the
pre-smoothing retarget and paired with the base-smoothed actions. The builder's FK check assumes the frame-0 shoulder
heading frame, which base smoothing re-zeroes.

Still missing: the cart-body augmentation (`egoa_ft_cartbody_1125`: `tools/hand_body.py`, `make_aug_body.py`,
`test_cropbody.py`, its `campaign/data.py`), `make_aug_tcp.py`, and the Nov 26 four-worker loader.
