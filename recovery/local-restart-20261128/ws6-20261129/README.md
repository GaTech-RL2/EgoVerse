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

## 4. Next: hd2 point clouds for the fridge takes (on-device, no MPS)

Needed and not yet on ws6:
- Fast-FoundationStereo code and weights. The October runs used
  `/nethome/yzhu827/flash/Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth` on Skynet. The June
  `aria_gen2_scripts` on the ws6 SSD has `run_fast_stereo_depth_to_npy.py` and `src/utils/stereo_utils.py`.
- The RGB-D row builder (dp3c stage 3). The hd2 cloud builder `real_dp3c_tri_gz_vis_hd2.py` survives in the
  laptop backup, but it reads MPS poses and gaze, so it needs on-device adapters.
- `assemble.py` for the release.
