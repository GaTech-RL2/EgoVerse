# Local restart handoff — 2026-11-28

For the next agent (for example on ws6). Skynet has been unreachable since about
2026-11-27. On 2026-11-28 the Sep 7 Aria → EgoPoser → WARP → HDF5 pipeline was
restarted on Chuye's home PC (Ubuntu, RTX 2080 SUPER 8 GB). This runbook lets
another machine reproduce that state and continue to training. For what is and
is not recovered, read the cross-check section of [RECOVERY_GAPS.md](../RECOVERY_GAPS.md).

**Status 2026-11-29:** this runbook was run on ws6. The Sep 7 pipeline reproduced bit-for-bit and all 72 fridge
takes went through it. The lost Nov 24 fixes were rebuilt as **fix1124-repro**, without the arm fix. See
[ws6-20261129/README.md](ws6-20261129/README.md).

## 0. Scope

- **Pipeline:** the Sep 7 version, from `kczttm/SEW-Geometric-Teleop` branch
  `proj_func_retarget/aria_perception_pipeline` @ `a3a4c81f`. 28 of its files
  hash-match Skynet's Nov 21 `SEW-aria-pipeline`. It is **not** the 11-24 fix
  (CPF head and measured wrists) and has no base smoothing, so its outputs will
  not match the fix1124/BS releases. Name runs `sep07_*`.
- **Data:** 72 open-fridge Aria Gen2 recordings from 2026-11-26 (glasses
  `1M0YDC5H8M0282`, profile10, VRS only, no MPS), about 12.8 s each.
  - Checksums: [../inventory/chuye-download_all_1126.sha256](../inventory/chuye-download_all_1126.sha256).
  - Copies: Chuye's Mac `/Users/chuye/aria_gen2_scripts/data/download_all_1126/` and the home PC `~/aria_data/download_all_1126/`.
- **Done on the home PC:** stage A and its QC for all 72, stage A' (224 px RGB)
  for all 72, and `python -m recovery.verify` 12/12 on CUDA.
- **Not done:** stages B–G (SMPL-H was missing there) and any training.

## 1. Code

```bash
git clone -b proj_func_retarget/aria_perception_pipeline git@github.com:kczttm/SEW-Geometric-Teleop.git SEW-aria-pipeline
# optional, ~375 MB instead of ~1 GB:
cd SEW-aria-pipeline && git sparse-checkout set --cone projects/xhand_teleop projects/rby1_teleop projects/shared_scripts projects/shared_devices docs
```

Read `docs/ai/HANDOFF_ARIA_EGOPOSER_WARP.md` in that checkout for the install, the
HDF5 schema and the known pitfalls.

## 2. Environments

The driver needs three interpreters, passed as `ARIA_PY`, `EGOPOSER_PY` and `RBY1_PY`.
On ws6 they should already exist as `/home/czhang883/miniconda3/envs/{aria2,egoposer,rby1}`;
these are the driver's defaults. The preflight in step 4 checks them.

To rebuild them, as was done on the home PC:

```bash
uv venv --python 3.12 envs/aria2
uv pip install --python envs/aria2/bin/python projectaria-tools==2.1.3 numpy==2.4.6 pillow==11.3.0 scipy==1.17.1
uv venv --python 3.10 envs/egoposer
uv pip install --python envs/egoposer/bin/python -r SEW-aria-pipeline/projects/xhand_teleop/aria_egoposer/envs/egoposer.requirements.txt  # torch 2.8 cu128
```

`rby1` is the SEW stack (repo README or `envs/rby1.environment.yml`). It also needs
`pyyaml`, which was missing on the home PC, and `mink quadprog imageio imageio-ffmpeg`.

## 3. EgoPoser and SMPL-H

- **On ws6:** set `EGOPOSER_ROOT=/media/czhang883/PORTABLE_SSD/EgoPoser`, the driver's
  default. It has both the checkpoint and SMPL-H.
- **Elsewhere:** run `git clone https://github.com/eth-siplab/EgoPoser` (MIT licence).
  Download the checkpoint from the official Drive folder linked in its README:
  `uvx gdown --folder https://drive.google.com/drive/folders/1b0tc4T8z6vasy7AksYlfw--6dWfzH8wT -O model_zoo`.
  - `model_zoo/egoposer.pth` should be 16,554,131 bytes, with SHA-256
    `a05f06006eaacf08fa9b4baf5644f251480cfa73a71142b41fd5704ba996067f`.
  - It holds 4.13 M parameters and loads with `torch.load(weights_only=True)`.
- **SMPL-H** (AMASS "Extended SMPL+H", male `model.npz`) is licence-gated at
  mano.is.tue.mpg.de. Place it at `support_data/body_models/smplh/male/model.npz`.
  Never commit it.

## 4. Run the pipeline on the fridge data

```bash
SEW_REPO=<SEW-aria-pipeline> ARIA_PY=... EGOPOSER_PY=... RBY1_PY=... EGOPOSER_ROOT=... \
  bash recovery/local-restart-20261128/run_fridge_sep07.sh <VRS_DIR> <OUT_DIR>
```

The script verifies the 72 checksums, then runs the driver: preflight, then
`vrs_to_all.sh --firm`. It is resumable. Afterwards it writes the stage A QC table.
Set `VIDEO=1` to also render one four-panel MP4; this extracts 512 px RGB for every
take, so it roughly doubles the RGB time.

- **Expected output:** one group `download_all_1126`, giving `download_all_1126.hdf5`
  and `download_all_1126_firm.hdf5`, plus `tag_manifest.tsv` and `metadata.json`.
- **Home PC timing:** RGB extraction (stage A') took 14 min for 72 takes with 8 jobs on 20 threads.
- **Stage A QC** ([table](../inventory/chuye-download_all_1126-stageA-qc.tsv)): the left
  hand is valid in every frame of every take. The right hand drops out only at the
  end in 30 takes, which the tail trim removes. Take 42 (`unknown_20261126_230235.vrs`)
  has a 1.4 s right-hand gap at 72–81 % of the take; review it or exclude it.

## 5. Training (untested on the home PC)

**A. September image/proprio route.** This route trained `aria_egoposer_firm` in September and accepts the HDF5 above.
- On EgoVerse `rby1_aria_shared` (also contained in this branch),
  `submit_wb_img_training.sbatch` converts HDF5 → LeRobot (Step 1:
  `egomimic/rldb/scripts/robomimic_hd5.py` with
  `egomimic/rldb/configs/RBY1_wb_img_HDF5_config.json`; Step 2 transform).
  It then trains with `trainHydra`. The config headers show this usage:

  ```bash
  DATASET_NAME=fridge_open_1126_sep07 RAW_DATA_PATH=<OUT_DIR>/download_all_1126_firm.hdf5 \
  TRAIN_CONFIG=experiments/wholebody_image/wb_img_proprio_v1_dino DESCRIPTION=<tag> \
    bash submit_wb_img_training.sbatch    # sbatch on a cluster; check it has no srun dependence first
  ```

- Logging goes to WandB project `sew_policy` on a personal account; log in or use an
  offline logger.
- References: `ai_docs/pickplace_training_infra.md`,
  `ai_docs/data_pipeline_and_policy_guide.md` and `training.md`.

**B. November point-cloud campaign runners** (`campaign/train*.py`, this branch).
These need tensor releases (hd2 clouds, DINO, gaze) whose builders are only
partly recovered (gap C2). Their formal configs are also locked to Skynet GPU
types. They are not runnable yet.

**GPU notes.**
- Campaign models with synthetic data and BF16 autocast peak at 1.3, 1.6 and
  2.3 GiB for batch 2, 8 and 16 (arm B).
- Native BF16 needs compute capability ≥ 8.0. On older GPUs `torch.cuda.is_bf16_supported()`
  still returns True because it counts emulation.

## 6. Rules

- Never present Sep 7 outputs as fix1124/BS data.
- Keep payloads (VRS, npz, hdf5, checkpoints, SMPL-H) out of Git, and record checksums.
- After changing anything under `recovery/`, update `file-manifest.json` and rerun
  `.venv/bin/python -m recovery.verify`; it must pass. Build the venv with
  `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-local.lock.txt`.
- The 11-24 fix is specified well enough to re-implement:
  - head = CPF via `T_device_cpf`, as in `snapshots/egoa-target-retarget-fix-20261124/gen1-fix-proposal.md`;
  - on these glasses CPF is 68.6 mm from the device origin, at 2.83° from the Sep 7 head frame;
  - wrist bones = measured wrist landmark 5.
  - Treat any re-implementation as a new version; it is not the Skynet code.
