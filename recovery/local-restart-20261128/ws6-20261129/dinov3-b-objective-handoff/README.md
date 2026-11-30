# EgoVerse-A pretraining: DINOv3 targets and the B objective

## Summary
Our historical EgoVerse-A B pretraining used **DINOv3 ViT-B/16**, not DINOv2, for offline future visual-feature supervision. The policy consumes hd2 point clouds and robot state; DINO is the frozen teacher used to generate supervision, not a replacement RGB input encoder in this experiment.

## Feature extraction
`code/extraction/dino_hdf5.py` reads `data/demo_*/obs/aria_image` from retargeted HDF5:
1. Read 224 x 224 RGB frames, divide by 255, apply ImageNet mean/std.
2. Load timm `vit_base_patch16_dinov3` with pretrained weights, evaluation mode, CUDA FP16 and inference_mode.
3. Remove prefix tokens; reshape the remaining 196 patch tokens to 14 x 14 x 768.
4. Adaptive-average-pool to 4 x 4 and apply LayerNorm across each token's 768 channels.
5. Save 16 x 768 features per frame, flattened to 12,288 float32 values in `dino_<episode>.npy`.

The script describes the weight family as `vit_base_patch16_dinov3.lvd1689m`; the executable call uses the untagged model name. For exact reproduction, preserve the original timm version and cached weight file/hash rather than assuming today's default weights are identical.

Example entry point (requires the original environment and accessible pretrained weights):
```bash
python code/extraction/dino_hdf5.py /path/to/retarget.hdf5 /path/to/new_dino_output
```
The extractor skips existing output files. Use a new output directory for a new dataset/version. Model weights and input data are not included.

## Future target and masking
`code/campaign/data.py` selects the feature at **t + 10 rows**. With 60 Hz recording rows, this is approximately **0.167 seconds** ahead. `dino_valid` excludes samples whose future target lies beyond the episode or is invalid. It does not supervise an artificial repeated last-frame target.

**Important:** the extractor's inherited comment says “1.0 s ahead.” That is from an older Cart recipe; it is not the timing used by this campaign. The loader and the included EgoVerse release READY record specify +10 rows at 60 Hz. The 16 spatial tokens are not 16 future time steps.

## B objective
`code/campaign/policy.py`, `CampaignPolicy._forward_once`:
```python
keep = batch['dino_valid'].bool()
aux = dino_head.compute_loss(features[keep], {'action': batch['dino'][keep]})
loss_B = loss_action + aux
```
The actual code also handles batches with no valid future samples. The DINO auxiliary weight is **1.0**. `features` are policy conditioning features; the dictionary key `action` is the generic head API, here carrying DINO tokens rather than robot actions.

The DINO head uses flow matching, not direct final-feature regression:
- Let z be the future DINO target and epsilon be Gaussian noise.
- Sample interpolation time tau; construct x_tau = tau * epsilon + (1 - tau) * z.
- Predict velocity conditioned on policy features.
- Minimize MSE(v_theta(x_tau, tau, conditioning), epsilon - z).

`FMPolicy.predict` in `code/egomimic/models/fm_policy.py` constructs this target. `DenoisingPolicy.compute_loss` and `loss_fn` in `code/egomimic/models/denoising_policy.py` calculate the loss. `code/configs/hd2-reference.yaml` configures `rby1_dino_wm_future`. `code/campaign/objectives.py` supplies the campaign action-flow loss. This auxiliary training objective is distinct from the MSC augmentation/consistency wrapper used by MSC-enabled runs; this package documents the underlying B objective.

## Evidence and limitations
- `evidence/egoversea-multitask-finish.py` is the retained historical preprocessing snapshot. Its ROOT is `egoversea-multitask-20261119`, and its DINO stage invokes `ROOT/source/dino_hdf5.py`.
- The extractor was read from the recovered ws12 backup (exact location in PROVENANCE.json).
- `evidence/egoversea-release-READY.json` records the accepted source release, 60 Hz, +10-row DINO offset and B/C smoke acceptance. It is a historical release record, not a claim that a new run was executed.
- Training/loss files are preserved local recovery copies. Skynet was unavailable during this lookup, so this is recovered-source provenance rather than a fresh byte-for-byte audit against every original training artifact.

## Package scope
This is a **code-reading and handoff bundle**, not a standalone training installation. Full HPT/encoder implementations, all imported modules, the original environment, teacher weights, training datasets and policy checkpoints are not bundled. No training or data processing was launched to create this archive. Original files are copied without modification, including legacy comments; the timing correction above is intentional.
