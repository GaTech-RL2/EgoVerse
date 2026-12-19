# Specs for fast, challenging dexterous multi-finger hand tasks on rigid objects in simulation

Method and scope (2026-12-19). I took the environment numbers straight from source code. I made shallow sparse clones of the repos at HEAD on 2026-12-19 and grepped the cfg files. Earlier notes had hit 404s on raw paths; those 404s came from repo restructures, explained below.

Commits read:
- isaac-sim/IsaacLab @3b24505 (2026-12-19)
- haosulab/ManiSkill @62ff3a5 (2026-08-01)
- google-deepmind/mujoco_playground @ed49b25 (2026-12-16)
- isaac-sim/IsaacGymEnvs @aeed298 (2023-10-18, the last commit)
- HaozhiQi/penspin
- MandiZhao/dexmachina

Paper facts come from arxiv.org/abs pages. Anything I could not confirm is marked UNVERIFIED.

How I derived the numbers:
- Control Hz = 1 / (sim dt × decimation).
- Episode steps = episode_length_s × control Hz, or the reverse.

## Q1. Canonical GPU in-hand reorientation envs: Isaac Lab, IsaacGymEnvs/DexPBT, MuJoCo Playground

### Takeaway
All of these are rigid-cube (or rigid-block) reorientation tasks. They run 8,192 parallel environments by default, with control at 20–60 Hz and episodes of 8–50 s.

Isaac Lab HEAD has renamed its tasks. The IDs are now `Isaac-Reorient-Cube-{Shadow,Allegro}[-Direct]` and `IsaacContrib-Reorient-Cube-Shadow-OpenAI-{FF,LSTM}-Direct`. The Allegro task now defaults to the Newton/MJWarp physics backend.

None of these frameworks ships demonstration datasets. They are RL environments.

### Cited Findings

**Isaac Lab, HEAD (repo restructured into `isaaclab_tasks/core/reorient` and `isaaclab_tasks/contrib/reorient`)** — [IsaacLab repo](https://github.com/isaac-sim/IsaacLab)

- **Registered IDs.** `Isaac-Reorient-Cube-Shadow-Direct`, `Isaac-Reorient-Cube-Shadow`, `Isaac-Reorient-Cube-Shadow-Camera-Direct`, `Isaac-Reorient-Cube-Shadow-Camera`, `Isaac-Reorient-Cube-Allegro-Direct` and `Isaac-Reorient-Cube-Allegro`. The IDs have no `-v0` suffix. — [core/reorient/config/shadow_hand/__init__.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand/__init__.py); [allegro_hand/__init__.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/allegro_hand/__init__.py)
  - The older names (`Isaac-Repose-Cube-Shadow-Direct-v0`, `Isaac-Repose-Cube-Allegro-v0`) do not appear at HEAD. I did not check which older release tags carry them, so they are UNVERIFIED.
- **Shadow cube, direct workflow (`shadow_hand_direct_env_cfg.py`):** — [shadow_hand_direct_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand/shadow_hand_direct_env_cfg.py)
  - Simulation: sim dt 1/120 s with decimation 2, so control runs at 60 Hz. episode_length_s = 10.0, which is 600 control steps.
  - Spaces: action_space = 20, observation_space = 157 (full state).
  - Defaults: num_envs = 8192. success_tolerance = 0.1 rad. fall_dist = 0.24 m. max_consecutive_success = 0, meaning no cap, so episodes run to the timeout.
  - The manager-based variant also uses decimation 2 and dt 1/120 with a 10 s episode. — [reorient_manager_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/reorient_manager_env_cfg.py)
- **Shadow vision variant (`...-Camera-Direct`):**
  - num_envs = 1225 (64 in play mode).
  - observation_space = 164 + 27, i.e. the state observation plus a 27-dim CNN keypoint embedding.
  - There is a separate `benchmark/shadow_hand_camera` config.
  - — [shadow_hand_direct_camera_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand/shadow_hand_direct_camera_env_cfg.py)
- **Shadow OpenAI-style variants (contrib):** IDs are `IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct` and `IsaacContrib-Reorient-Cube-Shadow-OpenAI-LSTM-Direct`; the LSTM variant uses rl_games LSTM and rsl_rl `ShadowHandAsymLSTMPPORunnerCfg`. — [contrib/reorient/config/shadow_hand](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_tasks/isaaclab_tasks/contrib/reorient/config/shadow_hand)
  - Simulation: sim dt 1/60 s with decimation 3, so control runs at 20 Hz. episode_length_s = 8.0, which is 160 steps.
  - Settings: asymmetric_obs = True, success_tolerance = 0.4 rad, max_consecutive_success = 50.
- **Allegro cube (`allegro_hand_direct_env_cfg.py`):** — [allegro_hand_direct_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/allegro_hand/allegro_hand_direct_env_cfg.py)
  - Simulation: sim dt 1/120 s with decimation 4, so control runs at 30 Hz. episode_length_s = 10.0, which is 300 steps.
  - Spaces: action_space = 16, observation_space = 124.
  - Defaults: num_envs = 8192. success_tolerance = 0.2 rad. fall_dist = 0.24 m. Friction is 1.0.
- **Allegro object and physics backend:** — [allegro_hand_common.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/allegro_hand/allegro_hand_common.py)
  - The object is a `RigidObjectCfg` DexCube USD, scaled 1.2×.
  - Physics presets are `newton_mjwarp` (the default), `newton_mjwarp_nerd`, `newton_steel` and `ovphysx`.
  - The Allegro folder also contains a `dynamics/nerd_*` learned-dynamics recording/training config.
- **Isaac Lab also has a Kuka-Allegro lift task** (`core/lift/config/kuka_allegro`, with a camera variant). It is not a reorientation task. — [IsaacLab tree](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/kuka_allegro)

**IsaacGymEnvs / DexPBT (context: RSS 2023, arXiv 2305.12127, 2023-05-20)**

- **Paper.** One- and two-armed robots with multi-fingered hands in Isaac Gym. Tasks are regrasping, grasp-and-throw and object reorientation, trained with decentralized population-based training (PBT). — [arXiv 2305.12127](https://arxiv.org/abs/2305.12127)
- **Environments.** `AllegroKukaLSTM` covers reorientation, regrasping and throw. `AllegroKukaTwoArmsLSTM` covers reorientation and regrasping. Train with `python train.py task=AllegroKukaLSTM task/env=<reorientation|regrasping|throw>`. — [IsaacGymEnvs rl_examples.md](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/docs/rl_examples.md)
- **`AllegroKuka.yaml` defaults:** — [AllegroKuka.yaml](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/AllegroKuka.yaml)
  - numEnvs 8192. episodeLength 600 (10 s at 60 Hz).
  - controlFrequencyInv 1 (60 Hz). sim dt 0.01667 s with 2 substeps.
  - objectType "block". successTolerance 0.075. maxConsecutiveSuccesses 50.
- **Per-subtask overrides:**
  - regrasping: episodeLength 300 (5 s), successSteps 30.
  - throw: episodeLength 300, forceScale 0 (random forces are disabled "because they don't allow precise throwing"), successTolerance 0.075, targetSuccessTolerance 0.075, successSteps 5, small cuboids only.
  - The two-arm config describes its task as the arms needing to "throw the object to each other".
  - — [cfg/task/env/](https://github.com/isaac-sim/IsaacGymEnvs/tree/main/isaacgymenvs/cfg/task/env); [AllegroKukaTwoArmsLSTM.yaml](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/AllegroKukaTwoArmsLSTM.yaml)
- **Repo status.** IsaacGymEnvs is BSD-3-Clause (© 2018-2023 NVIDIA). Its last commit was 2023-10-18. It requires the legacy Isaac Gym Preview. — [LICENSE.txt](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/LICENSE.txt)
- **Checkpoints.** The PBT docs explain where the best population checkpoint is written locally. I found no pretrained DexPBT checkpoint download in the docs I grepped. — [docs/pbt.md](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/docs/pbt.md)

**MuJoCo Playground (arXiv 2502.08844, 2025-02-12)**

- **Repo layout change.** The original JAX/MJX envs now live under `rss2025/`. They are no longer uploaded to PyPI after `playground==0.2.0`. Main now also supports MuJoCo Warp. — [mujoco_playground README](https://github.com/google-deepmind/mujoco_playground/blob/main/README.md)
  - This is why the old `mujoco_playground/_src/manipulation/leap_hand/...` raw path returns 404.
- **`LeapCubeReorient` (LEAP hand, rigid cube):** — [rss2025/.../leap_hand/reorient.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/manipulation/leap_hand/reorient.py)
  - Timing: ctrl_dt 0.05 s (20 Hz), sim_dt 0.01 s (100 Hz), episode_length 1000 steps (50 s).
  - Success and failure: success_threshold 0.1 rad on orientation error. The episode terminates as a fall when cube z < −0.05.
- **`LeapCubeRotateZAxis`:** — [rotate_z.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/manipulation/leap_hand/rotate_z.py)
  - Docstring: "Rotate a cube around the z-axis as fast as possible without dropping it."
  - Timing: ctrl_dt 0.05 s, sim_dt 0.01 s, episode_length 500 steps (25 s).
- **New `AeroCubeRotateZAxis`** (Aero hand) has the same timing (0.05 / 0.01 s, 500 steps). — [aero_hand/rotate_z.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/manipulation/aero_hand/rotate_z.py)
- **PPO configs** all use num_envs 8192. Training budgets: LeapCubeRotateZAxis 100M steps, LeapCubeReorient 200M steps, AeroCubeRotateZAxis 300M steps. — [rss2025/.../config/manipulation_params.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/manipulation_params.py)
- **License.** Apache-2.0 headers. The paper says it trains "in minutes on a single GPU". — [arXiv 2502.08844](https://arxiv.org/abs/2502.08844)

### Inferences
- **Fastest closed-loop rigid in-hand task:** Isaac Lab Shadow-Direct, at 60 Hz control and 600-step episodes.
- **Hardest canonical rigid task:** DexPBT AllegroKuka throw or two-arm handover, at 60 Hz. It is a genuinely dynamic toss, but it needs legacy Isaac Gym.
- **"Fast" in the speed sense:** LEAP or Aero RotateZAxis rewards rotation speed directly.

### Gaps
- Throughput figures (FPS) for each env at HEAD are UNVERIFIED. I did not run them, and the cfgs do not state them.
- Current best consecutive-success numbers for the Isaac Lab and Playground cube tasks are UNVERIFIED. The configs set thresholds, not results.
- Whether Isaac Lab ships pretrained checkpoints for the reorient tasks is UNVERIFIED.

## Q2. ManiSkill3 dexterous tasks: specs and demo availability

### Takeaway
ManiSkill's dexterity tasks run at the default 20 Hz control and 100 Hz sim, with 80–300-step episodes. Only `RotateSingleObjectInHand*` (Allegro with touch) and `TriFingerRotateCube*` are rigid-object-only. RotateValve uses an articulated ROBEL valve. None of the dexterity tasks is in the official demo-download list.

### Cited Findings
- **Default timing.** `SimConfig` defaults are sim_freq = 100 Hz and control_freq = 20 Hz. — [types.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/utils/structs/types.py)
  - The dexterity tasks and TriFinger override only the GPU contact-buffer sizes, not the frequencies. So, by inference, they run at 20 Hz / 100 Hz. — [dexterity/](https://github.com/haosulab/ManiSkill/tree/main/mani_skill/envs/tasks/dexterity); [rotate_cube.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/rotate_cube.py)
- **`RotateSingleObjectInHandLevel0`–`Level3-v1`** — [rotate_single_object_in_hand.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/dexterity/rotate_single_object_in_hand.py)
  - Episodes: max_episode_steps = 300 (15 s at 20 Hz). Robot: `allegro_hand_right_touch`.
  - Objects by level:
    - L0: one 4 cm half-size cube (dynamic rigid body).
    - L1: cubes with randomized size.
    - L2–L3: YCB objects (requires the `ycb` asset download).
  - Success: cumulative rotation angle > `success_threshold`, with no object fall. The code sets the threshold to 4π (two full turns) in the branch I read. I did not confirm the per-level threshold.
- **`TriFingerRotateCubeLevel0`–`Level4-v1`** — [rotate_cube.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/rotate_cube.py)
  - Episodes: max_episode_steps = 250 (12.5 s). Robot: `trifingerpro`.
  - Object: a 2 cm half-size cube. goal_radius = 0.02.
  - Success requires both position and orientation close to the goal. Reward on success is 15.
  - The ID is `TriFingerRotateCube…`, not `RotateCubeTrifinger…`.
- **`RotateValveLevel0`–`Level4-v1`** — [rotate_valve.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/dexterity/rotate_valve.py)
  - Robot: D'Claw.
  - Episodes: Level0 = 80 steps, Levels 1–3 = 150 steps, Level4 = 300 steps.
  - Success threshold: π/2 at L0, π at L1–3, 2π at L4.
  - The object is an articulated ROBEL valve (`build_robel_valve`), so the task is **not rigid-only**.
- **`InsertFlower-v1`** — [insert_flower.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/dexterity/insert_flower.py)
  - 300 steps, using `floating_ability_hand_right`.
  - Objects: a rigid OakInk-v2 flower (density 200, restitution 1) and a static vase.
- **Demos.** `download_demo.py` lists demos (hosted at `huggingface.co/datasets/haosulab/ManiSkill_Demonstrations`) only for envs like PickCube, PushT, StackCube, PegInsertionSide and RollBall. No dexterity or TriFinger env is in the list. — [download_demo.py](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/utils/download_demo.py)

### Inferences
- ManiSkill's rigid dexterous tasks are useful as GPU-parallel RL benchmarks with graded difficulty. Getting demos would mean generating them yourself, for example with an RL policy and ManiSkill's trajectory recording.
- At 20 Hz they are slower-control than Isaac Lab's 60 Hz Shadow task.

### Gaps
- ManiSkill license: the LICENSE file was not read in this pass (UNVERIFIED; commonly reported as Apache-2.0).
- Throughput (FPS) and published success rates for these tasks: UNVERIFIED.

## Q3. 2025–2026 dynamic / fast rigid dexterous tasks: code, envs and data availability

### Takeaway
The dynamic catch and handover papers of 2025–2026 mostly have **no public code link on their arXiv pages**.

The exception with data is DexGS (5M dynamic grasp-approach trajectories, GitHub `wmtlab/DexGS`). AdaDex has only a project page. The best released, runnable "fast in-hand" codebase remains PenSpin (2024, Isaac Gym, Allegro), which ships a teacher checkpoint and real replay data.

### Cited Findings
- **2502.11437: Bimanual dexterous catching with HARL** (ICRA 2025; submitted 2025-02-17).
  - Method: an adversarial thrower raises throw speed while a catch agent coordinates both hands.
  - Results: 15 objects in sim; about 2× the catching reward of single-agent baselines.
  - The arXiv page has no code link. — [arXiv](https://arxiv.org/abs/2502.11437)
- **2509.17350: DyDexHandover** (2025-09-22).
  - Method: multi-agent RL with RGB-only policies for bimanual throw/catch in a dual-arm Isaac Sim environment.
  - Results: about 99% success on training objects and 75% on unseen objects.
  - The arXiv page has no code link. — [arXiv](https://arxiv.org/abs/2509.17350)
- **2609.29020: Outcome-Sensitive Motion Search for impact-aware dexterous catching** (2026-09-24).
  - Pipeline: an RL teacher's rollouts are repaired and filtered into demonstrations for an imitation-learning (IL) student.
  - Result: the student outperforms the teacher on catching success and impact mitigation (simulation only).
  - The arXiv page has no code link. — [arXiv](https://arxiv.org/abs/2609.29020)
- **2612.18062: DexGS** (RA-L 2026; 2026-12-11).
  - Data: a Reverse Trajectory Strategy synthesizes **5 million dynamic multi-fingered grasp-approaching trajectories**.
  - Results: pretraining lets fine-tuning on 25% of human demos beat from-scratch training on the full real data. It is deployed on hardware for handover.
  - Availability: "Code and data are available" at [github.com/wmtlab/DexGS](https://github.com/wmtlab/DexGS) (the repo exists; HEAD 2549bec). — [arXiv](https://arxiv.org/abs/2612.18062)
- **2610.28628: AdaDex / Hybrid Dexterous Mimicking** (2026-10-20).
  - Method: turns one few-second hand-object clip into a goal-conditioned skill using two populations of massively parallel environments.
  - Skills: functional grasping, reposing, finger-gaiting reorientation and throw-and-catch. It shows cross-simulator and real transfer.
  - Only a project page is linked (yuxuank.com/AdaDex). — [arXiv](https://arxiv.org/abs/2610.28628)
- **DexMachina** (arXiv 2505.24853; 2025-05-30).
  - Task: functional retargeting of long-horizon **bimanual, articulated-object** tasks.
  - Release: a sim benchmark across many hands. — [arXiv](https://arxiv.org/abs/2505.24853)
  - Repo `MandiZhao/dexmachina` (MIT):
    - Built on a custom Genesis fork plus rl-games.
    - Releases "all dexterous hand assets and ARCTIC assets".
    - Hand configs: Ability, Allegro, Dex3, DexRobot, Inspire, MANO, Schunk and XHand.
    - — [README](https://github.com/MandiZhao/dexmachina)
  - The objects are ARCTIC articulated objects, so the benchmark is **not rigid-only**.
- **PenSpin, "Lessons from Learning to Spin Pens"** (CoRL 2024; context).
  - Method: an RL oracle generates a sim trajectory dataset, then fewer than 50 real trajectories are used to fine-tune.
  - Result: rotates more than ten pen-like objects for multiple revolutions. — [arXiv 2407.18902](https://arxiv.org/abs/2407.18902)
  - Task config `AllegroHandHora.yaml`: numEnvs 8192, episodeLength 400, controlFrequencyInv 10 (20 Hz), sim dt 0.005 s (200 Hz), 1 substep. That makes episodes 20 s.
  - Releases: a teacher checkpoint (Google Drive), a demo.zip, and real replay data (Google Drive). It is built on Hora and IsaacGymEnvs.
  - — [penspin README](https://github.com/HaozhiQi/penspin); [AllegroHandHora.yaml](https://github.com/HaozhiQi/penspin/blob/main/configs/task/AllegroHandHora.yaml)
- **DexterityGen** (arXiv 2502.04307; 2025-02-06).
  - Method: RL-pretrained large-scale dexterous primitives (in-hand rotation and translation) used to train a foundation controller.
  - Result: 10–100× improvement in stability (object-hold duration).
  - The guessed repo `zhaohengyin/dexgen` does not exist; only the project page is linked. — [arXiv](https://arxiv.org/abs/2502.04307)
- **Twisting Lids Off with Two Hands.** Code is released at `ToruOwO/twisting-lids` (Isaac Gym Preview 4, PPO). The task has an articulated lid, so it is not rigid-only. — [README](https://github.com/ToruOwO/twisting-lids)
- **Bi-DexHands (`PKU-MARL/DexterousHands`)** is still public (context, NeurIPS 2022). Its Shadow catch and handover tasks are rigid. — [repo](https://github.com/PKU-MARL/DexterousHands)

### Inferences
- **Rigid-only, multi-finger, dynamic, and released as runnable code:**
  - DexPBT throw, and the AllegroKuka two-arm "throw to each other" (legacy Isaac Gym).
  - Bi-DexHands catch tasks (legacy Isaac Gym).
  - PenSpin (Isaac Gym; pen-like rigid objects; ships checkpoint and data).
  - Isaac Lab Shadow and Allegro cube reorientation (maintained; the Newton/PhysX backends).
- **For a modern maintained stack,** Isaac Lab `Isaac-Reorient-Cube-Shadow-Direct` (60 Hz) or MuJoCo Playground `LeapCubeRotateZAxis` (speed reward) are the safest. Demos would need to be generated from your own RL policies.
- **2025–2026 catch and handover papers** appear to be paper-only (no env release found). That makes them references for task design rather than drop-in environments.

### Gaps
- DexGS dataset format, size, license and simulator: UNVERIFIED (the README was not fetched; the raw main/master path failed).
- AdaDex code release: UNVERIFIED (the project host was blocked by the network proxy).
- Code release status for 2502.11437, 2509.17350 and 2609.29020: no link on the arXiv pages. A GitHub search was not done, so treat release as UNVERIFIED rather than definitively absent.
- DexMachina task list and episode lengths: not extracted.
- PenSpin license: the LICENSE copyright line names the paper's authors, but the license type is UNVERIFIED.
- Episode-length and Hz details for the catch and handover papers: not available from the abstracts.
