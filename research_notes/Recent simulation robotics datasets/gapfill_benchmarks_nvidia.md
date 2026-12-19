# Gap-fill: SimplerEnv, NVIDIA synthetic data, ManiSkill3 demos, BEHAVIOR Challenge, ARIO/LeRobot, DexGraspNet 2.0/3.0

Network note: huggingface.co, behavior.stanford.edu and maniskill.readthedocs.io were blocked in this session. Some facts come from search-result summaries, not the primary pages, and are marked that way. GitHub raw files and arxiv.org abs/html pages were reachable.

## SimplerEnv and successors (real-to-sim evaluation)

### Takeaway
SimplerEnv (Li et al., arXiv 2405.05941, CoRL 2024 / PMLR v270, so 2024 context) is a real-to-sim evaluation suite. It has Google Robot (RT-1/Fractal) and WidowX (Bridge) setups built on SAPIEN/ManiSkill2, plus a GPU-parallel ManiSkill3 port of the Bridge environments. It is an eval-only benchmark: it does not ship its own sim training demos, and policies are trained on the real Bridge/Fractal data. I found no official "SimplerEnv 2025" successor. The closest 2025 real-to-sim follow-on I found is RobotArena∞, which is a separate project.

### Cited Findings
- The SimplerEnv repo has 2 real-to-sim evaluation setups, "Visual Matching" and "Variant Aggregation", built on SAPIEN and ManiSkill2. Its Bridge environments are also integrated into ManiSkill3 (branch `maniskill3`), which is GPU-parallel and "10-15x faster than the ManiSkill2 version". — [SimplerEnv README](https://raw.githubusercontent.com/simpler-env/SimplerEnv/main/README.md)
- Control frequency is 3 Hz for Google Robot envs and 5 Hz for Bridge envs. Simulation runs at about 500 Hz. — [SimplerEnv README](https://raw.githubusercontent.com/simpler-env/SimplerEnv/main/README.md)
- The only data artifact the README links is example eval videos on HF (`xuanlinli17/simpler-env-eval-example-videos`). It links no training-demo dataset. — [SimplerEnv README](https://raw.githubusercontent.com/simpler-env/SimplerEnv/main/README.md)
- The paper is in PMLR v270, which is the CoRL 2024 proceedings. — [PMLR](https://proceedings.mlr.press/v270/li25c.html); [arXiv 2405.05941](https://arxiv.org/html/2405.05941v1). One search summary called it "CoRL 2025". That is likely wrong, because v270 is CoRL 2024.
- An AllenAI fork exists at github.com/allenai/SimplerEnv. I did not check what it changes. — [search result](https://github.com/allenai/SimplerEnv)
- SimplerEnv is still a standard eval target in 2025–26. The Isaac-GR00T README (N1.7 era) lists SimplerEnv Google Robot (Fractal) and WidowX (Bridge) as evaluation benchmarks, alongside LIBERO, RoboCasa, RoboCasa GR1 tabletop and RoboLab. — [Isaac-GR00T README](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/README.md)
- RobotArena∞ (arXiv 2510.23571, Oct 2025) automatically builds simulated environments from real videos and evaluates policies with VLM scoring and human preference feedback. It is a scalable real-to-sim benchmark that is separate from SimplerEnv. — [arXiv 2510.23571](https://arxiv.org/html/2510.23571v1)

### Inferences
- In the review, put SimplerEnv in the "real-to-sim evaluation" category (with PolaRiS and RobotArena∞), not in "datasets". Its value is that sim success correlates with real performance for OXE-trained policies (RT-1, Octo, OpenVLA, pi0, GR00T).

### Gaps
- "SimplerEnv-OR" could not be verified; I found no source for it. Mark UNVERIFIED.
- I could not verify how SimplerEnv relates to RoboArena (the real-world distributed DROID eval). No source links them directly.

## NVIDIA synthetic data releases (GR00T / Isaac Lab Mimic / DreamGen)

### Takeaway
The main open NVIDIA sim dataset is `nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim` (March 2025, CC-BY-4.0, LeRobot format), which was released with GR00T N1. DexMimicGen generated 780k sim trajectories (about 6.5k human-equivalent hours) in 11 hours, and GR00T N1 used them for pre- and post-training. DreamGen (May 2025) adds video-world-model "neural trajectories". By late 2026 the GR00T repo is at N1.7 (Cosmos-Reason2-2B backbone) and adds 20K hours of EgoScale human video.

### Cited Findings
- **GR00T N1** (arXiv 2503.14734, March 2025) was trained on "a heterogeneous mixture of real-robot trajectories, human videos, and synthetically generated datasets". It was deployed on a Fourier GR-1. — [arXiv abs](https://arxiv.org/abs/2503.14734)
- **DexMimicGen sim pretraining data**
  - The data uses the GR-1 humanoid: 54 source/target receptacle combinations × 10,000 demos = 540k demos of "rearrange A from B to C" with distractors. — [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2)
  - In total, DexMimicGen generated 780,000 sim trajectories (about 6,500 h human-equivalent) in 11 hours across pre- and post-training. — [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2); [NVIDIA blog](https://developer.nvidia.com/blog/accelerate-generalist-humanoid-robot-development-with-nvidia-isaac-gr00t-n1)
  - NVIDIA claims that adding the synthetic data to real data improved GR00T N1 by 40%. — [NVIDIA dev blog (search summary)](https://developer.nvidia.com/blog/building-a-synthetic-motion-generation-pipeline-for-humanoid-robot-learning)
- **Neural trajectories in GR00T N1:** video models were fine-tuned on about 88 h of teleop data and generated about 827 h of video (~10x). This took about 105k L40 GPU-hours on 3,600 L40s. — [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2)
- **Sim benchmarks released with GR00T N1:**

  | Benchmark | Tasks | Demos per task | Embodiments |
  |---|---|---|---|
  | RoboCasa Kitchen | 24 atomic | 3,000 | Franka |
  | DexMimicGen cross-embodiment (DexMG) | 9 bimanual | 1,000 | Panda+gripper, Panda+dex hands, GR-1+dex hands |
  | GR-1 Tabletop | 24 (18 rearrangement, 6 articulated) | 1,000 | GR-1 + Fourier dexterous hands |

  Source: [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2)
- **GR00T N1 vs Diffusion Policy** (average success rate, DP / GR00T):

  | Benchmark | 30 demos | 100 demos | 300 demos |
  |---|---|---|---|
  | RoboCasa | 14.7 / 17.4 | 25.6 / 32.1 | 43.2 / 49.6 |
  | DexMG | 23.7 / 29.6 | 46.9 / 58.5 | 68.4 / 74.2 |
  | GR-1 | 21.3 / 43.2 | 32.7 / 50.0 | 40.4 / 49.3 |

  Source: [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2)
- The paper says the checkpoint, training data and sim benchmarks are public, with the sim data on HF as `nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`. — [GR00T N1 paper HTML](https://arxiv.org/html/2503.14734v2)
- **Dataset card details** (search summaries only, because huggingface.co was blocked; treat as secondary):
  - CC-BY-4.0, released March 2025, LeRobot format, about 1.91 TB.
  - Covers 24 GR1 task families plus bimanual and RoboCasa data, with subsets such as `gr1_arms_only.CanSort`.
  - Voxel51 has a 42-episode, 7-embodiment MCAP sample.
  - NVIDIA claims more than 10M downloads.
  - Sources: [HF tree](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/27730e93c2a2a12eb5cf4a2d5adff6fe9134cb5f); [Voxel51](https://docs.voxel51.com/dataset_zoo/datasets_hf/gr00t_x_embodiment_sim.html); [Purdue RCAC catalog](https://docs.rcac.purdue.edu/datasets/ai/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim); [NVIDIA LLM info](https://developer.nvidia.com/isaac/gr00t/llm-info.md)
- **Isaac-GR00T repo status (late 2026)**
  - Current GA model is **GR00T N1.7**. It uses a Cosmos-Reason2-2B (Qwen3-VL) backbone, replacing N1.6's Eagle. N1.5 and N1.6 survive as `n1d5` and `n1d6` branches.
  - N1.7 pretraining adds **EgoScale human video (20K hours)** to robot data.
  - Code is Apache 2.0. Weights are under the NVIDIA Open Model License and are "fully commercially usable".
  - The README points to the HF collection `nvidia/physical-ai` for datasets but gives no per-dataset sizes.
  - Source: [Isaac-GR00T README](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/README.md)
- **DreamGen** (arXiv 2505.12705, May 19 2025, v2 June 17 2025; Jang et al., with Yuke Zhu and Linxi Fan)
  - It is a 4-stage pipeline: fine-tune an image-to-video world model on the target robot, generate videos, then recover pseudo-actions with a latent action model or an inverse-dynamics model ("neural trajectories").
  - Result: a humanoid learns 22 new behaviors in seen and unseen environments from teleop data of only one pick-and-place task.
  - It introduces DreamGen Bench. Code is at github.com/NVIDIA/GR00T-Dreams, and the abstract mentions no dataset release.
  - Source: [arXiv 2505.12705](https://arxiv.org/abs/2505.12705)
- **Isaac Lab Mimic**
  - The docs describe a GR1 pick-place workflow (`IsaacContrib-PickPlace-GR1T2-Abs`): record demos, annotate them, then generate 1,000 trials. A pre-recorded `dataset_annotated_gr1.hdf5` and a generated dataset are offered for download.
  - The Franka `Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0` is the basic tutorial task.
  - IsaacLab-Arena hosts pre-generated GR1 datasets on HF under `nvidia/Arena-GR1-Manipulation-...` (for example put item in fridge, open microwave).
  - Sources: search summaries of [Isaac Lab humanoid data-gen docs](https://docs.nvidia.com/isaaclab/features/examples-data-generation-and-imitation-learning-for-humanoids), [Isaac Lab 2.2 Mimic docs](https://docs.nvidia.com/isaaclab/2.2/overview/teleoperation-and-imitation-learning-with-isaac-lab-mimic) and [IsaacLab-Arena data generation](https://isaac-sim.github.io/IsaacLab-Arena/main/pages/example_workflows/static_manipulation/step_3_data_generation.html)

### Inferences
- GR00T-X-Embodiment-Sim is the largest openly licensed dexterous-hand sim imitation dataset in this set. It has GR-1 + Fourier hands and Panda + dex hands, includes rigid-object rearrangement tasks, and is CC-BY-4.0. It fits a "dexterous hands + rigid objects" use case well.
- Isaac Lab Mimic is mainly a generator (a few source demos expanded into thousands), not a fixed dataset. The datasets that ship with it are small tutorial-scale files.

### Gaps
- I could not open dataset cards for the "PhysicalAI-Robotics-Manipulation-SingleArm" or "-Kitchen" datasets, the exact Isaac Lab Mimic download URLs, or Arena dataset sizes, because huggingface.co was blocked. Mark UNVERIFIED.
- I found no primary source for the composition of GR00T N1.5 or N1.6 synthetic training data. Check the NVIDIA research pages.
- I found no confirmed release of a Cosmos- or DreamGen-generated robot trajectory dataset.

## ManiSkill3 demonstration datasets

### Takeaway
ManiSkill3 (SAPIEN 3, GPU-parallel) ships demos for a subset of tasks. They are generated by scripted motion planning (Panda arm, about 1,000 successful demos per task) or by rollouts of PPO policies trained on dense rewards, and are not human teleop. Demos are stored as HDF5 env-state trajectories plus JSON and replayed to any obs or control mode. They are hosted at HF `haosulab/ManiSkill_Demonstrations`.

### Cited Findings
- **Motion-planning demos** (`-n 1000 --only-count-success`, so 1,000 successful demos each):
  - Panda arm: PushCube, PickCube, StackCube, PegInsertionSide, PlugCharger, PullCubeTool, LiftPegUpright, PullCube, StackPyramid (all -v1).
  - Panda stick: DrawTriangle-v1.
  - Source: [motionplanning.sh](https://raw.githubusercontent.com/haosulab/ManiSkill/main/scripts/data_generation/motionplanning.sh)
- **RL-generated demos:** state-based PPO with 4,096 parallel envs, then 1,024 eval rollouts saved per controller mode (pd_joint_delta_pos, pd_ee_delta_pos, pd_ee_delta_pose).
  - Tasks: PushCube, PickCube, StackCube, PushT, RollBall, PokeCube, PullCube, LiftPegUpright, AnymalC-Reach, AnymalC-Spin, PegInsertionSide, TwoRobotPickCube, TwoRobotStackCube, UnitreeG1PlaceAppleInBowl, UnitreeG1TransportBox.
  - Weights and pre-generated demos are at HF `haosulab/ManiSkill_Demonstrations`.
  - Source: [rl.sh](https://raw.githubusercontent.com/haosulab/ManiSkill/main/scripts/data_generation/rl.sh)
- **Format and tooling**
  - Files are named `trajectory.{obs_mode}.{control_mode}.{sim_backend}.h5` with a JSON metadata file. Each `traj_{id}` stores actions, terminated, truncated, env_states, and optional success, fail and obs.
  - Download with `python -m mani_skill.utils.download_demo ${ENV_ID}` (or `all`). A replay tool adds visual observations or converts controllers.
  - The docs page does not state a license.
  - Source: [ManiSkill demos doc](https://raw.githubusercontent.com/haosulab/ManiSkill/main/docs/source/user_guide/datasets/demos.md)

### Inferences
- ManiSkill3 demos are mostly single-arm Panda rigid-object tasks plus a few bimanual (TwoRobot*) and humanoid (Unitree G1) tasks. The 1,024-per-mode RL rollout count suggests about 1k demos per RL task, but per-task counts were not verified on HF.

### Gaps
- I could not see the full "has demonstrations" task list or the dexterous-hand demos (for example, whether the Allegro or TriFinger tasks have demos), because the readthedocs and HF hosts were blocked.
- The demo license is unconfirmed. The ManiSkill code is Apache-2.0 per common knowledge, which is UNVERIFIED here.

## BEHAVIOR-1K / BEHAVIOR Challenge 2025

### Takeaway
The 2025 BEHAVIOR Challenge (NeurIPS 2025 track) shipped 10,000 teleoperated demos (200 per task × 50 tasks, more than 1,200 hours) on the Galaxea R1 Pro wheeled humanoid in OmniGibson / Isaac Sim. The data is rich: RGB-D, segmentation, object states and subtask annotations. Submissions closed on 2025-11-17. NVIDIA's openpi-based "Comet" took a close 2nd. A 2026 challenge followed.

### Cited Findings
- **Dataset:** 10,000 teleoperated demos, 200 per task across 50 tasks, more than 1,200 hours.
  - Robot: Galaxea R1 Pro, teleoperated whole-body via JoyLo.
  - Data was collected through vendor Simovation.
  - Modalities: synchronized RGB-D, object- and part-level segmentation, ground-truth object states, proprioception and actions, and skill and subtask annotations.
  - Scenes: 50 interactive scenes with about 10k objects.
  - Submissions closed 11/17/2025, and the leaderboard is online.
  - Sources: search summaries of [BEHAVIOR challenge call for participation (2025 archive)](https://behavior.stanford.edu/challenge/archive/2025/call_for_participation.html) and [challenge page](https://behavior.stanford.edu/challenge). The site was blocked for direct fetch.
- **Openpi Comet** (arXiv 2512.10071, Dec 10 2025, v3 Jan 5 2026; NVIDIA authors including Ming-Yu Liu and Tsung-Yi Lin): a π0.5-based solution that placed "a very close 2nd". It reports a validation Q-score of 0.345 and scaling gains in pre- and post-training. The abstract does not name the winner. — [arXiv 2512.10071](https://arxiv.org/abs/2512.10071)
- A 2026 BEHAVIOR Challenge exists. arXiv 2611.14432 is titled "One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge", which suggests the task set expanded to 100. This is from the search-result title only. — [arXiv 2611.14432](https://arxiv.org/pdf/2611.14432)

### Inferences
- This is the largest human-teleop sim dataset for mobile bimanual manipulation, but it uses parallel-jaw grippers on the R1 Pro, not dexterous hands.

### Gaps
- License, the 1st-place team, and the 2026 dataset size are UNVERIFIED because the site was blocked.

## ARIO, OXE sim subsets, LeRobot-format sim datasets

### Takeaway
ARIO (2024 context) is a unified-format corpus of about 3M episodes, about 703k of them simulated (Habitat, MuJoCo, SeaWave). LeRobot (Apache-2.0) is the de facto format for sim datasets and natively evaluates on LIBERO and MetaWorld. GR00T-X-Embodiment-Sim is also in LeRobot format.

### Cited Findings
- **ARIO** (arXiv 2408.10899, Aug 20 2024): 3,662 real episodes (105+ tasks), plus 703,088 sim episodes from 1,198 tasks (Habitat, MuJoCo, SeaWave), plus 2,326,438 converted open-source episodes, for about 3M episodes and 321,064 tasks in total.
  - It uses timestamp alignment and five modalities.
  - Hosted on Pengcheng Lab OpenI. Sub-sets include MuJoCo UR5 pick-place (14 tasks × 50 episodes) and Habitat HM3D ObjectNav (664,241 episodes). There is a LICENSE file whose terms are unverified.
  - Sources: [arXiv 2408.10899](https://arxiv.org/html/2408.10899v1); [project page](https://imaei.github.io/project_pages/ario); [OpenI repo](https://openi.pcl.ac.cn/ARIO/ARIO_Dataset)
- **LeRobot:** Apache 2.0. `lerobot-eval` supports LIBERO and MetaWorld ("more to come"), and EnvHub distributes sim envs from the HF Hub. — [LeRobot README](https://raw.githubusercontent.com/huggingface/lerobot/main/README.md)

### Gaps
- I did not verify the exact sizes of LeRobot sim datasets (aloha_sim_*, pusht, libero) or which sim datasets are in the OXE subsets, because HF was blocked. Mark UNVERIFIED.

## DexGraspNet 2.0 / 3.0

### Takeaway
DexGraspNet 2.0 (CoRL 2024, context): 427M grasps in 8,270 cluttered scenes with 1,319 objects, and 90.7% zero-shot real grasp success. DexGraspNet 3.0 (2025) is the dataset behind DexVLG (ICCV 2025): 170M part-aligned grasp poses on 174k Objaverse objects, each validated in physics simulation and paired with captions. These are grasp-pose datasets, not trajectory demos.

### Cited Findings
- **DexGraspNet 2.0** (arXiv 2410.23004, Oct 30 2024, CoRL 2024): 1,319 objects, 8,270 scenes, 427M grasps. It uses Isaac Gym for validation. Its generative model beats baselines in sim and reaches 90.7% real-world success in clutter, zero-shot with depth restoration. — [arXiv](https://arxiv.org/abs/2410.23004); [GitHub README](https://raw.githubusercontent.com/PKU-EPIC/DexGraspNet2/main/README.md)
- **DexGraspNet 3.0 / DexVLG** (arXiv 2507.02747, Jul 3 2025; He et al., with He Wang; ICCV 2025): 170M grasp poses on 174k Objaverse objects. Each grasp is validated in physics simulation and paired with part-level captions. It trains a VLM with a flow-matching grasp-pose head. — [arXiv 2507.02747](https://arxiv.org/abs/2507.02747); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/He_DexVLG_Dexterous_Vision-Language-Grasp_Model_at_Scale_ICCV_2025_paper.html)

### Gaps
- The hand model is not stated in the abstracts (LEAP or ShadowHand are both possible), so it is UNVERIFIED. The licenses for DexGraspNet 2.0 and 3.0 and the release status of the 3.0 data were not verified.
