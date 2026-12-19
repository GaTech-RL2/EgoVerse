# Simulated datasets for humanoids and dexterous hands (2025–2026)

Scope: sim datasets and benchmarks that ship data, for humanoid whole-body control and loco-manipulation and for multi-finger dexterous manipulation and grasping, Jan 2025 – Dec 2026. Today is 2026-12-19.

How these notes were made:
- Most facts come from arXiv abstracts and comment fields, pulled through the export.arxiv.org API and arxiv.org/abs pages.
- Some come from GitHub READMEs on raw.githubusercontent.com: DexMimicGen, Bi-DexHands, BODex, Dexonomy, the ManiSkill `rotate_valve.py` file, and the MuJoCo Playground, ManiSkill and Isaac Lab LICENSE files.
- Simulator names, embodiments and licenses are given only where a fetched page states them. "NOT VERIFIED" marks anything recalled from memory.
- Limits: the arXiv API rate-limited me (HTTP 429) partway through. The GitHub REST API was blocked for these repos, so I could not list repo trees, and several task source files returned 404 (MuJoCo Playground LEAP reorient, Isaac Lab in-hand, ManiSkill RotateCube). Many 2026 papers have only abstracts, and abstracts often leave out the simulator, embodiment or license.

---

## Q1. Humanoid datasets built by retargeting human motion or MoCap into sim (2025–2026)

### Takeaway
The field moved from "retarget AMASS/LAFAN1" to physically filtered, interaction-preserving and very large corpora:
- PHUMA: 73 h, physically filtered.
- OmniRetarget: more than 8 h, interaction-preserving.
- Humanoid-GPT: a 2B-frame retargeted corpus.
- MOTIF: 65.7 h, includes fingers, released in Unitree G1 format.
- InterMimicGen and BeyondContact: human-object interaction retargeted to humanoids with dexterous hands.

The Unitree G1 is the de facto target embodiment. Egocentric whole-body human capture sets (RoboMoCap, Awaken-Human, DexHLM) are appearing as source data for retargeting.

### Cited Findings
- **PHUMA** (arXiv 2510.26236, Oct 2025). A Physically Reliable HUMAnoid locomotion dataset.
  - Built with physics-aware curation plus physics-constrained retargeting of MoCap and internet video into a 73-hour corpus.
  - PHUMA-trained trackers beat those trained on AMASS and Humanoid-X, and transfer zero-shot to a real Unitree G1.
  - Code: davian-robotics.github.io/PHUMA — [arXiv](https://arxiv.org/abs/2510.26236)
- **OmniRetarget** (arXiv 2509.26633, Sep 2025). An interaction-mesh retargeting "data generation engine".
  - It preserves agent–terrain–object contacts by minimizing Laplacian deformation, and augments one demo across embodiments, terrains and object configurations.
  - Retargets OMOMO, LAFAN1 and in-house MoCap into more than 8 h of trajectories.
  - RL policies trained on the data run parkour and loco-manipulation for up to 30 s on a Unitree G1, with 5 reward terms and no curriculum. — [arXiv](https://arxiv.org/abs/2509.26633)
- **GMR, "Retargeting Matters: General Motion Retargeting"** (arXiv 2510.02252, Oct 2025). Retargeting method for humanoid motion tracking. I saw only the title. FRDV says it is up to about 136x faster than GMR and ProtoMotions. — [arXiv](https://arxiv.org/abs/2510.02252); [FRDV](https://arxiv.org/abs/2610.28470)
- **ResMimic** (arXiv 2510.05070, Oct 2025). A general-motion-tracking base policy trained on large-scale human motion, plus a residual policy for object interaction on a real G1. — [arXiv](https://arxiv.org/abs/2510.05070)
- **Humanoid-GPT** (arXiv 2606.03985, CVPR 2026). A GPT-style tracker pre-trained on a 2B-frame retargeted corpus that "unifies all major mocap datasets with large-scale in-house recordings". It reports zero-shot generalization to unseen motions. — [arXiv](https://arxiv.org/abs/2606.03985)
- **FRDV** (arXiv 2610.28470, Oct 2026). Fast retargeting (up to 9,156 frames/s) plus contact-implicit iLQR dynamics validation, with sim-to-real on a G1. — [arXiv](https://arxiv.org/abs/2610.28470)
- **InterMimicGen** (arXiv 2610.06850, Oct 2026).
  - Consolidates MoCap human-object interaction datasets and retargets them to a humanoid with dexterous hands.
  - Trains one generalist sim tracker, then a "self-evolving" flywheel adds task-preserving variants, keeping only those that succeed in sim.
  - Real-robot transfer is claimed. Scale numbers are not in the abstract. — [arXiv](https://arxiv.org/abs/2610.06850)
- **BeyondContact** (arXiv 2612.08389, Dec 2026). Function-aware retargeting of human-object interaction to humanoids and new objects. Across 7 datasets it keeps 97% of contacts versus at most 25% for recent retargeters, and a real humanoid executes the results. — [arXiv](https://arxiv.org/abs/2612.08389)
- **MOTIF** (arXiv 2612.28923, Dec 2026).
  - Language-annotated MoCap with fingers: 7,620 clips, 65.7 h.
  - Released in BVH, SMPL-X and **Unitree G1** formats.
  - A tracker trained only on MOTIF completes 98.2% of rollouts on unseen BONES-SEED clips. — [arXiv](https://arxiv.org/abs/2612.28923)
- **LocoMuJoCo** (journal-style paper arXiv 2611.26293, Nov 2026). An IL/RL whole-body benchmark on MuJoCo, MJX and the MjWarp backend.
  - 9 humanoid, 3 musculoskeletal and 4 quadruped embodiments.
  - A curated MoCap set per humanoid, plus retargeting of AMASS and LAFAN1.
  - MIT license. — [arXiv](https://arxiv.org/abs/2611.26293)
- **RoboMoCap** (arXiv 2611.10994, Nov 2026).
  - Over 200 h, 14 participants, 6 head-mounted cameras, wrist cameras and IMUs, and 120 Hz optical full-body MoCap.
  - Benchmarks include human-to-humanoid retargeting.
  - It is real human data, not sim data, and serves as a retargeting source. — [arXiv](https://arxiv.org/abs/2611.10994)
- **Awaken-Human / Awaken-HI** (arXiv 2611.26420, Nov 2026).
  - About 50,000 h of egocentric stereo video with synchronized whole-body human motion, covering more than 100 skills.
  - A VLA predicts both human motion and retargeted robot actions, and reports an empirical scaling law.
  - 93.75% mean success on 8 real tasks, beating GR00T N1.7 and π0.5. — [arXiv](https://arxiv.org/abs/2611.26420)
- **DexHLM** (arXiv 2611.35954, NeurIPS 2026). An egocentric human loco-manipulation dataset for humanoids, with tactile sensing, RGB-D, body, hand and object motion. Measured pressure is used to refine hand-object interaction. — [arXiv](https://arxiv.org/abs/2611.35954)
- Context, NOT VERIFIED this session: Humanoid-X / UH-1 (Dec 2024) is the internet-video-to-humanoid corpus that PHUMA compares against. — [PHUMA abstract](https://arxiv.org/abs/2510.26236)

### Inferences
- The 2025→2026 trend has three parts: quality filtering (physics, contacts), then interaction and object retargeting, then very large unified corpora (billions of frames) for tracking foundation models.
- For EgoVerse-style work, MOTIF (with G1 format and fingers) and RoboMoCap or Awaken-Human (egocentric plus body MoCap) are the most directly reusable.

### Gaps
- Licenses and download availability for PHUMA, OmniRetarget data, Humanoid-GPT's corpus and InterMimicGen were not verified.
- Humanoid-GPT's corpus may not be released at all.
- I did not retrieve details for SONIC, TWIST, BeyondMimic or Humanoid-X; title searches returned nothing or I did not run them.

---

## Q2. Humanoid manipulation sim data and benchmarks

### Takeaway
2025 was dominated by NVIDIA synthetic data (GR00T N1), LLM- or MimicGen-style generators for bimanual dexterous humanoids (HumanoidGen, DexMimicGen), and large tabletop or mobile sim datasets (RoboCasa365, InternData-A1). Late 2026 brought a cluster of humanoid loco-manipulation benchmarks with demos: HUMANO, LocoMan, Humanoid World, HumanoidDojo and FetchMan-Bench. Most use the Unitree G1 and report zero-shot or few-shot sim-to-real.

### Cited Findings
- **GR00T N1** (arXiv 2503.14734, Mar 2025). Trained on a mix of real-robot trajectories, human videos and synthetic datasets. Deployed on a **Fourier GR-1** for bimanual language-conditioned tasks. — [arXiv](https://arxiv.org/abs/2503.14734)
  - A "GR00T N1.7" exists by Sep 2026 (arXiv 2609.18108, drifting action heads). — [arXiv](https://arxiv.org/abs/2609.18108)
  - Details of the N1.5/N1.6 synthetic data were not found on arXiv. — Gap
- **HumanoidGen** (arXiv 2507.00833, Jul 2025). LLM-reasoning task and demo generation for bimanual dexterous humanoids, using atomic hand operations, spatial constraints and MCTS. 2D and 3D diffusion policies scale with the generated data. — [arXiv](https://arxiv.org/abs/2507.00833)
- **DexMimicGen** (arXiv 2410.24185, ICRA 2025; 2024 context).
  - Runs on robosuite (MuJoCo).
  - Tasks: TwoArmThreading, ThreePieceAssembly and Transport use Panda grippers. DrawerCleanup, BoxCleanup and LiftTray use Panda arms with dexterous hands. Coffee, Pouring and CanSortRandom use a humanoid with dexterous hands.
  - Datasets are on HuggingFace (MimicGen/dexmimicgen_datasets).
  - Code is under the NVIDIA Source Code License; datasets are CC-BY 4.0. — [GitHub README](https://github.com/NVlabs/dexmimicgen); [environments.md](https://github.com/NVlabs/dexmimicgen/blob/main/environments.md)
- **RoboCasa365** (arXiv 2603.04356, ICLR 2026). 365 tasks across 2,500 kitchens, with more than 600 h of human demos and more than 1,600 h of synthetic demos. Mobile manipulation; humanoid support is not stated in the abstract. — [arXiv](https://arxiv.org/abs/2603.04356)
- **InternData-A1** (arXiv 2511.16651, Nov 2025).
  - More than 630k trajectories and 7,433 h across 4 embodiments, 70 tasks and 227 scenes, including rigid, articulated, deformable and fluid objects.
  - A π0-architecture model pre-trained only on this data matches official π0 on 49 sim, 5 real and 4 long-horizon dexterous tasks. — [arXiv](https://arxiv.org/abs/2511.16651)
- **FetchMan / FetchMan-Bench** (arXiv 2608.17027, Aug 2026).
  - Sim-to-real loco-manipulation over more than 150k scenes.
  - Behavior cloning on synthetic demos plateaus; Flow-GRPO RL fine-tuning breaks through.
  - Zero-shot reach-and-pick on a real G1 at 73.3% success. — [arXiv](https://arxiv.org/abs/2608.17027)
- **HUMANO** (arXiv 2611.41337, Nov 2026).
  - 100 tasks in 8 suites, 90 scenes, more than 2K assets.
  - 5K in-distribution whole-body demos plus 30K out-of-distribution demos, and 17.5K evaluation episodes.
  - All policies act through a shared SONIC motion-latent interface. Preliminary sim-to-real results. — [arXiv](https://arxiv.org/abs/2611.41337)
- **LocoMan** (arXiv 2612.01678, Dec 2026).
  - 121 tasks, collected by immersive whole-body teleop in sim.
  - 14,510 trajectories, 301 objects, 42.37 h.
  - Hybrid rendering over 384 3D Gaussian Splatting scenes. Zero-shot sim-to-real is shown. — [arXiv](https://arxiv.org/abs/2612.01678)
- **Humanoid World** (arXiv 2612.11498, Dec 2026).
  - 50 real scenes reconstructed with LiDAR and 3D Gaussian Splatting, and 1K agent-built assets, including deformable, granular and liquid.
  - 100 tasks: 40 foundational, 20 dexterous and 40 long-horizon.
  - Agent-generated demos. Zero-shot transfer to a real G1 on foundational tasks; long-horizon tasks need few-shot fine-tuning. — [arXiv](https://arxiv.org/abs/2612.11498)
- **HumanoidDojo** (arXiv 2612.11989, Dec 2026).
  - 40 main tasks in 4 environments.
  - A Dex suite with 4 whole-body dexterous tasks on a 20-DoF hand, a Tac suite with 8 tactile tasks, and a Real suite with 4 real tasks.
  - Datasets and code are said to be public. — [arXiv](https://arxiv.org/abs/2612.11989)
- **Whole-Body Dexterity** (arXiv 2610.22184, Oct 2026). Generates a dataset of whole-body grasps, trains RL experts, then distills them. On a real G1 the distilled policy succeeds on 90% of trials, versus 18% for direct retargeting. — [arXiv](https://arxiv.org/abs/2610.22184)
- **PhyDEX** (arXiv 2611.26565, Nov 2026).
  - A throwing benchmark: 35K trajectories, 143 h, 9 tasks, 100 scenes.
  - GR00T N1.7, DynamicVLA and ForceVLA all succeed less than 3% of the time.
  - Also tested on a humanoid. — [arXiv](https://arxiv.org/abs/2611.26565)

### Inferences
- The late-2026 benchmarks (HUMANO, LocoMan, Humanoid World, HumanoidDojo) are near-simultaneous and overlap heavily. A report should compare them on demo source:
  - LocoMan: teleop.
  - Humanoid World: agent-generated.
  - HUMANO: low-level control goes through a SONIC latent.
- I did not verify the simulators for most of them from the abstracts.

### Gaps
- Simulator, license and download link for HUMANO, LocoMan, Humanoid World and HumanoidDojo were not in the abstracts.
- No arXiv sources were found for BEHAVIOR robot data (2025 challenge) or the GR00T N1.5/N1.6 synthetic data.
- HumanoidBench (2024) is context only.

---

## Q3. Dexterous grasp and manipulation sim datasets

### Takeaway
Grasp datasets reached millions to billions of samples:
- Dexonomy: 9.5M grasps, 31 grasp types.
- BiDexGrasp: 9.53M bimanual grasps.
- Dex1B: 1B demos.
- GraspVLA: SynGrasp-1B frames.
- UltraDexGrasp: 20M frames.

Since mid-2026 the trend is to turn grasp data into manipulation pretraining (355k trajectories in Grasps-to-Dexterity) and benchmarks with demos (DexUnison, DexCraft, DexMachina).

### Cited Findings
- **BODex** (arXiv 2412.16490, ICRA 2025; Dec 2024).
  - GPU bilevel-optimization grasp synthesis on cuRobo for Shadow, Allegro and LEAP hands.
  - "millions of grasps per day" on one RTX 3090.
  - Dataset on HuggingFace (JiayiChenPKU/BODex).
  - DexGraspNet 2.0 and GraspVLA use modified BODex pipelines. — [GitHub README](https://github.com/JYChen18/BODex)
- **Dexonomy** (arXiv 2504.18829, RSS 2025).
  - 10.7k objects, 9.5M grasps, 31 GRASP-taxonomy types.
  - Validated in simulation with contact-aware control.
  - Type-conditional generator reaches 82.3% real-world success.
  - Data and code are CC BY-NC 4.0; data on HuggingFace (JiayiChenPKU/Dexonomy). — [arXiv](https://arxiv.org/abs/2504.18829); [GitHub](https://github.com/JYChen18/Dexonomy)
- **GraspVLA / SynGrasp-1B** (arXiv 2505.03233, May 2025). A billion-frame synthetic grasping dataset with photorealistic rendering and domain randomization; zero-shot sim-to-real. Release was promised. — [arXiv](https://arxiv.org/abs/2505.03233)
- **Dex1B** (arXiv 2506.17198, RSS 2025). 1B generated demos for grasping and articulation, with real-robot validation. — [arXiv](https://arxiv.org/abs/2506.17198)
- **UltraDexGrasp** (arXiv 2603.05312, ICRA 2026).
  - UltraDexGrasp-20M: 20M frames, 1,000 objects, bimanual and multi-strategy.
  - A policy trained only on synthetic data reaches 81.2% real success.
  - The generation pipeline is open-sourced (InternRobotics/UltraDexGrasp). — [arXiv](https://arxiv.org/abs/2603.05312)
- **BiDexGrasp** (arXiv 2604.06589, Apr 2026). 6,351 objects (30–80 cm) with 9.53M bimanual grasps. — [arXiv](https://arxiv.org/abs/2604.06589)
- **DGS-Net** (arXiv 2603.15410, Mar 2026). 307 objects, 240 cluttered scenes, more than 350k grasps; 88.63% sim and 78.98% real success. — [arXiv](https://arxiv.org/abs/2603.15410)
- **DexEvolve** (arXiv 2602.15201, Feb 2026). Evolutionary refinement of grasps in Isaac Sim; more than 120 stable grasps per object. — [arXiv](https://arxiv.org/abs/2602.15201)
- **ScaleADFG** (arXiv 2511.09602, RA-L). Functional tool grasps: 5 categories, more than 1,000 shapes, 15 scales, more than 60k grasps per hand for 2 hands. — [arXiv](https://arxiv.org/abs/2511.09602)
- **Grasps-to-Dexterity / DexCraft** (arXiv 2606.30749, Jun 2026).
  - A 355k-trajectory grasp-pretraining set.
  - DexCraft: 6 sim tasks with articulated tools.
  - +33.3 points real-world over DP3. — [arXiv](https://arxiv.org/abs/2606.30749)
- **GenDexHand** (arXiv 2511.01791, Nov 2025). LLM/VLM generative simulation of dexterous tasks. — [arXiv](https://arxiv.org/abs/2511.01791)
- **HOG/HOT, synthetic hand-object tracking** (arXiv 2512.19583, Dec 2025). Synthetic trajectories train a tracker for re-arrangement and "agile in-hand reorientation"; cross-simulator transfer. — [arXiv](https://arxiv.org/abs/2512.19583)
- **RL bimanual multi-task data generation** (arXiv 2606.22471, Jun 2026). Language-conditioned bimanual dexterous data generated with RL. — [arXiv](https://arxiv.org/abs/2606.22471)
- **DexUnison** (arXiv 2612.03165, Dec 2026). 100 tabletop dexterous tasks with demos, executable environments and evaluators, built by the DexFactory engine (code-as-policy plus RL from retargeted human data). "Highly challenging" for current policies. — [arXiv](https://arxiv.org/abs/2612.03165)
- **DexLink** (arXiv 2611.34936, Nov 2026). Chains hand-object templates, then residual RL; single-hand, bimanual, articulated and dynamic tasks. — [arXiv](https://arxiv.org/abs/2611.34936)

### Inferences
- For grasp-only data, Dexonomy (CC BY-NC) and BODex are the best documented, and they come from the same lab and pipeline.
- For trajectory data, UltraDexGrasp-20M, the DexEngine data and DexMimicGen are the openly released options.

### Gaps
- No arXiv hit for "DexGraspNet 3.0". Whether it exists is unverified.
- Licenses for Dex1B, SynGrasp-1B and UltraDexGrasp data were not checked.

---

## Q4. Pairing human hand or egocentric data with simulated robot hands

### Takeaway
This is the fastest-growing area in 2026. Pipelines take human hand-object data (MoCap, HOI datasets, or egocentric video such as EgoDex and HOT3D), retarget it to robot hands, and physics-correct it in sim with residual RL. They release robot-hand datasets: DexManipNet, DexCanvas, DexEngine, DexSeed and Ego2X.

### Cited Findings
- **ManipTrans / DexManipNet** (arXiv 2503.21860, CVPR 2025). Transfers human bimanual hand-object data to robot hands in sim with residual learning. DexManipNet has 3.3K episodes, including pen capping and bottle unscrewing. — [arXiv](https://arxiv.org/abs/2503.21860)
- **DexMachina** (arXiv 2505.24853, May 2025). Functional retargeting with decaying virtual object controllers. Releases a sim benchmark across several dexterous hands; focuses on articulated objects. — [arXiv](https://arxiv.org/abs/2505.24853)
- **DexCanvas** (arXiv 2510.15786, Oct 2025).
  - 7,000 h of hybrid real and synthetic data, grown from 70 h of MoCap covering 21 manipulation types.
  - An RL-driven MANO hand in sim reproduces 87.5% of demos and records contact points and forces.
  - First release: 111,857 force-annotated trajectories on HuggingFace. Retargeted to 2 robot hands. — [arXiv](https://arxiv.org/abs/2510.15786)
- **PhDHOI** (arXiv 2601.18121, 3DV 2027). Physics-in-the-loop refinement makes DexYCB and HO3D trajectories executable in sim and adds contacts and wrenches. — [arXiv](https://arxiv.org/abs/2601.18121)
- **DexEngine** (arXiv 2611.33579, Nov 2026).
  - Inputs: 9 human hand-object datasets.
  - Output: about 5,200 clips per hand × 4 hands, augmented to 65,000 trajectories (116 h) and 325,000 episodes (578 h) of arm-hand data.
  - Data on HuggingFace (Wongyun/DexEngine). — [arXiv](https://arxiv.org/abs/2611.33579)
- **DexSeed** (arXiv 2611.14092, Nov 2026). Expands human hand-object interaction with interaction-mesh retargeting, then RL finger control in sim; a VLA trained only on the generated data works on a real robot. — [arXiv](https://arxiv.org/abs/2611.14092)
- **Ego2X** (arXiv 2611.24138, Nov 2026).
  - Converts egocentric video to robot data with contact anchors.
  - On EgoDex, 62.9% of contacts are realized, versus 27.9% for the HuRo pipeline.
  - In RoboTwin 2.0, X-VLA post-trained only on Ego2X data rises from 40.5% to 67.0%. — [arXiv](https://arxiv.org/abs/2611.24138)
- **AdaDex / Hybrid Dexterous Mimicking** (arXiv 2610.28628, Oct 2026). Turns a few seconds of MoCap or video hand-object data into adaptable RL skills, including in-hand reorientation with finger gaiting and throw-and-catch; cross-simulator and real transfer. — [arXiv](https://arxiv.org/abs/2610.28628)
- **HRDexDB** (arXiv 2604.14944, Apr 2026). Real 4D data: 3.2K grasp trials over 100 objects across human and multiple robot hands, with egocentric RGB. Real data, not sim. — [arXiv](https://arxiv.org/abs/2604.14944)
- **FullDexArt-Synth** (arXiv 2612.19799, Dec 2026). 6.8 h of synthetic full-body dexterous human interaction with articulated objects (2,566 objects). — [arXiv](https://arxiv.org/abs/2612.19799)

### Inferences
- Ego2X (EgoDex/HOT3D → robot) and DexEngine (9 HOI datasets → 4 hands, public HF data) are the closest analogues to an egocentric-human-to-robot pipeline like EgoVerse.

### Gaps
- Simulator and hand models for DexSeed and Ego2X were not in the abstracts.
- The Ego2X dataset release is only promised.

---

## Best fits for: challenging + fast + dexterous + rigid

What the labels mean:
- **[FAST-DYN]**: the task itself is dynamic or high-speed (catching, throwing, continuous reorientation).
- **[FAST-SIM]**: quick to simulate or train (GPU-parallel, short episodes).
- **[RIGID]**: rigid objects only.

Fields not found are marked "not found". Items marked "NOT VERIFIED" come from my memory, not from this session's sources.

### Ranked candidates

**1. MuJoCo Playground `LeapHandReorient`** (arXiv 2502.08844, Feb 2025) — [FAST-DYN, mild] [FAST-SIM] [RIGID]
- Task: repeatedly reorient a 7 cm cube to random SE(3) targets without dropping it, using a LEAP hand.
- Episode and control:
  - Success tolerance is 0.4 rad; a new target is sampled after each success.
  - Episodes end on a drop or when the hand is stuck.
  - The policy runs at 20 Hz, reduced from 150 Hz.
- Speed: trains in about 30 min on 2× RTX 4090. Simulator is MJX (GPU).
- Difficulty: real-world mean of 7.1 consecutive rotations (median 3.5) over 10 trials. The paper reports per-trial counts of 3, 27, 8, 2, 15, 3, 4, 1, 3, 5; the mean of 7.1 is computed from those.
- Demos: none. It is an RL environment.
- License: Apache-2.0. pip install playground.
- Source: [arXiv HTML](https://arxiv.org/html/2502.08844); LICENSE fetched from github.com/google-deepmind/mujoco_playground.
- Why ranked first: rigid, dexterous, minutes-scale training, has a sim-to-real path, and an open success metric (consecutive goals) with headroom.

**2. Bi-DexHands, ShadowHandCatch\* and ShadowHandOver** (NeurIPS 2022 D&B, arXiv 2206.08686; context, not 2025) — [FAST-DYN] [FAST-SIM] [RIGID for the catch and over tasks]
- Tasks:
  - ShadowHandOver: handover.
  - CatchUnderarm, CatchOver2Underarm and CatchAbreast: throw and catch between two Shadow hands.
  - TwoCatchUnderarm: two objects swapped at the same time.
- Speed: Isaac Gym, "40,000+ mean FPS with 2,048 environments on one RTX 3090".
- Demos: none. It is an RL and MARL benchmark.
- License: Apache-2.0.
- Caveat: Isaac Gym is deprecated.
- Source: [GitHub README](https://github.com/PKU-MARL/DexterousHands)
- 2025 follow-up: "Learning Dexterous Bimanual Catch Skills through Adversarial-Cooperative HARL" (ICRA 2025, arXiv 2502.11437). An adversarial thrower raises throw speed; tested on 15 objects in sim; reports about 2× the catch reward of single-agent baselines. — [arXiv](https://arxiv.org/abs/2502.11437)
- Why ranked high: the most "fast-dynamic" rigid dexterous suite that is ready to run.

**3. Isaac Lab in-hand reorientation (Shadow and Allegro cube) and DexPBT** — [FAST-SIM] [FAST-DYN, mild] [RIGID]
- Verified only that the Isaac Lab LICENSE exists ("Isaac Lab Project Developers"; BSD-3 per my memory, NOT VERIFIED).
- NOT VERIFIED (memory): task IDs such as `Isaac-Repose-Cube-Allegro-Direct-v0` and `Isaac-Repose-Cube-Shadow-Direct-v0`, and that DexPBT (arXiv 2305.12127, 2023) scaled hand-arm reorientation with population-based training.
- The source files I tried returned 404, so I could not confirm episode length or frequency.
- Demos: none.

**4. ManiSkill3 dexterity tasks** (arXiv 2410.00425; 2024 context, actively maintained) — [FAST-SIM]
- Speed: SAPIEN GPU sim plus rendering at "up to 30,000+ FPS" and "10–1000× faster" than other platforms. Demos come from motion planning, RL and teleop for many tasks.
- License: Apache-2.0.
- Verified task: `RotateValveLevel0–4-v1` on the **D'Claw**, with max_episode_steps of 80, 150, 150, 150 and 300.
  - The valve is **articulated**, so it does not meet the rigid-only preference.
- RotateCubeTrifinger is NOT VERIFIED (source path 404).
- Source: [arXiv](https://arxiv.org/abs/2410.00425); `rotate_valve.py` from github.com/haosulab/ManiSkill.

**5. DexMimicGen tasks** (ICRA 2025) — [RIGID for some tasks] [demos: YES]
- Dexterous-hand tasks: BoxCleanup, LiftTray, Coffee, Pouring and CanSortRandom (humanoid with hands), plus DrawerCleanup, which is articulated.
- Large generated demo sets on HuggingFace. Data CC-BY 4.0; code under the NVIDIA Source Code License.
- Simulator: robosuite/MuJoCo, CPU, so not fast-sim.
- Tasks are quasi-static, so not fast-dynamic.
- Pick this if demos for imitation learning are required.
- Source: [GitHub](https://github.com/NVlabs/dexmimicgen)

**6. Dynamic catch and throw research environments (2025–2026)** — [FAST-DYN] [RIGID]
- AdaDex (arXiv 2610.28628): throw-and-catch and finger-gaiting reorientation learned from seconds of human hand-object data, with massively parallel environments.
- DRIS reactive catching (arXiv 2605.09789): catching on a flat plate that gives no passive stabilization; zero-shot sim-to-real. **Not multi-finger.**
- Tele-Catch (arXiv 2603.28427) and CADRE (arXiv 2510.14768): dexterous catching. I saw titles only.
- DexCatch (arXiv 2310.08809, 2023): context.
- Release, license and throughput were not verified for any of these.

**7. PhyDEX** (arXiv 2611.26565) — [FAST-DYN] [RIGID]
- Throwing, with 35K demo trajectories (143 h).
- Very hard: all VLAs tested succeed less than 3% of the time.
- Uses a gripper (grasp generation plus throw), not clearly a multi-finger hand, so it fails the "dexterous" criterion. Listed for the dynamic-rigid angle.

**8. Grasp datasets as pretraining (Dexonomy, BODex, UltraDexGrasp-20M)** — [RIGID] [FAST-SIM for synthesis]
- Static grasps. Fast to synthesize (BODex: millions per day on one GPU), but not dynamic.
- Useful as a prior or for a grasp-then-reorient pipeline.
- Licenses: Dexonomy CC BY-NC 4.0; UltraDexGrasp pipeline open-sourced, data license not checked.

### Recommendation
- **For a fast-to-train, challenging, rigid, dexterous task:**
  - Use MuJoCo Playground LeapHandReorient (Apache-2.0, about 30 min of training, real hardware path).
  - Or Isaac Lab Allegro/Shadow cube repose.
  - Measure consecutive successes; real hardware gets a median of 3.5, so there is headroom.
- **For a genuinely high-speed dynamic task:** Bi-DexHands ShadowHandCatchOver2Underarm or TwoCatchUnderarm (rigid, GPU, 40k+ FPS). It needs the legacy Isaac Gym, or a port.
- **If demonstrations are required:** DexMimicGen tasks (rigid ones: BoxCleanup, LiftTray, CanSort) or DexEngine trajectories (HF). Both are slower and quasi-static.
- I found **no 2025–2026 dataset that combines dynamic dexterous rigid-object tasks with released demos**. That combination looks like an open gap.

### Gaps
- I could not fetch source files to confirm episode lengths or control rates for Isaac Lab, the MuJoCo Playground LEAP environment, or ManiSkill RotateCube. The GitHub API was blocked and raw paths returned 404.
- Reported RL success rates in sim for these environments were not extracted. Only MuJoCo Playground's real-world rotation counts were found.
- DexCatch code availability and license were not found (README 404 at the guessed repo path).
