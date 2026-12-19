# Recent (2025–2026) Simulated Robot Manipulation Demonstration Datasets

Scope: sim manipulation demo datasets released or substantially updated Jan 2025 – Dec 2026 (today 2026-12-19). Sources were the arXiv API (abstracts) and GitHub READMEs fetched in this session. Hugging Face and project pages were **not** fetched (network constraints and limited tool budget). So per-dataset control frequency, episode length and modality details are mostly **unverified**. Anything marked "(unverified / from prior knowledge)" was not checked against a source in this session.

Coordinator follow-up: the user wants a challenging, fast task, ideally with dexterous multi-finger hands and only rigid objects. Each catalog entry therefore has a "Dex / Rigid-only / Ep. length & Hz" line, and Key Question 4 is the requested "Candidates matching dexterous + rigid + fast" section.

---

## Q1. Which 2025–2026 sim manipulation datasets are largest and most used? (Catalog)

### Takeaway
The largest open sim manipulation corpora in 2025–2026 are:
- **Genie Sim 3.0 data**: over 10,000 h.
- **InternData-A1**: 630k trajectories / 7,433 h.
- **MolmoBot-Data**: 1.7M trajectories.
- **RoboCasa365**: about 2,200 h.
- **SynGrasp-1B**: 1B frames.
- **Dex1B**: 1B dexterous demos, mostly grasp/articulation poses.
- **RoboTwin 2.0**: over 100k trajectories.

Most are gripper-based. The large dexterous-hand sim datasets (Dex1B, DexGS 5M, UltraDexGrasp-20M) are grasping-centric, not multi-task VLA corpora.

### Cited Findings

**Large-scale general-purpose (VLA pre-training) sim corpora**

- **InternData-A1** (Shanghai AI Lab / InternRobotics; arXiv 2511.16651, Nov 2025).
  - Scale: over 630k trajectories and 7,433 hours across 4 embodiments, 18 skills, 70 tasks and 227 scenes.
  - Object types: rigid, articulated, deformable and fluid objects.
  - Generation: a "highly autonomous, fully decoupled, and compositional simulation pipeline".
  - Result: a π0-architecture model pre-trained only on InternData-A1 "matches the official π0 across 49 simulation tasks, 5 real-world tasks, and 4 long-horizon dexterous tasks". The paper also reports zero-shot sim-to-real on several tasks.
  - Availability: dataset released; pipeline "will" be open-sourced.
  - Source: [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)
  - Dex: the abstract mentions "long-horizon dexterous tasks", but the embodiment types are not specified in the abstract. Rigid-only: no. Ep. length & Hz: not found.
- **InternVLA-M1 simulation data** (often called InternData-M1) (InternRobotics; arXiv 2510.13778, Oct 2025).
  - Scale: a simulation engine was built to collect 244K pick-and-place episodes over 200 tasks and 3K+ objects.
  - Results: +6.2% average improvement in sim. With synthetic co-training, real-world cluttered pick-and-place improves by +20.6% on unseen objects and configurations.
  - Source: [arXiv 2510.13778](https://arxiv.org/abs/2510.13778)
  - Dex: no (gripper pick-and-place, inferred from the task type). Rigid-only: likely yes (pick-and-place), but not verified.
- **Genie Sim 3.0 dataset** (AgiBot; arXiv 2601.02078, Jan 2026).
  - Scale: an open-source dataset of more than 10,000 hours of synthetic data across over 200 tasks.
  - Generation: an LLM-powered "Genie Sim Generator" builds scenes from natural language. The README describes automated collection with cuRobo v2 trajectory planning in Isaac Sim 6.2, plus Pico VR teleop collection to HDF5.
  - Result: claims "robust zero-shot sim-to-real transfer" and that synthetic data "can serve as an effective substitute for real-world data under controlled conditions".
  - License: Mozilla Public License 2.0 for data and code in `source/geniesim_*` and `source/data_collection`.
  - Earlier release: synthetic data for 10 manipulation tasks was published for the AgiBot World Challenge 2025.
  - Sources: [arXiv 2601.02078](https://arxiv.org/abs/2601.02078); [GitHub README](https://github.com/AgibotTech/genie_sim)
  - Dex: the README mentions a Wuji (dexterous hand) SDK launcher for teleop, so hands are supported. The dataset composition by end-effector is not verified. Rigid-only: unknown. Hz: not found.
- **Genie Sim Benchmark** (arXiv 2611.15020, Nov 2026). Real-to-sim fidelity study: across 22 robot-task pairs, π0.5 policies show a sim–real score correlation of 0.9686 (MAE 0.0405). — [arXiv 2611.15020](https://arxiv.org/abs/2611.15020)
- **MolmoBot-Data / MolmoBot-Engine** (AI2; arXiv 2603.16861, Mar 2026).
  - Scale: 1.7 million expert trajectories for articulated-object manipulation and pick-and-place, procedurally generated in MolmoSpaces.
  - Robots: Franka FR3 (tabletop) and Rainbow RB-Y1 (mobile).
  - Result: zero-shot sim-to-real with no real fine-tuning. Real tabletop pick-and-place reaches 79.2% vs π0.5 at 39.2%, across 4 settings.
  - Availability: fully open-source; data on HF `allenai/MolmoBot-Data`.
  - Sources: [arXiv 2603.16861](https://arxiv.org/abs/2603.16861); [GitHub](https://github.com/allenai/molmobot)
  - Dex: no (grippers). Rigid-only: no (articulated objects included).
- **RoboCasa365** (RoboCasa team, UT Austin / NVIDIA per the RoboCasa lineage (unverified); arXiv 2603.04356, Mar 2026; v1.0 released 2026-02-18).
  - Scale: 365 tasks, 2,500 kitchen environments, over 600 h of human (teleop) demos and over 1,600 h of synthetically generated demos. The README states "2200+ hours" total.
  - Setting: household mobile manipulation.
  - License: code MIT; assets and datasets CC BY 4.0.
  - Sources: [arXiv 2603.04356](https://arxiv.org/abs/2603.04356); [GitHub README](https://github.com/robocasa/robocasa)
  - Dex: no (gripper mobile manipulators, per prior knowledge (unverified)). Rigid-only: no (articulated kitchen fixtures).
- **RoboTwin 2.0** (arXiv 2506.18088, Jun 2025).
  - Assets and tasks: object library RoboTwin-OD with 731 instances across 147 categories; 50 dual-arm tasks; 5 embodiments.
  - Generation: MLLM-generated task code with simulation-in-the-loop refinement.
  - Domain randomization: clutter, lighting, background, table height and language.
  - Results: synthetic data plus 10 real demos gives +367% relative over the 10-demo baseline. Zero-shot synthetic-only gives +228%.
  - Data and license: over 100,000 pre-collected trajectories on HF; MIT license; images often 240x320.
  - Sources: [arXiv 2506.18088](https://arxiv.org/abs/2506.18088); [GitHub README](https://github.com/robotwin-Platform/RoboTwin)
  - Simulator: SAPIEN (prior knowledge (unverified)). Dex: no (bimanual grippers, e.g. aloha_agilex). Rigid-only: mostly rigid, plus some articulated objects (unverified).
- **RoboTwin (1.0)** (CVPR 2025; arXiv 2504.13059). Generative digital twins from single 2D images, with LLM code generation for dual-arm tasks. — [arXiv 2504.13059](https://arxiv.org/abs/2504.13059)

**Grasp-centric synthetic corpora**

- **SynGrasp-1B / GraspVLA** (PKU-EPIC / Galbot; arXiv 2505.03233, May 2025).
  - Scale: a billion-frame grasping dataset generated in simulation with photorealistic rendering and extensive domain randomization.
  - Result: GraspVLA shows zero-shot generalization in real and sim benchmarks.
  - Availability: dataset released on HF `vegebirrd/SynGrasp-1B`. The repo shows a CC BY-NC 4.0 license badge.
  - Sources: [arXiv 2505.03233](https://arxiv.org/abs/2505.03233); [GitHub](https://github.com/PKU-EPIC/GraspVLA)
  - Dex: no (parallel gripper; Franka per prior knowledge (unverified)). Rigid-only: yes in practice (grasping of rigid objects; unverified). Ep. length/Hz: not found.
- **Dex1B** (UCSD, Jianglong Ye et al.; arXiv 2506.17198, RSS 2025 per prior knowledge (unverified)).
  - Scale: one billion demonstrations for dexterous grasping and articulation, produced with a generative model that uses geometric constraints.
  - Result: validated in sim and on a real robot.
  - Sources: [arXiv 2506.17198](https://arxiv.org/abs/2506.17198); [project](https://jianglongye.com/dex1b)
  - Dex: yes. Rigid-only: no (articulation task included); the grasping subset is rigid.
- **UltraDexGrasp-20M** (arXiv 2603.05312, Mar 2026).
  - Scale: 20M frames across 1,000 objects for bimanual dexterous grasping with multiple grasp strategies.
  - Generation: optimization-based grasp synthesis plus planning-based demo generation.
  - Result: a point-cloud policy trained only on synthetic data achieves "robust zero-shot sim-to-real transfer".
  - Source: [arXiv 2603.05312](https://arxiv.org/abs/2603.05312)
  - Dex: yes (bimanual). Rigid-only: yes (grasping; inferred).
- **DexGS** (wmtlab; arXiv 2612.18062, Dec 2026).
  - Scale: 5 million synthetic dynamic multi-fingered grasp-approach trajectories.
  - Generation: a Reverse Trajectory Strategy plans backward from verified static grasps.
  - Result: pre-training plus 25% of human demos beats from-scratch training on the full real dataset. Deployed for tabletop grasping and human-to-robot handover.
  - Code/data: github.com/wmtlab/DexGS.
  - Source: [arXiv 2612.18062](https://arxiv.org/abs/2612.18062)
  - Dex: yes. Rigid-only: yes (inferred). "Dynamic" here means the approach trajectory.
- **Dexonomy** (arXiv 2504.18829, Apr 2025). Synthesizes contact-rich, physically validated grasps for all GRASP-taxonomy types for any articulated hand. — [arXiv 2504.18829](https://arxiv.org/abs/2504.18829)
- **ScaleADFG** (arXiv 2511.09602). Affordance-based functional grasp dataset: 5 tool categories, over 1,000 shapes × 15 scales, over 60k grasps per hand for 2 dexterous hands. — [arXiv 2511.09602](https://arxiv.org/abs/2511.09602)

**Benchmarks with demo data (LIBERO variants, dexterous benchmarks, BEHAVIOR, articulated objects)**

- **LIBERO-PRO** (arXiv 2510.03827, Oct 2025). Perturbs objects, initial states, instructions and environments. Models above 90% on standard LIBERO collapse to 0.0%. — [arXiv 2510.03827](https://arxiv.org/abs/2510.03827)
- **LIBERO-Plus** (arXiv 2510.13626, Oct 2025). 7 perturbation dimensions; performance drops from 95% to below 30%; models largely ignore language. — [arXiv 2510.13626](https://arxiv.org/abs/2510.13626)
- **LIBERO-Pro2.0** (arXiv 2610.24587, Oct 2026). 22 static perturbations and 20 runtime interventions, giving 1,648 shifted task instances. Adds 39,390 training trajectories (model-generated and human). 17 policies show an average 26.5 pp drop. — [arXiv 2610.24587](https://arxiv.org/abs/2610.24587)
- Other 2026 LIBERO variants (evaluation-focused): LIBERO-X (2602.06556; adds a teleop training set), LIBERO-Para (2603.28301), LIBERO-VPro (2609.24350), LIBERO-RIG (2610.18843), LIBERO-MOR (2611.28867). — [arXiv listing via API](https://arxiv.org/abs/2602.06556)
- **HandsOn** (arXiv 2610.26765, Oct 2026).
  - Embodiments: 5 arms and 6 dexterous hands.
  - Assets and data: about 200 rigid, articulated and deformable assets; 18,000 curated human demonstrations; 66 tasks (Core-50 plus Transfer-16).
  - Result: the best multi-task policy reaches 29.1% on Core-50.
  - Source: [arXiv 2610.26765](https://arxiv.org/abs/2610.26765)
  - Dex: yes. Rigid-only: no, but rigid subsets likely exist.
- **DexBioLab** (arXiv 2610.13643). 14 lab tasks with dexterous tool use on 4 embodiments, built on mjlab (MuJoCo) with parallel FSM demo generation and Gaussian-splat backgrounds. — [arXiv 2610.13643](https://arxiv.org/abs/2610.13643)
- **BEHAVIOR Challenge 2025 / 2026** (BEHAVIOR-1K, Stanford).
  - Setting: long-horizon household mobile manipulation; the 2026 challenge covers 100 tasks.
  - Results: the 2025 2nd-place π0.5-based solution reached a validation Q-score of 0.345. The 2026 2nd place, built on Cosmos 3 (a world-action model), reached a private-test Q-score of 0.615 and 41.2% full-task success.
  - The size of the challenge demo dataset was not verified this session.
  - Sources: [arXiv 2512.10071](https://arxiv.org/abs/2512.10071); [arXiv 2611.13818](https://arxiv.org/abs/2611.13818)
- **ArticuBot** (arXiv 2503.03045, RSS 2025 per prior knowledge (unverified)). 42.3k sampling/motion-planning demos over 322 articulated objects, with zero-shot sim2real on Franka and mobile X-Arm. — [arXiv 2503.03045](https://arxiv.org/abs/2503.03045)
- **RoboMIND 2.0** (arXiv 2512.24653, Dec 2025). Mainly a real dataset: 310K dual-arm trajectories, 6 embodiments, 739 tasks. It also releases a **20K-trajectory simulated digital-twin dataset**. — [arXiv 2512.24653](https://arxiv.org/abs/2512.24653)

**Older foundational context (pre-2025, context only)**
- DexMimicGen (arXiv 2410.24185, Oct 2024): automated bimanual dexterous humanoid data generation from a few human demos. — [arXiv 2410.24185](https://arxiv.org/abs/2410.24185)
- LIBERO, RLBench, ManiSkill2/3, original RoboCasa (2024) and MimicGen (2023) are the bases that several 2025–2026 entries extend. Not re-verified here.

### Inferences
- By hours, Genie Sim 3.0 (over 10k h) and InternData-A1 (7.4k h) are the largest general multi-task sim corpora. By trajectory count, MolmoBot-Data (1.7M) leads.
- "Most used" is hard to measure. LIBERO (plus variants) and RoboTwin 2.0 are the most common *benchmarks* in 2025–2026 VLA papers, judging by how many LIBERO-derived benchmark papers exist (at least 9 in the arXiv search). For *pre-training data*, InternData-A1 and Genie Sim are positioned as alternatives to real π-style data.
- Demo generation has shifted from teleop toward **motion-planning plus LLM/MLLM-generated task code** (RoboTwin 2.0, Genie Sim, InternData) and **procedural scene generation** (MolmoBot). Human teleop remains a minority (for example, RoboCasa365's 600 h).

### Gaps
- Control frequency and episode length were not verified for any dataset (Hugging Face dataset cards not fetched).
- Embodiment lists for InternData-A1 (4 embodiments) and the Genie Sim 3.0 data are not confirmed.
- Simulators were not verified for InternData-A1 (believed Isaac Sim, unverified), GraspVLA and Dex1B.
- These candidates were not covered: NVIDIA GR00T / Isaac Lab synthetic datasets (e.g. GR00T-N1 sim data, DreamGen), ManiSkill3 demo releases, ARIO, DexGraspNet 2.0/3.0 (the title search returned nothing), and BEHAVIOR-1K challenge dataset size.

---

## Q2. How does their scale compare to real-world datasets (OXE, DROID, AgiBot World)?

### Takeaway
The largest 2025–2026 sim corpora (7k–10k+ hours; up to 1.7M trajectories) now match or exceed flagship real datasets in raw size. They cover far fewer embodiments and narrower physics.

### Cited Findings
- InternData-A1 has 630k trajectories / 7,433 h, and the paper says synthetic data alone can "match the performance of the strongest π-dataset" for pre-training. — [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)
- Genie Sim 3.0 has over 10,000 h over 200+ tasks. — [arXiv 2601.02078](https://arxiv.org/abs/2601.02078)
- MolmoBot-Data has 1.7M trajectories. — [arXiv 2603.16861](https://arxiv.org/abs/2603.16861)
- For comparison, RoboMIND 2.0 (real) has 310K trajectories. — [arXiv 2512.24653](https://arxiv.org/abs/2512.24653)
- Real-dataset reference figures (prior knowledge, not re-verified this session): Open X-Embodiment has about 1M+ trajectories across 22 embodiments; DROID has about 76k trajectories / about 350 h; AgiBot World has over 1M trajectories.

### Inferences
- Sim datasets reach real-dataset scale at far lower cost. Their diversity is bounded by asset libraries (e.g. 731 RoboTwin objects, 3K+ InternVLA-M1 objects) and by a handful of embodiments (at most about 5 per dataset).

### Gaps
- Exact OXE, DROID and AgiBot World statistics were not re-fetched this session.

---

## Q3. What evidence shows sim training transfers to real robots?

### Takeaway
Several 2025–2026 papers claim zero-shot sim-to-real with sim-only training:
- MolmoBot: 79.2% vs π0.5 at 39.2%.
- GraspVLA.
- InternData-A1.
- Genie Sim 3.0.
- UltraDexGrasp.
- ArticuBot.

Others show large co-training gains: RoboTwin 2.0 (+367% relative with 10 real demos), InternVLA-M1 (+20.6% on unseen objects) and DexGS.

### Cited Findings
- MolmoBot reaches 79.2% real tabletop pick-and-place zero-shot vs 39.2% for π0.5. It also opens doors and drawers zero-shot on the RB-Y1. — [arXiv 2603.16861](https://arxiv.org/abs/2603.16861)
- InternData-A1 (sim-only) matches π0 on 5 real-world tasks and shows "surprisingly zero-shot sim-to-real transfer" on several tasks. — [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)
- RoboTwin 2.0: +367% relative with synthetic data plus 10 real demos; +228% zero-shot synthetic-only. — [arXiv 2506.18088](https://arxiv.org/abs/2506.18088)
- InternVLA-M1: synthetic co-training gives +20.6% on unseen objects in real cluttered pick-and-place. — [arXiv 2510.13778](https://arxiv.org/abs/2510.13778)
- Genie Sim 3.0 claims robust zero-shot sim-to-real. Genie Sim Benchmark reports 0.9686 sim–real score correlation. — [arXiv 2601.02078](https://arxiv.org/abs/2601.02078); [arXiv 2611.15020](https://arxiv.org/abs/2611.15020)
- UltraDexGrasp: a sim-only bimanual dexterous grasp policy transfers zero-shot. — [arXiv 2603.05312](https://arxiv.org/abs/2603.05312)
- DexGS: sim pre-training plus 25% of real demos beats training on 100% real demos. — [arXiv 2612.18062](https://arxiv.org/abs/2612.18062)
- An empirical study with over 10k real trials examines domain randomization, photorealistic rendering, physics realism and RL updates as drivers of sim-to-real for VLAs. — [arXiv 2603.22876](https://arxiv.org/abs/2603.22876)
- Caution: the LIBERO-PRO and LIBERO-Plus results show that high sim-benchmark scores can reflect memorization. — [arXiv 2510.03827](https://arxiv.org/abs/2510.03827)

### Inferences
- Zero-shot transfer evidence is strongest for grasping and pick-and-place of rigid objects and for articulated opening. Contact-rich dexterous and deformable tasks show weaker or less-quantified transfer.

### Gaps
- Most transfer claims are self-reported by the dataset authors. No independent replication was found.

---

## Q4. Candidates matching dexterous + rigid + fast

### Takeaway
No 2025–2026 sim dataset found here is simultaneously large-scale, multi-fingered, rigid-only **and** focused on high-speed dynamic motion.

The closest fits are:
- **DexGS**: 5M dynamic multi-fingered grasp-approach trajectories, rigid objects, includes handover.
- **UltraDexGrasp-20M**: bimanual dexterous, rigid, 1,000 objects.
- **Dex1B**: grasp subset, rigid.
- Dynamic catching / throwing / handover environments, which are generated by RL rather than released as datasets: impact-aware dexterous catching (2609.29020), bimanual dexterous catching with HARL (2502.11437), DyDexHandover in Isaac Sim (2509.17350).

These are rigid-object, multi-finger, short-horizon and fast to simulate. They are good candidates for a "challenging, fast" task where you generate your own data with an RL teacher.

### Cited Findings
- **DexGS**: 5M dynamic multi-fingered grasp-approach trajectories, planned backward from verified static grasps. Used for tabletop grasping and human-to-robot handover. Code and data released. — [arXiv 2612.18062](https://arxiv.org/abs/2612.18062)
- **UltraDexGrasp-20M**: 20M frames, 1,000 objects, bimanual dexterous grasping, zero-shot sim-to-real. — [arXiv 2603.05312](https://arxiv.org/abs/2603.05312)
- **Dex1B**: 1B dexterous demos (grasping plus articulation). — [arXiv 2506.17198](https://arxiv.org/abs/2506.17198)
- **Outcome-Sensitive Motion Search** for impact-aware dexterous catching of fast-moving objects. An RL teacher produces demos that are repaired and filtered for an IL student, and the student beats the teacher (simulation only). — [arXiv 2609.29020](https://arxiv.org/abs/2609.29020)
- **Bimanual dexterous catching via HARL**: an adversarial thrower agent increases throw speed; evaluated on 15 objects in sim; about 2x the catching reward of single-agent baselines. — [arXiv 2502.11437](https://arxiv.org/abs/2502.11437)
- **DyDexHandover**: dual-arm dexterous throw-and-catch in Isaac Sim with an RGB-only policy; about 99% success on training objects and 75% on unseen objects. — [arXiv 2509.17350](https://arxiv.org/abs/2509.17350)
- **Grasp-to-Act**: dynamic tool-use (hammering, sawing and similar) with a 16-DoF hand and zero-shot sim-to-real. Tool-use rather than high-speed motion. — [arXiv 2602.20466](https://arxiv.org/abs/2602.20466)
- **HandsOn**: 6 dexterous hands, 18k human demos, includes rigid assets. It is multi-task and long-horizon rather than fast, but a rigid-only subset could be selected. — [arXiv 2610.26765](https://arxiv.org/abs/2610.26765)
- **Not matching**: InternData-A1 (includes deformables and fluids), MolmoBot (articulated objects, grippers), RoboCasa365 and BEHAVIOR (long-horizon, articulated, grippers), RoboTwin 2.0 (grippers), SynGrasp-1B (gripper only).

### Inferences
- "Fast" as *dynamic motion*: dexterous catching and in-air handover are the clearest challenging, fast, rigid-only multi-finger tasks. They currently live as RL environments (Isaac Sim/Gym), not as large released demo datasets.
- "Fast" as *quick to simulate and train*: short-horizon rigid dexterous grasping (DexGS, UltraDexGrasp, Dex1B) offers the most data at the cheapest per-episode cost.
- A practical path is to start from the DexGS or UltraDexGrasp data and pipelines, and add a dynamic catching or handover task from 2502.11437, 2509.17350 or 2609.29020.

### Gaps
- Episode length and control frequency for DexGS, UltraDexGrasp, Dex1B and the catching papers were not found in abstracts. Check the GitHub/HF cards.
- Whether code and environments are released for the catching papers (2609.29020, 2502.11437) is unverified.
- Dexterous hand models (e.g. Shadow, Allegro, LEAP, Inspire) per dataset are unverified; only Grasp-to-Act states "16-DoF".
