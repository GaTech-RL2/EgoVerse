# Simulated Navigation / Mobile-Manipulation Data, 3D Scene & Asset Datasets, and Simulator Platforms (2025–2026)

Method note: Sources were the arXiv API (abstracts and comments fields) and GitHub READMEs (raw.githubusercontent.com). Hugging Face, project pages and other hosts were not checked. Every figure below comes from an abstract or README. Figures that appear only in a README, or that I could not confirm, are marked **[README-only]** or **[unverified]**. Dates are arXiv first-submission dates. The venue is given only when the arXiv comment field states it. Today is 2026-12-19.

## Q1. Navigation / VLN / mobile-manipulation simulated trajectory datasets released 2025–2026

### Takeaway
Simulated navigation data grew roughly 10x between 2025 and 2026. In 2025 the corpora were mostly Habitat/Isaac-based sets of about 1M samples (NavDP, InternData-N1, NavFoM's 8M mixed samples). By late 2026 they were Gaussian-splat or neural-rendered "data engines" with tens of thousands of scenes and more than 10M samples (Image2Sim, IndoorUAV-v2, GN-Matrix). Shanghai AI Lab's InternRobotics stack (GRScenes → InternScenes → NavDP/InternData-N1 → InternVLA-N1/DualVLN) is the most complete open pipeline. For mobile manipulation, the largest sim data sources are BEHAVIOR-1K (the challenge grew from 50 tasks in 2025 to 100 in 2026), RoboCasa365 (~2,200 h) and MolmoSpaces/MolmoBot (1.7M trajectories).

### Cited Findings
**Navigation / VLN (indoor, ground robots)**
- **NavDP** (arXiv 2505.08712, May 2025). A navigation diffusion policy trained only in simulation, with zero-shot sim-to-real transfer across embodiments. Its sim data-generation pipeline produced a dataset of "over one million meters of navigation experience across 3,000 scenes". Observations are local RGB-D, with privileged-information critic supervision. Dataset and code are public. — [arXiv 2505.08712](https://arxiv.org/abs/2505.08712)
- **X-NavDP** (2607.28560, Jul 2026). RL post-training (GQRM) of NavDP across heterogeneous embodiments. Success rose from 61.20% to 84.28% in sim and from 10% to 65% on real-world hard cases. — [arXiv 2607.28560](https://arxiv.org/abs/2607.28560)
- **InternData-N1 / InternVLA-N1** (InternNav toolbox). The README describes InternData-N1 as "3k+ scenes and 830k VLN data covering diverse embodiments and scenes", licensed CC BY-NC-SA 4.0 in LeRobot-style format. The InternVLA-N1 technical report was released 2025/10, training code 2025/12, and InternNav v0.3.0 in 2026/01. The README also lists GRScenes-100, R2R, RxR, ClutteredEnv and InternScenes datasets, and VL-LN Bench (2025/12). **[README-only for the 830k / 3k+ figures]** — [InternNav README](https://github.com/InternRobotics/InternNav)
- **DualVLN, "Ground Slow, Move Fast"** (2512.08186, Dec 2025). This appears to be the arXiv paper behind InternVLA-N1's dual-system design: the README cites "wei2026ground" (ICRA 2026), which is an inference on my part. A VLM System 2 predicts mid-term waypoint/pixel goals and a DiT System 1 produces smooth trajectories. It "outperforms prior methods across all VLN benchmarks". — [arXiv 2512.08186](https://arxiv.org/abs/2512.08186)
- **VL-LN Bench** (2512.22342, Dec 2025). Long-horizon goal-oriented navigation with active dialogs (Interactive Instance Goal Navigation). The InternNav README describes it as "large-scale dialog-trajectory collection". — [arXiv 2512.22342](https://arxiv.org/abs/2512.22342); [InternNav README](https://github.com/InternRobotics/InternNav)
- **NavFoM, Embodied Navigation Foundation Model** (2509.12129, Sep 2025, PKU-EPIC). Trained on "eight million navigation samples" covering quadrupeds, drones, wheeled robots and vehicles. Tasks are VLN, object search, tracking and driving. Reports SOTA or competitive results without task-specific fine-tuning. — [arXiv 2509.12129](https://arxiv.org/abs/2509.12129)
- **StreamVLN** (2507.05240, ICRA 2026). A streaming Video-LLM VLN model with slow-fast context. It reports SOTA on VLN-CE with low latency. It is a model, not mainly a dataset. — [arXiv 2507.05240](https://arxiv.org/abs/2507.05240)
- **VLN-R1** (2506.17221, Jun 2025). Built the **VLN-Ego** dataset in Habitat, then SFT followed by GRPO RFT. Strong VLN-CE results. — [arXiv 2506.17221](https://arxiv.org/abs/2506.17221)
- **SD-OVON** (2505.18881, May 2025). A generation pipeline for open-vocabulary object navigation in dynamic scenes, with a Habitat plugin. Episode sets are SD-OVON-3k and SD-OVON-10k. Built from 2.5k photo-realistic real-world scans and 0.9k manipulable object models. — [arXiv 2505.18881](https://arxiv.org/abs/2505.18881)
- **SPAN-Nav** (2603.09163, Mar 2026). Releases "4.2 million occupancy annotations" across indoor and outdoor scenes and multiple navigation tasks. SOTA on three benchmarks. — [arXiv 2603.09163](https://arxiv.org/abs/2603.09163)
- **GN0 / GN-Matrix / GN-Bench** (2606.03682, Jun 2026). An automated large-scale VLN data pipeline (GN-Matrix) on a 3DGS simulation engine. GN-Bench is BEV-based and includes dynamic 3DGS avatars. Training is SFT, then DAgger, then RL. Outperforms SOTA on GN-Bench and VLN-CE. The abstract gives no scale figures. — [arXiv 2606.03682](https://arxiv.org/abs/2606.03682)
- **Image2Sim** (2607.05765, Jul 2026). A neural simulator: a feed-forward feature-Gaussian model plus one-step pixel flow, turning posed RGB-D sequences into interactive scenes. It converted videos and images into "nearly 20K interactive scenes" and "more than 10 million navigation training samples". Models trained only in these environments improve on major benchmarks and transfer zero-shot to the real world. — [arXiv 2607.05765](https://arxiv.org/abs/2607.05765)
- **Habitat-GS** (2604.12626, ECCV 2026). Habitat-Sim extended with 3DGS rendering and drivable Gaussian avatars. PointNav agents trained on 3DGS scenes generalize better across domains. — [arXiv 2604.12626](https://arxiv.org/abs/2604.12626)
- **World2Minecraft** (2604.27578, Apr 2026). Converts real scenes into Minecraft environments for VLN. Its MinecraftOcc set has 100,165 images from 156 indoor scenes. — [arXiv 2604.27578](https://arxiv.org/abs/2604.27578)

**Navigation (aerial / outdoor), for context**
- **IndoorUAV-v2** (2612.20084, Dec 2026). 10,000 indoor scenes reconstructed with 2DGS in Unreal Engine 5, with 6-DoF flight dynamics. Contains 2.7M long-horizon VLN tasks and 3.1M fine-grained VLA tasks. Claims to be the "largest dataset to date for indoor vision-language UAV navigation". Data is "will be" public. — [arXiv 2612.20084](https://arxiv.org/abs/2612.20084)
- **NavGen** (2609.30770, Sep 2026). Uses text-to-video generative models as the data engine: about 400K VLN episodes, indoor and outdoor. Reaches 75% real-world flight success. — [arXiv 2609.30770](https://arxiv.org/abs/2609.30770)

**Mobile manipulation in large scenes**
- **BEHAVIOR Challenge 2025** (NeurIPS 2025). 50 long-horizon household tasks in OmniGibson that require bimanual manipulation and navigation. The 1st-place π0.5-based solution scored 26% q-score; the 2nd-place Openpi Comet reached 0.345 validation Q. — [arXiv 2512.06951](https://arxiv.org/abs/2512.06951); [arXiv 2512.10071](https://arxiv.org/abs/2512.10071)
- **BEHAVIOR Challenge 2026**. 100 tasks on the R1Pro mobile manipulator, half of them new. One team reports "about one pass over the 211M frames of the demonstrations". Reported results:
  - 2nd place (Cosmos 3 world-action model): mean Q 0.613 and 40.9% full-task success in self-evaluation.
  - 9th place: 0.446 Q.
  - Mixture-of-Policies routing: 30.4% success, Q 0.481.
  The total demo count and hours are **[unverified]**: I could not reach the BEHAVIOR site. — [arXiv 2611.14432](https://arxiv.org/abs/2611.14432); [arXiv 2611.13818](https://arxiv.org/abs/2611.13818); [arXiv 2612.00939](https://arxiv.org/abs/2612.00939)
- **BEHAVIOR-1K derivatives (2026).**
  - **ManiUnit** (2610.12089): 137,899 skill segments, 21 skill types and 417 subtasks drawn from 50 BEHAVIOR-1K activities. A skill policy reaches 78.7% vs 49.3% for a task policy, and full-task success rises from 4.0% to 18.0% with a planner.
  - **BEHAVIOR-Spatial** (2610.34051): 3,256 spatial QA, 1,240 grounding queries, and 14 manipulation plus 10 navigation action tasks.
  — [arXiv 2610.12089](https://arxiv.org/abs/2610.12089); [arXiv 2610.34051](https://arxiv.org/abs/2610.34051)
- **RoboCasa365** (2603.04356, ICLR 2026). 365 tasks across 2,500 kitchen environments, with more than 600 h of human demos and more than 1,600 h of synthetically generated demos for household mobile manipulation. — [arXiv 2603.04356](https://arxiv.org/abs/2603.04356)
- **MolmoSpaces** (2602.11337, Feb 2026, AI2).
  - Scale: more than 230k indoor environments, from handcrafted to procedurally generated multiroom houses. 130k annotated assets, including 48k manipulable objects with 42M stable grasps.
  - Simulator-agnostic: MuJoCo, Isaac, ManiSkill.
  - MolmoSpaces-Bench has 8 tasks and shows sim-to-real correlation R=0.96.
  — [arXiv 2602.11337](https://arxiv.org/abs/2602.11337)
- **MolmoBot** (2603.16861, Mar 2026). MolmoBot-Engine plus **MolmoBot-Data**: 1.7M expert trajectories of articulated-object manipulation and pick-and-place. Transfers zero-shot to the real world on Franka FR3 and RB-Y1 mobile manipulators. Tabletop pick-place reaches 79.2% vs 39.2% for π0.5. — [arXiv 2603.16861](https://arxiv.org/abs/2603.16861)
- **MoMaGen** (2510.18316, ICLR 2026). Constrained-optimization demo generation for multi-step bimanual mobile manipulation, enforcing reachability and visibility. Policies train from a single source demo, and 40 real demos are enough for fine-tuning. — [arXiv 2510.18316](https://arxiv.org/abs/2510.18316)
- **SimVLA** (2610.11248, Oct 2026). Datasets: SimAction (35 mobile-manipulation tasks composed from atomic skills), SimVQA and SimDeploy. Transfers zero-shot to real homes and beats a policy trained on 50 in-domain real demos. — [arXiv 2610.11248](https://arxiv.org/abs/2610.11248)
- **MoMa-NMP / MoMa-DemoSmith** (2611.29913, Nov 2026). "Millions" of whole-body mobile-manipulator trajectories in procedurally generated scenes. 87.0% success in sim and 77.5% across 80 real trials. — [arXiv 2611.29913](https://arxiv.org/abs/2611.29913)
- **MarketGen** (2511.21161, Nov 2025). Procedurally generated supermarkets with more than 1,100 goods and facility assets. Includes an In-Aisle Item Collection mobile-manipulation benchmark. — [arXiv 2511.21161](https://arxiv.org/abs/2511.21161)
- **LabUtopia** (2505.22634, NeurIPS 2025 D&B). A lab-scene simulator (LabSim, LabScene, LabBench) with 30 tasks and more than 200 scene and instrument assets, up to long-horizon mobile manipulation. — [arXiv 2505.22634](https://arxiv.org/abs/2505.22634)
- **InternData-A1** (2511.16651, Nov 2025), for context on manipulation. More than 630k trajectories and 7,433 h across 4 embodiments, 70 tasks and 227 scenes. π0 pre-trained only on it matches official π0. — [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)

**Labeled older context (2024)**
- Uni-NaVid (2412.06224): 3.6M navigation samples across 4 sub-tasks. NaVILA (2412.04453) is a legged VLA for navigation. GRUtopia (2407.10943) is the predecessor of InternUtopia. — [arXiv 2412.06224](https://arxiv.org/abs/2412.06224); [arXiv 2412.04453](https://arxiv.org/abs/2412.04453); [arXiv 2407.10943](https://arxiv.org/abs/2407.10943)

### Inferences
- The center of gravity in navigation data has moved from mesh simulators (Habitat/Isaac) to reconstructed or neural-rendered environments (3DGS/2DGS, video generation). The stated goal is closing the visual sim-to-real gap while scaling to 10k–20k scenes.
- For an egocentric project, the 2026 BEHAVIOR demonstrations (211M frames, R1Pro, egocentric and wrist cameras implied) and MolmoBot-Data are the largest open mobile-manipulation sim corpora I found. Modalities beyond RGB were not verified.

### Gaps
- I could not verify the exact InternData-N1 composition (episodes vs. samples, embodiments) or the InternVLA-N1 benchmark numbers: the technical report PDF and HF card were not fetched.
- I found no 2025–2026 Habitat 3.0 follow-up dataset from Meta, nor any NavBench paper with dataset scale, in the searches run.
- For the BEHAVIOR 2025/2026 datasets, total demo count, hours, modalities and license were not reachable (behavior.stanford.edu not fetched).
- Scale for GN-Matrix and the VL-LN dialog trajectories is not stated in the abstracts.

## Q2. Interactive scene and asset datasets (newest and largest)

### Takeaway
The largest **scene** collections are:
- MolmoSpaces: more than 230k environments.
- GRScenes: 100k scenes per the README, but only GRScenes-100 is clearly public.
- InternScenes: about 40k scenes and 1.96M objects (NeurIPS 2025).
- Image2Sim: about 20k neural scenes.
- IndoorUAV-v2: 10k 2DGS scenes.

Agentic or LLM generators (SceneSmith, Holodeck 2.0, HomeWorld) have largely replaced the ProcTHOR/Holodeck approach. The largest articulated-object set is now **RealMobility-117K** (Nov 2026, 117,130 assets). This is far beyond PartNet-Mobility-scale human-authored sets such as Artiverse (5.4K) and ArtVIP.

### Cited Findings
**Scene datasets / generators**
- **InternScenes** (2509.10813, NeurIPS 2025).
  - Scale: about 40,000 scenes, 1.96M 3D objects, 15 scene types, 288 classes, and 41.5 objects per region on average.
  - Sources: real scans (real-to-sim), procedural scenes and designer scenes. Collisions are resolved by physics.
  - Benchmarks: layout generation and PointNav.
  - Release status: the README says InternScenes-Real2Sim v1.0 (2025/07) is released with trajectories, and **InternScenes-Synthetic is not yet released**. Renders through Isaac Sim, and claims to be "roughly 10 times larger than existing datasets".
  — [arXiv 2509.10813](https://arxiv.org/abs/2509.10813); [InternScenes README](https://github.com/InternRobotics/InternScenes)
- **GRScenes / InternUtopia** (formerly GRUtopia). GRUtopia 2.0 shipped in 2025-02 and the project was renamed InternUtopia (2.2.0) in 2025-07. The README says GRScenes "includes 100k interactive finely annotated scenes" across 89 scene categories. The publicly downloadable curated set is **GRScenes-100**: gated access, CC BY-NC-SA, with procedural generation via Infinigen. **[100k figure README-only. GRScenes-100 is the confirmed release.]** — [InternUtopia README](https://github.com/InternRobotics/InternUtopia)
- **MolmoSpaces** (2602.11337). More than 230k indoor environments and 130k assets (48k manipulable, 42M grasps), simulator-agnostic. This is the largest robot-ready scene ecosystem found. — [arXiv 2602.11337](https://arxiv.org/abs/2602.11337)
- **SceneSmith** (2602.09153, ICML 2026 Spotlight). Agentic VLM pipeline (designer, critic and orchestrator agents) for simulation-ready indoor scenes.
  - Generates 3–6x more objects than prior methods, with less than 2% collisions and 96% stability under physics.
  - Users preferred it 92% of the time for realism and 91% for prompt faithfulness.
  - Supports automatic robot policy evaluation.
  — [arXiv 2602.09153](https://arxiv.org/abs/2602.09153)
- **HomeWorld** (2606.06390, Jun 2026). Whole-home, floorplan-to-furnished generation trained on 300K real floorplans. Plans to release the floorplan dataset and 5K fully furnished scenes. — [arXiv 2606.06390](https://arxiv.org/abs/2606.06390)
- **Holodeck 2.0** (2508.05899, 3DV 2027). VLM-guided 3D world generation with editing, with assets from 3D generative models. — [arXiv 2508.05899](https://arxiv.org/abs/2508.05899)
- **IL3D** (2510.12095, Oct 2025). 27,816 indoor layouts across 18 room types, a library of 29,215 assets, and instance-level language annotations. — [arXiv 2510.12095](https://arxiv.org/abs/2510.12095)
- **HoloScene** (2510.05560) and **REACT3D** (2510.11340), Oct 2025. Interactive, simulation-ready scenes reconstructed from video, with articulation recovery. Titles and abstract snippets only. — [arXiv 2510.05560](https://arxiv.org/abs/2510.05560); [arXiv 2510.11340](https://arxiv.org/abs/2510.11340)

**Object / articulated asset datasets**
- **RealMobility-117K** (2611.41540, Nov 2026). 117,130 articulated assets in 89 categories, described as "the largest human-verified articulated object dataset to date". Built by aligning video-generator motion with 3D generation, with structural, semantic and physical annotations. Training Particulate on about 10K of these assets gives gIoU 0.452 on ACD-135, vs 0.295 from PartNet-Mobility and 0.171 from Articraft-10K. — [arXiv 2611.41540](https://arxiv.org/abs/2611.41540)
- **Artiverse** (2605.24403, CVPR 2026). 5.4K human-authored articulated objects in 88 categories, with multi-DoF joints, mass and materials. — [arXiv 2605.24403](https://arxiv.org/abs/2605.24403)
- **Infinite Mobility** (2503.13424, Mar 2025). Procedural generation of articulated objects with quality comparable to human-annotated sets. The abstract gives no fixed dataset size. — [arXiv 2503.13424](https://arxiv.org/abs/2503.13424)
- **ArtVIP** (2506.04941, Jun 2025). Artist-made digital-twin articulated objects plus indoor-scene assets in USD format. Includes modular interaction behaviors and pixel-level affordances, and is validated with IL and RL. The abstract gives no count. — [arXiv 2506.04941](https://arxiv.org/abs/2506.04941)
- **Objaverse++** (2504.07334, CVPR 2025 Workshop). About 500K curated Objaverse models with quality tags. — [arXiv 2504.07334](https://arxiv.org/abs/2504.07334)
- Other 2025–2026 sim-ready asset generators, method papers rather than fixed datasets: PhysX-Anything (2511.13648), Kinematify (2511.01294), SIMART (2603.23386), PhysX-Omni (2605.21572). — [arXiv listing via API](https://arxiv.org/abs/2511.13648)

### Inferences
- The newest and largest options as of Dec 2026:
  - Scenes: MolmoSpaces (230k), which is robot-ready and simulator-agnostic.
  - Realistic scan-derived layouts: InternScenes.
  - Articulated objects: RealMobility-117K.
- The trend is from hand-authored assets (ArtVIP, Artiverse) toward generative pipelines (Infinite Mobility, RealMobility, SceneSmith), which trade verified physics for scale.

### Gaps
- I did not verify current HSSD, ProcTHOR or Objaverse-XL successors from Meta/AI2 beyond MolmoSpaces. I found no "HSSD-2" in the searches.
- I did not fetch GAPartNet updates.
- Asset counts for ArtVIP and Infinite Mobility are not in their abstracts.

## Q3. Simulator/platform releases 2025–2026 and whether they ship data

### Takeaway
Most 2025–2026 platforms ship **environments and assets, not large demo datasets**. The exceptions are RoboVerse (synthetic dataset plus benchmark), ManiSkill3 ("millions of demonstration frames"), BEHAVIOR-1K (challenge demos), RoboCasa365 (~2,200 h) and MolmoSpaces/MolmoBot. Genesis, Newton, MuJoCo Playground and Isaac Lab are physics and training frameworks without bundled trajectory corpora.

### Cited Findings
- **Isaac Lab** (2511.04831, Nov 2025). The successor to Isaac Gym, with GPU physics, photoreal rendering, data-collection pipelines and domain randomization. It previews integration with the **Newton** engine. It does not ship a demo dataset per the abstract. — [arXiv 2511.04831](https://arxiv.org/abs/2511.04831)
- **Newton**. An umbrella physics project combining MuJoCo Warp, Disney Kamino, Skild AI Steel, VBD, implicit MPM, Style3D cloth, Featherstone and XPBD, with coupled solvers. No dataset. — [Newton README](https://github.com/newton-physics/newton)
- **Genesis / "Genesis World"**. Unified multi-physics (rigid, FEM, MPM, PBD/SPH, uipc) plus the Nyx renderer and the Quadrants compiler, which was forked from Taichi in June 2025. The README cites a 2026 "genesisworld" report. No bundled dataset. — [Genesis README](https://github.com/Genesis-Embodied-AI/Genesis)
- **MuJoCo Playground** (2502.08844, Feb 2025). MJX-based environments for quadrupeds, humanoids, hands and arms, with zero-shot sim-to-real. Environments only. — [arXiv 2502.08844](https://arxiv.org/abs/2502.08844)
- **ManiSkill3** (2410.00425, RSS 2025). GPU-parallel simulation and rendering at 30,000+ FPS, heterogeneous scenes and mobile manipulation in AI2-THOR/ReplicaCAD scenes. Provides "millions of demonstration frames" from motion planning, RL and teleop. — [arXiv 2410.00425](https://arxiv.org/abs/2410.00425); [ManiSkill README](https://github.com/haosulab/ManiSkill)
- **RoboVerse** (2504.18904, RSS 2025). The MetaSim cross-simulator abstraction, plus a synthetic dataset and unified IL/RL benchmarks. It released benchmark protocol 1.0 on 2026-11-28. Dataset scale is not in the abstract **[unverified]**. — [arXiv 2504.18904](https://arxiv.org/abs/2504.18904); [RoboVerse README](https://github.com/RoboVerseOrg/RoboVerse)
- **BEHAVIOR-1K / OmniGibson**. The README describes 1,000 everyday activities. It hosted the 2025 (50-task) and 2026 (100-task) challenges, which shipped teleoperated demos (211M frames per a 2026 entrant). — [BEHAVIOR-1K README](https://github.com/StanfordVL/BEHAVIOR-1K); [arXiv 2611.14432](https://arxiv.org/abs/2611.14432)
- **InternUtopia 2.x / InternNav** (Isaac Sim-based). Ship GRScenes-100, InternData-N1 and the VLN-PE evaluation. — [InternNav README](https://github.com/InternRobotics/InternNav)
- **Habitat-GS** (ECCV 2026): a 3DGS extension of Habitat-Sim, with no new trajectory corpus. — [arXiv 2604.12626](https://arxiv.org/abs/2604.12626)

### Inferences
- If the downstream use needs ready-made trajectories rather than infrastructure, the practical 2026 sources are:
  - Navigation: InternData-N1 and NavDP data.
  - Mobile manipulation: BEHAVIOR-1K challenge demos, RoboCasa365 and MolmoBot-Data.
  - Manipulation pre-training: InternData-A1.

### Gaps
- I did not check whether the Isaac Lab 2.x releases, such as Isaac Lab Mimic / GR00T-related data, ship datasets: NVIDIA docs and HF were not accessed.
- The Genesis 2026 report's arXiv ID was not found by title search.
- The BEHAVIOR dataset card and the RoboVerse dataset scale were not verified.
