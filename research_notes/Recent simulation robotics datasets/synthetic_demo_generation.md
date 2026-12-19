# Synthetic Robot Demonstration Generation Methods and Datasets (2025–2026)

Method note: All claims below come from arXiv abstracts and metadata (export.arxiv.org API) or from official GitHub READMEs, retrieved 2026-12-19. Full PDFs were not read, so per-paper tables such as exact simulator versions and the full embodiment lists are often missing. These are listed under Gaps. Venue is given only where the arXiv comment or the README states it.

## Relevant to dexterous + rigid + fast

### Takeaway
Few pipelines cover all three of multi-finger hands, rigid objects only, and fast or dynamic motion. The strongest matches are DexMimicGen (an open, rigid-object, bimanual dexterous dataset built on robosuite), Dex1B (one billion generated dexterous grasping and articulation demos), and the 2025–2026 line of retargeting human hand-object interactions into dexterous robot data: ManipTrans/DexManipNet, DexMachina, Dexify, DexSeed and SuperDexGen. For fast or dynamic motion, DOMINO (110K dynamic-manipulation trajectories) and DynaForge (dynamic demo generation) are the main options, but both appear to use grippers, not multi-finger hands.

### Cited Findings
- **DexMimicGen** (ICRA 2025; arXiv 2410.24185, first posted Oct 2024). It generates 21K demos from 60 human source demos for bimanual dexterous humanoid tasks and includes a real-to-sim-to-real deployment on a humanoid can-sorting task. The datasets are on Hugging Face (`MimicGen/dexmimicgen_datasets`) under CC-BY 4.0. Its environments include tasks such as TwoArmThreading. — [arXiv](https://arxiv.org/abs/2410.24185); [GitHub README](https://github.com/NVlabs/dexmimicgen)
- **Dex1B** (RSS 2025; arXiv 2506.17198). It is a dataset of **one billion** demonstrations for two tasks, grasping and articulation. The demos are produced by a generative model with geometric constraints for feasibility and extra conditioning for diversity. The authors report validation on real robots. — [arXiv](https://arxiv.org/abs/2506.17198)
- **ManipTrans** (CVPR 2025; arXiv 2503.21860) transfers human bimanual hand-object motion to dexterous robot hands in simulation. It pre-trains a trajectory imitator and then fine-tunes a residual module. Its output, **DexManipNet**, has 3.3K episodes, including pen capping and bottle unscrewing, and is described as enabling real-world deployment. — [arXiv](https://arxiv.org/abs/2503.21860)
- **DexMachina** (arXiv 2505.24853, May 2025) does functional retargeting of long-horizon bimanual tasks with *articulated* objects, using a curriculum of virtual object controllers whose strength decays. It releases a simulation benchmark with multiple dexterous hands. Its objects are articulated, not purely rigid. — [arXiv](https://arxiv.org/abs/2505.24853)
- **GenDexHand** (arXiv 2511.01791, Nov 2025) is an LLM/VLM-driven generative-simulation pipeline for dexterous-hand tasks. A VLM closed-loop refines object placement and scale, and each task is split into sub-tasks for sequential RL. — [arXiv](https://arxiv.org/abs/2511.01791)
- **Dexify** (arXiv 2611.41056, Nov 2026) is a single policy, trained through a differentiable world model, that converts human hand-object clips into physically feasible robot-hand trajectories. It was trained on 37 h of references covering 3,406 objects, 84% of them reconstructed from egocentric video. It converts 69.4% of training clips and 51.0% of zero-shot clips with unseen objects, using about 15 GPU-hours versus 34 for a baseline tracker. — [arXiv](https://arxiv.org/abs/2611.41056)
- **DexSeed** (arXiv 2611.14092, Nov 2026) expands human hand-object sequences to new objects and pick-and-place locations while keeping the original grasps. It combines InteractionMesh retargeting, arm-trajectory augmentation and an RL finger policy in simulation. The rendered rollouts are used to fine-tune a dexterous VLA. — [arXiv](https://arxiv.org/abs/2611.14092)
- **SuperDexGen** (arXiv 2612.22349, Dec 2026) generates dexterous demos from egocentric human videos using hand-object tracking refinement and contact-guided curriculum RL. It fine-tunes a π0.5 policy that is evaluated zero-shot on a real robot, and cuts GPU training time per reference by 47.36% versus FlashDexRetarget. — [arXiv](https://arxiv.org/abs/2612.22349)
- **Gen2Real** (arXiv 2509.14178, Sep 2025) produces demo-free dexterous grasping from a single *generated* video. The pipeline is video generation, then pose and depth estimation, then physics-aware trajectory optimization, then retargeting with residual PPO. It reaches 77.3% grasp success in simulation and shows "coherent" real-robot execution, with no real success rate given in the abstract. — [arXiv](https://arxiv.org/abs/2509.14178)
- **DOMINO** (ECCV 2026; arXiv 2603.15620) is a dynamic-manipulation dataset and benchmark with moving targets: 35 tasks and more than 110K expert trajectories. It also introduces the PUMA dynamics-aware VLA, which gains +6.3% absolute. — [arXiv](https://arxiv.org/abs/2603.15620)
- **DynaForge** (arXiv 2609.25631, Sep 2026, under review) generates demos for dynamic manipulation using global planning, high-frequency object-centric IK and a residual RL policy. Across 9 simulation tasks it raises generation success from 41.30% to 78.37%. DP3 policies trained on 800 demos per task reach 49.11% mean success, versus 7.07% with DOMINO-generated data. It also runs three real-world tasks. The test objects include "Can" and "Bottle". — [arXiv](https://arxiv.org/abs/2609.25631)
- **DexBioLab** (arXiv 2610.13643) is a dexterous benchmark with dynamic phenomena in lab settings. The abstract was not read in detail. — [arXiv](https://arxiv.org/abs/2610.13643)

### Inferences
- For a challenging, fast, rigid-object dexterous task, the most practical starting points look like DexMimicGen's environments and data (rigid objects, open, MimicGen-style generation from a few demos) or Dex1B-style generative grasp data. Combining DynaForge-style residual-RL generation with a multi-finger hand would be new territory. No source found here does dynamic *and* multi-finger demo generation together.
- In-hand reorientation remains mostly an RL-in-simulation problem rather than a demo-generation one. No 2025–2026 "in-hand reorientation demo dataset" turned up in these searches.

### Gaps
- I did not verify whether DOMINO or DynaForge use dexterous hands. Their abstracts suggest grippers or arms.
- No dataset found was dedicated to fast in-hand reorientation demonstrations. This needs a targeted search, for example the DexMachina, DexManipNet or Dex1B task lists.
- Simulators for Dex1B, Dexify and DexSeed are not stated in the abstracts.

## Demo-augmentation lineage (MimicGen successors): what is new in 2025–2026?

### Takeaway
The MimicGen idea is to take a few human demos, transform object-centric segments and stitch them together. In 2025–2026 it has branched in five directions: point-cloud and real-world editing (DemoGen, Task-Edit), VLM- and planning-hybrid segmentation (HybridGen), multi-arm scheduling (ScheduleGen), dynamic tasks (DynaForge), and procedural assets fed to MimicGen (RoboCodeVerse). Reported gains are large in simulation, and several papers also show zero-shot sim-to-real results.

### Cited Findings
- *Context (pre-2025):* MimicGen (CoRL 2023, arXiv 2310.17596) released more than 48,000 demos across 12 tasks on Hugging Face under CC-BY 4.0. — [GitHub](https://github.com/NVlabs/mimicgen). SkillMimicGen/SkillGen (arXiv 2410.18907, Oct 2024) segments demos into skills, adapts them, and stitches them with motion-planned transit, plus a Hybrid Skill Policy. — [arXiv](https://arxiv.org/abs/2410.18907)
- **DemoGen** (arXiv 2502.16932, Feb 2025) starts from **one** real human demo per task. It adapts the action trajectory to new object configurations and synthesizes observations by 3D point-cloud editing. It is fully synthetic with no simulator, and the README says it "could produce hundreds of spatially-augmented synthetic demonstrations in few seconds". It was evaluated on real tasks, including deformable objects, dexterous hands and bimanual setups. Code is MIT-licensed. Its outputs are generated per task, with no large public dataset. — [arXiv](https://arxiv.org/abs/2502.16932); [GitHub](https://github.com/TEA-Lab/DemoGen)
- **HybridGen** (arXiv 2503.13171, Mar 2025) uses a VLM to split expert demos into expert-dependent segments, which get pose transforms, and plannable segments, which get path planning. Across 7 tasks it improves on prior SOTA by 5% on average and reaches 59.7% on the hardest variants. — [arXiv](https://arxiv.org/abs/2503.13171)
- **Task-Edit** (arXiv 2606.07012, Jun 2026) breaks tasks into scene, skill and object components and recombines them to create new scene-skill-object combinations for 3D policies. It was evaluated with real-world experiments. — [arXiv](https://arxiv.org/abs/2606.07012)
- **ScheduleGen** (arXiv 2610.39429, Oct 2026) adds integrated planning and scheduling for multi-arm (bimanual and humanoid) demo generation that respects multi-arm constraints. On 28 simulation variants, including 7 RoboDojo tasks, it reaches 79.6% generation success and 65.5% policy success, and 50–80% success on 8 real variants via zero-shot sim-to-real. — [arXiv](https://arxiv.org/abs/2610.39429)
- **MinInter** (CASE 2026; arXiv 2606.24078) reduces trajectory interpolation during MimicGen-style augmentation. This comes from the title and search hit only; the abstract was not read. — [arXiv](https://arxiv.org/abs/2606.24078)
- **RoboCodeVerse** (arXiv 2612.10470, Dec 2026) generates articulated assets as code and verifies them in simulation. Verification rate falls from 51.0% to 7.5% without the simulator in the loop. Scaling the asset library from 10 to 10,000 objects raises success from 20.5% to 58.1% on RoboCasa fixtures and from 3.1% to 50.6% on PartNet-Mobility. MimicGen demos on these assets raise π0.5 success from 15.8% to 45.4% as the number of assets per task grows. It also reports zero-shot real transfer. — [arXiv](https://arxiv.org/abs/2612.10470)
- **DynaForge**: see the dexterous section above. It is a dynamic-task successor that compares against DOMINO-style replay. — [arXiv](https://arxiv.org/abs/2609.25631)

### Inferences
- The trend is moving from rigid SE(3) segment replay toward hybrid planning, residual RL and constraint-aware scheduling, and toward pairing generation with more assets (RoboCodeVerse) rather than only more poses.

### Gaps
- **CP-Gen** and **MimicLabs** came back empty from arXiv title and abstract searches here. Their names, dates and claims are **unverified** and should not be reported without another check.
- I found no new large *released* MimicGen-successor dataset from 2025–2026 comparable to MimicGen's 48K. Most successors release code only. This was not checked on Hugging Face, which was unreachable.

## LLM/VLM-driven generative simulation: what datasets were released?

### Takeaway
RoboTwin 2.0 is the clearest 2025 release: MLLM code-generated experts, 50 dual-arm tasks, 5 embodiments, and more than 100K pre-collected trajectories on Hugging Face. RoboVerse/MetaSim, GenManip and AutoBio are platform and benchmark releases with generation pipelines. In 2026 the newer work optimizes *what* to generate (MetaGenSim) or does inverse design (ReGen).

### Cited Findings
- *Context:* RoboGen (2023) and GenSim2 (2024) are pre-2025 and were not re-verified here.
- **RoboTwin 2.0** (arXiv 2506.18088, Jun 2025; ICML 2026 per the README) has an object library, RoboTwin-OD, with 731 instances across 147 categories. An MLLM generates task code with simulation-in-the-loop refinement, giving +10.9% code-generation success. Domain randomization covers clutter, lighting, background, table height and language. It has 50 dual-arm tasks and 5 embodiments. A VLA trained on synthetic data plus 10 real demos improves **367% relative** over the 10-demo baseline, and zero-shot synthetic-only models are also reported. The README states that "over 100,000 pre-collected trajectories" are on Hugging Face (`TianxingChen/RoboTwin2.0`). — [arXiv](https://arxiv.org/abs/2506.18088); [GitHub](https://github.com/robotwin-Platform/RoboTwin)
- **RoboTwin 1.0** (CVPR 2025 Highlight; arXiv 2504.13059) builds generative digital twins from single 2D images with 3D generative models plus an LLM. — [arXiv](https://arxiv.org/abs/2504.13059). The related **RoboTwin-Phys** (arXiv 2609.26292, Sep 2026) varies 13 physical attributes, such as mass, friction and joint dynamics, to test VLAs and world action models. — [arXiv](https://arxiv.org/abs/2609.26292)
- **RoboVerse / MetaSim** (arXiv 2504.18904, Apr 2025) is a simulator-agnostic platform covering multiple simulators and embodiments, plus a synthetic dataset "constructed through multiple approaches" and unified IL and RL benchmarks. The current README names MuJoCo and Isaac Sim 6 as the supported engines and includes dexterous-hand examples. — [arXiv](https://arxiv.org/abs/2504.18904); [GitHub](https://github.com/RoboVerseOrg/RoboVerse)
- **GenManip** (arXiv 2506.10966, Jun 2025) builds LLM-driven, task-oriented scene graphs over 10K annotated 3D assets, plus GenManip-Bench with 200 human-refined scenarios. Data scaling helps end-to-end policies, but modular systems built on foundation models generalize better. — [arXiv](https://arxiv.org/abs/2506.10966)
- **AutoBio** (arXiv 2505.14030, May 2025) is a biology-lab simulation that digitizes instruments, adds physics plugins and PBR rendering for transparent materials, includes demo-generation infrastructure, and offers 3 difficulty levels. Its VLA baselines show large gaps. — [arXiv](https://arxiv.org/abs/2505.14030)
- **ReGen** (arXiv 2511.04769, Nov 2025) does generative simulation via inverse design: an LLM infers scenarios from a behavior using a causal graph and a symbolic program. It is applied to driving and manipulation. — [arXiv](https://arxiv.org/abs/2511.04769)
- **MetaGenSim / Active Generative Simulation** (CoRL 2026; arXiv 2610.19479) meta-learns the simulator's data-generation distribution to maximize real-world performance. It reports a 150% relative improvement in real full-task success over uniform generation and matches expert manual alignment. — [arXiv](https://arxiv.org/abs/2610.19479)
- **FATE** (arXiv 2603.01505) does feasibility-aware task generation with active repair, and **EmbodiChain** (arXiv 2612.18550, Dec 2026) is a unified Real2Sim plus Gen2Sim platform with the DexSim multiphysics simulator and Gaussian-splat rendering. Both come from abstracts only, and neither states a dataset size. — [FATE](https://arxiv.org/abs/2603.01505); [EmbodiChain](https://arxiv.org/abs/2612.18550)
- **GenDexHand** is the dexterous variant of generative simulation; see above. — [arXiv](https://arxiv.org/abs/2511.01791)

### Inferences
- Released *datasets* from LLM-driven generative simulation are rare. Most works release pipelines and benchmarks. RoboTwin 2.0 is the main exception.

### Gaps
- RoboVerse dataset size and GenManip released-data size were not in the abstracts.
- GenSim2, RoboGen and "Gen2Sim" follow-ups from 2025–2026 were not searched due to the call budget.

## Real-to-sim / digital-twin data generation

### Takeaway
Gaussian-splat and reconstructed-twin pipelines now generate training data directly. R2R2R reports that one human video can match 150 teleoperated demos, and SIM1 reports a 1:15 synthetic-to-real equivalence for deformables.

### Cited Findings
- **Real2Render2Real (R2R2R)** (arXiv 2505.09601, May 2025) takes a smartphone object scan and one human demo video, then uses 3DGS reconstruction and 6-DoF object tracking to render thousands of robot-agnostic demos in IsaacLab with collisions off, so there is no dynamics simulation. Models trained on R2R2R data from one human demo match models trained on 150 teleoperation demos. It handles rigid and articulated objects. — [arXiv](https://arxiv.org/abs/2505.09601)
- **DISCOVERSE** (IROS 2025; arXiv 2507.21981) is an open-source 3DGS plus MuJoCo Real2Sim2Real framework. It claims state-of-the-art zero-shot sim-to-real for imitation learning compared with other simulators. — [arXiv](https://arxiv.org/abs/2507.21981)
- **SIM1** (arXiv 2604.08544, Apr 2026) is a physics-aligned real-to-sim-to-real engine for deformables. It digitizes metric twins, calibrates elastic dynamics, and uses diffusion trajectory generation with filtering. Purely synthetic policies reach parity with real data at a **1:15** ratio, with 90% zero-shot real success. — [arXiv](https://arxiv.org/abs/2604.08544)
- **Grounded-Dreamer** (arXiv 2610.13164, Oct 2026) reconstructs objects and camera from real initial images, collects physically valid trajectories in simulation, post-trains a video world model and an inverse dynamics model (IDM), and filters generated rollouts by replaying them in the reconstructed simulation. — [arXiv](https://arxiv.org/abs/2610.13164)
- Real-to-sim policy *evaluation* with Gaussian-splat soft-body simulation is covered in arXiv 2511.04665 (title only). — [arXiv](https://arxiv.org/abs/2511.04665)
- DexMimicGen includes a real-to-sim-to-real humanoid pipeline; see above.

### Gaps
- RialTo and video2sim follow-ups from 2025–2026 were not found or searched within budget.

## World-model / video-generation synthetic data

### Takeaway
DreamGen (the NVIDIA GR00T-Dreams blueprint built on Cosmos) is the reference "neural trajectory" pipeline. It fine-tunes an image-to-video model on a target robot, generates videos, and labels pseudo-actions with an IDM or a latent action model. Newer work (Grounded-Dreamer, Gen2Real) adds physics grounding or simulator filtering to fix physically implausible generations. That points to a hybrid of generative video and physics simulation rather than a replacement for physics simulation.

### Cited Findings
- **Cosmos WFM platform** (arXiv 2501.03575, Jan 2025) provides open-weight pre-trained world foundation models, video tokenizers and post-training examples. — [arXiv](https://arxiv.org/abs/2501.03575)
- **DreamGen** (arXiv 2505.12705, May 2025) is a 4-stage pipeline: fine-tune the video model, generate videos, label actions with an IDM or latent actions, and train the policy. A humanoid learns **22 new behaviors** in seen and unseen environments from teleoperation data of a single pick-and-place task in one environment. DreamGen Bench scores correlate with downstream policy success. Code is at NVIDIA/GR00T-Dreams. The README lists IDM training for embodiments including GR1 and a RoboCasa Panda, and notes the benchmark uses about 50 videos per dataset. — [arXiv](https://arxiv.org/abs/2505.12705); [GitHub](https://github.com/nvidia/GR00T-Dreams)
- **GR00T N1** (arXiv 2503.14734, Mar 2025) trains on a mixture of real-robot trajectories, human videos and synthetically generated datasets. — [arXiv](https://arxiv.org/abs/2503.14734)
- **Grounded-Dreamer** (see above) addresses physical implausibility by filtering world-model rollouts through simulation replay. — [arXiv](https://arxiv.org/abs/2610.13164)
- **Cosmos-H-Dreams** (arXiv 2608.24199) is real-time generative physics simulation for surgical robotics. This comes from the title only. — [arXiv](https://arxiv.org/abs/2608.24199)
- **HMA** (arXiv 2502.04296) learns action-video dynamics with heterogeneous masked autoregression, and **WEVO** (arXiv 2611.25251) does world-model-enabled VLA optimization for loco-manipulation. Both are world models used for policy data or optimization, and both come from titles only. — [HMA](https://arxiv.org/abs/2502.04296); [WEVO](https://arxiv.org/abs/2611.25251)

### Inferences
- In these sources, video-world-model data mainly buys **behavior and environment diversity**, and physics simulation mainly buys **action and physical correctness**. Recent papers combine the two rather than choosing one.

### Gaps
- I found no head-to-head, equal-budget comparison between world-model data and physics-sim data in the abstracts read.
- DreamGen's released video and trajectory dataset sizes were not confirmed.

## Scaling laws / diminishing returns of synthetic vs. real data

### Takeaway
The evidence is mostly *equivalence ratios* and co-training gains, not formal scaling laws. Reported ratios include 1 R2R2R demo ≈ 150 teleoperation demos, 1:15 for SIM1, and +367% with RoboTwin synthetic data plus 10 real demos. Several 2026 works argue that *which* synthetic data you generate, its alignment and its representation, matters more than raw volume.

### Cited Findings
- **Sim-and-Real Co-Training recipe** (arXiv 2503.24361, Mar 2025, NVIDIA/UT) covers arm and humanoid domains and shows simulation data improves real-world performance on average. The exact figure was truncated in the retrieved abstract. — [arXiv](https://arxiv.org/abs/2503.24361)
- **Mechanistic analysis of co-training** (arXiv 2604.13645, Apr 2026) finds that "structured representation alignment", a balance between cross-domain alignment and domain discernibility, is the primary effect and "importance reweighting" is secondary. It proposes a simple improved method. — [arXiv](https://arxiv.org/abs/2604.13645)
- **MetaGenSim**: data-distribution choice gives +150% relative real-world success over uniform generation, which suggests volume alone has diminishing value. — [arXiv](https://arxiv.org/abs/2610.19479)
- **RoboCodeVerse** reports monotonic gains as the number of assets scales from 10 to 10K. — [arXiv](https://arxiv.org/abs/2612.10470)
- **GraspVLA / SynGrasp-1B** (arXiv 2505.03233, May 2025) pretrains a VLA *entirely* on a billion-frame synthetic grasping dataset with photorealistic rendering and domain randomization, co-trained with internet semantics. It reports zero-shot real generalization. — [arXiv](https://arxiv.org/abs/2505.03233)
- **Point Bridge** (arXiv 2601.16212, Jan 2026) uses domain-agnostic point representations to transfer synthetic-only policies zero-shot, with up to +44% zero-shot and +66% with limited real data over prior co-training. — [arXiv](https://arxiv.org/abs/2601.16212)
- **GenManip** finds that data scaling helps end-to-end policies, but modular foundation-model systems generalize better. — [arXiv](https://arxiv.org/abs/2506.10966)
- **SIM1** (1:15) and **R2R2R** (1 vs 150): see the real-to-sim section above.

### Inferences
- Equivalence ratios depend heavily on the task and evaluation setup, so they should not be compared across papers as if they were one scaling curve.

### Gaps
- I found no paper fitting formal power-law scaling of synthetic versus real demos for manipulation policies in 2025–2026 within these searches. RoboMonkey (arXiv 2506.17811) fits scaling laws only for test-time sampling.
- Hugging Face, project pages and OpenReview were not consulted, so released dataset sizes are confirmed only for MimicGen, DexMimicGen and RoboTwin 2.0 (from READMEs), plus Dex1B, SynGrasp-1B and DOMINO (from abstracts).
