# Human hand assembly datasets → simulated dexterous robot-hand demos (2024–2026)

Scope note: research done 2026-12-19 with about 18 tool calls. oakink.net could not be reached from this session (DNS blocked), so OakInk2 facts come from arXiv, GitHub and the CVPR proceedings. Items marked **UNVERIFIED** are from background knowledge and were not confirmed in this session. Several 2026 arXiv IDs (26xx.xxxxx) came from search results. I fetched only HandsOn (2610.26765) and Dex-X (2609.07747) directly. The rest (CARD, DexForge, C2Dex, DexLink, DexOAK) are listed by title only and are **UNVERIFIED** for content.

User refinement (from the coordinator): the user wants **multi-piece assembly**, meaning picking up several separate rigid pieces and putting them together, with physics reasoning about stability, support, placement order and fit. See the section "Best fits: multi-piece, physics-reasoning" under Q3.

## Q1: Which human datasets contain genuine assembly (part mating, insertion, stacking, screwing) of rigid objects with full 3D hand + object pose?

### Takeaway
No 2024–2026 dataset I found is mainly about multi-piece rigid assembly and also has MANO hands, per-part 6D pose and meshes. The closest candidates:
- **OakInk2:** bimanual, includes an egocentric view, MANO + object pose + meshes. It has 264 long-horizon "complex task" sequences built from primitive steps, including capping and unscrewing.
- **TACO:** tool-on-target interactions, MANO + object meshes/pose, egocentric + third-person views.
- **GigaHands:** very large, 3D hands + object pose.

The genuinely multi-piece assembly datasets (Assembly101 / AssemblyHands, take-apart toy vehicles) have **hand pose only, no object 6D pose**.

### Cited Findings

**OakInk2 (CVPR 2024; arXiv Mar 2024)**
- Tasks are organized at three levels: Affordance → Primitive Task → Complex Task. Complex tasks are sequences of object-affordance fulfillments. It provides multi-view image streams and pose annotations for body, hands and objects. — [arXiv 2403.19417](https://arxiv.org/abs/2403.19417)
- 627 bimanual sequences (264 of them complex/combined, long-horizon), 4.01M frames, 4 views (1 egocentric + 3 allocentric), 75 objects, 9 subjects, 4 scenarios. — [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf); HO-Cap comparison table "627 / 4.01M / 9 / 75 / 3+ego" ([proceedings](https://www.proceedings.com/content/085/085713-5683open.pdf))
- Released annotations include SMPL-X, MANO pose/shape, object transformation matrices, object meshes (.obj/.ply), affordance part models, and per-sequence "program" files (primitive segments, interaction modes, **scene graphs**, text). The README did not state a license. — [GitHub oakink/OakInk2](https://github.com/oakink/OakInk2)
- Assembly-like primitives confirmed through downstream transfer: "pen capping and bottle unscrewing". — [ManipTrans arXiv 2503.21860](https://arxiv.org/abs/2503.21860)

**TACO (CVPR 2024)**
- 131 tool–action–object triplets, 20 categories, 196 object instances, 15 actions, 2.5K sequences, third-person + egocentric views, hand–object meshes. — [arXiv 2401.08399](https://arxiv.org/abs/2401.08399v2)
- MANO hands. Object pose comes from optical mocap markers (4 × 4 mm per object). — [CVPR supplemental](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Liu_TACO_Benchmarking_Generalizable_CVPR_2024_supplemental.pdf)
- The repository lists the full release at 2,317 sequences, 151 triplets and 206 object models (differs from the paper). — [GitHub Satorinal/TACO](https://github.com/Satorinal/TACO)
- Rigid objects, but the content is tool use rather than part mating, typically 2 objects per sequence.

**GigaHands (CVPR 2025 Highlight)**
- 34 h, 56 subjects, 417 objects, 14k clips, 183M frames, 84k text annotations, 51 views. Annotations include 3D hand (MANO) and 3D object shape/pose. Not egocentric. — [arXiv 2412.04244](https://arxiv.org/abs/2412.04244v3); [project](https://ivl.cs.brown.edu/research/gigahands.html)
- Hand-pose data (keypoints, MANO) was released 2025-04-02. — [GitHub brown-ivl/GigaHands](https://github.com/brown-ivl/GigaHands)

**HOT3D (CVPR 2025)**
- Egocentric Aria/Quest 3 capture: more than 833 min, more than 3.7M images, 19 subjects, 33 **rigid** objects, GT 6DoF object pose, MANO + UmeTrack hands. Kitchen, office and living-room actions, not assembly. — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Banerjee_HOT3D_Hand_and_Object_Tracking_in_3D_from_Egocentric_Multi-View_CVPR_2025_paper.pdf); [project](https://facebookresearch.github.io/hot3d/)

**EgoDex (Apple, 2025; ICLR 2026)**
- Egocentric Apple Vision Pro capture: 829 h, 90M frames, 338K demos, 194 tabletop tasks, 3D hand skeletons. **No object 6D pose or meshes.** — [arXiv 2505.11709](https://arxiv.org/abs/2505.11709); [Apple ML](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation)
- The license was reported as CC-BY-NC-ND by a secondary source (UNVERIFIED).

**DexCanvas (Oct 2025)**
- 7,000 h hybrid data generated from 70 h of real mocap, 21 manipulation types. An RL-driven MANO hand reproduces the demos in sim at 80.15% success, giving contacts and forces. — [arXiv 2510.15786](https://arxiv.org/abs/2510.15786v2)
- The HF v0.1 release is a 1% preview and is gated. — [HF](https://huggingface.co/datasets/DEXROBOT/DexCanvas)
- Single-hand grasp taxonomy, not assembly.

**HUMOTO (ICCV 2025)**
- 736 sequences (the project page says 735), 7,875 s, 63 objects / 72 parts, multi-object scenes, EMF mocap gloves, object pose from RGB-D. Access is by contacting the authors. Whole-body daily activities. — [arXiv 2504.10414](https://arxiv.org/abs/2504.10414); [project](https://jiaxin-lu.github.io/humoto)

**ParaHome (CVPR 2025)**
- 70 RGB cameras + IMU suit + hand gloves. 486 min, 208 captures, 38 participants. Home activities with **articulated** objects. — [arXiv 2401.10232](https://arxiv.org/abs/2401.10232)

**Assembly101 / AssemblyHands (context, 2022/2023)**
- Assembly101: people assemble and disassemble **101 take-apart toy vehicles** (genuinely multi-piece, multi-step), with egocentric + static views and 3D hand poses. The egocentric views are low-res monochrome. **Hand poses only, no object 6D pose.** — [Assembly101 arXiv 2203.14712](https://arxiv.org/pdf/2203.14712); comparison noting hand-only pose in [arXiv 2403.09805](https://arxiv.org/pdf/2403.09805)
- AssemblyHands: 3.0M annotated images (490K egocentric), 4.20 mm average keypoint error. — [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Ohkawa_AssemblyHands_Towards_Egocentric_Activity_Understanding_via_3D_Hand_Pose_Estimation_CVPR_2023_paper.pdf)

**Older context, UNVERIFIED in this session**
- **ARCTIC** (2023): 11 articulated objects (flag: articulated, not multi-part assembly), MANO + object pose, includes an egocentric view.
- **DexYCB** (2021): single-hand grasping.
- **HOI4D** (2022): egocentric, rigid + articulated objects.
- **H2O** (2021): egocentric two hands + 6D object pose, simple actions.
- **HA-ViD** and **IKEA-ASM**: assembly video. Per-part 6D + mesh suitable for sim is believed not to be available.
- **GRAB** (2020): mocap grasps.

### Inferences
- The only datasets with real multi-piece assembly (Assembly101 family, IKEA-ASM, HA-ViD) lack per-part object pose. The datasets with sim-ready object pose (OakInk2, TACO, HOT3D, GigaHands) mostly have 1–2 objects per interaction step.
- OakInk2 is the best compromise: rigid objects, meshes, an egocentric view, multi-step complex tasks, and scene graphs that could encode part relations.

### Gaps
- I could not read OakInk2's full primitive-task taxonomy, the number of objects or steps per complex task, or its license.
- No LEGO / block-building dataset with hand + per-block 6D pose was found in two searches. This is a negative result.

## Q2: Which retargeting pipelines have demonstrated assembly/insertion tasks in sim with robot hands, and released the resulting robot demos?

### Takeaway
**ManipTrans / DexManipNet (CVPR 2025)** is the main released corpus of human-derived dex-hand demos: 3.3K episodes from OakInk2 + FAVOR, in IsaacGym, across Inspire, Shadow, Allegro, XHand and others. It includes pen capping and bottle unscrewing, which are two-piece mating. **DexMachina (ICML 2026)** covers articulated ARCTIC objects. **Dex-X (2026)** does peg insertion from human video at 43.1% in sim. **HandsOn (2026)** reports precision fits as essentially unsolved. **No pipeline found demonstrates multi-piece (more than 2 parts) rigid assembly from human data.**

### Cited Findings
- ManipTrans works in two stages: a pre-trained trajectory imitator, then a residual module under interaction constraints. DexManipNet has 3.3K episodes, including "pen capping and bottle unscrewing". — [arXiv 2503.21860](https://arxiv.org/abs/2503.21860)
- Sources are OakInk V2 + FAVOR. Hands: Inspire, Inspire FTP, Shadow, Arti-Mano, Allegro, XHand (the XHand and Inspire FTP URDFs are restricted). Simulator: IsaacGym Preview 4. DexManipNet and the checkpoints are on Hugging Face. Code is GPL-3.0. Task names are in `seq_info.json`. — [GitHub ManipTrans](https://github.com/ManipTrans/ManipTrans)
- ManipTrans as a baseline in Dex-X scored 1.5% pick-up, 35.0% tool use, 56.9% in-hand rotation, 4.7% bimanual handover and 21.9% average. — [Dex-X](https://arxiv.org/html/2609.07747v1)
- DexMachina uses virtual object controllers with decaying strength plus collision-aware kinematic retargeting. Evaluated on 5 articulated ARCTIC objects (7 clips) across 6 open-source hands. — [arXiv 2505.24853](https://arxiv.org/abs/2505.24853v1); [project](https://project-dexmachina.github.io); [docs](https://mandizhao.github.io/dexmachina-docs)
- DexOAK reportedly reaches 77.9 ADD-AUC on ARCTIC with the Inspire hand, more than 15 points over DexMachina. — [arXiv 2610.26762](https://arxiv.org/pdf/2610.26762) (search summary only; UNVERIFIED)
- Dex-X pipeline: monocular RGB → FoundationPose (object) + WiLoR/MANO (hand) → arm-then-hand retargeting → PPO expert with fingertip-force inputs → DAgger visual-tactile student. Robot: Sharpa HA4 + Franka FR3. Simulator: IsaacLab with 4096 envs. Peg insertion reaches 43.1% (<1 cm) vs. 52.8% for DAPG and 0% for kinematic retargeting. No release statement. — [arXiv 2609.07747](https://arxiv.org/html/2609.07747v1)
- HandsOn: 66 tasks, 18,000 human demos, 6 hands, about 200 assets. The best policy gets 29.1% on Core-50, and precision fits like peg insertion are essentially unsolved. The source of the demos and the release status are not stated. — [arXiv 2610.26765](https://arxiv.org/abs/2610.26765)
- A dexterous peg-in-hole benchmark (Isaac Gym) reports a DexPiHNet average of 49.68%. It uses no human demos. — [IEEE](https://ieeexplore.ieee.org/abstract/document/11593873/)
- Not verified this session (UNVERIFIED): QuasiSim (ECCV 2024; GRAB/TACO → Shadow; ManipTrans compares against it on GRAB per its [README](https://github.com/ManipTrans/ManipTrans)), DexTrack (ICLR 2025), ObjDex, Dexify, DexSeed, SuperDexGen, DexEngine, Ego2X, CARD, DexForge, C2Dex, DexLink.

### Inferences
- Use physics-grounded imitation (residual RL or decaying virtual-object controllers). Kinematic retargeting alone fails on contact-rich tasks.
- Extending ManipTrans or DexMachina from 2-object mating to N-piece sequential assembly is an open gap.

### Gaps
- I did not obtain DexManipNet per-task success rates or a list of assembly-like tasks.
- I did not confirm whether DexMachina supports multiple free rigid bodies.

## Q3: What is a realistic path for EgoVerse to build a dex-hand assembly sim task from egocentric human data?

### Takeaway
Bootstrap with OakInk2 / DexManipNet two-piece mating (capping, screwing) to validate the pipeline. Then build a **multi-piece** task by recording egocentric human assembly of CAD-known rigid parts and recovering per-part 6D pose. Parts could be 3D-printed blocks or peg-board, LEGO-like bricks, or a take-apart toy similar to Assembly101. Turn the data into physically valid dex-hand demos with ManipTrans-style residual RL or DexMachina-style curriculum RL in IsaacLab.

### Cited Findings
- OakInk2 has an egocentric view, MANO, meshes, object transforms and scene-graph programs. — [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf); [GitHub](https://github.com/oakink/OakInk2)
- DexManipNet and the imitator checkpoints are released. — [GitHub ManipTrans](https://github.com/ManipTrans/ManipTrans)
- The video → FoundationPose + WiLoR → RL recipe works for peg insertion. — [Dex-X](https://arxiv.org/html/2609.07747v1)
- Assembly101 toys are genuine multi-piece assembly but have no object pose. — [arXiv 2203.14712](https://arxiv.org/pdf/2203.14712)

### Inferences (proposed path)
1. Validate on DexManipNet: filter `seq_info.json` for cap, screw and insert tasks, then replay or re-train on the target hand.
2. Design a multi-piece rigid kit with meshes (3–6 parts, e.g., stacking or interlocking blocks, peg-in-hole base plus pegs, nut and bolt). Record egocentric human demos with Aria or AVP.
3. Recover per-part 6D pose with FoundationPose (CAD known) and hands with device tracking or WiLoR → MANO.
4. Retarget and train per-step tracking policies (ManipTrans residual or DexMachina curriculum). Chain the steps, and define success as relative part poses within tolerance plus stability (the assembly stays put after release).
5. Expect low success on tight fits (HandsOn: unsolved; Dex-X: 43%). Use clearance curricula and SDF collision.
- Licensing caveats: ManipTrans code is GPL-3.0 and some hand URDFs are restricted. The OakInk2 and EgoDex licenses are unverified.

### Gaps
- No released human-derived dex-hand multi-piece assembly task was found. EgoVerse would likely be first.

### Best fits: multi-piece, physics-reasoning
Pieces and steps per sequence are given where they could be sourced. Otherwise they are marked unknown.

| Source | Multi-piece? | Pieces / steps per sequence | Physics reasoning (stability, support, order, fit) | 3D hand + per-part pose for sim? | Verdict |
|---|---|---|---|---|---|
| **OakInk2 complex tasks** ([CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf)) | Partly: multi-step, multi-object, bimanual | 264 long-horizon sequences, each a chain of primitives. Exact pieces and steps per sequence **unknown** (taxonomy not accessible) | Fit (capping, screwing) and ordering through scene-graph programs. Stacking content unconfirmed | Yes: MANO, object transforms and meshes, egocentric view | **Best available today.** Mine complex tasks for multi-object mating |
| **DexManipNet** ([ManipTrans](https://github.com/ManipTrans/ManipTrans)) | Mostly 2-object mating | Not stated | Fit (pen cap, bottle unscrew) | Already robot demos (IsaacGym) | Best ready-to-use robot data, but 2-piece |
| **TACO** ([arXiv](https://arxiv.org/abs/2401.08399v2)) | No: tool + target (about 2 objects) | 2 objects, one action | Contact and force use, not assembly | Yes | Secondary |
| **Assembly101 / AssemblyHands** ([arXiv](https://arxiv.org/pdf/2203.14712)) | **Yes**: take-apart toy vehicles, many parts, long multi-step | Many parts per toy (exact count UNVERIFIED) | Strong ordering and fit | **No object pose** (hands only) | Best *task design* reference. Would need object tracking plus toy CAD to use in sim |
| **IKEA-ASM / HA-ViD** (UNVERIFIED) | Yes (furniture, assembly boards) | Unknown | Ordering, support | Believed no per-part 6D + mesh | Task inspiration only |
| **HUMOTO** ([arXiv](https://arxiv.org/abs/2504.10414)) | Multi-object scenes (63 objects / 72 parts) | Unknown | Placement, support | Hands + object pose (gated access) | Possible source for placement and stacking; check content |
| **HOT3D, GigaHands, EgoDex, DexCanvas** | No (single-object interactions) | n/a | Limited | HOT3D and GigaHands yes; EgoDex no object pose | Not a fit for multi-piece assembly |

Bottom line: no public dataset gives multi-piece rigid assembly together with per-part 6D pose and meshes. The realistic multi-piece route is:
1. Use **Assembly101-style task design** (or a LEGO / block kit).
2. Capture **custom egocentric data with known CAD parts**.
3. Recover per-part pose with FoundationPose.
4. Bootstrap the RL/retargeting stack on **OakInk2 / DexManipNet**.
