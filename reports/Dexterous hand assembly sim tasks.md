# Dexterous multi-piece assembly still lacks a benchmark

**No public benchmark yet combines four things: a multi-finger hand, three or more separate rigid pieces, a build that depends on physics (gravity, support, order, fit), and shipped demonstrations.** The closest ready-made option is **HandsOn's Stack Blocks**. It has 4 blocks in 4 height layers, Wuji hands in Isaac Sim 5.1, and demos in the suite. The best policy reaches only **10%** ([HandsOn](https://arxiv.org/html/2610.26765)). Everything with more pieces or more physics uses grippers: WorkBenchMark's 400 Duplo tasks (2–12 bricks, overhangs, support-ratio checks), BuilderBench's block structures, DexMimicGen's ThreePieceAssembly, FurnitureSim, and Fabrica's 5–9-part assemblies. These are the porting candidates. The strongest dexterous multi-part result, Play2Perfect's Sharpa-hand beam assembly and screwed leg, is a method paper with no confirmed code release ([Play2Perfect](https://arxiv.org/html/2606.26428v1)). The human-data side has the same gap. No public dataset pairs multi-piece rigid assembly with both full hand pose and per-part 6D pose. Assembly101 has the task but tracks only hands; OakInk2 has the poses but mostly one- or two-object steps. **For EgoVerse, the recommendation is to build the missing benchmark rather than wait for one.** Use HandsOn Stack Blocks as an off-the-shelf baseline now. Then build a dex-hand block-and-part assembly suite in Isaac Lab, with a difficulty ladder borrowed from WorkBenchMark's tiers and Play2Perfect's clearance curriculum. Seed its demos from RL experts and from egocentric human captures of CAD-known kits. Caveats: nearly every 2026 source here is an unreviewed arXiv preprint, and items marked UNVERIFIED were not checked against a primary source.

## Two corrections to the earlier review

The earlier review needs two fixes. First, **DexMimicGen's assembly tasks use parallel-jaw grippers, not dexterous hands**. TwoArmThreading, TwoArmThreePieceAssembly and TwoArmTransport run on two Panda arms with grippers. The dexterous-hand embodiments only appear in the non-assembly tasks: drawer and box cleanup, tray lift, coffee, pouring and can sorting ([environments.md](https://raw.githubusercontent.com/NVlabs/dexmimicgen/main/environments.md)). Second, **ManiSkill3's `InsertFlower-v1` is placement, not insertion**. A floating Ability hand puts an OakInk2 flower into a static vase. Success only requires the flower's position to sit inside an axis-aligned box above the vase, with no check on orientation or depth ([insert_flower.py](https://raw.githubusercontent.com/haosulab/ManiSkill/main/mani_skill/envs/tasks/dexterity/insert_flower.py)). A smaller fix: the earlier review listed HandsOn's simulator as unknown and its data as "18,000 human demos". The paper body gives **Isaac Sim 5.1 (PhysX, with Newton also supported)** and describes the data as **18,000 simulated trajectories (~56 h, 3 camera views)**. It does not say how they were collected or give a download location or license ([HandsOn](https://arxiv.org/html/2610.26765)).

## Native dex-hand assembly tops out at four blocks and 10% success

Established suites barely touch dexterous assembly:

- **ManiSkill3**'s dexterity module contains only valve rotation, in-hand rotation and InsertFlower ([`__init__.py`](https://raw.githubusercontent.com/haosulab/ManiSkill/main/mani_skill/envs/tasks/dexterity/__init__.py)).
- **Bi-DexHands** has BlockStack: two Shadow hands, two blocks, one tower ([paper](https://arxiv.org/pdf/2206.08686)). It runs on legacy Isaac Gym, with no dated update since February 2023 ([README](https://raw.githubusercontent.com/PKU-MARL/DexterousHands/main/README.md)).
- **HumanoidBench**'s `h1hand-insert_normal/small` tasks are single insertions ([repo](https://github.com/carlosferrazza/humanoid-bench)).

**HandsOn (Oct 2026) is the only maintained suite with several assembly-flavoured dexterous tasks on rigid parts and demos.** Its tasks are:

- **Stack Blocks**: 4 blocks, large wooden base at the bottom, hands off for 0.5 s.
- **Align Blocks in Midair**: bimanual face mating.
- **Fit Device Cover**.
- **Connect Charger and Cable**: two sequential insertions.
- **Insert Peg**: adapted from IndustReal via DexJoCo.

Best success over 100 episodes is **10% on Stack Blocks**, 14% on Insert Peg, 4% on Fit Device Cover, 3% on Align Blocks and 1% on Charger+Cable. On Stack Blocks the policy kept all four layers in only 30 of 164 attempts. Many failures happened after release, which means the task really does test stability ([HandsOn](https://arxiv.org/html/2610.26765)).

The best dexterous assembly results come from **method papers, not benchmarks**. Play2Perfect uses a 22-DoF Sharpa hand on a KUKA iiwa in Isaac Sim with three tasks: a T-peg at clearances down to 0.2 mm, a 3×-scale Fabrica beam assembled in 2 steps, and a FurnitureBench screw-in leg. Without play pretraining, RL from scratch scores **0 successes after 24 h**. With pretraining it reaches **95/92/80% at 4/1/0.2 mm** in simulation. Zero-shot on the real robot it scores 7/10 on the second beam step and 5/10 on full screwing ([Play2Perfect](https://arxiv.org/html/2606.26428v1)). Its parts come from public sources, so the tasks can be reimplemented even without released code. "Assembling Two Parts in One Hand" (CoRL 2026) mates bottle, syringe and marker parts in-hand and says code is available, but it is two-piece ([arXiv](https://arxiv.org/abs/2609.10137)). Several new bimanual dexterous benchmarks have demos but do not foreground assembly. **Bench2Dex** has 26 tasks, 12 hands and 1.3K demos on Isaac Lab 2.3.2 under MIT ([GitHub](https://github.com/Bench2Dex/Bench2Dex)), and it matters mainly as a ready multi-hand host. BiDex-100 has 106 tasks ([arXiv](https://arxiv.org/abs/2610.25459)). RoboShadow has 51 millimetre-precision tasks with a best of 12.6% ([arXiv](https://arxiv.org/abs/2612.09980)); its end effector and Duplo content are UNVERIFIED.

## Gripper suites hold the real multi-piece physics

Multi-piece, stability-aware building is well developed, but only with grippers:

- **WorkBenchMark** (2026, LIBERO/MuJoCo, Panda) has the cleanest curriculum. It has 400 Duplo tasks in four tiers: 2-brick stacks, 3–5-brick vertical stacks, 3–12-brick 3D shapes, and 3–12 bricks with overhangs. Task generation enforces connectivity, support ratio and per-layer access. A fine-tuned VLA falls from **82% on T1 to 2% on T4**, while an assembly-by-disassembly planner still gets 62% ([WorkBenchMark](https://arxiv.org/html/2606.19358v2)). That spread is the "physics reasoning" signal the user wants.
- **BuilderBench** (MuJoCo, MIT license) has 51 block-structure targets curated to test physics and long-horizon planning. LLM agents and tabula-rasa RL "cannot solve any of the non-trivial tasks" ([arXiv](https://arxiv.org/abs/2510.06288); [GitHub](https://github.com/rajghugare19/builderbench)).
- **Blox-Net** ([arXiv](https://arxiv.org/pdf/2409.17126)) and **StackGen** ([arXiv](https://arxiv.org/html/2409.18098v2)) are generators of physically stable 3–10-block targets, which could feed a dex-hand environment with unlimited goals.
- **Fabrica** (CoRL 2025) has 7 assemblies of 5–9 parts each, with precedence planning, automated fixtures and RL for contact steps, and 80% successful real steps ([arXiv](https://arxiv.org/abs/2506.05168v1)). It is closest to true mechanical assembly.
- **ASAP** offers 2,146 CAD assemblies of 3 to 50+ parts for gravity-feasible sequence planning ([arXiv](https://arxiv.org/pdf/2309.16909)).

DexMimicGen's ThreePieceAssembly is the only task here with a large shipped demo set: 1,000 generated demos per task under CC-BY 4.0. Its jump from **3.3% with source demos only to 80.7% with generated data** shows that demo volume, not task design, is what limits imitation on short assemblies ([DexMimicGen](https://arxiv.org/html/2410.24185)).

Porting effort depends on contact physics more than on hands:

- **Block structures are cheap to port.** Cubes and cylinders are simple contacts. MuJoCo Menagerie supplies Allegro, LEAP and Shadow models; that they load cleanly into BuilderBench is UNVERIFIED.
- **Duplo is moderate.** Stud press-fit needs pressing force, finger access per layer differs from a gripper's, and it is UNVERIFIED whether WorkBenchMark simulates the interlock physically or snaps bricks in place.
- **Tight CAD fits are the hardest, and belong in Isaac Lab.** It has SDF contacts, the Factory/FORGE/AutoMate parts (all Franka-gripper, RL-only, no demos), and a Kuka-Allegro "Dexsuite" articulation ([v2.3 env list](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments)). FORGE's multistage planetary-gear assembly is a natural template for chaining gear steps ([arXiv](https://arxiv.org/abs/2408.04587)).
- **FurnitureSim is a heavy lift.** It has multi-part furniture with screwing and 5,000+ real demos, but it sits on deprecated IsaacGym ([arXiv](https://arxiv.org/abs/2305.12821)).

AutoMate, Factory peg/nut, ManiSkill3 PegInsertionSide/PlugCharger and 2BY2 are all single-step, two-piece tasks. Keep them for sub-skill pretraining.

## Best fits, ranked

| Rank | Task | Pieces | Sequential steps | Physics reasoning | End effector | Simulator / maintenance | Demos shipped? | Best reported success (difficulty) | License / code | Porting effort |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | HandsOn Stack Blocks / Stack Boxes ([src](https://arxiv.org/html/2610.26765)) | 4 | ~3 placements, 4 layers | Order (big piece at bottom), support, post-release stability | **Dex hand** (Wuji; 6 hands supported) | Isaac Sim 5.1, new (Oct 2026) | Suite has 18K sim trajectories; Stack Boxes is eval-only | **10%** (very hard) | Code on GitHub; dataset license and download location not stated | None |
| 2 | BuilderBench structures + StackGen/Blox-Net targets ([BB](https://github.com/rajghugare19/builderbench), [SG](https://arxiv.org/html/2409.18098v2)) | ~3–10 blocks (BuilderBench counts inferred) | One placement per block | Gravity stability, balance, order, which block goes where | Gripper / generic arm | MuJoCo, maintained | No | RL/LLM fail non-trivial tasks | MIT (BuilderBench); StackGen code linked | **Low**: swap in Menagerie hand |
| 3 | WorkBenchMark Duplo T2–T4 ([src](https://arxiv.org/html/2606.19358v2)) | 3–12 bricks | 3–12 | Support ratio, overhangs, connectivity, order, access | Panda gripper | LIBERO/MuJoCo, 2026 | No (sim + tasks said released) | VLA T4 **2%**, planner 62% | No license stated (UNVERIFIED download) | Medium: press-fit, finger access |
| 4 | Play2Perfect Assemble-Beam / Screw-Leg ([src](https://arxiv.org/html/2606.26428v1)) | Multi-part Fabrica beam; leg + tabletop | Beam 2; leg insert then screw | Tolerance to 0.2 mm, order, regrasp, screwing | **Dex hand** (Sharpa 22-DoF) | Isaac Sim, 2026 | No (RL, no demos) | Sim 80% at 0.2 mm (insertion); real beam 7/10, screw 5/10 | Code not confirmed | High: reimplement from public CAD |
| 5 | Fabrica assemblies ([src](https://arxiv.org/abs/2506.05168v1)) | 5–9 | ~4–8 mates + regrasps (inferred) | Precedence, fixturing, contact-rich fit | Dual-arm (gripper; UNVERIFIED type) | Simulator UNVERIFIED | No | 80% real steps | License UNVERIFIED | High: two dex hands, SDF tuning |
| 6 | HandsOn Fit Device Cover / Charger+Cable / Align Blocks ([src](https://arxiv.org/html/2610.26765)) | 2–3 | 2–3 | Alignment, sequential insertion, bimanual | **Dex hands** | Isaac Sim 5.1 | Yes (suite) | **1–4%** | As rank 1 | None |
| 7 | DexMimicGen TwoArmThreePieceAssembly ([env](https://raw.githubusercontent.com/NVlabs/dexmimicgen/main/environments.md), [results](https://arxiv.org/html/2410.24185)) | 3 | 2 mates | Order, fit | **Gripper** (correction) | robosuite/MuJoCo CPU | **Yes**, 1K generated | 3.3% → 80.7% | Data CC-BY 4.0; code NVIDIA SCL | Medium: codebase has Panda dex hands; new source demos needed |
| 8 | Isaac Lab FORGE/Factory gears chained ([src](https://arxiv.org/abs/2408.04587)) | 3+ (planetary) | Multistage | Fit, threading, meshing | Franka gripper | Isaac Lab, maintained | No | Not given in abstract | Isaac Lab open source | Medium: Kuka-Allegro already in framework |
| 9 | FurnitureSim ([src](https://arxiv.org/abs/2305.12821)) | ~2–6 per model (UNVERIFIED) | Long horizon, screwing | Alignment, threading, order | Franka gripper | IsaacGym, **deprecated** | Real demos 5K+ | — | Open (license UNVERIFIED) | Medium–high |
| 10 | Bi-DexHands BlockStack ([src](https://arxiv.org/pdf/2206.08686)) | 2 | 1 | Basic stacking | **Dex hands** (2 Shadow) | Isaac Gym, **unmaintained** | No | — | Apache | Low, but too easy |
| — | ManiSkill3 InsertFlower, HumanoidBench insert, AutoMate, 2BY2 | 1–2 | 1 | Placement or single insertion | Mixed | Maintained | Some | — | Open | Deprioritized |

## Human assembly data stops at two objects with poses

The datasets EgoVerse could retarget from split cleanly into two groups:

- **Real multi-piece assembly, but hand pose only.** Assembly101 (101 take-apart toy vehicles, egocentric and static views) has 3D hand pose but no object 6D pose ([arXiv](https://arxiv.org/pdf/2203.14712); [comparison](https://arxiv.org/pdf/2403.09805)). IKEA-ASM and HA-ViD are believed to be the same (UNVERIFIED).
- **Sim-ready object pose, but one or two objects per step.** These have MANO hands plus object meshes and poses:
  - **OakInk2**: 627 bimanual sequences, 264 of them long-horizon complex tasks, 1 egocentric + 3 third-person views. It releases MANO, object transforms, meshes and scene-graph "programs" ([CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf); [GitHub](https://github.com/oakink/OakInk2)). Its license and pieces-per-task are unverified.
  - **TACO**: tool-on-target, about 2 objects per sequence ([arXiv](https://arxiv.org/abs/2401.08399v2)).
  - **HOT3D**: egocentric, 33 rigid objects, kitchen and office actions ([CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Banerjee_HOT3D_Hand_and_Object_Tracking_in_3D_from_Egocentric_Multi-View_CVPR_2025_paper.pdf)).
  - **GigaHands**: 14k clips, not egocentric ([arXiv](https://arxiv.org/abs/2412.04244v3)).

EgoDex is the largest egocentric set at 829 h, but it has **no object pose** ([arXiv](https://arxiv.org/abs/2505.11709)). No LEGO or block-building dataset with hand pose plus per-block 6D pose turned up.

Retargeting into simulation works for two-piece mating:

- **ManipTrans/DexManipNet** is the most usable released corpus. It has 3.3K IsaacGym episodes from OakInk2 and FAVOR across Inspire, Shadow, Allegro and XHand, including pen capping and bottle unscrewing ([arXiv](https://arxiv.org/abs/2503.21860)). Code is GPL-3.0 and some hand URDFs are restricted ([GitHub](https://github.com/ManipTrans/ManipTrans)).
- **DexMachina** handles articulated ARCTIC objects with decaying virtual-object controllers ([arXiv](https://arxiv.org/abs/2505.24853v1)). Whether it supports multiple free rigid bodies is unconfirmed.
- **Dex-X** shows the monocular-video recipe (FoundationPose + WiLoR → retarget → PPO with force inputs, in Isaac Lab) reaching **43.1% on peg insertion**, where pure kinematic retargeting gets 0% ([Dex-X](https://arxiv.org/html/2609.07747v1)).

No pipeline has demonstrated assembly of more than two rigid parts from human data. HandsOn calls precision fits "essentially unsolved". Several 2026 retargeting preprints (DexOAK, CARD, DexForge, C2Dex, DexLink) were seen by title only and are UNVERIFIED.

## Recommendation: build a dex-hand block-to-part ladder in Isaac Lab

Use **HandsOn Stack Blocks** now as the off-the-shelf dexterous baseline. It has 4 pieces, real stability failures and 10% headroom. Check its dataset access and license first.

The main investment should be a new suite in **Isaac Lab**. Isaac Lab is the right host because it has SDF contacts for tight fits, a Kuka-Allegro articulation, and Bench2Dex's 12 hands. Structure the suite as a difficulty ladder that holds the hand fixed while physics demands grow:

1. **Stability.** Start with BuilderBench/StackGen-style stable structures of cuboids and cylinders, using WorkBenchMark's tiers: 2-piece stack, 3–5 vertical, 3D shapes, overhangs.
2. **Fit.** Add pieces with real clearances, following Play2Perfect's 4 → 1 → 0.2 mm curriculum on Fabrica or ASAP CAD parts. Put FORGE-style gear chains or a screw-in leg at the top.

Define success as **relative part poses within tolerance plus a post-release hold** (HandsOn uses 0.5 s). That makes stability and order part of the metric rather than something the reader has to judge.

For demos, combine two sources:

- **Simulated demos.** Train per-step RL experts (scratch RL scores 0% on tight fits, so pretrain or use a curriculum), then expand them with Mimic-style generation. DexMimicGen's 3.3% → 80.7% jump is the evidence that volume matters.
- **Human demos.** Record egocentric human builds of 3–6-part kits whose CAD is known (3D-printed blocks, peg-board, a take-apart toy), recover per-part pose with FoundationPose, and convert with ManipTrans-style residual RL. Validate that pipeline first on DexManipNet's capping and screwing episodes.

## Conclusion

The bottleneck has shifted from task ideas to physics-faithful contact plus data. Gripper benchmarks already show that difficulty in multi-piece building scales with support and overhang reasoning (82% → 2% across WorkBenchMark tiers). Dexterous suites show that hands fail mostly at release and fit, not at reaching. A dex-hand benchmark that inherits the first property and measures the second would be the first of its kind.

For EgoVerse, there is a second opening. The missing human dataset, egocentric multi-piece rigid assembly with hand pose and per-part 6D pose, is something its capture stack can produce directly. Pairing that dataset with the matching simulated task would let co-training on human, sim and real data be tested on a task that no one has yet made public.
