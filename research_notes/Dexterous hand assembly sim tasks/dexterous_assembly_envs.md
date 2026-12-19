# Simulated Assembly-Style Tasks for Dexterous Multi-Finger Hands on Rigid Objects

Scope note: this research was run on 2026-12-19 with about 25 tool calls. The session's network allowlist blocked maniskill.readthedocs.io and huggingface.co. As a result, ManiSkill facts come from GitHub raw source files, and Bench2Dex facts come from the arXiv abstract plus search snippets. Anything marked UNVERIFIED comes from background knowledge or secondary snippets and was not checked against a primary source.

Mid-task refinement from the user, via the coordinator: favor MULTI-PIECE, multi-step assembly that needs physical reasoning. That means stability under gravity, support and balance, placement order, fit and tolerance, and choosing which piece goes where. Single peg insertions are deprioritized. The last section ranks the best fits.

## What dexterous assembly-ish tasks exist in established sim suites (verified per suite)?

### Takeaway
Established suites have very few dexterous-hand assembly tasks on rigid parts:
- **ManiSkill3** has one loose "insertion" task, InsertFlower (Ability hand). It is really placing a flower into a box above a vase.
- **HumanoidBench** has insert_normal and insert_small (H1 robot with Shadow hands).
- **Bi-DexHands** has BlockStack with 2 blocks. It runs on legacy Isaac Gym and is unmaintained.
- **DexMimicGen**: the assembly tasks (Threading, ThreePieceAssembly) use parallel-jaw grippers, not hands. Its dexterous-hand tasks are cleanup, lift, pour, coffee and sort.
- **HandsOn** (Oct 2026, Isaac Sim, Wuji/Sharpa hands) is the strongest newer suite. It has Stack Blocks (4 blocks), Align Blocks in Midair, Fit Device Cover, Insert Peg and Connect Charger+Cable, and best success on these is only 1–14%.

### Cited Findings
**ManiSkill3 (SAPIEN, maintained)**
- The dexterity module imports only three tasks: `RotateValveEnv`, `RotateSingleObjectInHand` and `InsertFlowerEnv` — [ManiSkill dexterity __init__.py](https://raw.githubusercontent.com/haosulab/ManiSkill/main/mani_skill/envs/tasks/dexterity/__init__.py)
- `InsertFlower-v1` details — [insert_flower.py](https://raw.githubusercontent.com/haosulab/ManiSkill/main/mani_skill/envs/tasks/dexterity/insert_flower.py):
  - Robot: `floating_ability_hand_right`, a single floating Ability hand.
  - Episode: `max_episode_steps=300`. Assets come from `oakink-v2`.
  - Objects: a static vase (CoACD collision) and a dynamic rigid flower with ±0.05 m spawn noise.
  - Success: the flower position is inside an AABB box above the vase. There is no orientation or depth check.
  - Rewards: dense and normalized_dense only.
  - Observations: a 128×128 camera plus state.
  - Control and sim Hz are not overridden, so BaseEnv defaults apply.

**Bi-DexHands / DexterousHands (PKU-MARL; Isaac Gym Preview 3/4, legacy)** — [DexterousHands README](https://raw.githubusercontent.com/PKU-MARL/DexterousHands/main/README.md)
- Tasks: Over, CatchUnderarm, CatchOver2Underarm, CatchAbreast, TwoCatchUnderarm, LiftUnderarm, Door Open/Close (4 variants), BottleCap, PushBlock, Scissors, Pen, SwingCup, TurnButton/Switch, GraspAndPlace, BlockStack, ReOrientation, PourWater.
- There are no insertion tasks. A "factory environment" item on the roadmap is unchecked, the last dated update is 2023/02/09, there are known PhysX CUDA bugs, and the license is Apache.
- Older context: BlockStack uses dual hands and two blocks, and the goal is to stack them "as a tower" — [Bi-DexHands paper](https://arxiv.org/pdf/2206.08686)
- BottleCap, Pen, Scissors, Door and Switch involve jointed objects. This is my inference from the task names.

**DexMimicGen (robosuite/MuJoCo; arXiv 2410.24185)**
- Embodiments by environment — [environments.md](https://raw.githubusercontent.com/NVlabs/dexmimicgen/main/environments.md):
  - Two Panda arms with parallel grippers: TwoArmThreading, TwoArmThreePieceAssembly, TwoArmTransport.
  - Two Panda arms with dexterous hands: TwoArmDrawerCleanup, TwoArmBoxCleanup, TwoArmLiftTray.
  - Humanoid with dexterous hands: TwoArmCoffee, TwoArmPouring, TwoArmCanSortRandom.
  - So the assembly tasks are gripper-only.
- Image-policy success, from source demos only → best with generated data — [DexMimicGen](https://arxiv.org/html/2410.24185):

  | Task | Source demos only | Best with generated data |
  |---|---|---|
  | Piece Assembly | 3.3% | 80.7% |
  | Threading | 1.3% | 69.3% |
  | Transport | 52.7% | 83.3% |
  | Box Cleanup | 62.0% | 94.7% |
  | Drawer Cleanup | 0.7% | 80.0% |
  | Tray Lift | 3.3% | 88.7% |
  | Pouring | 0.7% | 79.3% |
  | Coffee | 14.7% | 84.7% |
  | Can Sorting | 0.7% | 97.3% |

  Each dexterous-hand task had 5 source demos, and 1,000 demos were generated per task.
- Data is HDF5 on HF `MimicGen/dexmimicgen_datasets` under CC-BY 4.0. Code is under the NVIDIA Source Code License — [README](https://raw.githubusercontent.com/NVlabs/dexmimicgen/main/README.md)

**HumanoidBench (MuJoCo, 2024)**
- Includes `h1hand-insert_normal-v0` and `h1hand-insert_small-v0` (H1 with two Shadow hands), plus G1 variants with three-finger hands — [repo](https://github.com/carlosferrazza/humanoid-bench); [paper](https://arxiv.org/html/2403.10506v2)

**HandsOn (arXiv 2610.26765, Oct 2026) — the most relevant new dex suite**
- Platform: Isaac Sim 5.1 with the PhysX backend (Newton is also supported). It supports 5 arms and 6 hands. Experiments use ROKAE AR5 arms with first-generation Wuji hands (20 DoF each), and the Sharpa hand is also supported. About 200 assets, covering rigid, articulated and deformable objects — [HandsOn](https://arxiv.org/html/2610.26765)
- Tasks: 66 in total, split into Core-50 (with demos) and Transfer-16 (evaluation only). The dataset has 18,000 sim trajectories (about 56 h, 3 camera views). Code is at github.com/TsinghuaC3I/HandsOn. The paper gives no dataset license and no clear dataset download location — [HandsOn](https://arxiv.org/html/2610.26765)
- Assembly-relevant tasks — [HandsOn](https://arxiv.org/html/2610.26765):
  - Stack Blocks (#44): 4 blocks in 4 distinct height layers, with the large wood block at the bottom. Success = hand off the blocks for 0.5 s.
  - Stack Boxes (Transfer): the same task with package boxes.
  - Align Blocks in Midair (#01): bimanual face mating, held for 0.4 s.
  - Fit Device Cover (#06): bimanual carry, align and seat.
  - Connect Charger and Cable (#02): 2 sequential insertions.
  - Insert Peg (#09): adapted from IndustReal via DexJoCo.
  - Cover Box and Cover Pitcher: lid seating.
- Best per-task success, out of 100 episodes: Stack Blocks 10% (OpenWAM), Insert Peg 14%, Align Blocks 3%, Fit Device Cover 4%, Connect Charger+Cable 1%. The "precision fit" group pools to 2.2%. On Stack Blocks the policy kept four layers in 30 of 164 attempts — [HandsOn](https://arxiv.org/html/2610.26765)

### Inferences
- Among maintained suites with demos, HandsOn has the most assembly-relevant dexterous tasks on rigid parts. Its success rates are very low, so there is a lot of headroom.
- HandsOn's Insert Peg is derived from DexJoCo, which suggests that DexJoCo (MuJoCo, arXiv 2605.16257) ports IndustReal-style parts to dexterous hands. I did not open DexJoCo, so this is UNVERIFIED.

### Gaps
- I did not retrieve the HumanoidBench insert geometry or its state-of-the-art success rates.
- I did not check these: GR00T GR-1 tabletop task list, RoboCasa humanoid tasks, DexArt (UNVERIFIED background: its objects are articulated), Isaac Lab Factory/AutoMate/IndustReal dex ports, TacSL, DexterityGen, DexVerse (the PDF was too large to fetch), DexArena and DuoBench.

## Which 2025–2026 papers propose dexterous-hand assembly benchmarks/datasets, and do they release code?

### Takeaway
The strongest dexterous assembly results are method papers rather than released benchmarks. The two main ones are Play2Perfect (Sharpa hand: tight insertion, multi-part beam, screw-in leg) and "Assembling Two Parts in One Hand" (CoRL 2026). There are also several bimanual dex benchmarks with demos: Bench2Dex, BiDex-100 and RoboShadow. Their abstracts do not clearly list multi-piece assembly.

### Cited Findings
**Play2Perfect (arXiv 2606.26428, 2026)** — [Play2Perfect](https://arxiv.org/html/2606.26428v1)
- Setup: 22-DoF Sharpa hand on a KUKA iiwa 14, simulated in Isaac Sim. Physics runs at 120 Hz and the policy at 60 Hz.
- Tasks, all on rigid CAD parts:
  - Tight-Insertion: a T-peg at clearances from 5 mm down to 0.2 mm.
  - Assemble-Beam: a Fabrica multi-part beam at 3× scale, in 2 steps.
  - Screw-Leg: from FurnitureBench.
- Simulation results:
  - Training from scratch gets 0 successes after 24 h.
  - With play pretraining: 95%, 92% and 80% success at 4 mm, 1 mm and 0.2 mm clearance.
- Real robot, zero-shot:
  - Tight-Insertion at 0.5 mm: 6/10.
  - Beam: 8/10 on step 1 and 7/10 on step 2.
  - Screw-Leg: 5/10 for full screwing.
- Data and release: no demos are used; pretraining is RL on 1,000 procedural objects. Release of code or checkpoints is not stated; there is only a project page.

**"Assembling Two Parts in One Hand" (arXiv 2609.10137, CoRL 2026)**
- In-hand mating of two rigid parts with no fixture. Tasks are Bottle, Syringe and Marker.
- Trained only in simulation and transferred zero-shot to a real robot with a single camera.
- The abstract says "videos and code are available" at ltbgbird.github.io/in-hand-assembly-page.
- The hand model and simulator are not given in the abstract — [arXiv](https://arxiv.org/abs/2609.10137)

**Bench2Dex (arXiv 2609.15726, Sep 2026)**
- 12 dexterous hands, 26 bimanual visuo-tactile tasks and about 1.3K teleoperated demos. Baselines are ACT, DP, pi0.5 and GR00T N1.5. Project page: bench2dex.github.io — [arXiv](https://arxiv.org/abs/2609.15726)
- Secondary snippets mention Isaac Lab, a peg-in-hole tactile dataset, tool use (hammer, screwdriver) and articulated tasks. This is UNVERIFIED and may conflate two papers — [ResearchGate](https://www.researchgate.net/publication/414315245_Bench2Dex_Benchmarking_Visuo-Tactile_Bimanual_Dexterous_Manipulation_Across_Dexterous_Hands)

**BiDex-100 (arXiv 2610.25459)**
- 106 bimanual dex tasks with 8,080 teleoperated demos. The abstract names no assembly tasks and no simulator — [arXiv](https://arxiv.org/abs/2610.25459)

**RoboShadow (arXiv 2612.09980, Dec 2026)**
- A real-to-sim "shadow" of a dual-arm workbench. It has 51 bimanual tasks across 3 levels, emphasizing millimeter precision.
- The best fine-tuned VLA/WAM reaches 12.6% with 50 demos, 1.2% with 5 demos, and 0% with none.
- The abstract does not say whether the end effectors are hands or grippers. A search snippet mentions DUPLO stacking and multi-brick structures; this is UNVERIFIED.
- Release is promised in the future tense — [arXiv](https://arxiv.org/abs/2612.09980); [search snippet](https://arxiv.org/pdf/2612.09980)

**Other items**
- A force-tactile dexterous peg-in-hole sim benchmark across multiple embodiments, on Isaac Gym. UNVERIFIED, with no arXiv ID found — [ResearchGate](https://www.researchgate.net/publication/408401128_A_Simulation_Benchmark_for_Dexterous_Peg-in-Hole_Assembly_with_Force-Tactile-based_Pose_Estimation_across_Multiple_Embodiments)
- "Beyond Binary" (arXiv 2605.28812): blind dexterous peg-in-hole with zero-shot sim-to-real. Raw taxels underperform — [arXiv](https://arxiv.org/abs/2605.28812)
- "From Power to Precision" (arXiv 2511.13710): a real-robot M4 nut onto an M3 bolt. Success rose from 0% to 66.7%. This is not a sim environment — [arXiv](https://arxiv.org/html/2511.13710)
- Gripper-only context:
  - VT-Refine, bimanual visuo-tactile assembly with 5 tasks — [arXiv](https://arxiv.org/html/2510.14930v1)
  - VTDexManip (ICLR 2025), 6 visuo-tactile dex tasks, none of them assembly — [paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/e19b6f65791e350347bcff8a3955cb5b-Paper-Conference.pdf)

### Inferences
- Play2Perfect's parts come from public sources (Fabrica, FurnitureBench). That makes it the best template to reimplement even if the code is not released.

### Gaps
- I did not confirm code, demo or license release for Play2Perfect, Bench2Dex or the in-hand assembly paper.
- I found no dex-hand gear-meshing benchmark.

## Physical-reasoning construction benchmarks (block worlds, stable structures, LEGO/Duplo, Jenga), including gripper-based ones portable to dex hands

### Takeaway
Multi-piece, stability-aware construction is well covered with GRIPPERS. The key sources are:
- **WorkBenchMark**: 400 Duplo tasks with 2–12 bricks, including overhangs and support-ratio checks, built on LIBERO/MuJoCo.
- **Blox-Net** and **StackGen**: VLM- or diffusion-designed stable block structures, checked by physics simulation.
- **JARVIS**: 50 LEGO manual tasks in Isaac Sim.
- **Jenga** sims: stability prediction; ReDMan includes a dexterous Jenga task.

None of these is natively a dexterous-hand environment except ReDMan's Jenga and HandsOn's Stack Blocks.

### Cited Findings
- **WorkBenchMark** (arXiv 2606.19358, 2026) — [WorkBenchMark](https://arxiv.org/html/2606.19358v2):
  - Platform: LIBERO on MuJoCo with a Panda arm; real-robot tests on a UR5.
  - Tasks: 400 Duplo tasks, 100 per tier:
    - T1: 2-brick stacking.
    - T2: 3–5 brick vertical stacking.
    - T3: 3–12 brick 3D shapes.
    - T4: 3–12 bricks with overhangs.
  - Task-generation checks: connectivity, support ratio, same-layer non-overlap and per-layer gripper access.
  - Success = the product sits in the assembly area and no longer touches the robot. A stability-violation metric counts disconnected bricks.
  - Baseline success by tier:

    | Method | T1 | T2 | T3 | T4 |
    |---|---|---|---|---|
    | Assembly-by-Disassembly (ABD) | 94% | 87% | 67% | 62% |
    | Fine-tuned VLA | 82% | 63% | 23% | 2% |
    | Zero-shot VLM/VLA | 70% | 59% | 19% | 5% |

  - Release: the paper says the benchmark and sim are released, at workbenchmark.github.io. It gives no code license.
- **Blox-Net** (ICRA 2025, arXiv 2409.17126):
  - GPT-4o designs block structures, physics simulation filters them for stability, and a 6-axis arm builds them.
  - Block placement is 99.2% accurate. Five designs of 3–10 blocks were each built 10 times in a row without human intervention.
  - Only cuboid and cylinder blocks are used — [arXiv](https://arxiv.org/pdf/2409.17126); [ICRA camera-ready](https://autolab.berkeley.edu/assets/publications/media/2025-ICRA-Blox-Net-Camera-Ready.pdf)
  - Follow-up: IDfRA (arXiv 2509.16998) adds self-verification with a simulated arm — [arXiv](https://arxiv.org/pdf/2509.16998)
- **StackGen** (arXiv 2409.18098):
  - A diffusion model generates 6-DoF block poses for stable structures from a silhouette. It was evaluated in sim and on a real UR5. Code is linked from ripl.github.io/StackGen — [arXiv](https://arxiv.org/html/2409.18098v2)
  - Follow-ups: StackGen3D (arXiv 2610.31803) uses multiview silhouettes and a support-graph stability predictor — [arXiv](https://arxiv.org/pdf/2610.31803); "Stack It Up!" (arXiv 2508.02093) works from sketches — [arXiv](https://arxiv.org/html/2508.02093v1)
- **JARVIS** (arXiv 2610.27618): LEGO assembly from visual manuals in Isaac Sim. 50 tasks at easy, medium and hard levels, on a single Franka — [search summary of arXiv](https://arxiv.org/pdf/2610.27618). Details are UNVERIFIED because I did not fetch the paper.
- Brick-assembly literature list — [Awesome-Brick-Assembly-Robot-Creativity](https://github.com/intelligent-control-lab/Awesome-Brick-Assembly-Robot-Creativity)
- **Jenga**:
  - arXiv 2505.09377 (2025) trains block selection and extraction in sim on full-size towers. It uses a graph-based classifier to predict collapse — [arXiv](https://arxiv.org/pdf/2505.09377)
  - The ReDMan safe-RL dexterous platform has a Jenga task where the whole structure must stay stable — [ReDMan PDF](https://geng-haoran.github.io/pdf/RedMan.pdf)
- **Real-world dexterous stacking**: a Three-Block Tower task (7-DoF arm with a 20-DoF hand). Success rose from 25% to 80% with geometric guidance, over n=20 trials — [arXiv 2612.12606](https://arxiv.org/html/2612.12606)
- I found no RL sources for bridge or arch construction in 2024–2026. Older context, from memory and UNVERIFIED: DeepMind's "Structured agents for physical construction" (2019) was abstract, with no robot.

### Inferences
- WorkBenchMark's tier structure is the cleanest ready-made curriculum for multi-piece, physics-aware building. Two things change if it is ported to a dex hand: Duplo stud press-fit needs press force, and per-layer access constraints differ for fingers. This is a natural "port to dex hand" target.
- Blox-Net and StackGen provide generators of stable target structures. These could drive a dex-hand stacking environment, for example in HandsOn or ManiSkill3 with an Allegro/LEAP hand.

### Gaps
- I did not confirm that the WorkBenchMark code is downloadable, or its license.
- RoboShadow's end effector and DUPLO tasks are unverified.
- ReDMan's Jenga task details (hand, simulator, success) were not retrieved.

## Best fits: multi-piece, physics-reasoning, dex-hand, rigid

### Takeaway
No released benchmark fully combines a dexterous hand, 3+ rigid pieces, multi-step building and stability reasoning. The closest off-the-shelf option is HandsOn's Stack Blocks / Stack Boxes: 4 pieces, ordered layering, dex hands, demos, and only 10% best success. The best "port to dex hand" targets are WorkBenchMark's Duplo tiers and DexMimicGen's ThreePieceAssembly. The best physically hard method reference is Play2Perfect's Assemble-Beam and Screw-Leg.

### Cited Findings
Ranked candidates. "Pieces" and "steps" come from the sources; the reasoning column is my characterization of what the task demands.

| Rank | Candidate | Dex hand? | Pieces | Sequential steps | Physical reasoning demanded | Difficulty / status |
|---|---|---|---|---|---|---|
| 1 | HandsOn Stack Blocks (#44) / Stack Boxes ([src](https://arxiv.org/html/2610.26765)) | Yes (Wuji, Isaac Sim) | 4 (one large base piece) | about 3 placements into 4 layers | Ordering (large piece at bottom), support and stability: it must hold 0.5 s after release, and many failures happen after release | Best 10% with demos; Stack Boxes is transfer-only |
| 2 | HandsOn Fit Device Cover / Connect Charger+Cable / Align Blocks in Midair ([src](https://arxiv.org/html/2610.26765)) | Yes, bimanual | 2–3 | 2–3 | Fit and alignment, bimanual coordination, sequential insertion | Best 1–4% |
| 3 | Play2Perfect Assemble-Beam / Screw-Leg ([src](https://arxiv.org/html/2606.26428v1)) | Yes (Sharpa, Isaac Sim) | Multi-part beam (Fabrica); leg + table | Beam: 2 steps; leg: insert, then screw | Tolerance and fit, ordering, regrasping for screwing | Scratch RL 0%; with pretraining, real beam 7/10 and full screw 5/10; code not confirmed |
| 4 | WorkBenchMark Duplo T2–T4 ([src](https://arxiv.org/html/2606.19358v2)) | No (Panda gripper), portable | 3–12 bricks | 3–12 placements | Support ratio, overhangs, connectivity, build order, access | VLA T4 2%, ABD 62%; said to be released |
| 5 | DexMimicGen TwoArmThreePieceAssembly ([src](https://raw.githubusercontent.com/NVlabs/dexmimicgen/main/environments.md), [results](https://arxiv.org/html/2410.24185)) | No (grippers); the same codebase has Panda dex-hand embodiments | 3 | 2 mates | Ordering, fit | 3.3% from source demos, 80.7% with 1K generated demos; data CC-BY 4.0 |
| 6 | Blox-Net / StackGen structures ([Blox-Net](https://arxiv.org/pdf/2409.17126), [StackGen](https://arxiv.org/html/2409.18098v2)) | No, portable | 3–10 blocks | 3–10 | Static stability, design under gravity, placement order | Physics-sim checked; code for StackGen |
| 7 | Bi-DexHands ShadowHandBlockStack ([src](https://arxiv.org/pdf/2206.08686)) | Yes (2 Shadow hands) | 2 | 1 | Basic stacking stability | Legacy Isaac Gym, unmaintained |
| 8 | "Assembling Two Parts in One Hand" ([src](https://arxiv.org/abs/2609.10137)) | Yes | 2 | 1 in-hand mate | Fit, in-hand regrasp | Code claimed; numbers unknown |
| 9 | ReDMan Jenga ([src](https://geng-haoran.github.io/pdf/RedMan.pdf)) | Dex platform | Tower (~54 blocks, UNVERIFIED) | Extraction | Stability under removal (inverse of building) | Details unverified |
| — | ManiSkill3 InsertFlower, HumanoidBench insert | Yes | 1–2 | 1 | Little: placement or insertion | Deprioritized (single insertion) |

### Inferences
- The most practical combinations for "hard but tractable":
  - Use HandsOn Stack Blocks as a ready dex baseline with demos.
  - Build a dex-hand port of WorkBenchMark tiers 2–3 (for example in Isaac Lab or ManiSkill3 with LEAP/Allegro/Shadow). Use Blox-Net or StackGen to generate stable targets.
- For tight-fit multi-part building, Play2Perfect's Fabrica beam is the reference difficulty. Reproducing it requires reimplementing the tasks.

### Gaps
- Several items need checking:
  - Whether the HandsOn dataset can be downloaded, and under what license.
  - Whether DexJoCo or DexVerse include multi-piece building.
  - RoboShadow's end effector and DUPLO tasks.
  - ReDMan Jenga specifics.
- I found no 2024–2026 dex-hand bridge, arch or LEGO-building environment.
