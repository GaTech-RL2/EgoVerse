# Robot assembly benchmarks and datasets with rigid parts that could be ported to dexterous hands (2024–2026)

Research date: 2026-12-19. Method: web search plus fetches of arXiv abstracts and GitHub READMEs.

Several hosts were blocked in this session: isaac-sim.github.io, docs.nvidia.com, openaccess.thecvf.com, play2perfect.github.io and fabrica.csail.mit.edu. GitHub API access to isaac-sim/IsaacLab was also unavailable. As a result, the Isaac Lab environment lists come from search-result snippets rather than the docs pages.

Items marked **UNVERIFIED** come from the researcher's prior knowledge and were not confirmed against a source fetched this session.

**Scope refinement from the coordinator:** the user wants multi-piece assembly. The robot picks up several separate pieces and puts them together, and must reason about physics: stability under gravity, support and balance, ordering, fit and tolerance, and which piece goes where. Single-step peg insertion is deprioritized. The last section, "Best fits", ranks candidates against this refined scope.

## Q1. Isaac Lab Factory, AutoMate, IndustReal, FORGE, TacSL, and 2025–2026 Isaac Lab assembly additions

### Takeaway
Isaac Lab has the most mature, maintained GPU suite of rigid-part assembly tasks:
- Factory: peg insertion, gear mesh and nut thread.
- FORGE: force-sensing versions of the same three tasks.
- AutoMate: a plug-into-socket environment over 100 assets.

All of these use a Franka with a parallel gripper, are trained with RL, and ship no teleop demonstrations. Nearly all are single-step, two-part insertions, so they fit the refined "multi-piece" scope poorly. The exception is FORGE's planetary-gear multistage assembly in the paper.

The same framework ships Kuka-Allegro dexterous environments ("Dexsuite"), which makes it the lowest-friction host for a dexterous-hand port.

### Cited Findings
- Isaac Lab ships the Factory tasks (peg insertion, gear meshing, nut-bolt fastening). It also lists environments built on "100 diverse assembly tasks, each involving the insertion of a plug into a socket" (AutoMate):
  - `Isaac-AutoMate-Assembly-Direct-v0`
  - a disassembly variant that is scripted and has no learned policy
  
  Sources: [Isaac Lab v2.3 environments (search snippet)](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments); [NVIDIA R²D² blog](https://developer.nvidia.com/blog/r2d2-unlocking-robotic-assembly-and-contact-rich-manipulation-with-nvidia-research)
- Environment IDs in the v2.2 docs:
  - `Isaac-Factory-PegInsert-Direct-v0`
  - `Isaac-Factory-GearMesh-Direct-v0` (Franka; inserts and meshes a gear onto a base)
  - a Factory nut-thread task
  - FORGE equivalents: `Isaac-Forge-PegInsert-Direct-v0`, plus gear-mesh and nut-thread variants that add force sensing
  - The 3.0 betas reorganize the naming.
  
  Sources: [v2.2.0 env list (snippet)](https://isaac-sim.github.io/IsaacLab/v2.2.0/source/overview/environments.html); [v3.0.0-beta2](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/overview/environments.html)
- Isaac Lab v2.3 adds `Isaac-Dexsuite-Kuka-Allegro-Lift-v0` and `Isaac-Dexsuite-Kuka-Allegro-Reorient-v0`. In both, a primitive shape is lifted or reoriented to a target pose. — [v2.3.0 env list (snippet)](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments)
- **AutoMate** (Tang et al., arXiv 2407.08028, July 2024; RSS 2024 is UNVERIFIED):
  - 100 assemblies "compatible with simulation and the real world"
  - specialist policies reach 80%+ simulation success on 80 assemblies
  - a generalist policy reaches 80%+ on 20 assemblies
  - zero-shot sim-to-real "matches or exceeds" simulation
  
  Source: [arXiv 2407.08028](https://arxiv.org/abs/2407.08028). Each AutoMate assembly is one plug into one socket.
- **FORGE** (arXiv 2408.04587; v1 Aug 2024, v2 Jan 2025):
  - adds a force-threshold mechanism and dynamics randomization
  - tasks: snap-fit insertion, and multistage planetary gear assembly (nut threading, insertion, gear meshing)
  - real-robot transfer is shown but no numbers appear in the abstract
  
  Source: [arXiv 2408.04587](https://arxiv.org/abs/2408.04587)
- NVIDIA sim-to-real blog for industrial assembly in Isaac Lab — [NVIDIA blog](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/)
- **IndustReal** (arXiv 2305.17110, RSS 2023; context) — [arXiv](https://arxiv.org/pdf/2305.17110). UNVERIFIED: Franka with a parallel gripper; IsaacGym SDF contacts; peg/hole parts at several tolerances plus gear assembly; RL only.
- **TacSL** (2024, NVIDIA; GPU tactile simulation for insertion) and **Factory** (2022; SDF contact, about 60 nut/bolt, peg/hole and gear assets): **UNVERIFIED**.

### Inferences
- Isaac Lab is the best porting target. It loads arbitrary URDF/USD robots, it already has a Kuka-Allegro articulation, and the assembly parts use SDF collisions.
- Porting means rewriting the Direct env's actions, observations and rewards. The task currently starts from a gripper grasp, so a dexterous version needs a pick phase or an in-hand grasp.
- Turning Factory/FORGE gear tasks into "multi-piece" ones means chaining them: place gear A, then B, then C on shafts. FORGE's planetary gear is the natural template.
- No demonstrations ship with these environments. An IL dataset would have to be generated, for example from RL or scripted experts plus Isaac Lab Mimic.

### Gaps
- The exact v2.3/3.0 env list and asset license could not be fetched (hosts blocked).
- TacSL and IndustReal details were not verified.
- No official dexterous-hand assembly environment in Isaac Lab was found as of 2026. This is not confirmed absent.

## Q2. Survey of named suites: FurnitureBench, Fabrica, ASAP, Two-by-Two, REASSEMBLE, LEGO sims, ManiSkill3, RoboTwin 2.0, RLBench, ARNOLD, BEHAVIOR, MimicGen

### Takeaway
The strongest multi-piece rigid assembly suites are:
- FurnitureSim, on IsaacGym, with 5000+ real demos in FurnitureBench.
- Fabrica: 7 assemblies of 5–9 parts each; a CoRL 2025 award paper.
- ASAP: 2,146 assemblies of 3 to 50+ parts. Its tasks are sequence planning with physical feasibility, not low-level control.

The other named items are weaker for this scope:
- REASSEMBLE (RSS 2025) is a large real dataset on the NIST board with no simulator.
- ManiSkill3 insertion tasks are single-step and gripper-only.
- LEGO benchmarks (WorkBenchMark, JARVIS, StableLego) are multi-piece and stability-relevant, but use grippers.

### Cited Findings
- **FurnitureBench / FurnitureSim** (Heo et al., arXiv 2305.12821, RSS 2023; context):
  - real furniture-assembly benchmark with 5000+ demonstrations and 3D-printable furniture
  - FurnitureSim runs on IsaacGym + Factory as a substitute for the real environment
  
  Sources: [arXiv 2305.12821](https://arxiv.org/abs/2305.12821); [project](https://clvrai.github.io/furniture-bench)
  
  UNVERIFIED details:
  - 8 furniture models: one_leg, lamp, round_table, square_table, desk, chair, stool, cabinet
  - roughly 2–6 parts per model, with screw-in legs
  - long horizon, up to hundreds of steps for square_table
  - Franka with a parallel gripper
  - IsaacGym is legacy and unmaintained
- **Fabrica** (Tian et al., arXiv 2506.05168, CoRL 2025, PMLR v305 pp. 406–419):
  - dual-arm multi-part assembly
  - hierarchical planner covering precedence, sequencing, grasp, motion and automated fixture generation, with RL for contact-rich steps
  - benchmark of 7 multi-part assemblies with 5–9 parts each, spanning furniture, toys and industrial equipment
  - zero-shot sim-to-real reaches 80% successful steps
  - the award is named "Best Paper" on one source and "Outstanding Paper" on another
  
  Sources: [arXiv](https://arxiv.org/abs/2506.05168v1); [PMLR](https://proceedings.mlr.press/v305/tian25a.html); [Autodesk](https://www.research.autodesk.com/publications/fabrica-dual-arm-assembly-general-multi-part-objects-integrated-planning-learning/)
- A related MIT thesis, "Scalable Assembly of General Objects", claims "the largest-scale assembly dataset to date", tested on thousands of simulated assemblies, with 80% successful real steps — [MIT DSpace](https://dspace.mit.edu/entities/publication/7d47dbf3-26e2-476b-9487-cfe41190f060)
- **ASAP** (arXiv 2309.16909, ICRA 2024; context): sequence planning with physical feasibility over 2,146 assemblies of 3 to 50+ parts, derived from the Fusion 360 Gallery dataset and a real mechanical dataset — [arXiv 2309.16909](https://arxiv.org/pdf/2309.16909)
- **Two-by-Two / 2BY2** (arXiv 2504.06961, CVPR 2025):
  - 1,034 instances and 517 pairwise objects with pose and symmetry annotations
  - 18 everyday tasks such as plugging into a socket or placing flowers in a vase
  - two pieces per task; a pose-estimation dataset with no robot demos
  
  Source: [arXiv 2504.06961](https://arxiv.org/abs/2504.06961)
- **MatchMaker** (arXiv 2503.05887): generates paired, simulation-compatible single-axis assembly assets. It notes Assemble-Them-All has 12,970 assets but only about 500 single-axis insertion pairs — [arXiv](https://arxiv.org/html/2503.05887)
- **AssemblyBench** (CVPR 2026, "Physics-Aware Assembly of Complex Industrial Objects") exists, but its contents could not be fetched — [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_AssemblyBench_Physics-Aware_Assembly_of_Complex_Industrial_Objects_CVPR_2026_paper.pdf)
- **REASSEMBLE** (arXiv 2502.05086, RSS 2025, TU Wien):
  - real data on NIST Assembly Task Board 1
  - 4 actions (pick, insert, remove, place) over 17 objects: gears, pegs, connectors, nut threading
  - 4,551 demos (4,035 successful, 781 min)
  - RGB, proprioception, force/torque, audio and event cameras
  
  Sources: [arXiv](https://arxiv.org/abs/2502.05086v1); [TU Wien](https://www.tuwien.at/en/etit/ict/asl/research/datasets)
- **LEGO:**
  - StableLego (arXiv 2402.10711): over 50k LEGO structures with stability labels; code at intelligent-control-lab/StableLego — [arXiv](https://arxiv.org/html/2402.10711v2)
  - WorkBenchMark (arXiv 2606.19358, 2026): Duplo simulation benchmark with 400 tasks in 4 complexity tiers; assembly-by-disassembly baseline; VLA/VLM baselines degrade as spatial complexity grows — [arXiv](https://arxiv.org/pdf/2606.19358)
  - JARVIS (arXiv 2610.27618, 2026): 50 LEGO tasks in Isaac Sim built from visual manuals; Franka with a parallel gripper — [arXiv](https://arxiv.org/pdf/2610.27618)
  - APEX-MR: dual-arm LEGO planning — [ICRA'25 workshop](https://dyalab.mines.edu/2025/icra-workshop/13.pdf)
- **ManiSkill3:**
  - AssemblingKits-v1, PegInsertionSide-v1 and PlugCharger-v1 are 2-finger gripper tasks; AssemblingKits defaults to panda_wristcam
  - PlugCharger has a 200-step episode limit
  - PegInsertionSide succeeds when half the peg is in
  
  Sources: [ManiSkill docs](https://maniskill.readthedocs.io/en/latest/tasks/table_top_gripper/index.html); [ManiSkill3](https://arxiv.org/html/2410.00425v1); [ManiSkill2](https://arxiv.org/pdf/2302.04659)
  
  UNVERIFIED: ManiSkill3 has Allegro/LEAP agents and ships motion-planning demos as HDF5.
- **MimicGen** (2023, robosuite/MuJoCo; context). UNVERIFIED: Square/NutAssembly, Threading, ThreePieceAssembly and others, with D0/D1/D2 variants and about 1000 generated demos each, all with a Panda gripper. ThreePieceAssembly is the only multi-piece task: a base plus 2 stacked pieces, with ordering.
- **RoboTwin 2.0, RLBench, ARNOLD, BEHAVIOR:** not verified this session. UNVERIFIED: these are gripper-centric and their assembly-like tasks are coarse (shape sorter, peg on square).

### Inferences
- Fabrica's assemblies and the FurnitureSim models are the most "assembly-native" multi-piece rigid tasks: several parts, enforced order, fixturing and tight fits.
- REASSEMBLE is useful as a real reference, but a simulated NIST board would have to be built.

### Gaps
- FurnitureSim maintenance status and any Isaac Lab port.
- The Fabrica code and asset license, and the per-assembly part list (project page blocked).
- RoboTwin, RLBench, ARNOLD and BEHAVIOR were not verified.
- AssemblyBench contents were not fetched.

## Q3. 2025–2026 works that scale assembly data or move assembly to dexterous hands

### Takeaway
Dexterous assembly became an active topic in 2026:
- Assembling Two Parts in One Hand (CoRL 2026)
- Play2Perfect (2026): 0.5 mm insertions, multi-part assembly and screwing on multi-fingered robots
- VT-Refine (CoRL 2025): bimanual assembly with simulation RL fine-tuning

Asset scaling comes from:
- MatchMaker
- Assemble-Them-All (12,970 assets)
- the MIT thesis dataset (thousands of simulated assemblies)
- ASAP (2,146 assemblies)

Large 2026 dexterous benchmarks (HandsOn, BiDex-100, Bench2Dex) do not foreground assembly.

### Cited Findings
- **Assembling Two Parts in One Hand** (Pei, Wu, Zhang, Luo, Song; arXiv 2609.10137, 9 Sep 2026; to appear at CoRL 2026):
  - two rigid objects mated in a single dexterous hand, with no fixture
  - tasks: Bottle, Syringe, Marker
  - simulation RL with finger-function rewards and human kinematic priors
  - zero-shot sim-to-real with one camera
  - the abstract says code is available; the hand and simulator are not named in the abstract
  
  Source: [arXiv](https://arxiv.org/abs/2609.10137)
- **Play2Perfect** (Lum, Kedia, Liu, Bohg; arXiv 2606.26428; Jun–Oct 2026):
  - about 60% success on 0.5 mm-clearance insertions
  - over 50% on long-horizon multi-part assembly and screwing
  - 33x more sample-efficient than RL from scratch
  - zero-shot sim-to-real
  - hand, simulator and release not stated in the abstract
  
  Source: [arXiv](https://arxiv.org/abs/2606.26428)
- **VT-Refine** (Huang et al., arXiv 2510.14930, CoRL 2025):
  - visuo-tactile diffusion policy pretrained on about 30 real demos, then refined with RL in a simulated twin with piezoresistive tactile sensors
  - 5 bimanual assembly tasks
  
  Sources: [arXiv](https://arxiv.org/abs/2510.14930v1); [PMLR](https://proceedings.mlr.press/v305/huang25b.html)
- Other 2026 insertion papers, not verified in detail:
  - Beyond Binary (2605.28812): tactile Center-of-Pressure representation for blind peg-in-hole — [arXiv](https://arxiv.org/abs/2605.28812)
  - Blind Precise Assembly (2610.23849) — [arXiv](https://arxiv.org/pdf/2610.23849)
  - From Reach to Insert (2605.04649) — [arXiv](https://arxiv.org/pdf/2605.04649)
- **Dexterous benchmarks:**
  - HandsOn (2610.26765): 66 tasks, about 200 assets, 6 hands, 18k human demos; no assembly mentioned — [arXiv](https://arxiv.org/abs/2610.26765)
  - BiDex-100 (2610.25459): 106 bimanual tasks, 8,080 teleop demos, 7 VLA baselines; no assembly mentioned — [arXiv](https://arxiv.org/abs/2610.25459)
  - Bench2Dex (2609.15726): Isaac Lab 2.3.2 / Isaac Sim 5.1, 26 tasks, 12 dexterous hands, simulated tactile sensing, 1.3K demos, MIT license — [GitHub](https://github.com/Bench2Dex/Bench2Dex)
  - Bi-DexHands (2022; context) has a two-hand Stack Block task: two blocks stacked into a tower — [arXiv 2206.08686](https://arxiv.org/pdf/2206.08686)
  - DexJoCo (2605.16257) covers tool use, bimanual coordination, long-horizon and "reasoning" tasks; whether it has stacking or assembly is unverified — [arXiv](https://arxiv.org/html/2605.16257v1)
- A November 2026 survey counts at least 9 new dexterous benchmarks between May and October 2026 — [arXiv 2611.06724](https://arxiv.org/pdf/2611.06724)
- Genie Sim 3.0 (2601.02078): 5,140 assets and 200 humanoid tasks; not assembly-focused — [arXiv](https://arxiv.org/pdf/2601.02078)

### Inferences
- No public, large, dexterous-hand multi-piece assembly benchmark with demonstrations exists as of late 2026. Combining Fabrica/ASAP/AutoMate/MatchMaker assets or block-building tasks with an Isaac Lab or MuJoCo dexterous hand would fill an open niche.

### Gaps
- The hand, simulator and code status for Two-Parts-in-One-Hand and Play2Perfect (project pages blocked).
- Whether HandsOn, BiDex-100, Bench2Dex or DexJoCo contain any assembly or stacking tasks.
- The release URL of the MIT scalable-assembly dataset.

## Q4. Which frameworks already contain dexterous hands, making porting easy?

### Takeaway
Easiest first:
1. Isaac Lab: SDF assembly assets plus Kuka-Allegro Dexsuite, and Bench2Dex shows 12 hands with tactile sensing running on it.
2. ManiSkill3 (SAPIEN): dexterous agents are present (UNVERIFIED) next to its gripper insertion tasks.
3. MuJoCo stacks: BuilderBench, robosuite/MimicGen, DexJoCo, and MuJoCo Menagerie hands.

FurnitureSim sits on deprecated IsaacGym.

### Cited Findings
- Isaac Lab has Kuka-Allegro Dexsuite next to Factory/FORGE/AutoMate — [v2.3.0 env list (snippet)](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/environments)
- Bench2Dex runs 12 dexterous hands with simulated tactile sensing on Isaac Lab v2.3.2 — [GitHub](https://github.com/Bench2Dex/Bench2Dex)
- BuilderBench uses MuJoCo with a MuJoCo Menagerie robot model, under an MIT license — [GitHub](https://github.com/rajghugare19/builderbench)
- FurnitureSim is built on IsaacGym + Factory — [arXiv 2305.12821](https://arxiv.org/abs/2305.12821)

### Inferences
- Isaac Lab is the right host for tight-tolerance parts because of SDF contacts. MuJoCo is fine for block and stability tasks with boxes and cylinders, and Menagerie includes Allegro, LEAP and Shadow hands (UNVERIFIED that these load cleanly into BuilderBench).
- The main porting costs:
  - Reward and phase redesign: grasp, transport, place, release.
  - Hand-collision tuning against SDF parts.
  - Generating demonstrations, for example from RL experts with Mimic-style augmentation, or retargeted teleop.

### Gaps
- No verified dexterous port of Factory, AutoMate, FurnitureSim, Fabrica or BuilderBench was found.

## Best fits: multi-piece, physics-reasoning, portable to dex hands

### Takeaway
For "pick up several separate rigid pieces, put them together, and reason about physics", the best candidates are:

| Candidate | Why it fits |
|---|---|
| (a) Fabrica assemblies | 5–9 parts, precedence and fixturing, contact-rich |
| (b) FurnitureSim | multi-part furniture, screwing, long horizon, real-demo parity |
| (c) Block and structure building: BuilderBench, Blox-Net, StackGen, StableLego/WorkBenchMark, bridge-building | gravity, stability, support and ordering reasoning; trivial to port to dexterous hands because the parts are boxes |
| (d) ASAP-derived multi-part CAD assemblies | ordering and feasibility at scale |

For an IL dataset, plan to generate demonstrations yourself: none of these ship dexterous demos.

### Cited Findings (per candidate: pieces / sequential steps / physical reasoning)
- **Fabrica** (CoRL 2025) — [arXiv 2506.05168](https://arxiv.org/abs/2506.05168v1)
  - Pieces: 5–9 parts per assembly; 7 assemblies spanning furniture, toys and industrial equipment.
  - Steps: one insertion or mating step per part, so roughly 4–8 contact-rich steps plus regrasps. The exact count is inferred.
  - Physics: precedence (order), grasp feasibility, automated fixture generation to support partial assemblies, and contact-rich insertion. Real success is 80% of steps.
  - Dexterous port: designed for dual arms. Swapping in two dexterous hands is plausible, but the simulator and license are unverified.
- **FurnitureBench / FurnitureSim** — [arXiv 2305.12821](https://arxiv.org/abs/2305.12821)
  - Pieces and steps: UNVERIFIED, roughly 2–6 parts. Steps include pick, insert and screw (rotational) per part, plus regrasp.
  - Physics: alignment and tolerance, screwing torque and threading, ordering. 5000+ real demos.
  - Dexterous port: medium to hard because IsaacGym is legacy. Screwing is a natural dexterous skill (finger twirling).
- **ASAP / Fusion360-derived assemblies** — [arXiv 2309.16909](https://arxiv.org/pdf/2309.16909)
  - Pieces: 2,146 assemblies of 3 to 50+ parts.
  - Steps: N−1 disassembly/assembly moves.
  - Physics: sequence feasibility under gravity (parts must stay stable) and collision-free paths.
  - Dexterous port: it is a planning benchmark, so a low-level controller would have to be added. Good source of a curriculum. The MIT thesis scales this to "thousands of simulated assemblies" — [MIT DSpace](https://dspace.mit.edu/entities/publication/7d47dbf3-26e2-476b-9487-cfe41190f060)
- **BuilderBench** (arXiv 2510.06288; Oct 2025, v4 Jul 2026) — [arXiv](https://arxiv.org/abs/2510.06288); [GitHub](https://github.com/rajghugare19/builderbench)
  - Pieces: 51 target structures; level IDs such as "cube-9-task-3" suggest up to about 9 cubes. This is inferred, not confirmed.
  - Steps: one pick-and-place per block, ordered.
  - Physics: tasks are curated to test "physics, mathematics and long-horizon planning"; stability is judged in MuJoCo.
  - Baselines: LLM agents and tabula-rasa RL "cannot solve any of the non-trivial tasks".
  - Release: MuJoCo, MIT license, no demos shipped.
  - Dexterous port: easy. Swap in a Menagerie hand; cubes are simple contacts.
- **Blox-Net** (arXiv 2409.17126; ICRA 2025) — [arXiv](https://arxiv.org/abs/2409.17126)
  - A GPT-4o design step followed by a physics-simulation stability check and a 6-axis robot build.
  - Pieces: cuboid and cylinder blocks only.
  - Results: 99.2% block-placement accuracy; 63.5% top-1 recognizability.
  - Physics: stability under gravity and perturbation, plus constructibility order.
  - Follow-ups: IDfRA (2509.16998) adds a judge-and-replan loop — [arXiv](https://arxiv.org/pdf/2509.16998). Differentiable part repair (2610.09777) — [arXiv](https://arxiv.org/pdf/2610.09777)
- **StackGen** (arXiv 2409.18098, Sep 2024)
  - A diffusion model outputs block poses for a stable structure matching a target silhouette and a given list of block shapes.
  - Validated in simulation and on a real robot arm; code at ripl.github.io/StackGen.
  - Physics: stability and choosing which block goes where.
  
  Source: [arXiv](https://arxiv.org/abs/2409.18098). Follow-up "Stack It Up!" (2508.02093) works from a 2D sketch to a stable 3D structure — [arXiv](https://arxiv.org/html/2508.02093v1)
- **Learning to Build** (Wang et al., arXiv 2602.23934, RA-L 2026) — [arXiv](https://arxiv.org/abs/2602.23934)
  - Goal-conditioned RL (deep Q-learning with successor features) builds stable structures without predefined plans.
  - 15 2D discrete block-construction tasks; real robot reaches 80% of tasks.
  - No code was linked.
- **Bridge design and construction without a blueprint** (arXiv 2108.02439, 2021; context)
  - Bridges of up to 7 blocks; stability is checked by simulating to rest.
  - Physics: cantilever and support balance.
  
  Source: [arXiv](https://arxiv.org/html/2108.02439)
- **StableLego / WorkBenchMark / JARVIS** (LEGO)
  - Pieces: up to many bricks. StableLego has 50k+ structures with stability labels. WorkBenchMark has 400 Duplo tasks in 4 tiers. JARVIS has 50 manual-driven builds in Isaac Sim.
  - Physics: brick interlock and press-fit, stability of overhangs, build order.
  - Grippers in all three.
  
  Sources: [StableLego](https://arxiv.org/html/2402.10711v2); [WorkBenchMark](https://arxiv.org/pdf/2606.19358); [JARVIS](https://arxiv.org/pdf/2610.27618)
- **MimicGen ThreePieceAssembly** (UNVERIFIED): 3 pieces, 2 ordered placements, fit tolerance; Panda gripper in robosuite.
- **Bi-DexHands Stack Block** (2022; context): already dexterous, but only 2 blocks — [arXiv 2206.08686](https://arxiv.org/pdf/2206.08686)
- **Play2Perfect** (2026): multi-part assembly and screwing on multi-fingered hands, over 50% success. This is the closest published dexterous multi-piece result, but its tasks and release status are unverified — [arXiv 2606.26428](https://arxiv.org/abs/2606.26428)
- Older block and physics benchmarks (context): CausalWorld — [arXiv 2010.04296](https://arxiv.org/pdf/2010.04296); Blocks Assemble! — [arXiv 2203.13733](https://arxiv.org/pdf/2203.13733); ShapeStacks, a 20k-scenario stability perception benchmark — [arXiv 1804.08018](https://arxiv.org/pdf/1804.08018)

### Inferences
Suggested shortlist for a dexterous multi-piece, physics-reasoning sim task:

1. **Block and structure building with a dexterous hand.** Use BuilderBench in MuJoCo, or StackGen/Blox-Net-style target structures. This is the cheapest port: rigid cubes and cylinders, explicit gravity and stability reasoning, ordering, and a variable piece count from 3 to about 10. The difficulty knob is overhangs and cantilevers (bridge/arch).
2. **Fabrica or ASAP multi-part CAD assemblies in Isaac Lab with SDF contacts.** These are true mechanical assemblies with tolerance, precedence and support/fixturing. They are harder, and a two-hand setup is recommended.
3. **FurnitureSim** square_table or one_leg (UNVERIFIED names). Screwing plus multi-part work suits dexterous hands, but expect porting effort because IsaacGym is legacy.
4. **LEGO/Duplo** (WorkBenchMark/JARVIS). Interlock press-fit plus stability, but stud-contact simulation is finicky. UNVERIFIED that these simulators model press-fit physically rather than snapping by heuristic.

Deprioritized for this scope: AutoMate, Factory peg/nut, ManiSkill3 PegInsertionSide/PlugCharger, and 2BY2, which are all single-step and two-piece. They remain useful as sub-skill pretraining.

### Gaps
- Exact block counts per BuilderBench task and its default robot or end effector (README does not say).
- Whether Blox-Net or StackGen ship a reusable simulation environment, as opposed to only a generator.
- The Fabrica per-assembly breakdown and simulator.
- No 2025–2026 Jenga simulation benchmark was found in this session.
- Kitting and puzzle suites beyond ManiSkill AssemblingKits were not researched; JigsawPuzzle and Breaking-Bad-style fracture reassembly were not covered.
