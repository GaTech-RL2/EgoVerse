# How simulated robot data is used and evaluated (2025–2026): sim+real co-training, sim benchmarks that ship training data, and links between egocentric human data and simulation

Method note: all findings below come from arXiv abstracts pulled through the export.arxiv.org API, plus arXiv HTML full text for 2503.24361 (NVIDIA co-training recipe), 2512.16881 (PolaRiS) and 2503.14734 (GR00T N1). Numbers are as the authors report them. Most 2026 items are arXiv preprints that have not been peer reviewed. Today is 2026-12-19.

## Q1. What does the evidence say quantitatively about co-training policies and VLAs on simulated plus real data?

### Takeaway
Many studies in 2025–2026 agree that adding a lot of simulation data to a small real dataset reliably helps. Reported real-world gains run from about +20 to +38 points on average, and up to 3–4x relative in the few-demo regime. The benefit is largest when the sim tasks, scenes and success criteria mirror the real ones. The sim:real sampling ratio has to be tuned. Research since late 2025 has moved past naive mixing to latent alignment (OT, point representations), curation and active generation of the sim data, RL in sim anchored by real data, and splitting a task by phase (approach in sim, contact in real).

### Cited Findings
**Foundational recipe (NVIDIA / UT Austin, Mar 2025)**
- "Sim-and-Real Co-Training: A Simple Recipe for Vision-Based Robotic Manipulation" (arXiv 2503.24361) tests a robot arm and a humanoid on varied tasks. Simulation data raises real-world task performance by **an average of 38%**, "even with notable differences between the simulation and real-world data." — [arXiv 2503.24361](https://arxiv.org/abs/2503.24361)
- Formulation: loss = α·L(sim) + (1−α)·L(real). In practice α is the probability that a minibatch sample is drawn from sim. The authors call α "crucial" and say tuning it matters. The α ablation uses CupPnP with 20 real and 1,000 sim "task-aware digital cousin" demos. A separate study holds sim at 4,000 digital-cousin demos and varies real demos from 40 to 400 on MultiTaskPnP; co-training "remains beneficial with larger real datasets." — [arXiv 2503.24361 (HTML)](https://arxiv.org/html/2503.24361)
- The paper's recommendations, quoted from its §V-E:
  - The largest gains come from task-aware digital cousins whose task and scene composition mirrors the real setting. Large multi-task "prior" sim data with different tasks and scenes "still provides meaningful benefits."
  - Diverse objects and placements in sim help the real policy generalize to unseen scenarios.
  - The sim task must share the real task's definition and success criteria. Similar camera viewpoints help, but perfect alignment is not required.
  - Use "orders of magnitude more" sim data than real data, and tune the co-training ratio.
  
  — [arXiv 2503.24361 (HTML)](https://arxiv.org/html/2503.24361)
- Failure modes and limitations the authors acknowledge: most tasks are pick-and-place, and high-precision insertion and long-horizon tasks were not tested. Deformables and liquids remain hard to simulate. They suggest video-generation and world-model data as a future bridge. — [arXiv 2503.24361 (HTML)](https://arxiv.org/html/2503.24361)

**GR00T N1 data pyramid (NVIDIA, Mar 2025)**
- The training corpus is organized as a "data pyramid":
  - Base: web data and human egocentric video.
  - Middle: synthetic data from physics simulation and/or neural (video-generation) models.
  - Top: real robot teleoperation.
  
  The model is co-trained across all three layers in both pre- and post-training. — [arXiv 2503.14734 (HTML)](https://arxiv.org/html/2503.14734)
- Simulation scale: 780,000 sim trajectories (≈6,500 hours, or "nine continuous months" of human demos) were generated with DexMimicGen in 11 hours. — [arXiv 2503.14734 (HTML)](https://arxiv.org/html/2503.14734)
- Neural trajectories from video generation models expanded in-house teleop from 88 hours to 827 hours (~10x).
- Action-less human egocentric video and neural videos get two kinds of action labels: latent actions from a VQ-VAE, and pseudo-actions from an inverse dynamics model. Human video is treated as "additional robot embodiments." — [arXiv 2503.14734 (HTML)](https://arxiv.org/html/2503.14734)

**Synthetic-only pretraining at scale (InternData-A1, Shanghai AI Lab, Nov 2025)**
- InternData-A1 contains more than 630k trajectories and 7,433 hours across 4 embodiments, 18 skills, 70 tasks and 227 scenes. It covers rigid, articulated, deformable and fluid manipulation.
- A π0-architecture model pretrained *only* on this synthetic data "matches the official π0" across 49 sim tasks, 5 real tasks and 4 long-horizon dexterous tasks. The authors call this "the first evidence that synthetic data alone can match the performance of the strongest π-dataset" and report zero-shot sim-to-real on several tasks. — [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)

**RoboTwin 2.0 co-training (Jun 2025)**
- A VLA trained on RoboTwin synthetic data plus only 10 real demos gets a **367% relative improvement** over the 10-demo baseline. Synthetic-only (zero-shot) training gets a 228% gain.
- Domain randomization covers five axes: clutter, lighting, background, tabletop height and language.
- The release has 50 dual-arm tasks, 5 embodiments and the RoboTwin-OD object library (731 instances across 147 categories). — [arXiv 2506.18088](https://arxiv.org/abs/2506.18088)

**Genie Sim 3.0 (AgiBot, Jan 2026)**
- Releases more than 10,000 hours of synthetic data across 200+ tasks.
- Claims "robust zero-shot sim-to-real transfer" and says synthetic data "can serve as an effective substitute for real-world data under controlled conditions." No numeric gain appears in the abstract. — [arXiv 2601.02078](https://arxiv.org/abs/2601.02078)

**Methods that close the visual and dynamics gap during co-training**
- OT-based domain adaptation (Sep 2025): aligns the *joint* distribution of observations and actions across sim and real, and uses Unbalanced OT for the sim≫real imbalance. Reports up to +30% real success, plus generalization to scenarios seen only in sim. — [arXiv 2509.18631](https://arxiv.org/abs/2509.18631)
- Point Bridge (Jan 2026): VLM-extracted, domain-agnostic point representations. Reports up to 44% gains in zero-shot sim-to-real and up to 66% with limited real co-training, "substantially outperforming prior vision-based sim-and-real co-training methods." — [arXiv 2601.16212](https://arxiv.org/abs/2601.16212)
- Mechanistic analysis (Apr 2026): identifies two effects in sim-and-real co-training.
  - "Structured representation alignment," a balance between cross-domain alignment and domain discernibility, is the primary effect.
  - An "importance reweighting effect" is secondary.
  
  The authors propose a simple improved method based on this. — [arXiv 2604.13645](https://arxiv.org/abs/2604.13645)
- RL-Co (Feb 2026): SFT on a real+sim mixture, then RL in sim with an auxiliary supervised loss on real data to prevent forgetting. Gains over real-only and SFT co-training are **+24% real success on OpenVLA and +20% on π0.5** across 4 real tabletop tasks. It also improves generalization and data efficiency. — [arXiv 2602.12628](https://arxiv.org/abs/2602.12628)
- SARI (Oct 2026): phase-split co-training in which free-space approaches come from a photorealistic digital twin and contact comes from a few real demos. It cuts real collection time by 34.3%. It reaches 27.5% success at unseen placements, where all full-task sim-real co-training baselines score 0%. This points to a failure mode of naive co-training on contact-rich tasks. — [arXiv 2610.02804](https://arxiv.org/abs/2610.02804)
- Sim data curation and generation:
  - TUCO (Oct 2026) uses influence functions to select sim demos and reports state of the art in single-simulator, sim-to-sim and sim-to-real settings on RoboMimic and OmniReset. — [arXiv 2610.05407](https://arxiv.org/abs/2610.05407)
  - MetaGenSim (Oct 2026) meta-learns the simulator's data-generation distribution. It reports a **150% relative improvement** in real full-task success over uniform generation and matches expert manual alignment. — [arXiv 2610.19479](https://arxiv.org/abs/2610.19479)
- Humanoid loco-manipulation, Zero-HLM (Oct 2026): real-to-sim from smartphone captures plus 4,800 validated sim demos. GR00T N1.7 trained only on sim reaches 66.7% mean success versus 46.7% with real-data training. On generalized configurations, success goes from 23% to 69%. — [arXiv 2610.35075](https://arxiv.org/abs/2610.35075)
- OpenViTac (Oct 2026): paired sim and real visuo-tactile benchmark that is also used to study sim-real co-training for tactile VLAs. The abstract gives no numbers. — [arXiv 2610.10384](https://arxiv.org/abs/2610.10384)

### Inferences
- The field's working recipe as of late 2026:
  - Use a large sim corpus that is task-aware or digital-cousin, plus a small real set.
  - Treat the sampling ratio α as a hyperparameter.
  - Add representation alignment (OT or point-based) or 3D inputs where visual sim-to-real gaps are large.
- Naive mixing appears to fail or plateau mainly on contact-rich tasks (SARI's 0% baselines) and on deformables and liquids (the NVIDIA recipe's stated limitation).
- The research frontier has shifted from "does sim help?" to "which sim data helps?" (TUCO, MetaGenSim) and "how should sim be used beyond behavior cloning?" (RL-Co).

### Gaps
- I did not extract the exact optimal α values or the per-task curves from Fig. 5 of 2503.24361 (they are only in the figure).
- π0.5 and other Physical Intelligence reports: I did not verify in this session whether they use any simulation data. The π0.5 co-training I remember from training is on multi-environment robot data plus web data, not sim. Treat this as unverified.
- I did not fetch GR00T N1.5/N1.6/N1.7 technical reports, so their sim/real mixing ratios are not covered here. Zero-HLM confirms that a "GR00T N1.7" exists.
- I did not fetch the RoboTwin team's or InternData's own ablations on mixing ratios beyond the abstracts.

## Q2. Which sim evaluation benchmarks from 2025–2026 ship training demos, and do sim scores track real scores?

### Takeaway
Standard simulated suites in 2025–2026 VLA papers include:
- LIBERO and its robustness successors LIBERO-Plus and LIBERO-PRO
- RoboTwin 2.0
- RoboCasa365
- BEHAVIOR-1K (BEHAVIOR Challenge 2025 and 2026)
- GenManip-Bench
- Genie Sim
- SimplerEnv-style real-to-sim evaluation, now led by Gaussian-splat reconstructions such as PolaRiS

Most of these ship large training demo sets. Correlation between sim and real scores is reported to be strong only for real-to-sim reconstructions:
- PolaRiS: Pearson r≈0.9 to real, 0.98 to RoboArena
- Genie Sim Benchmark: r=0.9686 on 22 pairs
- ReVeal: higher reconstruction fidelity goes with better real-sim agreement

Generic sim benchmarks are described as poorly correlated, and LIBERO-style scores mostly reflect memorization.

### Cited Findings
**Benchmarks that ship training data**
- **RoboCasa365** (Mar 2026): 365 household mobile-manipulation tasks across 2,500 kitchens. Ships **600+ hours of human demos and 1,600+ hours of synthetic demos**. Designed for multi-task, foundation-model and lifelong-learning evaluation. — [arXiv 2603.04356](https://arxiv.org/abs/2603.04356)
- **RoboTwin 2.0** (Jun 2025): 50 dual-arm tasks and 5 embodiments with unified evaluation protocols. Releases the data generator, benchmark, dataset and code. — [arXiv 2506.18088](https://arxiv.org/abs/2506.18088); [GitHub](https://github.com/robotwin-Platform/robotwin/)
- **BEHAVIOR Challenge 2025** (BEHAVIOR-1K / OmniGibson): 50 long-horizon household tasks in photorealistic sim that need bimanual manipulation and navigation.
  - 1st place, built on π0.5: **26% q-score** on the public and private leaderboards. — [arXiv 2512.06951](https://arxiv.org/abs/2512.06951)
  - 2nd place, "Openpi Comet," built on π0.5: validation Q-score of 0.345. It reports scaling benefits in both pre- and post-training. — [arXiv 2512.10071](https://arxiv.org/abs/2512.10071)
- **BEHAVIOR Challenge 2026**: expanded to **100 household tasks**.
  - The 2nd-place solution, a Cosmos 3 world-action model, reaches a mean Q-score of 0.615 and full-task success of 41.2% on the private test set (20 instances per task). — [arXiv 2611.13818](https://arxiv.org/abs/2611.13818)
  - A paired study of a fine-tuned π0.5 on all 100 tasks reaches Q=0.39 on the public test. It finds that previously proposed inference and data-collection tricks "do not transfer uniformly." — [arXiv 2610.37917](https://arxiv.org/abs/2610.37917)
- **GenManip / GenManip-Bench** (Jun 2025): LLM-driven tabletop sim with 10K annotated assets and 200 human-refined scenarios. Data scaling helps end-to-end policies, but modular foundation-model systems generalize better. — [arXiv 2506.10966](https://arxiv.org/abs/2506.10966)
- **Genie Sim 3.0** (AgiBot, Jan 2026): an LLM generator builds scenes from natural language. Its benchmark uses an LLM to mass-generate evaluation scenarios and a VLM for automated assessment. Ships 10,000+ hours of synthetic data across 200+ tasks. — [arXiv 2601.02078](https://arxiv.org/abs/2601.02078); [GitHub](https://github.com/AgibotTech/genie_sim)
- **VLABench** (Dec 2024, context only): language-conditioned, long-horizon reasoning benchmark that is still used in late-2026 papers. — [arXiv 2412.18194](https://arxiv.org/abs/2412.18194); [arXiv 2612.20742](https://arxiv.org/abs/2612.20742)
- **EgoVLA's Ego Humanoid Manipulation Benchmark** (Jul 2025): simulated bimanual humanoid tasks that come with demos. See Q3. — [arXiv 2507.12440](https://arxiv.org/abs/2507.12440)

**Robustness successors to LIBERO (evaluation only; they reuse LIBERO training data)**
- **LIBERO-Plus** (Oct 2025): perturbs 7 dimensions (layout, camera, robot initial state, language, lighting, background, sensor noise). Performance drops "from 95% to below 30%" under modest camera or initial-state shifts, and models "tend to ignore language instructions completely." — [arXiv 2510.13626](https://arxiv.org/abs/2510.13626)
- **LIBERO-PRO** (Oct 2025): perturbs objects, initial states, instructions and environments. Models scoring >90% on standard LIBERO "collapse to 0.0%" in the generalized setting, which the authors attribute to rote memorization. — [arXiv 2510.03827](https://arxiv.org/abs/2510.03827)
  - A Dec 2026 preprint (K9D-v2) reports VLAs at 40–73% overall on the full LIBERO-PRO protocol, while its demo-free modular grounding system reaches 93.80%. This is unreviewed and a single preprint. — [arXiv 2612.08663](https://arxiv.org/abs/2612.08663)

**Does sim success correlate with real success?**
- **PolaRiS** (Dec 2025): turns short video scans into Gaussian-splat sim environments on the DROID platform.
  - Correlation with real generalist-policy performance averages **Pearson r=0.9**, and with RoboArena scores **r=0.98**.
  - The authors state that existing sim benchmarks show "poor correlation" with real performance.
  - A brief **co-finetuning on a small sim dataset** (about 1k steps; even a few hundred helps) is needed to align visuals. That sim data is "used only to align visual representations instead of teaching new tasks."
  - Metrics are Pearson r and MMRV (mean maximum rank violation), following SIMPLER.
  
  — [arXiv 2512.16881](https://arxiv.org/abs/2512.16881); [HTML](https://arxiv.org/html/2512.16881)
- **RoboArena** (Jun 2025): crowd-sourced, double-blind pairwise *real-world* evaluation across 7 institutions on DROID. More than 600 pairwise episodes over 7 policies. It ranks policies more accurately than centralized evaluation. It is a real-world anchor, not a sim benchmark. — [arXiv 2506.18123](https://arxiv.org/abs/2506.18123)
- **Genie Sim Benchmark: Real-to-Sim Fidelity** (Nov 2026): 22 robot-task pairs with π0.5 fine-tuned on real data. Score correlation **0.9686**, MAE 0.0405, RMSE 0.0520, with sim−real differences from −0.110 to +0.080. — [arXiv 2611.15020](https://arxiv.org/abs/2611.15020)
- **ReVeal** (Sep 2026): matched evaluations of GR00T, SmolVLA and π0.5 on 8 humanoid tasks. Higher reconstruction fidelity is associated with stronger real-sim agreement. — [arXiv 2609.23910](https://arxiv.org/abs/2609.23910)
- **Real-to-sim with Gaussian Splatting for soft bodies** (Nov 2025): on plush packing, rope routing and T-block pushing, sim rollouts "correlate strongly" with real performance. The abstract gives no coefficient. — [arXiv 2511.04665](https://arxiv.org/abs/2511.04665)

### Inferences
- There is a split between training-data benchmarks (RoboCasa365, RoboTwin 2.0, BEHAVIOR-1K, Genie Sim, InternData) and evaluation-validity work (PolaRiS, ReVeal, Genie Sim fidelity, LIBERO-PRO/Plus).
- High sim scores on fixed suites such as LIBERO are now widely viewed as weak evidence of real competence.
- Credible sim-to-real correlation claims as of late 2026 rely on scene-specific neural reconstructions, often plus brief sim co-finetuning. This fits with the co-training findings in Q1.
- The BEHAVIOR Challenge is the main long-horizon household testbed. The best scores rose from 26% q-score (2025, 50 tasks) to about 0.6 Q-score (2026, 100 tasks), but the metric definitions may differ between years.

### Gaps
- **SimplerEnv** (2024) and any 2025–2026 successor ("SimplerEnv-OR", etc.): not fetched in this session. Only PolaRiS's statement that it follows SIMPLER's metrics is verified.
- I did not verify the **BEHAVIOR Challenge 2025** demo dataset size (reportedly ~10k teleop demos, unverified) or the 2026 data release.
- **AgiBot World Challenge** and the Genie Sim leaderboard: no standalone source fetched.
- Whether RoboCasa365 or RoboTwin 2.0 report sim-real rank correlation: not found in the abstracts.

## Q3. Which works connect egocentric human data and simulation?

### Takeaway
A wave of 2025–2026 work uses simulation as the bridge from human egocentric or hand video to robots. Four roles show up:
1. **Sim as evaluation and fine-tuning bed** for human-pretrained VLAs (EgoVLA's Isaac-based benchmark).
2. **Sim as a renderer** that replaces hands with robot arms in human frames (H2R, Phantom, EgoTrack).
3. **Sim as a physics filter** that turns reconstructed hand-object interaction into physically valid robot demos via retargeting and RL (EgoMatrix, VideoManip, Dex-X, ReEnact, DexFaith/C2Dex).
4. **Sim as a source of missing modalities**, such as tactile from simulated contact (Dex-X).

In parallel, the latent-alignment approach used for human→robot (EgoBridge) is the same OT technique used for sim→real.

### Cited Findings
- **EgoVLA** (Jul 2025): VLA trained on egocentric human video that predicts wrist and hand actions. Actions are converted to robot actions via inverse kinematics and retargeting, then fine-tuned on a few robot demos. Proposes the **Ego Humanoid Manipulation Benchmark**, a simulated set of bimanual tasks *with demonstrations*, used for fine-tuning and evaluation. Ablations show human data matters. — [arXiv 2507.12440](https://arxiv.org/abs/2507.12440)
- **EgoBridge** (Sep 2025, from the EgoMimic group): human–robot co-training with Optimal-Transport alignment of joint latent and action distributions. **+44% absolute** success over human-augmented cross-embodiment baselines on 3 real tasks. It generalizes to objects, scenes and tasks seen only in human data. Same OT idea as the sim–real paper 2509.18631. — [arXiv 2509.19626](https://arxiv.org/abs/2509.19626)
- **H2R** (May 2025): estimates hand pose in egocentric video (Ego4D, SSv2), retargets it to *simulated* robot arms, inpaints out the human limbs and composites rendered robots into the frames.
  - Sim gains: +1.3–10.2% on Robomimic, RLBench, PushT and CortexBench.
  - Real gains: +3.3–23.3% on UR5 and dual-arm Franka/UR5.
  
  — [arXiv 2505.11920](https://arxiv.org/abs/2505.11920)
- **Phantom: Training Robots Without Robots Using Only Human Videos** (Mar 2025): a human-to-robot rendering approach of this type. I verified only the title and ID; details were not fetched. — [arXiv 2503.00779](https://arxiv.org/abs/2503.00779)
- **GR00T N1** puts human egocentric video at the base of its pyramid and labels it with latent actions. This is a learned bridge, not a sim bridge. — [arXiv 2503.14734](https://arxiv.org/abs/2503.14734)
- **EgoMatrix** (Oct 2026): monocular egocentric video → hand-object interaction reconstruction → retargeting and **RL to reproduce the task in simulation** → paired robot-hand renderings in varied backgrounds, replayable on real robots.
  - 54.84% end-to-end sim success versus 14.52% for the best baseline, on TACO, OakInk2 and self-collected data.
  - The abstract compares against a baseline called "GPT-6 Astra," a name I could not verify. Treat that comparison with caution.
  
  — [arXiv 2610.18822](https://arxiv.org/abs/2610.18822)
- **VideoManip** (Feb 2026): RGB human video → 3D hand and object reconstruction → retargeting to robot hands, with contact optimization and demo synthesis. 70.25% sim grasp success over 20 objects (Inspire hand) and 62.86% real success over 7 tasks (LEAP hand), +15.87% over retargeting baselines. — [arXiv 2602.09013](https://arxiv.org/abs/2602.09013)
- **Dex-X** (Sep 2026): reconstructs human hand-object interaction in sim, which acts as a "tactile completion engine." Trains visual-tactile teacher policies and distills them into point-cloud plus tactile students. 65.9% teacher sim success across 6 categories, and zero-shot real results of 93% on cube picking and 53% on table cleaning. — [arXiv 2609.07747](https://arxiv.org/abs/2609.07747)
- **ReEnact** (Dec 2026): instead of 4D reconstruction, a coding agent writes a task specification from first- or third-person video. A physics-aligned compiler synthesizes verified whole-body dexterous humanoid motion in sim, then renders multi-view data with depth-conditioned sim-to-real appearance transfer. Supports humanoid VLA post-training without teleop. Motivated by reconstruction being ill-posed in egocentric views. — [arXiv 2612.01632](https://arxiv.org/abs/2612.01632)
- **EgoTrack** (Dec 2026):
  - Replaces demonstrator arms with retargeted robot arms in public egocentric videos, producing **308K rendered episodes** that pretrain a 6B world-action model.
  - Corrects retargeted motion with iterative learning control in sim, then re-renders head-camera images from the simulated rollouts.
  - Unitree G1: 63.2% mean process success versus 32.9% for teleop alone at the same teleop budget.
  
  — [arXiv 2612.25410](https://arxiv.org/abs/2612.25410)
- **Workhorse** (Oct 2026): humanoid whole-body loco-manipulation learned from robot-free human demos without retargeting. Evaluated in a *simulated copy of the demonstration room*: 77% box transport, 64% under 40 N·s pushes, 83% on a second simulated humanoid. — [arXiv 2610.09117](https://arxiv.org/abs/2610.09117)
- Other 2026 monocular-video→sim retargeting works, titles and abstracts only:
  - C2Dex (contact-consistent reconstruction and retargeting) — [arXiv 2608.07045](https://arxiv.org/abs/2608.07045)
  - DexFaith (metric-anchored replay verification) — [arXiv 2612.01407](https://arxiv.org/abs/2612.01407)
  - DexForge (physics-informed dexterous retargeting) — [arXiv 2610.06331](https://arxiv.org/abs/2610.06331)
  - WholeDex (hand pose as interface; 76.8–97.7% lower penetration than GRAIL in G1 sim) — [arXiv 2612.13359](https://arxiv.org/abs/2612.13359)
  - RoboLINE (interaction-aware navigation from egocentric video) — [arXiv 2612.06297](https://arxiv.org/abs/2612.06297)

### Inferences
- For an egocentric-data project like EgoVerse/EgoMimic, the most relevant patterns are:
  - (a) An EgoVLA-style simulated benchmark with demos, for cheap evaluation of human-pretrained policies.
  - (b) H2R- or EgoTrack-style robot-overlay rendering, to shrink the visual gap during pretraining.
  - (c) EgoMatrix- or ReEnact-style "physics filtering" in sim, to turn noisy hand-object reconstructions into executable robot demos.
  - (d) EgoBridge-style OT alignment, which applies to human→robot and sim→real alike and could unify the three-domain (human, sim, real) co-training.
- Egocentric views make full-body and 4D reconstruction ill-posed (as ReEnact argues). The 2026 trend is toward task-level re-enactment and sim verification rather than pixel-faithful reconstruction.

### Gaps
- I found no standardized, widely adopted "egocentric-human-to-sim" benchmark beyond EgoVLA's. I did not confirm whether EgoVLA's benchmark runs on Isaac Sim/Lab (the prompt says Isaac); the abstract does not name the simulator.
- Masquerade (human video editing for robot pretraining): my arXiv title search returned no hit, so it is unverified here.
- DexMachina and other HOI-to-sim dataset releases (ARCTIC/OakInk2-based sim datasets): not searched, owing to the tool-call budget.
- No source found that quantifies how much sim-rendered robot overlays (H2R, EgoTrack) help compared with raw human video at matched data scale, beyond each paper's own ablations.
