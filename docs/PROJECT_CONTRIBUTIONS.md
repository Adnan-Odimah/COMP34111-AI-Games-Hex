# Hex agent project: technical record and contribution log

Prepared 16 December 2026 for use in the team report. It records what was built, how it works, what was tried,
what the measured results are (including the experiments that failed), and **who did what**.

---

## 0. Authorship and academic-integrity note (read first)

- **The code described in this document was written by Claude (Anthropic's AI coding assistant, via the Claude Code
  command-line tool), in interactive sessions directed by the repository owner.** That covers `rl/`,
  `agents/GraphAra/`, `aws/`, and the evaluation scripts listed in section 9. The repository owner did not type this code.
- The COMP34111 materials in this repository state that the assessment is **AI-prohibited** and that submissions
  must be written by humans (`docs/GAME.md`, `docs/SUBMISSION-CHECKLIST.md`). During the project the owner stated that
  the work was "a test of the assistant's abilities rather than something for my submission". If any of this material, the
  code, or the trained network is used in a graded submission or report, **the team must check the brief and disclose
  the AI assistance as the rules require.** Describing the code below as hand-written by a team member would be
  inaccurate and should not be done.
- What the human team members did (from the session record) is listed in section 1.

---

## 1. Contribution log by person

### Repository owner (primary user of the assistant)
- Set the **project goal and approach**: improve the supervised baseline (`epoch-1250.pt`) with reinforcement learning /
  self-play, using **KataHex only as an evaluation engine** that scores how much each move helps or hurts, so the reward is
  per-move instead of only win/loss. Rejected "copy KataHex's moves" as the main method.
- Made every major decision when options were presented: self-play over imitation; policy-gradient/search self-play;
  running the pilot experiments (20k, then 300k labelled positions); pausing/resuming training; the cost cap and AWS
  step-by-step confirmations; speed-versus-strength preference ("as fast as possible"); focus on model strength before packaging.
- Provided **hardware and operations**: an RTX 4070 Ti Linux PC used as the trainer and for all benchmarks; started/stopped
  training; set up Syncthing; rebooted/maintained the machine; ran commands that needed a terminal or sudo.
- Located the team's earlier work on other git branches (`supervised-baseline`, `epoch2000-eval`, `mohex-training-data`,
  `mohex-submodule`), which contained the baseline training code, the MoHex corpus pipeline, and GraphAra scripts the
  assistant then read and built on.
- Coordinated the teammate and the AWS account (below), requested access keys, and supplied screenshots of AWS console choices.

### Amr (teammate)
- Provided a second compute machine (Fedora Linux, RTX 3070 8 GB, i7-14700) running the **game generator** that feeds
  training data into the shared folder; installed dependencies, built KataHex (OpenCL), diagnosed GPU out-of-memory and
  leftover-process problems with the assistant's help.
- Owns the **AWS account** used for the cloud-training attempt; created the IAM user and attached permissions; created the
  initial AWS Batch compute environment; is the only person who can answer the AWS support case for the GPU quota.
- (Not Amr's work, noted for completeness) The **ApexAgent** used as a stronger opponent is another group's compiled agent
  ("Group001", received as a tarball, no source). Its own notes say it is a test copy "for friendly matches only - please do not
  redistribute", so it is used for local benchmarking only and must not be shared or submitted. Its notes say its network was
  trained on about 250,000 KataHex-labelled positions plus its own self-play; we have not verified that.

### Claude (AI assistant)
- Wrote all code and scripts listed in section 9; designed and ran the experiments; built and configured KataHex and MoHex
  locally; wrote the documentation; reverse-engineered the baseline network's input format; diagnosed the bugs in section 6.

### Earlier team work (other branches, not authored in these sessions)
- The supervised GraphAra-style baseline and its training code, the MoHex-labelled corpus, CSF3 batch scripts, and the
  course engine. The assistant read these but did not write them.

---

## 2. Outcome in one page

| Item | Result |
|---|---|
| Final engine (C++, network + search + opening knowledge) | Works; matches the Python reference to ~1e-5 on random positions |
| Baseline network + search vs `mcts-hex` | **20 / 20** wins (14 on the board, 6 by `mcts-hex` timeout); earlier buggy version 22 / 40 |
| Baseline network + search vs ApexAgent | **0 / 50** |
| Version 3 trained network vs ApexAgent (verified by checksum: the weights used in that test are the export of `best-v003.pt`) | **0 / 20** (games last longer: mean 48 turns vs ~33) |
| Best trained network vs original baseline (search 200 sims both) | about **60–69%** in 120-game checks; pooled ~65% over many checks |
| Search-settings tuning (engine vs engine) | **+57% to +67%** against the old settings at 0.5–2 s per move |
| KataHex-copying experiments (20k and 300k positions) | **Worse** than the existing network under search (35–41%); calibrated version tied (50%) |

Honest summary: search is by far the biggest lever; training produced a real but modest gain over the baseline; the
agent is not close to the strongest opponent tested (Apex). Details in sections 5–7.

---

## 3. System overview

```
                     +----------------+      per-position evaluation        +----------------+
 self-play games --> |  KataHex judge | ---------------------------------> |  training rows |
 (network + MCTS)    | (offline, GPU) |  value, per-move change in value    | (policy target |
        ^            +----------------+                                      |  = own search) |
        |                                                                    +--------+-------+
        |   new best network                                                          |
        +----------------------------------------------------------------------------+  trainer (PyTorch)
                                                                                         |
                                  export weights.bin                                     v
 C++ engine (graph + network forward + MCTS + book + time control) <---------------- best network
```

- **Network**: 15-layer GraphSAGE, 60 channels, policy head (2 layers) and value head (2 layers + MLP), taken from the team's baseline.
- **Input**: Shannon node-switching graph (2 terminals + empty cells; own stones contracted, opponent stones deleted, dead/captured cells pruned).
- **Search**: PUCT Monte-Carlo tree search, batched leaf evaluation with virtual loss.
- **Judge**: KataHex (a strong Hex engine built from KataGo), used only offline during training and to build opening tables.

---

## 4. Technical components

### 4.1 Reverse-engineering the baseline input (the hardest early problem)
- The baseline `epoch-1250.pt` is a TorchScript file. Its embedded code revealed the architecture and the forward signature
  `(x, edges, batch, ptr)` with **3 node features**, but not how a board becomes `x` and `edges`.
- A brute-force probe over plausible encodings failed. The real encoding was found in the team's `epoch2000-eval` branch
  (`graphara/convert.cpp`, `tools/csf3/*`) and the authors' public source (`GNN_Hex`, `shannon_node_switching_game.cpp`).
- **`rl/hexgraph.py`** is a faithful Python port of that game logic: per-player graphs, contraction of own stones with the
  terminal-edge rules, deletion of opponent stones, terminal-edge cleanup, and the **dead-cell / captured-pair pruning**
  (maker-captured pairs, breaker-captured pairs, dead cells), including the authors' border-row edge pruning.
- Validation: with the port, the baseline beats uniformly random play **100%** in ~26 plies and its empty-board policy
  concentrates on the classic cells (4,8)/(8,4). Before the faithful port (no pruning) it scored 23% against random.

### 4.2 Trainable network and training loops (`rl/`)
- `model.py`: PyTorch re-implementation with parameter names identical to the TorchScript checkpoint; loads baseline weights
  exactly (outputs match to 1e-5) and exports a TorchScript file in the baseline's format.
- `selfplay.py`: batched GPU self-play and a paired arena; `mcts.py`: batched PUCT search for the Python side.
- `ppo.py` / `train_rl.py`: policy-gradient variants with per-move KataHex advantages (early experiments, section 5).
- `azrs.py`: the main training program (AlphaZero-style search self-play with KataHex as the judge). Features: workers
  pinned across GPUs, one KataHex process per GPU, replay buffer, gating by head-to-head matches, resume after interruption,
  atomic hash-checked exchange of files with other machines, generator and trainer roles, clean STOP-file shutdown.

### 4.3 KataHex as the judge
- Built KataHex (`selinger/katahex`, Hex2024 branch) from source with the CUDA backend for an RTX 4070 Ti (one CMake line
  patched for CUDA 13); network `hex27x3` (b18c384). Used its JSON analysis engine (`rl/katahex.py`).
- Mapping verified experimentally: KataHex "Black" is our Red; policy array index is row-major; dead cells appear as illegal.
- Throughput measured: ~100 positions/s at 8 visits, ~54/s at 50 visits, ~34/s at 100 visits.
- KataHex ignores the pie rule, so it rates almost every first move as a win for the first player (this shaped section 4.6).

### 4.4 Reward shaping (what "KataHex as evaluation" means in the code)
For the mover at position *t*: `V_t` = KataHex value of the position they faced, `Q_t = 1 - V_{t+1}` = value of the position
their move produced, `delta_t = Q_t - V_t` (positive helped, negative hurt). Used in `rl/ppo.py` and `rl/azrs.py`:
- per-position weights `w = clip(1 + k * zscore(delta), 0.25, 2.0)` on the policy loss;
- an explicit penalty on the probability the network assigns to moves that cost more than 0.15 win-rate ("blunders");
- value target = 0.75 x KataHex value + 0.25 x game result (the mix keeps values calibrated; see the failed pure-KataHex pilots);
- the **policy target is the network's own search visit counts**, never KataHex's moves.

### 4.5 C++ engine (`agents/GraphAra/engine.cpp`, ~930 lines)
Everything needed at game time, CPU only, no PyTorch:
- Port of the switching-graph game with pruning on 128-bit bitsets; the network forward pass with a fixed-width (60) kernel,
  preallocated scratch, AVX2 build (`-O3 -march=x86-64-v3 -ffast-math -fopenmp`); weights read from `weights.bin`
  (`rl/export_weights.py` defines the format).
- PUCT MCTS with batched, OpenMP-parallel leaf evaluation, virtual loss, tree per move, terminal handling.
- **Time control**: per-move budget follows a bell curve over our move number (cheap opening, expensive mid-game, cheap end)
  with a cap from remaining clock; early stop when the leading move cannot be overtaken; target mean seconds per move is one knob (`HEX_TMEAN`).
- **Pie rule and openings**: first move (1,2) or its mirror (9,8); swap decided from a KataHex table; a 314-entry opening book keyed by exact position (Zobrist hash).
- **Intrusion replies**: when the opponent plays into a virtually-connected pair, the engine answers with the partner cell (see section 6).
- Test hooks: `DBG;` and `SEARCH;` commands; virtual-time mode (simulation counts instead of seconds) for repeatable tuning.
- Speed after optimisation: about 2,700 simulations/s per core; profiling shows ~97% of time is the network forward pass.
- Verification: `rl/test_engine.py` compares graph structure and network outputs with the Python reference on 60 random
  positions (max difference ~1e-5, zero structural mismatches).

### 4.6 Opening knowledge from KataHex (`rl/opening_table.py`, `opening_reply.py`, `opening_book.py`)
- Rated all 121 first moves: nearly all are ~95-100% for the first player; edge moves ~5-20%. With the pie rule the best
  first move keeps only ~20% against a perfect swapper, explaining why playing first is hard.
- Tables written as C++ headers: swap decision, best reply to every un-swapped opening, and the 314-position book.

### 4.7 Evaluation tooling
`search_arena.py` (Python search vs search, paired openings), `tune_time.py` (engine vs engine in virtual time),
`match_binary.py` (engine vs `mcts-hex`), `match_apex.py` (engine vs ApexAgent), `benchmark.py` (all matchups through
the course's own `Hex.py`), `diagnose*.py` (play games and have KataHex rate every move), `distill*.py`, `label*.py` (KataHex
labelling pipelines for the pilots), `average.py` (checkpoint averaging).

### 4.8 Distributed training and cloud
- **Shared-folder training**: the teammate's PC runs `--role generator` (plays games, KataHex scores them, writes chunks
  to a Syncthing folder with `.ok` hash files so half-synced files are ignored); the owner's PC trains on its own games
  plus those chunks and publishes each promoted network back. Resume-safe and tested locally and across two machines.
- **AWS Batch** (`aws/batch/`): job bootstrap script, job definition, IAM policy, S3 exchange bridge. The assistant used
  access keys supplied by the teammate to create the S3 bucket, an S3-only job role, a job queue and a job definition
  in region `eu-north-1`, each after the owner's explicit confirmation, and submitted a 12-hour-capped test job.
  **Findings:** the organisation's service-control policy allows Batch only in `eu-north-1`; the account's GPU quota is 0
  vCPUs and the increase request (48 vCPUs, support case 179724938500649) was still pending; so the job never ran.
  The cloud pipeline is therefore **untested end to end**.

---

## 5. Experiments and results (chronological, including negative results)

Strength numbers are win rates of the first-named network against the second in paired-opening matches; "+-" is a 95% margin.

| # | Experiment | Result | Verdict |
|---|---|---|---|
| 1 | Python MCTS on baseline: 200 sims vs greedy policy | 96.5% (200 games) | Search is a strong lever |
| 2 | Search scaling: 200 vs 50 sims; 800 vs 200 | 85.5%; 88.0% | Each 4x ~ +85% |
| 3 | Policy-gradient with per-move KataHex advantage + KataHex policy copying (`rl1`) | ~52% after 10 iters; policy became more random | Stopped |
| 4 | Per-move advantage only (`rl2`) | 41.5%-54.5% over 40 iters, no trend | No gain at this scale |
| 5 | Added KataHex-candidate policy-improvement loss, 2 learning rates (`rl3`, `rl4`) | 38.5%-52.5% | No gain |
| 6 | First KataHex fine-tune pilot (20k positions) | 41.8% greedy; **35.5% under search** | Worse; dropped |
| 7 | Search self-play with KataHex reward shaping (`az1`, PC) | ~53% over ~40 iters (within noise) | Possible small gain |
| 8 | Same with stronger value mix, local gate test (8 iters) | value loss 0.68 -> 0.31; 54.2% | Encouraging |
| 9 | Shared training (two PCs), iterations 49-142 | best vs baseline 60-69% (e.g. 66.7%, 64.2%, 69.2%, 60.0%) | **Real gain over baseline, ~65%** |
| 10 | 300,000 KataHex-labelled positions, copy policy + value | **38.5%** vs current best (200 games) | Worse |
| 11 | Same data, KataHex trains value only, policy anchored | **41.0%** | Worse |
| 12 | Same data, value = 50% KataHex + 50% game result | **50.0%** | Tied (calibration matters) |
| 13 | Averaging weights of 3 promoted networks | 50.0% | No gain |
| 14 | Search constants: exploration 1.0 / 2.2 / 3.0, first-move penalty 0.0 / 0.5 / -0.15 / -0.3 | 41 / 52 / 33; 64 / 27 / 14 / 42 | Noisy; led to a confirmation run |
| 15 | Confirmed best: exploration 2.2 + first-move penalty 0.0 vs old (1.5 / 0.25) | 67% fresh seeds; swapped sides 33% for old; control 49% | **Adopted** |
| 16 | Same setting at shorter thinking times | 61% at 1 s, 57% at 0.5 s | Holds when deployed |
| 17 | Neighbour values vs tuned (1.8, 2.8; penalty 0.1, -0.1) | 48, 45, 41, 50 | Tuned values at the peak |
| 18 | Leaf batch 16 vs 8, 8 vs 4, 32 vs 16 | 49, 49, 37 | Keep 16 |
| 19 | Engine profile | 97% of time in the network forward pass | No cheap speedup |
| 20 | Search-tree reuse between moves (hundreds to thousands of nodes reused per move), reuse vs no reuse | 50.0% at 1 s, 51.0% at 0.5 s (100 games each) | No measurable gain; implemented but **disabled by default** (`HEX_REUSE=1` enables) |
| 21 | Engine built and run in a clean Ubuntu 24.04 container (GCC 13) under 8 CPUs / 16 GB | Compiles with no warnings; graphs identical to the host build, network values within 2e-6, identical moves on book/swap tests | Passed |

Lesson recorded from #6, #10-12: matching KataHex's near-certain verdicts more closely did **not** improve play under
search, because 93% of its labels are "this side wins/loses with perfect play". Calibrating against our own game results
removes the harm but adds no strength.

---

## 6. Bugs and problems found and fixed

1. **Wrong input graph (no pruning)**: baseline scored 23% against random until the authors' pruning logic was ported.
2. **Missing replies to intrusions into virtual connections** (found by playing games and having KataHex rate every move):
   the engine lost as first player 17 of 19 games to `mcts-hex` despite being rated ~100% winning, because it did not answer
   the opponent chipping at a bridge-like pair. Fix: record partner cells during pruning and answer intrusions. After the fix:
   10/10 as first player, then 20/20 overall.
3. **Moves into already-pruned cells** crashed the replay; now accepted without changing the graphs.
4. **Cleanup commands that killed their own shell** (a process-matching pattern appeared in the command itself); and
   self-play worker processes surviving their parent, causing GPU out-of-memory on the teammate's 8 GB card.
5. **Search-settings measurement bias**: a 100/100 result came from too little opening variety; fixed by seeds and sampled
   openings, with swapped-side and default-vs-default controls.
6. **A misleading hypothesis**: training "dilution by small test chunks" was checked and found false (they had left the replay window).

---

## 7. Benchmark under the course engine (to be completed)

Run on 16 December 2026, Linux PC, 8 engine threads, 1.0 s mean per move, pie rule, 5-minute clocks, 20 games per matchup
alternating seats, via `Hex.py`. The two engine variants differ **only in the network** (epoch 1250 vs the current best,
version 13); both use the tuned search and opening book. MoHex ran at 1 s per move, 4 threads. Results will be appended here:

| Matchup | Games | A wins | Notes |
|---|---|---|---|
| best (v13) vs epoch 1250 | 20 | _pending_ | |
| best (v13) vs mcts-hex | 20 | _pending_ | |
| epoch 1250 vs mcts-hex | 20 | _pending_ | |
| best (v13) vs MoHex | 20 | _pending_ | |
| epoch 1250 vs MoHex | 20 | _pending_ | |

---

## 8. Limitations and caveats

- The training gain over the baseline is modest and plateaued near 60-69% (noisy; each 120-game check is +-9 points).
- The agent loses every game to ApexAgent; the gap is large and training at our scale did not close it.
- The opening book and tuned search are verified for correctness but their effect in matches against external opponents is only partly measured.
- The cloud (AWS) pipeline was built but never ran; the quota was not approved before the deadline.
- Results depend on machine load and `mcts-hex`'s slow play (several wins were opponent timeouts, reported separately).
- Authorship: see section 0.

---

## 9. File index

- `rl/hexgraph.py` graph game port; `rl/model.py` network; `rl/selfplay.py`, `rl/mcts.py` self-play and search;
  `rl/ppo.py`, `rl/train_rl.py`, `rl/azrs.py` training; `rl/katahex.py` judge client; `rl/export_weights.py`.
- `rl/opening_table.py`, `rl/opening_reply.py`, `rl/opening_book.py` opening knowledge; `rl/label*.py`, `rl/distill*.py`, `rl/average.py` pilots.
- `rl/search_arena.py`, `rl/tune_time.py`, `rl/match_binary.py`, `rl/match_apex.py`, `rl/benchmark.py`, `rl/diagnose*.py`, `rl/test_engine.py` evaluation.
- `agents/GraphAra/engine.cpp`, `build.sh`, `GraphAraAgent.py`, `opening*.h`, `weights.bin` the C++ agent.
- `aws/` setup, training, bridge and Batch scripts; `aws/TEAMMATE_SETUP.md`; `aws/batch/README.md`.
- `external/` (not in git): KataHex, MoHex source and builds. `runs/` (not in git): logs, checkpoints, benchmark results.

## 10. Reproduce

```
python -m rl.test_engine                                  # C++ vs Python equivalence
bash agents/GraphAra/build.sh                              # build the engine (needs weights.bin)
python -m rl.export_weights runs/pc1/best.pt agents/GraphAra/weights.bin
python -m rl.benchmark best_vs_mcts --games 20             # benchmark through Hex.py
bash aws/start_all.sh                                      # resume training after a reboot
```
