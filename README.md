# snes-rl

**An AI that teaches itself to play Super Nintendo games — PPO + stable-retro + Go-Explore-style state archiving.**

*by **Adrian V.***

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![stable-retro](https://img.shields.io/badge/emulator-stable--retro%20(snes9x)-purple.svg)](https://github.com/Farama-Foundation/stable-retro)

🇬🇧 English · [🇲🇽 Español](README.es.md)

![Agent playing Donkey Kong Country, level 1, from a clean start](docs/dkc1_demo.gif)

*The agent after ~20 minutes of training on one desktop GPU: it runs, jumps,
collects the K-O-N-G letters and gets close to the end of Jungle Hijinks. Nobody told it how the
game works.*

---

## TL;DR (for everyone)

This program **learns to play SNES games by trial and error**, like a kid picking up a controller
for the first time:

1. **It looks at the screen.** It sees the same image you would (grayscale, downscaled).
2. **It presses buttons.** At first almost at random.
3. **It gets rewarded or punished.** Points for moving forward in the level, a penalty for dying.
4. **It repeats this thousands of times**, on **24 emulated consoles in parallel**, and slowly
   figures out which buttons work best in each situation.

No hand-written rules like "jump when an enemy comes". It only knows *what is good* (progress) and
*what is bad* (dying). Everything else it discovers.

One trick speeds this up a lot: whenever the agent reaches a new part of the level, the game is
**saved there**, so instead of replaying the whole level after every death, it practices the hard
parts directly, the same way you'd use a save state.

**Donkey Kong Country result:** after ~20 minutes of training, the agent went from random
button-mashing (~900 px of progress) to clearing most of level 1 (~4,400 px) **from a clean start,
with no save states**.

---

## Results

### Donkey Kong Country (USA, Rev 2 / v1.2) — Level 1 "Jungle Hijinks"

| Policy | Evaluation | Max progress (x, px) | Outcome |
|---|---|---|---|
| Uniform random | from level start | ≈ 900 | dies / stalls early |
| PPO @ 2M steps (~20 min) | from level start, no save states | **4,433** | killed by a Krusha near the end of the level |
| Training frontier | Go-Explore archive | 5,120 | furthest point reached by any worker |

**Training dynamics** (from TensorBoard; 24 envs, RTX 4090):

| Steps | Mean episode max-x\* | Mean ep. reward | Mean ep. length | Explained variance | Policy entropy | Approx. KL | Clip fraction |
|---|---|---|---|---|---|---|---|
| 0.01M | 1,070 | 45.2 | 333 | −0.03 | 2.30 | 0.0055 | 0.36 |
| 0.8M | 3,560 | 42.8 | 181 | 0.90 | 1.85 | 0.0037 | 0.15 |
| 1.6M | 4,260 | 86.9 | 343 | 0.92 | 1.53 | 0.0044 | 0.19 |
| 2.4M | 4,700 | 98.8 | 429 | 0.94 | 1.37 | 0.0055 | 0.14 |
| 3.2M | 4,660 | 121 | 477 | 0.96 | 1.27 | 0.0065 | 0.18 |

\* Training episodes start from archived save states half of the time, so this column overstates
clean-start performance. The clean-start number is the evaluation above.

The value function becomes predictive very fast (explained variance 0.90 by 0.8M steps). Entropy
decays smoothly from ln(10) ≈ 2.30, and KL stays around 0.005 with `clip=0.1`, so updates remain
conservative. Episode length and reward keep growing after the frontier saturates: the policy is
getting more *reliable*, not just reaching further.

**Throughput** (Ryzen 9 9950X3D, RTX 4090, WSL2): ~1,490 env-steps/s with 24 workers and the policy
on the GPU (≈ 6,000 emulated frames/s with frame-skip 4). With 16 workers and everything on the CPU:
~450 env-steps/s.

---

## Method

### MDP formulation

| | |
|---|---|
| **Observation** | 4 stacked frames, grayscale, 112×128 (`uint8`), max-pooled over the last 2 emulator frames of each step |
| **Action space** | `Discrete(n)`: genre-specific button combos (DKC1: 10, e.g. run, jump, long jump while running, roll, left, down) |
| **Step** | 4 emulator frames (60 fps → 15 decisions/s); sticky actions with p = 0.25 |
| **Reward (platformer)** | r<sub>t</sub> = α · max(0, x<sub>t</sub> − max<sub>k&lt;t</sub> x<sub>k</sub>) + β · 𝟙[life lost], with α = 0.05 and β = −1 |
| **Termination** | life lost (episodic-life), or truncation after 400 steps without new max-x |
| **γ / λ** | 0.99 / 0.95 |

Only **new** progress pays (the running maximum), so the agent can't farm reward by walking back
and forth. Episodic-life termination makes every death an immediate, strongly credited event. Sticky
actions break the emulator's determinism, so the policy has to learn to *react* instead of
memorizing one exact input sequence.

### Wrapper pipeline

```
RetroEnv (snes9x via libretro, Gymnasium API)
 └─ Discretizer   genre profile → Discrete(n) button combos
 └─ StickySkip    frame-skip 4, sticky p=0.25, max-pool last 2 frames
 └─ Reward        progress / native(score) / survive / health / enemy_health / death, from profile
 └─ StatePool     Go-Explore-lite archive (below)
 └─ Downsample    RGB → gray 112×128
VecFrameStack(4) → SB3 PPO CnnPolicy, 24 × SubprocVecEnv (forkserver)
```

### Policy and optimizer

SB3 `CnnPolicy` (NatureCNN): conv 32×8×8/4 → conv 64×4×4/2 → conv 64×3×3/1 → FC 512, with
separate linear heads for policy and value on the 4×112×128 input. The input is slightly larger than
Atari's 84×84 because SNES hazards are often only a few pixels wide.

| PPO hyperparameter | Value |
|---|---|
| rollout | `n_steps=512` × 24 envs = 12,288 transitions |
| minibatch / epochs | 2,048 / 4 |
| learning rate | 2.5·10⁻⁴, linear decay to 0 |
| clip range | 0.1 |
| entropy / value coef. | 0.01 / 0.5 |

### Go-Explore-lite state archive

Classic Go-Explore separates *returning* to promising states from *exploring* from them. The
emulator gives us free, exact returns through save states:

1. Every time any worker crosses a new progress milestone (every 256 px of x), the emulator state is
   serialized to `state_pool/<game>/<state>/x<milestone>.state`. Writes are atomic
   (`tmp` + `rename`), so 24 processes share the archive safely.
2. On `reset`, with p = 0.5 the episode starts from a random state among the **6 furthest**
   milestones instead of the level start. Episode bookkeeping is re-initialized from that state
   (running max-x = current x).
3. **Evaluation videos never use the archive.** They always start from the level start with sticky
   actions off, so reported progress is honest.

This concentrates experience at the frontier (the next pit or enemy) instead of spending most of the
compute on the easy first screens.

### Finding a progress signal automatically (`find_progress.py`)

stable-retro integrations usually expose only `lives` and `score`. A dense progress reward needs
the level position. A classic RAM search ("which byte goes up when I walk right?") returns many
false positives in practice: frame counters, timers, and the sprite's **screen** x, which stays
roughly constant while the camera scrolls.

Instead, we **measure the camera scroll in image space and look for the RAM word that tracks it**:

1. Run right (with periodic jumps) for 300 frames. For each pair of frames, estimate the horizontal
   shift of a floor band with **phase correlation**: the normalized cross-power spectrum
   R = F₁·F₂\* / |F₁·F₂\*| has an inverse FFT that peaks at the translation (`cv2.phaseCorrelate`).
   Integrating the shifts gives the camera trajectory c(t).
2. Read every 16-bit little-endian word w<sub>j</sub>(t) of the 128 KB WRAM at every frame and rank
   them by Pearson correlation ρ(w<sub>j</sub>, c). Ranking by correlation is more robust than by
   absolute error, because the measured scale depends on parallax and on the band you pick.
3. Validate by running **left** for 180 frames (long enough to leave the camera dead-zone). A true
   scroll variable has to decrease.

On DKC1, image-measured scroll and `0x7E00BE` correlate at **ρ ≥ 0.997** (0.9968–0.9996 across runs). Several mirrors also pass
(`0x7E00EF`, `0x7E088B`, `0x7E08A3`: likely BG-layer scroll copies). Rejected candidates included
`0x7E0028`, which looked perfect when walking right but kept increasing when walking left (a
counter). The winner is written as `x` into `integrations/<game>/data.json`, which stable-retro
resolves file-by-file before its stock integration.

### Genre profiles

`profiles/genres.json` defines combos, reward weights and termination per genre. `profiles/games.json`
curates games with aliases and per-game overrides.

| Genre | Reward terms | Notes |
|---|---|---|
| platformer | progress 0.05, death −1, patience 400 | default for unknown games |
| beatemup | progress 0.03, native(score) 0.01, health −0.05, death −1 | |
| shmup | survive 0.01/step, native 0.01, death −1 | auto-scrolling, no progress var needed |
| fighting | enemy_health +0.1, health −0.1 | no life-loss termination |
| puzzle | native 1.0 | |

---

## Supported games

Any of the **184 SNES integrations** shipped with
[stable-retro](https://github.com/Farama-Foundation/stable-retro) works. You need the exact ROM
revision; `import_rom.py` identifies it by SHA-1 (stripping copier headers).

| Genre | Curated games |
|---|---|
| Platformer | **Donkey Kong Country ✅ tested**, DKC 2, DKC 3, Super Mario World (25 save states), Super Castlevania IV, Super Ghouls'n Ghosts, Sparkster, Super Turrican, Plok, Cool Spot, Aero the Acro-Bat 2, Super Adventure Island |
| Beat 'em up | TMNT IV: Turtles in Time, Final Fight, Battletoads in Battlemaniacs |
| Shoot 'em up | Gradius III, Super R-Type, Axelay, Parodius |
| Fighting | Art of Fighting |
| Puzzle | Tetris Attack |

`uv run list_games.py --all` lists all 184, with ROM / progress-variable / save-state status.

---

## Quick start

Requirements: Linux or WSL2, Python 3.12, [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is
optional but recommended.

```bash
git clone https://github.com/advaricorp/snes-rl && cd snes-rl
uv sync
mkdir roms && cp /path/to/your/dump.sfc roms/     # a dump of a cartridge you own

uv run import_rom.py                              # identifies the game by SHA-1 and installs it
uv run find_progress.py --game dkc1 --write       # only if the game has no `x` yet
uv run record.py --game dkc1 --random             # sanity check: x_max should increase
uv run train.py --game dkc1 --name level1         # Ctrl+C saves; --resume continues
./tb.sh                                           # TensorBoard at http://127.0.0.1:6006
uv run record.py --game dkc1 --model outputs/runs/level1/latest.zip
```

Useful flags: `--state <savestate>` (other levels), `--genre <profile>`, `--envs N`,
`--device cpu`, `--no-explore`. Env vars `SNESRL_ROMS` and `SNESRL_OUTPUTS` relocate data. An
evaluation video is recorded every 2M steps to `outputs/runs/<name>/videos/`.

**Adding a game:** `import_rom.py` → `find_progress.py --write` (scrolling games) → optional entry
in `profiles/games.json` → `record.py --random` → `train.py`.

> ⚠️ Each worker imports PyTorch (~440 MB RSS), so 24 workers use ~11 GB of RAM. Don't run training
> alongside other memory-heavy jobs.

---

## Repository layout

```
snesrl/env.py          wrappers: actions, frame-skip, reward, state archive, observation
snesrl/games.py        game discovery, aliases, profile resolution
profiles/genres.json   genre profiles (buttons + reward weights)
profiles/games.json    curated games (alias, genre, overrides, notes)
integrations/          extra RAM variables (e.g. DKC1 x); copied ROMs are git-ignored
import_rom.py          detect + install ROMs by SHA-1
find_progress.py       progress-variable discovery (image phase correlation × WRAM)
train.py / record.py   PPO training / record episodes to mp4
list_games.py          catalogue and status
```

## Limitations and roadmap

- One level at a time. Still missing: level-end detection, a curriculum across levels, and a
  per-level archive.
- `find_progress.py` assumes horizontal scrolling. Vertical stages need a manual variable.
- DKC bosses, mine-cart and water stages change the dynamics and should get their own runs.
- Next steps: behavior-cloning warm start from recorded human play, recurrent policy (LSTM), RND
  intrinsic reward for sparse stages, IMPALA-CNN encoder.

## Legal

This repository **contains and distributes no ROMs**. Use dumps of cartridges you own. Donkey Kong
Country, Super Mario World and all other titles are trademarks of their respective owners. This is
an independent research and learning project, not affiliated with Nintendo or any studio. Code
released under the [MIT License](LICENSE).

## Citation

```bibtex
@software{adrianv_snesrl_2026,
  author = {Adrian V.},
  title  = {snes-rl: self-taught agents for Super Nintendo games},
  year   = {2026},
  url    = {https://github.com/advaricorp/snes-rl}
}
```

## Acknowledgements

- [stable-retro](https://github.com/Farama-Foundation/stable-retro) (Farama Foundation), the successor of OpenAI Gym Retro
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)
- Ecoffet et al., *Go-Explore: a New Approach for Hard-Exploration Problems* (2019) / *First return, then explore* (Nature, 2021)
- Machado et al., *Revisiting the Arcade Learning Environment* (2018): sticky actions
