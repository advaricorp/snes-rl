#!/usr/bin/env python3
"""Graba un episodio a mp4 (color, 60fps, x3) con un modelo entrenado o acciones al azar.

Uso:
    uv run record.py --model outputs/runs/nivel1/latest.zip
    uv run record.py --random                 # sin modelo: verificar ROM / variables RAM
Imprime x maximo, vidas y recompensa — util para validar find_ram.py.
"""
from __future__ import annotations
import argparse

import imageio.v2 as imageio
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from snesrl import OUT_DIR
from snesrl.env import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--game", default="dkc1")
    ap.add_argument("--genre", default=None, help="forzar perfil: platformer|beatemup|shmup|fighting|puzzle")
    ap.add_argument("--state", default=None)
    ap.add_argument("--steps", type=int, default=2500, help="pasos de agente (x4 frames)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.model and not a.random:
        ap.error("--model o --random")

    frames: list = []
    venv = VecFrameStack(DummyVecEnv([lambda: make_env(a.game, a.state, explore=False,
                                                       sticky=0.0, tap=frames, genre=a.genre)]), 4,
                         channels_order="last")
    model = None
    if a.model:
        from stable_baselines3 import PPO
        model = PPO.load(a.model, device="cpu")

    obs = venv.reset()
    total, max_x, info = 0.0, 0, {}
    for _ in range(a.steps):
        act = model.predict(obs, deterministic=False)[0] if model else [venv.action_space.sample()]
        obs, r, done, infos = venv.step(act)
        total += float(r[0])
        info = infos[0]
        max_x = max(max_x, info.get("max_x", 0))
        if done[0]:
            break

    out = a.out or str(OUT_DIR / ("random.mp4" if a.random else "eval.mp4"))
    frames = [np.repeat(np.repeat(f, 3, 0), 3, 1) for f in frames]
    imageio.mimsave(out, frames, fps=60, macro_block_size=1, quality=7)
    print(f"x_max={max_x} recompensa={total:.2f} frames={len(frames)} info={ {k: v for k, v in info.items() if k not in ('episode', 'terminal_observation')} }")
    print(f"VIDEO: {out}")


if __name__ == "__main__":
    main()
