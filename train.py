#!/usr/bin/env python3
"""Entrena PPO sobre un juego SNES con N emuladores en paralelo.

Uso:
    uv run train.py --name nivel1                     # nivel 1 (savestate por defecto)
    uv run train.py --name nivel1 --resume            # continuar desde el ultimo checkpoint
    uv run train.py --state 1Player.CongoJungle.RopeyRampage.Level2 --name nivel2
    uv run train.py --game airstriker --steps 200000 --name smoke   # smoke test

Salidas en outputs/runs/<name>/ : checkpoints, latest.zip, videos/ (un mp4
cada --video-every pasos) y TensorBoard en runs/<name>/tb  (ver: ./tb.sh).
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor

from snesrl import OUT_DIR, ROOT
from snesrl.env import make_env


class Progress(BaseCallback):
    """Loguea max_x por episodio y dispara un video de evaluacion cada `video_every` pasos."""

    def __init__(self, run: Path, args, video_every: int):
        super().__init__()
        self.run, self.args, self.video_every = run, args, video_every
        self.next_video = video_every
        self.best = 0

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "max_x" in info:
                self.logger.record_mean("dkc/episode_max_x", info["max_x"])
                if info["max_x"] > self.best:
                    self.best = info["max_x"]
                    self.logger.record("dkc/best_max_x", self.best)
        if self.num_timesteps >= self.next_video:
            self.next_video += self.video_every
            latest = self.run / "latest.zip"
            self.model.save(latest)
            out = self.run / "videos" / f"step_{self.num_timesteps // 1000:07d}k.mp4"
            cmd = [sys.executable, str(ROOT / "record.py"), "--model", str(latest), "--game",
                   self.args.game, "--out", str(out)]
            if self.args.genre:
                cmd += ["--genre", self.args.genre]
            if self.args.state:
                cmd += ["--state", self.args.state]
            subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="dkc1")
    ap.add_argument("--genre", default=None, help="forzar perfil: platformer|beatemup|shmup|fighting|puzzle")
    ap.add_argument("--state", default=None, help="savestate (default: el de la integracion)")
    ap.add_argument("--name", default="run")
    ap.add_argument("--envs", type=int, default=24, help="emuladores en paralelo (CPU 30 hilos en WSL)")
    ap.add_argument("--steps", type=int, default=50_000_000)
    ap.add_argument("--video-every", type=int, default=2_000_000)
    ap.add_argument("--no-explore", action="store_true", help="sin pool de savestates (Go-Explore lite)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu si la GPU esta ocupada (ej. render de video)")
    a = ap.parse_args()

    run = OUT_DIR / "runs" / a.name
    (run / "videos").mkdir(parents=True, exist_ok=True)

    def factory(i):
        return lambda: make_env(a.game, a.state, explore=not a.no_explore, genre=a.genre)

    venv = SubprocVecEnv([factory(i) for i in range(a.envs)], start_method="forkserver")
    venv = VecFrameStack(VecMonitor(venv), 4, channels_order="last")

    latest = run / "latest.zip"
    if a.resume and latest.exists():
        model = PPO.load(latest, env=venv, device=a.device, tensorboard_log=str(run / "tb"))
        print(f"Retomando {latest} ({model.num_timesteps:,} pasos)")
    else:
        model = PPO(
            "CnnPolicy", venv, device=a.device, verbose=1, tensorboard_log=str(run / "tb"),
            learning_rate=lambda f: 2.5e-4 * f, n_steps=512, batch_size=2048, n_epochs=4,
            gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.01, vf_coef=0.5,
        )
    cbs = [CheckpointCallback(max(1_000_000 // a.envs, 1), str(run / "ckpt"), name_prefix="ppo"),
           Progress(run, a, a.video_every)]
    try:
        model.learn(a.steps, callback=cbs, reset_num_timesteps=not a.resume, tb_log_name="ppo")
    finally:
        model.save(latest)
        venv.close()
        print(f"Guardado {latest}")


if __name__ == "__main__":
    main()
