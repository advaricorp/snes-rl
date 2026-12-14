"""Entorno de RL para cualquier juego SNES de stable-retro.

Cadena de wrappers:
  RetroEnv -> [FrameTap] -> Discretizer (combos del perfil) -> StickySkip (frame-skip 4,
  sticky actions) -> Reward (recompensa segun perfil) -> [StatePool] -> Downsample (gris 112x128)

Recompensa (perfil, ver profiles/genres.json):
  progress      por pixel NUEVO de `x` (maximo del episodio). `x` = scroll de camara, lo
                agrega find_progress.py a integrations/<juego>/data.json
  native        recompensa del scenario.json de stable-retro (normalmente el puntaje)
  survive       por paso vivo (shmups)
  health        por punto de vida PERDIDO (usar valor negativo)
  enemy_health  por punto de vida QUITADO al rival (fighting)
  death         al perder una vida (variables `lives` o `lives_used`)
"""
from __future__ import annotations
import random
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import stable_retro
import stable_retro.data as rd

from . import OUT_DIR
from .games import profile, resolve


class FrameTap(gym.Wrapper):
    """Guarda cada frame RGB nativo en `sink` (para grabar video a 60fps y color)."""

    def __init__(self, env, sink: list):
        super().__init__(env)
        self.sink = sink

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.sink.append(obs)
        return obs, info

    def step(self, act):
        out = self.env.step(act)
        self.sink.append(out[0])
        return out


class Discretizer(gym.ActionWrapper):
    def __init__(self, env, combos):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        self._acts = []
        for combo in combos:
            a = np.zeros(len(buttons), dtype=np.int8)
            for b in combo:
                if b not in buttons:
                    raise ValueError(f"boton {b} no existe en {buttons}")
                a[buttons.index(b)] = 1
            self._acts.append(a)
        self.action_space = gym.spaces.Discrete(len(self._acts))

    def action(self, act):
        return self._acts[act].copy()


class StickySkip(gym.Wrapper):
    """Repite la accion `skip` frames; con prob `sticky` mantiene la accion previa (evita
    que memorice secuencias exactas en un emulador determinista). Max-pool de los 2 ultimos frames."""

    def __init__(self, env, skip=4, sticky=0.25):
        super().__init__(env)
        self.skip, self.sticky, self._last = skip, sticky, 0

    def reset(self, **kw):
        self._last = 0
        return self.env.reset(**kw)

    def step(self, act):
        total, frames = 0.0, []
        for _ in range(self.skip):
            if random.random() > self.sticky:
                self._last = act
            obs, r, term, trunc, info = self.env.step(self._last)
            total += r
            frames.append(obs)
            if term or trunc:
                break
        obs = np.maximum(frames[-1], frames[-2]) if len(frames) > 1 else frames[-1]
        return obs, total, term, trunc, info


class Reward(gym.Wrapper):
    """Recompensa configurable por perfil + corte por estancamiento."""

    def __init__(self, env, weights: dict, patience=0, end_on_life_loss=True):
        super().__init__(env)
        self.w, self.patience, self.end_on_life_loss = weights, patience, end_on_life_loss

    def _init(self, info):
        self.max_x = info.get("x", 0)
        self.prev = dict(info)
        self.idle = 0

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._init(info)
        return obs, info

    def _drop(self, info, key):
        """Cuanto BAJO una variable desde el paso anterior (0 si no existe o subio)."""
        if key in info and key in self.prev:
            return max(0, self.prev[key] - info[key])
        return 0

    def step(self, act):
        obs, native, term, trunc, info = self.env.step(act)
        w, r = self.w, 0.0
        r += w.get("native", 0.0) * native
        r += w.get("survive", 0.0)
        if "progress" in w and "x" in info:
            gain = max(0, info["x"] - self.max_x)
            if gain > 0:
                self.max_x, self.idle = info["x"], 0
            else:
                self.idle += 1
            r += w["progress"] * gain
        r += w.get("health", 0.0) * self._drop(info, "health")
        r += w.get("enemy_health", 0.0) * self._drop(info, "enemy_health")
        died = self._drop(info, "lives") > 0 or (
            "lives_used" in info and info["lives_used"] > self.prev.get("lives_used", info["lives_used"]))
        if died:
            r += w.get("death", 0.0)
            if self.end_on_life_loss:
                term = True
        if self.patience and self.idle >= self.patience:
            trunc = True
        self.prev = dict(info)
        info["max_x"] = self.max_x
        return obs, r, term, trunc, info


class StatePool(gym.Wrapper):
    """Go-Explore lite. Cada vez que el agente cruza un hito nuevo de X (cada `stride` px)
    guarda un savestate en disco (compartido entre procesos). En reset, con prob `p`
    arranca desde uno de los `top` hitos mas lejanos: practica las partes dificiles sin
    rejugar todo el nivel. Solo tiene sentido si el juego tiene `x` (progreso)."""

    def __init__(self, env, pool_dir: Path, p=0.5, stride=256, top=6):
        super().__init__(env)
        self.dir, self.p, self.stride, self.top = pool_dir, p, stride, top
        self.dir.mkdir(parents=True, exist_ok=True)

    def _pool(self):
        return sorted(self.dir.glob("x*.state"), key=lambda f: int(f.stem[1:]))

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        pool = self._pool()
        if pool and random.random() < self.p:
            f = random.choice(pool[-self.top:])
            self.env.unwrapped.em.set_state(f.read_bytes())
            obs, _, _, _, info = self.env.step(0)       # un no-op para leer x/vidas
            self.env._init(info)                         # self.env es Reward: max_x = x actual
        return obs, info

    def step(self, act):
        obs, r, term, trunc, info = self.env.step(act)
        x = info.get("x")
        if x is not None and not term:
            mark = (x // self.stride) * self.stride
            f = self.dir / f"x{mark}.state"
            if mark > 0 and not f.exists():
                tmp = f.with_suffix(".tmp")
                tmp.write_bytes(self.env.unwrapped.em.get_state())
                tmp.replace(f)                           # atomico entre procesos
        return obs, r, term, trunc, info


class Downsample(gym.ObservationWrapper):
    def __init__(self, env, h=112, w=128):
        super().__init__(env)
        self.h, self.w = h, w
        self.observation_space = gym.spaces.Box(0, 255, (h, w, 1), np.uint8)

    def observation(self, obs):
        g = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return cv2.resize(g, (self.w, self.h), interpolation=cv2.INTER_AREA)[..., None]


def make_env(game="dkc1", state=None, explore=True, sticky=0.25, tap: list | None = None,
             genre: str | None = None):
    name = resolve(game)
    kw = {"inttype": rd.Integrations.ALL, "render_mode": None}
    if state:
        kw["state"] = state
    env = stable_retro.make(name, **kw)
    if tap is not None:
        env = FrameTap(env, tap)
    if name.endswith("Snes-v0"):
        prof = profile(name, genre)
    else:  # smoke test con juegos no-SNES: un boton por accion, recompensa nativa
        prof = {"combos": [[]] + [[b] for b in env.unwrapped.buttons if b],
                "reward": {"native": 1.0}, "patience": 0, "end_on_life_loss": False}
    env = Discretizer(env, prof["combos"])
    env = StickySkip(env, sticky=sticky)
    env = Reward(env, prof["reward"], prof["patience"], prof["end_on_life_loss"])
    if explore and "progress" in prof["reward"]:
        env = StatePool(env, OUT_DIR / "state_pool" / name / (state or "default"))
    return Downsample(env)
