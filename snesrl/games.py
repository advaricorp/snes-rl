"""Descubrimiento de juegos SNES de stable-retro + perfiles (genero, botones, recompensa)."""
from __future__ import annotations
import json
import os
from pathlib import Path

import stable_retro
import stable_retro.data as rd

from . import INTEGRATIONS, PROFILES

rd.Integrations.add_custom_path(str(INTEGRATIONS))

_GENRES = {k: v for k, v in json.loads((PROFILES / "genres.json").read_text()).items() if not k.startswith("_")}
_CURATED = {k: v for k, v in json.loads((PROFILES / "games.json").read_text()).items() if not k.startswith("_")}
_ALIASES = {v["alias"]: k for k, v in _CURATED.items() if "alias" in v}
_ALIASES["airstriker"] = "Airstriker-Genesis-v0"   # ROM libre incluida en stable-retro (smoke tests)


def stable_dir() -> Path:
    return Path(os.path.dirname(stable_retro.__file__)) / "data" / "stable"


def snes_games() -> list[str]:
    """Todas las integraciones SNES (stable-retro + propias)."""
    names = {p.name for p in stable_dir().iterdir() if p.name.endswith("-Snes-v0")}
    if INTEGRATIONS.exists():
        names |= {p.name for p in INTEGRATIONS.iterdir() if p.name.endswith("-Snes-v0")}
    return sorted(names)


def resolve(game: str) -> str:
    """Alias ('dkc1'), nombre corto ('SuperMarioWorld') o nombre completo -> integracion."""
    if game in _ALIASES:
        return _ALIASES[game]
    if game.endswith("-v0"):
        return game
    return f"{game}-Snes-v0"


def has_rom(name: str) -> bool:
    try:
        rd.get_romfile_path(name, rd.Integrations.ALL)
        return True
    except FileNotFoundError:
        return False


def info_vars(name: str) -> dict:
    f = rd.get_file_path(name, "data.json", rd.Integrations.ALL)
    return json.loads(Path(f).read_text()).get("info", {}) if f else {}


def states(name: str) -> list[str]:
    out = set()
    for base in (stable_dir() / name, INTEGRATIONS / name):
        if base.exists():
            out |= {p.stem for p in base.glob("*.state")}
    return sorted(out)


def profile(name: str, genre: str | None = None) -> dict:
    """Perfil efectivo: genero (curado, --genre o 'platformer') + overrides del juego."""
    cur = _CURATED.get(name, {})
    g = genre or cur.get("genre", "platformer")
    if g not in _GENRES:
        raise SystemExit(f"genero desconocido '{g}'. Opciones: {', '.join(_GENRES)}")
    prof = json.loads(json.dumps(_GENRES[g]))   # copia profunda
    for k in ("combos", "reward", "patience", "end_on_life_loss"):
        if k in cur:
            prof[k] = cur[k]
    prof["genre"] = g
    return prof


def curated() -> dict:
    return _CURATED
