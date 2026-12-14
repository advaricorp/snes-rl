#!/usr/bin/env python3
"""Lista los juegos SNES soportados y su estado en esta maquina.

Uso:  uv run list_games.py            # curados (recomendados) + los que ya tienen ROM
      uv run list_games.py --all      # las ~180 integraciones SNES de stable-retro
"""
from __future__ import annotations
import argparse

from snesrl.games import curated, has_rom, info_vars, profile, snes_games, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    cur = curated()
    games = snes_games() if a.all else sorted(set(cur) | {g for g in snes_games() if has_rom(g)})
    print(f"{'juego':52s} {'alias':12s} {'genero':10s} {'estado':12s} ROM  x   states")
    for g in games:
        c = cur.get(g, {})
        prof = profile(g)
        print(f"{g:52s} {c.get('alias', ''):12s} {prof['genre']:10s} {c.get('status', ''):12s} "
              f"{'si ' if has_rom(g) else '-  '}  {'si' if 'x' in info_vars(g) else '- '}  {len(states(g))}")


if __name__ == "__main__":
    main()
