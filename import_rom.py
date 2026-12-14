#!/usr/bin/env python3
"""Importa las ROMs de roms/ (o $SNESRL_ROMS) y detecta solas a que juego corresponden.

- Acepta .sfc / .smc / .zip. Quita la cabecera de copiador de 512 bytes si la tiene.
- Compara el SHA-1 contra las ~180 integraciones SNES de stable-retro.
- Si coincide, la instala en integrations/<juego>/rom.sfc (ignorada por git).

Uso:  uv run import_rom.py
"""
from __future__ import annotations
import hashlib
import sys
import zipfile
from pathlib import Path

import stable_retro.data as rd

from snesrl import INTEGRATIONS, ROM_DIR
from snesrl.games import snes_games


def candidates():
    for p in sorted(ROM_DIR.iterdir()):
        suf = p.suffix.lower()
        if suf in (".sfc", ".smc"):
            yield p.name, p.read_bytes()
        elif suf == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.lower().endswith((".sfc", ".smc")):
                        yield f"{p.name}:{n}", z.read(n)


def strip_header(data: bytes) -> bytes:
    return data[512:] if len(data) % 1024 == 512 else data


def expected_shas() -> dict[str, str]:
    out = {}
    for game in snes_games():
        f = rd.get_file_path(game, "rom.sha", rd.Integrations.STABLE)
        if f:
            for sha in Path(f).read_text().split():
                out[sha.strip().lower()] = game
    return out


def main():
    if not ROM_DIR.exists() or not any(ROM_DIR.iterdir()):
        sys.exit(f"No hay ROMs en {ROM_DIR}. Copia ahi tus .sfc/.smc/.zip.")
    exp = expected_shas()
    ok = 0
    for name, raw in candidates():
        data = strip_header(raw)
        sha = hashlib.sha1(data).hexdigest()
        hdr = " (cabecera .smc removida)" if len(data) != len(raw) else ""
        game = exp.get(sha)
        if game:
            dst = INTEGRATIONS / game
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "rom.sfc").write_bytes(data)
            print(f"OK  {name}{hdr} -> {game}")
            ok += 1
        else:
            print(f"NO  {name}{hdr}  sha1={sha}  (no coincide con ninguna version integrada; "
                  f"probablemente otra revision/region)")
    print(f"\n{ok} ROM(s) instaladas. Siguiente: uv run find_progress.py --game <juego>")


if __name__ == "__main__":
    main()
