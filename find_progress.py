#!/usr/bin/env python3
"""Encuentra en la RAM la variable de PROGRESO de un juego de scroll horizontal (scroll X de
la camara) y la agrega como `x` a integrations/<juego>/data.json.

Por que asi: buscar "la X del personaje" con un RAM search clasico da muchos falsos
positivos (contadores, timers, la X en pantalla que no cambia al scrollear). En cambio el
scroll de la camara se puede MEDIR en la imagen: se compara cada frame con el anterior
(correlacion de fase sobre una franja del piso) y se acumula el desplazamiento. Despues se
busca la palabra de 16 bits de la RAM que mejor sigue esa curva, y se confirma que baja al
caminar a la izquierda. En DKC1 dio 0x7E00BE con correlacion 0.9998.

Uso:
  uv run find_progress.py --game dkc1 [--state X] [--buttons RIGHT,Y] [--band 0.70,0.95] [--write]
"""
from __future__ import annotations
import argparse
import json

import cv2
import numpy as np
import stable_retro
import stable_retro.data as rd

from snesrl import INTEGRATIONS
from snesrl.games import resolve

WRAM_BASE = 0x7E0000   # direccion SNES de la WRAM en data.json de stable-retro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="dkc1")
    ap.add_argument("--state", default=None)
    ap.add_argument("--buttons", default="RIGHT,Y", help="botones para avanzar (correr a la derecha)")
    ap.add_argument("--jump", default="B", help="boton de salto (se alterna para no trabarse)")
    ap.add_argument("--band", default="0.70,0.95", help="franja vertical (fraccion) usada para medir el scroll")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--write", action="store_true", help="guardar el ganador como `x` en la integracion")
    a = ap.parse_args()

    name = resolve(a.game)
    kw = {"inttype": rd.Integrations.ALL}
    if a.state:
        kw["state"] = a.state
    env = stable_retro.make(name, **kw)
    obs, _ = env.reset()
    btn = env.unwrapped.buttons
    press = lambda bs: np.array([1 if b in bs else 0 for b in btn], dtype=np.int8)
    fwd = a.buttons.split(",")
    y0, y1 = (int(float(f) * obs.shape[0]) for f in a.band.split(","))
    gray = lambda o: cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)[y0:y1].astype(np.float32)

    for _ in range(60):
        obs, *_ = env.step(press([]))
    prev, cam, cams, rams = gray(obs), 0.0, [], []
    for i in range(a.frames):
        bs = fwd + ([a.jump] if (i // 40) % 4 == 0 else [])
        obs, *_ = env.step(press(bs))
        g = gray(obs)
        (dx, _), _ = cv2.phaseCorrelate(prev, g)
        cam -= dx
        prev = g
        cams.append(cam)
        rams.append(env.get_ram().copy())
    C = np.array(cams)
    print(f"scroll de camara medido en la imagen: {C[-1]:.0f} px en {a.frames} frames")
    if abs(C[-1]) < 64:
        raise SystemExit("La camara casi no se movio: juego sin scroll horizontal, o el savestate "
                         "no arranca controlable. Proba otro --state o --buttons.")

    R = np.array(rams).astype(np.int32)
    W = R[:, :-1] | (R[:, 1:] << 8)                  # palabras 16-bit LE en todo offset
    cands = []
    for j in range(W.shape[1]):
        w = W[:, j] - W[0, j]
        if np.ptp(w) < 32:
            continue
        c = np.corrcoef(w, C)[0, 1]
        if np.isfinite(c) and c > 0.98:
            cands.append((abs(w[-1] - C[-1]), -c, j))
    # ordenar por correlacion (forma de la curva); el error absoluto depende de la escala
    # medida en la imagen (parallax, franja elegida) y no es confiable para rankear
    cands.sort(key=lambda t: (round(t[1], 3), t[0]))
    if not cands:
        raise SystemExit("Ningun valor de RAM sigue al scroll. Ajusta --band a una franja con fondo detallado.")

    # confirmacion: caminando a la izquierda el valor debe BAJAR
    def word(j):
        r = env.get_ram()
        return int(r[j]) | (int(r[j + 1]) << 8)
    before = {j: word(j) for _, _, j in cands[:20]}
    # correr a la izquierda bastante: la camara tiene zona muerta antes de retroceder
    back = [b if b != "RIGHT" else "LEFT" for b in fwd]
    for _ in range(180):
        env.step(press(back))
    good = [(e, c, j) for e, c, j in cands[:20] if word(j) < before[j]]
    print("candidatos (offset, direccion SNES, error vs imagen, correlacion):")
    for e, c, j in (good or cands)[:8]:
        print(f"  0x{j:05X}  addr={WRAM_BASE + j}  err={e:.0f}px  corr={-c:.4f}")
    if not good:
        raise SystemExit("Ningun candidato bajo al ir a la izquierda: revisar a mano con record.py --random.")
    best = good[0][2]
    print(f"\nGanador: 0x{WRAM_BASE + best:06X} (addr {WRAM_BASE + best})")

    if a.write:
        dst = INTEGRATIONS / name
        dst.mkdir(parents=True, exist_ok=True)
        f = dst / "data.json"
        src = f if f.exists() else rd.get_file_path(name, "data.json", rd.Integrations.STABLE)
        data = json.loads(open(src).read())
        data["info"]["x"] = {"address": WRAM_BASE + best, "type": "<u2"}
        f.write_text(json.dumps(data, indent=2))
        print(f"Escrito {f}. Verifica: uv run record.py --game {a.game} --random")


if __name__ == "__main__":
    main()
