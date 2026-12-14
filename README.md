# snes-rl — una IA que aprende sola a jugar juegos de Super Nintendo

![Agente jugando Donkey Kong Country — nivel 1, desde el inicio](docs/dkc1_demo.gif)

*El agente después de ~20 minutos de entrenamiento: corre, salta, junta las letras K-O-N-G y llega
cerca del final de Jungle Hijinks. Nadie le enseñó cómo se juega.*

---

## ¿Qué es esto? (sin tecnicismos)

Es un programa que **aprende a jugar videojuegos de SNES por prueba y error**, igual que un chico la
primera vez que agarra el control:

1. **Mira la pantalla.** Recibe la misma imagen que verías vos (en blanco y negro y más chica).
2. **Aprieta botones.** Al principio, casi al azar.
3. **Recibe puntos o castigos.** Gana puntos cada vez que avanza en el nivel y pierde cuando muere.
4. **Repite miles de veces.** Juega en **24 consolas a la vez** (emuladas) y, de a poco, descubre qué
   botones conviene apretar en cada situación para avanzar más y morir menos.

No le programamos ninguna regla del tipo "si viene un enemigo, saltá". **Lo descubre solo.** Lo único
que le decimos es *qué es lo bueno* (avanzar) y *qué es lo malo* (morir).

Un truco que acelera mucho el aprendizaje: cuando el agente llega a una parte nueva del nivel, se
**guarda la partida ahí**. Así, en vez de rejugar todo desde el principio cada vez que muere, practica
directamente las partes difíciles (como cuando vos usás un *save state* en un emulador).

**Resultado con Donkey Kong Country:** en ~20 minutos de entrenamiento en una PC gamer, el agente
pasó de apretar botones al azar (avanza ~900 píxeles) a recorrer casi todo el primer nivel (~4,400
píxeles) **arrancando desde el principio, sin ayudas**.

---

## Resultados

| Juego | Nivel | Entrenamiento | Resultado |
|---|---|---|---|
| Donkey Kong Country (USA v1.2) | 1 — Jungle Hijinks | 2M pasos (~20 min, RTX 4090) | Desde el inicio llega a x≈4,400 (casi el final). Al azar: x≈900. |

Rendimiento medido (Ryzen 9 9950X3D + RTX 4090, WSL2): **~1,450 pasos/s** con 24 emuladores y la red
en GPU; ~450 pasos/s con 16 emuladores todo en CPU.

---

## Juegos compatibles

Funciona con **cualquiera de las ~180 integraciones SNES de
[stable-retro](https://github.com/Farama-Foundation/stable-retro)** (necesitás la ROM de la versión
exacta; `import_rom.py` la detecta sola). Los perfiles por género definen botones y recompensa.

**Recomendados** (`uv run list_games.py`):

| Género | Juegos | Recompensa |
|---|---|---|
| Plataformas | **Donkey Kong Country 1 ✅ probado**, DKC 2, DKC 3, Super Mario World (25 niveles con savestate), Super Castlevania IV, Super Ghouls'n Ghosts, Sparkster, Super Turrican, Plok, Cool Spot, Aero the Acro-Bat 2, Super Adventure Island | Avanzar a la derecha; −1 al morir |
| Beat'em up | TMNT IV: Turtles in Time, Final Fight, Battletoads in Battlemaniacs | Avanzar + puntaje − vida perdida |
| Naves (shmup) | Gradius III, Super R-Type, Axelay, Parodius | Sobrevivir + puntaje |
| Peleas | Art of Fighting | Daño hecho − daño recibido |
| Puzzle | Tetris Attack | Puntaje |

`uv run list_games.py --all` lista las 184. Un juego no curado usa el perfil de plataformas
(o el que le pases con `--genre`).

---

## Cómo funciona (técnico)

**Stack:** [stable-retro](https://github.com/Farama-Foundation/stable-retro) (emulador SNES snes9x vía
libretro, API Gymnasium) + [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) PPO +
PyTorch.

```
RetroEnv (snes9x, 60 fps)
  └─ Discretizer     combos de botones del perfil (10–15 acciones discretas)
  └─ StickySkip      frame-skip 4 + sticky actions p=0.25 + max-pool de 2 frames
  └─ Reward          recompensa por perfil (progress / native / survive / health / death)
  └─ StatePool       "Go-Explore lite": savestates en hitos de X, 50% de resets desde los más lejanos
  └─ Downsample      gris 112×128
VecFrameStack(4) → PPO CnnPolicy (NatureCNN) en GPU, 24 procesos SubprocVecEnv
```

- **Observación:** 4 frames apilados, gris 112×128 (un poco más que el 84×84 de Atari, porque en
  SNES los peligros son chicos).
- **Acciones:** combinaciones de botones por género (ej. plataformas: correr, saltar, salto largo
  corriendo, rodar, izquierda, abajo). El emulador es determinista: las *sticky actions* evitan que el
  agente memorice una secuencia exacta en lugar de aprender a reaccionar.
- **Recompensa de plataformas:** `+0.05` por píxel **nuevo** de X (máximo del episodio, así no gana
  yendo y viniendo), `−1` y fin del episodio al perder una vida, corte a los 400 pasos sin progreso.
- **PPO:** `n_steps=512 × 24 envs`, `batch=2048`, `4 epochs`, `lr 2.5e-4` lineal → 0,
  `clip 0.1`, `ent_coef 0.01`, `γ=0.99`, `λ=0.95`.
- **Go-Explore lite:** cada vez que un agente cruza un hito nuevo de X (cada 256 px) se guarda un
  savestate en disco, compartido entre procesos. La mitad de los episodios arrancan desde uno de los 6
  hitos más lejanos, así se concentra la práctica en la frontera del nivel. Los **videos de evaluación
  arrancan siempre desde el inicio**: miden el progreso real, sin ayudas.

### Encontrar la variable de progreso (`find_progress.py`)

stable-retro trae para la mayoría de los juegos solo `lives` y `score`. Para premiar el avance hace
falta la posición en el nivel. Un *RAM search* clásico ("qué byte sube cuando camino a la derecha")
da falsos positivos: contadores, timers, la X en pantalla que no cambia cuando la cámara scrollea.

Lo que hacemos es **medir el scroll de la cámara en la imagen**:
1. Correr a la derecha 300 frames y, en cada frame, estimar el desplazamiento horizontal con
   **correlación de fase** (`cv2.phaseCorrelate`) sobre una franja del piso.
2. Buscar la palabra de 16 bits de la WRAM con mayor correlación contra esa curva.
3. Confirmar que baja al correr a la izquierda.

En DKC1 da `0x7E00BE` (correlación 0.9998 contra el scroll medido). Se guarda como `x` en
`integrations/<juego>/data.json`, que tiene prioridad sobre la integración original archivo por
archivo.

---

## Instalación y uso

Requisitos: Linux o WSL2, Python 3.12, [uv](https://docs.astral.sh/uv/). GPU NVIDIA opcional
(recomendada).

```bash
git clone <este repo> snes-rl && cd snes-rl
uv sync                                    # instala stable-retro, SB3, PyTorch, etc.
mkdir roms && cp /ruta/a/tu/rom.sfc roms/  # volcado de TU cartucho (.sfc/.smc/.zip)

uv run import_rom.py                       # detecta el juego por SHA-1 y lo instala
uv run find_progress.py --game dkc1 --write  # (si el juego no tiene `x` todavía)
uv run record.py --game dkc1 --random      # verificación: x_max debe subir, video en outputs/
uv run train.py --game dkc1 --name nivel1  # entrenar (Ctrl+C guarda; --resume continúa)
./tb.sh                                    # TensorBoard en http://127.0.0.1:6006
uv run record.py --game dkc1 --model outputs/runs/nivel1/latest.zip
```

- Otros niveles: `--state <savestate>` (ver `list_games.py` o la carpeta de la integración).
- Sin GPU libre: `--device cpu --envs 16`.
- Carpetas configurables: `SNESRL_ROMS` y `SNESRL_OUTPUTS`.
- Cada 2M pasos se graba un video de evaluación en `outputs/runs/<name>/videos/`.

### Agregar un juego

1. `import_rom.py`: tiene que coincidir con una integración de stable-retro.
2. Plataformas o beat'em up: `find_progress.py --game <juego> --write`.
3. Opcional: perfil en `profiles/games.json` (alias, género, combos de botones propios).
4. `record.py --random` para verificar y `train.py` para entrenar.

---

## Estructura

```
snesrl/env.py         wrappers (acciones, frame-skip, recompensa, Go-Explore lite, observación)
snesrl/games.py       descubrimiento de juegos, alias y perfiles
profiles/genres.json  perfiles por género (botones + pesos de recompensa)
profiles/games.json   juegos curados (alias, género, overrides, notas)
integrations/         variables RAM agregadas (ej. x de DKC1). Las ROMs que se copian acá están en .gitignore
import_rom.py         detecta e instala ROMs
find_progress.py      encuentra la variable de progreso (scroll de cámara)
train.py / record.py  entrenamiento PPO / grabar episodios a mp4
list_games.py         catálogo y estado
```

## Limitaciones y próximos pasos

- Entrena **un nivel a la vez**. Falta un currículum entre niveles y detectar el fin de nivel.
- `find_progress.py` solo sirve para scroll horizontal. Para scroll vertical, el progreso se define a mano.
- Jefes, vagonetas y niveles de agua de DKC cambian las reglas: conviene entrenar cada uno por separado.
- Ideas: arrancar imitando partidas humanas grabadas (*behavior cloning*), redes recurrentes y RND
  para exploración.

## Legal

El código está bajo licencia MIT (ver [LICENSE](LICENSE)). Este repo **no incluye ROMs ni las distribuye**. Para usarlo necesitás el volcado de un cartucho
propio. Donkey Kong Country, Super Mario World y el resto de los títulos son marcas de sus dueños.
Este es un proyecto de investigación y aprendizaje, sin afiliación con Nintendo ni con los estudios.

## Créditos

- [stable-retro](https://github.com/Farama-Foundation/stable-retro) (Farama Foundation), sucesor de Gym Retro de OpenAI
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- Ecoffet et al., *Go-Explore* (2019–2021): la idea de volver a estados prometedores
- Schulman et al., *Proximal Policy Optimization* (2017)
