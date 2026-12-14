# snes-rl

**Una IA que aprende sola a jugar juegos de Super Nintendo: PPO + stable-retro + archivo de estados estilo Go-Explore.**

*por **Adrian V.***

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green.svg)](LICENSE)
[![stable-retro](https://img.shields.io/badge/emulador-stable--retro%20(snes9x)-purple.svg)](https://github.com/Farama-Foundation/stable-retro)

[🇬🇧 English](README.md) · 🇲🇽 Español

![Agente jugando Donkey Kong Country, nivel 1, desde el inicio](docs/dkc1_demo.gif)

*El agente después de ~20 minutos de entrenamiento en una sola GPU de escritorio: corre, salta,
junta las letras K-O-N-G y llega cerca del final de Jungle Hijinks.
Nadie le explicó cómo se juega.*

---

## En corto (para todos)

Este programa **aprende a jugar juegos de SNES por prueba y error**, como un chico que agarra el
control por primera vez:

1. **Mira la pantalla.** Ve la misma imagen que verías vos (en gris y más chica).
2. **Aprieta botones.** Al principio, casi al azar.
3. **Recibe premios o castigos.** Puntos por avanzar en el nivel, castigo por morir.
4. **Repite miles de veces**, en **24 consolas emuladas en paralelo**, y de a poco descubre qué
   botones conviene apretar en cada situación.

No tiene reglas escritas a mano del tipo "si viene un enemigo, saltá". Solo sabe *qué es lo bueno*
(avanzar) y *qué es lo malo* (morir). Todo lo demás lo descubre.

Un truco lo acelera mucho: cada vez que el agente llega a una parte nueva del nivel, se **guarda la
partida ahí**. Así, en vez de rejugar todo el nivel después de cada muerte, practica directamente
las partes difíciles, igual que cuando usás un *save state*.

**Resultado en Donkey Kong Country:** en ~20 minutos de entrenamiento, el agente pasó de apretar
botones al azar (~900 px de avance) a recorrer casi todo el nivel 1 (~4,400 px) **arrancando desde
el principio, sin save states**.

---

## Resultados

### Donkey Kong Country (USA, Rev 2 / v1.2): nivel 1 "Jungle Hijinks"

| Política | Evaluación | Avance máximo (x, px) | Resultado |
|---|---|---|---|
| Aleatoria uniforme | desde el inicio | ≈ 900 | muere o se traba temprano |
| PPO con 2M pasos (~20 min) | desde el inicio, sin save states | **4,433** | lo mata un Krusha cerca del final del nivel |
| Frontera de entrenamiento | archivo Go-Explore | 5,120 | punto más lejano alcanzado por algún worker |

**Dinámica del entrenamiento** (TensorBoard; 24 entornos, RTX 4090):

| Pasos | Max-x medio por episodio\* | Recompensa media | Largo medio | Varianza explicada | Entropía | KL aprox. | Clip fraction |
|---|---|---|---|---|---|---|---|
| 0.01M | 1,070 | 45.2 | 333 | −0.03 | 2.30 | 0.0055 | 0.36 |
| 0.8M | 3,560 | 42.8 | 181 | 0.90 | 1.85 | 0.0037 | 0.15 |
| 1.6M | 4,260 | 86.9 | 343 | 0.92 | 1.53 | 0.0044 | 0.19 |
| 2.4M | 4,700 | 98.8 | 429 | 0.94 | 1.37 | 0.0055 | 0.14 |
| 3.2M | 4,660 | 121 | 477 | 0.96 | 1.27 | 0.0065 | 0.18 |

\* La mitad de los episodios de entrenamiento arranca desde save states del archivo, así que esta
columna sobreestima el rendimiento desde cero. El número limpio es la evaluación de arriba.

La función de valor se vuelve predictiva muy rápido (varianza explicada de 0.90 a los 0.8M pasos).
La entropía baja suave desde ln(10) ≈ 2.30, y la KL se mantiene en ~0.005 con `clip=0.1`: las
actualizaciones son conservadoras. El largo y la recompensa de los episodios siguen subiendo cuando
la frontera ya se estabilizó: la política se vuelve más *confiable*, no solo llega más lejos.

**Rendimiento** (Ryzen 9 9950X3D, RTX 4090, WSL2): ~1,490 pasos/s con 24 workers y la política en
GPU (≈ 6,000 frames emulados/s con frame-skip 4). Con 16 workers y todo en CPU: ~450 pasos/s.

---

## Método

### Formulación del MDP

| | |
|---|---|
| **Observación** | 4 frames apilados, gris, 112×128 (`uint8`), max-pool de los 2 últimos frames del emulador en cada paso |
| **Acciones** | `Discrete(n)`: combos de botones por género (DKC1: 10, ej. correr, saltar, salto largo corriendo, rodar, izquierda, abajo) |
| **Paso** | 4 frames del emulador (60 fps → 15 decisiones/s); *sticky actions* con p = 0.25 |
| **Recompensa (plataformas)** | r<sub>t</sub> = α · max(0, x<sub>t</sub> − max<sub>k&lt;t</sub> x<sub>k</sub>) + β · 𝟙[perdió vida], con α = 0.05 y β = −1 |
| **Fin de episodio** | al perder una vida (*episodic life*), o truncado tras 400 pasos sin nuevo max-x |
| **γ / λ** | 0.99 / 0.95 |

Solo paga el avance **nuevo** (el máximo acumulado), así el agente no puede sumar puntos yendo y
viniendo. Terminar el episodio al perder una vida hace que cada muerte sea un evento inmediato y con
crédito claro. Las *sticky actions* rompen el determinismo del emulador: la política tiene que
aprender a *reaccionar* en lugar de memorizar una secuencia exacta de botones.

### Cadena de wrappers

```
RetroEnv (snes9x vía libretro, API Gymnasium)
 └─ Discretizer   perfil de género → combos Discrete(n)
 └─ StickySkip    frame-skip 4, sticky p=0.25, max-pool de los 2 últimos frames
 └─ Reward        progress / native(score) / survive / health / enemy_health / death, según perfil
 └─ StatePool     archivo Go-Explore-lite (abajo)
 └─ Downsample    RGB → gris 112×128
VecFrameStack(4) → SB3 PPO CnnPolicy, 24 × SubprocVecEnv (forkserver)
```

### Política y optimizador

`CnnPolicy` de SB3 (NatureCNN): conv 32×8×8/4 → conv 64×4×4/2 → conv 64×3×3/1 → FC 512, con cabezas
lineales separadas para política y valor, sobre una entrada de 4×112×128. Es un poco más grande que
el 84×84 de Atari porque en SNES los peligros suelen medir pocos píxeles.

| Hiperparámetro PPO | Valor |
|---|---|
| rollout | `n_steps=512` × 24 entornos = 12,288 transiciones |
| minibatch / épocas | 2,048 / 4 |
| learning rate | 2.5·10⁻⁴, decae lineal a 0 |
| clip | 0.1 |
| coef. entropía / valor | 0.01 / 0.5 |

### Archivo de estados Go-Explore-lite

Go-Explore separa *volver* a estados prometedores de *explorar* desde ellos. El emulador permite
volver gratis y con exactitud, gracias a los save states:

1. Cada vez que algún worker cruza un nuevo hito de progreso (cada 256 px de x), se serializa el
   estado del emulador en `state_pool/<juego>/<state>/x<hito>.state`. La escritura es atómica
   (`tmp` + `rename`), así que los 24 procesos comparten el archivo sin conflictos.
2. En cada `reset`, con p = 0.5 el episodio arranca desde un estado al azar entre los **6 hitos más
   lejanos**, en lugar del inicio del nivel. El estado del episodio se reinicia desde ahí (max-x
   acumulado = x actual).
3. **Los videos de evaluación nunca usan el archivo.** Siempre arrancan desde el inicio del nivel,
   sin sticky actions, así que el progreso reportado es honesto.

Esto concentra la experiencia en la frontera (el próximo pozo o enemigo) en lugar de gastar la
mayor parte del cómputo en las primeras pantallas, que son las fáciles.

### Encontrar la señal de progreso automáticamente (`find_progress.py`)

Las integraciones de stable-retro suelen traer solo `lives` y `score`. Para una recompensa densa de
progreso hace falta la posición en el nivel. Un *RAM search* clásico ("qué byte sube cuando camino a
la derecha") en la práctica da muchos falsos positivos: contadores de frames, timers, y la x **en
pantalla** del sprite, que se queda casi fija mientras la cámara scrollea.

En lugar de eso, **medimos el scroll de la cámara en la imagen y buscamos la palabra de RAM que lo
sigue**:

1. Correr a la derecha (saltando cada tanto) durante 300 frames. Para cada par de frames se estima el
   desplazamiento horizontal de una franja del piso con **correlación de fase**: el espectro cruzado
   normalizado R = F₁·F₂\* / |F₁·F₂\*| tiene una FFT inversa con un pico en la traslación
   (`cv2.phaseCorrelate`). Integrando los desplazamientos se obtiene la trayectoria de la cámara c(t).
2. Leer en cada frame todas las palabras de 16 bits little-endian w<sub>j</sub>(t) de los 128 KB de
   WRAM y ordenarlas por correlación de Pearson ρ(w<sub>j</sub>, c). Ordenar por correlación es más
   robusto que por error absoluto, porque la escala medida depende del parallax y de la franja
   elegida.
3. Validar corriendo a la **izquierda** durante 180 frames (lo suficiente para salir de la zona
   muerta de la cámara). Una variable de scroll real tiene que bajar.

En DKC1, el scroll medido en la imagen y `0x7E00BE` correlacionan con **ρ ≥ 0.997** (0.9968–0.9996 según la corrida). También pasan
varios espejos (`0x7E00EF`, `0x7E088B`, `0x7E08A3`: probablemente copias del scroll de capas BG).
Entre los descartados estaba `0x7E0028`, que parecía perfecto al ir a la derecha pero seguía
subiendo al ir a la izquierda (un contador). El ganador se escribe como `x` en
`integrations/<juego>/data.json`, que stable-retro resuelve archivo por archivo antes que su
integración original.

### Perfiles por género

`profiles/genres.json` define combos, pesos de recompensa y fin de episodio por género.
`profiles/games.json` cura juegos con alias y overrides por juego.

| Género | Términos de recompensa | Notas |
|---|---|---|
| platformer | progress 0.05, death −1, patience 400 | default para juegos no curados |
| beatemup | progress 0.03, native(score) 0.01, health −0.05, death −1 | |
| shmup | survive 0.01/paso, native 0.01, death −1 | scroll automático, no necesita variable de progreso |
| fighting | enemy_health +0.1, health −0.1 | sin fin de episodio por vida perdida |
| puzzle | native 1.0 | |

---

## Juegos compatibles

Funciona con cualquiera de las **184 integraciones SNES** de
[stable-retro](https://github.com/Farama-Foundation/stable-retro). Hace falta la revisión exacta de
la ROM; `import_rom.py` la identifica por SHA-1 (y quita la cabecera de copiador).

| Género | Juegos curados |
|---|---|
| Plataformas | **Donkey Kong Country ✅ probado**, DKC 2, DKC 3, Super Mario World (25 save states), Super Castlevania IV, Super Ghouls'n Ghosts, Sparkster, Super Turrican, Plok, Cool Spot, Aero the Acro-Bat 2, Super Adventure Island |
| Beat 'em up | TMNT IV: Turtles in Time, Final Fight, Battletoads in Battlemaniacs |
| Naves | Gradius III, Super R-Type, Axelay, Parodius |
| Peleas | Art of Fighting |
| Puzzle | Tetris Attack |

`uv run list_games.py --all` lista los 184, con el estado de ROM, variable de progreso y save states.

---

## Inicio rápido

Requisitos: Linux o WSL2, Python 3.12, [uv](https://docs.astral.sh/uv/). GPU NVIDIA opcional pero
recomendada.

```bash
git clone https://github.com/advaricorp/snes-rl && cd snes-rl
uv sync
mkdir roms && cp /ruta/a/tu/volcado.sfc roms/     # volcado de un cartucho tuyo

uv run import_rom.py                              # identifica el juego por SHA-1 y lo instala
uv run find_progress.py --game dkc1 --write       # solo si el juego todavía no tiene `x`
uv run record.py --game dkc1 --random             # verificación: x_max tiene que subir
uv run train.py --game dkc1 --name nivel1         # Ctrl+C guarda; --resume continúa
./tb.sh                                           # TensorBoard en http://127.0.0.1:6006
uv run record.py --game dkc1 --model outputs/runs/nivel1/latest.zip
```

Flags útiles: `--state <savestate>` (otros niveles), `--genre <perfil>`, `--envs N`, `--device cpu`,
`--no-explore`. Las variables `SNESRL_ROMS` y `SNESRL_OUTPUTS` cambian dónde se guardan los datos.
Cada 2M pasos se graba un video de evaluación en `outputs/runs/<name>/videos/`.

**Agregar un juego:** `import_rom.py` → `find_progress.py --write` (juegos con scroll) → entrada
opcional en `profiles/games.json` → `record.py --random` → `train.py`.

> ⚠️ Cada worker importa PyTorch (~440 MB de RAM), así que 24 workers usan ~11 GB. No entrenes en
> paralelo con otros trabajos que consuman mucha memoria.

---

## Estructura del repo

```
snesrl/env.py          wrappers: acciones, frame-skip, recompensa, archivo de estados, observación
snesrl/games.py        descubrimiento de juegos, alias y resolución de perfiles
profiles/genres.json   perfiles por género (botones + pesos de recompensa)
profiles/games.json    juegos curados (alias, género, overrides, notas)
integrations/          variables RAM extra (ej. x de DKC1); las ROMs copiadas están en .gitignore
import_rom.py          detecta e instala ROMs por SHA-1
find_progress.py       descubre la variable de progreso (correlación de fase × WRAM)
train.py / record.py   entrenamiento PPO / grabar episodios a mp4
list_games.py          catálogo y estado
```

## Limitaciones y próximos pasos

- Un nivel a la vez. Falta detectar el fin de nivel, un currículum entre niveles y un archivo por
  nivel.
- `find_progress.py` asume scroll horizontal. Las fases verticales necesitan una variable a mano.
- Los jefes, las vagonetas y los niveles de agua de DKC cambian la dinámica: conviene entrenarlos
  por separado.
- Ideas: arrancar imitando partidas humanas grabadas (*behavior cloning*), política recurrente
  (LSTM), recompensa intrínseca RND para fases con recompensa escasa, encoder IMPALA-CNN.

## Legal

Este repositorio **no contiene ni distribuye ROMs**. Usá volcados de cartuchos propios. Donkey Kong
Country, Super Mario World y los demás títulos son marcas de sus respectivos dueños. Es un proyecto
independiente de investigación y aprendizaje, sin afiliación con Nintendo ni con ningún estudio.
Código bajo [licencia MIT](LICENSE).

## Cita

```bibtex
@software{adrianv_snesrl_2026,
  author = {Adrian V.},
  title  = {snes-rl: self-taught agents for Super Nintendo games},
  year   = {2026},
  url    = {https://github.com/advaricorp/snes-rl}
}
```

## Agradecimientos

- [stable-retro](https://github.com/Farama-Foundation/stable-retro) (Farama Foundation), sucesor de Gym Retro de OpenAI
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)
- Ecoffet et al., *Go-Explore: a New Approach for Hard-Exploration Problems* (2019) / *First return, then explore* (Nature, 2021)
- Machado et al., *Revisiting the Arcade Learning Environment* (2018): sticky actions
