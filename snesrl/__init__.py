"""snes-rl: agentes de aprendizaje por refuerzo (PPO) para juegos de SNES sobre stable-retro."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Carpetas configurables por variable de entorno (por defecto dentro del repo, ignoradas por git)
ROM_DIR = Path(os.environ.get("SNESRL_ROMS", ROOT / "roms"))          # tus ROMs (.sfc/.smc/.zip)
OUT_DIR = Path(os.environ.get("SNESRL_OUTPUTS", ROOT / "outputs"))    # modelos, videos, logs
INTEGRATIONS = ROOT / "integrations"   # integraciones propias: variables RAM extra (x de camara) + ROM
PROFILES = ROOT / "profiles"           # perfiles de genero y de juego (botones, recompensa)
