"""Comando único do protocolo do artigo.

Na raiz do projeto:

    python scripts/run_artigo.py

Isto cria results/artigo/runs/<timestamp>/ e percorre as onze etapas.
Não sobrescreve uma execução já gravada. Para continuar uma que parou:

    python scripts/run_artigo.py --resume results/artigo/runs/<timestamp>

Para só o desenho, sem GPU:

    python scripts/run_artigo.py --stages env,manifest,splits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.artigo.pipeline import ALL_STAGES, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocolo PAM50 do artigo, do manifesto às métricas.")
    parser.add_argument("--stages", default=",".join(ALL_STAGES))
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    stages = [item.strip() for item in str(args.stages).split(",") if item.strip()]
    report = run(stages, resume=args.resume)
    print(report["run"])


if __name__ == "__main__":
    main()
