"""Testa src/segmentacao.py numa pasta de fotos e salva um mosaico com as etapas de cada uma.

Uso:
    python scripts/testar_segmentacao.py pasta_com_fotos/
    python scripts/testar_segmentacao.py pasta/ --metodo otsu --centro 1.0

Os mosaicos (original | filtrada | máscara | contorno) vão para outputs/segmentacao/<nome>.jpg.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.segmentacao import METODOS, segmentar  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FAIXA = 30


def retangulo_central(img: np.ndarray, frac: float) -> tuple[int, int, int, int] | None:
    """Retângulo (x, y, w, h) da fração central; None para a imagem inteira."""
    if frac >= 1:
        return None
    h, w = img.shape[:2]
    cw, ch = int(w * frac), int(h * frac)
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def mosaico(etapas: dict[str, np.ndarray]) -> np.ndarray:
    """Junta as etapas lado a lado, com o nome de cada uma numa faixa acima."""
    paineis = []
    for nome, img in etapas.items():
        faixa = np.zeros((FAIXA, img.shape[1], 3), np.uint8)
        cv2.putText(faixa, nome, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        paineis.append(cv2.vconcat([faixa, img]))
    return cv2.hconcat(paineis)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("entradas", nargs="+", type=Path)
    p.add_argument("--metodo", choices=METODOS, default="grabcut")
    p.add_argument("--centro", type=float, default=0.6, help="Fração central usada como retângulo (1.0 = imagem inteira)")
    p.add_argument("--saida", type=Path, default=RAIZ / "outputs" / "segmentacao")
    a = p.parse_args()

    arquivos = []
    for e in a.entradas:
        arquivos += sorted(f for f in e.rglob("*") if f.suffix.lower() in EXT) if e.is_dir() else [e]
    if not arquivos:
        p.error("nenhuma imagem encontrada")
    a.saida.mkdir(parents=True, exist_ok=True)

    tempos = []
    for f in arquivos:
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"{f.name}: não consegui ler")
            continue
        seg = segmentar(img, retangulo_central(img, a.centro), a.metodo)
        tempos.append(seg.tempo_ms)
        ok, buf = cv2.imencode(".jpg", mosaico(seg.etapas))
        if ok:
            buf.tofile(str(a.saida / f"{f.stem}.jpg"))
        achou = "objeto encontrado" if seg.contorno is not None else "nenhum objeto"
        print(f"{f.name}: {achou}  {seg.tempo_ms:.1f} ms")

    if tempos:
        print(f"\ntempo médio: {sum(tempos) / len(tempos):.1f} ms ({len(tempos)} imagens)")
    print(f"mosaicos em {a.saida}")


if __name__ == "__main__":
    main()
