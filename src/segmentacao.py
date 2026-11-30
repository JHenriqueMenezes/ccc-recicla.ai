"""Localização do objeto na imagem com processamento de imagem clássico (sem rede neural).

Pipeline: redução para no máximo 400 px, realce de contraste (CLAHE) se a imagem estiver escura,
filtro bilateral, segmentação (GrabCut ou Otsu), abertura e fechamento morfológicos e maior
contorno externo. Do contorno saem as medidas do objeto (área, perímetro, circularidade, solidez,
proporção, inclinação) e, da máscara, as cores dominantes (k-means). As bordas de Canny entram só
nas etapas exibidas. Serve para destacar e descrever o objeto; não participa da classificação.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.filtros import brilho, clahe, cores_dominantes, nitidez

BRILHO_ESCURA = 85
"""Brilho médio (canal L, 0 a 255) abaixo disso: a imagem é realçada com CLAHE antes de segmentar."""
LADO_MAX = 400
LADO_MIN = 8
"""Imagens menores que isso (depois da redução) não são segmentadas."""
MARGEM = 0.05
AREA_MIN = 0.02
VARIACAO_MIN = 2.0
"""Desvio padrão de cor mínimo dentro do retângulo; abaixo disso a região é lisa e não há objeto."""
METODOS = ("grabcut", "otsu")


@dataclass
class Segmentacao:
    mascara: np.ndarray
    """uint8 (0/255) na resolução original."""
    contorno: np.ndarray | None
    """Pontos (N, 1, 2) na resolução original; None se nenhum objeto foi encontrado."""
    bbox: tuple[int, int, int, int] | None
    """(x, y, w, h) na resolução original; None se nenhum objeto foi encontrado."""
    etapas: dict[str, np.ndarray] = field(default_factory=dict)
    """Imagens BGR na resolução reduzida, na ordem do pipeline: "original", "realce", "filtrada",
    "bordas", "mascara_bruta", "mascara", "contorno", "recorte"."""
    tempo_ms: float = 0.0
    medidas: dict = field(default_factory=dict)
    """Sempre: "brilho" e "nitidez". Com objeto: "area" e "perimetro" (px na resolução original),
    "circularidade", "solidez", "proporcao", "angulo" e "cores" ([(BGR, fração)])."""
    realcada: bool = False
    """A imagem estava escura e passou pelo CLAHE antes da segmentação."""


def para_bgr(img: np.ndarray) -> np.ndarray:
    """Converte imagem em tons de cinza ou com canal alfa (8 ou 16 bits) para BGR de 8 bits."""
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    if img.ndim == 2 or img.shape[2] == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _retangulo_reduzido(retangulo: tuple[int, int, int, int] | None, escala: float,
                        w: int, h: int) -> tuple[int, int, int, int]:
    """Escala o retângulo para a imagem reduzida e o limita às bordas dela.

    Sem retângulo, ou se ele cobrir a imagem inteira, usa a imagem com margem de 5% em cada
    lado: o GrabCut precisa de alguns pixels de fundo fora do retângulo.
    """
    if retangulo is not None:
        x, y, rw, rh = (round(v * escala) for v in retangulo)
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        rw, rh = max(1, min(rw, w - x)), max(1, min(rh, h - y))
        if not (x == 0 and y == 0 and rw == w and rh == h):
            return x, y, rw, rh
    mx, my = max(1, round(w * MARGEM)), max(1, round(h * MARGEM))
    return mx, my, w - 2 * mx, h - 2 * my


def _sem_objeto(filtrada: np.ndarray, rect: tuple[int, int, int, int]) -> bool:
    """Imagem minúscula ou retângulo liso (parede, folha em branco): não há o que separar.

    Sem isso, o Otsu acharia um "objeto" do tamanho do retângulo numa imagem em branco.
    """
    h, w = filtrada.shape[:2]
    if min(h, w) < LADO_MIN:
        return True
    x, y, rw, rh = rect
    return float(filtrada[y:y + rh, x:x + rw].reshape(-1, 3).std(axis=0).max()) < VARIACAO_MIN


def _otsu(filtrada: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Limiar de Otsu com a polaridade que deixa a borda da imagem majoritariamente como fundo."""
    cinza = cv2.GaussianBlur(cv2.cvtColor(filtrada, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mascara = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    borda = np.concatenate([mascara[0], mascara[-1], mascara[:, 0], mascara[:, -1]])
    if np.count_nonzero(borda) > borda.size / 2:
        mascara = cv2.bitwise_not(mascara)
    x, y, w, h = rect
    dentro = np.zeros_like(mascara)
    dentro[y:y + h, x:x + w] = 255
    return cv2.bitwise_and(mascara, dentro)


def _grabcut(filtrada: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """GrabCut iniciado pelo retângulo; objeto = pixels marcados como frente certa ou provável."""
    # Com a imagem quase toda de uma cor, o cv2.grabCut pode não terminar (modelo de cores
    # degenerado). Trocar o bit menos significativo de alguns pixels (±1 de intensidade, com
    # semente fixa) evita isso sem mudar o resultado.
    ruido = np.random.default_rng(0).integers(0, 2, filtrada.shape, dtype=np.uint8)
    entrada = np.bitwise_xor(filtrada, ruido)
    m = np.zeros(filtrada.shape[:2], np.uint8)
    fundo, frente = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    # O GrabCut inicia os modelos de cor com o gerador aleatório do OpenCV, que é por thread e
    # guarda o estado entre chamadas: sem semente fixa, o contorno dependeria da ordem das análises
    # e da thread (os itens são segmentados em paralelo).
    cv2.setRNGSeed(0)
    cv2.grabCut(entrada, m, rect, fundo, frente, 3, cv2.GC_INIT_WITH_RECT)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def segmentar(img_bgr: np.ndarray, retangulo: tuple[int, int, int, int] | None = None,
              metodo: str = "grabcut") -> Segmentacao:
    """Localiza o objeto principal. `retangulo` (x, y, w, h) está na resolução original."""
    if metodo not in METODOS:
        raise ValueError(f"método desconhecido: {metodo!r} (use {' ou '.join(METODOS)})")
    inicio = time.perf_counter()
    img = para_bgr(img_bgr)
    h0, w0 = img.shape[:2]

    escala = min(1.0, LADO_MAX / max(h0, w0))
    if escala < 1:
        img_r = cv2.resize(img, (max(1, round(w0 * escala)), max(1, round(h0 * escala))),
                           interpolation=cv2.INTER_AREA)
    else:
        img_r = img.copy()
    h, w = img_r.shape[:2]
    rect = _retangulo_reduzido(retangulo, escala, w, h)

    medidas: dict = {"brilho": brilho(img_r), "nitidez": nitidez(img_r)}
    realcada = medidas["brilho"] < BRILHO_ESCURA
    base = clahe(img_r) if realcada else img_r
    filtrada = cv2.bilateralFilter(base, d=9, sigmaColor=75, sigmaSpace=75)
    if _sem_objeto(filtrada, rect):
        mascara = np.zeros((h, w), np.uint8)
    else:
        mascara = _grabcut(filtrada, rect) if metodo == "grabcut" else _otsu(filtrada, rect)
    bruta = mascara

    elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elem, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, elem, iterations=2)

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    maior = max(contornos, key=cv2.contourArea, default=None)
    if maior is not None and cv2.contourArea(maior) < AREA_MIN * w * h:
        maior = None

    desenho = img_r.copy()
    contorno = bbox = None
    if maior is not None:
        casco = cv2.convexHull(maior)
        retangulo = cv2.minAreaRect(maior)
        cv2.drawContours(desenho, [casco], -1, (255, 200, 0), 1, cv2.LINE_AA)                     # casco: azul
        cv2.drawContours(desenho, [np.int32(cv2.boxPoints(retangulo))], -1, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.drawContours(desenho, [maior], -1, (0, 220, 0), 2)  # verde: aparece em fundo claro e escuro
        contorno = np.round(maior / escala).astype(np.int32)
        contorno[..., 0] = np.clip(contorno[..., 0], 0, w0 - 1)
        contorno[..., 1] = np.clip(contorno[..., 1], 0, h0 - 1)
        bbox = tuple(int(v) for v in cv2.boundingRect(contorno))
        area, perimetro = cv2.contourArea(maior), cv2.arcLength(maior, True)
        (_, _), (rw, rh), angulo = retangulo
        medidas.update(
            area=area / escala ** 2, perimetro=perimetro / escala,
            circularidade=4 * math.pi * area / max(perimetro ** 2, 1e-6),
            solidez=area / max(cv2.contourArea(casco), 1e-6),
            proporcao=max(rw, rh) / max(min(rw, rh), 1e-6), angulo=angulo,
            cores=cores_dominantes(img_r, mascara))

    # Só para mostrar: bordas de Canny com limiares pela mediana do brilho, e o objeto sem fundo.
    cinza = cv2.cvtColor(filtrada, cv2.COLOR_BGR2GRAY)
    mediana = float(np.median(cinza))
    bordas = cv2.Canny(cinza, int(max(0, 0.66 * mediana)), int(min(255, 1.33 * mediana) or 1))
    xadrez = np.where((np.indices((h, w)).sum(axis=0) // 8) % 2 == 0, 205, 235).astype(np.uint8)
    recorte = np.where(mascara[..., None] > 0, img_r, cv2.cvtColor(xadrez, cv2.COLOR_GRAY2BGR))

    mascara_original = (mascara if escala == 1 else
                        cv2.resize(mascara, (w0, h0), interpolation=cv2.INTER_NEAREST))
    cinza_bgr = lambda m: cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)  # noqa: E731
    etapas = {
        "original": img_r,
        "realce": base,
        "filtrada": filtrada,
        "bordas": cinza_bgr(bordas),
        "mascara_bruta": cinza_bgr(bruta),
        "mascara": cinza_bgr(mascara),
        "contorno": desenho,
        "recorte": recorte,
    }
    return Segmentacao(mascara_original, contorno, bbox, etapas,
                       (time.perf_counter() - inicio) * 1000, medidas, realcada)


def segmentar_caixa(img_bgr: np.ndarray, caixa: tuple[int, int, int, int], metodo: str = "grabcut",
                    margem: float = 0.10) -> Segmentacao:
    """Segmenta o objeto dentro de uma caixa (x, y, w, h), por exemplo a de um detector.

    É o uso clássico do GrabCut: o retângulo vem pronto. Trabalha num recorte com margem em volta
    da caixa (mais rápido e com mais detalhe que a imagem inteira); contorno e bbox voltam nas
    coordenadas da imagem original, e a máscara fica nas coordenadas do recorte.
    """
    x, y, w, h = caixa
    mx, my = round(w * margem), round(h * margem)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(img_bgr.shape[1], x + w + mx), min(img_bgr.shape[0], y + h + my)
    seg = segmentar(img_bgr[y0:y1, x0:x1], (x - x0, y - y0, w, h), metodo)
    if seg.contorno is not None:
        seg.contorno = seg.contorno + np.array([x0, y0], np.int32)
        bx, by, bw, bh = seg.bbox
        seg.bbox = (bx + x0, by + y0, bw, bh)
    return seg
