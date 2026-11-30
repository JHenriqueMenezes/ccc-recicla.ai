"""Técnicas clássicas de processamento de imagens para o Laboratório de PDI do app.

Cada técnica recebe uma imagem BGR de 8 bits e um dicionário de parâmetros e devolve
(resultado, informação): o resultado é BGR ou em tons de cinza, e a informação é um texto curto
com algum valor calculado (ex.: o limiar que o Otsu escolheu), ou "".

As que o app usa na análise dizem onde, na descrição.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np


@dataclass
class Parametro:
    chave: str
    rotulo: str
    minimo: float
    maximo: float
    padrao: float
    passo: float = 1.0
    impar: bool = False
    """Arredonda para o ímpar mais próximo (tamanhos de janela)."""

    def ajustar(self, valor: float) -> float:
        v = round(valor / self.passo) * self.passo
        v = min(max(v, self.minimo), self.maximo)
        if self.impar:
            v = int(v) | 1
        return v


@dataclass
class Tecnica:
    nome: str
    grupo: str
    descricao: str
    aplicar: Callable[[np.ndarray, dict], tuple[np.ndarray, str]]
    params: list[Parametro] = field(default_factory=list)


def cinza(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def binaria_otsu(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Otsu sobre a imagem suavizada, com o objeto em branco (a borda da imagem vira fundo)."""
    t, m = cv2.threshold(cv2.GaussianBlur(cinza(img), (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    borda = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    if np.count_nonzero(borda) > borda.size / 2:
        m = cv2.bitwise_not(m)
    return m, t


def nitidez(img: np.ndarray) -> float:
    """Variância do Laplaciano em até 400 px: baixa em fotos tremidas ou desfocadas."""
    g = cinza(img)
    escala = min(1.0, 400 / max(g.shape[:2]))
    if escala < 1:
        g = cv2.resize(g, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def brilho(img: np.ndarray) -> float:
    """Média do canal L (CIELAB), de 0 a 255."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].mean()) if img.ndim == 3 else float(img.mean())


def clahe(img: np.ndarray, clip: float = 2.0, grade: int = 8) -> np.ndarray:
    """CLAHE só no canal L (CIELAB), para realçar o contraste sem mudar as cores."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grade, grade)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def cores_dominantes(img: np.ndarray, mascara: np.ndarray | None = None, k: int = 3,
                     amostras: int = 3000) -> list[tuple[tuple[int, int, int], float]]:
    """K-means nas cores (dentro da máscara, se houver): [(cor BGR, fração)], da mais comum à menos."""
    px = img.reshape(-1, 3) if mascara is None else img[mascara > 0]
    if len(px) < k:
        return []
    if len(px) > amostras:
        px = px[np.random.default_rng(0).choice(len(px), amostras, replace=False)]
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, rotulos, centros = cv2.kmeans(px.astype(np.float32), k, None, criterio, 3, cv2.KMEANS_PP_CENTERS)
    contagem = np.bincount(rotulos.ravel(), minlength=k) / len(rotulos)
    ordem = np.argsort(-contagem)
    return [(tuple(int(c) for c in centros[i]), float(contagem[i])) for i in ordem]


# Técnicas ----------------------------------------------------------------------------------------

def _gaussiano(img, p):
    return cv2.GaussianBlur(img, (int(p["k"]), int(p["k"])), p["sigma"]), ""


def _mediana(img, p):
    return cv2.medianBlur(img, int(p["k"])), ""


def _bilateral(img, p):
    return cv2.bilateralFilter(img, int(p["d"]), p["cor"], p["espaco"]), ""


def _equalizacao(img, p):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), ""


def _clahe(img, p):
    return clahe(img, p["clip"], int(p["grade"])), ""


def _gama(img, p):
    lut = np.clip(((np.arange(256) / 255.0) ** p["gama"]) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), f"LUT: 128 vira {lut[128]}"


def _nitidez(img, p):
    borrada = cv2.GaussianBlur(img, (int(p["raio"]), int(p["raio"])), 0)
    return cv2.addWeighted(img, 1 + p["forca"], borrada, -p["forca"], 0), ""


def _sobel(img, p):
    g = cinza(img)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=int(p["k"]))
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=int(p["k"]))
    return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), ""


def _laplaciano(img, p):
    lap = cv2.Laplacian(cv2.GaussianBlur(cinza(img), (3, 3), 0), cv2.CV_32F, ksize=int(p["k"]))
    return cv2.convertScaleAbs(lap, alpha=255 / max(1.0, float(np.abs(lap).max()))), f"nitidez (variância): {nitidez(img):.0f}"


def _canny(img, p):
    bordas = cv2.Canny(cv2.GaussianBlur(cinza(img), (5, 5), 0), p["baixo"], p["alto"])
    return bordas, f"{np.count_nonzero(bordas) / bordas.size:.1%} dos pixels são borda"


def _limiar(img, p):
    _, m = cv2.threshold(cinza(img), p["t"], 255, cv2.THRESH_BINARY)
    return m, ""


def _otsu(img, p):
    m, t = binaria_otsu(img)
    return m, f"Otsu escolheu o limiar {t:.0f}"


def _adaptativo(img, p):
    m = cv2.adaptiveThreshold(cinza(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                              int(p["bloco"]), p["c"])
    return m, ""


def _kmeans(img, p):
    px = img.reshape(-1, 3).astype(np.float32)
    k = min(int(p["k"]), len(px))  # imagem minúscula: não dá para ter mais cores que pixels
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    cv2.setRNGSeed(0)
    _, rotulos, centros = cv2.kmeans(px, k, None, criterio, 1, cv2.KMEANS_PP_CENTERS)
    return centros.astype(np.uint8)[rotulos.ravel()].reshape(img.shape), f"{k} cores"


def _hsv(img, p):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h0, h1 = int(p["h0"]), int(p["h1"])
    if h0 <= h1:
        m = cv2.inRange(hsv, (h0, int(p["s"]), 40), (h1, 255, 255))
    else:  # faixa que passa pelo vermelho (ex.: 170 a 10)
        m = cv2.inRange(hsv, (h0, int(p["s"]), 40), (179, 255, 255)) | cv2.inRange(hsv, (0, int(p["s"]), 40), (h1, 255, 255))
    fundo = (img * 0.2).astype(np.uint8)
    return np.where(m[..., None] > 0, img, fundo), f"{np.count_nonzero(m) / m.size:.1%} da imagem na faixa"


def _morfologia(op):
    def aplicar(img, p):
        m, _ = binaria_otsu(img)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(p["k"]), int(p["k"])))
        return cv2.morphologyEx(m, op, elem, iterations=int(p["it"])), ""
    return aplicar


def _contornos(img, p):
    m, _ = binaria_otsu(img)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = [c for c in contornos if cv2.contourArea(c) >= p["area"] / 100 * m.size]
    saida = img.copy()
    esp = max(1, round(max(img.shape[:2]) / 250))
    for c in contornos:
        cv2.drawContours(saida, [cv2.convexHull(c)], -1, (255, 200, 0), esp, cv2.LINE_AA)
        cv2.drawContours(saida, [np.int32(cv2.boxPoints(cv2.minAreaRect(c)))], -1, (0, 220, 255), esp, cv2.LINE_AA)
        cv2.drawContours(saida, [c], -1, (0, 220, 0), esp + 1, cv2.LINE_AA)
    return saida, f"{len(contornos)} contorno(s): verde = contorno, azul = casco convexo, amarelo = retângulo mínimo"


def _distancia(img, p):
    m, _ = binaria_otsu(img)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return cv2.applyColorMap(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO), \
        f"maior distância até o fundo: {d.max():.0f} px"


def _espectro_log(g: np.ndarray) -> np.ndarray:
    f = np.fft.fftshift(np.fft.fft2(g.astype(np.float32)))
    return np.log1p(np.abs(f)), f


def _fourier(img, p):
    mag, _ = _espectro_log(cinza(img))
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), \
        "centro = baixas frequências (regiões lisas); bordas do espectro = detalhes finos"


def _filtro_frequencia(passa_alta: bool):
    def aplicar(img, p):
        g = cinza(img)
        _, f = _espectro_log(g)
        h, w = g.shape
        y, x = np.ogrid[:h, :w]
        d2 = (y - h / 2) ** 2 + (x - w / 2) ** 2
        mascara = np.exp(-d2 / (2 * p["d0"] ** 2))  # gaussiana centrada: passa-baixa
        if passa_alta:
            mascara = 1 - mascara
        volta = np.abs(np.fft.ifft2(np.fft.ifftshift(f * mascara)))
        return cv2.normalize(volta, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), \
            f"corte D0 = {p['d0']:.0f} (raio, em frequências, da gaussiana)"
    return aplicar


def _canais(img, p):
    espaco = int(p["espaco"])
    conv, nomes = [(cv2.COLOR_BGR2HSV, "HSV"), (cv2.COLOR_BGR2LAB, "LAB"), (cv2.COLOR_BGR2YCrCb, "YCrCb")][espaco]
    paineis = []
    for i, canal in enumerate(cv2.split(cv2.cvtColor(img, conv))):
        c = cv2.normalize(canal, None, 0, 255, cv2.NORM_MINMAX)
        c = cv2.applyColorMap(c, cv2.COLORMAP_HSV) if nomes == "HSV" and i == 0 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        rotulo = {"HSV": "HSV", "LAB": "LAB", "YCrCb": ("Y", "Cr", "Cb")}[nomes]
        texto = rotulo[i] if isinstance(rotulo, tuple) else rotulo[i]
        cv2.putText(c, texto, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(c, texto, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        paineis.append(c)
    return cv2.hconcat(paineis), f"espaço {nomes}: um canal por painel (0 = HSV, 1 = LAB, 2 = YCrCb)"


def _watershed(img, p):
    m, _ = binaria_otsu(img)
    elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, elem, iterations=2)
    fundo_certo = cv2.dilate(m, elem, iterations=3)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    # Sementes: máximos locais da distância (um por objeto redondo), acima de uma fração do pico.
    janela = max(3, int(min(m.shape[:2]) * p["janela"] / 100) | 1)
    picos = (dist >= cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (janela, janela)))) & (
        dist > p["frac"] * max(float(dist.max()), 1e-6))
    frente_certa = cv2.dilate(picos.astype(np.uint8) * 255, elem, iterations=2)
    desconhecido = cv2.subtract(fundo_certo, frente_certa)
    n, marcadores = cv2.connectedComponents(frente_certa)
    marcadores = marcadores + 1
    marcadores[desconhecido == 255] = 0
    marcadores = cv2.watershed(img.copy(), marcadores)
    saida = img.copy()
    cores = cv2.applyColorMap(np.uint8(np.linspace(0, 255, max(n, 2))), cv2.COLORMAP_JET).reshape(-1, 3)
    regioes = marcadores > 1
    saida[regioes] = (0.5 * saida[regioes] + 0.5 * cores[(marcadores[regioes] - 2) % len(cores)]).astype(np.uint8)
    saida[marcadores == -1] = (0, 0, 255)
    return saida, f"{n - 1} objeto(s) separados; vermelho = linhas de divisão (bacias)"


def _shi_tomasi(img, p):
    pontos = cv2.goodFeaturesToTrack(cinza(img), int(p["n"]), p["q"], int(p["dist"]))
    saida = img.copy()
    for x, y in (pontos.reshape(-1, 2) if pontos is not None else []):
        cv2.circle(saida, (int(x), int(y)), 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(saida, (int(x), int(y)), 5, (0, 0, 0), 1, cv2.LINE_AA)
    return saida, f"{0 if pontos is None else len(pontos)} cantos (menor autovalor da matriz de estrutura)"


def _harris(img, p):
    r = cv2.cornerHarris(np.float32(cinza(img)), 2, 3, p["k"])
    saida = img.copy()
    cantos = r > p["limiar"] / 100 * r.max()
    saida[cv2.dilate(cantos.astype(np.uint8), None) > 0] = (0, 0, 255)
    return saida, f"{int(cantos.sum())} pixels de canto (resposta R = det − k·traço²)"


def _orb(img, p):
    if min(img.shape[:2]) < 64:  # a pirâmide de escalas do ORB não cabe numa imagem minúscula
        return img.copy(), "imagem pequena demais para o ORB (mínimo 64 px)"
    orb = cv2.ORB_create(nfeatures=int(p["n"]))
    pontos = orb.detect(cinza(img), None)
    saida = cv2.drawKeypoints(img, pontos, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return saida, f"{len(pontos)} pontos ORB (FAST + orientação; o círculo mostra escala e ângulo)"


def _hough_circulos(img, p):
    g = cv2.medianBlur(cinza(img), 5)
    lado = min(g.shape[:2])
    circulos = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=lado * p["dist"] / 100, param1=100,
                                param2=p["votos"], minRadius=int(lado * 0.03), maxRadius=int(lado * 0.5))
    saida = img.copy()
    for x, y, r in (np.round(circulos[0]).astype(int) if circulos is not None else []):
        cv2.circle(saida, (x, y), r, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(saida, (x, y), 2, (0, 0, 255), 3)
    return saida, f"{0 if circulos is None else len(circulos[0])} círculo(s) (votos no espaço centro × raio)"


def _hough_retas(img, p):
    bordas = cv2.Canny(cv2.GaussianBlur(cinza(img), (5, 5), 0), 50, 150)
    retas = cv2.HoughLinesP(bordas, 1, np.pi / 180, int(p["votos"]), minLineLength=p["comp"], maxLineGap=10)
    saida = img.copy()
    for x0, y0, x1, y1 in (retas.reshape(-1, 4) if retas is not None else []):
        cv2.line(saida, (x0, y0), (x1, y1), (0, 0, 255), 2, cv2.LINE_AA)
    return saida, f"{0 if retas is None else len(retas)} segmento(s) de reta sobre as bordas de Canny"


class FluxoOptico:
    """Lucas-Kanade piramidal sobre cantos de Shi-Tomasi, entre quadros seguidos da câmera.

    Guarda o quadro anterior e os pontos; desenha o rastro do movimento, que some aos poucos."""

    def __init__(self):
        self.anterior = self.pontos = self.rastro = None

    def __call__(self, img, p):
        g = cinza(img)
        if self.anterior is None or self.anterior.shape != g.shape:
            self.anterior, self.pontos, self.rastro = g, None, np.zeros_like(img)
        if self.pontos is None or len(self.pontos) < 15:
            self.pontos = cv2.goodFeaturesToTrack(g, 150, 0.01, 8)
            self.anterior = g
            return img.copy(), "cantos detectados; mexa o objeto na frente da câmera para ver o fluxo"
        novos, status, _ = cv2.calcOpticalFlowPyrLK(self.anterior, g, self.pontos, None, winSize=(21, 21), maxLevel=3)
        bons = status.ravel() == 1
        velhos, novos = self.pontos[bons].reshape(-1, 2), novos[bons].reshape(-1, 2)
        self.rastro = (self.rastro * p["memoria"]).astype(np.uint8)
        deslocamento = np.linalg.norm(novos - velhos, axis=1) if len(novos) else np.zeros(0)
        for (x0, y0), (x1, y1), d in zip(velhos, novos, deslocamento):
            if d > 0.5:
                cv2.line(self.rastro, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2, cv2.LINE_AA)
        saida = cv2.add(img, self.rastro)
        for x, y in novos:
            cv2.circle(saida, (int(x), int(y)), 3, (0, 0, 255), -1)
        self.anterior, self.pontos = g, novos.reshape(-1, 1, 2)
        movendo = int((deslocamento > 1).sum())
        return saida, f"{len(novos)} pontos rastreados, {movendo} em movimento (com a câmera ou um vídeo)"


def _realce_auto(img: np.ndarray) -> np.ndarray:
    """Corrige só o que precisa: clareia e realça o contraste se estiver escura, aumenta a
    nitidez se estiver borrada."""
    if brilho(img) < 90:
        img = clahe(_gama(img, {"gama": 0.75})[0], 2.0)
    if nitidez(img) < 120:
        img = _nitidez(img, {"forca": 0.8, "raio": 5})[0]
    return img


def _cores_vivas(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.35)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


PRESETS: dict[str, tuple[Callable[[np.ndarray], np.ndarray] | None, str]] = {
    "Nenhum": (None, "A imagem entra como veio."),
    "Automático": (_realce_auto, "Clareia e realça o contraste se a imagem estiver escura (brilho < 90) e "
                                 "aumenta a nitidez se estiver borrada (variância do Laplaciano < 120)."),
    "Mais nitidez": (lambda i: _nitidez(i, {"forca": 1.0, "raio": 5})[0],
                     "Unsharp mask: soma à imagem a diferença entre ela e uma versão borrada."),
    "Mais claridade": (lambda i: clahe(i, 2.5, 8), "CLAHE no canal L: realça o contraste local sem mudar as cores."),
    "Clarear": (lambda i: _gama(i, {"gama": 0.7})[0], "Correção gama 0,7 (LUT): clareia os tons médios e escuros."),
    "Escurecer": (lambda i: _gama(i, {"gama": 1.4})[0], "Correção gama 1,4 (LUT): escurece, útil com a foto estourada."),
    "Reduzir ruído": (lambda i: cv2.bilateralFilter(i, 7, 50, 50),
                      "Filtro bilateral: tira o granulado (câmera no escuro) sem borrar as bordas."),
    "Cores mais vivas": (_cores_vivas, "Aumenta 35% a saturação (canal S do HSV)."),
}
"""Filtros de entrada do app: aplicados à foto ou a cada quadro da câmera antes da análise."""


def aplicar_preset(nome: str, img: np.ndarray) -> np.ndarray:
    funcao = PRESETS.get(nome, (None, ""))[0]
    return img if funcao is None else funcao(img)


def adicionar_ruido(img: np.ndarray, tipo: str, intensidade: float) -> np.ndarray:
    """Ruído com semente fixa (não "pisca" ao mexer nos parâmetros): "gaussiano" (desvio padrão
    = intensidade) ou "sal e pimenta" (fração de pixels = intensidade / 100)."""
    if tipo == "nenhum" or intensidade <= 0:
        return img
    rng = np.random.default_rng(0)
    if tipo == "gaussiano":
        return np.clip(img.astype(np.float32) + rng.normal(0, intensidade, img.shape), 0, 255).astype(np.uint8)
    saida = img.copy()
    sorteio = rng.random(img.shape[:2])
    frac = intensidade / 100
    saida[sorteio < frac / 2] = 0
    saida[sorteio > 1 - frac / 2] = 255
    return saida


K = Parametro("k", "Janela (px)", 1, 31, 7, 2, impar=True)
TECNICAS: list[Tecnica] = [
    Tecnica("Filtro gaussiano", "Suavização",
            "Média ponderada da vizinhança, com pesos de uma gaussiana. Remove ruído fino, mas borra as "
            "bordas. O app usa antes do limiar de Otsu.", _gaussiano,
            [K, Parametro("sigma", "Sigma (0 = automático)", 0, 10, 0, 0.5)]),
    Tecnica("Filtro de mediana", "Suavização",
            "Troca cada pixel pela mediana da vizinhança. Ótimo contra ruído sal e pimenta e preserva "
            "bordas melhor que o gaussiano.", _mediana, [Parametro("k", "Janela (px)", 1, 31, 5, 2, impar=True)]),
    Tecnica("Filtro bilateral", "Suavização",
            "Pesa a distância e a diferença de cor: suaviza texturas sem borrar as bordas. É o primeiro "
            "passo da segmentação do app.", _bilateral,
            [Parametro("d", "Diâmetro (px)", 1, 25, 9), Parametro("cor", "Sigma de cor", 1, 200, 75),
             Parametro("espaco", "Sigma de espaço", 1, 200, 75)]),
    Tecnica("Equalização de histograma", "Realce",
            "Espalha os níveis de brilho (canal Y) por toda a faixa de 0 a 255: aumenta o contraste "
            "global.", _equalizacao),
    Tecnica("CLAHE", "Realce",
            "Equalização adaptativa por blocos, com limite de contraste, no canal L. Realça sombras sem "
            "estourar o resto. O app usa na segmentação quando a imagem está escura.", _clahe,
            [Parametro("clip", "Limite de contraste", 1, 10, 2, 0.5), Parametro("grade", "Blocos por lado", 2, 16, 8)]),
    Tecnica("Correção gama", "Realce",
            "Clareia (gama < 1) ou escurece (gama > 1) os tons médios com uma tabela de consulta (LUT).",
            _gama, [Parametro("gama", "Gama", 0.2, 3.0, 0.6, 0.1)]),
    Tecnica("Nitidez (unsharp mask)", "Realce",
            "Soma à imagem a diferença entre ela e uma versão borrada: realça bordas e detalhes.", _nitidez,
            [Parametro("forca", "Força", 0, 3, 1, 0.1), Parametro("raio", "Raio (px)", 1, 15, 5, 2, impar=True)]),
    Tecnica("Sobel", "Bordas",
            "Primeira derivada em x e em y; a imagem mostra a magnitude do gradiente.", _sobel,
            [Parametro("k", "Janela", 1, 7, 3, 2, impar=True)]),
    Tecnica("Laplaciano", "Bordas",
            "Segunda derivada: responde a bordas em qualquer direção. O app usa a variância dele para "
            "medir a nitidez e avisar quando a foto está tremida.", _laplaciano,
            [Parametro("k", "Janela", 1, 7, 3, 2, impar=True)]),
    Tecnica("Canny", "Bordas",
            "Gradiente, supressão de não máximos e histerese com dois limiares: bordas finas e "
            "contínuas. Aparece nas etapas da segmentação do app.", _canny,
            [Parametro("baixo", "Limiar baixo", 0, 255, 50), Parametro("alto", "Limiar alto", 0, 255, 150)]),
    Tecnica("Espectro de Fourier", "Frequência",
            "Magnitude da transformada de Fourier 2D (escala log, com as baixas frequências no "
            "centro). Texturas e bordas aparecem longe do centro.", _fourier),
    Tecnica("Passa-baixa gaussiano", "Frequência",
            "Multiplica o espectro por uma gaussiana centrada e volta ao espaço: guarda as "
            "variações lentas e borra os detalhes. É o filtro gaussiano visto na frequência.",
            _filtro_frequencia(False), [Parametro("d0", "Corte D0", 2, 120, 25)]),
    Tecnica("Passa-alta gaussiano", "Frequência",
            "O complemento do passa-baixa: tira as regiões lisas e deixa bordas e texturas.",
            _filtro_frequencia(True), [Parametro("d0", "Corte D0", 2, 120, 15)]),
    Tecnica("Limiar fixo", "Segmentação", "Branco acima do limiar, preto abaixo.", _limiar,
            [Parametro("t", "Limiar", 0, 255, 127)]),
    Tecnica("Limiar de Otsu", "Segmentação",
            "Escolhe sozinho o limiar que melhor separa os dois picos do histograma. É um dos métodos "
            "de segmentação do app (o outro é o GrabCut).", _otsu),
    Tecnica("Limiar adaptativo", "Segmentação",
            "Um limiar para cada pixel, pela média gaussiana da vizinhança: funciona com iluminação "
            "desigual.", _adaptativo,
            [Parametro("bloco", "Vizinhança (px)", 3, 101, 31, 2, impar=True), Parametro("c", "Constante C", -20, 20, 5)]),
    Tecnica("K-means de cores", "Segmentação",
            "Agrupa os pixels em K cores. O app usa para achar a cor dominante do objeto.", _kmeans,
            [Parametro("k", "K (cores)", 2, 8, 4)]),
    Tecnica("Canais de cor", "Cor",
            "Separa a imagem nos canais de outro espaço de cor. No HSV, a matiz (H, colorida) quase "
            "não muda com a iluminação; no LAB, o L é o brilho e A e B são a cor.", _canais,
            [Parametro("espaco", "Espaço (0 HSV, 1 LAB, 2 YCrCb)", 0, 2, 0)]),
    Tecnica("Faixa de cor (HSV)", "Cor",
            "Seleciona os pixels por matiz (H) e saturação (S). Ex.: H 35 a 85 pega verde (folhas); "
            "H 5 a 25, laranja (cascas).", _hsv,
            [Parametro("h0", "Matiz mínima", 0, 179, 35), Parametro("h1", "Matiz máxima", 0, 179, 85),
             Parametro("s", "Saturação mínima", 0, 255, 60)]),
    Tecnica("Erosão", "Morfologia", "Sobre a máscara de Otsu: encolhe o branco e some com pontos soltos.",
            _morfologia(cv2.MORPH_ERODE), [K, Parametro("it", "Iterações", 1, 5, 1)]),
    Tecnica("Dilatação", "Morfologia", "Sobre a máscara de Otsu: expande o branco e fecha buracos pequenos.",
            _morfologia(cv2.MORPH_DILATE), [K, Parametro("it", "Iterações", 1, 5, 1)]),
    Tecnica("Abertura", "Morfologia",
            "Erosão seguida de dilatação: tira ruído sem encolher o objeto. O app usa na máscara.",
            _morfologia(cv2.MORPH_OPEN), [K, Parametro("it", "Iterações", 1, 5, 2)]),
    Tecnica("Fechamento", "Morfologia",
            "Dilatação seguida de erosão: fecha furos dentro do objeto. O app usa na máscara.",
            _morfologia(cv2.MORPH_CLOSE), [K, Parametro("it", "Iterações", 1, 5, 2)]),
    Tecnica("Gradiente morfológico", "Morfologia", "Dilatação menos erosão: sobra só o contorno.",
            _morfologia(cv2.MORPH_GRADIENT), [K, Parametro("it", "Iterações", 1, 5, 1)]),
    Tecnica("Contornos e casco convexo", "Forma",
            "Contornos externos da máscara, com o casco convexo e o retângulo mínimo de cada um. O app "
            "usa o maior contorno para desenhar o objeto e medir a forma.", _contornos,
            [Parametro("area", "Área mínima (% da imagem)", 0, 20, 1, 0.5)]),
    Tecnica("Transformada de distância", "Forma",
            "Distância de cada pixel do objeto até o fundo: o centro fica mais claro. Base do "
            "watershed para separar objetos encostados.", _distancia),
    Tecnica("Watershed", "Forma",
            "Separa objetos encostados (ex.: frutas num monte): os máximos locais da transformada de "
            "distância viram sementes, e a imagem é \"inundada\" a partir delas até as bacias se "
            "encontrarem.", _watershed,
            [Parametro("frac", "Altura mínima da semente (fração do pico)", 0.1, 0.9, 0.4, 0.05),
             Parametro("janela", "Distância entre sementes (% do lado)", 2, 40, 12)]),
    Tecnica("Cantos de Shi-Tomasi", "Características",
            "Pontos onde o gradiente muda em duas direções (cantos), bons para rastrear. O artigo "
            "estudado na disciplina (monitoramento de insetos) usa este detector com o fluxo óptico.",
            _shi_tomasi, [Parametro("n", "Máximo de cantos", 10, 500, 120, 10),
                          Parametro("q", "Qualidade mínima", 0.005, 0.2, 0.02, 0.005),
                          Parametro("dist", "Distância mínima (px)", 1, 50, 8)]),
    Tecnica("Cantos de Harris", "Características",
            "O detector de cantos clássico: resposta R = det(M) − k·traço(M)² da matriz de estrutura.",
            _harris, [Parametro("k", "k", 0.02, 0.2, 0.04, 0.01), Parametro("limiar", "Limiar (% do máximo)", 0.1, 20, 1, 0.1)]),
    Tecnica("Pontos ORB", "Características",
            "Pontos de interesse FAST com orientação e descritor binário (BRIEF); servem para casar "
            "a mesma cena em fotos diferentes.", _orb, [Parametro("n", "Máximo de pontos", 50, 1000, 300, 50)]),
    Tecnica("Círculos (Hough)", "Características",
            "Cada borda vota em possíveis centros e raios; os mais votados são círculos (latas vistas "
            "de cima, frutas, tampas).", _hough_circulos,
            [Parametro("votos", "Votos mínimos", 10, 120, 45), Parametro("dist", "Distância entre centros (%)", 5, 60, 20)]),
    Tecnica("Retas (Hough)", "Características",
            "Transformada de Hough probabilística sobre as bordas de Canny: acha segmentos de reta "
            "(caixas, embalagens).", _hough_retas,
            [Parametro("votos", "Votos mínimos", 10, 200, 60), Parametro("comp", "Comprimento mínimo (px)", 10, 300, 40)]),
    Tecnica("Fluxo óptico (Lucas-Kanade)", "Características",
            "Ao vivo, com a câmera ou um vídeo: rastreia cantos de Shi-Tomasi de um quadro para o "
            "seguinte e desenha o movimento. É a técnica do artigo estudado na disciplina.",
            FluxoOptico(), [Parametro("memoria", "Rastro (memória)", 0.5, 0.98, 0.85, 0.01)]),
]
GRUPOS = list(dict.fromkeys(t.grupo for t in TECNICAS))


def aplicar(tecnica: Tecnica, img: np.ndarray, valores: dict[str, float]) -> tuple[np.ndarray, str]:
    p = {par.chave: par.ajustar(valores.get(par.chave, par.padrao)) for par in tecnica.params}
    return tecnica.aplicar(img, p)


def desenhar_histograma(original: np.ndarray, resultado: np.ndarray, largura: int, altura: int,
                        fundo=(28, 28, 28), grade=(60, 60, 60)) -> np.ndarray:
    """Histograma (escala log) do resultado (um canal ou B, G, R) sobre o brilho da original (área
    cinza). Devolve uma imagem BGR."""
    tela = np.full((altura, largura, 3), fundo, np.uint8)
    for x in range(0, largura, max(1, largura // 8)):
        cv2.line(tela, (x, 0), (x, altura), grade, 1)
    xs = np.linspace(0, largura - 1, 256).astype(np.int32)

    def curva(canal: np.ndarray) -> np.ndarray:
        # Escala logarítmica: um fundo branco liso faria um pico que achata todo o resto.
        h = np.log1p(cv2.calcHist([canal], [0], None, [256], [0, 256]).ravel())
        h = h / max(1e-6, h.max())
        return np.stack([xs, (altura - 2 - h * (altura - 6)).astype(np.int32)], axis=1)

    base = curva(cinza(original))
    cv2.fillPoly(tela, [np.vstack([base, [[largura - 1, altura - 1], [0, altura - 1]]])], (75, 75, 75))
    if resultado.ndim == 2:
        cv2.polylines(tela, [curva(resultado)], False, (235, 235, 235), 2, cv2.LINE_AA)
    else:
        for canal, cor in zip(cv2.split(resultado), ((255, 120, 60), (80, 210, 80), (70, 70, 255))):
            cv2.polylines(tela, [curva(canal)], False, cor, 1, cv2.LINE_AA)
    return tela
