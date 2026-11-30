"""Vários itens na mesma imagem: detector YOLO pré-treinado (ONNX, cv2.dnn) + classificador.

O detector localiza e nomeia os objetos. Quem decide orgânico ou reciclável em cada um é o
classificador do projeto (src/classificador.py), aplicado ao recorte do objeto; alimentos
reconhecidos com segurança são orgânicos por definição e não passam por ele. Só as classes que
podem virar resíduo doméstico são usadas; pessoas, móveis etc. são ignorados.

O nome só aparece quando o detector tem certeza (nota mínima para nome, em TABELAS). Abaixo
disso o item fica "Não identificado" e só o classificador decide: melhor não dizer o que é do
que errar o nome.

O detector não conhece todo resíduo, nem sempre acha uma garrafa transparente. Por isso o
classificador também olha a imagem toda: se ele tem certeza de uma classe que nenhum item
detectado representa, e os itens cobrem pouco da imagem, entra um item "Objeto principal".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.classificador import Classificador
from src.segmentacao import Segmentacao

ITENS_COCO: dict[int, tuple[str, str | None]] = {
    39: ("Garrafa", None), 40: ("Taça", None), 41: ("Copo", None), 42: ("Garfo", None),
    43: ("Faca", None), 44: ("Colher", None), 45: ("Tigela", None), 73: ("Livro", None),
    46: ("Banana", "organico"), 47: ("Maçã", "organico"), 48: ("Sanduíche", "organico"),
    49: ("Fruta cítrica", "organico"), 50: ("Brócolis", "organico"), 51: ("Cenoura", "organico"),
    52: ("Cachorro-quente", "organico"), 53: ("Pizza", "organico"), 54: ("Rosquinha", "organico"),
    55: ("Bolo", "organico"),
}
"""Índice da classe no COCO (80 classes) -> (nome, categoria fixa). None: o classificador decide
pelo recorte. O "orange" do COCO inclui limões, por isso "Fruta cítrica"."""

_ORGANICOS_OIV7 = {
    10: "Maçã", 12: "Alcachofra", 16: "Bagel", 17: "Pão ou doce", 21: "Banana", 39: "Pimentão",
    65: "Pão", 67: "Brócolis", 72: "Burrito", 76: "Repolho", 78: "Bolo", 89: "Melão", 92: "Cenoura",
    105: "Queijo", 108: "Frango", 119: "Coco", 125: "Figo", 132: "Biscoito", 143: "Croissant",
    146: "Pepino", 154: "Sobremesa", 166: "Rosquinha", 178: "Ovo", 186: "Lanche", 192: "Peixe",
    195: "Flor", 199: "Comida", 207: "Batata frita", 210: "Fruta", 213: "Aspargo", 226: "Uva",
    227: "Toranja", 229: "Guacamole", 233: "Hambúrguer", 256: "Cachorro-quente", 306: "Limão",
    316: "Lagosta", 323: "Manga", 344: "Muffin", 347: "Cogumelo", 356: "Laranja", 362: "Ostra",
    365: "Panqueca", 372: "Macarrão", 373: "Doce", 374: "Pêssego", 375: "Pera", 389: "Abacaxi",
    391: "Pizza", 399: "Romã", 400: "Pipoca", 404: "Batata", 407: "Pretzel", 409: "Abóbora",
    414: "Rabanete", 430: "Salada", 433: "Sanduíche", 445: "Frutos do mar", 454: "Mariscos",
    459: "Camarão", 468: "Petisco", 486: "Abóbora", 496: "Morango", 501: "Sanduíche", 507: "Sushi",
    518: "Taco", 521: "Torta", 540: "Tomate", 560: "Peru", 566: "Legume", 571: "Waffle",
    579: "Melancia", 592: "Melão", 600: "Abobrinha",
}
_RECICLAVEIS_OIV7 = {
    54: "Livro", 57: "Garrafa", 62: "Caixa", 180: "Envelope", 394: "Sacola plástica", 535: "Lata",
}
_REJEITOS_OIV7 = {22: "Curativo", 155: "Fralda", 368: "Papel-toalha", 539: "Papel higiênico"}
_DECIDE_CLASSIFICADOR_OIV7 = {  # material incerto (cerâmica, vidro, descartável...)
    37: "Cerveja", 60: "Tigela", 117: "Drinque", 120: "Café", 121: "Copo de café", 130: "Pote",
    171: "Bebida", 172: "Canudo", 204: "Garfo", 286: "Jarra", 287: "Suco", 296: "Faca", 333: "Leite",
    345: "Caneca", 390: "Jarra", 395: "Prato", 396: "Travessa", 434: "Pires", 483: "Colher",
    517: "Utensílio", 523: "Chá", 589: "Vinho", 590: "Taça",
}
ITENS_OIV7: dict[int, tuple[str, str | None]] = {
    **{k: (v, "organico") for k, v in _ORGANICOS_OIV7.items()},
    **{k: (v, "reciclavel") for k, v in _RECICLAVEIS_OIV7.items()},
    **{k: (v, "rejeito") for k, v in _REJEITOS_OIV7.items()},
    **{k: (v, None) for k, v in _DECIDE_CLASSIFICADOR_OIV7.items()},
}
"""Índice da classe no Open Images V7 (601 classes) -> (nome, categoria fixa)."""

TABELAS = {80: (ITENS_COCO, 0.35, 0.60), 601: (ITENS_OIV7, 0.20, 0.40)}
"""Número de classes do modelo -> (tabela de itens, nota mínima para detectar, nota mínima para
dar nome). O Open Images dá notas mais baixas que o COCO para o mesmo acerto."""
NAO_IDENTIFICADO = "Não identificado"
CONF_SEM_NOME = 0.85
"""Item sem nome só fica se o classificador tiver pelo menos essa confiança no recorte."""
CONF_PRINCIPAL = 0.90
"""Confiança mínima do classificador na imagem toda para criar o item "Objeto principal"."""
COBERTURA_MAX = 0.50
"""Só cria o "Objeto principal" se os itens detectados cobrem menos que isso da imagem."""


@dataclass
class Item:
    nome: str
    classe: str
    """"organico", "reciclavel" ou "rejeito" (este só vem do detector)."""
    confianca: float
    caixa: tuple[int, int, int, int]
    """(x, y, w, h) na imagem original."""
    seg: Segmentacao | None = None
    """Contorno do objeto dentro da caixa (GrabCut ou Otsu), se pedido."""
    principal: bool = False
    """Item vindo do classificador na imagem toda; a caixa é a imagem inteira."""
    pelo_detector: bool = False
    """Categoria fixa pelo nome (alimento, lata, fralda...): a confiança é a do detector."""

    @property
    def identificado(self) -> bool:
        return self.nome != NAO_IDENTIFICADO


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Redimensiona mantendo a proporção e completa com cinza até size x size."""
    h, w = img.shape[:2]
    escala = min(size / h, size / w)
    nh, nw = max(1, round(h * escala)), max(1, round(w * escala))
    tela = np.full((size, size, 3), 114, dtype=np.uint8)
    topo, esq = (size - nh) // 2, (size - nw) // 2
    tela[topo:topo + nh, esq:esq + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return tela, escala, (esq, topo)


class Detector:
    """YOLOv8/YOLO11 de detecção em ONNX. Reconhece pelo número de classes da saída se é o modelo
    do COCO (80) ou do Open Images V7 (601) e usa a tabela e as notas mínimas dele."""

    def __init__(self, modelo_onnx: str, size: int = 640, iou: float = 0.5):
        self.net = cv2.dnn.readNetFromONNX(modelo_onnx)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.size, self.iou = size, iou
        self.n_classes = self._inferir(np.zeros((size, size, 3), np.uint8)).shape[1] - 4
        if self.n_classes not in TABELAS:
            raise ValueError(f"detector com {self.n_classes} classes; tabelas conhecidas: {sorted(TABELAS)}")
        self.itens, self.conf, self.conf_nome = TABELAS[self.n_classes]
        self.ids = np.array(sorted(self.itens))

    def _inferir(self, tela: np.ndarray) -> np.ndarray:
        self.net.setInput(cv2.dnn.blobFromImage(tela, 1 / 255.0, swapRB=True))
        return np.squeeze(self.net.forward(), axis=0).T  # (N, 4 + classes): cx, cy, w, h, notas

    def detectar(self, img: np.ndarray) -> list[tuple[int, float, tuple[int, int, int, int]]]:
        """[(classe, confiança, (x, y, w, h))] só das classes da tabela, após o NMS."""
        tela, escala, (px, py) = letterbox(img, self.size)
        pred = self._inferir(tela)
        notas = pred[:, 4 + self.ids]
        melhor = notas.argmax(axis=1)
        conf = notas[np.arange(len(pred)), melhor]
        ok = conf >= self.conf
        if not ok.any():
            return []
        cx, cy, bw, bh = pred[ok, :4].T
        caixas = np.stack([(cx - bw / 2 - px) / escala, (cy - bh / 2 - py) / escala,
                           bw / escala, bh / escala], axis=1)
        conf, classes = conf[ok], self.ids[melhor[ok]]
        manter = np.array(cv2.dnn.NMSBoxes(caixas.tolist(), conf.tolist(), self.conf, self.iou)).flatten()
        h, w = img.shape[:2]
        saida = []
        for i in manter:
            x0, y0 = max(0, int(caixas[i, 0])), max(0, int(caixas[i, 1]))
            x1 = min(w, int(caixas[i, 0] + caixas[i, 2]))
            y1 = min(h, int(caixas[i, 1] + caixas[i, 3]))
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                saida.append((int(classes[i]), float(conf[i]), (x0, y0, x1 - x0, y1 - y0)))
        return sorted(saida, key=lambda d: -d[2][2] * d[2][3])  # maiores primeiro


def recorte(img: np.ndarray, caixa: tuple[int, int, int, int], margem: float) -> tuple[np.ndarray, int, int]:
    """Recorte da caixa com margem (fração do lado), limitado à imagem; devolve também a origem."""
    x, y, w, h = caixa
    mx, my = round(w * margem), round(h * margem)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(img.shape[1], x + w + mx), min(img.shape[0], y + h + my)
    return img[y0:y1, x0:x1], x0, y0


def identificar(img: np.ndarray, detector: Detector, clf: Classificador,
                probs: np.ndarray | None = None) -> list[Item]:
    """Detecta os itens, decide orgânico ou reciclável em cada um e, se for o caso, acrescenta
    o "Objeto principal" visto pelo classificador na imagem toda.

    `probs`: probabilidades da imagem toda já calculadas (na câmera, a média dos últimos
    quadros); sem elas, o classificador roda aqui.
    """
    itens = []
    for classe_det, conf_det, caixa in detector.detectar(img):
        nome, fixa = detector.itens[classe_det]
        sem_nome = conf_det < detector.conf_nome
        if sem_nome:
            nome, fixa = NAO_IDENTIFICADO, None  # não chuta: só o classificador decide
        if fixa is not None:
            itens.append(Item(nome, fixa, conf_det, caixa, pelo_detector=True))
            continue
        # Margem de 15%, como nos recortes usados no treino do classificador.
        classe, conf = clf.classificar(recorte(img, caixa, 0.15)[0])
        if sem_nome and conf < CONF_SEM_NOME:
            continue  # nem o detector sabe o que é, nem o classificador tem certeza: descarta
        itens.append(Item(nome, classe, conf, caixa))
    if itens:
        p = clf.probabilidades(img) if probs is None else probs
        i = int(np.argmax(p))
        classe, conf = clf.nomes[i], float(p[i])
        h, w = img.shape[:2]
        coberto = np.zeros((h, w), bool)
        for x, y, bw, bh in (it.caixa for it in itens):
            coberto[y:y + bh, x:x + bw] = True
        if (conf >= CONF_PRINCIPAL and all(it.classe != classe for it in itens)
                and coberto.mean() < COBERTURA_MAX):
            itens.insert(0, Item("Objeto principal", classe, conf, (0, 0, w, h), principal=True))
    return itens
