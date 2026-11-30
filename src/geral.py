"""Segunda opinião: classificador geral YOLO11s-cls (ImageNet, 1000 classes) executado com cv2.dnn.

O classificador da equipe só conhece orgânico x reciclável e erra orgânico sobre fundo liso: uma
casca de banana em fundo branco sai "Reciclável 100%" (ver docs/historico/06-classificador-geral.md).
O classificador geral não sabe o que é lixo, mas reconhece objetos: banana, laranja, pão,
brócolis, abóbora, garrafa, caixa, sacola... Quando a soma das notas dos alimentos (ou a das
embalagens) passa de MASSA_MIN, a categoria vem do objeto, como no detector; senão, decide o
classificador da equipe.

Rejeitos (fralda, papel higiênico, papel-toalha, curativo) têm um limite mais alto, MASSA_REJEITO:
o detector não os reconhece em fotos reais (notas perto de 0), e o classificador da equipe só
conhece orgânico e reciclável, então sem isto eles saíam "reciclável". Um papel amassado na mão já
saiu "diaper" 0,99, por isso o limite alto.

Ficam de fora de propósito, porque nos testes confundiram coisas diferentes:
- fungos (uma sacola plástica escura saiu "stinkhorn" 0,60; casca de ovo, "mushroom");
- louça, copos e baldes (o material pode ser qualquer um: quem decide é o classificador da equipe).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.classificador import Classificador

ALIMENTOS = [
    607,  # jack-o'-lantern (abóbora)
    924, 925, 926, 927, 928, 929, 930, 931, 932, 933, 934, 935, 936, 937, 938, 939, 940, 941, 942, 943,
    944, 945, 946, 948, 949, 950, 951, 952, 953, 954, 955, 956, 957, 959, 961, 962, 963, 964, 965,
    987,  # corn
    998,  # ear (espiga de milho)
]
"""Índices do ImageNet de comidas, frutas e legumes (de guacamole a burrito, milho e abóboras)."""
EMBALAGENS = [
    440,  # beer bottle
    478,  # carton
    549,  # envelope
    653,  # milk can
    692,  # packet
    720,  # pill bottle
    728,  # plastic bag
    737,  # pop bottle
    898,  # water bottle
    899,  # water jug
    901,  # whiskey jug
    907,  # wine bottle
    917,  # comic book
    921,  # book jacket
    922,  # menu
]
"""Índices do ImageNet de garrafas, caixas, sacolas, envelopes e papel impresso."""
REJEITOS = [
    419,  # Band Aid
    529,  # diaper
    700,  # paper towel
    999,  # toilet tissue
]
"""Índices do ImageNet de curativo, fralda, papel-toalha e papel higiênico (lixo comum)."""
NOMES = {
    954: "Banana", 950: "Fruta cítrica", 951: "Fruta cítrica", 953: "Abacaxi", 949: "Morango",
    937: "Brócolis", 938: "Couve-flor", 987: "Milho", 998: "Milho", 930: "Pão", 931: "Pão", 963: "Pizza",
    478: "Caixa", 728: "Sacola plástica", 898: "Garrafa", 737: "Garrafa", 440: "Garrafa", 907: "Garrafa",
    419: "Curativo", 529: "Fralda", 700: "Papel-toalha", 999: "Papel higiênico",
}
"""Objetos cujo nome aparece quando o classificador geral tem certeza. Os outros alimentos e
embalagens decidem a categoria, mas sem nome: nos testes ele chamou uma maçã vermelha de romã e
um melão de abóbora."""
MASSA_MIN = 0.50
"""Soma mínima das notas de uma categoria para o classificador geral decidir."""
MASSA_REJEITO = 0.60
"""Para rejeito, mais alto: nos testes, fraldas, rolos de papel e curativos deram de 0,91 a 1,00,
e garrafas, caixas, papel e embalagens, no máximo 0,36."""
NOME_MIN = 0.70
"""Nota mínima de um nome (somando as classes que levam a ele: "ear" + "corn" = milho) para
mostrá-lo."""


@dataclass
class Decisao:
    classe: str
    """"organico", "reciclavel" ou "rejeito"."""
    confianca: float
    nome: str | None = None
    """Objeto reconhecido pelo classificador geral, quando ele tem certeza."""
    fonte: str = "equipe"
    """"equipe" (classificador da equipe) ou "geral" (classificador geral)."""


class ClassificadorGeral:
    def __init__(self, modelo_onnx: str):
        self.clf = Classificador(modelo_onnx, nomes=[str(i) for i in range(1000)])

    def probabilidades(self, img: np.ndarray) -> np.ndarray:
        return self.clf.probabilidades(img)


def reconhecer(p_geral: np.ndarray) -> Decisao | None:
    """Categoria pelo objeto que o classificador geral reconhece, se ele tiver segurança."""
    for classe, ids, minimo in (("organico", ALIMENTOS, MASSA_MIN), ("reciclavel", EMBALAGENS, MASSA_MIN),
                                ("rejeito", REJEITOS, MASSA_REJEITO)):
        massa = float(p_geral[ids].sum())
        if massa >= minimo:
            notas: dict[str, float] = {}
            for i in ids:
                if i in NOMES:
                    notas[NOMES[i]] = notas.get(NOMES[i], 0.0) + float(p_geral[i])
            nome, nota = max(notas.items(), key=lambda kv: kv[1])
            return Decisao(classe, min(massa, 1.0), nome if nota >= NOME_MIN else None, "geral")
    return None


def decidir(p_equipe: np.ndarray, nomes_equipe: list[str], p_geral: np.ndarray | None = None) -> Decisao:
    """Classificador geral primeiro (se reconhecer o objeto); senão, o classificador da equipe."""
    if p_geral is not None:
        d = reconhecer(p_geral)
        if d is not None:
            return d
    i = int(np.argmax(p_equipe))
    return Decisao(nomes_equipe[i], float(p_equipe[i]))


def classificar(img: np.ndarray, clf: Classificador, geral: ClassificadorGeral | None = None) -> Decisao:
    """Decisão para uma imagem ou recorte, com os dois classificadores."""
    return decidir(clf.probabilidades(img), clf.nomes, geral.probabilidades(img) if geral else None)
