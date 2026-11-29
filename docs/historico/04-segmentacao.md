# 04 — Segmentação clássica do objeto (`src/segmentacao.py`)

> **Data:** 29 de novembro de 2026
> **Resultado:** o objeto é localizado com filtros, limiarização ou GrabCut, morfologia e
> contornos, e destacado na interface de teste. Recortar a imagem pela segmentação antes de
> classificar não melhorou o acerto do `bin-b`, então a segmentação ficou só visual.

## Pipeline

Implementado em `src/segmentacao.py` (função `segmentar`), só com OpenCV e NumPy.

| Etapa | Técnica | Parâmetros | Para quê |
|---|---|---|---|
| 1. Redução | `cv2.resize` (`INTER_AREA`) | lado maior ≤ 400 px | deixar o GrabCut rápido; contorno, caixa e máscara voltam para a resolução original no fim |
| 2. Filtro | filtro bilateral | `d=9`, `sigmaColor=75`, `sigmaSpace=75` | suavizar texturas e ruído sem borrar as bordas do objeto |
| 3a. Segmentação (GrabCut) | `cv2.grabCut`, `GC_INIT_WITH_RECT` | 3 iterações; objeto = `GC_FGD` ou `GC_PR_FGD` | separar frente e fundo por modelos de cor (misturas gaussianas) e corte em grafo, a partir de um retângulo |
| 3b. Segmentação (Otsu) | tons de cinza, filtro gaussiano 5×5, limiar de Otsu | polaridade automática; zera fora do retângulo | limiar global escolhido pelo histograma; a polaridade é a que deixa a borda da imagem majoritariamente como fundo |
| 4. Morfologia | abertura e depois fechamento | elemento elíptico 5×5, 2 iterações cada | a abertura remove pontos soltos; o fechamento fecha buracos pequenos |
| 5. Contorno | `cv2.findContours` (`RETR_EXTERNAL`) | maior contorno; descartado se < 2% da imagem | ficar só com o objeto principal e obter a caixa delimitadora |

Sem retângulo, ou com um retângulo do tamanho da imagem, é usada a imagem inteira com margem de
5% em cada lado, porque o GrabCut precisa de pixels de fundo fora do retângulo.

`scripts/testar_segmentacao.py` salva, para cada foto, um mosaico com as etapas original,
filtrada, máscara e contorno em `outputs/segmentacao/`. Na interface de teste, "Destacar objeto"
desenha o contorno com a classe e a confiança, e "Mostrar etapas" exibe as quatro etapas.

## GrabCut × Otsu

Nas 86 fotos de fora do treino (as mesmas do [histórico 03](03-classificador-binario.md): 46 da
internet, 29 de papel e 11 próprias), em CPU:

| Método | Retângulo | Objeto localizado | Tempo médio |
|---|---|---|---|
| GrabCut | imagem inteira (margem de 5%) | 83 de 86 | 394 ms |
| GrabCut | centro 60% | 76 de 86 | 241 ms |
| Otsu | imagem inteira (margem de 5%) | 83 de 86 | 4,2 ms |
| Otsu | centro 60% | 75 de 86 | 4,0 ms |

Observado nos mosaicos:

- Com o objeto segurado na mão, os dois métodos incluem a mão no contorno.
- Quando o objeto passa do retângulo, o contorno fica com um lado reto na borda do retângulo.
- A máscara do Otsu sai com mais buracos e recortes que a do GrabCut, principalmente com fundo
  de vegetação ou com objeto e fundo de brilho parecido.
- Em fundo liso e claro (por exemplo, a maçã sobre fundo branco), o GrabCut na imagem inteira
  acompanha o contorno do objeto.

## Efeito na classificação

O `binario.onnx` foi aplicado em recortes feitos a partir da segmentação e comparado com a imagem
inteira e com o centro 60%. "Bbox justo" é o recorte exato da caixa delimitadora; "+15%" é a
caixa com 15% de margem, como nos recortes usados no treino; "fundo branco" pinta de branco o que
a máscara marcou como fundo. Quando a segmentação não localiza objeto, usa-se a entrada sem
segmentação (imagem inteira ou centro).

**86 fotos de fora do treino** (orgânico 11, reciclável 75):

| Entrada do classificador | Acerto | Orgânico | Reciclável |
|---|---|---|---|
| Imagem inteira | 89,5% | 7 | 70 |
| Centro 60% | 90,7% | 6 | 72 |
| GrabCut (centro), bbox justo | 91,9% | 6 | 73 |
| GrabCut (centro), bbox +15% | 91,9% | 6 | 73 |
| GrabCut (centro), fundo branco | 88,4% | 7 | 69 |
| GrabCut (inteira), bbox justo | 87,2% | 5 | 70 |
| GrabCut (inteira), bbox +15% | 88,4% | 6 | 70 |
| GrabCut (inteira), fundo branco | 89,5% | 8 | 69 |
| Otsu (centro), bbox justo | 91,9% | 6 | 73 |
| Otsu (centro), bbox +15% | 88,4% | 6 | 70 |
| Otsu (centro), fundo branco | 84,9% | 7 | 66 |
| Otsu (inteira), bbox justo | 81,4% | 4 | 66 |
| Otsu (inteira), bbox +15% | 86,0% | 6 | 68 |
| Otsu (inteira), fundo branco | 81,4% | 7 | 63 |

A melhor variante acertou 79 fotos, uma a mais que o centro 60% (78).

**600 imagens sorteadas do split de teste do `cls-bin-b`** (semente 0; orgânico 244,
reciclável 356):

| Entrada do classificador | Acerto | Orgânico | Reciclável | Só ela acerta / só o centro 60% acerta |
|---|---|---|---|---|
| Imagem inteira | 96,7% | 236 | 344 | 18 / 7 |
| Centro 60% | 94,8% | 235 | 334 | — |
| GrabCut (inteira), bbox +15% | 96,5% | 236 | 343 | 17 / 7 |
| Otsu (inteira), bbox +15% | 94,8% | 237 | 332 | 16 / 16 |
| GrabCut (centro), bbox justo | 93,0% | 236 | 322 | 5 / 16 |
| Otsu (centro), bbox justo | 90,8% | 233 | 312 | 4 / 28 |

As variantes que empataram em primeiro nas 86 fotos (bbox justo a partir do centro) ficaram
abaixo do centro 60% nesse conjunto, e nenhuma variante superou a imagem inteira. A
classificação continua sendo feita na imagem inteira ou no centro, e a segmentação é usada só
para mostrar onde está o objeto.
