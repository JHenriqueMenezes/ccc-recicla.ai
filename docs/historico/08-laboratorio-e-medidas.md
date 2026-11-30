# 08 — Laboratório de PDI, etapas completas e medidas do objeto

> **Data:** 30 de novembro de 2026
> **Resultado:** uma janela nova, o Laboratório de PDI (`src/filtros.py` e a classe
> `Laboratorio` em `scripts/app.py`), com 33 técnicas clássicas em nove grupos, parâmetros
> ajustáveis, histograma, ruído na entrada e pipeline de técnicas encadeadas, inclusive ao vivo na
> câmera (com fluxo óptico de Lucas-Kanade). A segmentação ganhou CLAHE em imagens escuras, oito
> etapas exibidas, medidas do objeto, semente fixa no GrabCut e itens segmentados em paralelo
> (~3× mais rápido). A interface ganhou o destaque de um item clicado, um gráfico de desempenho e
> avisos de foto tremida ou escura. A classificação não mudou.

## Motivo

Dois critérios da avaliação, "Qualidade da interface e desempenho" e "Aplicação de filtros e
técnicas", valem juntos 2 pontos, e o professor pode interagir com o app. Até aqui as técnicas
clássicas apareciam em quatro miniaturas fixas ("Mostrar etapas"). Faltava um jeito de ver cada
técnica funcionando, com os parâmetros na mão.

## Laboratório de PDI

Botão no topo da janela ou Ctrl+L. A técnica é escolhida numa lista em nove grupos; os
parâmetros ficam em controles deslizantes; a entrada e o resultado aparecem lado a lado, com o
histograma embaixo (escala log: um fundo branco liso faria um pico que achata o resto). Cada
técnica traz uma explicação curta do que faz e, quando é o caso, onde o app a usa. Com a câmera
ou um vídeo, o laboratório acompanha ao vivo.

| Grupo | Técnicas |
|---|---|
| Suavização | gaussiano, mediana, bilateral |
| Realce | equalização de histograma, CLAHE, correção gama (LUT), nitidez (unsharp mask) |
| Bordas | Sobel, Laplaciano, Canny |
| Frequência | espectro de Fourier, passa-baixa e passa-alta gaussianos (no domínio da frequência) |
| Segmentação | limiar fixo, Otsu, limiar adaptativo, k-means de cores |
| Cor | canais HSV, LAB e YCrCb; faixa de cor HSV |
| Morfologia | erosão, dilatação, abertura, fechamento, gradiente morfológico |
| Forma | contornos com casco convexo e retângulo mínimo, transformada de distância, watershed |
| Características | cantos de Shi-Tomasi e de Harris, pontos ORB, círculos e retas por Hough, fluxo óptico de Lucas-Kanade |

- **Ruído na entrada** (gaussiano ou sal e pimenta, com semente fixa para não "piscar"): para
  comparar os filtros. A mediana limpa o sal e pimenta quase por inteiro; o gaussiano só o espalha.
- **Pipeline:** "+ Adicionar" congela a técnica atual, com os parâmetros, como uma etapa; a
  próxima técnica é aplicada sobre o resultado. Ex.: CLAHE → gaussiano → Otsu → abertura →
  contornos, que reproduz a segmentação do app passo a passo.
- **Fluxo óptico:** com a câmera, rastreia cantos de Shi-Tomasi entre quadros seguidos
  (Lucas-Kanade piramidal) e desenha o rastro do movimento. É a mesma combinação do artigo
  estudado na disciplina (monitoramento de insetos com várias câmeras).
- **Watershed:** as sementes são os máximos locais da transformada de distância. Separa objetos
  encostados lado a lado; objetos sobrepostos em profundidade (três tomates empilhados) têm um
  pico só e continuam juntos, uma limitação conhecida da técnica.

A imagem é reduzida para no máximo 560 px na tela. A maioria das técnicas leva de 1 a 45 ms
nesse tamanho; Fourier, ~70 ms; o ORB, ~1,5 s só na primeira chamada (inicialização), por isso
ele é "aquecido" em segundo plano quando o laboratório abre. "Salvar resultado" aplica a entrada,
o pipeline e a técnica em até 2000 px.

## Etapas e medidas

`segmentar` (em `src/segmentacao.py`) agora devolve oito etapas e as medidas do objeto:

1. original reduzida (até 400 px);
2. **CLAHE** no canal L, só se o brilho médio for menor que 85 (imagem escura);
3. filtro bilateral;
4. **bordas de Canny**, com limiares pela mediana do brilho (só para mostrar);
5. máscara do GrabCut ou do Otsu;
6. máscara depois da abertura e do fechamento;
7. maior contorno, com **casco convexo** e **retângulo de área mínima**;
8. **objeto recortado**, sobre um fundo quadriculado.

Medidas: área e perímetro (em pixels da imagem original), circularidade (4πA/P², 1 = círculo),
solidez (área ÷ área do casco convexo), proporção e inclinação (do retângulo mínimo), cores
dominantes (k-means com K = 3 dentro da máscara), brilho médio e nitidez (variância do
Laplaciano). Elas aparecem num cartão novo do painel, "Medidas do objeto".

## Qualidade da imagem

A variância do Laplaciano (em até 400 px) mede a nitidez. Em 7 fotos da internet:

| | Nitidez |
|---|---|
| Fotos originais | 304 a 5.613 |
| Borradas com gaussiano, sigma 3 | 10 a 122 |
| Borradas com gaussiano, sigma 6 | 2 a 10 |

Abaixo de 40 o painel avisa que a foto parece tremida ou desfocada; com brilho médio abaixo de
50 (as mesmas fotos a 25% do brilho ficaram entre 18 e 62), que está escura. Na câmera, o
Capturar guarda os últimos 12 quadros com a nitidez de cada um e congela o mais nítido, em vez do
quadro do instante do clique.

## Item com nome que o detector confunde

Quando o detector acha um objeto de uma classe que fica sem nome (cogumelo, flor) ou de "maçã"
com nota abaixo de 0,70, o classificador geral agora olha o recorte: se reconhecer o objeto, o
item fica com o nome e a confiança dele. Numa casca de banana em fundo branco, o item passou de
"Não identificado · Orgânico 41%" (com aviso de confiança baixa) para "Banana · Orgânico 97%".

## Filtro de entrada

Um botão visível no topo ("◐ Filtro"), com um menu de filtros prontos que valem para a foto e
para cada quadro da câmera, antes da análise. O app guarda a imagem como veio, e trocar o filtro
reaplica sobre ela.

| Filtro | Técnica | Tempo (quadro de 720p) |
|---|---|---|
| Automático | gama 0,75 + CLAHE se o brilho < 90; unsharp mask se a nitidez < 120 | 6 ms (15 ms se escura) |
| Mais nitidez | unsharp mask (força 1, raio 5) | 3 ms |
| Mais claridade | CLAHE no canal L (limite 2,5) | 8 ms |
| Clarear / Escurecer | correção gama 0,7 / 1,4 (LUT) | 1 ms |
| Reduzir ruído | filtro bilateral (d = 7) | 13 ms |
| Cores mais vivas | saturação × 1,35 (HSV) | 5 ms |

Numa foto escurecida para brilho 39, o Automático levou o brilho a 98. O tempo do filtro aparece
no gráfico de desempenho quando ele está ligado.

## Interface

- **Clique num item da lista:** o item fica em destaque na imagem (o resto escurece), e as etapas
  e as medidas passam a ser dele. Clicar de novo desmarca. Ao vivo o clique é ignorado, porque os
  itens mudam a cada quadro.
- **Gráfico de desempenho:** barras com o tempo dos classificadores, da detecção e da
  segmentação; com a câmera, também a curva de quadros por segundo dos últimos 90 quadros.
- **"Mostrar etapas" sem refazer a análise:** as etapas já estavam calculadas; ligar a opção
  passou de ~400 ms (análise completa) para ~40 ms.
- **F11:** tela cheia, para o projetor (Esc sai).
- **A janela não congela mais ao analisar uma foto.** A análise (classificadores, detector e
  segmentação) rodava na thread da interface: com 5 tomates, a janela ficava 1,3 s parada. Agora
  ela roda numa thread de trabalho, com o aviso "Analisando…" sobre a imagem; abrir a foto devolve
  o controle em 4 ms, e a maior parada da interface durante a análise foi de 32 ms. Se outra
  análise é pedida no meio (ex.: passar fotos rápido com as setas), vale a mais nova. A câmera
  pula quadros enquanto uma foto ainda usa as redes, para a mesma rede nunca rodar em duas
  threads.

## Desempenho: itens segmentados em paralelo

Com vários itens, o GrabCut rodava um item de cada vez. O OpenCV libera o GIL do Python, então
agora cada item vai para uma thread (até 4):

| Foto | Itens | Método | Em sequência | Em paralelo |
|---|---|---|---|---|
| Garrafas | 4 | GrabCut | 781 ms | 254 ms |
| Garrafas | 4 | Otsu | 64 ms | 24 ms |
| Tomates | 5 | GrabCut | 3.884 ms | 1.181 ms |
| Tomates | 5 | Otsu | 160 ms | 58 ms |

Ao comparar os dois jeitos, os contornos saíram diferentes. O GrabCut inicia os modelos de cor
com o gerador aleatório do OpenCV, que é por thread e guarda o estado entre chamadas: o contorno
dependia da ordem das análises. Com `cv2.setRNGSeed(0)` antes de cada GrabCut, os contornos em
sequência e em paralelo ficaram idênticos, e a mesma foto dá sempre o mesmo contorno.

## Rejeito pelo classificador geral

Montando um conjunto de fotos para a demonstração, as 9 fotos de rejeito (3 fraldas, 3 rolos de
papel higiênico, 3 curativos) saíram todas "Reciclável", 4 delas com 100%. O detector não enxerga
essas classes em fotos reais: a nota máxima de "fralda", "papel higiênico", "curativo" e
"papel-toalha" ficou em 0,00 em 8 das 9 (0,29 num rolo de papel). O classificador da equipe só
conhece orgânico e reciclável.

O classificador geral, que deixava essas classes de fora por causa de um papel amassado na mão
que saiu "fralda" (histórico 06), reconheceu 7 das 9 com 0,91 a 1,00, enquanto garrafas, caixas,
papel amassado e embalagens ficaram entre 0 e 0,36. Agora ele decide "rejeito" quando a soma das
quatro classes passa de 0,60 (mais alto que os 0,50 de orgânico e reciclável). Nas 71 fotos
testadas, mudaram exatamente as 7 de rejeito, todas para o certo; o papel amassado na mão já
estava errado com o `bin-c`. Limitação: numa cena com vários objetos, o rejeito não vira item,
porque quem acha os itens é o detector.

## GPU

Testamos executar as redes na RTX 3060 pelo OpenCL do OpenCV (`DNN_TARGET_OPENCL` e
`DNN_TARGET_OPENCL_FP16`): o tempo foi o mesmo da CPU nas três redes (detector ~250 ms com o
notebook na bateria; classificador geral ~16 ms; classificador da equipe ~6 ms). O
`opencv-python` do pip não tem o backend CUDA, então o app continua em CPU.

## Testes

- As 33 técnicas (com e sem ruído) e a segmentação passam por imagens de 1 × 1 e 2 × 3 px, faixa de 4 px, preta,
  branca e em tons de cinza de 16 bits, com GrabCut e Otsu. O k-means falhava com menos pixels
  que cores; agora usa no máximo uma cor por pixel.
- Interface: etapas e medidas com foto e com vídeo, laboratório acompanhando o vídeo, Capturar
  escolhendo o quadro mais nítido, troca de tema com o laboratório aberto e depois de fechado.
