# 05 — Vários itens na mesma imagem (`src/detector.py`)

> **Data:** 29 de novembro de 2026
> **Resultado:** o app localiza e nomeia cada objeto com um detector YOLOv8s pré-treinado no
> Open Images V7 (601 classes) e decide a categoria de cada um: pelo nome (alimento, embalagem,
> rejeito) ou com o classificador `bin-b` no recorte. Se o detector não tem certeza do nome, o
> item fica "Não identificado" e só o classificador decide. Sem objeto conhecido, vale a
> classificação da imagem toda, como antes. Entra a categoria **rejeito** (lixo comum).

## Motivo

O classificador dá uma resposta só para a imagem inteira. Numa foto de uma garrafa de vidro com
cascas de banana e rodelas de limão dentro, ele respondeu "Reciclável 100%" e o contorno pegou a
garrafa toda: a casca, que é orgânica, sumiu da resposta.

Treinar um detector de resíduos de novo não era opção: o detector do
[segundo treino](02-segundo-treino.md) acertou o material em 30% das fotos da internet, e não
havia tempo para montar e anotar outro dataset antes da apresentação. A saída foi usar um
detector pré-treinado só para localizar e nomear os objetos, e deixar a decisão de material com
o classificador da equipe.

## Primeira versão: YOLO11n do COCO (80 classes)

Das 80 classes do COCO, 18 viram resíduo (garrafa, copo, taça, talheres, tigela, livro e 10
alimentos). Dois problemas apareceram nos testes:

- Vocabulário curto: lata, sacola, caixa e papel não existem no COCO, e nada de rejeito.
- Nome errado com nota média: um peru assado saiu como "sanduíche" (0,51).

## Versão final: YOLOv8s do Open Images V7 (601 classes)

O YOLOv8s oficial da Ultralytics treinado no Open Images V7 (`yolov8s-oiv7.pt`), exportado para
ONNX (`imgsz=640`, `opset=12`, 44 MB) e executado com `cv2.dnn`. A decodificação deu as mesmas
caixas e notas que a predição da própria Ultralytics. O YOLOv8n do Open Images (13,5 MB) foi
descartado: não detectou nada nas fotos de teste com nota acima de 0,25.

107 das 601 classes são usadas:

| Classes | Quantas | Decisão |
|---|---|---|
| Alimentos (banana, maçã, limão, tomate, pão, ovo, peru, frango, pizza, salada, comida, fruta, legume...) | 74 | orgânico, com a confiança do detector |
| Lata, sacola plástica, caixa, garrafa, envelope, livro | 6 | reciclável, com a confiança do detector |
| Fralda, papel higiênico, papel-toalha, curativo | 4 | rejeito (lixo comum, lixeira cinza) |
| Copo, caneca, prato, tigela, talheres, pote, canudo, bebidas | 23 | o classificador decide pelo recorte (o material pode ser cerâmica, vidro ou descartável) |

O Open Images dá notas mais baixas que o COCO para o mesmo acerto, então os limites dependem do
modelo, e o `Detector` descobre qual é pelo número de classes da saída:

| Modelo | Nota mínima para detectar | Nota mínima para dar nome |
|---|---|---|
| YOLO11n, COCO (80 classes) | 0,35 | 0,60 |
| YOLOv8s, Open Images V7 (601 classes) | 0,20 | 0,40 |

## Como cada item é decidido

1. **Detecção:** letterbox para 640 × 640 com cinza 114; NMS com IoU 0,5 entre todas as classes
   (o mesmo objeto não sai como "copo" e "caneca").
2. **Sem certeza, sem nome:** abaixo da nota mínima para nome, o item fica "Não identificado" e
   só o classificador decide pelo recorte. Se nem o classificador tem 85% de certeza, o item é
   descartado.
3. **Classificação no recorte:** margem de 15% em volta da caixa, igual aos recortes usados no
   treino do classificador (ver [histórico 03](03-classificador-binario.md)).
4. **Contorno:** `segmentar_caixa` (em `src/segmentacao.py`) roda o pipeline do
   [histórico 04](04-segmentacao.md) num recorte com 10% de margem em volta da caixa, e o
   GrabCut começa pelo retângulo do detector, que é o uso clássico dele.
5. **Sem itens:** a área analisada inteira vai para o classificador, como antes.
6. **"Objeto principal":** com itens detectados, o classificador ainda olha a área toda. Se ele
   dá 90% ou mais para uma classe que nenhum item representa, e as caixas dos itens cobrem menos
   da metade da imagem, entra um item "Objeto principal" dessa classe, contornado pela
   segmentação da área toda.

## Testes com fotos reais

Fotos recortadas de prints do app (por isso algumas têm contornos desenhados por cima).

| Foto | COCO (80 classes) | Open Images V7 (601 classes) |
|---|---|---|
| Garrafa de vidro com cascas de banana e rodelas de limão | Banana, "Fruta cítrica" ×2 (o COCO não tem limão); a garrafa não foi detectada (0,23) e entrou como "Objeto principal" | **Garrafa** (reciclável), **Banana**, **Limão**, e uma rodela "Não identificada" (orgânico, pelo classificador) |
| Peru assado numa travessa | "Sanduíche" 0,51 (errado) | "Comida" 0,23, abaixo do limite: **Não identificado · Orgânico 99%** |
| Centro de uma foto de casca de banana | "Não identificado" | nenhum item: vale o classificador na imagem (orgânico) |

## Teste com fotos da internet

Em 30/11/2026, para simular o professor testando com imagens dele, baixamos 63 fotos do
Wikimedia Commons (3 por busca: "banana peel", "apple core", "food waste", "cardboard box", "PET
bottle", "plastic bag", "tin can" etc.). Ficaram 40 que mostram de fato o resíduo buscado (as
outras eram borboletas, diagramas, músicos...). Nenhuma etapa do projeto tinha visto essas fotos.
Cada uma passou pelo caminho do app com a área em 100% e "Vários itens" ligado.

| Grupo | Fotos | Certas | Em parte | Erradas |
|---|---|---|---|---|
| Orgânico (casca de banana, maçã, restos de comida, pão, cascas de laranja e de legumes, melancia) | 20 | 15 | 1 | 4 |
| Reciclável (latas, caixa de papelão, papel amassado, pote de vidro, garrafa PET, sacola, copo plástico, jornal) | 17 | 15 | 1 | 1 |
| Caixa de ovos com ovos (itens misturados) | 3 | 1 (os dois tipos) | 2 (só orgânico) | — |

"Em parte": a classe certa aparece, mas junto com itens da outra classe (num prato de comida, um
item "Não identificado" reciclável; numa pilha de latas, dois itens "Não identificados" como
orgânico).

Os erros vêm todos do classificador, nos casos em que o detector não reconhece o objeto:

| Foto | O que o detector viu (nota) | Resposta |
|---|---|---|
| Casca de banana sobre fundo branco | "acessório de moda" (0,51) | Reciclável 100% |
| Melancia com dois cortes, fundo branco | "bola" (0,15) | Reciclável 100% |
| Melancia inteira, fundo escuro | "flor" (0,23), sem nome | Reciclável 100% |
| Cascas de legumes dentro de uma sacola plástica | nada acima de 0,20 | Reciclável 97% (a sacola domina) |
| Papel amassado verde-oliva (textura) | "planta" (0,69), fora da tabela | Orgânico 100% |

É o ponto fraco já visto no [histórico 03](03-classificador-binario.md): orgânico sobre fundo
liso tende a sair reciclável. A correção definitiva é retreinar o classificador com mais
orgânicos fotografados em fundo branco ou liso; a que coube no prazo foi um classificador geral
como segunda opinião, que corrigiu a casca de banana e a melancia com cortes (ver
[histórico 06](06-classificador-geral.md)).

## Desempenho (CPU, i7-12700H)

| Etapa | Tempo |
|---|---|
| Detector YOLOv8s 640 × 640 no `cv2.dnn` | ~85 a 120 ms (o YOLO11n do COCO: ~40 ms) |
| Classificador por recorte | ~3 ms |
| Contorno por item (GrabCut no recorte da caixa) | ~100 a 250 ms; com Otsu, ~10 ms |
| Vídeo 1280 × 720 com tudo ligado | ~22 quadros/s (detecção e contornos em segundo plano) |

Com a câmera, detecção, classificação dos recortes e segmentação rodam numa thread, com
instâncias próprias das redes (a mesma `cv2.dnn.Net` não pode rodar em duas threads). O vídeo
segue fluido e os contornos acompanham com um pequeno atraso.

## Robustez

As entradas difíceis da revisão anterior (imagem 1 × 1, branca, preta, 8000 × 6000, faixas de
6 px, tons de cinza, transparência, 16 bits, arquivo corrompido) passam pelo caminho completo
(detector, classificador e segmentação), com GrabCut e Otsu e área de 100% e 60%, sem erro nem
travamento. Sem o arquivo `models/detector.onnx`, o app abre com "Vários itens" desativado e
funciona como antes.

## Interface

- A área analisada começa em 100% (imagem inteira); o controle deslizante reduz para o centro.
- A janela abre maximizada e a imagem acompanha o tamanho dela.
- Tema Sun Valley (`sv-ttk`, visual do Windows 11), escuro por padrão, com botão para o claro
  (`--tema claro` abre direto nele, melhor em projetor). Com esse tema o `ttk.Label` ignora a
  cor de fundo do estilo, então os textos dos cartões são `tk.Label` pintados pela paleta.
- Painel em cartões: faixa do resultado na cor da classe (com "N itens" e aviso para separar
  quando há classes diferentes juntas), lista de itens com etiqueta de classe e confiança ("Não
  identificado" em itálico), as seis lixeiras (orgânico, papel, plástico, vidro, metal e
  rejeito) com as que servem acesas, barras de probabilidade e tempo de cada etapa.
- Etiquetas arredondadas na imagem; quando duas cairiam no mesmo lugar, a segunda desce até
  achar espaço livre.

## Limitações

- O teste do detector foi feito com poucas fotos; não há um conjunto de teste anotado com
  vários itens por imagem.
- Rejeitos só são reconhecidos pelos quatro nomes do Open Images; guardanapo sujo ou embalagem
  engordurada, por exemplo, não.
- Para itens decididos pelo nome, a confiança mostrada é a do detector (de ser aquele objeto),
  mais baixa que a do classificador; o aviso de confiança baixa usa 0,5 para eles e 0,85 para
  os itens decididos pelo classificador.
- Contornos de itens sobrepostos (a casca dentro da garrafa) se cruzam: cada item é segmentado
  só dentro da própria caixa.
