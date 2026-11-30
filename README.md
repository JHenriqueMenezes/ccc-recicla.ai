# Recicla.ai

Separação de resíduos domésticos em **orgânico**, **reciclável** ou **rejeito** com visão
computacional. O projeto usa três redes exportadas para ONNX e executadas com OpenCV (`cv2.dnn`):
um classificador YOLO leve (`yolo11n-cls`) treinado pela equipe, um detector YOLOv8s pré-treinado
e um classificador geral YOLO11s-cls pré-treinado no ImageNet, que dá uma segunda opinião.

O app recebe uma foto, um vídeo ou a imagem da câmera e mostra a resposta com a confiança e
onde descartar. Quando a imagem tem **vários itens** (por exemplo, uma casca de banana dentro
de uma garrafa), um detector com 601 classes localiza e nomeia cada um, e os classificadores
decidem orgânico ou reciclável nos itens de material incerto. Os objetos são contornados com
segmentação clássica (filtro bilateral, GrabCut ou Otsu, morfologia e contornos), sem rede neural.

> O classificador separa **orgânico** (restos de comida, cascas, folhas) de **reciclável**
> (papel, papelão, plástico, vidro e metal). **Rejeitos** (fralda, papel higiênico, papel-toalha,
> curativo) vão no lixo comum: o classificador geral reconhece esses quatro quando o objeto está
> sozinho na foto; numa cena com vários objetos o detector não os acha, e outros rejeitos, como
> guardanapo sujo, o app não reconhece.

Trabalho prático de **CCC309 – Processamento de Imagens e Visão Computacional** (UPF, 2026/2),
Prof. Dr. Rafael Rieder. Equipe: João Menezes, Guilherme Vieira e Pablo Jung.

## 🎥 Vídeo de demonstração

[Vídeo](https://youtu.be/T1FK2XrbiQ8?si=hlLqr6kqa15VpBsT)


## Como funciona

```mermaid
flowchart LR
    E["Foto, vídeo,<br/>câmera ou Ctrl+V"] --> A["Área analisada<br/>(100% = imagem inteira)"]
    A --> T["Detector YOLOv8s<br/>(Open Images V7, 601 classes)<br/>no cv2.dnn"]
    T -->|"cada item"| I{"Nome com certeza e<br/>categoria conhecida?"}
    I -->|"alimento / lata, sacola,<br/>caixa, garrafa / fralda,<br/>papel higiênico"| O["Orgânico / reciclável /<br/>rejeito pelo nome"]
    I -->|"copo, prato, talheres...<br/>ou sem certeza do nome"| C["Classificadores<br/>no recorte do item"]
    A --> C2["Classificadores<br/>na área toda"]
    C --> G{"Classificador geral (ImageNet)<br/>reconhece alimento<br/>ou embalagem?"}
    C2 --> G
    G -->|"sim"| R["Classe + confiança"]
    G -->|"não: decide o<br/>YOLO11n-cls da equipe"| R
    O --> R
    T -->|"caixa de cada item"| F["Filtro bilateral"]
    F --> S["GrabCut ou Otsu"]
    S --> M["Abertura e fechamento<br/>morfológicos"]
    M --> K["Maior contorno"]
    K --> V["Contorno e rótulo<br/>de cada item"]
    R --> V
```

São três etapas sobre a mesma imagem:

1. **Detecção (deep learning):** um YOLOv8s pré-treinado no Open Images V7 (601 classes),
   também executado com `cv2.dnn` (~100 ms em CPU), localiza os objetos que podem virar resíduo
   e diz o que são. São usadas 107 classes: 74 alimentos (banana, maçã, fruta cítrica, tomate,
   pão, ovo, peru, frango, pizza, salada, comida em geral...), embalagens (lata, sacola plástica,
   caixa, garrafa, envelope, livro), louça, copos e talheres, e quatro rejeitos (fralda, papel
   higiênico, papel-toalha, curativo). Pessoas são localizadas à parte, só para o app não
   contornar uma pessoa como se fosse o objeto; móveis e outros objetos são ignorados.
2. **Classificação (deep learning):** alimentos são orgânicos, lata, sacola, caixa, garrafa,
   envelope e livro são recicláveis, e os quatro rejeitos vão no lixo comum pelo próprio nome.
   Nos outros casos (itens de material incerto, como copo, prato e talheres; itens sem nome
   certo; e a área analisada inteira) decidem dois classificadores:
   - o **classificador geral** YOLO11s-cls, pré-treinado no ImageNet (1000 classes, ~8 ms):
     quando ele reconhece com segurança um alimento (banana, laranja, milho, pão...) ou uma
     embalagem (garrafa, caixa, sacola...), a categoria vem do objeto;
   - senão, o **classificador da equipe**, a rede YOLO11n-cls treinada com cerca de 24 mil
     imagens de resíduos (~2,3 ms por recorte em CPU), decide orgânico ou reciclável.

   O geral corrige o ponto fraco do classificador da equipe, o orgânico sobre fundo liso: uma
   casca de banana em fundo branco saía "Reciclável 100%" (ver
   [histórico 06](docs/historico/06-classificador-geral.md)).

   **O app só mostra um nome quando tem certeza dele:** abaixo da nota mínima, ou nas classes
   que o detector confunde (cogumelo, flor, bebidas; maçã abaixo de 0,70), o item aparece como
   "Não identificado", só com a categoria. Se a área inteira tem 90% ou mais de uma classe que
   nenhum item detectado representa, entra o item **"Objeto principal"**. Com a câmera, as
   probabilidades são uma média dos últimos quadros, para não piscar.
3. **Segmentação (processamento de imagens clássico):** dentro da caixa de cada item, se a
   imagem estiver escura, o CLAHE realça o contraste no canal L; o filtro bilateral suaviza
   texturas sem borrar as bordas; o GrabCut (modelos de cor e corte em grafo), iniciado pela
   caixa do detector, ou o limiar de Otsu separa o objeto do fundo; a abertura e o fechamento
   morfológicos limpam a máscara; e o maior contorno externo dá a forma do objeto, desenhada com
   a cor da classe. Do contorno saem as **medidas do objeto** (área, perímetro, circularidade,
   solidez pelo casco convexo, proporção e inclinação pelo retângulo mínimo) e, da máscara, as
   cores dominantes por k-means. A variância do Laplaciano e o brilho médio dizem se a foto está
   tremida ou escura.

Além disso, o **Laboratório de PDI** (Ctrl+L) aplica 33 técnicas clássicas, com parâmetros
ajustáveis e histograma, à imagem atual ou à câmera ao vivo (ver [Uso](#app) e
[histórico 08](docs/historico/08-laboratorio-e-medidas.md)).

A segmentação é só visual: recortar a imagem por ela antes de classificar não melhorou o acerto
(ver [histórico 04](docs/historico/04-segmentacao.md)). Detalhes da detecção de vários itens em
[histórico 05](docs/historico/05-varios-itens.md), e do classificador geral em
[histórico 06](docs/historico/06-classificador-geral.md).

## Requisitos do trabalho

| Requisito | Como o projeto atende |
|---|---|
| OpenCV com deep learning | Três redes executadas com `cv2.dnn`: o classificador YOLO11n-cls treinado pela equipe, o detector YOLOv8s (Open Images V7, 601 classes) para vários itens e o classificador geral YOLO11s-cls (ImageNet, 1000 classes) como segunda opinião |
| Interface gráfica | [`scripts/app.py`](scripts/app.py) (Tkinter com tema Sun Valley, escuro ou claro): foto, vídeo, câmera ao vivo e imagem colada; painel com itens, lixeiras da coleta seletiva, a opinião de cada classificador, medidas do objeto e gráfico de desempenho; destaque do item clicado; avisos de foto tremida ou escura; Laboratório de PDI interativo; dicas em cada controle; salva o resultado; cabe em telas de projetor |
| Aplicabilidade prática | Diz se cada resíduo é orgânico, reciclável ou rejeito e onde descartar (cores da Resolução CONAMA 275/2001); com itens misturados, avisa para separar |
| Filtros e segmentação | Na análise: CLAHE, filtro bilateral, filtro gaussiano, Canny, limiar de Otsu, GrabCut, abertura e fechamento, contornos, casco convexo, retângulo mínimo, k-means de cores e variância do Laplaciano; "Mostrar etapas" exibe as 8 etapas. No Laboratório de PDI: 33 técnicas com parâmetros (gaussiano, mediana, bilateral, equalização, CLAHE, gama, unsharp mask, Sobel, Laplaciano, Canny, espectro de Fourier, passa-baixa e passa-alta na frequência, limiar fixo, Otsu e adaptativo, k-means, canais HSV/LAB/YCrCb, faixa HSV, erosão, dilatação, abertura, fechamento, gradiente morfológico, contornos, transformada de distância, watershed, cantos de Shi-Tomasi e Harris, ORB, Hough para círculos e retas, fluxo óptico de Lucas-Kanade), ruído na entrada, pipeline de técnicas encadeadas e histograma |
| Arquivos diferentes dos testados | Fotos JPG, PNG, BMP, WEBP e TIFF de qualquer tamanho (inclusive em tons de cinza, com transparência ou 16 bits), vídeos MP4, AVI, MOV, MKV e WEBM, webcam, celular (DroidCam) e área de transferência |
| Vídeo demonstrativo | [Vídeo de demonstração](#-vídeo-de-demonstração) |

## Estrutura

```
ccc-recicla.ai/
├── src/
│   ├── classificador.py          # orgânico x reciclável: pré-processamento + inferência ONNX com cv2.dnn
│   ├── detector.py               # vários itens: detector YOLOv8s (Open Images V7) + classificadores nos recortes
│   ├── geral.py                  # segunda opinião: classificador geral YOLO11s-cls (ImageNet)
│   ├── filtros.py                # técnicas do Laboratório de PDI, nitidez, brilho, CLAHE, cores dominantes
│   └── segmentacao.py            # contorno e medidas do objeto (CLAHE, GrabCut ou Otsu, morfologia)
├── scripts/
│   ├── app.py                    # app com interface gráfica: foto, vídeo ou câmera ao vivo
│   ├── classificar.py            # linha de comando: imagens, pastas ou câmera
│   ├── testar_segmentacao.py     # mosaico com as etapas da segmentação de cada foto
│   ├── preparar_classificacao.py # monta o dataset orgânico x reciclável
│   ├── combinar_datasets.py      # monta o dataset de detecção usado nos recortes
│   └── preparar_dataset.py       # funções de quase-duplicatas (pHash) usadas pelos outros
├── docs/historico/               # registro dos treinos e experimentos
├── models/                       # binario.onnx (equipe), detector.onnx (Open Images V7) e geral.onnx (ImageNet)
├── requirements.txt
└── README.md
```

## Instalação

Requisitos: Python 3.14 (testado com 3.14.6).

```bash
git clone https://github.com/JHenriqueMenezes/ccc-recicla.ai.git
cd ccc-recicla.ai

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

Os três modelos já vêm no repositório, em `models/`:

- `models/binario.onnx` (5,9 MB): o classificador treinado pela equipe; para gerar de novo, veja
  [Treinando o modelo](#treinando-o-modelo).
- `models/detector.onnx` (44 MB): o detector de vários itens, o YOLOv8s oficial da Ultralytics
  treinado no Open Images V7, exportado para ONNX. Sem ele o app funciona, mas sem a opção
  "Vários itens". Para gerar de novo:
  ```bash
  pip install ultralytics
  yolo export model=yolov8s-oiv7.pt format=onnx imgsz=640 opset=12
  ```
  e copie o `yolov8s-oiv7.onnx` para `models/detector.onnx`. O `src/detector.py` também aceita o
  YOLO11n do COCO (80 classes, `yolo11n.pt`): ele reconhece o modelo pelo número de classes.
- `models/geral.onnx` (26 MB): o classificador geral, o YOLO11s-cls oficial da Ultralytics
  treinado no ImageNet. Sem ele o app funciona, e só o classificador da equipe decide. Para
  gerar de novo: `yolo export model=yolo11s-cls.pt format=onnx imgsz=224 opset=12` e copie o
  `yolo11s-cls.onnx` para `models/geral.onnx`.

## Uso

### App

```bash
python scripts/app.py
python scripts/app.py --camera 0                                 # já abre com a webcam
python scripts/app.py --camera http://IP_DO_CELULAR:4747/video   # DroidCam
python scripts/app.py --tema claro                               # tema claro (melhor em projetor)
```

A janela abre maximizada, com tema escuro no estilo do Windows 11 (Sun Valley); o botão no
canto superior direito troca para o tema claro. O painel à direita mostra o resultado, os itens
encontrados, as lixeiras da coleta seletiva que servem para o resultado (acesas), as
probabilidades do classificador da equipe com a opinião do classificador geral logo abaixo, e o
tempo de cada etapa. Parar o mouse sobre qualquer controle mostra uma dica do
que ele faz, e a barra de status lista os atalhos (Ctrl+V, Ctrl+S, Ctrl+L, espaço, setas). Em telas
pequenas (projetor em 1280 × 720 ou 1024 × 768), o painel ganha barra de rolagem e o cabeçalho
esconde o subtítulo, para todos os controles continuarem visíveis.

- **Abrir arquivo** abre uma foto (JPG, PNG, BMP, WEBP ou TIFF) ou um vídeo (MP4, AVI,
  MOV, MKV ou WEBM, tocado no ritmo original e analisado quadro a quadro). Com fotos, `‹` e
  `›` (ou as setas do teclado) passam pelas outras fotos da mesma pasta.
- **Colar (Ctrl+V)** analisa uma imagem copiada (no navegador: botão direito > "Copiar
  imagem") ou um arquivo copiado no Explorador de Arquivos.
- **Ligar câmera** classifica o vídeo ao vivo. No campo ao lado vai o índice da webcam
  (`0`, `1`...) ou a URL do vídeo (DroidCam). Com a câmera, a confiança é uma média dos
  últimos quadros e o contorno é atualizado a cada segmentação terminada (com GrabCut,
  algumas vezes por segundo; com Otsu, quase todo quadro). O painel mostra os quadros por
  segundo e o tempo de cada etapa.
- **Capturar** (ou espaço) congela o quadro mais nítido dos últimos 12 da câmera ou do vídeo
  (maior variância do Laplaciano) e o analisa como foto.
- **Salvar** (Ctrl+S) grava o resultado (a imagem com contornos e etiquetas) em PNG ou JPEG, na
  resolução original.
- O resultado vem com a cor da lixeira e onde descartar (cores da Resolução CONAMA 275/2001:
  marrom para orgânico, azul, vermelho, verde e amarelo para os recicláveis, cinza para rejeito).
- **Área analisada** começa em 100% (imagem inteira). Diminuir o controle deslizante faz o
  app olhar só o centro da imagem, marcado por um retângulo.
- **Vários itens** localiza cada objeto conhecido com o detector e mostra a lista no painel,
  cada um com o nome, a classe e a confiança. Quando não há certeza do nome, o item aparece
  como "Não identificado", só com a classe. Com itens de classes diferentes juntos, o painel
  avisa para separar. Sem nenhum objeto conhecido, vale a área analisada inteira; um objeto que
  o detector não conhece pode aparecer como "Objeto principal". Quando o contorno da área inteira
  engloba uma pessoa, ele não é desenhado.
- **Destacar objeto** desenha o contorno de cada item com `src/segmentacao.py` (GrabCut ou
  Otsu, iniciados pela caixa do item). É só visual: a classificação não muda.
- **Mostrar etapas** exibe as 8 etapas da segmentação: original, CLAHE (só em imagem escura),
  filtro bilateral, bordas de Canny, máscara do GrabCut ou do Otsu, máscara depois da abertura
  e do fechamento, contorno com casco convexo e retângulo mínimo, e o objeto recortado.
- **Medidas do objeto** (no painel, com "Destacar objeto"): área, perímetro, circularidade,
  solidez, proporção, inclinação, cores dominantes e a nitidez e o brilho da imagem.
- **Laboratório de PDI** (botão no topo ou Ctrl+L) abre uma janela com 33 técnicas clássicas em
  nove grupos (suavização, realce, bordas, frequência, segmentação, cor, morfologia, forma e
  características). Cada uma tem parâmetros em controles deslizantes, a explicação do que faz (e
  onde o app a usa), o antes e depois lado a lado e o histograma. Dá para pôr **ruído na entrada**
  (gaussiano ou sal e pimenta) e comparar os filtros, e **encadear técnicas num pipeline** (ex.:
  CLAHE → gaussiano → Otsu → abertura → contornos). Com a câmera ou um vídeo, acompanha ao vivo,
  inclusive com **fluxo óptico de Lucas-Kanade** sobre cantos de Shi-Tomasi.
- **Filtro de entrada** (botão "◐ Filtro" no topo): Automático, Mais nitidez, Mais claridade, Clarear,
  Escurecer, Reduzir ruído ou Cores mais vivas. Vale para a foto e para cada quadro da câmera, antes da
  análise (no máximo ~15 ms por quadro de 720p). O Automático só corrige o que precisa: clareia e
  realça o contraste (gama e CLAHE) se a imagem estiver escura, e aumenta a nitidez (unsharp mask) se
  estiver borrada. O botão fica azul quando há um filtro ligado.
- **Clicar num item da lista** destaca o objeto na imagem (o resto escurece) e mostra as etapas e
  as medidas dele.
- **Desempenho:** gráfico com o tempo de cada etapa e, com a câmera, a curva de quadros por
  segundo. Com vários itens, a segmentação roda em paralelo (uma thread por item, ~3× mais
  rápido). A análise de uma foto roda fora da thread da interface: a janela não congela (o
  aviso "Analisando…" aparece sobre a imagem). **F11** deixa em tela cheia.
- Se a foto estiver tremida ou desfocada (variância do Laplaciano abaixo de 40) ou escura
  (brilho médio abaixo de 50), o painel avisa.
- Abaixo de 85% de confiança o app avisa que o modelo não tem certeza e lembra que rejeitos
  vão no lixo comum.

### Linha de comando

```bash
python scripts/classificar.py foto.jpg pasta_com_fotos/
python scripts/classificar.py --centro 0.6 pasta_com_fotos/
python scripts/classificar.py --camera 0 --centro 0.6                        # webcam; q para sair
python scripts/classificar.py --camera http://IP_DO_CELULAR:4747/video --centro 0.6   # DroidCam

python scripts/testar_segmentacao.py pasta_com_fotos/                  # mosaicos em outputs/segmentacao/
python scripts/testar_segmentacao.py pasta_com_fotos/ --metodo otsu --centro 1.0
```

### No código

```python
import cv2
from src.classificador import Classificador

clf = Classificador("models/binario.onnx")
classe, confianca = clf.classificar(cv2.imread("foto.jpg"))   # ("organico" | "reciclavel", 0.0-1.0)
```

## Treinando o modelo

O treino exige GPU e o Ultralytics (`pip install ultralytics`), que não fazem parte do
`requirements.txt` porque o app só precisa do OpenCV.

O modelo atual (`bin-c`, 30/11/2026) foi treinado assim (detalhes em
[histórico 07](docs/historico/07-retreino.md)):

1. **Baixe as fontes** (detalhes e licenças em [Dados](#dados)): Garbage Classification (12
   classes), RealWaste e uma cópia do Waste Classification Dataset (Mendeley), todos em
   arquivo único no Hugging Face, e uma amostra do Fruits-360 (até 30 fotos por fruta, em
   `<extra>/organico/`) para cobrir frutas e legumes em fundo branco.
2. **Monte o dataset:**
   ```bash
   python scripts/preparar_classificacao.py --gd <garbage-12> --realwaste <realwaste> \
       --mendeley <mendeley> --extra <extra> --excluir <fotos de teste> \
       --max-treino 12000 --output <cls-bin-c>
   ```
   O script junta as fontes, remove quase-duplicatas e imagens parecidas com as de teste,
   e divide 80/10/10 com semente fixa. (O modelo anterior, `bin-b`, usava também recortes do
   dataset de detecção `combinado-v1`, com `--deteccao`.)
3. **Treine e exporte** (RTX 3060 de 6 GB, ~15 min):
   ```bash
   yolo classify train data=<cls-bin-c> model=yolo11n-cls.pt imgsz=224 epochs=25 batch=64 workers=4 device=0
   yolo export model=<runs/.../best.pt> format=onnx imgsz=224 opset=12
   ```
   Copie o `best.onnx` para `models/binario.onnx`. Com 16 GB de RAM no Windows, `workers=8` e
   `batch=128` esgotaram a memória.

## Resultados

Classificador atual (`bin-c`, retreinado em 30/11/2026; ver
[histórico 07](docs/historico/07-retreino.md)):

| Teste | Acerto | Orgânico | Reciclável |
|---|---|---|---|
| Split de teste do `cls-bin-c` (3.415 imagens) | 96,5% | 96,0% | 97,0% |
| Fotos da internet de fora do treino, classificador sozinho (79) | 90% (71) | — | — |

Classificador anterior (`bin-b`):

| Teste | Acerto | Orgânico | Reciclável |
|---|---|---|---|
| Split de teste do dataset (4.547 imagens) | 96,9% | — | — |
| Fotos de fora do treino (86: internet, papel e fotos próprias) | 90% | 7/11 | 70/75 |
| Só imagens do Mendeley (2.289) | 95% | 96% | 94% |
| Fotos da internet de fora do treino, classificador sozinho (79) | 85% (67) | — | — |

- Inferência em CPU (OpenCV 5.0, `cv2.dnn`): ~2,3 ms por imagem.
- O teste com fotos de fora tem só 11 orgânicos; esse número ainda é pouco confiável.
- Pontos fracos observados: casca de banana sobre fundo liso (sai como reciclável) e
  recicláveis sobre grama ou com comida dentro, como caixa de ovos com ovos (saem como orgânico).
- **App completo com fotos da internet** (área de 100%, "Vários itens" ligado), em fotos
  públicas do Wikimedia Commons com um tipo só de resíduo, que nenhuma etapa do projeto tinha
  visto. "Em parte": a classe certa junto com algum item da outra.

  | Conjunto | Antes | Com o classificador geral | E com o `bin-c` |
  |---|---|---|---|
  | Teste (37 fotos; usado para ajustar as regras) | 30 certas, 2 em parte, 5 erradas | 32 certas, 2 em parte, 3 erradas | 33 certas, 1 em parte, 3 erradas |
  | Validação (42 fotos; só para conferir) | 37 certas, 3 em parte, 2 erradas | 39 certas, 3 em parte, 0 erradas | 39 certas, 3 em parte, 0 erradas |

  O classificador geral corrigiu casca de banana e melancia em fundo branco, espiga de milho e
  casca de cebola; o retreino, a melancia inteira vista de cima. Ainda erram: cascas de legumes
  dentro de uma sacola plástica e papel amassado (verde, e um na mão). Detalhes em
  [histórico 05](docs/historico/05-varios-itens.md#teste-com-fotos-da-internet) e
  [histórico 06](docs/historico/06-classificador-geral.md).

Detalhes em [`docs/historico/03-classificador-binario.md`](docs/historico/03-classificador-binario.md).

**Segmentação:** nas 86 fotos de fora do treino, o objeto foi localizado em 83 com GrabCut
(~390 ms por imagem em CPU) e em 83 com Otsu (~4 ms). Recortar a imagem pela segmentação
antes de classificar não superou a imagem inteira, então ela é usada só para destacar o
objeto. Detalhes em [`docs/historico/04-segmentacao.md`](docs/historico/04-segmentacao.md).

## Dados

| Dataset | Uso | Licença |
|---|---|---|
| [Waste Classification Dataset](https://data.mendeley.com/datasets/n3gtgm9jxj/3) (Mendeley Data); no `bin-c`, baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/bryandts/waste_organic_anorganic_classification) | orgânico e reciclável | CC BY 4.0 |
| [Garbage Dataset](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) (Kaggle, Suman Kunwar), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/maronnello/waste-garbage-management-dataset) | biological, paper, cardboard, plastic, glass, metal (`bin-b`) | MIT |
| [Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) (Kaggle, Mostafa Mohamed), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/NeoAivara/Waste_Classification_data) | biological, paper, cardboard, plastic, metal e os três vidros (`bin-c`) | ODbL |
| [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/shahzaibvohra/realwaste) | Food Organics, Vegetation, Paper, Cardboard, Plastic, Glass, Metal | CC BY 4.0 |
| [Fruits-360](https://github.com/fruits-360) (Mureșan e Oltean), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/PedroSampaio/fruits-360) | orgânico: frutas e legumes em fundo branco (`bin-c`) | CC BY-SA 4.0 |
| [Recyclable Waste Detection](https://universe.roboflow.com/recycle/recyclable-waste-detection) (Roboflow) | recortes dos objetos (via `combinado-v1`, `bin-b`) | CC BY 4.0 |
| [Garbage Classification 3](https://universe.roboflow.com/material-identification/garbage-classification-3) (Roboflow) | recortes dos objetos (via `combinado-v1`, `bin-b`) | CC BY 4.0 |

Citações:
- Waste Classification Dataset (exigida pela licença): Nnamoko, N., Barrowclough, J. e
  Procter, J. (2022). *Solid Waste Image Classification Using Deep Convolutional Neural
  Network*. Infrastructures, 7(4), 47.
  [doi:10.3390/infrastructures7040047](https://doi.org/10.3390/infrastructures7040047).
  Dataset: [doi:10.17632/n3gtgm9jxj.3](https://doi.org/10.17632/n3gtgm9jxj.3).
- Garbage Dataset (pedida pelo autor): Kunwar, S. (2023). *Garbage Dataset*. Kaggle.
  [doi:10.34740/KAGGLE/DS/2814684](https://doi.org/10.34740/KAGGLE/DS/2814684).

Modelos de base: [YOLO11n-cls](https://docs.ultralytics.com/models/yolo11/) (classificador da
equipe), [YOLOv8s-oiv7](https://docs.ultralytics.com/datasets/detect/open-images-v7/) (detector,
pesos oficiais treinados no [Open Images V7](https://storage.googleapis.com/openimages/web/index.html))
e [YOLO11s-cls](https://docs.ultralytics.com/models/yolo11/) (classificador geral, pesos oficiais
treinados no [ImageNet](https://www.image-net.org/)), da Ultralytics (licença AGPL-3.0). Tema da interface: [Sun Valley ttk](https://github.com/rdbende/Sun-Valley-ttk-theme)
(licença MIT).
