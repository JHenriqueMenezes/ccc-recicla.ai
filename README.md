# Recicla.ai

Separação de resíduos domésticos em **orgânico**, **reciclável** ou **rejeito** com visão
computacional. O projeto usa um classificador YOLO leve (`yolo11n-cls`) treinado pela equipe e
um detector YOLOv8s pré-treinado, ambos exportados para ONNX e executados com OpenCV (`cv2.dnn`).

O app recebe uma foto, um vídeo ou a imagem da câmera e mostra a resposta com a confiança e
onde descartar. Quando a imagem tem **vários itens** (por exemplo, uma casca de banana dentro
de uma garrafa), um detector com 601 classes localiza e nomeia cada um, e o classificador decide
orgânico ou reciclável nos itens de material incerto. Os objetos são contornados com segmentação
clássica (filtro bilateral, GrabCut ou Otsu, morfologia e contornos), sem rede neural.

> O classificador separa **orgânico** (restos de comida, cascas, folhas) de **reciclável**
> (papel, papelão, plástico, vidro e metal). **Rejeitos** (fralda, papel higiênico, papel-toalha,
> curativo) vão no lixo comum: o detector reconhece esses quatro; outros rejeitos, como
> guardanapo sujo, o app não reconhece.

Trabalho prático de **CCC309 – Processamento de Imagens e Visão Computacional** (UPF, 2026/2),
Prof. Dr. Rafael Rieder. Equipe: João Menezes, Guilherme Vieira e Pablo Jung.

## 🎥 Vídeo de demonstração

Ainda não

## Como funciona

```mermaid
flowchart LR
    E["Foto, vídeo,<br/>câmera ou Ctrl+V"] --> A["Área analisada<br/>(100% = imagem inteira)"]
    A --> T["Detector YOLOv8s<br/>(Open Images V7, 601 classes)<br/>no cv2.dnn"]
    T -->|"cada item"| I{"Nome com certeza e<br/>categoria conhecida?"}
    I -->|"alimento / lata, sacola,<br/>caixa, garrafa / fralda,<br/>papel higiênico"| O["Orgânico / reciclável /<br/>rejeito pelo nome"]
    I -->|"copo, prato, talheres...<br/>ou sem certeza do nome"| C["Classificador YOLO11n-cls<br/>no recorte do item"]
    A --> C2["Classificador YOLO11n-cls<br/>na área toda"]
    C --> R["Classe + confiança"]
    C2 -->|"nenhum item conhecido<br/>ou objeto principal"| R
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
   e diz o que são. São usadas 107 classes: 74 alimentos (banana, maçã, limão, tomate, pão, ovo,
   peru, frango, pizza, salada, comida em geral...), embalagens (lata, sacola plástica, caixa,
   garrafa, envelope, livro), louça, copos e talheres, e quatro rejeitos (fralda, papel
   higiênico, papel-toalha, curativo). Pessoas, móveis e outros objetos são ignorados.
2. **Classificação (deep learning):** a rede YOLO11n-cls treinada pela equipe com cerca de 24
   mil imagens de resíduos (~2,3 ms por recorte em CPU) decide orgânico ou reciclável no recorte
   dos itens de material incerto (copo, caneca, prato, talheres, bebidas). Alimentos são
   orgânicos, lata, sacola, caixa, garrafa, envelope e livro são recicláveis, e os quatro
   rejeitos vão no lixo comum pelo próprio nome. **Se o detector não tem certeza do nome (nota
   abaixo de 0,40), o item não recebe nome:** aparece como "Não identificado" e só o
   classificador decide (por exemplo, um peru assado, que o detector só reconhece como "comida"
   com nota 0,23). O classificador também olha a área analisada inteira: se o detector não
   reconhece nenhum objeto, vale essa resposta; e se ela tem 90% ou mais de uma classe que nenhum
   item detectado representa, entra o item **"Objeto principal"**. Com a câmera, a confiança é
   uma média dos últimos quadros, para não piscar.
3. **Segmentação (processamento de imagens clássico):** dentro da caixa de cada item, o filtro
   bilateral suaviza texturas sem borrar as bordas; o GrabCut (modelos de cor e corte em grafo),
   iniciado pela caixa do detector, ou o limiar de Otsu separa o objeto do fundo; a abertura e o
   fechamento morfológicos limpam a máscara; e o maior contorno externo dá a forma do objeto,
   desenhada com a cor da classe.

A segmentação é só visual: recortar a imagem por ela antes de classificar não melhorou o acerto
(ver [histórico 04](docs/historico/04-segmentacao.md)). Detalhes da detecção de vários itens em
[histórico 05](docs/historico/05-varios-itens.md).

## Requisitos do trabalho

| Requisito | Como o projeto atende |
|---|---|
| OpenCV com deep learning | Duas redes executadas com `cv2.dnn`: o classificador YOLO11n-cls treinado pela equipe e o detector YOLOv8s (Open Images V7, 601 classes) para vários itens |
| Interface gráfica | [`scripts/app.py`](scripts/app.py) (Tkinter com tema Sun Valley, escuro ou claro): foto, vídeo, câmera ao vivo e imagem colada; painel com itens, lixeiras da coleta seletiva, probabilidades e desempenho; dicas em cada controle; salva o resultado |
| Aplicabilidade prática | Diz se cada resíduo é orgânico, reciclável ou rejeito e onde descartar (cores da Resolução CONAMA 275/2001); com itens misturados, avisa para separar |
| Filtros e segmentação | Filtro bilateral, filtro gaussiano, limiar de Otsu, GrabCut, morfologia e contornos; "Mostrar etapas" exibe cada etapa |
| Arquivos diferentes dos testados | Fotos JPG, PNG, BMP, WEBP e TIFF de qualquer tamanho (inclusive em tons de cinza, com transparência ou 16 bits), vídeos MP4, AVI, MOV, MKV e WEBM, webcam, celular (DroidCam) e área de transferência |
| Vídeo demonstrativo | [Vídeo de demonstração](#-vídeo-de-demonstração) |

## Estrutura

```
ccc-recicla.ai/
├── src/
│   ├── classificador.py          # orgânico x reciclável: pré-processamento + inferência ONNX com cv2.dnn
│   ├── detector.py               # vários itens: detector YOLOv8s (Open Images V7) + classificador nos recortes
│   └── segmentacao.py            # contorno do objeto (GrabCut ou Otsu, morfologia, contorno)
├── scripts/
│   ├── app.py                    # app com interface gráfica: foto, vídeo ou câmera ao vivo
│   ├── classificar.py            # linha de comando: imagens, pastas ou câmera
│   ├── testar_segmentacao.py     # mosaico com as etapas da segmentação de cada foto
│   ├── preparar_classificacao.py # monta o dataset orgânico x reciclável
│   ├── combinar_datasets.py      # monta o dataset de detecção usado nos recortes
│   └── preparar_dataset.py       # funções de quase-duplicatas (pHash) usadas pelos outros
├── docs/historico/               # registro dos treinos e experimentos
├── models/                       # binario.onnx (classificador) e detector.onnx (YOLOv8s Open Images V7)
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

Os dois modelos já vêm no repositório, em `models/`:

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
probabilidades e o tempo de cada etapa. Parar o mouse sobre qualquer controle mostra uma dica do
que ele faz, e a barra de status lista os atalhos (Ctrl+V, Ctrl+S, espaço, setas).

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
- **Capturar** (ou espaço) congela o quadro atual da câmera ou do vídeo e o analisa como foto.
- **Salvar** (Ctrl+S) grava o resultado (a imagem com contornos e etiquetas) em PNG ou JPEG, na
  resolução original.
- O resultado vem com a cor da lixeira e onde descartar (cores da Resolução CONAMA 275/2001:
  marrom para orgânico, azul, vermelho, verde e amarelo para os recicláveis, cinza para rejeito).
- **Área analisada** começa em 100% (imagem inteira). Diminuir o controle deslizante faz o
  app olhar só o centro da imagem, marcado por um retângulo.
- **Vários itens** localiza cada objeto conhecido com o detector e mostra a lista no painel,
  cada um com o nome, a classe e a confiança. Quando o detector não tem certeza do nome, o item
  aparece como "Não identificado", só com a classe dada pelo classificador. Com itens de classes
  diferentes juntos, o painel avisa para separar. Sem nenhum objeto conhecido, vale a área
  analisada inteira; um objeto que o detector não conhece pode aparecer como "Objeto principal".
- **Destacar objeto** desenha o contorno de cada item com `src/segmentacao.py` (GrabCut ou
  Otsu, iniciados pela caixa do item). É só visual: a classificação não muda.
- **Mostrar etapas** exibe as etapas da segmentação (original, filtrada, máscara e contorno).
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

1. **Baixe as fontes** (detalhes e licenças em [Dados](#dados)): Garbage Dataset e
   RealWaste (Hugging Face), Waste Classification Dataset (Mendeley) e o dataset de
   detecção `combinado-v1` (gerado por `scripts/combinar_datasets.py`, ver
   `docs/historico/02-segundo-treino.md`).
2. **Monte o dataset:**
   ```bash
   python scripts/preparar_classificacao.py --gd <gd-hf> --realwaste <realwaste-hf> \
       --mendeley <mendeley-waste/extraido> --deteccao <combinado-v1> \
       --excluir <fotos de teste> --max-treino 12000 --output <cls-bin-b>
   ```
   O script junta as fontes, remove quase-duplicatas e imagens parecidas com as de teste,
   e divide 80/10/10 com semente fixa.
3. **Treine e exporte:**
   ```bash
   yolo classify train data=<cls-bin-b> model=yolo11n-cls.pt imgsz=224 epochs=40 patience=10 batch=128 device=0
   yolo export model=<runs/.../best.pt> format=onnx imgsz=224 opset=12
   ```
   Copie o `best.onnx` para `models/binario.onnx`.

## Resultados

| Teste | Acerto | Orgânico | Reciclável |
|---|---|---|---|
| Split de teste do dataset (4.547 imagens) | 96,9% | — | — |
| Fotos de fora do treino (86: internet, papel e fotos próprias) | 90% | 7/11 | 70/75 |
| Só imagens do Mendeley (2.289) | 95% | 96% | 94% |

- Inferência em CPU (OpenCV 5.0, `cv2.dnn`): ~2,3 ms por imagem.
- O teste com fotos de fora tem só 11 orgânicos; esse número ainda é pouco confiável.
- Pontos fracos observados: casca de banana sobre fundo liso (sai como reciclável) e
  recicláveis sobre grama ou com comida dentro, como caixa de ovos com ovos (saem como orgânico).

Detalhes em [`docs/historico/03-classificador-binario.md`](docs/historico/03-classificador-binario.md).

**Segmentação:** nas 86 fotos de fora do treino, o objeto foi localizado em 83 com GrabCut
(~390 ms por imagem em CPU) e em 83 com Otsu (~4 ms). Recortar a imagem pela segmentação
antes de classificar não superou a imagem inteira, então ela é usada só para destacar o
objeto. Detalhes em [`docs/historico/04-segmentacao.md`](docs/historico/04-segmentacao.md).

## Dados

| Dataset | Uso | Licença |
|---|---|---|
| [Waste Classification Dataset](https://data.mendeley.com/datasets/n3gtgm9jxj/3) (Mendeley Data) | orgânico e reciclável | CC BY 4.0 |
| [Garbage Dataset](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) (Kaggle, Suman Kunwar), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/maronnello/waste-garbage-management-dataset) | biological, paper, cardboard, plastic, glass, metal | MIT |
| [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), baixado de uma [cópia no Hugging Face](https://huggingface.co/datasets/shahzaibvohra/realwaste) | Food Organics, Vegetation, Paper, Cardboard, Plastic, Glass, Metal | CC BY 4.0 |
| [Recyclable Waste Detection](https://universe.roboflow.com/recycle/recyclable-waste-detection) (Roboflow) | recortes dos objetos (via `combinado-v1`) | CC BY 4.0 |
| [Garbage Classification 3](https://universe.roboflow.com/material-identification/garbage-classification-3) (Roboflow) | recortes dos objetos (via `combinado-v1`) | CC BY 4.0 |

Citações:
- Waste Classification Dataset (exigida pela licença): Nnamoko, N., Barrowclough, J. e
  Procter, J. (2022). *Solid Waste Image Classification Using Deep Convolutional Neural
  Network*. Infrastructures, 7(4), 47.
  [doi:10.3390/infrastructures7040047](https://doi.org/10.3390/infrastructures7040047).
  Dataset: [doi:10.17632/n3gtgm9jxj.3](https://doi.org/10.17632/n3gtgm9jxj.3).
- Garbage Dataset (pedida pelo autor): Kunwar, S. (2023). *Garbage Dataset*. Kaggle.
  [doi:10.34740/KAGGLE/DS/2814684](https://doi.org/10.34740/KAGGLE/DS/2814684).

Modelos de base: [YOLO11n-cls](https://docs.ultralytics.com/models/yolo11/) (classificador) e
[YOLOv8s-oiv7](https://docs.ultralytics.com/datasets/detect/open-images-v7/) (detector, pesos
oficiais treinados no [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)),
da Ultralytics (licença AGPL-3.0). Tema da interface: [Sun Valley ttk](https://github.com/rdbende/Sun-Valley-ttk-theme)
(licença MIT).
