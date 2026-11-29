# Recicla.ai

Classificação de resíduos domésticos em **orgânico** ou **reciclável** com visão
computacional. O projeto usa um classificador YOLO leve (`yolo11n-cls`) exportado para
ONNX e executado com OpenCV (`cv2.dnn`).

O app recebe uma foto, um vídeo ou a imagem da câmera, classifica o que está na região
central e mostra a resposta com a confiança e onde descartar. O objeto é destacado na imagem
com segmentação clássica (filtro bilateral, GrabCut ou Otsu, morfologia e contornos), sem rede
neural.

> O modelo separa **orgânico** (restos de comida, cascas, folhas) de **reciclável**
> (papel, papelão, plástico, vidro e metal). Em **rejeitos**, como fralda, papel higiênico e
> guardanapo sujo, a taxa de acerto é menor; esses itens vão no lixo comum.

Trabalho prático de **CCC309 – Processamento de Imagens e Visão Computacional** (UPF, 2026/2),
Prof. Dr. Rafael Rieder. Equipe: João Henrique Menezes, Guilherme Vieira e Pablo.

## 🎥 Vídeo de demonstração

Ainda não

## Como funciona

```mermaid
flowchart LR
    E["Foto, vídeo,<br/>câmera ou Ctrl+V"] --> C["Recorte central"]
    C --> P["224 x 224, RGB, 0 a 1"]
    P --> D["YOLO11n-cls (ONNX)<br/>no cv2.dnn"]
    D --> R["Orgânico ou reciclável<br/>+ confiança"]
    E --> Z["Redução para<br/>até 400 px"]
    Z --> F["Filtro bilateral"]
    F --> S["GrabCut ou Otsu"]
    S --> M["Abertura e fechamento<br/>morfológicos"]
    M --> K["Maior contorno"]
    K --> V["Contorno e rótulo<br/>desenhados na imagem"]
    R --> V
```

São dois caminhos sobre a mesma imagem:

1. **Classificação (deep learning):** a região central vai para uma rede YOLO11n-cls treinada
   pela equipe com cerca de 24 mil imagens, exportada para ONNX e executada pelo módulo `dnn` do
   OpenCV, em CPU (~2,3 ms por imagem). Com a câmera, a confiança é uma média dos últimos quadros,
   para a resposta não piscar.
2. **Segmentação (processamento de imagens clássico):** o filtro bilateral suaviza texturas
   sem borrar as bordas; o GrabCut (modelos de cor e corte em grafo) ou o limiar de Otsu separa
   o objeto do fundo; a abertura e o fechamento morfológicos limpam a máscara; e o maior
   contorno externo dá a forma e a caixa do objeto, desenhadas com a cor da classe.

A segmentação é só visual: recortar a imagem por ela antes de classificar não melhorou o acerto
(ver [histórico 04](docs/historico/04-segmentacao.md)).

## Requisitos do trabalho

| Requisito | Como o projeto atende |
|---|---|
| OpenCV com deep learning | Rede YOLO11n-cls treinada pela equipe, executada com `cv2.dnn` |
| Interface gráfica | [`scripts/app.py`](scripts/app.py) (Tkinter): foto, vídeo, câmera ao vivo e imagem colada |
| Aplicabilidade prática | Diz se o resíduo é orgânico ou reciclável e onde descartar (cores da Resolução CONAMA 275/2001) |
| Filtros e segmentação | Filtro bilateral, filtro gaussiano, limiar de Otsu, GrabCut, morfologia e contornos; "Mostrar etapas" exibe cada etapa |
| Arquivos diferentes dos testados | Fotos JPG, PNG, BMP, WEBP e TIFF de qualquer tamanho (inclusive em tons de cinza, com transparência ou 16 bits), vídeos MP4, AVI, MOV, MKV e WEBM, webcam, celular (DroidCam) e área de transferência |
| Vídeo demonstrativo | [Vídeo de demonstração](#-vídeo-de-demonstração) |

## Estrutura

```
ccc-recicla.ai/
├── src/
│   ├── classificador.py          # pré-processamento + inferência ONNX com cv2.dnn
│   └── segmentacao.py            # localização do objeto (GrabCut ou Otsu, morfologia, contorno)
├── scripts/
│   ├── app.py                    # app com interface gráfica: foto, vídeo ou câmera ao vivo
│   ├── classificar.py            # linha de comando: imagens, pastas ou câmera
│   ├── testar_segmentacao.py     # mosaico com as etapas da segmentação de cada foto
│   ├── preparar_classificacao.py # monta o dataset orgânico x reciclável
│   ├── combinar_datasets.py      # monta o dataset de detecção usado nos recortes
│   └── preparar_dataset.py       # funções de quase-duplicatas (pHash) usadas pelos outros
├── docs/historico/               # registro dos treinos e experimentos
├── models/                       # pesos (.onnx) — não versionados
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

O modelo fica em `models/binario.onnx` (5,9 MB). Ele não é versionado no Git; veja
[Treinando o modelo](#treinando-o-modelo) para gerá-lo.

## Uso

### App

```bash
python scripts/app.py
python scripts/app.py --camera 0                                 # já abre com a webcam
python scripts/app.py --camera http://IP_DO_CELULAR:4747/video   # DroidCam
```

- **Abrir arquivo...** abre uma foto (JPG, PNG, BMP, WEBP ou TIFF) ou um vídeo (MP4, AVI,
  MOV, MKV ou WEBM, tocado no ritmo original e analisado quadro a quadro). Com fotos, `<` e
  `>` (ou as setas do teclado) passam pelas outras fotos da mesma pasta.
- **Colar (Ctrl+V)** analisa uma imagem copiada (no navegador: botão direito > "Copiar
  imagem") ou um arquivo copiado no Explorador de Arquivos.
- **Ligar câmera** classifica o vídeo ao vivo. No campo ao lado vai o índice da webcam
  (`0`, `1`...) ou a URL do vídeo (DroidCam). Com a câmera, a confiança é uma média dos
  últimos quadros e o contorno é atualizado a cada segmentação terminada (com GrabCut,
  algumas vezes por segundo; com Otsu, quase todo quadro). O painel mostra os quadros por
  segundo e o tempo de cada etapa.
- **Capturar** (ou espaço) congela o quadro atual da câmera ou do vídeo e o analisa como foto.
- O resultado vem com a cor da lixeira e onde descartar (marrom para orgânico; coleta
  seletiva para reciclável, cores da Resolução CONAMA 275/2001).
- **Usar só o centro** classifica apenas o que está dentro do retângulo; o controle
  deslizante muda o tamanho dele. Funciona melhor com o objeto grande e centralizado.
- **Destacar objeto** localiza o objeto com `src/segmentacao.py` (GrabCut ou Otsu) e
  desenha o contorno com a classe e a confiança. É só visual: a classificação não muda.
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
