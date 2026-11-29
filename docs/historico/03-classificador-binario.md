# 03 — Classificador binário orgânico × reciclável (`bin-b`)

> **Data:** 23 a 29 de novembro de 2026
> **Resultado:** o projeto passou de detecção por material para **classificação de imagem em
> orgânico ou reciclável**. O modelo mantido é o `bin-b`, salvo como `models/binario.onnx`.

## Ponto de partida

O detector do [segundo treino](02-segundo-treino.md) (mAP50 0,919 no teste) não reconheceu bem os
objetos em imagens selecionadas da internet, e acertou o material em 14 de 46 fotos da internet (30%). Daí a troca para **classificação**: o modelo recebe a imagem e responde uma classe.

## Fotos de teste de fora do treino

| Conjunto | Conteúdo |
|---|---|
| 46 fotos da internet | Wikimedia Commons, conferidas uma a uma: papel 7, plástico 10, vidro 11, metal 7, orgânico 11 |
| 29 fotos de papel | segunda coleta no Wikimedia Commons, conferidas uma a uma |
| 11 fotos próprias | tiradas pelo autor, com o objeto na mão: plástico 3, metal 5, vidro 2, papel 1 |

As imagens de treino quase iguais a essas fotos (pHash, Hamming ≤ 6) foram removidas dos datasets.

## Dataset `cls-bin-b`

Gerado por `scripts/preparar_classificacao.py` com `--max-treino 12000` e semente 42.

| Fonte | Orgânico | Reciclável | Licença |
|---|---|---|---|
| Waste Classification Dataset (Mendeley, DOI 10.17632/n3gtgm9jxj.3) | `organic` (13.880) | `recyclable` (10.825) | CC BY 4.0 |
| Garbage Dataset (espelho `maronnello/waste-garbage-management-dataset`) | `biological` | `paper`, `cardboard`, `plastic`, `glass`, `metal` | MIT (espelho) |
| RealWaste (espelho `shahzaibvohra/realwaste`) | `Food Organics`, `Vegetation` | `Paper`, `Cardboard`, `Plastic`, `Glass`, `Metal` | CC BY 4.0 |
| Recortes do `combinado-v1` (margem de 15%, até 3 por imagem, lado ≥ 48 px) | `organico` | `papel`, `plastico`, `vidro`, `metal` | ver datasets de origem |

O Mendeley é uma versão do Kaggle "Waste Classification data" (Sashaank Sekar) sem 372 imagens
em modo de cor paleta. Numa amostra de 64 imagens, a parte reciclável trazia itens fora da
classe (cortinas, cartazes, desenho, pizza na caixa), e a parte orgânica trazia muita comida
pronta e ingredientes.

| Classe | Treino (det / gd / md / rw) | Validação | Teste |
|---|---|---|---|
| orgânico | 12.000 (2.100 / 646 / 8.727 / 527) | 1.813 | 1.809 |
| reciclável | 12.000 (2.870 / 3.416 / 4.458 / 1.256) | 2.731 | 2.738 |
| **total** | **24.000** | **4.544** | **4.547** |

Na deduplicação, 2.160 imagens quase duplicadas e 362 de grupos com classes conflitantes foram
removidas, além de 934 parecidas com as fotos de teste. O treino ficou limitado a 12.000 por
classe (2.484 orgânicos e 9.868 recicláveis de sobra).

## Treino

```bash
yolo classify train data=<cls-bin-b> model=yolo11n-cls.pt imgsz=224 epochs=40 patience=10 batch=128 device=0
yolo export model=<bin-b>/weights/best.pt format=onnx imgsz=224 opset=12
```

- Ultralytics 8.4.201, torch 2.15.0+cu134, RTX 5060 Ti 16 GB.
- `optimizer=auto` escolheu AdamW (lr 0,001667). Aumento de dados padrão do Ultralytics
  (RandAugment, `erasing=0.4`, `fliplr=0.5`).
- 40 épocas em 0,166 h (~10 min). Top-1 de validação 0,970 (melhor época: 37).
- ONNX: 5,9 MB, `opset=12`. Inferência em CPU com `cv2.dnn` (OpenCV 5.0.0): 2,3 ms por imagem.

## Resultados

| Teste | Acerto |
|---|---|
| Split de teste do `cls-bin-b` (4.547) | 96,9% |
| Só as imagens do Mendeley (2.289) | 95% (orgânico 96%, reciclável 94%) |
| Fotos de fora do treino (86) | 90% (orgânico 7 de 11, reciclável 70 de 75) |

Erros do `bin-b` nas fotos de fora:

| Real | Previsto | Fotos |
|---|---|---|
| orgânico | reciclável | cascas de banana: sobre fundo branco, sobre um banco e na mão |
| reciclável | orgânico | latas amassadas sobre grama e galhos; papel verde amassado; caixas de ovo com ovos |
