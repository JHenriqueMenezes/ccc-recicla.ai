# 07 — Retreino do classificador da equipe (`bin-c`)

> **Data:** 30 de novembro de 2026
> **Resultado:** novo `models/binario.onnx` (YOLO11n-cls, mesma arquitetura e mesmo
> pré-processamento do `bin-b`), treinado com as mesmas fontes de dados e mais uma amostra do
> Fruits-360 (frutas e legumes em fundo branco). Nas 79 fotos da internet que nenhum modelo
> viu, o classificador sozinho foi de 67 para 71 acertos; no split de teste do dataset novo,
> 96,5%.

## Motivo

O ponto fraco do `bin-b` (ver [histórico 03](03-classificador-binario.md) e
[histórico 06](06-classificador-geral.md)) é o orgânico sobre fundo liso, que sai reciclável:
casca de banana em fundo branco, melancia. Nas fontes de treino, quase todo objeto isolado em
fundo branco é reciclável (garrafa, lata, papel), e quase todo orgânico é um monte de comida.

## Dados

O mesmo `scripts/preparar_classificacao.py` do `bin-b`, com uma opção nova, `--extra`, para
pastas `organico/` e `reciclavel/` de fontes adicionais:

| Fonte | Diferença em relação ao `bin-b` |
|---|---|
| Waste Classification Dataset (Mendeley) | igual (25.077 imagens; baixado de uma cópia no Hugging Face, porque o site do Mendeley estava fora do ar) |
| Garbage Dataset (Kaggle, Suman Kunwar) | trocado pelo Garbage Classification de 12 classes (Kaggle, Mostafa Mohamed), uma das fontes que ele junta, em arquivo único: a cópia com 19.764 arquivos soltos baixaria em ~3 horas |
| RealWaste | igual (4.752 imagens) |
| Recortes do `combinado-v1` (`--deteccao`) | não usados (o dataset de detecção fica com o João) |
| **Fruits-360** (`--extra`) | **novo:** até 30 fotos por fruta ou legume, espalhadas pela rotação (3.390 de 113 tipos) |

Com `--excluir` apontando para as 82 fotos de teste da internet (históricos 05 e 06), o script
descartou 1.447 fotos do Fruits-360 parecidas demais com elas (frutas centradas em fundo
branco). Sobraram 1.294 do Fruits-360. Depois das quase-duplicatas e do limite de 12 mil por
classe: 24.000 de treino, 3.415 de validação e 3.415 de teste.

## Treino

```bash
yolo classify train data=cls-bin-c model=yolo11n-cls.pt imgsz=224 epochs=25 batch=64 workers=4 device=0
```

Numa RTX 3060 Laptop (6 GB): ~35 s por época, 15 minutos no total. Duas tentativas falharam
antes:

- `batch=128` e `workers=8`: falta de memória ao salvar a 1ª época. Com 16 GB de RAM, oito
  processos de leitura com o PyTorch carregado esgotam a memória no Windows.
- `patience=8`: a validação oscila nas primeiras épocas (96,3% → 88,6% → 96,3%), e a parada
  antecipada encerrou o treino na 10ª época guardando o modelo da 1ª. Com 25 épocas fixas, a
  validação terminou em 96,4%.

## Resultados

As 79 fotos da internet (37 do conjunto de teste e 42 do de validação dos históricos 05 e 06,
cada uma com um tipo só de resíduo) não entraram no treino de nenhum dos dois modelos.

| | `bin-b` (anterior) | `bin-c` (novo) |
|---|---|---|
| Classificador sozinho na imagem inteira, 79 fotos | 67 (85%) | **71 (90%)** |
| App completo (com detector e classificador geral), 79 fotos | 71 certas, 5 em parte, 3 erradas | **72 certas, 4 em parte, 3 erradas** |
| Split de teste do `cls-bin-c` (3.415) | 98,4%\* | **96,5%** (orgânico 96,0%, reciclável 97,0%) |
| Fotos do Fruits-360 no split de teste (137) | 135 | 137 |

\* Inflado: o `bin-b` foi treinado com as mesmas fontes, e parte dessas imagens de teste
provavelmente estava no treino dele. A comparação justa é a das 79 fotos.

O que mudou no app completo: a melancia inteira vista de cima, que saía reciclável, agora sai
orgânica, e a pilha de latas e um frasco de detergente deixaram de ter um item errado. Em
compensação, um papel amassado na mão passou a sair orgânico. Continuam errados as cascas de
legumes dentro de uma sacola plástica e o papel amassado verde.

A diferença entre os dois modelos é de poucas fotos, num conjunto pequeno: ela mostra a
direção, não uma taxa de acerto precisa.

## Limitações

- O Fruits-360 tem fotos de 100 × 100 px, todas de frutas inteiras em fundo branco; cascas e
  restos continuam vindo das outras fontes.
- Sem os recortes do `combinado-v1`, o `bin-c` viu menos objetos recortados do que o `bin-b`.
