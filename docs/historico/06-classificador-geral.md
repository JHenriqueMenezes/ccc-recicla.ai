# 06 — Classificador geral como segunda opinião (`src/geral.py`)

> **Data:** 30 de novembro de 2026
> **Resultado:** um YOLO11s-cls pré-treinado no ImageNet (1000 classes), executado com
> `cv2.dnn`, decide a categoria quando reconhece com segurança um alimento ou uma embalagem;
> senão, decide o classificador da equipe. Nas fotos de validação, que nenhuma regra viu, os
> erros caíram de 2 para 0 (39 de 42 certas). Os nomes ficaram mais conservadores, e o app não
> contorna mais pessoas como se fossem o objeto.

## Motivo

Testando o app com fotos da internet (ver [histórico 05](05-varios-itens.md#teste-com-fotos-da-internet)),
apareceram quatro problemas:

1. **Orgânico sobre fundo liso saía reciclável.** Uma casca de banana em fundo branco deu
   "Reciclável 100%", e duas melancias também. O detector não ajuda: ele vê a casca como
   "acessório de moda" (0,51).
2. **Nomes errados com nota alta:** uma maçã podre saiu "Cogumelo" (0,72), cascas de ovo também
   (0,64), e uma laranja e um tomate saíram "Maçã" (0,60 e 0,54).
3. **Garrafa vazia com nome de bebida:** o detector nomeia o conteúdo ("Suco").
4. **Contorno em pessoas:** sem item detectado, o GrabCut contorna o que mais se destaca na
   imagem inteira; numa foto de casca de banana na calçada, contornou duas pessoas, com o
   rótulo "Orgânico 90%" em cima.

Retreinar o classificador da equipe com mais orgânicos em fundo liso é a correção definitiva,
mas exige os datasets (vários GB, que estão com o João) e não cabia antes da apresentação.

## Classificador geral

O YOLO11s-cls oficial da Ultralytics, treinado no ImageNet, exportado para ONNX (`imgsz=224`,
`opset=12`, 26 MB). O pré-processamento é o mesmo do classificador da equipe, então
`src/geral.py` reaproveita a classe `Classificador`. Leva ~8 ms por imagem em CPU.

Ele não sabe o que é lixo, mas reconhece objetos. A regra segue a do detector: objeto
conhecido, categoria pelo objeto; senão, decide o classificador da equipe.

- **Orgânico:** soma das notas de 42 classes de comida, frutas e legumes (guacamole, pão, brócolis,
  abóboras, laranja, limão, banana, abacaxi, pizza, milho...) de 0,50 ou mais.
- **Reciclável:** soma das notas de 15 classes de garrafas, caixas, sacolas, envelopes e papel
  impresso de 0,50 ou mais.
- **Nome:** só para uma lista curta (banana, fruta cítrica, abacaxi, morango, brócolis,
  couve-flor, milho, pão, pizza, caixa, sacola plástica e garrafa), quando a soma das classes
  que levam ao nome chega a 0,70 ("ear" 0,58 + "corn" 0,42 = milho).

Ficaram de fora de propósito, pelo que os testes mostraram:

| Classes | O que aconteceu |
|---|---|
| Fralda, papel higiênico, papel-toalha | Papel amassado na mão saiu "diaper" com 0,99 |
| Fungos | Uma sacola plástica escura saiu "stinkhorn" com 0,60 |
| Louça, copos e baldes | O material pode ser qualquer um |
| Nome para romã e abóboras | Uma maçã vermelha saiu "pomegranate" (0,81), e um melão saiu abóbora |

O que ele viu nas fotos que o classificador da equipe errava:

| Foto | Classificador geral | Resposta agora |
|---|---|---|
| Casca de banana, fundo branco | banana 0,80 | **Orgânico** (antes: reciclável 100%) |
| Melancia com dois cortes, fundo branco | romã 0,26 + abóbora 0,20 + abóbora-bolota 0,13 | **Orgânico** (antes: reciclável 100%) |
| Espiga de milho num prato | espiga 0,58 + milho 0,42 | **Orgânico · Milho** (antes: reciclável 82%) |
| Melancia inteira vista de cima | ouriço-do-mar 0,16, frigideira 0,14 | Reciclável (continua errado) |
| Cascas de legumes numa sacola | caranguejo 0,27 | Reciclável (continua errado) |

## Nomes do detector

- **Sem nome, só a categoria:** cogumelo e flor (maçã podre, cascas de ovo e uma melancia) e
  bebidas (cerveja, drinque, café, bebida, suco, leite, chá, vinho).
- **"Fruta cítrica"** para limão, laranja e toranja: o detector troca uma pela outra.
- **"Maçã" só com nota 0,70 ou mais:** as maçãs de verdade vieram com 0,82; a laranja e o tomate
  que saíram "maçã", com 0,60 e 0,54.

Nas 82 fotos dos dois conjuntos, os nomes que sobraram estão certos (banana, maçã, fruta
cítrica, tomate, milho, abóbora, ovo, garrafa, lata, caixa, sacola plástica) ou são genéricos:
"Comida" para pó de café, "Legume" para alface, "Salada" para restos de verduras e "Livro" para
uma revista antiga.

## Pessoas

O detector agora também devolve as caixas de pessoas (menino, menina, corpo humano, homem,
pessoa, mulher), escolhidas separadamente dos itens: uma pessoa segurando uma garrafa não faz a
garrafa sumir. Quando não há item e o contorno da área inteira cobre 40% ou mais da caixa de uma
pessoa, o contorno não é desenhado, e o painel diz "Objeto não localizado". A resposta continua
a mesma.

## Testes

Dois conjuntos de fotos do Wikimedia Commons, com um tipo só de resíduo, conferidas uma a uma
(as buscas trazem borboletas, diagramas e músicos, que foram descartados):

- **Teste:** as 37 fotos do histórico 05 (+ 3 caixas de ovos com ovos, contadas à parte). Os
  erros delas guiaram as regras, então elas dizem pouco sobre fotos novas.
- **Validação:** 42 fotos de outras buscas ("banana white background", "corn cob", "onion peel",
  "pumpkin", "soda can", "glass bottle white background", "tetra pak"...), baixadas antes de
  qualquer ajuste e usadas só para conferir.

| Conjunto | Antes | Agora |
|---|---|---|
| Teste (37) | 30 certas, 2 em parte, 5 erradas | 32 certas, 2 em parte, 3 erradas |
| Validação (42) | 37 certas, 3 em parte, 2 erradas | **39 certas, 3 em parte, 0 erradas** |

Nenhuma foto que acertava passou a errar. "Em parte" é a classe certa junto com algum item da
outra: nos frascos de detergente e de xampu, um item "Não identificado" orgânico, decidido pelo
classificador da equipe no recorte.

As entradas difíceis (1 × 1 px, branca, preta, 8000 × 6000, faixa de 6 px, tons de cinza,
transparência, 16 bits) passam pelo caminho completo com GrabCut e Otsu e área de 100% e 60%,
sem erro. Sem o arquivo `models/geral.onnx`, o app abre e só o classificador da equipe decide.

## Desempenho (CPU, i7-12700H)

| | Sem o geral | Com o geral |
|---|---|---|
| Classificador geral por imagem | — | ~8 ms |
| Abrir o app | 0,64 s | 0,83 s |
| Vídeo 1280 × 720 com tudo ligado | 19 quadros/s | 17 quadros/s |

## Interface

O cartão de probabilidades virou "Classificador da equipe": as barras continuam sendo as dele,
e uma linha abaixo diz o que o classificador geral achou ("reconheceu milho (100%); a resposta
vem dele" ou "nenhum alimento ou embalagem com segurança; vale o classificador da equipe").
Assim fica visível quando um discorda do outro.

## Limitações

- O ImageNet não tem melancia, casca de legume nem papel amassado: nesses casos continua valendo
  o classificador da equipe, com o ponto fraco dele.
- Os conjuntos de teste são pequenos (79 fotos com resposta única); os números mostram a
  direção, não a taxa de acerto real.
- A regra é uma soma de notas com limites escolhidos à mão (0,50 e 0,70), não um modelo treinado
  para combinar os dois classificadores.
