# GPT-2 do zero em português: weight tying contra o modelo vanilla

Lucas Emanuel Silva Melo · Universidade Federal de Campina Grande (UFCG)
Disciplina: Modelos de Linguagem de Grande Escala · Professor: Leandro Balby Marinho

## Resumo

Neste trabalho, eu implementei do zero e treinei um GPT-2 pequeno (4 blocos, 4 cabeças, embedding de
256, contexto de 256 tokens) em português, usando as introduções de trabalhos acadêmicos da UFCG e um
tokenizador BPE próprio de 16 mil tokens. Comparei o modelo vanilla com uma versão com weight tying,
em que a mesma matriz serve de embedding de entrada e de cabeça de saída. Os dois modelos foram
treinados com o mesmo código, a mesma semente e o mesmo orçamento (1 época, 27,5 milhões de tokens).
O vanilla chegou a loss de validação 4,019 (BPB 1,160) e o weight tying a 4,162 (BPB 1,202). Ou seja,
com 36% menos parâmetros (7,3M contra 11,4M) e cerca de 1 GB a menos de memória de pico, o weight tying
ficou um pouco pior, de forma consistente durante todo o treino. Também medi a fertilidade do
tokenizador (1,37 tokens por palavra, contra 2,43 do gpt2) e comparei quatro estratégias de
decodificação.

## 1. Introdução

Este trabalho tem como objetivo treinar do zero, em português e numa escala pequena, o GPT-2 do livro
*Build a Large Language Model (From Scratch)* [Raschka 2024]. Ele também tem como objetivo testar uma
modificação na arquitetura: o weight tying.

O weight tying se baseia no seguinte. O modelo vanilla tem uma tabela de embeddings, que transforma
cada token do vocabulário num vetor (o embedding). Separadamente, ele tem a cabeça de saída, que
transforma o embedding final (depois de todo o processamento dos blocos Transformer) numa nota para
cada token do vocabulário. A cabeça de saída ocupa uma grande parte do modelo e faz uma conversão
muito parecida com a da tabela de embeddings, só que ao contrário: de embedding para vocabulário. A
ideia do weight tying é: e se a gente usar a mesma tabela para as duas conversões? No nosso modelo,
essa tabela tem 16.000 × 256 = 4,1 milhões de parâmetros, 36% do total, então a economia seria grande.

Neste estudo, eu analiso o quão viável é usar weight tying, considerando que um resultado parecido com
o do vanilla já seria uma vantagem grande, pelo espaço que ele economiza. Todo o código foi escrito do
zero (a seção "Declaração de uso de IA" detalha o que foi meu e o que teve ajuda), e eu treinei dois
modelos, o vanilla e o com weight tying, sendo essa a única diferença entre eles.

## 2. Hipóteses

Estas quatro hipóteses foram escritas antes dos treinos oficiais.

- **H1 (qualidade):** com weight tying, a loss de validação fica próxima da do vanilla, porque
  estudos anteriores [Press e Wolf 2017] chegaram nesse resultado. No modelo de linguagem deles, o
  tying piorou a perplexidade no treino (37,8 → 48,5), mas melhorou na validação (82,2 → 77,7): com
  menos parâmetros, o modelo tem mais dificuldade de decorar o treino, ou seja, o tying atrapalha o
  overfitting.
- **H2 (velocidade):** com weight tying, a velocidade de treino (tokens/s) fica praticamente igual à
  do vanilla, porque os cálculos não mudam: a multiplicação pela matriz de saída continua
  acontecendo, só muda de onde vêm os pesos.
- **H3 (memória):** com weight tying, a memória de pico fica menor que a do vanilla, porque o modelo
  guarda menos parâmetros (e o AdamW guarda dois estados para cada um).
- **H4 (tokenizador):** a fertilidade do tokenizador próprio fica menor que a do gpt2, por ele ter sido
  treinado justamente no corpus.

## 3. Método

### 3.1 Dados e tokenizador

O corpus é o conjunto de introduções de trabalhos acadêmicos da UFCG. Ele foi dividido em 20.722
documentos de treino e 1.152 de validação (que não entram no treino), cada conjunto num único arquivo
de texto, com os documentos separados pelo token `<|endoftext|>`. Há ainda um conjunto de teste, que só
é liberado depois do prazo.

O tokenizador é um BPE em nível de byte, com vocabulário de 16 mil tokens, treinado com a biblioteca
`tokenizers` apenas no conjunto de treino. O `<|endoftext|>` é o token de id 0. O tokenizador saiu
idêntico, byte a byte, ao tokenizador de referência do professor (mesmo hash SHA-256 do arquivo).

O tokenizador quebrou o treino em 27,5 milhões de tokens. Esses tokens foram agrupados em janelas
disjuntas (sem sobreposição) de 256 tokens cada, que é a janela de contexto do modelo. As janelas foram
embaralhadas com semente fixa e divididas em lotes de 64 janelas, o que dá 1.678 lotes (as janelas e o
lote incompletos do final são descartados). A biblioteca `torch` permite executar um lote inteiro de
janelas em paralelo (além de executar as posições de cada janela em paralelo também), na GPU. É isso
que faz o treino durar cerca de 11 minutos, em vez das horas que duraria se fosse serial.

### 3.2 Modelo

O modelo criado neste trabalho é bem parecido com o do livro [Raschka 2024], com algumas diferenças,
listadas no fim desta seção. Como qualquer modelo de linguagem desse tipo, ele tem como objetivo
prever o próximo token. Digamos que a tarefa seja receber um texto e gerar o próximo token. O modelo
segue estes passos:

1. Quebra o texto de entrada em tokens.
2. Ignora todos os tokens, menos os últimos 256. Essa é a janela de contexto do modelo.
3. Para cada token, gera o seu embedding, um vetor de 256 números, somando o embedding do token com
   um embedding da posição dele na janela (os dois aprendidos no treino). As contas a seguir são feitas
   sobre o embedding de cada token.
4. Passa a janela por 4 blocos Transformer empilhados. Cada bloco tem 4 passos: uma LayerNorm, a
   atenção, outra LayerNorm e a rede feed-forward, nessa ordem.
   1. **LayerNorm.** Para cada embedding, subtrai a média do vetor (a nova média fica 0) e divide pelo
      desvio padrão (o novo desvio padrão fica 1). Depois multiplica por um vetor de escala e soma um
      vetor de deslocamento, os dois aprendidos no treino.
   2. **Atenção.** Recebe a janela de embeddings normalizados. Para cada embedding, gera três vetores:
      a *query* ("o que esse token procura? o que é relevante para entender o conteúdo dele?"), a *key*
      ("quem procura por algo, encontra o quê neste token?") e o *value* ("que informação este token
      entrega quando é encontrado?"). Como gerar esses vetores a partir do embedding é algo que a
      atenção aprende no treino. Depois, para cada par de tokens, calcula a similaridade entre a query
      de um e a key do outro (o produto escalar), e aplica uma máscara triangular, que para cada token esconde os tokens
      seguintes. Assim, cada token só consegue olhar para ele mesmo e para os anteriores. Um softmax
      transforma as similaridades em pesos que somam 1, e o novo vetor de cada token é a soma dos
      values dos tokens anteriores, ponderada por esses pesos. Na prática, cada token recebe
      influência de todos os anteriores, com os mais relevantes pesando muito mais. Isso é feito em 4
      cabeças em paralelo, cada uma com vetores de 64 dimensões, e o resultado das 4 é juntado e
      passa por uma última camada linear. O resultado da atenção é somado ao embedding original.
   3. **Segunda LayerNorm**, com pesos próprios, diferentes dos da primeira.
   4. **Feed-forward.** É a parte que "pensa" sobre cada embedding. Ela age em cada token
      separadamente, mas tem informação dos tokens anteriores, porque recebe um embedding que já
      passou pela atenção. Ela expande o vetor para um 4 vezes maior (1.024), aplica a função de
      ativação GELU e contrai de volta para 256. O resultado também é somado ao embedding.

   Perceba que, se x é o embedding que entra no bloco e a = atenção(LN(x)), o embedding que sai é
   x + a + FFN(LN(x + a)). Essas somas (as conexões residuais) criam um caminho direto do embedding de
   entrada até a saída do bloco, por onde o gradiente passa sem ser atenuado. Isso facilita treinar
   vários blocos empilhados.
5. Depois dos 4 blocos, passa por uma LayerNorm final. Nesse ponto, o embedding de cada posição
   representa o que o modelo acha que vai ser o próximo token.
6. Transforma esse embedding numa nota (logit) para cada um dos 16 mil tokens do vocabulário:
   - **vanilla:** a cabeça de saída é uma camada linear própria, treinada, sem bias;
   - **weight tying:** a cabeça de saída usa a própria tabela de embeddings. O logit de cada token do
     vocabulário é o produto escalar entre o embedding dele e o embedding final que o modelo gerou, ou
     seja, a similaridade entre os dois. No meu ver, esse é o jeito mais intuitivo, e eu achava que era
     assim que o GPT-2 funcionava até pesquisar melhor. No código é uma linha só:
     `output_head.weight = embeddings.weight` (o mesmo tensor, não uma cópia).
7. Escolhe o próximo token a partir dos logits, com alguma estratégia de decodificação (seção 3.4).

Com isso temos o próximo token. Para gerar o seguinte, o modelo faz tudo de novo, reprocessando todos
os tokens anteriores. Apesar de serem muitos passos, rodar em paralelo deixa isso rápido: no meu Mac,
o modelo gera cerca de 210 tokens por segundo.

O vanilla tem 11.414.016 parâmetros e o weight tying tem 7.318.016. A diferença é exatamente
16.000 × 256 = 4.096.000, a matriz da cabeça de saída. Como o modelo é denso, os parâmetros ativos por
token são iguais aos totais.

**Diferenças em relação ao livro** (conferidas no repositório oficial do livro, `ch04/gpt.py`):

| | Livro | Meu código | Por quê |
|---|---|---|---|
| Dropout | 0,1 | nenhum | O dropout serve para evitar overfitting, que costuma acontecer quando o modelo vê o mesmo texto várias vezes. Aqui só há 1 época: cada exemplo é visto uma vez só, e as curvas de treino e validação ficaram coladas (seção 4.2) |
| Inicialização dos embeddings | padrão do PyTorch, normal com desvio 1 | normal com desvio 0,02 | Com weight tying, a tabela de embeddings também é a cabeça de saída. Com desvio 1, os logits iniciais ficavam enormes e a loss inicial ia a 171, em vez dos ~9,7 esperados. 0,02 é o valor do GPT-2 original, e usei nos dois modelos para a comparação ser justa |
| Máscara causal | criada uma vez (`register_buffer`) | criada a cada forward | Mesmo resultado, código mais simples |
| Weight tying | não tem | flag `--weight_tying` | Modificação escolhida |
| Tokenizador | gpt2 do tiktoken (50.257 tokens) | BPE próprio de 16k | Pedido pela atividade |

### 3.3 Treino

- **Otimizador:** AdamW com weight decay 0,1 aplicado só nos pesos das camadas lineares. Os bias, os
  parâmetros das LayerNorms e o embedding de posição ficam sem decay: puxar esses valores para zero
  não faz sentido (uma LayerNorm com escala zero, por exemplo, apagaria a saída). No weight tying, a
  matriz compartilhada recebe decay, porque ela também é o peso de uma camada linear (a cabeça de
  saída).
- **Learning rate:** sobe linearmente de 1e-4 a 1e-3 nos primeiros 10% dos passos (168), depois desce
  em cosseno até 1e-5.
- **Gradient clipping** em norma 1,0, para gradientes grandes não prejudicarem muito o modelo.
- **Precisão mista:** `torch.autocast` com bf16 no forward e no cálculo da loss. Os logits são
  convertidos para fp32 antes da entropia cruzada, que é a conta mais sensível à precisão (o softmax
  sobre 16 mil classes). Com bf16 não é preciso o GradScaler, que só é necessário com fp16.
- **Lote:** 64 janelas × 256 tokens = 16.384 tokens por passo; 1.678 passos; 27,5 milhões de tokens;
  semente 123.
- **Validação e backup:** a cada 10% do treino, calculo a loss de validação e salvo um backup com
  modelo, otimizador, passo e se o modelo usa weight tying. Como a learning rate e a posição nos dados
  dependem só do número do passo, retomar o treino é só carregar o backup e continuar do passo salvo.
  Testei que parar e retomar dá exatamente os mesmos pesos que treinar sem interrupção.
- **Hardware:** MacBook com GPU da Apple (MPS), PyTorch 2.15.

**Diferenças em relação ao Apêndice D do livro** (conferidas no notebook oficial do apêndice):

| | Apêndice D | Meu código | Por quê |
|---|---|---|---|
| Weight decay | 0,1 em todos os parâmetros (`AdamW(model.parameters(), weight_decay=0.1)`) | 0,1 só nos pesos das camadas lineares | O enunciado pede decay apenas nos pesos |
| Clipping | só depois do warmup | em todos os passos | Deixou a implementação mais simples, e é mais seguro no começo, quando os gradientes são maiores |
| Precisão | fp32 | bf16 com autocast | Exigido pelo enunciado |
| Checkpoint e retomada | não tem | backup a cada 10% | Exigido pelo enunciado |

**Rigor da comparação.** Os dois treinos usam exatamente o mesmo código (commit 6199793), a mesma
semente, os mesmos dados na mesma ordem, o mesmo orçamento de tokens e o mesmo cronograma de learning
rate. A única diferença é a flag `--weight_tying`. Cada configuração rodou uma única vez.

### 3.4 Decodificação

A geração começa com o `<|endoftext|>`, como se fosse o começo de um documento novo, seguido do
prompt. Implementei quatro estratégias para escolher o próximo token a partir dos logits:

- **Gulosa:** escolhe sempre o token com maior logit (o mais provável).
- **Temperatura:** divide os logits por T, transforma em probabilidades com softmax e sorteia. T < 1
  deixa a escolha mais conservadora; T > 1, mais aleatória.
- **Top-k:** faz o mesmo sorteio, mas só entre os k tokens mais prováveis (os outros recebem −∞ antes
  do softmax).
- **Top-p:** sorteia só entre o menor conjunto de tokens mais prováveis cuja probabilidade somada
  chega a p. Diferente do top-k, o tamanho desse conjunto muda a cada passo: é pequeno quando o
  modelo está confiante e grande quando está em dúvida.

Top-k e top-p podem ser combinados. A semente é fixada antes de gerar, para as amostras serem
reproduzíveis.

### 3.5 Métricas

- **Loss de validação** (entropia cruzada média por token, em nats) e **perplexidade** (e elevado à
  loss; dá para ler como "entre quantos tokens o modelo está em dúvida, em média").
- **Bits por byte (BPB):** a soma das losses de todos os tokens dividida por (ln 2 × número de bytes
  do texto). Diferente da loss por token, não depende do tokenizador, porque mede por byte de texto.
  Calculado em fp32 pelo `evaluate.py`.
- **Parâmetros totais**, **tokens/s** (mediana, medindo só o passo de treino, sem a validação),
  **memória de pico** (memória alocada pelo driver do MPS) e **tempo de parede** do treino inteiro.
- **Fertilidade do tokenizador:** tokens por palavra, com as palavras contadas por `split()`.

Todos os números vêm de logs versionados no repositório (seção 7).

## 4. Resultados

### 4.1 Tokenizador

Na validação (1.152 documentos, 1.146.783 palavras), o meu tokenizador gerou 1.574.990 tokens, e o gpt2
do tiktoken gerou 2.785.704 (Tabela 1). O meu ficou com 1,37 tokens por palavra, igual ao valor de
referência do enunciado, e o gpt2 com 2,43: ele gasta 1,77 vez mais tokens para o mesmo texto. Na
prática, isso significa que, com 256 tokens de contexto, o meu modelo enxerga cerca de 186 palavras de
uma vez, enquanto um modelo com o gpt2 enxergaria cerca de 105.

**Tabela 1. Fertilidade na validação.**

| Tokenizador | Tokens | Fertilidade (tokens/palavra) |
|---|---|---|
| BPE próprio 16k | 1.574.990 | 1,373 |
| gpt2 (tiktoken, 50.257 tokens) | 2.785.704 | 2,429 |

A Tabela 2 mostra como cada um segmenta palavras com acentos, clíticos e conjugações (cada palavra
codificada com um espaço na frente, como aparece no meio de uma frase).

**Tabela 2. Segmentação (`/` separa os tokens; entre parênteses, o número de tokens).**

| Palavra | BPE próprio | gpt2 |
|---|---|---|
| informação | informação (1) | inform/a/ç/ão (4) |
| análise | análise (1) | an/á/l/ise (4) |
| público | público (1) | p/ú/b/lic/o (5) |
| dá-lo | dá/-/lo (3) | d/á/-/lo (4) |
| encontra-se | encontra/-/se (3) | enc/ont/ra/-/se (5) |
| estudávamos | estud/á/vamos (3) | est/ud/á/v/am/os (6) |
| desenvolvesse | desenvol/vesse (2) | des/env/olves/se (4) |
| fizéssemos | fiz/és/semos (3) | f/iz/és/se/mos (5) |

Na amostra completa de 12 palavras, o meu tokenizador usou 2,25 tokens por palavra e o gpt2, 4,33
(a amostra tem fertilidade maior que o corpus porque as palavras foram escolhidas para serem
difíceis). Três coisas aparecem:

- **Acentos:** o gpt2 sempre isola a letra acentuada num token próprio ("an/á/l/ise"). O meu mantém
  palavras acentuadas comuns inteiras ("informação", "análise" e "público" são 1 token cada).
- **Clíticos:** os dois separam o hífen e o pronome ("-/lo", "-/se"). A diferença está no verbo: o meu
  mantém "encontra" e "tornou" inteiros, e o gpt2 parte em vários pedaços.
- **Conjugações:** o meu tende a cortar perto da fronteira entre radical e terminação ("estud/á/vamos",
  "desenvol/vesse"). O gpt2 corta em pedaços sem relação com a estrutura da palavra.

### 4.2 Vanilla contra weight tying

**Tabela 3. Resultados dos dois treinos.**

| | Vanilla | Weight tying |
|---|---|---|
| Parâmetros | 11.414.016 | 7.318.016 |
| Loss de validação inicial (passo 0) | 9,84 | 9,72 |
| Loss de validação final | **4,019** | 4,162 |
| Perplexidade de validação | **55,6** | 64,2 |
| BPB de validação | **1,160** | 1,202 |
| Loss de treino final (média dos últimos 50 passos) | 4,002 | 4,150 |
| Tokens/s no treino (mediana) | 51.295 | 52.445 |
| Memória de pico | 6.131 MB | **5.123 MB** |
| Tempo de parede | 11,4 min | 11,0 min |
| BPB de teste | (calculado após o prazo) | (calculado após o prazo) |

![Curvas de treino](../resultados/curvas.png)

**Figura 1.** Loss de treino (linha: média móvel de 25 passos; fundo claro: valor de cada passo) e
loss de validação (pontos) ao longo do treino, em milhões de tokens vistos. Embaixo, a learning rate.

A Figura 1 mostra que os dois modelos começam perto de ln(16.000) = 9,68, que é a loss de um palpite
uniforme entre os 16 mil tokens, como esperado de um modelo que ainda não aprendeu nada. A loss cai
rápido durante o warmup e depois mais devagar. O vanilla fica abaixo do weight tying desde a primeira
validação (passo 167, cerca de 2,7 milhões de tokens: 5,84 contra 6,08) até o fim, quando a distância
é de cerca de 0,14 nat (BPB 1,160 contra 1,202). Nos dois modelos, as curvas de treino e de validação
andam praticamente juntas: não há sinal de overfitting, o que é esperado com uma época só. E as duas
curvas ainda estão descendo no final, devagar, com a learning rate já baixa, o que indica que mais
tokens de treino ainda ajudariam os dois.

### 4.3 Amostras e decodificação

Gerei 100 tokens para cada um dos 3 prompts fixos, nos dois modelos, com quatro configurações:
gulosa, temperatura 0,7, top-k 5 e top-k 5 + top-p 0,9 (todas as 24 saídas estão em
`resultados/amostras.md`). A Tabela 4 mostra o começo das saídas para um dos prompts.

**Tabela 4. Começo das saídas para "Este trabalho tem como objetivo" (semente 123).**

| | Vanilla | Weight tying |
|---|---|---|
| Gulosa | "…principal a formação de um grupo de pessoas que se encontram em um ambiente de trabalho, pois é um espaço de trabalho que se encontra em um espaço de tempo, e que se encontra em um espaço de tempo…" | "…geral analisar a importância da formação de professores de Geografia no ensino de Geografia no ensino de Geografia no Ensino Médio, no município de Cajazeiras-PB, no município de Cajazeiras-PB." |
| T = 0,7 | "…principal a realização do estágio no estágio integrado realizado no Laboratório de Pequteiras da UFCG O estágio supervisionado no curso de Engenharia Elétrica…" | "…analisar os principais objetivos dessa pesquisa e sua importância para o desenvolvimento das atividades que as atividades desenvolvidas durante o período de fevereiro de 2019." |
| Top-k 5 | "…analisar os conhecimentos e os saberes e brincadeiras, os professores que atuam na formação de leitores, e que se dão ao professor a partir da prática docente…" | "…analisar os principais objetivos específicos, a justificativa, os objetivos específicos, a fim de identificar os objetivos específicos…" |

O que dá para ver nas 24 amostras:

- No geral, nenhum dos modelos em nenhuma das configurações consegue gerar um texto totalmente coeso e coerente.
- A gulosa entra em repetição nos dois modelos: nas seis amostras gulosas, ela acabou se repetindo.
  Nos outros prompts aparecem "a produção de alimentos, a produção de alimentos, …" (vanilla) e "o solo, o solo, o solo, …" (weight tying). Como
  ela sempre pega o token mais provável, quando o modelo entra num trecho que se repete, a repetição
  vira a continuação mais provável, e ele não sai mais [Holtzman et al. 2020].
- A temperatura 0,7 sai da repetição, mas perde coerência, porque às vezes sorteia um token pouco
  provável, e a frase descarrila a partir dele ("Laboratório de Pequteiras").
- O top-k 5 foi o que gerou o texto mais natural, com frases gramaticais. Ele corta milhares de tokens pouco prováveis, que, somados, têm uma probabilidade
  grande de serem sorteados, mas mantém a variação do sorteio.
- Top-k 5 + top-p 0,9 começou igual ao top-k 5 sozinho nos seis casos: as saídas são idênticas
  por 4 a 80 palavras depois do prompt, e só então divergem. Com k = 5, o núcleo de 0,9 quase sempre
  tem 5 tokens ou mais, então o top-p raramente corta algo a mais. Ele só faz diferença quando o
  modelo está muito confiante, com um ou dois tokens concentrando quase toda a probabilidade. A
  primeira vez que isso acontece muda o sorteio, e a partir dali os textos seguem caminhos diferentes.
- O modelo inventa números e citações no formato certo, como "(IBGE, 2022)", "(SILVA, 2009)" e
  "76,8% do total". Ele aprendeu a forma de uma introdução acadêmica, não os fatos.
- Não é visível diferença clara de qualidade entre os dois modelos nas amostras: os temas variam com o
  prompt e com o sorteio, não com a arquitetura. A diferença de 0,14 nat na loss não aparece a olho nu
  em 100 tokens.

## 5. Discussão

**H1 (qualidade): parcialmente confirmada.** O weight tying ficou próximo, mas pior que o vanilla:
+0,14 nat de loss e +0,04 de BPB. Minha explicação é que, no trabalho de Press e Wolf, parte do ganho
vinha da regularização, pois a matriz compartilhada é forçada a servir para as duas pontas do modelo, o que
dificulta decorar o treino. Aqui não há o que regularizar, porque com uma época só não houve
overfitting (as curvas de treino e validação estão coladas). Sobra só o lado negativo: o modelo perdeu
36% dos parâmetros.

**H2 (velocidade): confirmada.** O weight tying ficou com 52.445 tokens/s contra 51.295 do vanilla
(+2%), e o tempo de parede ficou parecido (11,0 contra 11,4 min). As contas são as mesmas nos dois:
a multiplicação pela matriz de 16.000 × 256 na saída continua acontecendo. A diferença é pequena a ponto de poder ser só ruído.

**H3 (memória): confirmada na direção, mas não no tamanho.** A memória de pico caiu cerca de 1 GB
(16%), de 6.131 para 5.123 MB. Só que os parâmetros a menos não explicam tudo isso: são 4,1 milhões
de parâmetros × 16 bytes (peso, gradiente e os dois estados do AdamW, em fp32) ≈ 65 MB. A medida que
eu uso é a memória alocada pelo driver do MPS, que inclui o que o alocador reserva e não devolve, então
pode ser efeito do alocador. Não tenho como afirmar a causa com os dados que tenho.

**H4 (tokenizador): confirmada.** 1,37 contra 2,43 tokens por palavra. Faz sentido: o gpt2 foi treinado
majoritariamente em inglês, onde letras acentuadas e terminações verbais do português são raras e não
viram tokens próprios. Um tokenizador treinado no corpus aprende justamente os pedaços frequentes do
português acadêmico.

**Precisão mista: um resultado negativo.** O bf16 funcionou no Mac, mas não acelerou o treino: num
teste de 8 passos com o lote completo, fp32 levou 293 ms por passo, e bf16 e fp16, 290 ms. E a
memória subiu de 5,1 GB para 6,2 GB. O ganho da precisão mista vem de hardware com unidades de cálculo
dedicadas a 16 bits, como os tensor cores das GPUs da NVIDIA (por exemplo, a T4 sugerida no
enunciado). A GPU do Mac aparentemente não tira proveito disso nessa escala, e a memória sobe porque
o autocast guarda cópias em 16 bits dos pesos e das ativações além das de 32 bits. Mantive o bf16 nos
treinos oficiais porque o enunciado exige precisão mista.

## 6. Limitações

- Uma rodada por configuração, com a mesma semente: isso impede análises estatísticas mais profundas e conclusivas, por ter poucos dados.
- Uma época só: justamente o regime em que a regularização do weight tying mais ajudaria (quando
  o modelo começa a decorar o treino) não aparece aqui.

## 7. Reprodutibilidade

O README do repositório tem um comando por experimento (tokenizador, os dois treinos, avaliação,
geração, curvas). Os logs de treino (um CSV por passo, com loss de treino, loss de validação, learning
rate, tokens/s, memória e tempo) estão versionados em `logs/refatoracao/`, e os resultados derivados
(curvas, amostras, fertilidade e as medidas de precisão e de geração) em `resultados/`. O arquivo
`test_refatoracao.py` testa os formatos das saídas, a máscara causal, a contagem de parâmetros, o
weight decay, a learning rate, os lotes, a loss inicial e a retomada do treino. Os hashes SHA-256 dos
checkpoints finais, registrados no README, são:

- vanilla (`backup/vanilla/backup_20261214-154131.pt`):
  `92207a01b24f55cd4d7c28698caa369e7357b1dc35b24fb1f5ee1dc14f113785`
- weight tying (`backup/weight_tying/backup_20261214-155341.pt`):
  `277127658d43a94587ccaf295861c7181eb56a893c1d5cc102a33266046b2b2f`

## Declaração de uso de IA

Usei o Claude (Anthropic) durante todo o trabalho, principalmente como professor e revisor. Escrevi
eu mesmo, com o Claude revisando e apontando erros que eu depois corrigia: o modelo (`modelo.py`), o
laço de treino com otimizador, learning rate, clipping, validação, log, backup e precisão mista
(`treino.py`), a geração com as quatro estratégias de decodificação (`generation.py`), o treino do
tokenizador, as janelas, os lotes e a fertilidade (`dataset.py`) e o ponto de entrada (`gpt.py`).

O Claude escreveu: os testes (`test_refatoracao.py`), o gráfico das curvas (`plot_curves.py`), a quebra do arquivo original (um monolito) em vários sub-arquivos, o script de medidas
extras (`medidas_extras.py`) e o README. Ele
também explicou os conceitos ao longo do caminho (atenção, LayerNorm, backward, AdamW, entre outros).
Neste relatório, o Claude montou um pequeno esqueleto com a estrutura e os números; com base nele, eu escrevi o relatório de modo "sujo", com minhas palavras, e o Claude limpou e formatou esse texto. Tudo criado
pelo Claude foi revisado por mim depois.

## Trabalhos relacionados e referências

Os artigos originais de cada técnica usada neste trabalho, com o que cada um trouxe e onde aparece aqui. Nenhum deles foi diretamente lido por mim.

- **Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.** O Transformer: atenção com várias
  cabeças, conexões residuais e LayerNorm, processando a sequência inteira em paralelo.
- **Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.** O GPT-2:
  só o decoder, máscara causal, LayerNorm antes de cada subcamada, previsão do próximo token. É a
  arquitetura que eu reimplementei, reduzida.
- **Raschka, S. (2024). Build a Large Language Model (From Scratch). Manning.** O livro de onde vêm o
  modelo (caps. 3–5) e o laço de treino (Apêndice D) usados como base.
- **Sennrich, R.; Haddow, B.; Birch, A. (2016). Neural Machine Translation of Rare Words with Subword
  Units. ACL.** O BPE: quebrar palavras em pedaços juntando o par mais frequente; aqui, em nível de byte.
- **Press, O.; Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL** e
  **Inan, H.; Khosravi, K.; Socher, R. (2017). Tying Word Vectors and Word Classifiers. ICLR.** O
  weight tying, a modificação estudada: a mesma matriz na entrada e na saída, que nesses trabalhos
  reduziu a perplexidade e o número de parâmetros.
- **Loshchilov, I.; Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.** O AdamW.
- **Goyal, P. et al. (2017). Accurate, Large Minibatch SGD. arXiv:1706.02677** e **Loshchilov, I.;
  Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR.** O warmup da
  learning rate e o decaimento em cosseno.
- **Pascanu, R.; Mikolov, T.; Bengio, Y. (2013). On the Difficulty of Training Recurrent Neural
  Networks. ICML.** O gradient clipping.
- **Micikevicius, P. et al. (2018). Mixed Precision Training. ICLR.** A precisão mista.
- **Holtzman, A. et al. (2020). The Curious Case of Neural Text Degeneration. ICLR.** O top-p (nucleus
  sampling) e a análise da repetição na decodificação gulosa.
