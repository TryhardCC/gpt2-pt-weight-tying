# Aulão: a disciplina inteira, do zero até o seu GPT-2

Baseado nos slides do prof. Leandro (Word Embeddings, Modelos de Linguagem Neurais, Transformers,
Treinando LLMs) e no seu código em `model.py` e `train.py`. Cada parte termina com a pergunta que o
professor faria. Se você conseguir respondê-la em voz alta, a parte está entendida.

---

## Mapa: a história em uma página

1. **Um modelo de linguagem dá a probabilidade da próxima palavra, dado o texto anterior.**
   Todo o resto é uma maneira cada vez melhor de fazer isso.
2. **N-gramas** contam palavras vizinhas num texto. Não generalizam: se nunca viram "cão seja
   alimentado", não sabem completar.
3. **Embeddings** transformam palavras em vetores. Palavras de sentido parecido ficam perto, e aí o
   modelo generaliza de "gato" para "cão".
4. **LM neural com janela**: uma rede olha as últimas N palavras e prevê a próxima. O problema é a
   janela fixa.
5. **RNN e LSTM** leem a frase uma palavra por vez, carregando uma "memória". O problema é que a
   memória é um vetor só, que esquece o começo, e a leitura é lenta, porque é sequencial.
6. **Atenção**: em vez de confiar numa memória só, cada palavra olha diretamente para todas as
   anteriores e pega o que precisa.
7. **Transformer** é uma rede feita só de atenção e camadas simples. Tudo vira multiplicação de
   matrizes, então dá para treinar em paralelo e em escala. O GPT é um Transformer decoder-only.
8. **Treinar** é ajustar milhões de pesos para a perda cair, com truques que deixam o treino estável:
   warmup, cosine decay, AdamW, clipping e precisão mista.
9. **Gerar texto** é prever, sortear um token, colar no fim e repetir. O jeito de sortear é a
   decodificação: temperatura, top-k e top-p.

---

## 1. O que é um modelo de linguagem

Dado "Este trabalho tem como", o modelo devolve uma probabilidade para **cada** token do
vocabulário: "objetivo" com 40%, "finalidade" com 8%, "batata" com 0,0001%, e assim por diante.
As probabilidades somam 100%.

**Como se treina:** pega-se um texto e pede-se ao modelo que preveja cada token a partir dos
anteriores. O alvo é o próprio texto, deslocado uma posição:

```
entrada:  o     gato   subiu  no
alvo:     gato  subiu  no     telhado
```

Uma frase de 5 palavras dá 4 exemplos de treino de uma vez. No seu código, isso está em `dados.py`
(`x = ids[i : i+256]`, `y = ids[i+1 : i+257]`). Não precisa de rótulo humano: o texto é o próprio
rótulo. Por isso dá para treinar com milhões de documentos.

> **Professor:** "Qual é o alvo do treino?"
> **Você:** "O próximo token. O alvo é a mesma sequência da entrada, deslocada uma posição."

---

## 2. Tokens e tokenizador (BPE)

O modelo não lê letras nem palavras, lê **tokens**, que são pedaços de palavra com um número (id).

- **Por que não uma palavra por token?** O vocabulário explodiria (cada conjugação e cada erro de
  digitação seria um token) e palavras novas ficariam sem representação.
- **Por que não uma letra por token?** As sequências ficariam enormes e o modelo teria que aprender
  a soletrar.
- **BPE** fica no meio-termo. Começa com os 256 bytes possíveis e repete: acha o par de pedaços que
  aparece junto mais vezes no corpus e o funde num token novo ("a"+"ç" → "aç", depois "aç"+"ão" →
  "ação"...). Para quando chega a 16.000 tokens. As palavras frequentes viram 1 token só; as raras
  ficam em pedaços.
- **"Nível de byte"** quer dizer que o ponto de partida são bytes. Então qualquer texto é
  representável, nunca sobra caractere desconhecido.

**Fertilidade** é a média de tokens por palavra. O seu tokenizador dá **1,37**; o do GPT-2 original,
treinado em inglês, dá **2,43**. Menor é melhor: com 256 tokens de contexto, o seu modelo enxerga
cerca de 187 palavras; com o tokenizador do GPT-2 seriam cerca de 105.

> **Professor:** "Como o tokenizador segmenta 'analisá-lo'?"
> **Você:** roda `tokenizer/fertilidade.py` ou o exemplo do notebook e explica: o hífen sempre
> separa, ficando algo como `analis | á | - | lo`, porque a pré-tokenização corta na pontuação, e
> pedaços comuns no corpus viram tokens inteiros.

---

## 3. Softmax, perda, perplexidade e BPB

**Logits:** a última camada do modelo dá um número qualquer (positivo ou negativo) por token do
vocabulário, que são os logits. Para virar probabilidade, aplica-se o **softmax**: exponencia cada
número (fica tudo positivo) e divide pela soma (o total vira 1).

Exemplo do slide: logits [2, 1, 0] → exp [7,39; 2,72; 1,00] → soma 11,11 → probabilidades
[66,5%; 24,5%; 9,0%].

**Perda (entropia cruzada):** é `-ln(probabilidade que o modelo deu ao token certo)`.
- Deu 100% ao certo: perda 0.
- Deu 1%: perda 4,6.
- A perda do treino é a média disso sobre todos os tokens.

**A perda inicial esperada:** um modelo recém-criado chuta todos os 16.000 tokens por igual, ou
seja, 1/16.000 para cada um. A perda é `-ln(1/16000) = ln(16000) ≈ 9,68`. O seu começou em
**9,86**, perto disso. Isso mostra que dados e modelo estão ligados certo. Não é a perda máxima: é a
perda de quem não sabe nada.

**Perplexidade** = `e^perda`. O seu terminou com perda 4,66 e perplexidade **105**. A leitura é: em
média, o modelo está tão em dúvida quanto alguém escolhendo ao acaso entre 105 tokens, em vez de
entre 16.000.

**BPB (bits por byte):** a perda por token depende do tokenizador (tokens maiores carregam mais
informação). O BPB divide a perda total pelo número de **bytes** do texto, convertendo para bits.
Assim dá para comparar modelos com tokenizadores diferentes. O seu dá **1,34**: o modelo precisaria
de cerca de 1,34 bits para "adivinhar" cada byte (para comparar, o gzip comprime esse mesmo texto
em 2,65 bits por byte). **Prever bem é comprimir bem.**

**Treino × validação:**
- Treino é o texto usado para ajustar os pesos. Validação é texto que o modelo nunca viu.
- Se a perda de treino cai e a de validação sobe, o modelo está decorando, o que se chama
  **overfitting**.
- No seu treino as duas caem juntas. A de treino fica um pouco acima porque o dropout só fica
  ligado no treino.

> **Professor:** "Por que a sua loss começou perto de 9,7?"
> **Você:** "Porque um modelo aleatório dá 1/16.000 a cada token, e −ln(1/16.000) ≈ 9,68."

---

## 4. Word embeddings (word2vec)

Cada token vira um **vetor** de números (no seu modelo, 256 números). A ideia vem do word2vec:
palavras que aparecem em contextos parecidos ficam com vetores parecidos. Isso permite fazer conta
com sentido: `rei − homem + mulher ≈ rainha`.

**Como o word2vec aprende:** treina uma rede pequena para prever uma palavra a partir das vizinhas
(CBOW) ou as vizinhas a partir da palavra (skip-gram). A camada do meio vira o embedding.

**No seu GPT:** o embedding é a tabela `tok_emb`, com 16.000 linhas por 256 colunas. O id do token
escolhe uma linha. Essa tabela não vem pronta: é aprendida no treino junto com o resto.

**Embedding contextual (a grande virada):** no word2vec, "banco" tem um vetor só, seja de praça ou
de dinheiro. No Transformer, o vetor de cada token muda conforme as palavras ao redor, e quem faz
isso é a atenção.

> **Professor:** "O que é o `tok_emb`?"
> **Você:** "Uma tabela de 16.000 × 256. Cada token tem um vetor de 256 números, aprendido no treino."

---

## 5. LM neural com janela, RNN e LSTM

- **LM com janela fixa:** concatena os embeddings das últimas N palavras e passa por uma rede.
  Generaliza melhor que os n-gramas, porque "gato" e "cão" têm vetores próximos, mas não vê nada
  além de N palavras.
- **RNN:** lê uma palavra por vez e mantém um estado `h` que resume o que veio antes:
  `h_t = g(U·h_{t-1} + W·x_t)`. O problema é que tudo precisa caber em `h`, então o começo da frase
  se perde, e é lento, porque cada passo espera o anterior.
- **LSTM:** uma RNN com "portões" que decidem o que guardar e o que apagar da memória. Esquece
  menos, mas continua sequencial.
- **Teacher forcing:** no treino, o modelo recebe a palavra certa anterior, e não a que ele mesmo
  previu. É o mesmo que o seu GPT faz com a entrada deslocada.
- **Encoder-decoder:** um encoder lê a frase de entrada e um decoder gera a saída (por exemplo, numa
  tradução). O gargalo é que o encoder espreme tudo num único vetor de contexto.

> **Professor:** "Qual problema da RNN o Transformer resolve?"
> **Você:** "Dois. A RNN guarda tudo num vetor só e esquece o começo; e processa um token por vez.
> O Transformer deixa cada token olhar direto para todos os anteriores, e calcula todos de uma vez."

---

## 6. Atenção: a ideia

Para não depender de um único vetor de memória, cada token calcula uma **média ponderada** dos
vetores dos tokens anteriores. O peso de cada token é maior quando ele é relevante para o token
atual.

Exemplo: em "o gato dorme porque **ele** está cansado", o vetor de "ele" deve puxar muita
informação de "gato" e pouca de "porque".

---

## 7. O Transformer, peça por peça (o que é o seu `model.py`)

Caminho de um texto pelo seu GPT-2:

```
ids dos tokens  (ex.: 256 tokens)
   ↓  tok_emb + pos_emb       → um vetor de 256 números por token
   ↓  bloco Transformer 1     → vetores do mesmo tamanho, mais "informados"
   ↓  bloco Transformer 2
   ↓  bloco Transformer 3
   ↓  bloco Transformer 4
   ↓  LayerNorm final
   ↓  out_head                → 16.000 logits por posição
   ↓  softmax                 → probabilidade do próximo token
```

### 7.1 Embedding de posição

A atenção sozinha não sabe a ordem das palavras: para ela, "o gato comeu o rato" e "o rato comeu o
gato" seriam o mesmo conjunto. Por isso se soma a cada token um vetor que diz **em que posição** ele
está.
- O Transformer original usa ondas de seno e cosseno, que são fixas (os slides mostram isso).
- O GPT-2, e o seu código, usam uma tabela aprendida, `pos_emb`, de 256 posições × 256 números.

### 7.2 Self-attention com Query, Key e Value

Cada vetor de token é multiplicado por três matrizes aprendidas, gerando três vetores:
- **Query (Q):** o que este token está procurando;
- **Key (K):** o que este token oferece para quem procura;
- **Value (V):** a informação que ele passa adiante, se for escolhido.

Conta para o token atual:
1. **Pontuação** = produto escalar da Query dele com a Key de cada token. Quanto maior, mais
   relevante.
2. **Divide por √(dimensão)**, para os números não ficarem grandes demais e o softmax não "saturar"
   num único token.
3. **Softmax** transforma as pontuações em pesos que somam 1.
4. **Saída** = soma dos Values, cada um multiplicado pelo seu peso.

Exemplo com "o gato dorme", olhando para "dorme" (dimensão 2):
- pontuações [o: 1, gato: 2, dorme: 0];
- divididas por √2: [0,71; 1,41; 0];
- depois do softmax: pesos [0,28; 0,58; 0,14].

O novo vetor de "dorme" fica 58% "gato". Assim o verbo "sabe" quem dorme.

No código, isso é `attn_scores = queries @ keys.transpose(...)`, seguido de `softmax(attn_scores /
sqrt(head_dim))` e de `attn_weights @ values`, em `MultiHeadAttention.forward`.

### 7.3 Máscara causal (a pergunta clássica da oral)

No treino, o modelo vê a frase inteira de uma vez. Mas a posição 2 não pode olhar a posição 3:
seria olhar a resposta. A máscara coloca −∞ na pontuação de todo token do **futuro**. Depois do
softmax, e^(−∞) = 0, então o futuro ganha peso zero.

Desenhada como tabela (linha = quem olha, coluna = para quem olha), fica um **triângulo**:

```
         o   gato  dorme
o        ✓    ✗     ✗
gato     ✓    ✓     ✗
dorme    ✓    ✓     ✓
```

> **Professor:** "Por que a máscara é triangular?"
> **Você:** "Porque o token t só pode ver os tokens até t. Tudo acima da diagonal é futuro e recebe
> −∞, que vira peso 0 no softmax. Sem ela o modelo aprenderia a copiar o próximo token, em vez de
> prevê-lo."

### 7.4 Multi-head (várias cabeças)

Em vez de uma atenção com vetores de 256 números, o seu modelo faz **4 atenções em paralelo**, cada
uma com 64 números (256 / 4). Cada cabeça pode se especializar numa coisa: uma liga verbo a sujeito,
outra liga palavras vizinhas, e assim por diante. No fim, as 4 saídas são concatenadas e passam por
`out_proj`.

### 7.5 Feed-forward (FFN)

Depois da atenção, cada token passa sozinho por uma rede de duas camadas: 256 → 1024 → 256, com uma
ativação no meio (GELU no GPT-2; o slide mostra ReLU, que é a mesma ideia). A atenção **mistura**
informação entre os tokens; a FFN **processa** a informação de cada token. É ali que fica boa parte
do "conhecimento" do modelo.

### 7.6 Atalho (residual) e LayerNorm

- **Residual:** `x = x + atenção(x)`. Em vez de substituir o vetor, a camada **soma uma correção**.
  Isso faz o gradiente fluir bem por muitas camadas e torna fácil a camada "não atrapalhar".
- **LayerNorm:** normaliza cada vetor para média 0 e variância 1, depois reescala com dois
  parâmetros aprendidos. Mantém os números numa faixa estável.
- **Detalhe que dá ponto na oral:** o slide mostra `LayerNorm(x + Subcamada(x))`, que é o
  Transformer original (post-LN). O GPT-2, e o seu código, normalizam **antes**:
  `x + Subcamada(LayerNorm(x))` (pre-LN). O pre-LN é mais estável para treinar.

### 7.7 O bloco Transformer (a pergunta que derrubou o checkpoint)

**Um bloco Transformer = atenção com várias cabeças + feed-forward, cada um com LayerNorm antes e
atalho em volta.** Ele recebe um vetor por token e devolve um vetor do mesmo tamanho, enriquecido
com o contexto. Como entrada e saída têm o mesmo formato, dá para empilhar quantos quiser: o GPT-2
pequeno tem 12, o seu tem **4**.

```python
# TransformerBlock.forward, no seu model.py
x = x + atencao(layernorm1(x))      # cada token puxa informação dos anteriores
x = x + feedforward(layernorm2(x))  # cada token processa o que recebeu
```

> **Professor:** "O que é um bloco Transformer?"
> **Você:** "É a unidade que se repete no meio do modelo. Tem duas partes: a atenção multi-cabeça,
> que deixa cada token buscar informação nos tokens anteriores, e a feed-forward, que processa cada
> token. Cada parte tem LayerNorm antes e uma conexão residual somando a entrada. O meu modelo tem 4
> blocos empilhados."

### 7.8 Cabeça de saída e weight tying

O vetor final de cada posição passa por `out_head`, uma matriz de 256 × 16.000 que dá um logit por
token do vocabulário.

**Contagem de parâmetros do seu modelo (11.414.016):**

| Peça | Conta | Parâmetros |
|---|---|---|
| `tok_emb` | 16.000 × 256 | 4.096.000 |
| `pos_emb` | 256 × 256 | 65.536 |
| 4 blocos | 4 × 788.992 | 3.155.968 |
| LayerNorm final | 2 × 256 | 512 |
| `out_head` | 256 × 16.000 | 4.096.000 |

Note que o embedding e a cabeça de saída, juntos, são **72% do modelo**.

**Weight tying** (a sua modificação): a cabeça de saída usa **a mesma matriz** do `tok_emb`. Faz
sentido, porque as duas fazem papéis espelhados: uma vai de token para vetor, a outra vai de vetor
para "qual token". O modelo cai de 11,4M para **7,3M** parâmetros, com 4.096.000 a menos. No código
é uma linha só: `self.out_head.weight = self.tok_emb.weight`.

> **Professor:** "O que muda na contagem de parâmetros com weight tying?"
> **Você:** "Some uma matriz de 16.000 × 256, ou 4.096.000 parâmetros, porque a saída passa a
> reusar a matriz do embedding. Vai de 11,4M para 7,3M."

---

## 8. Treinar: o loop do seu `train.py`

### 8.1 Um passo de treino

1. Pega um lote de 64 trechos de 256 tokens, ou 16.384 tokens.
2. **Forward:** o modelo calcula os logits e a perda.
3. **Backward:** o PyTorch calcula o **gradiente**, que diz, para cada um dos 11,4M pesos, para que
   lado mexer para a perda subir. Andamos no sentido contrário.
4. **Atualização:** `peso = peso − learning_rate × gradiente` (feita pelo AdamW).

Uma época = 1.675 passos = todo o texto de treino visto uma vez (27,4M tokens).

### 8.2 Learning rate (lr)

É o tamanho do passo. Grande demais, o treino passa do vale e diverge. Pequena demais, aprende
devagar e gasta computação à toa. O agendador (scheduler) muda só o **tamanho** do passo ao longo do
treino, nunca a direção.

### 8.3 Warmup (o outro buraco do checkpoint)

Nos primeiros passos, os pesos são aleatórios, os gradientes são grandes e bagunçados, e o AdamW
ainda não tem histórico de médias. Um passo grande ali pode estragar o treino logo no começo.
**Warmup = começar com lr pequena e subir em linha reta até a máxima.**

No seu treino: nos primeiros **167 passos (10%)**, a lr sobe de 0,0001 até 0,001. O slide compara
com um carro que acelera aos poucos.

> **Professor:** "O que é warmup e por que usar?"
> **Você:** "É subir a learning rate aos poucos no começo do treino. No começo os pesos são
> aleatórios e o otimizador ainda não tem estatística dos gradientes; um passo grande nessa hora
> pode desestabilizar o treino. No meu, ela sobe linearmente de 0,0001 a 0,001 nos primeiros 167
> passos, que são 10% do treino."

### 8.4 Cosine decay

Depois do warmup, a lr desce suavemente, seguindo meia onda de cosseno, de 0,001 até 0,00001. A
ideia, como no microscópio do slide: passos grandes para achar a região certa, e passos cada vez
menores para acertar o foco sem pular o mínimo.

Fórmula: `lr = lr_min + (lr_max − lr_min) × 0,5 × (1 + cos(π × progresso))`.
- Com progresso 0, o fator vale 1 e a lr é a máxima.
- Com progresso 1, o fator vale 0 e a lr é a mínima.

O gráfico de baixo do seu `curvas.png` mostra exatamente isso: a rampa e depois a descida.

### 8.5 AdamW e weight decay

- **Adam** dá a cada peso o seu próprio tamanho de passo, usando a média dos gradientes recentes
  (direção) e o tamanho médio deles (escala). Pesos com gradiente barulhento andam com mais cuidado.
- **Weight decay** puxa os pesos um pouco para zero a cada passo, o que evita pesos enormes e ajuda
  a generalizar. O **W** do AdamW indica que esse decay é aplicado separado do gradiente.
- No seu código, o decay vale só para as **matrizes** das camadas lineares. Bias, LayerNorm e
  embeddings ficam sem decay, como no Apêndice D do livro.

### 8.6 Gradient clipping

Se a norma de todos os gradientes juntos passa de 1,0, o vetor é encolhido para norma 1,0, **sem
mudar a direção**. Isso protege contra um lote esquisito que geraria um passo gigante.

### 8.7 Precisão mista

Os números normalmente usam 32 bits (fp32). A precisão mista faz as contas pesadas em 16 bits
(fp16), o que é mais rápido e gasta menos memória, mantendo os pesos em 32 bits. O risco é que
gradientes muito pequenos virem zero em fp16; o **GradScaler** multiplica a perda antes do backward
para evitar isso.

**Cuidado:** o seu treino no Mac rodou em fp32, porque o código só liga o fp16 na GPU NVIDIA. Os
treinos oficiais vão resolver isso. Se o professor perguntar, a resposta honesta é essa.

### 8.8 Checkpoint e retomada

A cada 500 passos o treino salva tudo o que precisa para continuar: os pesos, o estado do AdamW, o
passo atual (que dá a posição nos dados) e a semente aleatória. Se a sessão cair, rodar o mesmo
comando continua de onde parou, com o mesmo resultado. O `final.pt` tem só os pesos, e é dele que
sai o hash SHA-256 da entrega.

---

## 9. Gerar texto: decodificação

Para gerar texto: prevê as probabilidades do próximo token, **escolhe um**, cola no fim e repete.
O jeito de escolher muda tudo:

- **Guloso (greedy):** sempre o mais provável. É o que o seu código faz hoje, e por isso o texto
  entra em loop ("a partir da pesquisa, a partir da pesquisa...").
- **Temperatura:** divide os logits por T antes do softmax.
  - T < 1 deixa a distribuição mais "pontuda": o texto fica mais conservador e repetitivo.
  - T > 1 achata a distribuição: o texto fica mais criativo e mais aleatório.
- **Top-k:** só sorteia entre os k tokens mais prováveis (por exemplo, k = 50).
- **Top-p (nucleus):** só sorteia entre os tokens mais prováveis até a soma das probabilidades
  chegar a p (por exemplo, 90%). O número de candidatos **varia**: se o modelo está confiante, sobram
  poucos; se está em dúvida, sobram muitos.

> **Professor:** "Por que top-p gera textos diferentes de top-k para o mesmo prompt?"
> **Você:** "O top-k sempre corta num número fixo de candidatos. O top-p corta pela probabilidade
> acumulada, então o número de candidatos se adapta: quando o modelo está seguro, ele considera
> poucos tokens; quando está em dúvida, considera muitos."

---

## 10. A sua Atividade 1 em uma página

- **O que é:** treinar do zero um GPT-2 pequeno (4 blocos, 4 cabeças, vetores de 256, contexto de
  256 tokens, vocabulário de 16k, 11,4M parâmetros) com introduções de TCCs da UFCG, e comparar com
  uma versão modificada (weight tying), com a mesma semente e o mesmo orçamento (1 época).
- **Feito:**
  - tokenizador próprio, idêntico ao de referência, com fertilidade 1,37 contra 2,43 do GPT-2;
  - treino vanilla: perda 9,86 → 4,66, perplexidade 105, BPB 1,34, em 14,5 min.
- **Falta:**
  - precisão mista nos treinos oficiais e memória de pico no log;
  - treino com weight tying;
  - decodificação (temperatura, top-k, top-p);
  - relatório de 4 a 6 páginas e apresentação de 10 minutos.
- **Nota:** 3 dos 10 pontos são a oral sem IA. Se você não explicar algo que entregou, a nota escrita
  daquela parte também cai.

---

## Colinha: as perguntas que mais podem cair

1. O que um modelo de linguagem prevê? *O próximo token.*
2. Por que a loss inicial é perto de 9,68? *−ln(1/16.000).*
3. O que é perplexidade? *e^perda; a dúvida equivale a escolher ao acaso entre N tokens.*
4. Por que BPB e não perplexidade para comparar tokenizadores? *Porque BPB é por byte e não depende
   do tamanho do token.*
5. O que é um bloco Transformer? *Atenção + FFN, cada uma com LayerNorm antes e residual; o seu
   modelo empilha 4.*
6. O que fazem Q, K e V? *Q procura, K é comparada com Q, V é a informação que vai na média.*
7. Por que dividir por √d? *Para o softmax não saturar.*
8. Por que a máscara é triangular? *Para o token t não ver o futuro.*
9. Por que várias cabeças? *Cada uma aprende um tipo de relação.*
10. Para que serve o residual? *O gradiente flui e a camada só soma uma correção.*
11. Por que embedding de posição? *A atenção não sabe a ordem dos tokens.*
12. O que é warmup? *Subir a lr aos poucos no começo, para não desestabilizar.*
13. O que é cosine decay? *Baixar a lr suavemente até o fim, com passos finos perto do mínimo.*
14. O que é gradient clipping? *Limitar a norma do gradiente a 1,0, sem mudar a direção.*
15. Weight tying muda o quê? *A saída reusa o embedding; −4,1M parâmetros, de 11,4M para 7,3M.*
16. Top-k × top-p? *Corte fixo × corte pela probabilidade acumulada.*
17. Por que o texto guloso repete? *Sempre pegar o mais provável cai num ciclo.*
