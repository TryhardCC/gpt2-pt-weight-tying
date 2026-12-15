# GPT-2 do zero em português: weight tying contra o modelo vanilla

Lucas Emanuel Silva Melo · Universidade Federal de Campina Grande (UFCG)
Disciplina: Modelos de Linguagem de Grande Escala · Professor: Leandro Balby Marinho

## Resumo

Implementei do zero e treinei um GPT-2 pequeno (4 blocos, 4 cabeças, embedding e contexto de 256) em
português, nas introduções de trabalhos acadêmicos da UFCG, com um tokenizador BPE próprio de 16 mil
tokens. Comparei o vanilla com uma versão com weight tying (a mesma matriz como embedding de entrada e
cabeça de saída), com o mesmo código, semente e orçamento (1 época, 27,5M tokens). O vanilla chegou a
loss de validação 4,019 (BPB 1,160) e o weight tying a 4,162 (BPB 1,202): com 36% menos parâmetros e
~1 GB a menos de memória, o weight tying ficou um pouco pior, de forma consistente durante todo o
treino. O tokenizador próprio usa 1,37 tokens por palavra, contra 2,43 do gpt2.

## 1. Introdução

Este trabalho treina do zero, em português e numa escala pequena, o GPT-2 do livro *Build a Large
Language Model (From Scratch)* [Raschka 2024], e testa uma modificação: o weight tying.

O vanilla tem uma tabela de embeddings (token → vetor) e, separadamente, uma cabeça de saída
(vetor final → nota por token): conversões parecidas, em sentidos opostos. A ideia do weight tying é
usar a mesma tabela para as duas. Ela tem 16.000 × 256 = 4,1 milhões de parâmetros, 36% do modelo,
então um resultado parecido com o do vanilla já seria uma vantagem grande.

## 2. Hipóteses

Escritas antes dos treinos oficiais.

- **H1 (qualidade):** com weight tying, a loss de validação fica próxima da do vanilla, como em
  [Press e Wolf 2017]. No modelo deles, o tying piorou a perplexidade no treino (37,8 → 48,5), mas
  melhorou na validação (82,2 → 77,7): com menos parâmetros, o modelo decora menos o treino, ou seja,
  o tying atrapalha o overfitting.
- **H2 (velocidade):** os tokens/s ficam praticamente iguais, porque as contas não mudam: a
  multiplicação pela matriz de saída continua acontecendo, só muda de onde vêm os pesos.
- **H3 (memória):** a memória de pico fica menor, porque há menos parâmetros (e o AdamW guarda dois
  estados para cada um).
- **H4 (tokenizador):** a fertilidade do tokenizador próprio fica menor que a do gpt2, por ele ter
  sido treinado no próprio corpus.

## 3. Método

### 3.1 Dados e tokenizador

O corpus tem 20.722 documentos de treino e 1.152 de validação, separados pelo token `<|endoftext|>`
(o teste só é liberado após o prazo). O tokenizador é um BPE em nível de byte com 16 mil tokens,
treinado com a biblioteca `tokenizers` só no treino, e saiu idêntico, byte a byte, ao de referência
do professor. Ele quebra o treino em 27,5 milhões de tokens, que agrupei em janelas disjuntas de 256
tokens (o contexto do modelo), embaralhadas com semente fixa e divididas em 1.678 lotes de 64 janelas.

### 3.2 Modelo

O modelo é bem parecido com o do livro. Para prever o próximo token de um texto, ele:

1. Quebra o texto em tokens e fica só com os últimos 256 (a janela de contexto).
2. Gera o embedding de cada token (256 números), somando o embedding do token com o da sua posição,
   os dois aprendidos no treino.
3. Passa a janela por 4 blocos Transformer. Cada bloco tem 4 passos:
    - **LayerNorm:** subtrai de cada embedding a sua média e divide pelo desvio padrão (média 0,
      desvio 1), depois multiplica por uma escala e soma um deslocamento, aprendidos no treino.
    - **Atenção:** para cada embedding, gera uma *query* ("o que esse token procura?"), uma *key*
      ("o que esse token oferece a quem procura?") e um *value* ("que informação ele entrega?").
      A similaridade (produto escalar) entre a query de um token e a key de outro vira, depois de um
      softmax, o peso desse outro token. Uma máscara triangular esconde os tokens seguintes, então cada
      token só olha para ele mesmo e para os anteriores. O novo vetor é a soma dos values, ponderada
      por esses pesos. Isso é feito em 4 cabeças de 64 dimensões, juntadas por uma camada linear.
    - **Segunda LayerNorm**, com pesos próprios.
    - **Feed-forward:** expande cada embedding para 1.024 dimensões, aplica a GELU e contrai de volta
      para 256. É a parte que "pensa" sobre cada token, já com a informação trazida pela atenção.

    Se x é o embedding que entra e a = atenção(LN(x)), o que sai do bloco é x + a + FFN(LN(x + a)).
    Essas somas (conexões residuais) criam um caminho direto da entrada à saída do bloco, por onde o
    gradiente passa sem ser atenuado, o que facilita treinar vários blocos empilhados.

4. Aplica uma LayerNorm final e transforma o embedding de cada posição num logit por token do
   vocabulário. No **vanilla**, isso é feito por uma camada linear própria, sem bias. No **weight
   tying**, o logit de cada token é o produto escalar entre o embedding dele e o embedding final, ou
   seja, a similaridade entre os dois. No código é uma linha: `output_head.weight = embeddings.weight`
   (o mesmo tensor, não uma cópia).
5. Escolhe o próximo token com uma estratégia de decodificação (seção 3.4). Para gerar o seguinte,
   repete tudo; no meu Mac, isso dá cerca de 210 tokens por segundo.

O vanilla tem 11.414.016 parâmetros e o weight tying 7.318.016; a diferença é exatamente
16.000 × 256 = 4.096.000. As diferenças em relação ao livro (conferidas no repositório oficial, em
`ch04/gpt.py`) estão na Tabela 1.

**Tabela 1. Diferenças em relação ao modelo do livro.**

| | Livro | Meu código | Por quê |
|---|---|---|---|
| Dropout | 0,1 | nenhum | Com 1 época, cada exemplo é visto uma vez: não há overfitting para combater (seção 4.2) |
| Inicialização dos embeddings | normal, desvio 1 | normal, desvio 0,02 | Com tying, desvio 1 na cabeça de saída levava a loss inicial a 171, em vez de ~9,7; 0,02 é o do GPT-2 original, usado nos dois modelos |
| Tokenizador | gpt2 (50.257) | BPE próprio de 16k | Pedido pela atividade |

### 3.3 Treino

Usei AdamW com weight decay 0,1 só nos pesos das camadas lineares: bias, LayerNorms e embedding de
posição ficam sem decay, porque puxá-los para zero não faz sentido (uma LayerNorm com escala zero
apagaria a saída). No vanilla, a tabela de embeddings não recebe decay, porque não é uma camada
linear; no weight tying, ela também é a cabeça de saída, uma camada linear, e por isso recebe. A
learning rate sobe linearmente de 1e-4 a 1e-3 nos primeiros 10% dos passos (168) e desce em cosseno
até 1e-5. Uso gradient clipping em norma 1,0 e precisão mista (`torch.autocast` com bf16, com os
logits convertidos para fp32 antes da entropia cruzada). A cada 10% do treino, calculo a loss de
validação e salvo um backup; como a learning rate e a posição nos dados só dependem do número do
passo, retomar é só carregar o backup, e testei que parar e retomar dá exatamente os mesmos pesos.
O hardware foi um MacBook (GPU via MPS), com PyTorch 2.15.

Diferenças em relação ao Apêndice D do livro (conferido no notebook oficial): lá o weight decay vale
para todos os parâmetros (o enunciado pede só nos pesos), o clipping só começa depois do warmup (faço
em todos os passos, por simplicidade), e não há precisão mista nem checkpoint (exigidos aqui).

**Rigor da comparação.** Os dois treinos usam o mesmo código (commit 6199793), a mesma semente, os
mesmos dados na mesma ordem, o mesmo orçamento de tokens e o mesmo cronograma de learning rate. A
única diferença é a flag `--weight_tying`. Cada configuração rodou uma única vez.

### 3.4 Decodificação e métricas

A geração começa com `<|endoftext|>` seguido do prompt. A **gulosa** escolhe sempre o token mais
provável; a **temperatura** divide os logits por T e sorteia pelo softmax; o **top-k** sorteia entre
os k mais prováveis; o **top-p**, entre o menor conjunto dos mais prováveis cuja probabilidade somada
chega a p. A semente é fixa. Além da loss e da perplexidade, meço o BPB
(soma das losses ÷ (ln 2 × bytes do texto), que não depende do tokenizador), os tokens/s (mediana), a
memória de pico (alocada pelo driver do MPS) e a fertilidade (tokens por palavra, via `split()`).

## 4. Resultados

### 4.1 Tokenizador

Na validação (1.152 documentos, 1.146.783 palavras), o meu tokenizador gerou 1.574.990 tokens
(**1,37 por palavra**, igual à referência do enunciado) e o gpt2, 2.785.704 (**2,43 por palavra**): ele
gasta 1,77 vez mais tokens para o mesmo texto. Com 256 tokens de contexto, o meu modelo enxerga cerca
de 186 palavras de uma vez; um modelo com o gpt2 enxergaria cerca de 105. A Tabela 2 mostra a
segmentação de palavras difíceis.

**Tabela 2. Segmentação (`/` separa os tokens; entre parênteses, quantos são).**

| Palavra | BPE próprio | gpt2 |
|---|---|---|
| informação | informação (1) | inform/a/ç/ão (4) |
| análise | análise (1) | an/á/l/ise (4) |
| dá-lo | dá/-/lo (3) | d/á/-/lo (4) |
| encontra-se | encontra/-/se (3) | enc/ont/ra/-/se (5) |
| estudávamos | estud/á/vamos (3) | est/ud/á/v/am/os (6) |
| desenvolvesse | desenvol/vesse (2) | des/env/olves/se (4) |

Numa amostra de 12 palavras, foram 2,25 tokens por palavra contra 4,33. O gpt2 isola a letra
acentuada num token próprio; o meu mantém palavras acentuadas comuns e o verbo dos clíticos inteiros,
e nas conjugações corta perto da fronteira entre radical e terminação ("estud/á/vamos").

### 4.2 Vanilla contra weight tying

**Tabela 3. Resultados dos dois treinos.**

| | Vanilla | Weight tying |
|---|---|---|
| Parâmetros | 11.414.016 | 7.318.016 |
| Loss de validação (inicial → final) | 9,84 → **4,019** | 9,72 → 4,162 |
| Perplexidade de validação | **55,6** | 64,2 |
| BPB de validação | **1,160** | 1,202 |
| Tokens/s no treino (mediana) | 51.295 | 52.445 |
| Memória de pico | 6.131 MB | **5.123 MB** |
| Tempo de parede | 11,4 min | 11,0 min |
| BPB de teste | (após o prazo) | (após o prazo) |

<img src="../resultados/curvas.png" alt="Curvas de treino" width="55%">

**Figura 1.** Loss de treino (média móvel de 25 passos) e de validação (pontos) em função dos tokens
vistos; embaixo, a learning rate.

Os dois modelos começam perto de ln(16.000) = 9,68, a loss de um palpite uniforme. O vanilla fica
abaixo do weight tying desde a primeira validação (passo 167: 5,84 contra 6,08) até o fim, quando a
distância é de 0,14 nat. Nos dois, treino e validação andam juntos (loss de treino final 4,002 e 4,150), sem sinal de
overfitting, e ainda descem no final: mais tokens ajudariam os dois.

### 4.3 Amostras e decodificação

Gerei 100 tokens para cada um dos 3 prompts fixos, nos dois modelos, com gulosa, temperatura 0,7,
top-k 5 e top-k 5 + top-p 0,9 (as 24 saídas estão em `resultados/amostras.md`). No geral, nenhuma
configuração gera um texto totalmente coeso.

- **A gulosa se repetiu nas seis amostras**: "…que se encontra em um espaço de tempo, e que se
  encontra em um espaço de tempo…" (vanilla), "o solo, o solo, o solo, …" (weight tying). Como ela
  sempre pega o mais provável, uma vez dentro de um trecho repetido, a repetição vira a continuação
  mais provável [Holtzman et al. 2020].
- **A temperatura 0,7 sai da repetição, mas perde coerência**: às vezes sorteia um token improvável,
  e a frase descarrila a partir dele ("Laboratório de Pequteiras da UFCG").
- **O top-k 5 gerou o texto mais natural**, com frases gramaticais ("Este trabalho tem como objetivo
  analisar os conhecimentos e os saberes […] a partir da prática docente"). Ele corta a cauda de
  milhares de tokens improváveis, que somados têm grande chance de serem sorteados.
- **Top-k 5 + top-p 0,9 começou igual ao top-k 5** nos seis casos, por 4 a 80 palavras: com k = 5, o
  núcleo de 0,9 quase sempre tem 5 tokens ou mais, então o top-p só corta algo quando o modelo está
  muito confiante, e a partir daí os textos divergem.
- **O modelo inventa citações e números no formato certo** ("(IBGE, 2022)"): aprendeu a forma de
  uma introdução acadêmica, não os fatos. Entre os dois modelos, não vejo diferença clara nas amostras.

## 5. Discussão

**H1 (qualidade): parcialmente confirmada.** O weight tying ficou próximo, mas pior: +0,14 nat de
loss e +0,04 de BPB. No trabalho de Press e Wolf, o ganho vinha da regularização: o tying piorava o
treino e melhorava a validação. Aqui não há o que regularizar, porque com uma época só não houve
overfitting (treino e validação colados). Sobra só o lado negativo: o modelo perdeu 36% dos
parâmetros. A diferença se mantém em toda a curva, o que dá mais confiança que o número final.

**H2 (velocidade): confirmada.** 52.445 contra 51.295 tokens/s (+2%) e tempo de parede parecido: as
contas são as mesmas, e a diferença é pequena a ponto de poder ser ruído.

**H3 (memória): confirmada na direção, mas não no tamanho.** A memória caiu ~1 GB (16%), mas os
parâmetros a menos só explicam ~65 MB (4,1M × 16 bytes de peso, gradiente e dois estados do AdamW).
A medida inclui o que o alocador do MPS reserva e não devolve; pode ser efeito dele, mas não sei.

**H4 (tokenizador): confirmada.** O gpt2 foi treinado em inglês, em que acentos e terminações do
português são raros e não viram tokens próprios.

**Precisão mista: um resultado negativo.** O bf16 funcionou no Mac, mas não acelerou: num teste de 8
passos com o lote completo, fp32 levou 293 ms por passo, e bf16 e fp16, 290 ms; a memória subiu de
5,1 para 6,2 GB. O ganho vem de unidades dedicadas a 16 bits (como os tensor cores da NVIDIA), que a
GPU do Mac aparentemente não aproveita, e o autocast guarda cópias em 16 bits além das de 32. Mantive o
bf16 porque o enunciado o exige.

## 6. Limitações

Uma rodada por configuração, com a mesma semente, o que impede uma análise estatística. E uma época
só: o regime em que a regularização do weight tying mais ajudaria (overfitting) não aparece aqui.

## 7. Reprodutibilidade

O README tem um comando por experimento. Os logs de treino (CSV por passo) estão em
`logs/refatoracao/`, os resultados derivados em `resultados/`, e `test_refatoracao.py` testa formatos,
máscara causal, parâmetros, weight decay, learning rate, lotes, loss inicial e retomada. SHA-256 dos
checkpoints finais: vanilla `92207a01b24f55cd4d7c28698caa369e7357b1dc35b24fb1f5ee1dc14f113785`;
weight tying `277127658d43a94587ccaf295861c7181eb56a893c1d5cc102a33266046b2b2f`.

## Declaração de uso de IA

Usei o Claude (Anthropic) durante todo o trabalho, principalmente como professor e revisor. Escrevi
eu mesmo, com o Claude revisando e apontando erros que eu depois corrigia: o modelo (`modelo.py`), o
laço de treino com otimizador, learning rate, clipping, validação, log, backup e precisão mista
(`treino.py`), a geração com as quatro estratégias de decodificação (`generation.py`), o treino do
tokenizador, as janelas, os lotes e a fertilidade (`dataset.py`) e o ponto de entrada (`gpt.py`).

O Claude escreveu: os testes (`test_refatoracao.py`), o gráfico das curvas (`plot_curves.py`), a quebra do arquivo original (um monolito) em vários sub-arquivos, o script de medidas
extras (`medidas_extras.py`) e o README. Ele
também explicou os conceitos ao longo do caminho (atenção, LayerNorm, backward, AdamW, entre outros).
Neste relatório, o Claude montou um pequeno esqueleto com a estrutura e os números; com base nele, eu escrevi o relatório de modo "sujo", com minhas palavras, e o Claude limpou e formatou esse texto, além de encurtá-lo pela metade depois. Tudo criado
pelo Claude foi revisado por mim depois.

## Trabalhos relacionados e referências

Artigos originais das técnicas usadas (não lidos diretamente por mim): **Transformer** — Vaswani et
al. (2017), Attention Is All You Need, NeurIPS. **GPT-2** — Radford et al. (2019), Language Models are
Unsupervised Multitask Learners, OpenAI. **Base do código** — Raschka (2024), Build a Large Language
Model (From Scratch), Manning. **BPE** — Sennrich, Haddow, Birch (2016), Neural Machine Translation of
Rare Words with Subword Units, ACL. **Weight tying** — Press, Wolf (2017), Using the Output Embedding to
Improve Language Models, EACL; Inan, Khosravi, Socher (2017), Tying Word Vectors and Word Classifiers,
ICLR. **AdamW** — Loshchilov, Hutter (2019), Decoupled Weight Decay Regularization, ICLR. **Warmup e
cosseno** — Goyal et al. (2017), Accurate, Large Minibatch SGD, arXiv:1706.02677; Loshchilov, Hutter
(2017), SGDR, ICLR. **Clipping** — Pascanu, Mikolov, Bengio (2013), On the Difficulty of Training
Recurrent Neural Networks, ICML. **Precisão mista** — Micikevicius et al. (2018), Mixed Precision
Training, ICLR. **Top-p e repetição na gulosa** — Holtzman et al. (2020), The Curious Case of Neural
Text Degeneration, ICLR.
