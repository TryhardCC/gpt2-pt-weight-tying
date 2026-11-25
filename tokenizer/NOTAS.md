# Tokenização, do zero

Notas para estudar para a oral. A pergunta típica é: "como o seu tokenizador segmenta
a palavra X?". O objetivo é conseguir responder sem consulta, entendendo o mecanismo.

## 1. O que é um token e por que precisamos disso

Um modelo de linguagem não lê letras: lê números. Ele tem uma tabela de embeddings com uma
linha por "peça" possível do texto, e prevê a próxima peça escolhendo uma linha dessa tabela.
Essas peças são os **tokens**, e a lista de todas as peças possíveis é o **vocabulário**.

Duas escolhas extremas, ambas ruins:

- **Uma peça por caractere.** Vocabulário minúsculo (~100), mas o texto vira uma sequência
  enorme: "informação" vira 10 tokens. Com um contexto de 256 tokens o modelo veria só ~40 palavras,
  e precisaria de muitos passos para gerar qualquer coisa.
- **Uma peça por palavra.** Sequências curtas, mas o vocabulário explode (cada conjugação,
  plural e nome próprio é uma entrada) e qualquer palavra nunca vista vira "desconhecido".

Tokens de **subpalavra** ficam no meio: palavras frequentes são uma peça só ("informação"),
palavras raras são montadas com pedaços ("estudar" + "íamos").

## 2. BPE (Byte Pair Encoding)

BPE é o algoritmo que decide quais pedaços entram no vocabulário. Ele **aprende juntando**.

**Treino** (feito uma vez, em `treinar_tokenizador.py`):

1. Comece com o vocabulário mínimo: as peças elementares (no nosso caso, os 256 bytes).
2. Escreva todo o corpus como sequência dessas peças.
3. Conte todos os **pares vizinhos** de peças. Ache o par mais frequente.
   No nosso corpus o primeiro foi `Ġ` + `d` (espaço seguido de "d": " de", " do", " da"...).
4. Crie uma peça nova que é a junção do par (`Ġd`) e substitua no corpus. Anote esse
   **merge** numa lista, em ordem.
5. Repita 3–4 até o vocabulário ter o tamanho desejado.

Nosso vocabulário: 1 token especial (`<|endoftext|>`, id 0) + 256 bytes + **15.743 merges** = 16.000.
A lista ordenada de merges fica em `ufcg16k/merges.txt`. Os primeiros são `Ġ d`, `e s`, `Ġ a`,
`o s`, `e n`... Pares muito frequentes em português aparecem cedo.

**Uso** (codificar um texto novo):

1. Quebre a palavra em bytes.
2. Entre todos os pares vizinhos, procure o que aparece **mais cedo** na lista de merges.
   Junte-o.
3. Repita até nenhum par vizinho estar na lista.

Ou seja: **para segmentar uma palavra, o tokenizador reaplica os merges na ordem em que foram
aprendidos**. Não há "dicionário de palavras": só a lista de junções.

### Exemplo real: " análise" (com espaço antes, como no meio de uma frase)

```
Ġ a n Ã ¡ l i s e            (bytes; Ã ¡ são os 2 bytes do "á", ver seção 3)
merge #2   : Ġa n Ã ¡ l i s e
merge #17  : Ġa n Ã ¡ l is e
merge #43  : Ġa n Ã¡ l is e         <- os dois bytes do "á" viram uma peça
merge #148 : Ġan Ã¡ l is e
merge #422 : Ġan Ã¡l is e
merge #514 : Ġan Ã¡lis e
merge #556 : ĠanÃ¡lis e
merge #619 : ĠanÃ¡lise              -> 1 token (id 876 = 257 + 619)
```

### Exemplo real: " estudaríamos"

```
Ġ e s t u d a r Ã Ń a m o s
... merges #1, #3, #46, #47, #49, #54, #124, #233, #797, #839 ...
Ġestud ar ÃŃ amos
merge #2517: Ġestudar ÃŃ amos
merge #9519: Ġestudar ÃŃamos        -> 2 tokens: "estudar" + "íamos"
```

O par `Ġestudar` + `íamos` nunca foi juntado: o futuro do pretérito na 1ª pessoa do plural
é raro em introduções acadêmicas. Então a palavra fica em dois pedaços, e por acaso o corte
cai bem na fronteira radical/desinência. O BPE não sabe gramática; ele só sabe frequência.
Pedaços úteis como "íamos" existem porque aparecem em muitas palavras.

### Como responder na oral, para uma palavra qualquer

1. "Primeiro a regex de pré-tokenização separa a palavra do resto: espaço+letras ficam juntos,
   pontuação e hífen ficam separados, números ficam separados."
2. "Depois a palavra vira bytes em UTF-8. Letras sem acento são 1 byte; á, ç, õ são 2 bytes."
3. "Aí aplico os merges na ordem de prioridade, sempre juntando o par vizinho que foi
   aprendido mais cedo, até não dar mais."
4. "Resultado: se a palavra é frequente no corpus, sobra 1 token. Se é rara, sobram pedaços
   frequentes (radical, sufixo, desinência)."

Para conferir uma palavra em casa:

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/ufcg16k/tokenizer.json")
enc = tok.encode(" analisá-lo")
print(enc.tokens, enc.ids)          # tokens aparecem com Ġ = espaço, Ã¡ = á
print([tok.decode([i]) for i in enc.ids])   # versão legível
```

## 3. "Nível de byte": o que significa

O computador guarda texto como **bytes** (números de 0 a 255) usando a codificação UTF-8:

- `a` = 1 byte (`61`)
- `á` = 2 bytes (`c3 a1`)
- `ç` = 2 bytes (`c3 a7`)
- `õ` = 2 bytes (`c3 b5`)

BPE **em nível de byte** começa dos 256 bytes possíveis, não das letras. Consequências:

- **Nunca existe token desconhecido.** Qualquer texto (emoji, grego, chinês, lixo de PDF) é uma
  sequência de bytes, e todo byte está no vocabulário. No pior caso, a palavra vira um token por byte.
- **Um caractere acentuado pode ser partido ao meio** se o tokenizador nunca aprendeu o merge dos
  dois bytes dele. No nosso, isso não acontece com o português (o merge `Ã` + `¡` = "á" é o #43).
  No gpt2 acontece com "õ": "ações" vira `a / ç / <c3> / <b5> / es`, dois bytes soltos que, sozinhos,
  nem são texto válido.

**Por que aparecem `Ġ` e `Ã¡` no vocabulário?** É só um truque de exibição do GPT-2: cada byte
é mostrado como um caractere imprimível. O espaço (byte 32) é mostrado como `Ġ`; os bytes `c3 a1`
(o "á") aparecem como `Ã¡`. Por isso o token "␣análise" está salvo como `ĠanÃ¡lise`. O decoder
desfaz isso e devolve o texto normal.

**O espaço faz parte da palavra.** " Informação" (meio de frase) é 1 token; "Informação" no início
do texto, sem espaço antes, é outro caso: vira `In / formação`. E "INFORMAÇÃO" em caixa alta vira
5 tokens, porque essa forma é rara no corpus.

**Pré-tokenização (a regex do GPT-2).** Antes do BPE, o texto é cortado em pedaços: palavras (com o
espaço da frente), números, pontuação. Merges só acontecem **dentro** de um pedaço. Por isso:

- "dá-lo" é sempre no mínimo `dá / - / lo`: o hífen é pontuação, fica sozinho.
  Isso vale para qualquer clítico com hífen ("analisá-lo" = `analis / á / - / lo`).
- Um token nunca junta o fim de uma palavra com o começo da próxima.

## 4. Fertilidade: por que importa

**Fertilidade = número de tokens / número de palavras.** Quanto menor, mais eficiente.

| Tokenizador | Fertilidade (treino) | Tokens para o treino inteiro |
|---|---|---|
| nosso 16k | 1,37 | 27,5 M |
| gpt2 (tiktoken) | 2,43 | 48,5 M |

Por que importa:

1. **Contexto efetivo.** O modelo vê 256 tokens de cada vez. Com o nosso tokenizador isso é
   ~186 palavras; com o gpt2 seriam ~106. O modelo "lembra" quase o dobro de texto com o nosso.
2. **Custo.** Para treinar e gerar o mesmo texto, o gpt2 precisaria de 1,77× mais passos.
   Com o orçamento fixo de ~27 M tokens, o modelo com gpt2 veria só ~57% do corpus.
3. **Dificuldade da tarefa.** Com pedaços menores, o modelo gasta capacidade aprendendo a
   soletrar ("inform" + "a" + "ç" + "ão") em vez de aprender o significado e a sintaxe.

Cuidado ao comparar **loss** entre tokenizadores diferentes: a loss é por token, e um token do gpt2
"carrega" menos texto que um nosso. Por isso existe a métrica **bits por byte (BPB)**, que divide pelo
tamanho do texto em bytes e permite comparar tokenizadores.

**Tamanho do vocabulário.** Mais vocabulário, menos tokens por palavra, mas com ganho decrescente:
8k → 1,51; 16k → 1,37; 32k → 1,29. E cada token novo custa uma linha na tabela de embeddings:
16.000 × 256 = 4,1 M parâmetros, mais da metade dos ~7 M do modelo base com weight tying.
Com 50.257 (gpt2) seriam 12,9 M só de embeddings, maior que o resto do modelo.

## 5. Por que o gpt2 do tiktoken vai mal em português

O vocabulário do GPT-2 foi aprendido em texto da web **em inglês**. Os merges que ele aprendeu
são os pares frequentes do inglês: " the", "ing", "tion"... Em português:

- Pares como "çã", "ões", "ém" quase nunca apareciam em inglês, então nunca foram juntados.
  "informação" vira `inform / a / ç / ão` (4 tokens): o "inform" veio do inglês "information".
- "õ" nem tem token próprio: vira dois bytes soltos.
- Terminações de verbo ("aram", "íamos", "emos") e palavras como "metodologia", "dissertação"
  não estão no vocabulário: "agroecológica" vira 7 tokens no gpt2 e 2 no nosso.
- Onde ele vai bem: palavras parecidas com inglês ou latim, como o nome científico
  "Moniliophtera" (4 tokens no gpt2, 5 no nosso).

Resumo: o vocabulário do gpt2 é **maior** (50 mil), mas gasto com o idioma errado.
O nosso é **menor** (16 mil), mas todo dedicado ao português acadêmico da UFCG.

## 6. O nosso tokenizador (o que foi feito e decisões)

- Biblioteca `tokenizers` da Hugging Face, `BpeTrainer`, vocabulário 16.000, `min_frequency=2`,
  pré-tokenizador e decoder `ByteLevel` (os mesmos do GPT-2), alfabeto inicial com os 256 bytes.
- Treinado **só em `train.txt`** (val nunca é visto, senão a validação ficaria otimista).
- O texto é passado documento por documento, sem a linha `<|endoftext|>`; ela é registrada como
  token especial de **id 0**, então nunca é quebrada em pedaços e serve para separar documentos
  no treino do modelo.
- Treino em ~6 segundos no Mac.

**Reprodutibilidade.** O treino do BPE da biblioteca é **determinístico**: não há aleatoriedade
(não há semente), e empates de frequência são resolvidos por uma regra fixa (ordem dos pares).
Testado: duas execuções com todos os núcleos e uma com 1 thread (`RAYON_NUM_THREADS=1`) geraram
arquivos idênticos. O que fixa o resultado é: o arquivo `train.txt`, a versão da biblioteca
(`tokenizers` 0.23.3) e os parâmetros acima. Uma versão diferente da biblioteca pode, em tese,
mudar a regra de desempate.

**Conferência com a referência.** O nosso `tokenizer.json` saiu **idêntico byte a byte** ao
`tokenizer_16k/tokenizer.json` do professor (mesmo hash, e `vocab.json`/`merges.txt` iguais).
Isso confirma que a receita é a mesma e que o resto do código pode usar qualquer um dos dois.
Fertilidade: 1,373 no treino e 1,374 na validação (o professor diz ~1,37). Os números de
8k (1,51) e 32k (1,29) também batem com o README do corpus.

## 7. Perguntas que podem cair

- *Por que não usar palavras inteiras?* Vocabulário infinito e palavras desconhecidas.
- *Por que não caracteres?* Sequências longas demais: contexto efetivo pequeno e treino caro.
- *O tokenizador pode gerar um token desconhecido?* Não: tudo é byte, e os 256 bytes estão no
  vocabulário.
- *Por que "dá-lo" tem pelo menos 3 tokens?* A regex de pré-tokenização separa o hífen;
  merges não atravessam essa fronteira.
- *Por que o mesmo texto dá loss diferente com tokenizadores diferentes?* Loss é por token, e
  tokens de tamanhos diferentes não são comparáveis; para isso existe bits por byte.
- *O que acontece se aumentar o vocabulário?* Menos tokens por palavra (sequências mais curtas),
  mas mais parâmetros de embedding e tokens raros com poucos exemplos de treino.
- *Por que treinar o tokenizador só no treino?* Para que nenhuma informação da validação vaze.
