# Resultados do tokenizador

Gerado por `fertilidade.py`. Fertilidade = tokens / palavras, com palavras = `texto.split()`,
contadas documento a documento (a linha `<|endoftext|>` fica de fora).
Treino: 20,722 documentos, 19,992,559 palavras.
Validação: 1,152 documentos, 1,146,783 palavras.

## Fertilidade

| Tokenizador | Vocab | Tokens treino | Fertilidade treino | Tokens val | Fertilidade val |
|---|---|---|---|---|---|
| próprio 16k (ufcg16k) | 16,000 | 27.45 M | **1.373** | 1.58 M | **1.374** |
| referência 16k (professor) | 16,000 | 27.45 M | **1.373** | 1.58 M | **1.374** |
| gpt2 (tiktoken, 50.257) | 50,257 | 48.50 M | **2.426** | 2.79 M | **2.430** |
| próprio 8k | 8,000 | 30.24 M | **1.512** | 1.74 M | **1.513** |
| próprio 32k | 32,000 | 25.80 M | **1.291** | 1.48 M | **1.293** |

O tokenizador próprio de 16k é idêntico byte a byte ao de referência
(`tokenizer.json`, `vocab.json` e `merges.txt` com o mesmo hash), por isso as duas linhas coincidem.

## Segmentação

Cada palavra foi codificada com um espaço na frente (como aparece no meio de uma frase),
exceto as marcadas "início do texto".
`␣` = espaço; `/` separa tokens; `<c3>` = um byte solto de um caractere UTF-8 que o
tokenizador partiu ao meio; entre parênteses, o número de tokens.

### Acentos e cedilha

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| informação | `␣informação` (1) | `␣informação` (1) | `␣inform / a / ç / ão` (4) |
| análise | `␣análise` (1) | `␣análise` (1) | `␣an / á / l / ise` (4) |
| você | `␣você` (1) | `␣você` (1) | `␣voc / ê` (2) |
| científica | `␣científica` (1) | `␣científica` (1) | `␣c / ient / í / f / ica` (5) |
| pesquisa | `␣pesquisa` (1) | `␣pesquisa` (1) | `␣pes / qu / isa` (3) |
| português | `␣português` (1) | `␣português` (1) | `␣port / ugu / ê / s` (4) |

### Clíticos

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| dá-lo | `␣dá / - / lo` (3) | `␣dá / - / lo` (3) | `␣d / á / - / lo` (4) |
| analisá-lo | `␣analis / á / - / lo` (4) | `␣analis / á / - / lo` (4) | `␣anal / is / á / - / lo` (5) |
| fazê-lo | `␣faz / ê / - / lo` (4) | `␣faz / ê / - / lo` (4) | `␣f / az / ê / - / lo` (5) |
| tornou-se | `␣tornou / - / se` (3) | `␣tornou / - / se` (3) | `␣torn / ou / - / se` (4) |
| utilizá-las | `␣utilizá / - / las` (3) | `␣utilizá / - / las` (3) | `␣util / iz / á / - / las` (5) |
| encontra-se | `␣encontra / - / se` (3) | `␣encontra / - / se` (3) | `␣enc / ont / ra / - / se` (5) |

### Conjugações

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| estudar | `␣estudar` (1) | `␣estudar` (1) | `␣est / ud / ar` (3) |
| estudamos | `␣estudamos` (1) | `␣estudamos` (1) | `␣est / ud / am / os` (4) |
| estudaríamos | `␣estudar / íamos` (2) | `␣estudar / íamos` (2) | `␣est / ud / ar / í / am / os` (6) |
| realizaram | `␣realizaram` (1) | `␣realizaram` (1) | `␣real / iz / aram` (3) |
| realizou-se | `␣realizou / - / se` (3) | `␣realizou / - / se` (3) | `␣real / iz / ou / - / se` (5) |
| apresentaremos | `␣apresentaremos` (1) | `␣apresentaremos` (1) | `␣ap / resent / are / mos` (4) |

### Vocabulário acadêmico / regional

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| metodologia | `␣metodologia` (1) | `␣metodologia` (1) | `␣met / od / olog / ia` (4) |
| dissertação | `␣dissertação` (1) | `␣dissertação` (1) | `␣diss / ert / a / ç / ão` (5) |
| semiárido | `␣semiárido` (1) | `␣semiárido` (1) | `␣semi / á / rid / o` (4) |
| Campina | `␣Campina` (1) | `␣Campina` (1) | `␣Camp / ina` (2) |
| UFCG | `␣UFCG` (1) | `␣UFCG` (1) | `␣UFC / G` (2) |
| agroecológica | `␣agroec / ológica` (2) | `␣agroec / ológica` (2) | `␣ag / ro / ec / ol / ó / g / ica` (7) |

### Mesma palavra, formas diferentes

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| informação | `␣informação` (1) | `␣informação` (1) | `␣inform / a / ç / ão` (4) |
| informações | `␣informações` (1) | `␣informações` (1) | `␣inform / a / ç / <c3> / <b5> / es` (6) |
| Informação (início do texto) | `In / formação` (2) | `In / formação` (2) | `In / form / a / ç / ão` (5) |
| Informação | `␣Informação` (1) | `␣Informação` (1) | `␣Inform / a / ç / ão` (4) |
| INFORMAÇÃO | `␣IN / F / OR / MA / ÇÃO` (5) | `␣IN / F / OR / MA / ÇÃO` (5) | `␣IN / FOR / MA / <c3> / <87> / Ã / O` (7) |
| desinformação | `␣des / in / formação` (3) | `␣des / in / formação` (3) | `␣des / in / form / a / ç / ão` (6) |
| ações | `␣ações` (1) | `␣ações` (1) | `␣a / ç / <c3> / <b5> / es` (5) |
| não | `␣não` (1) | `␣não` (1) | `␣n / ão` (2) |

### Palavras raras ou longas

| Palavra | próprio 16k (ufcg16k) | referência 16k (professor) | gpt2 (tiktoken, 50.257) |
|---|---|---|---|
| inconstitucionalidade | `␣incons / titucional / idade` (3) | `␣incons / titucional / idade` (3) | `␣incon / st / it / uc / ional / id / ade` (7) |
| paralelepípedo | `␣paral / ele / p / íp / e / do` (6) | `␣paral / ele / p / íp / e / do` (6) | `␣par / ale / le / p / í / ped / o` (7) |
| fotossintéticos | `␣fotossin / té / ticos` (3) | `␣fotossin / té / ticos` (3) | `␣f / ot / oss / int / é / tic / os` (7) |
| Moniliophtera | `␣Mon / ili / op / h / tera` (5) | `␣Mon / ili / op / h / tera` (5) | `␣Mon / ili / oph / tera` (4) |

## Leitura

- No treino, o gpt2 do tiktoken usa 1.77× mais tokens que o nosso 16k para o mesmo texto,
  mesmo tendo um vocabulário 3× maior. Com contexto de 256 tokens, o nosso modelo "enxerga"
  ~186 palavras; com o gpt2 seriam ~106.
- Palavras frequentes do português acadêmico (com acento, conjugadas, "metodologia", "UFCG")
  viram um único token no nosso. O gpt2 quebra perto de cada acento: "ç", "á", "ê" ficam isolados,
  e "õ" nem existe como token: vira dois bytes soltos (`<c3> / <b5>`).
- Clíticos: o hífen é sempre separado pela pré-tokenização (regex do GPT-2), então "dá-lo" vira
  no mínimo 3 tokens em qualquer um dos três: `dá / - / lo`.
- Conjugação rara: "estudaríamos" vira `estudar / íamos`, radical + desinência, porque essa forma
  é rara no corpus e o BPE reaproveita pedaços frequentes.
- O mesmo "Informação" muda de tokens conforme tenha espaço antes ou não, e em CAIXA ALTA
  fragmenta bastante: o vocabulário só tem as formas comuns no corpus.
- Onde o gpt2 ganha: palavras de origem latina/inglesa que não aparecem no corpus
  (o nome científico "Moniliophtera").
- Vocabulário maior => menos tokens por palavra: 8k → 16k → 32k dá
  1.51 → 1.37 → 1.29, com ganho cada vez menor.
