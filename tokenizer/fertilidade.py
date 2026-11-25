"""Fertilidade (tokens por palavra) e exemplos de segmentação para vários tokenizadores.

Uso:
    python fertilidade.py --corpus ~/pessoal/ufcg/llm-atividade1-gpt2/corpus

Palavras = texto.split(). Tokens = ids do tokenizador, documento por documento
(a linha <|endoftext|> que separa documentos não entra na conta).
Escreve tokenizer/resultados.md.
"""

import argparse
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer

from treinar_tokenizador import ler_documentos

AQUI = Path(__file__).parent

# Exemplos de segmentação, agrupados por fenômeno.
EXEMPLOS = {
    "Acentos e cedilha": ["informação", "análise", "você", "científica", "pesquisa", "português"],
    "Clíticos": ["dá-lo", "analisá-lo", "fazê-lo", "tornou-se", "utilizá-las", "encontra-se"],
    "Conjugações": ["estudar", "estudamos", "estudaríamos", "realizaram", "realizou-se", "apresentaremos"],
    "Vocabulário acadêmico / regional": ["metodologia", "dissertação", "semiárido", "Campina", "UFCG", "agroecológica"],
    # "^" = sem espaço antes (início de linha/texto); os outros recebem um espaço na frente.
    "Mesma palavra, formas diferentes": ["informação", "informações", "^Informação", "Informação",
                                         "INFORMAÇÃO", "desinformação", "ações", "não"],
    "Palavras raras ou longas": ["inconstitucionalidade", "paralelepípedo", "fotossintéticos", "Moniliophtera"],
}

def _tabela_gpt2():
    """bytes_to_unicode do GPT-2: bytes "imprimíveis" ficam iguais, os outros viram 256+n."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


# Caminho inverso da tabela do GPT-2: recupera os bytes de um token do Hugging Face ("Ġ" -> espaço).
_CARACTERE_PARA_BYTE = _tabela_gpt2()


def mostrar(pedaco: bytes) -> str:
    """Texto legível de um token: espaço vira ␣ e bytes soltos de UTF-8 viram <c3>."""
    try:
        texto = pedaco.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(chr(b) if b < 128 else f"<{b:02x}>" for b in pedaco)
    return texto.replace(" ", "␣")


class TokHF:
    def __init__(self, nome, caminho):
        self.nome = nome
        self.tok = Tokenizer.from_file(str(caminho))

    def contar(self, docs):
        return sum(len(e.ids) for e in self.tok.encode_batch(docs))

    def pedacos(self, texto):
        tokens = self.tok.encode(texto).tokens
        return [bytes(_CARACTERE_PARA_BYTE[c] for c in t) for t in tokens]


class TokTiktoken:
    def __init__(self, nome, encoding):
        self.nome = nome
        self.enc = tiktoken.get_encoding(encoding)

    def contar(self, docs):
        return sum(len(ids) for ids in self.enc.encode_ordinary_batch(docs))

    def pedacos(self, texto):
        return [self.enc.decode_single_token_bytes(i) for i in self.enc.encode_ordinary(texto)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(Path.home() / "pessoal/ufcg/llm-atividade1-gpt2/corpus"))
    args = parser.parse_args()
    corpus = Path(args.corpus)

    principais = [
        TokHF("próprio 16k (ufcg16k)", AQUI / "ufcg16k/tokenizer.json"),
        TokHF("referência 16k (professor)", corpus / "tokenizer_16k/tokenizer.json"),
        TokTiktoken("gpt2 (tiktoken, 50.257)", "gpt2"),
    ]
    extras = [TokHF(f"próprio {v}k", AQUI / f"ufcg{v}k/tokenizer.json") for v in (8, 32)
              if (AQUI / f"ufcg{v}k/tokenizer.json").exists()]

    particoes = {}
    for nome in ("train", "val"):
        docs = list(ler_documentos(corpus / f"{nome}.txt"))
        palavras = sum(len(d.split()) for d in docs)
        particoes[nome] = (docs, palavras)
        print(f"{nome}: {len(docs)} documentos, {palavras:,} palavras")

    fert = {}
    linhas = ["| Tokenizador | Vocab | Tokens treino | Fertilidade treino | Tokens val | Fertilidade val |",
              "|---|---|---|---|---|---|"]
    for t in principais + extras:
        celulas = []
        for nome in ("train", "val"):
            docs, palavras = particoes[nome]
            n = t.contar(docs)
            celulas += [f"{n / 1e6:.2f} M", f"{n / palavras:.3f}"]
            fert[(t.nome, nome)] = n / palavras
            print(f"{t.nome:30s} {nome}: {n:,} tokens, fertilidade {n / palavras:.3f}")
        vocab = t.tok.get_vocab_size() if isinstance(t, TokHF) else t.enc.n_vocab
        linhas.append(f"| {t.nome} | {vocab:,} | {celulas[0]} | **{celulas[1]}** | {celulas[2]} | **{celulas[3]}** |")

    seg = []
    for grupo, palavras in EXEMPLOS.items():
        seg += [f"### {grupo}", "", "| Palavra | " + " | ".join(t.nome for t in principais) + " |",
                "|---" * (len(principais) + 1) + "|"]
        for p in palavras:
            # Com espaço na frente, como a palavra aparece no meio de uma frase.
            texto = p[1:] if p.startswith("^") else " " + p
            rotulo = f"{p[1:]} (início do texto)" if p.startswith("^") else p
            celulas = []
            for t in principais:
                pedacos = t.pedacos(texto)
                celulas.append(f"`{' / '.join(mostrar(x) for x in pedacos)}` ({len(pedacos)})")
            seg.append(f"| {rotulo} | " + " | ".join(celulas) + " |")
        seg.append("")

    razao = fert[(principais[2].nome, "train")] / fert[(principais[0].nome, "train")]
    _, pal_train = particoes["train"]
    _, pal_val = particoes["val"]
    md = f"""# Resultados do tokenizador

Gerado por `fertilidade.py`. Fertilidade = tokens / palavras, com palavras = `texto.split()`,
contadas documento a documento (a linha `<|endoftext|>` fica de fora).
Treino: {len(particoes['train'][0]):,} documentos, {pal_train:,} palavras.
Validação: {len(particoes['val'][0]):,} documentos, {pal_val:,} palavras.

## Fertilidade

{chr(10).join(linhas)}

O tokenizador próprio de 16k é idêntico byte a byte ao de referência
(`tokenizer.json`, `vocab.json` e `merges.txt` com o mesmo hash), por isso as duas linhas coincidem.

## Segmentação

Cada palavra foi codificada com um espaço na frente (como aparece no meio de uma frase),
exceto as marcadas "início do texto".
`␣` = espaço; `/` separa tokens; `<c3>` = um byte solto de um caractere UTF-8 que o
tokenizador partiu ao meio; entre parênteses, o número de tokens.

{chr(10).join(seg)}
## Leitura

- No treino, o gpt2 do tiktoken usa {razao:.2f}× mais tokens que o nosso 16k para o mesmo texto,
  mesmo tendo um vocabulário 3× maior. Com contexto de 256 tokens, o nosso modelo "enxerga"
  ~{256 / fert[(principais[0].nome, 'train')]:.0f} palavras; com o gpt2 seriam ~{256 / fert[(principais[2].nome, 'train')]:.0f}.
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
  {fert[('próprio 8k', 'train')] if ('próprio 8k', 'train') in fert else float('nan'):.2f} → {fert[(principais[0].nome, 'train')]:.2f} → {fert[('próprio 32k', 'train')] if ('próprio 32k', 'train') in fert else float('nan'):.2f}, com ganho cada vez menor.
"""
    (AQUI / "resultados.md").write_text(md, encoding="utf-8")
    print("escrito:", AQUI / "resultados.md")


if __name__ == "__main__":
    main()
