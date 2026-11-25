"""Treina um tokenizador BPE em nível de byte (vocabulário 16.000 por padrão) só com train.txt.

Uso:
    python treinar_tokenizador.py --corpus ~/pessoal/ufcg/llm-atividade1-gpt2/corpus
    python treinar_tokenizador.py --vocab 8000   # variantes para comparação (ufcg8k/, ufcg32k/)

Gera tokenizer/ufcg16k/tokenizer.json (+ vocab.json e merges.txt).
A configuração é a mesma do tokenizador de referência do professor:
<|endoftext|> é o id 0, depois os 256 bytes, depois os merges.
"""

import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

EOT = "<|endoftext|>"
VOCAB_SIZE = 16_000


def ler_documentos(caminho):
    """Lê o train.txt e devolve um documento por vez (sem a linha <|endoftext|>).

    Treinar por documento garante que o separador nunca vire parte de um merge.
    """
    linhas = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            if linha.strip() == EOT:
                if linhas:
                    yield "".join(linhas)
                linhas = []
            else:
                linhas.append(linha)
    if linhas:
        yield "".join(linhas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(Path.home() / "pessoal/ufcg/llm-atividade1-gpt2/corpus"))
    parser.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    parser.add_argument("--saida", default=None, help="padrão: tokenizer/ufcg<vocab/1000>k")
    args = parser.parse_args()
    if args.saida is None:
        args.saida = str(Path(__file__).parent / f"ufcg{args.vocab // 1000}k")

    # 1. Modelo BPE vazio: o vocabulário vai ser aprendido.
    tokenizer = Tokenizer(models.BPE())

    # 2. Pré-tokenização em nível de byte (igual ao GPT-2): o texto vira bytes,
    #    e cada byte vira um caractere visível (o espaço vira "Ġ"). A regex do GPT-2
    #    separa palavras, números e pontuação antes do BPE, então um merge nunca
    #    junta pedaços de palavras diferentes.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    # 3. Treinador: começa com os 256 bytes e faz merges até chegar a 16.000 tokens.
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=2,
        special_tokens=[EOT],  # primeiro da lista => id 0
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    arquivo = Path(args.corpus) / "train.txt"  # só o treino, nunca val.txt
    tokenizer.train_from_iterator(ler_documentos(arquivo), trainer=trainer)

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(saida / "tokenizer.json"))
    tokenizer.model.save(str(saida))  # vocab.json e merges.txt

    assert tokenizer.token_to_id(EOT) == 0
    print(f"vocabulário: {tokenizer.get_vocab_size()} tokens -> {saida / 'tokenizer.json'}")


if __name__ == "__main__":
    main()
