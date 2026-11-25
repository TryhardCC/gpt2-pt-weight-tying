"""Bits por byte (BPB) de um checkpoint num arquivo de texto.

Uso:
    python evaluate.py <checkpoint.pt> <arquivo.txt> [--tokenizer caminho/tokenizer.json]

Mesma conta da seção 9 do notebook do professor:
    BPB = soma das losses (em nats) / (ln 2 × número de bytes dos tokens avaliados)

A loss em nats dividida por ln 2 vira bits; dividir pelo número de bytes do texto torna
o número comparável entre tokenizadores diferentes (um tokenizador que corta o texto em
mais pedaços tem loss por token menor, mas não necessariamente menos bits por byte).
"""

import argparse
import math
import os

import torch

from dados import GPTDatasetTokens, TokenizadorUFCG, sha256_arquivo, tokenizar_texto
from model import GPTModel


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def bytes_por_token(tokenizer):
    """Quantos bytes UTF-8 cada token do vocabulário representa (igual ao notebook do professor)."""
    tabela = torch.tensor([len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)])
    tabela[tokenizer.eot_id] = 1  # o separador conta como um caractere de quebra de linha
    return tabela


@torch.no_grad()
def bits_por_byte(model, token_ids, tokenizer, context_length, device, batch_size=64):
    """BPB sobre janelas sem sobreposição. Os poucos tokens do fim que não completam
    uma janela ficam de fora, e os bytes são contados só para os tokens avaliados."""
    dataset = GPTDatasetTokens(token_ids, context_length, context_length)
    tabela_bytes = bytes_por_token(tokenizer)
    model.eval()
    soma_loss, soma_bytes = 0.0, 0
    for inicio in range(0, len(dataset), batch_size):
        x, y = dataset.lote(range(inicio, min(inicio + batch_size, len(dataset))))
        logits = model(x.to(device))
        soma_loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1).float(), y.to(device).flatten(), reduction="sum").item()
        soma_bytes += tabela_bytes[y].sum().item()
    return soma_loss / (math.log(2) * soma_bytes)


def carregar_modelo(caminho_checkpoint, device):
    """Aceita tanto o checkpoint de treino (ultimo.pt) quanto o final (final.pt):
    os dois têm as chaves "model" e "config"."""
    ck = torch.load(caminho_checkpoint, map_location=device, weights_only=False)
    model = GPTModel(ck["config"]["modelo"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main():
    parser = argparse.ArgumentParser(description="Calcula o BPB de um checkpoint num arquivo de texto.")
    parser.add_argument("checkpoint")
    parser.add_argument("arquivo")
    parser.add_argument("--tokenizer", default=None,
                        help="caminho do tokenizer.json (padrão: o que foi usado no treino)")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    device = escolher_dispositivo()
    model, ck = carregar_modelo(args.checkpoint, device)

    caminho_tok = args.tokenizer or ck["config"]["tokenizer_resolvido"]
    if not os.path.exists(caminho_tok):
        raise SystemExit(f"Tokenizador não encontrado em {caminho_tok}. Passe --tokenizer.")
    # Confere que é o MESMO tokenizador do treino; com outro, o BPB não significaria nada
    if sha256_arquivo(caminho_tok) != ck["config"]["tokenizer_sha256"]:
        raise SystemExit(f"{caminho_tok} não é o tokenizador usado no treino (hash diferente).")
    tokenizer = TokenizadorUFCG(caminho_tok)

    with open(args.arquivo, encoding="utf-8") as f:
        token_ids = tokenizar_texto(f.read(), tokenizer)

    bpb = bits_por_byte(model, token_ids, tokenizer, ck["config"]["modelo"]["context_length"],
                        device, args.batch_size)
    print(f"BPB = {bpb:.4f}  ({args.arquivo}, {len(token_ids):,} tokens, checkpoint do passo {ck.get('passo', '?')})")


if __name__ == "__main__":
    main()
