"""Tokenizador, pré-tokenização e janelas de treino.

Vem quase todo do notebook inicial do professor (atividade1_inicio.ipynb), seções 3 a 6.
A única diferença é como os lotes são sorteados: em vez do DataLoader, uma permutação
explícita das janelas feita com semente fixa (`ordem_das_janelas`). Assim a "posição no
dataloader" de um checkpoint é só o número do passo, e retomar não precisa reler lotes.
"""

import hashlib
import os

import numpy as np
import torch
from tokenizers import Tokenizer

SEP = "\n<|endoftext|>\n"  # separador de documentos nos arquivos .txt do corpus


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""

    def __init__(self, caminho):
        self.caminho = caminho
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        assert self.eot_id is not None, f"{caminho} não tem o token <|endoftext|>"
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        # <|endoftext|> já é reconhecido como token especial pelo tokenizer.json
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def sha256_arquivo(caminho):
    """Impressão digital de um arquivo. Usada para não misturar tokenizadores diferentes."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def tokenizar_texto(texto, tokenizer, tamanho_lote=1000):
    """Codifica cada documento separadamente e põe <|endoftext|> no fim de cada um.
    Os ids cabem em uint16 porque o vocabulário tem 16.000 tokens (< 65.536)."""
    docs = [d for d in texto.split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)


def pre_tokenizar(caminho_txt, tokenizer, pasta_cache):
    """Tokeniza o arquivo uma vez e guarda os ids em .npy; nas próximas vezes só carrega.
    O nome do cache inclui o hash do tokenizador e o tamanho do texto, para que trocar
    de tokenizador ou de arquivo gere um cache novo em vez de reaproveitar o errado."""
    assert tokenizer.n_vocab <= 65536, "ids não cabem em uint16"
    tok_hash = sha256_arquivo(tokenizer.caminho)[:12]
    nome = os.path.splitext(os.path.basename(caminho_txt))[0]
    destino = os.path.join(pasta_cache, f"{nome}_{tok_hash}_{os.path.getsize(caminho_txt)}.npy")
    if os.path.exists(destino):
        return np.load(destino)
    with open(caminho_txt, encoding="utf-8") as f:
        ids = tokenizar_texto(f.read(), tokenizer)
    os.makedirs(pasta_cache, exist_ok=True)
    np.save(destino + ".tmp.npy", ids)          # grava num temporário e renomeia:
    os.replace(destino + ".tmp.npy", destino)   # se a sessão cair no meio, não fica arquivo pela metade
    return ids


class GPTDatasetTokens:
    """As janelas do GPTDatasetV1 do livro (cap. 2), recortadas sob demanda de um array de ids.

    Janela k: entrada = ids[k*stride : k*stride + max_length]
              alvo    = a mesma janela deslocada uma posição (o próximo token de cada posição).
    Com stride = max_length as janelas não se sobrepõem: cada token é visto uma vez por época.
    """

    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]
        return x, y

    def lote(self, indices):
        """Monta um lote (b, max_length) com as janelas pedidas, sem laço em Python.
        Dá o mesmo resultado que torch.stack([self[i][0] for i in indices]), e o mesmo para y."""
        inicios = torch.as_tensor(indices) * self.stride            # (b,)
        posicoes = inicios[:, None] + torch.arange(self.max_length)  # (b, max_length)
        return self.ids[posicoes], self.ids[posicoes + 1]


def ordem_das_janelas(n_janelas, seed):
    """Embaralhamento da época: uma permutação das janelas que depende só da semente.
    O lote do passo p são as posições [p*B, (p+1)*B) desta permutação, então retomar
    no passo p é só continuar daí."""
    gerador = torch.Generator().manual_seed(seed)
    return torch.randperm(n_janelas, generator=gerador)
