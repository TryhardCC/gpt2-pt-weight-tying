# Texto -> tokens -> janelas -> lotes. Inclui o treino do tokenizador.

import hashlib
import os

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from config import BATCH_SIZE, VOCAB_SIZE, WINDOW_LENGTH


def train_tokenizer(model_path, tokenizer_implementation, corpus_path):
    if tokenizer_implementation != "lib":
        raise NotImplementedError #TODO

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())

    corpus = open(corpus_path, encoding="utf-8").read()
    corpus = corpus.split("\n<|endoftext|>\n")

    tokenizer.train_from_iterator(corpus, trainer=trainer)

    os.makedirs(model_path, exist_ok=True)
    tokenizer.save(os.path.join(model_path, "tokenizer.json"))


def load_tokenizer(model_path):
    tokenizer_path = os.path.join(model_path, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError("run train_tokenizer first")
    return Tokenizer.from_file(tokenizer_path)


def tokenize_with_cache(tokenizer, text, cache_dir):
    tokenizer_hash = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()[:8]
    joined_hash = tokenizer_hash + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    cache_path = os.path.join(cache_dir, joined_hash+".pt")
    if os.path.exists(cache_path):
        print("Cache hit for tokenization.")
        return torch.load(cache_path)
    print("Starting tokenization...")
    text_tokens = torch.tensor(tokenizer.encode(text).ids)
    print("Tokenization done.")
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(text_tokens, cache_path + ".tmp")
    os.replace(cache_path + ".tmp", cache_path)
    return text_tokens


def load_tokens(tokenizer, text_path, cache_dir):
    """Lê um arquivo de texto e devolve os ids dos tokens (com cache)."""
    text = open(text_path, encoding="utf-8").read()
    return tokenize_with_cache(tokenizer, text, cache_dir)


def break_into_windows(tokens):
    base_windows, offset_windows = [], []

    for i in range(0, len(tokens), WINDOW_LENGTH):
        if (i + WINDOW_LENGTH + 1 > len(tokens)):
            break
        base_windows.append(tokens[i:i+WINDOW_LENGTH])
        offset_windows.append(tokens[i+1:i+WINDOW_LENGTH+1])

    order = torch.randperm(len(base_windows))

    base_windows = [base_windows[i] for i in order]
    offset_windows = [offset_windows[i] for i in order]
    return base_windows, offset_windows


def break_into_batches(tokens):
    base_windows, offset_windows = break_into_windows(tokens)

    base_batches = [torch.stack(base_windows[i*BATCH_SIZE:(i+1)*BATCH_SIZE]) for i in range(len(base_windows)//BATCH_SIZE)]
    offset_batches = [torch.stack(offset_windows[i*BATCH_SIZE:(i+1)*BATCH_SIZE]) for i in range(len(offset_windows)//BATCH_SIZE)]
    return base_batches, offset_batches
