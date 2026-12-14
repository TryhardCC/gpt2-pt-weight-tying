# Texto -> tokens -> janelas -> lotes. Inclui o treino do tokenizador.

import hashlib
import os
import tiktoken

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from config import BATCH_SIZE, VOCAB_SIZE, WINDOW_LENGTH


def train_tokenizer(model_dir, tokenizer_implementation, corpus_path):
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

    os.makedirs(model_dir, exist_ok=True)
    tokenizer.save(os.path.join(model_dir, "tokenizer.json"))


def load_tokenizer(model_dir):
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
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

def tokenizer_stats(model_dir, text_path):
    tokenizer = load_tokenizer(model_dir)
    text = open(text_path, encoding="utf-8").read()
    docs = text.split("\n<|endoftext|>\n")[:-1] #corpus ends with endoftext, making last doc empty
    print("doc count:", len(docs))
    word_count = 0
    for doc in docs:
        word_count += len(doc.split())
    print("word count:", word_count)

    tok_count = 0
    for encoded_doc in tokenizer.encode_batch(docs):
        tok_count += len(encoded_doc.ids)

    gpt2_tokenizer = tiktoken.get_encoding("gpt2")
    gpt2_tok_count = 0
    for encoded_doc in gpt2_tokenizer.encode_ordinary_batch(docs):
        gpt2_tok_count += len(encoded_doc)

    print("our token count:", tok_count, "our fertility:", tok_count / word_count, )
    print("their token count:", gpt2_tok_count, "their fertility:", gpt2_tok_count / word_count)

    test_words = {
        "accents": ["informação", "análise", "público", "pôr"],
        "clitics": ["dá-lo", "fazê-lo", "encontra-se", "tornou-se"],
        "conjugations": ["estudávamos", "realizaram", "desenvolvesse", "fizéssemos"],
    }
    sample_word_count = 0
    sample_tok_count = 0
    sample_gpt2_tok_count = 0
    for category, words in test_words.items():
        print(f"\n{category}:")
        for word in words:
            text = " " + word #with a space, like in the middle of a sentence
            our_pieces = [tokenizer.decode([i]) for i in tokenizer.encode(text).ids]
            gpt2_pieces = [gpt2_tokenizer.decode([i]) for i in gpt2_tokenizer.encode_ordinary(text)]
            print(f"{word} | ours: {'/'.join(our_pieces)} ({len(our_pieces)}) | gpt2: {'/'.join(gpt2_pieces)} ({len(gpt2_pieces)})")
            sample_word_count += 1
            sample_tok_count += len(our_pieces)
            sample_gpt2_tok_count += len(gpt2_pieces)

    print(f"\nsample fertility ({sample_word_count} words) | ours: {sample_tok_count / sample_word_count:.2f} | gpt2: {sample_gpt2_tok_count / sample_word_count:.2f}")


        
    
