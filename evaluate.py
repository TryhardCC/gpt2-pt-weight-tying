#   python evaluate.py <backup.pt> <text.txt>

import argparse
import math

import torch

from config import BATCH_SIZE
from dataset import break_into_windows, load_tokenizer, load_tokens
from generation import load_model
from treino import get_device


def bytes_per_token(tokenizer):
    vocab_size = tokenizer.get_vocab_size()
    table = torch.tensor([len(tokenizer.decode([i]).encode("utf-8")) for i in range(vocab_size)])
    table[0] = 1 #<|endoftext|> counts as one line break
    return table


def evaluate(model_dir, model_path, text_path, cache_dir):
    device = get_device()
    model = load_model(model_path, device)
    tokenizer = load_tokenizer(model_dir)
    byte_table = bytes_per_token(tokenizer)

    base_windows, offset_windows = break_into_windows(load_tokens(tokenizer, text_path, cache_dir))
    loss_sum = 0.0
    byte_sum = 0
    with torch.no_grad():
        for i in range(0, len(base_windows), BATCH_SIZE):
            base_batch = torch.stack(base_windows[i:i+BATCH_SIZE]).to(device)
            target_batch = torch.stack(offset_windows[i:i+BATCH_SIZE])
            logits = model(base_batch).float()
            loss_sum += torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.to(device).flatten(), reduction="sum").item()
            byte_sum += byte_table[target_batch].sum().item()

    token_count = len(base_windows) * len(base_windows[0])
    bpb = loss_sum / (math.log(2) * byte_sum)
    print(f"{text_path}: {token_count:,} tokens, {byte_sum:,} bytes")
    print(f"loss per token: {loss_sum / token_count:.4f} (perplexity {math.exp(loss_sum / token_count):.1f})")
    print(f"BPB = {bpb:.4f}")
    return bpb


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("model_path") #the backup .pt
    arg_parser.add_argument("text_path")
    arg_parser.add_argument("--model_dir", default="./model") #where tokenizer.json is
    arg_parser.add_argument("--cache_dir", default="./cache")
    args = arg_parser.parse_args()
    evaluate(args.model_dir, args.model_path, args.text_path, args.cache_dir)


if __name__ == "__main__":
    main()
