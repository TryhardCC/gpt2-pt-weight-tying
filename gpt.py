#   python gpt.py --mode train_tokenizer
#   python gpt.py --mode train_model [--weight_tying]
#   python gpt.py --mode evaluate --model_path <backup.pt> --validation_path <text.txt>

import argparse

from dataset import train_tokenizer, tokenizer_stats
from treino import train_model
from generation import generate
from evaluation import evaluate

def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--mode", default="generate", choices=["generate", "train_model", "train_tokenizer", "evaluate", "tokenizer_stats"])
    arg_parser.add_argument("--model_dir", default="./model")
    arg_parser.add_argument("--model_path", default="")
    arg_parser.add_argument("--tokenizer_implementation", default="lib", choices=["lib", "lib_join_words", "hand_implemented"])
    arg_parser.add_argument("--corpus_path", default="./corpus/train.txt")
    arg_parser.add_argument("--validation_path", default="./corpus/val.txt")
    arg_parser.add_argument("--log_dir", default="./log")
    arg_parser.add_argument("--backup_path", default="./backup")
    arg_parser.add_argument("--load_backup", default=None)
    arg_parser.add_argument("--cache_dir", default="./cache")
    arg_parser.add_argument("--weight_tying", action="store_true")
    arg_parser.add_argument("--max_generation_length", default=100, type=int)
    arg_parser.add_argument("--generation_initial_text", default="")
    arg_parser.add_argument("--temperature", default=1, type=float)
    arg_parser.add_argument("--top_k", default=0, type=int)
    arg_parser.add_argument("--top_p", default=0, type=float)


    args = arg_parser.parse_args()

    if args.mode == "generate":
        generate(args.model_dir, args.model_path, args.max_generation_length, args.generation_initial_text, args.temperature, args.top_k, args.top_p)
    elif args.mode == "train_model":
        train_model(args.model_dir, args.corpus_path, args.validation_path, args.cache_dir, args.log_dir, args.backup_path, args.load_backup, args.weight_tying)
    elif args.mode == "train_tokenizer":
        train_tokenizer(args.model_dir, args.tokenizer_implementation, args.corpus_path)
    elif args.mode == "evaluate":
        evaluate(args.model_dir, args.model_path, args.validation_path, args.cache_dir)
    elif args.mode == "tokenizer_stats":
        tokenizer_stats(args.model_dir, args.validation_path)


if __name__ == "__main__":
    main()
