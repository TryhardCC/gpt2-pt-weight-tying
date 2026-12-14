#   python refatoracao/gpt.py --mode train_tokenizer
#   python refatoracao/gpt.py --mode train_model [--weight_tying]

import argparse

from dataset import train_tokenizer
from treino import train_model


def generate(model_path):
    print("generate:", model_path)


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--mode", default="generate", choices=["generate", "train_model", "train_tokenizer"])
    arg_parser.add_argument("--model_path", default="./model")
    arg_parser.add_argument("--tokenizer_implementation", default="lib", choices=["lib", "lib_join_words", "hand_implemented"])
    arg_parser.add_argument("--corpus_path", default="./corpus/train.txt")
    arg_parser.add_argument("--validation_path", default="./corpus/val.txt")
    arg_parser.add_argument("--log_dir", default="./log")
    arg_parser.add_argument("--backup_path", default="./backup")
    arg_parser.add_argument("--load_backup", default=None)
    arg_parser.add_argument("--cache_dir", default="./cache")
    arg_parser.add_argument("--weight_tying", action="store_true")

    args = arg_parser.parse_args()

    if args.mode == "generate":
        generate(args.model_path)
    elif args.mode == "train_model":
        train_model(args.model_path, args.corpus_path, args.validation_path, args.cache_dir, args.log_dir, args.backup_path, args.load_backup, args.weight_tying)
    elif args.mode == "train_tokenizer":
        train_tokenizer(args.model_path, args.tokenizer_implementation, args.corpus_path)


if __name__ == "__main__":
    main()
