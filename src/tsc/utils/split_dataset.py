#!/usr/bin/env python3
import argparse
import random
from pathlib import Path
from tsc.utils.paths import DATA_TWITTER, DATA_PROCESSED
from tsc.utils.validation_split import stratified_validation_set
from tsc.utils.helpers import write_csv


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split positive and negative tweet files into "
            "train/val with labels and concatenate them."
        )
    )

    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.01,
        help="Fraction of data to use for splitting (default: 0.01).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Random seed for shuffling data.",
    )
    return parser.parse_args()


def main():
    args = parse_args()


    with (DATA_TWITTER / "train_pos_full.txt").open("r", encoding="utf-8") as f:
        pos_lines = [line.rstrip("\n") for line in f if line.strip() != ""]

    with (DATA_TWITTER / "train_neg_full.txt").open("r", encoding="utf-8") as f:
        neg_lines = [line.rstrip("\n") for line in f if line.strip() != ""]

    train_set, val_set = stratified_validation_set(
        pos_lines, neg_lines, val_ratio=args.split_ratio, seed=args.seed
    )

    write_csv(DATA_PROCESSED / "tweets_train.csv", train_set)
    write_csv(DATA_PROCESSED / "tweets_val.csv", val_set)

if __name__ == "__main__":
    main()
