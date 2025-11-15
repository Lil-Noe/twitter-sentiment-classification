#!/usr/bin/env bash

# -----------------------------------------
# Script: build_vocab.sh
# Description:
#   Associates the number of occurrences of each word 
#   from the Twitter datasets and sort it by alphabetical order 
#   in a new file vocab_full.txt
# ----------------------------------------- 

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_IN_DIR="$BASE_DIR/data/raw/twitter-datasets"
DATA_OUT_DIR="$BASE_DIR/data/intermediate"
 
cat "$DATA_IN_DIR/train_pos_full.txt" "$DATA_IN_DIR/train_neg_full.txt" \
    | tr -s '[:space:]' '\n' \
    | grep -v '^[[:space:]]*$' \
    | sort \
    | uniq -c \
    > "$DATA_OUT_DIR/vocab_full.txt"
