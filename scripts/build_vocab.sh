#!/usr/bin/env bash

# -----------------------------------------
# Script: build_vocab.sh
# Description:
#   Associates the number of occurrences of each word 
#   from the Twitter datasets and sort it by alphabetical order 
#   in a new file vocab_full.txt
# ----------------------------------------- 


# This script uses GNU-style sed as gsed. 
# On Mac OS, you are required to install gnu-sed, 
# either by Conda (already present in environment.yml) or Brew.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="$BASE_DIR/twitter-datasets"
OUT_DIR="$BASE_DIR/src/word-vectors"

. "$SCRIPT_DIR/common_sed.sh"

cat "$DATA_DIR/train_pos_full.txt" "$DATA_DIR/train_neg_full.txt" \
    | "$SED" "s/ /\n/g" \
    | grep -v "^\s*$" \
    | sort \
    | uniq -c \
    > "$OUT_DIR/vocab_full.txt"
