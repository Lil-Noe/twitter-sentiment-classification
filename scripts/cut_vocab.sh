#!/usr/bin/env bash

# -----------------------------------------
# Script: cut_vocab.sh
# Description:
#   Keep all the words from the vocab 
#   that appear at least 5 times, 
#   in a new file vocab_cut.txt
# ----------------------------------------- 

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="$BASE_DIR/data/intermediate"

cat "$DATA_DIR/vocab_full.txt" \
    | sort -rn \
    | awk '$1 >= 5 { print $2 }' \
    > "$DATA_DIR/vocab_cut.txt"
