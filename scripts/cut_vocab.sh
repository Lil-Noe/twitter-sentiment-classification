#!/usr/bin/env bash

# -----------------------------------------
# Script: cut_vocab.sh
# Description:
#   Keep all the words from the vocab 
#   that appear at least 5 times, 
#   in a new file vocab_cut.txt
# ----------------------------------------- 


# This script uses GNU-style sed as gsed. 
# On Mac OS, you are required to install gnu-sed, 
# either by Conda (already present in environment.yml, see docs/) or Brew.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="$BASE_DIR/data/intermediate"

. "$SCRIPT_DIR/common_sed.sh"

cat "$DATA_DIR/vocab_full.txt" \
    | "$SED" "s/^\s\+//g" \
    | sort -rn \
    | grep -v "^[1234]\s" \
    | cut -d' ' -f2 \
    > "$DATA_DIR/vocab_cut.txt"
