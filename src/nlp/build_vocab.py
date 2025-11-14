#!/usr/bin/env python3

from pathlib import Path
from collections import Counter

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent

    data_in_dir = base_dir / "data" / "raw"
    data_out_dir = base_dir / "data" / "intermediate"
    data_out_dir.mkdir(parents=True, exist_ok=True)

    pos_path = data_in_dir / "train_pos_full.txt"
    neg_path = data_in_dir / "train_neg_full.txt"

    text_parts: list[str] = []
    for path in (pos_path, neg_path):
        text_parts.append(path.read_text(encoding="utf-8"))

    # Split on whitespace (comme sed + remplacement d'espaces + filtrage des lignes vides)
    words: list[str] = []
    for chunk in text_parts:
        for token in chunk.split():
            token = token.strip()
            if token:
                words.append(token)

    counts = Counter(words)

    # On garde le tri alphabétique sur le mot, comme sort dans le script shell
    out_path = data_out_dir / "vocab_full.txt"
    with out_path.open("w", encoding="utf-8") as f:
        for word in sorted(counts.keys()):
            count = counts[word]
            # format proche de `uniq -c` : nombre + espace + mot
            f.write(f"{count:7d} {word}\n")

if __name__ == "__main__":
    main()
