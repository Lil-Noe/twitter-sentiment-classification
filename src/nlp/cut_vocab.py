#!/usr/bin/env python3

from pathlib import Path

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent

    data_dir = base_dir / "data" / "intermediate"
    in_path = data_dir / "vocab_full.txt"
    out_path = data_dir / "vocab_cut.txt"

    entries: list[tuple[int, str]] = []

    with in_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            try:
                count = int(parts[0])
            except ValueError:
                # ligne foireuse: on ignore
                continue

            word = parts[1]
            if count >= 5:
                entries.append((count, word))

    # Tri décroissant sur le nombre d'occurrences, comme `sort -rn`
    entries.sort(key=lambda cw: cw[0], reverse=True)

    with out_path.open("w", encoding="utf-8") as f:
        for _, word in entries:
            f.write(word + "\n")

if __name__ == "__main__":
    main()
