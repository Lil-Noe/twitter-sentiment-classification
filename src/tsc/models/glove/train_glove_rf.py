# src/tsc/models/glove/train_glove_rf.py

import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from tsc.preprocess.embedding.awe import AverageWordEmbedding
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_glove_embeddings_and_data():
    """Load GloVe embeddings and encode tweets using average word embeddings."""
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    embeddings = np.load(DATA_PROCESSED / "embeddings.npy")
    encoder = AverageWordEmbedding(embeddings, vocab)

    X_list, y_list = [], []

    # Negative tweets
    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as fneg:
        for line in fneg:
            tokens = [t for t in line.strip().split(" ") if t]
            X_list.append(encoder.encode(tokens))
            y_list.append(-1)

    # Positive tweets
    with open(DATA_TWITTER / "train_pos_full.txt", encoding="utf-8") as fpos:
        for line in fpos:
            tokens = [t for t in line.strip().split(" ") if t]
            X_list.append(encoder.encode(tokens))
            y_list.append(1)

    X = np.vstack(X_list)
    y = np.array(y_list)

    return X, y


def main():
    print("Loading data and GloVe embeddings...")
    X, y = load_glove_embeddings_and_data()
    print("Data shape:", X.shape, "Labels shape:", y.shape)

    # ================================
    # Train / validation split
    # ================================
    X_tr, y_tr, X_val, y_val = stratified_validation_set(
        X, y, val_ratio=0.2, seed=0
    )
    print("Train shape:", X_tr.shape, "Validation shape:", X_val.shape)

    # Random Forest configurations to test
    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 300, "max_depth": None},
        {"n_estimators": 300, "max_depth": 20},
    ]

    results = {}
    best_f1 = -1.0
    best_cfg = None

    for cfg in configs:
        n_estimators = cfg["n_estimators"]
        max_depth = cfg["max_depth"]

        print(
            f"\n=== Random Forest "
            f"(n_estimators={n_estimators}, max_depth={max_depth}) ==="
        )

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=0,
        )

        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)

        print(f"Validation accuracy: {acc:.4f}")
        print(f"Validation F1-score: {f1:.4f}")

        results[(n_estimators, max_depth)] = (acc, f1)

        if f1 > best_f1:
            best_f1 = f1
            best_cfg = (n_estimators, max_depth)

    print("\n=== Random Forest summary (validation) ===")
    for (n_estimators, max_depth), (acc, f1) in results.items():
        print(
            f"n_estimators={n_estimators:3d}, "
            f"max_depth={str(max_depth):>4} | "
            f"acc={acc:.4f} | F1={f1:.4f}"
        )

    print(
        f"\nBest Random Forest: n_estimators={best_cfg[0]}, "
        f"max_depth={best_cfg[1]} (F1={best_f1:.4f})"
    )

    # ================================
    # Final training on full dataset
    # ================================
    print("\nTraining final Random Forest on the full dataset...")

    final_rf = RandomForestClassifier(
        n_estimators=best_cfg[0],
        max_depth=best_cfg[1],
        n_jobs=-1,
        random_state=0,
    )
    final_rf.fit(X, y)

    model_path = RESULTS / "rf_glove_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(final_rf, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Final model saved to:", model_path)


if __name__ == "__main__":
    main()
