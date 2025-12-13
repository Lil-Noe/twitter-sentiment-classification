# src/tsc/models/glove/train_glove_svm.py

import pickle
import numpy as np

from sklearn.svm import LinearSVC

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

    # Values of C to evaluate
    C_values = [0.01, 0.1, 1.0, 10.0]
    results = {}

    best_f1 = -1.0
    best_C = None

    for C in C_values:
        print(f"\n=== Linear SVM (C={C}) ===")

        clf = LinearSVC(C=C, random_state=0)
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_val)

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)

        print(f"Validation accuracy: {acc:.4f}")
        print(f"Validation F1-score: {f1:.4f}")

        results[C] = (acc, f1)

        if f1 > best_f1:
            best_f1 = f1
            best_C = C

    print("\n=== Linear SVM summary (validation) ===")
    for C in C_values:
        acc, f1 = results[C]
        print(f"C={C:5} | acc={acc:.4f} | F1={f1:.4f}")

    print(f"\nBest Linear SVM: C={best_C} (F1={best_f1:.4f})")

    # ================================
    # Final training on full dataset
    # ================================
    print("\nTraining final Linear SVM on the full dataset...")

    final_svm = LinearSVC(C=best_C, random_state=0)
    final_svm.fit(X, y)

    model_path = RESULTS / "svm_glove_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(final_svm, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Final model saved to:", model_path)


if __name__ == "__main__":
    main()