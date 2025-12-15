# src/tsc/models/glove/train_glove_logreg.py

import pickle
import numpy as np

from sklearn.linear_model import LogisticRegression

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from tsc.preprocess.embedding.awe import AverageWordEmbedding
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_glove_embeddings_and_data():
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    embeddings = np.load(DATA_PROCESSED / "embeddings.npy")
    encoder = AverageWordEmbedding(embeddings, vocab)

    X_list, y_list = [], []

    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as fneg:
        for line in fneg:
            tokens = [t for t in line.strip().split(" ") if t]
            X_list.append(encoder.encode(tokens))
            y_list.append(-1)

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
    print(f"Data shape: {X.shape} | Labels shape: {y.shape}")

    X_tr, y_tr, X_val, y_val = stratified_validation_set(X, y, val_ratio=0.2, seed=0)
    print(f"Train shape: {X_tr.shape} | Validation shape: {X_val.shape}")

    # Hyperparameter search (C) selection by ACCURACY
    C_values = np.logspace(-5, -2, 7)
    results = {}

    best_acc = -1.0
    best_f1 = -1.0
    best_C = None

    for C in C_values:
        print(f"\n=== Logistic Regression (C={C}) ===")

        clf = LogisticRegression(
            C=C,
            max_iter=1000,
            solver="liblinear",
            random_state=0,
        )
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_val)
        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)
        print(
        "Val label distribution:",
        np.mean(y_val == 1),
        np.mean(y_val == -1),
        )
        print(
        "Val pred distribution:",
        np.mean(y_pred == 1),
        np.mean(y_pred == -1),
        )


        print(f"Validation accuracy: {acc:.4f}")
        print(f"Validation F1-score: {f1:.4f}")

        results[C] = (acc, f1)

        # Select by accuracy. If tie, prefer smaller C (stronger regularization).
        if (acc > best_acc) or (acc == best_acc and (best_C is None or C < best_C)):
            best_acc = acc
            best_f1 = f1
            best_C = C

    print("\n=== Logistic Regression summary (validation) ===")
    for C in C_values:
        acc, f1 = results[C]
        print(f"C={C:5} | acc={acc:.4f} | F1={f1:.4f}")

    print(f"\nBest Logistic Regression (by accuracy): C={best_C} | acc={best_acc:.4f} | F1={best_f1:.4f}")

    # Final training on full dataset (best accuracy hyperparams)
    print("\nTraining final Logistic Regression on the full dataset...")

    final_logreg = LogisticRegression(
        C=best_C,
        max_iter=1000,
        solver="liblinear",
        random_state=0,
    )
    final_logreg.fit(X, y)

    model_path = RESULTS / "logreg_glove_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(final_logreg, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Final model saved to:", model_path)


if __name__ == "__main__":
    main()
