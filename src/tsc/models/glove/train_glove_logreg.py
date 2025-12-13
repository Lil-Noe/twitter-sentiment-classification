# src/tsc/models/glove/train_glove_logreg.py

import pickle
import numpy as np

from sklearn.linear_model import LogisticRegression

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from tsc.preprocess.embedding.awe import AverageWordEmbedding
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_glove_embeddings_and_data():
    # Load vocab + embeddings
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
    # 1) STRATIFIED TRAIN / VAL SPLIT
    # ================================
    X_tr, y_tr, X_val, y_val = stratified_validation_set(
        X, y, val_ratio=0.2, seed=0
    )
    print("Train shape:", X_tr.shape, "Val shape:", X_val.shape)

    # ================================
    # 2) TRAIN + EVAL ON VALIDATION
    # ================================
    logreg = LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=0,
    )

    logreg.fit(X_tr, y_tr)

    val_pred = logreg.predict(X_val)

    acc = accuracy(val_pred, y_val)
    f1 = f1_score(val_pred, y_val)

    print("\n=== Logistic Regression (GloVe) — Validation ===")
    print(f"Accuracy (val): {acc:.4f}")
    print(f"F1-score (val): {f1:.4f}")

    # ================================
    # 3) FINAL TRAIN ON FULL DATA
    # ================================
    print("\nTraining final Logistic Regression on FULL dataset...")
    logreg.fit(X, y)

    model_path = RESULTS / "logreg_glove_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(logreg, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Final model saved to:", model_path)


if __name__ == "__main__":
    main()