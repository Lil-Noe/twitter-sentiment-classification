#!/usr/bin/env python3
"""
Train Logistic Regression on GloVe average embeddings.

- Charge vocab + embeddings GloVe
- Encode les tweets train_pos_full / train_neg_full
- Split train / validation (stratifié)
- Entraîne une Logistic Regression, affiche accuracy + F1 sur la validation
- Ré-entraîne sur TOUT le dataset
- Sauvegarde les poids (weights, bias) dans results/ pour tsc.predict
"""

import pickle
import numpy as np

from sklearn.linear_model import LogisticRegression

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from tsc.nlp.awe import AverageWordEmbedding
from tsc.utils.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_glove_embeddings_and_data():
    """Charge vocab, embeddings GloVe et encode tous les tweets train."""
    # vocab + embeddings
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    embeddings = np.load(DATA_PROCESSED / "embeddings.npy")
    encoder = AverageWordEmbedding(embeddings, vocab)

    X_list = []
    y_list = []

    # tweets négatifs
    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as fneg:
        for line in fneg:
            tokens = [t for t in line.rstrip("\n").split(" ") if t]
            X_list.append(encoder.encode(tokens))
            y_list.append(-1)

    # tweets positifs
    with open(DATA_TWITTER / "train_pos_full.txt", encoding="utf-8") as fpos:
        for line in fpos:
            tokens = [t for t in line.rstrip("\n").split(" ") if t]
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
    # 1) TRAIN / VALIDATION SPLIT
    # ================================
    X_tr, y_tr, X_val, y_val = stratified_validation_set(
        X, y, validation_ratio=0.2, seed=0
    )
    print("Train shape:", X_tr.shape, "Val shape:", X_val.shape)

    # labels binaires {0,1} pour scikit-learn
    y_tr_bin = (y_tr == 1).astype(int)

    # ================================
    # 2) ENTRAÎNEMENT + ÉVAL SUR VAL
    # ================================
    # (on pourrait tuner C, mais on garde la version simple ici)
    logreg = LogisticRegression(
        max_iter=1000,
        random_state=0,
        solver="liblinear",
    )
    logreg.fit(X_tr, y_tr_bin)

    # prédiction sur la validation
    val_pred_bin = logreg.predict(X_val)          # 0/1
    val_pred = np.where(val_pred_bin == 1, 1, -1)  # converti en -1 / 1

    acc = accuracy(val_pred, y_val)
    f1 = f1_score(val_pred, y_val)

    print("\n=== Logistic Regression (GloVe) – Validation ===")
    print(f"Accuracy (val): {acc:.4f}")
    print(f"F1-score (val): {f1:.4f}")

    # ================================
    # 3) ENTRAÎNEMENT FINAL SUR TOUT
    # ================================
    print("\nTraining final Logistic Regression on FULL dataset...")
    y_bin_full = (y == 1).astype(int)

    logreg_full = LogisticRegression(
        max_iter=1000,
        random_state=0,
        solver="liblinear",
    )
    logreg_full.fit(X, y_bin_full)

    weights = logreg_full.coef_[0]
    bias = logreg_full.intercept_[0]

    # sauvegarde pour tsc.predict
    np.save(RESULTS / "weights.npy", weights)
    np.save(RESULTS / "bias.npy", bias)

    print("\n=== Logistic Regression (GloVe) – Final model ===")
    print(f"Weights shape: {weights.shape}, Bias: {bias}")


if __name__ == "__main__":
    main()
