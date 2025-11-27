#!/usr/bin/env python3
"""
Train SVM classifiers on GloVe average embeddings.
- Charge vocab + embeddings GloVe
- Encode les tweets train_pos_full / train_neg_full
- Split train / validation (stratifié)
- Entraîne plusieurs SVM (différents C)
- Affiche accuracy + F1 sur la validation
- Sauvegarde le meilleur modèle dans results/ (pickle)
"""

import pickle
import numpy as np

from sklearn.svm import LinearSVC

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

    # split train / val
    X_tr, y_tr, X_val, y_val = stratified_validation_set(
        X, y, validation_ratio=0.2, seed=0
    )
    print("Train shape:", X_tr.shape, "Val shape:", X_val.shape)

    # grille de C à tester
    C_values = [0.01, 0.1, 1.0, 10.0]
    results = {}

    best_f1 = -1.0
    best_C = None
    best_model = None

    for C in C_values:
        print(f"\n=== LinearSVC (C={C}) ===")
        clf = LinearSVC(C=C, random_state=0)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)

        print(f"Accuracy (val): {acc:.4f}")
        print(f"F1-score (val): {f1:.4f}")

        results[C] = (acc, f1)

        if f1 > best_f1:
            best_f1 = f1
            best_C = C
            best_model = clf

    print("\n=== Résumé SVM (GloVe) sur la validation ===")
    for C in C_values:
        acc, f1 = results[C]
        print(f"C = {C:5} | acc = {acc:.4f} | F1 = {f1:.4f}")

    print(f"\nMeilleur SVM: C = {best_C} avec F1 = {best_f1:.4f}")

    # ré-entraîner sur tout le dataset avec le meilleur C
    print("\nRé-entraînement du meilleur SVM sur TOUT le dataset...")
    final_svm = LinearSVC(C=best_C, random_state=0)
    final_svm.fit(X, y)

    # sauvegarde du modèle complet (pour analyse ou prédiction dédiée SVM)
    svm_path = RESULTS / "svm_glove_model.pkl"
    with open(svm_path, "wb") as f:
        pickle.dump(final_svm, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Modèle SVM final sauvegardé dans:", svm_path)


if __name__ == "__main__":
    main()
