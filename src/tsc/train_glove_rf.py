#!/usr/bin/env python3
"""
Train Random Forest classifiers on GloVe average embeddings.
- Charge vocab + embeddings GloVe
- Encode les tweets train_pos_full / train_neg_full
- Split train / validation (stratifié)
- Teste plusieurs configurations de RandomForest
- Affiche accuracy + F1 sur la validation
- Sauvegarde le meilleur modèle dans results/ (pickle)
"""

import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier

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

    # quelques configs de RandomForest à tester
    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 300, "max_depth": None},
        {"n_estimators": 300, "max_depth": 20},
    ]

    results = {}
    best_f1 = -1.0
    best_cfg = None
    best_model = None

    for cfg in configs:
        n_est = cfg["n_estimators"]
        mdepth = cfg["max_depth"]

        print(f"\n=== RandomForest (n_estimators={n_est}, max_depth={mdepth}) ===")
        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=mdepth,
            n_jobs=-1,
            random_state=0,
        )
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)

        print(f"Accuracy (val): {acc:.4f}")
        print(f"F1-score (val): {f1:.4f}")

        results[(n_est, mdepth)] = (acc, f1)

        if f1 > best_f1:
            best_f1 = f1
            best_cfg = (n_est, mdepth)
            best_model = clf

    print("\n=== Résumé RandomForest (GloVe) sur la validation ===")
    for (n_est, mdepth), (acc, f1) in results.items():
        print(
            f"n_estimators={n_est:3d}, max_depth={str(mdepth):>4} | "
            f"acc = {acc:.4f} | F1 = {f1:.4f}"
        )

    print(
        f"\nMeilleur RF: n_estimators={best_cfg[0]}, "
        f"max_depth={best_cfg[1]} avec F1 = {best_f1:.4f}"
    )

    # ré-entraîner sur tout le dataset avec la meilleure config
    print("\nRé-entraînement du meilleur RandomForest sur TOUT le dataset...")
    final_rf = RandomForestClassifier(
        n_estimators=best_cfg[0],
        max_depth=best_cfg[1],
        n_jobs=-1,
        random_state=0,
    )
    final_rf.fit(X, y)

    # sauvegarde du modèle complet
    rf_path = RESULTS / "rf_glove_model.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump(final_rf, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Modèle RandomForest final sauvegardé dans:", rf_path)


if __name__ == "__main__":
    main()

