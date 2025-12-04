# src/tsc/models/glove/train_glove_rf.py

import pickle

from sklearn.ensemble import RandomForestClassifier

from tsc.models.glove.data import load_glove_train_data
from tsc.utils.paths import GLOVE
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def main():
    # Load data and GloVe embeddings
    X, y = load_glove_train_data()
    
    # Split train / val
    X_tr, y_tr, X_val, y_val = stratified_validation_set(
        X, y, validation_ratio=0.2, seed=0
    )

    # RF configurations to test
    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 300, "max_depth": None},
        {"n_estimators": 300, "max_depth": 20},
    ]

    results = {}
    best_acc = -1.0
    best_cfg = None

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

        results[(n_est, mdepth)] = (acc, f1)

        if acc > best_acc:
            best_acc = acc
            best_cfg = (n_est, mdepth)

    print("\n=== Summary RandomForest (GloVe) on validation ===")
    for (n_est, mdepth), (acc, f1) in results.items():
        print(
            f"n_estimators={n_est:3d}, max_depth={str(mdepth):>4} | "
            f"acc = {acc:.4f} | F1 = {f1:.4f}"
        )

    print(
        f"\nBest RF model: n_estimators={best_cfg[0]}, "
        f"max_depth={best_cfg[1]} with Acc = {best_acc:.4f}"
    )

    # Re-train on the full dataset with the best configuration
    print("\nRe-training the best RandomForest on the FULL dataset...")
    final_rf = RandomForestClassifier(
        n_estimators=best_cfg[0],
        max_depth=best_cfg[1],
        n_jobs=-1,
        random_state=0,
    )
    final_rf.fit(X, y)

    # Save the complete model
    with open(GLOVE / "saved_models" / "glove_rf_model.pkl", "wb") as f:
        pickle.dump(final_rf, f)

if __name__ == "__main__":
    main()

