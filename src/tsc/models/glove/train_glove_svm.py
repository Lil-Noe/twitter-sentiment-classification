# src/tsc/models/glove/train_glove_svm.py

import pickle

from sklearn.svm import LinearSVC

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

    # Grid of C values to test
    C_values = [0.01, 0.1, 1.0, 10.0]
    results = {}

    best_acc = -1.0
    best_C = None

    for C in C_values:
        clf = LinearSVC(C=C, random_state=0)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)

        print(f"Accuracy (val): {acc:.4f}")
        results[C] = (acc, f1)

        if acc > best_acc:
            best_acc = acc
            best_C = C

    print("\n=== Summary SVM (GloVe) on validation ===")
    for C in C_values:
        acc, f1 = results[C]
        print(f"C = {C:5} | acc = {acc:.4f} | F1 = {f1:.4f}")

    print(f"\nBest SVM: C = {best_C} with Acc = {best_acc:.4f}")

    # Re-train on the full dataset with the best C
    final_svm = LinearSVC(C=best_C, random_state=0)
    final_svm.fit(X, y)

    # Save the complete model (for analysis or dedicated SVM prediction)
    with open(GLOVE / "saved_models" / "glove_svm_model.pkl", "wb") as f:
        pickle.dump(final_svm, f)


if __name__ == "__main__":
    main()
