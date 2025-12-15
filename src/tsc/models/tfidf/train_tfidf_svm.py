import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from tsc.utils.paths import DATA_TWITTER, RESULTS
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_text_data():
    X, y = [], []

    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                X.append(s)
                y.append(-1)

    with open(DATA_TWITTER / "train_pos_full.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                X.append(s)
                y.append(1)

    return X, np.array(y)


def main():
    seed = 0
    val_ratio = 0.2

    X, y = load_text_data()
    X_tr, y_tr, X_val, y_val = stratified_validation_set(X, y, val_ratio=val_ratio, seed=seed)

    vectorizer = TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=300_000,
    )

    X_tr_tfidf = vectorizer.fit_transform(X_tr)
    X_val_tfidf = vectorizer.transform(X_val)

    # LinearSVC tune: C (regularization)
    C_list = np.logspace(-3, 1, 7)  # 0.001 -> 10

    results = {}
    best_acc = -1.0
    best_C = None

    print(f"Val label distribution: {np.mean(y_val == 1):.4f} {np.mean(y_val == -1):.4f}")

    for C in C_list:
        print(f"\n=== LinearSVC (C={C}) ===")

        clf = LinearSVC(C=C, class_weight=None)  # class_weight="balanced" si dataset déséquilibré
        clf.fit(X_tr_tfidf, y_tr)

        y_pred = clf.predict(X_val_tfidf)

        print(
            "Val pred distribution:",
            f"{np.mean(y_pred == 1):.6f}",
            f"{np.mean(y_pred == -1):.6f}",
        )

        acc = accuracy(y_pred, y_val)
        f1 = f1_score(y_pred, y_val)
        print(f"Validation accuracy: {acc:.4f}")
        print(f"Validation F1-score: {f1:.4f}")

        results[C] = (acc, f1)
        if acc > best_acc:
            best_acc = acc
            best_C = C

    print("\n=== LinearSVC summary (validation) ===")
    for C, (acc, f1) in results.items():
        print(f"C={C:<10} | acc={acc:.4f} | F1={f1:.4f}")

    print(f"\nBest LinearSVC: C={best_C} | acc={results[best_C][0]:.4f} | F1={results[best_C][1]:.4f}")

    # Final train on full dataset
    print("\nTraining final TF-IDF + LinearSVC on FULL dataset...")
    X_all_tfidf = vectorizer.fit_transform(X)
    final_clf = LinearSVC(C=best_C)
    final_clf.fit(X_all_tfidf, y)

    out_path = RESULTS / "tfidf_svm_model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": final_clf}, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Final model saved to:", out_path)


if __name__ == "__main__":
    main()
