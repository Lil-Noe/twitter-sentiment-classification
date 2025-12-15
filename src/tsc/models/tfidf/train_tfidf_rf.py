import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

from tsc.utils.paths import DATA_TWITTER, RESULTS
from tsc.preprocess.validation_split import stratified_validation_set
from tsc.utils.metrics import accuracy, f1_score


def load_text_data():
    X, y = [], []
    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                X.append(s); y.append(-1)
    with open(DATA_TWITTER / "train_pos_full.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                X.append(s); y.append(1)
    return X, np.array(y)


def main():
    seed = 0
    val_ratio = 0.2

    X, y = load_text_data()
    X_tr, y_tr, X_val, y_val = stratified_validation_set(X, y, val_ratio=val_ratio, seed=seed)

    # ---- optional: subset to keep RF feasible ----
    max_train = 200_000
    max_val = 50_000
    X_tr, y_tr = X_tr[:max_train], y_tr[:max_train]
    X_val, y_val = X_val[:max_val], y_val[:max_val]

    vectorizer = TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=50_000,   # CRUCIAL for RF
    )

    X_tr_tfidf = vectorizer.fit_transform(X_tr)
    X_val_tfidf = vectorizer.transform(X_val)

    print(f"Val label distribution: {np.mean(y_val == 1):.4f} {np.mean(y_val == -1):.4f}")

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=30,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=seed,
    )

    print("\n=== RandomForest (TF-IDF) ===")
    clf.fit(X_tr_tfidf, y_tr)
    y_pred = clf.predict(X_val_tfidf)

    print("Val pred distribution:", f"{np.mean(y_pred == 1):.6f}", f"{np.mean(y_pred == -1):.6f}")
    acc = accuracy(y_pred, y_val)
    f1 = f1_score(y_pred, y_val)
    print(f"Validation accuracy: {acc:.4f}")
    print(f"Validation F1-score: {f1:.4f}")

    # train final on full (still limited features)
    print("\nTraining final TF-IDF + RF on FULL dataset...")
    X_all_tfidf = vectorizer.fit_transform(X)
    final_rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=30,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=seed,
    )
    final_rf.fit(X_all_tfidf, y)

    out_path = RESULTS / "tfidf_rf_model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": final_rf}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Final model saved to:", out_path)


if __name__ == "__main__":
    main()
