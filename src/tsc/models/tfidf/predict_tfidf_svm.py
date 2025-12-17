import csv
import pickle
from pathlib import Path

from tsc.utils.paths import DATA_TWITTER, RESULTS


def load_test_lines():
    test_path = DATA_TWITTER / "test_data.txt"
    X_test = []
    with open(test_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                X_test.append(s)
            else:
                X_test.append("")  # garder l'alignement si jamais
    return X_test


def main():
    model_path = RESULTS / "tfidf_svm_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    with open(model_path, "rb") as f:
        obj = pickle.load(f)

    # ton pickle contient {"vectorizer": ..., "model": ...}
    vectorizer = obj["vectorizer"]
    model = obj["model"]

    X_test = load_test_lines()
    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)  # doit être en {-1, +1}

    out_path = RESULTS / "submission_tfidf_svm.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Id", "Prediction"])
        for i, pred in enumerate(y_pred, start=1):
            w.writerow([i, int(pred)])

    print("Saved submission to:", out_path)


if __name__ == "__main__":
    main()
