import csv
import pickle

from tsc.utils.paths import RESULTS
from tsc.models.tfidf.data import load_tfidf_test_data


def main():
    model_path = RESULTS / "tfidf_svm_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    with open(model_path, "rb") as f:
        obj = pickle.load(f)

    
    vectorizer = obj["vectorizer"]
    model = obj["model"]

    X_test = load_tfidf_test_data()
    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)

    out_path = RESULTS / "submission_tfidf_svm.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Id", "Prediction"])
        for i, pred in enumerate(y_pred, start=1):
            w.writerow([i, int(pred)])

    print("Saved submission to:", out_path)


if __name__ == "__main__":
    main()
