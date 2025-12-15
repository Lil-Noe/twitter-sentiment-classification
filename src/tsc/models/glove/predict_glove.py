# src/tsc/models/glove/predict_glove.py

import argparse
import pickle
from tsc.models.glove.data import load_glove_test_data

import numpy as np

from tsc.preprocess.embedding.awe import AverageWordEmbedding
from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS, GLOVE
from tsc.utils.helpers import create_csv_submission


def main():
    # ================================
    # 1) LOAD VOCAB + EMBEDDINGS
    # ================================
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    # Load test data
    X_test = load_glove_test_data()

    # ================================
    # 2) LOAD TRAINED MODEL
    # ================================
    model_path = RESULTS / "logreg_glove_model.pkl"
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print("Loaded model:", model_path)

    # ================================
    # 3) PREDICT ON TEST DATA
    # ================================
    preds = []

    with open(DATA_TWITTER / "test_data.txt", encoding="utf-8") as f:
        for line in f:
            tokens = [t for t in line.strip().split(" ") if t]
            vec = encoder.encode(tokens).reshape(1, -1)

            pred = model.predict(vec)[0]  # -1 or +1
            preds.append(pred)

    # ================================
    # 4) SAVE SUBMISSION
    # ================================
    out_path = RESULTS / "predictions.csv"
    create_csv_submission(range(len(preds)), preds, out_path)

    print("Submission saved to:", out_path)


if __name__ == "__main__":
    main()