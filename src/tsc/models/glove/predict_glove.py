# src/tsc/models/glove/predict_glove.py

import numpy as np
import pickle
from tsc.preprocess.embedding.awe import AverageWordEmbedding

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from tsc.utils.helpers import create_csv_submission


def main():

    ### Load vocab, tweet embeddings & classifier params
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    embeddings = np.load(DATA_PROCESSED / "embeddings.npy")
    encoder = AverageWordEmbedding(embeddings, vocab)

    weights = np.load(RESULTS / "weights.npy")
    bias = np.load(RESULTS / "bias.npy")

    ### Predict on test data
    preds = []

    with open(DATA_TWITTER / "test_data.txt") as f:
        for line in f:
            tokens = [t for t in line.strip().split(" ") if t]
            vec = encoder.encode(tokens)

            score = np.dot(weights, vec) + bias
            pred = 1 if score >= 0 else -1
            preds.append(pred)

    create_csv_submission(range(len(preds)), preds, "predictions.csv")


if __name__ == "__main__":
    main()
