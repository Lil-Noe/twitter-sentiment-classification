#!/usr/bin/env python3
import numpy as np
import pickle
from pathlib import Path

from tsc.utils.paths import DATA_PROCESSED, DATA_TWITTER, RESULTS
from sklearn.linear_model import LogisticRegression
from tsc.nlp.awe import AverageWordEmbedding


def main():

    ### Load vocab and tweet embeddings
    with open(DATA_PROCESSED / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    embeddings = np.load(DATA_PROCESSED / "embeddings.npy")
    encoder = AverageWordEmbedding(embeddings, vocab)

    ### Associate labels and encode tweets

    embeddings_list = []
    labels_list = []

    with open(DATA_TWITTER / "train_neg_full.txt", encoding="utf-8") as fneg:
        for line in fneg:
            line = line.rstrip("\n")
            tokens = [t for t in line.split(" ") if t]
            vec = encoder.encode(tokens)
            embeddings_list.append(vec)
            labels_list.append(-1)

    with open(DATA_TWITTER / "train_pos_full.txt", encoding="utf-8") as fpos:
        for line in fpos:
            line = line.rstrip("\n")
            tokens = [t for t in line.split(" ") if t]
            vec = encoder.encode(tokens)
            embeddings_list.append(vec)
            labels_list.append(1)

    embedding_matrix = np.vstack(embeddings_list)
    labels = np.array(labels_list)

    ### Train a logistic regression classifier
    labels_bin = (labels == 1).astype(int)

    logreg = LogisticRegression(max_iter=1000, random_state=0)
    logreg.fit(embedding_matrix, labels_bin)

    weights = logreg.coef_[0]
    bias = logreg.intercept_[0]

    ### Save values for predictions
    np.save(RESULTS / "weights.npy", weights)
    np.save(RESULTS / "bias.npy", bias)

    print(f"Weights shape: {weights.shape}, Bias : {bias}")
    print(f"Weights: {weights}")


if __name__ == "__main__":
    main()
