# src/tsc/models/glove/train_glove_logreg.py

import pickle
import numpy as np

from sklearn.linear_model import LogisticRegression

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

    # Binarize labels for logistic regression
    y_tr_bin = (y_tr == 1).astype(int)
    y_full_bin = (y == 1).astype(int)

    
    logreg = LogisticRegression(
        max_iter=1000,
        random_state=0,
        solver="liblinear",
    )
    logreg.fit(X_tr, y_tr_bin)

    # Prediction on validation set
    val_pred_bin = logreg.predict(X_val)           # 0/1
    val_pred = np.where(val_pred_bin == 1, 1, -1)  # convert to -1/1

    acc = accuracy(val_pred, y_val)
    print(f"Validation Accuracy: {acc:.4f}")

    # Train final model on full dataset
    logreg_full = LogisticRegression(
        max_iter=1000,
        random_state=0,
        solver="liblinear",
    )
    logreg_full.fit(X, y_full_bin)

    # Save the complete model
    with open(GLOVE / "saved_models" / "glove_logreg_model.pkl", "wb") as f:
        pickle.dump(logreg_full, f)


if __name__ == "__main__":
    main()
