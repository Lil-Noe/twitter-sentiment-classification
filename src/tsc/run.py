# run.py

"""
Script to train and apply chosen model on dataset to create predictions.

Steps:
  1) Load full dataset
  2) Fit preprocessing on whole dataset
  3) Train chosen model on whole train
  4) Pick final threshold on train dataset
  5) Compute predictions
  6) Create .csv file of predictions
"""

import numpy as np
from pathlib import Path

from implementations import (
    mean_squared_error_gd,
    mean_squared_error_sgd,
    least_squares,
    ridge_regression,
    logistic_regression,
    reg_logistic_regression,
)
from src.utils.helpers import load_csv_data, create_csv_submission
from src.preprocess.pipeline import preprocess_data
from src.utils.metrics import best_threshold
from src.utils.methods import sigmoid


ITERATIONS = 1000
GAMMA = 0.02
LAMBDA = 0.01
CHOSEN_MODEL = "RIDGE_REGRESSION"


if __name__ == "__main__":

    # 1) Load full dataset
    dataset_path = Path(__file__).resolve().parent / "dataset"
    x_tr, x_tst, y_train, train_ids, test_ids = load_csv_data(dataset_path, False)

    # 2) Fit preprocessing on whole dataset
    x_fit = x_tr.copy()
    x_train = preprocess_data(x_fit, x_tr)
    x_test = preprocess_data(x_fit, x_tst)

    y_train_pos = (y_train == 1).astype(int)
    initial_weights = np.zeros(x_train.shape[1], dtype=float)

    # 3) Train chosen model on whole train

    ### For mean_squared_error_gd :
    if CHOSEN_MODEL == "MEAN_SQUARED_ERROR_GD":
        w, _ = mean_squared_error_gd(
            y_train, x_train, initial_weights, ITERATIONS, GAMMA
        )
        train_preds = x_train @ w
        test_preds = x_test @ w

    ### For mean_squared_error_sgd :
    if CHOSEN_MODEL == "MEAN_SQUARED_ERROR_SGD":
        w, _ = mean_squared_error_sgd(
            y_train, x_train, initial_weights, ITERATIONS, GAMMA
        )
        train_preds = x_train @ w
        test_preds = x_test @ w

    ### For least_squares :
    if CHOSEN_MODEL == "LEAST_SQUARES":
        w, _ = least_squares(y_train, x_train)
        train_preds = x_train @ w
        test_preds = x_test @ w

    ### For ridge_regression :
    if CHOSEN_MODEL == "RIDGE_REGRESSION":
        w, _ = ridge_regression(y_train, x_train, LAMBDA)
        train_preds = x_train @ w
        test_preds = x_test @ w

    ### For logistic_regression :
    if CHOSEN_MODEL == "LOGISTIC_REGRESSION":
        w, _ = logistic_regression(
            y_train_pos, x_train, initial_weights, ITERATIONS, GAMMA
        )
        train_preds = sigmoid(x_train @ w)
        test_preds = sigmoid(x_test @ w)

    ### For reg_logistic_regression :
    if CHOSEN_MODEL == "REG_LOGISTIC_REGRESSION":
        w, _ = reg_logistic_regression(
            y_train_pos, x_train, LAMBDA, initial_weights, ITERATIONS, GAMMA
        )
        train_preds = sigmoid(x_train @ w)
        test_preds = sigmoid(x_test @ w)

    # 4) Pick final threshold on train dataset
    best_threshold = float(best_threshold(train_preds, y_train))

    # 6) Compute predictions
    y_pred = np.where(test_preds >= best_threshold, 1, -1)

    # 7) Create .csv file of predictions
    create_csv_submission(test_ids, y_pred, "submission.csv")
