# src/train.py
"""
Model selection / experimentation:
1) Load x_train, y_train
2) Stratified train/val split
3) Preprocess (fit on train-split; apply to val)
4) Grid-search the six implementations with sensible hyperparams
5) Pick best by F1 (tie-break Acc, then smaller thr)
6) Print best summary and save to best_config.json
   Saved fields: model, params, val_f1, val_acc, val_thr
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
from src.utils.helpers import load_csv_data
from src.preprocess.pipeline import preprocess_data
from src.utils.validation_split import stratified_validation_set
from src.utils.metrics import best_threshold, f1_score, accuracy
from src.utils.methods import sigmoid


ITERS_MSE_GD = [500, 1000, 3000]
GAMMAS_MSE_GD = [1e-3, 5e-4, 1e-4]

ITERS_MSE_SGD = [3000, 10000, 20000]
GAMMAS_MSE_SGD = [1e-3, 5e-4, 1e-4]

LAMBDAS_RIDGE = [1e-4, 1e-2, 3e-2, 5e-2, 7e-2, 9e-2]

ITERS_LOGISTIC = [1000, 3000, 5000]
GAMMAS_LOGISTIC = [0.1, 0.05, 0.02, 0.01]

ITERS_REG_LOGISTIC = [1000, 3000, 5000]
LAMBDAS_REG_LOGISTIC = [1e-4, 1e-3, 1e-2, 1e-1]
GAMMAS_REG_LOGISTIC = [0.05, 0.02, 0.01]


if __name__ == "__main__":

    # 1) Load full dataset
    dataset_path = Path(__file__).resolve().parent / "dataset"
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data(dataset_path, False)

    # 2) Create a validation set by splitting the dataset
    x_tr, y_tr, x_val, y_val = stratified_validation_set(x_train, y_train)

    # 3) Fit preprocessing on train set, apply on whole
    x_fit = x_tr.copy()
    x_tr = preprocess_data(x_fit, x_tr)
    x_val = preprocess_data(x_fit, x_val)

    # 4) Train multiple models with hyperparameters & print results

    ### For mean_squared_error_gd :
    # for iters in ITERS_MSE_GD:
    #     for gamma in GAMMAS_MSE_GD:
    #         initial_weights = np.zeros(x_tr.shape[1], dtype=float)
    #         w, _ = mean_squared_error_gd(y_tr, x_tr, initial_weights, iters, gamma)
    #         y_pred = x_val @ w

    #         threshold = best_threshold(y_pred, y_val)
    #         y_bin = np.where(y_pred >= threshold, 1, -1)
    #         print(
    #             f"MSE-GD  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Iters={iters}, Gamma={gamma}, Thresh={float(threshold)}"
    #         )

    # ### For mean_squared_error_sgd :
    # for iters in ITERS_MSE_SGD:
    #     for gamma in GAMMAS_MSE_SGD:
    #         initial_weights = np.zeros(x_tr.shape[1], dtype=float)
    #         w, _ = mean_squared_error_sgd(y_tr, x_tr, initial_weights, iters, gamma)
    #         y_pred = x_val @ w

    #         threshold = best_threshold(y_pred, y_val)
    #         y_bin = np.where(y_pred >= threshold, 1, -1)
    #         print(
    #             f"MSE-SGD  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Iters={iters}, Gamma={gamma}, Thresh={float(threshold)}"
    #         )

    # ### For least_squares :
    # w, _ = least_squares(y_tr, x_tr)
    # y_pred = x_val @ w

    # threshold = best_threshold(y_pred, y_val)
    # y_bin = np.where(y_pred >= threshold, 1, -1)
    # print(
    #     f"LEAST_SQUARES  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Thresh={float(threshold)}"
    # )

    ### For ridge_regression :
    for lambda_ in LAMBDAS_RIDGE:
        w, _ = ridge_regression(y_tr, x_tr, lambda_)
        y_pred = x_val @ w

        threshold = best_threshold(y_pred, y_val)
        y_bin = np.where(y_pred >= threshold, 1, -1)
        print(
            f"RIDGE  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Lambda={lambda_}, Thresh={float(threshold)}"
        )

    # ### For logistic_regression :
    # for iters in ITERS_LOGISTIC:
    #     for gamma in GAMMAS_LOGISTIC:
    #         y_tr_pos = (y_tr == 1).astype(int)
    #         initial_weights = np.zeros(x_tr.shape[1], dtype=float)

    #         w, _ = logistic_regression(y_tr_pos, x_tr, initial_weights, iters, gamma)
    #         y_pred = sigmoid(x_val @ w)

    #         threshold = best_threshold(y_pred, y_val)
    #         y_bin = np.where(y_pred >= threshold, 1, -1)
    #         print(
    #             f"LOGISTIC  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Iters={iters}, Gamma={gamma}, Thresh={float(threshold)}"
    #         )

    # ### For reg_logistic_regression :
    # for iters in ITERS_REG_LOGISTIC:
    #     for lambda_ in LAMBDAS_REG_LOGISTIC:
    #         for gamma in GAMMAS_REG_LOGISTIC:
    #             y_tr_pos = (y_tr == 1).astype(int)
    #             initial_weights = np.zeros(x_tr.shape[1], dtype=float)

    #             w, _ = reg_logistic_regression(
    #                 y_tr_pos, x_tr, lambda_, initial_weights, iters, gamma
    #             )
    #             y_pred = sigmoid(x_val @ w)

    #             threshold = best_threshold(y_pred, y_val)
    #             y_bin = np.where(y_pred >= threshold, 1, -1)
    #             print(
    #                 f"REG_LOGISTIC  ---  F1={float(f1_score(y_bin, y_val))},  Acc={float(accuracy(y_bin, y_val))}   |  Lambda={lambda_}, Iters={iters}, Gamma={gamma}, Thresh={float(threshold)}"
    #             )
