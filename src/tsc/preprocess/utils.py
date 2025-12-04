# src/tsc/preprocess/utils.py

"""Contains useful classic pre-processing methods."""


import numpy as np


def add_bias_term(X):
    """Add a bias term (column of ones) to the dataset X."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    bias = np.ones((n, 1), dtype=X.dtype)
    return np.hstack([bias, X])


def imput_median(x_fit, x_transform=None):
    """Impute NaNs/infinite values in x_transform using column-wise medians from x_fit."""

    x_fit = np.asarray(x_fit, dtype=float)

    if x_transform is None:
        x_transform = x_fit
    X = np.array(x_transform, dtype=float, copy=True)

    # Change infinite values to NaNs for medians
    x_fit = x_fit.copy()
    x_fit[~np.isfinite(x_fit)] = np.nan
    X[~np.isfinite(X)] = np.nan

    medians = np.nanmedian(x_fit, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    # Replace NaNs in columns
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(medians, np.where(nan_mask)[1])

    return X


def standardize(x_fit, x_transform=None):
    """Standardize x_transform using mean/std from x_fit"""

    if x_transform is None:
        x_transform = x_fit
    X = np.array(x_transform, dtype=float, copy=True)

    mean = np.nanmean(x_fit, axis=0)
    mean = np.where(~np.isfinite(mean), 0.0, mean)

    std = np.nanstd(x_fit, axis=0)
    std = np.where((~np.isfinite(std)) | (std == 0), 1.0, std)

    return (X - mean) / std


def is_categorical(X, max_finite=15):
    """
    Detect if a column is categorical or not:
      - If enough unique finite values (> max_finite) -> continuous
      - Else -> categorical
    """
    X = np.asarray(X, dtype=float)

    nb_cols = X.shape[1]
    categoric_cols, continuous_cols = [], []

    for i in range(nb_cols):
        col = X[:, i]

        # Check the nb of (unique) finite values in a column
        finite_values = col[np.isfinite(col)]
        unique_finite = np.unique(finite_values)

        # If enough (unique) finite values, assign to continuous
        if unique_finite.size > max_finite:
            continuous_cols.append(i)
        else:
            categoric_cols.append(i)

    return categoric_cols, continuous_cols


def col_get_mode(col):
    """Return the most frequent finite value (= mode) in a column."""

    finite_values = col[np.isfinite(col)]
    if finite_values.size == 0:
        return 0.0

    values, counts = np.unique(finite_values, return_counts=True)
    mode = float(values[np.argmax(counts)])
    return mode


def one_hot_encoding(col, categories):
    """
    One-hot encode a single categorical column
    - transform a categorical column to a matrix of finite values.
    """

    n, k = col.shape[0], categories.shape[0]
    matrix = np.zeros((n, k), dtype=float)

    if k == 0:
        return matrix

    # For each category, set indicator
    for idx, cat in enumerate(categories):
        matrix[:, idx] = (col == cat).astype(float)

    return matrix
