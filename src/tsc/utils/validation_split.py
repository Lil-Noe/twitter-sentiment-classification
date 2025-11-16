# src/utils/validation_split.py

"""Utilities to split datasets into stratified training and validation sets."""

import numpy as np


def stratified_validation_set(x_train, y_train, validation_ratio=0.2, seed=42):
    """Split the training dataset into a training and validation set."""

    assert 0 < validation_ratio < 1, "The validation ratio must be between 0 and 1"

    # Initialize random number generator for reproducibility
    rng = np.random.default_rng(seed)

    # Separate classes
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == -1)[0]

    # Shuffle indices
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_set_size = int(len(pos_idx) * validation_ratio)
    neg_set_size = int(len(neg_idx) * validation_ratio)

    #  Concatenate random indices of each class for validation set
    val_idx = np.concatenate([pos_idx[:pos_set_size], neg_idx[:neg_set_size]])
    # Concatenate the rest for training set
    tr_idx = np.concatenate([pos_idx[pos_set_size:], neg_idx[neg_set_size:]])

    # Re-shuffle to equally distribute classes in sets
    rng.shuffle(tr_idx)
    rng.shuffle(val_idx)

    # Split
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_tr, y_tr = x_train[tr_idx], y_train[tr_idx]

    return x_tr, y_tr, x_val, y_val
