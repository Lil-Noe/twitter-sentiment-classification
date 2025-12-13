"""
Utilities to split datasets into stratified training and validation sets.

Supports:
1) Arrays: stratified_validation_set(X, y, validation_ratio=0.2, seed=0)
   -> returns X_tr, y_tr, X_val, y_val

2) Pos/Neg sets (backward compatible):
   stratified_validation_set(pos_set, neg_set, val_ratio=0.2, seed=0)
   -> returns train_set, val_set as list[(item, label)]
"""

import numpy as np


def stratified_validation_set(a, b, validation_ratio=None, val_ratio=None, seed=42):
    """
    If called with (X, y): returns X_tr, y_tr, X_val, y_val.
    If called with (pos_set, neg_set): returns train_set, val_set.
    """

    # unify naming
    if validation_ratio is None and val_ratio is None:
        val_ratio = 0.2
    elif val_ratio is None:
        val_ratio = validation_ratio

    assert 0 < val_ratio < 1, "val_ratio must be between 0 and 1"

    rng = np.random.default_rng(seed)

    # ---- Case 1: (X, y) arrays ----
    # We detect it by: b is 1D labels and a is 2D (or at least array-like with same length)
    X = a
    y = b

    try:
        X = np.asarray(X)
        y = np.asarray(y)
    except Exception:
        X = a
        y = b

    if hasattr(X, "shape") and hasattr(y, "shape") and len(X) == len(y):
        # assume array mode if y looks like labels
        # stratify by unique labels in y
        idx_by_class = {}
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            idx_by_class[cls] = idx

        val_idx = []
        tr_idx = []
        for cls, idx in idx_by_class.items():
            n_val = int(len(idx) * val_ratio)
            val_idx.append(idx[:n_val])
            tr_idx.append(idx[n_val:])

        val_idx = np.concatenate(val_idx)
        tr_idx = np.concatenate(tr_idx)
        rng.shuffle(val_idx)
        rng.shuffle(tr_idx)

        return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]

    # ---- Case 2: (pos_set, neg_set) lists ----
    pos_set = list(a)
    neg_set = list(b)

    rng.shuffle(pos_set)
    rng.shuffle(neg_set)

    pos_val_size = int(len(pos_set) * val_ratio)
    neg_val_size = int(len(neg_set) * val_ratio)

    pos_train_set = pos_set[:-pos_val_size] if pos_val_size > 0 else pos_set
    pos_val_set = pos_set[-pos_val_size:] if pos_val_size > 0 else []

    neg_train_set = neg_set[:-neg_val_size] if neg_val_size > 0 else neg_set
    neg_val_set = neg_set[-neg_val_size:] if neg_val_size > 0 else []

    train_set = [(x, 1) for x in pos_train_set] + [(x, 0) for x in neg_train_set]
    val_set = [(x, 1) for x in pos_val_set] + [(x, 0) for x in neg_val_set]

    rng.shuffle(train_set)
    rng.shuffle(val_set)

    return train_set, val_set
