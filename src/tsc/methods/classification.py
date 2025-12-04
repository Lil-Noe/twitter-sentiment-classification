# src/tsc/methods/classification.py

import numpy as np


# ----------------- Helpers -----------------
def _sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def _log_loss(y, tx, w):
    """Average negative log-likelihood (y in {0,1})"""
    p = _sigmoid(tx @ w)
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def _log_grad(y, tx, w):
    p = _sigmoid(tx @ w)
    return (tx.T @ (p - y)) / len(y)


# ----------------- Methods -----------------
def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent (y ∈ {0, 1})"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    for _ in range(max_iters):
        w -= gamma * _log_grad(y, tx, w)
    return w, _log_loss(y, tx, w)


def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent (y ∈ {0, 1}, with regularization term λ∥w∥2)"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    for _ in range(max_iters):
        grad = _log_grad(y, tx, w) + 2.0 * lambda_ * w
        w -= gamma * grad
    return w, _log_loss(y, tx, w)
