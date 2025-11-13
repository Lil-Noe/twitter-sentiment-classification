# implementations.py

import numpy as np


# ----------------- Helpers for MSE -----------------
def _mse_loss(y, tx, w):
    e = y - tx @ w
    return (e @ e) / (2 * len(y))


def _mse_grad(y, tx, w):
    e = y - tx @ w
    return -(tx.T @ e) / len(y)


# ----------------- Helpers for Logistic -----------------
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


# ----------------- 1. Linear regression GD -----------------
def mean_squared_error_gd(y, tx, initial_w, max_iters, gamma):
    """Linear regression using gradient descent"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    for _ in range(max_iters):
        w -= gamma * _mse_grad(y, tx, w)
    return w, _mse_loss(y, tx, w)


# ----------------- 2. Linear regression SGD -----------------
def mean_squared_error_sgd(y, tx, initial_w, max_iters, gamma):
    """Linear regression using stochastic gradient descent"""
    rng = np.random.default_rng()
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    n = len(y)
    for _ in range(max_iters):
        i = rng.integers(0, n)  # mini-batch size 1
        xi = tx[i : i + 1]
        yi = y[i : i + 1]
        w -= gamma * _mse_grad(yi, xi, w)
    return w, _mse_loss(y, tx, w)


# ----------------- 3. Least squares -----------------
def least_squares(y, tx):
    """Least squares regression using a numerically stable solver."""
    # np.linalg.lstsq handles singular matrices
    w, residuals, rank, s = np.linalg.lstsq(tx, y, rcond=None)
    loss = _mse_loss(y, tx, w)
    return w, loss


# ----------------- 4. Ridge regression -----------------
def ridge_regression(y, tx, lambda_):
    """Ridge regression using normal equations"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    n, d = tx.shape
    A = tx.T @ tx + (2.0 * n * lambda_) * np.eye(d)
    b = tx.T @ y
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback to pseudo-inverse solution when A is singular
        w = np.linalg.pinv(A) @ b
    return w, _mse_loss(y, tx, w)


# ----------------- 5. Logistic regression -----------------
def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent (y ∈ {0, 1})"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    for _ in range(max_iters):
        w -= gamma * _log_grad(y, tx, w)
    return w, _log_loss(y, tx, w)


# ----------------- 6. Regularized logistic regression -----------------
def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent (y ∈ {0, 1}, with regularization term λ∥w∥2)"""
    y = np.asarray(y)
    tx = np.asarray(tx, dtype=float)
    w = np.asarray(initial_w, dtype=float).copy()
    for _ in range(max_iters):
        grad = _log_grad(y, tx, w) + 2.0 * lambda_ * w
        w -= gamma * grad
    return w, _log_loss(y, tx, w)
