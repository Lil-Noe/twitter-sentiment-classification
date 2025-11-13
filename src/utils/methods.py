# src/utils/methods.py

"""This file contains useful methods used for ML projects."""

import numpy as np


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))
