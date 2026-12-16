"""Polynomial model."""
import numpy as np


def quadratic(x, a, b, c):
    """y = a*x^2 + b*x + c"""
    x = np.asarray(x, float)
    return a * x**2 + b * x + c
