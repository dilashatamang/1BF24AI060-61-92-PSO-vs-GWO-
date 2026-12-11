"""Two-dimensional benchmark functions used by PSO and GWO.

All three benchmarks are minimization problems.  Their known global optimum is
f(0, 0) = 0.  The vectorized implementations accept either one point with
shape ``(2,)`` or an array of points with shape ``(n, 2)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def sphere(x: np.ndarray | list[float]) -> np.ndarray | float:
    """Sphere function: sum of squared coordinates."""
    values = np.asarray(x, dtype=float)
    return np.sum(values * values, axis=-1)


def rastrigin(x: np.ndarray | list[float]) -> np.ndarray | float:
    """Rastrigin function with a highly multimodal landscape."""
    values = np.asarray(x, dtype=float)
    n = values.shape[-1]
    return 10.0 * n + np.sum(
        values * values - 10.0 * np.cos(2.0 * np.pi * values), axis=-1
    )


def ackley(x: np.ndarray | list[float]) -> np.ndarray | float:
    """Ackley function with many local minima around the global optimum."""
    values = np.asarray(x, dtype=float)
    n = values.shape[-1]
    a = 20.0
    b = 0.2
    c = 2.0 * np.pi
    sum_squares = np.sum(values * values, axis=-1)
    sum_cos = np.sum(np.cos(c * values), axis=-1)
    return (
        -a * np.exp(-b * np.sqrt(sum_squares / n))
        - np.exp(sum_cos / n)
        + a
        + np.e
    )


FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sphere": sphere,
    "rastrigin": rastrigin,
    "ackley": ackley,
}

FUNCTION_LABELS = {
    "sphere": "Sphere",
    "rastrigin": "Rastrigin",
    "ackley": "Ackley",
}

# Symmetric bounds contain the known optimum at the origin.  Both algorithms
# always receive exactly the same boundary array in a comparison.
BOUNDS: dict[str, tuple[float, float]] = {
    "sphere": (-5.0, 5.0),
    "rastrigin": (-5.12, 5.12),
    "ackley": (-5.0, 5.0),
}

KNOWN_OPTIMA = {
    name: {"position": [0.0, 0.0], "value": 0.0} for name in FUNCTIONS
}

DIMENSIONS = 2


def validate_function_name(name: object) -> str:
    if not isinstance(name, str) or name.lower() not in FUNCTIONS:
        choices = ", ".join(sorted(FUNCTIONS))
        raise ValueError(f"Unknown optimization function. Choose one of: {choices}.")
    return name.lower()


def evaluate(function_name: str, x: np.ndarray | list[float]) -> float:
    """Evaluate one two-dimensional point and return a Python float."""
    function_name = validate_function_name(function_name)
    point = np.asarray(x, dtype=float)
    if point.shape != (DIMENSIONS,):
        raise ValueError("A single evaluation requires exactly two coordinates.")
    if not np.all(np.isfinite(point)):
        raise ValueError("Coordinates must be finite numbers.")
    return float(FUNCTIONS[function_name](point))


def evaluate_population(
    function_name: str, points: np.ndarray | list[list[float]]
) -> np.ndarray:
    """Evaluate an ``(n, 2)`` population and return an ``(n,)`` array."""
    function_name = validate_function_name(function_name)
    population = np.asarray(points, dtype=float)
    if population.ndim != 2 or population.shape[1] != DIMENSIONS:
        raise ValueError("Population must have shape (n, 2).")
    if not np.all(np.isfinite(population)):
        raise ValueError("Population coordinates must be finite numbers.")
    result = FUNCTIONS[function_name](population)
    return np.asarray(result, dtype=float).reshape(population.shape[0])
