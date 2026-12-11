"""Grey Wolf Optimizer (GWO) for two-dimensional benchmarks."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from .functions import DIMENSIONS, KNOWN_OPTIMA, evaluate_population, validate_function_name

ROLE_LABELS = {
    "alpha": "ALPHA (α) – Best solution",
    "beta": "BETA (β) – Second-best solution",
    "delta": "DELTA (δ) – Third-best solution",
    "omega": "OMEGA (ω) – Remaining wolves",
}

ROLE_COLORS = {
    "alpha": "#fbbf24",  # Gold
    "beta": "#3b82f6",   # Blue
    "delta": "#a855f7",  # Purple
    "omega": "#9ca3af",  # Grey
}


class GWO:
    """Grey Wolf Optimizer with dynamically recalculated α/β/δ rankings.

    At every iteration wolves are ranked by current fitness.  The three best
    wolves become alpha, beta and delta; every remaining wolf is omega.  For
    each leader L in {alpha, beta, delta}, and for each omega/current wolf X::

        r1, r2  ~ Uniform(0, 1)
        A = 2*a*r1 - a
        C = 2*r2
        D = |C*L - X|
        X_L = L - A*D

    The next wolf position is the mean of X_alpha, X_beta and X_delta.  The
    encircling parameter ``a`` decreases linearly from 2 to 0.  While |A| > 1
    wolves tend to explore; while |A| < 1 they tend to exploit.  Larger-pack
    details and movement are calculated in Python, not in the renderer.
    """

    def __init__(
        self,
        population_size: int = 30,
        max_iterations: int = 100,
        function_name: str = "sphere",
        bounds: tuple[float, float] = (-5.0, 5.0),
        seed: int | None = None,
        initial_positions: np.ndarray | list[list[float]] | None = None,
    ) -> None:
        if isinstance(population_size, bool) or int(population_size) != population_size:
            raise ValueError("population_size must be an integer.")
        if int(population_size) < 4:
            raise ValueError("population_size must be at least 4 (three leaders plus omega).")
        if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations:
            raise ValueError("max_iterations must be an integer.")
        if int(max_iterations) < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.population_size = int(population_size)
        self.max_iterations = int(max_iterations)
        self.function_name = validate_function_name(function_name)
        self.lower, self.upper = self._validate_bounds(bounds)
        self.bounds = (self.lower, self.upper)
        self.dimensions = DIMENSIONS
        self.rng = np.random.default_rng(seed)

        if initial_positions is None:
            self.positions = self.rng.uniform(
                self.lower, self.upper, size=(self.population_size, self.dimensions)
            )
        else:
            supplied = np.asarray(initial_positions, dtype=float)
            if supplied.shape != (self.population_size, self.dimensions):
                raise ValueError("initial_positions must have shape (population_size, 2).")
            if not np.all(np.isfinite(supplied)):
                raise ValueError("initial_positions must contain finite numbers.")
            self.positions = np.clip(supplied, self.lower, self.upper).copy()

        self.fitness = evaluate_population(self.function_name, self.positions)
        self.iteration = 0
        self.a = 2.0
        self.history: list[float] = []
        self.execution_time = 0.0

        self.alpha_position = self.positions[0].copy()
        self.beta_position = self.positions[0].copy()
        self.delta_position = self.positions[0].copy()
        self.alpha_fitness = float("inf")
        self.beta_fitness = float("inf")
        self.delta_fitness = float("inf")
        self.alpha_score = self.alpha_fitness
        self.beta_score = self.beta_fitness
        self.delta_score = self.delta_fitness
        self.roles = ["omega"] * self.population_size
        self.order = np.arange(self.population_size)
        self.best_position_so_far = self.positions[0].copy()
        self.best_fitness_so_far = float("inf")

        self._rank_and_record(initial=True)

    @staticmethod
    def _validate_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
        try:
            lower, upper = bounds
            lower = float(lower)
            upper = float(upper)
        except (TypeError, ValueError) as exc:
            raise ValueError("bounds must contain lower and upper numbers.") from exc
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError("bounds must be finite and lower must be less than upper.")
        return lower, upper

    @property
    def best_fitness(self) -> float:
        return float(self.history[-1]) if self.history else float(self.best_fitness_so_far)

    @property
    def best_solution(self) -> list[float]:
        return self.best_position_so_far.tolist()

    @property
    def average_fitness(self) -> float:
        return float(np.mean(self.fitness))

    @property
    def phase(self) -> str:
        return "Exploration" if self.a > 1.0 else "Exploitation"

    def _rank_and_record(self, initial: bool = False) -> None:
        """Recalculate alpha/beta/delta/omega from current population fitness."""
        order = np.argsort(self.fitness, kind="stable")
        self.order = order
        self.roles = ["omega"] * self.population_size
        self.roles[int(order[0])] = "alpha"
        self.roles[int(order[1])] = "beta"
        self.roles[int(order[2])] = "delta"

        alpha_index, beta_index, delta_index = (int(index) for index in order[:3])
        self.alpha_position = self.positions[alpha_index].copy()
        self.beta_position = self.positions[beta_index].copy()
        self.delta_position = self.positions[delta_index].copy()
        self.alpha_fitness = float(self.fitness[alpha_index])
        self.beta_fitness = float(self.fitness[beta_index])
        self.delta_fitness = float(self.fitness[delta_index])
        self.alpha_score = self.alpha_fitness
        self.beta_score = self.beta_fitness
        self.delta_score = self.delta_fitness

        current_best = self.alpha_fitness
        current_best_position = self.alpha_position.copy()
        if current_best < self.best_fitness_so_far:
            self.best_fitness_so_far = current_best
            self.best_position_so_far = current_best_position

        if initial:
            self.history = [current_best]
        else:
            self.history.append(float(self.best_fitness_so_far))

    def step(self) -> dict[str, Any]:
        """Advance one actual GWO iteration and return the current snapshot."""
        if self.iteration >= self.max_iterations:
            return self.snapshot()

        started = perf_counter()

        next_iteration = self.iteration + 1
        self.a = 2.0 - 2.0 * (next_iteration / self.max_iterations)
        a = self.a

        # Independent random vectors for each wolf, dimension and leader.
        shape = (self.population_size, self.dimensions)
        r1_alpha = self.rng.random(shape)
        r2_alpha = self.rng.random(shape)
        r1_beta = self.rng.random(shape)
        r2_beta = self.rng.random(shape)
        r1_delta = self.rng.random(shape)
        r2_delta = self.rng.random(shape)

        A1 = 2.0 * a * r1_alpha - a
        C1 = 2.0 * r2_alpha
        D_alpha = np.abs(C1 * self.alpha_position - self.positions)
        X1 = self.alpha_position - A1 * D_alpha

        A2 = 2.0 * a * r1_beta - a
        C2 = 2.0 * r2_beta
        D_beta = np.abs(C2 * self.beta_position - self.positions)
        X2 = self.beta_position - A2 * D_beta

        A3 = 2.0 * a * r1_delta - a
        C3 = 2.0 * r2_delta
        D_delta = np.abs(C3 * self.delta_position - self.positions)
        X3 = self.delta_position - A3 * D_delta

        self.positions = (X1 + X2 + X3) / 3.0
        self.positions = np.clip(self.positions, self.lower, self.upper)
        self.fitness = evaluate_population(self.function_name, self.positions)
        self.iteration = next_iteration
        self._rank_and_record()
        self.execution_time += perf_counter() - started
        return self.snapshot()

    def run(self) -> dict[str, Any]:
        """Run synchronously until max_iterations; useful for experiments/tests."""
        while self.iteration < self.max_iterations:
            self.step()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return current wolves, hierarchy, hunting phase and convergence."""
        positions = self.positions.tolist()
        roles = list(self.roles)
        wolves = [
            {
                "id": index,
                "x": float(position[0]),
                "y": float(position[1]),
                "position": [float(position[0]), float(position[1])],
                "fitness": float(self.fitness[index]),
                "role": roles[index],
                "label": ROLE_LABELS[roles[index]],
                "color": ROLE_COLORS[roles[index]],
            }
            for index, position in enumerate(positions)
        ]
        omega_wolves = [wolf for wolf in wolves if wolf["role"] == "omega"]

        alpha = {
            "position": self.alpha_position.tolist(),
            "fitness": float(self.alpha_fitness),
            "label": ROLE_LABELS["alpha"],
            "color": ROLE_COLORS["alpha"],
        }
        beta = {
            "position": self.beta_position.tolist(),
            "fitness": float(self.beta_fitness),
            "label": ROLE_LABELS["beta"],
            "color": ROLE_COLORS["beta"],
        }
        delta = {
            "position": self.delta_position.tolist(),
            "fitness": float(self.delta_fitness),
            "label": ROLE_LABELS["delta"],
            "color": ROLE_COLORS["delta"],
        }

        return {
            "algorithm": "GWO",
            "iteration": int(self.iteration),
            "max_iterations": int(self.max_iterations),
            "population_size": int(self.population_size),
            "function": self.function_name,
            "bounds": [float(self.lower), float(self.upper)],
            "positions": positions,
            "fitness": [float(value) for value in self.fitness],
            "current_fitness": [float(value) for value in self.fitness],
            "roles": roles,
            "wolves": wolves,
            "alpha": alpha,
            "beta": beta,
            "delta": delta,
            "omega": {
                "count": len(omega_wolves),
                "wolves": omega_wolves,
                "label": ROLE_LABELS["omega"],
                "color": ROLE_COLORS["omega"],
            },
            "alpha_position": self.alpha_position.tolist(),
            "beta_position": self.beta_position.tolist(),
            "delta_position": self.delta_position.tolist(),
            "alpha_fitness": float(self.alpha_fitness),
            "beta_fitness": float(self.beta_fitness),
            "delta_fitness": float(self.delta_fitness),
            "omega_count": len(omega_wolves),
            "a": float(self.a),
            "phase": self.phase,
            "exploration": bool(self.a > 1.0),
            "exploitation": bool(self.a <= 1.0),
            "best_fitness": float(self.history[-1]) if self.history else float(self.alpha_fitness),
            "best_solution": self.best_position_so_far.tolist(),
            "best_fitness_so_far": float(self.best_fitness_so_far),
            "current_best_fitness": float(self.alpha_fitness),
            "average_fitness": float(np.mean(self.fitness)),
            "history": [float(value) for value in self.history],
            "execution_time": float(self.execution_time),
            "convergence_progress": float(self.iteration / self.max_iterations * 100.0),
            "optimum": KNOWN_OPTIMA[self.function_name],
            "finished": bool(self.iteration >= self.max_iterations),
        }
