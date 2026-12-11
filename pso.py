"""Particle Swarm Optimization (PSO) for two-dimensional benchmarks."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from .functions import DIMENSIONS, KNOWN_OPTIMA, evaluate_population, validate_function_name


class PSO:
    """Standard inertia-weight Particle Swarm Optimization.

    Velocity update for particle *i*::

        v_i(t+1) = w * v_i(t)
                   + c1 * r1 * (pBest_i - x_i)
                   + c2 * r2 * (gBest - x_i)

    Position update::

        x_i(t+1) = x_i(t) + v_i(t+1)

    ``r1`` and ``r2`` are independent random vectors in [0, 1].  pBest stores
    each particle's best position found so far and gBest stores the best pBest
    in the swarm.  Positions are clipped to the search boundary and velocities
    are limited to ``vmax``.  Every random value comes from a local seeded
    NumPy generator; no movement is synthesized in JavaScript.
    """

    def __init__(
        self,
        population_size: int = 30,
        max_iterations: int = 100,
        function_name: str = "sphere",
        bounds: tuple[float, float] = (-5.0, 5.0),
        seed: int | None = None,
        initial_positions: np.ndarray | list[list[float]] | None = None,
        inertia_weight: float = 0.7298,
        cognitive_coefficient: float = 1.49618,
        social_coefficient: float = 1.49618,
    ) -> None:
        if isinstance(population_size, bool) or int(population_size) != population_size:
            raise ValueError("population_size must be an integer.")
        if int(population_size) < 4:
            raise ValueError("population_size must be at least 4.")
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

        self.inertia_weight = float(inertia_weight)
        self.cognitive_coefficient = float(cognitive_coefficient)
        self.social_coefficient = float(social_coefficient)
        if min(self.inertia_weight, self.cognitive_coefficient, self.social_coefficient) < 0:
            raise ValueError("PSO coefficients must be non-negative.")

        self.rng = np.random.default_rng(seed)
        span = self.upper - self.lower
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

        self.velocities = self.rng.uniform(
            -span / 10.0,
            span / 10.0,
            size=(self.population_size, self.dimensions),
        )
        self.vmax = span * 0.1
        self.vmax_vector = np.full(self.dimensions, self.vmax)

        self.current_fitness = evaluate_population(self.function_name, self.positions)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = self.current_fitness.copy()

        best_index = int(np.argmin(self.personal_best_fitness))
        self.global_best_position = self.personal_best_positions[best_index].copy()
        self.global_best_fitness = float(self.personal_best_fitness[best_index])

        # Convenient aliases matching the PSO pBest/gBest terminology.
        self.pbest = self.personal_best_positions
        self.pbest_fitness = self.personal_best_fitness
        self.gbest = self.global_best_position
        self.gbest_fitness = self.global_best_fitness

        self.iteration = 0
        self.history: list[float] = [self.global_best_fitness]
        self.execution_time = 0.0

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

    def _sync_aliases(self) -> None:
        self.pbest = self.personal_best_positions
        self.pbest_fitness = self.personal_best_fitness
        self.gbest = self.global_best_position
        self.gbest_fitness = self.global_best_fitness

    @property
    def best_fitness(self) -> float:
        return self.global_best_fitness

    @property
    def best_solution(self) -> list[float]:
        return self.global_best_position.tolist()

    @property
    def average_fitness(self) -> float:
        return float(np.mean(self.current_fitness))

    def step(self) -> dict[str, Any]:
        """Advance one actual PSO iteration and return the current snapshot."""
        if self.iteration >= self.max_iterations:
            return self.snapshot()

        started = perf_counter()

        random_cognitive = self.rng.random((self.population_size, self.dimensions))
        random_social = self.rng.random((self.population_size, self.dimensions))

        cognitive_pull = random_cognitive * (self.personal_best_positions - self.positions)
        social_pull = random_social * (self.global_best_position - self.positions)

        self.velocities = (
            self.inertia_weight * self.velocities
            + self.cognitive_coefficient * cognitive_pull
            + self.social_coefficient * social_pull
        )
        self.velocities = np.clip(self.velocities, -self.vmax, self.vmax)

        self.positions = self.positions + self.velocities
        self.positions = np.clip(self.positions, self.lower, self.upper)

        self.current_fitness = evaluate_population(self.function_name, self.positions)

        improved = self.current_fitness < self.personal_best_fitness
        if np.any(improved):
            self.personal_best_positions[improved] = self.positions[improved]
            self.personal_best_fitness[improved] = self.current_fitness[improved]

        best_personal_index = int(np.argmin(self.personal_best_fitness))
        best_personal_fitness = float(self.personal_best_fitness[best_personal_index])
        if best_personal_fitness < self.global_best_fitness:
            self.global_best_fitness = best_personal_fitness
            self.global_best_position = self.personal_best_positions[best_personal_index].copy()

        self.iteration += 1
        self.history.append(float(self.global_best_fitness))
        self.execution_time += perf_counter() - started
        self._sync_aliases()
        return self.snapshot()

    def run(self) -> dict[str, Any]:
        """Run synchronously until max_iterations; useful for experiments/tests."""
        while self.iteration < self.max_iterations:
            self.step()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return only JSON-serializable, mathematically current simulation data."""
        self._sync_aliases()
        positions = self.positions.tolist()
        personal_best = self.personal_best_positions.tolist()
        personal_best_fitness = self.personal_best_fitness.tolist()
        velocities = self.velocities.tolist()
        current_fitness = self.current_fitness.tolist()
        gbest = self.global_best_position.tolist()

        particles = [
            {
                "id": index,
                "x": float(position[0]),
                "y": float(position[1]),
                "position": [float(position[0]), float(position[1])],
                "velocity": [float(velocity[0]), float(velocity[1])],
                "fitness": float(current_fitness[index]),
                "pbest": [float(personal_best[index][0]), float(personal_best[index][1])],
                "pbest_fitness": float(personal_best_fitness[index]),
            }
            for index, (position, velocity) in enumerate(zip(positions, velocities))
        ]

        return {
            "algorithm": "PSO",
            "iteration": int(self.iteration),
            "max_iterations": int(self.max_iterations),
            "population_size": int(self.population_size),
            "function": self.function_name,
            "bounds": [float(self.lower), float(self.upper)],
            "positions": positions,
            "velocities": velocities,
            "current_fitness": current_fitness,
            "pbest": personal_best,
            "pbest_fitness": personal_best_fitness,
            "personal_best_positions": personal_best,
            "personal_best_fitness": personal_best_fitness,
            "gbest": gbest,
            "gbest_fitness": float(self.global_best_fitness),
            "global_best_position": gbest,
            "global_best_fitness": float(self.global_best_fitness),
            "best_fitness": float(self.global_best_fitness),
            "best_solution": gbest,
            "average_fitness": float(np.mean(self.current_fitness)),
            "history": [float(value) for value in self.history],
            "execution_time": float(self.execution_time),
            "convergence_progress": float(self.iteration / self.max_iterations * 100.0),
            "particles": particles,
            "optimum": KNOWN_OPTIMA[self.function_name],
            "finished": bool(self.iteration >= self.max_iterations),
        }
