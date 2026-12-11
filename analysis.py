"""Automatic, result-driven performance analysis for PSO and GWO."""

from __future__ import annotations

from typing import Any

import numpy as np

CLOSE_RELATIVE_TOLERANCE = 0.01
CLOSE_ABSOLUTE_TOLERANCE = 1e-6
CONVERGENCE_TARGET = 0.99  # reach 99% of total improvement
ALGORITHM_NAMES = ("PSO", "GWO")


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def convergence_speed(history: list[float] | np.ndarray) -> int:
    """Return iteration at which 99% of total improvement is reached.

    Lower values mean faster convergence.  The target is
    ``initial + 0.01 * (final - initial)``.  If no improvement occurs, the
    return value is the last iteration; if already at the target at iteration
    zero, it is zero.  ``final`` is the best (minimum) value in the history.
    """
    if not history:
        return 0
    values = [_finite_float(value, float("inf")) for value in history]
    if len(values) == 1:
        return 0

    initial = values[0]
    final = min(values)
    last_iteration = len(values) - 1
    if not np.isfinite(initial) or not np.isfinite(final):
        return last_iteration

    improvement = initial - final
    if improvement <= max(CLOSE_ABSOLUTE_TOLERANCE, abs(initial) * 1e-12):
        return 0 if final <= CLOSE_ABSOLUTE_TOLERANCE else last_iteration
    target = initial - CONVERGENCE_TARGET * improvement

    for iteration, value in enumerate(values):
        if value <= target + CLOSE_ABSOLUTE_TOLERANCE:
            return iteration
    return last_iteration


def consistency_score(history: list[float] | np.ndarray) -> float:
    """Return [0,1] stability of the last 20% of convergence; higher is better.

    The score is ``max(0, 1 - std(tail) / (mean(tail) + eps))``.  A stable
    converged tail has score 1.  A still-changing tail has a lower score.
    Because a single run is analyzed, run-to-run consistency is reported
    separately by RUN 10 EXPERIMENTS as standard deviation.
    """
    if not history:
        return 0.0
    values = np.asarray([_finite_float(value) for value in history], dtype=float)
    if len(values) < 4:
        return 1.0 if float(np.std(values)) < CLOSE_ABSOLUTE_TOLERANCE else 0.5
    tail_start = max(1, int(len(values) * 0.8))
    tail = values[tail_start:]
    if tail.size == 0:
        tail = values[-1:]
    mean = float(np.mean(tail))
    std = float(np.std(tail))
    if abs(mean) < CLOSE_ABSOLUTE_TOLERANCE:
        score = 1.0 if std < CLOSE_ABSOLUTE_TOLERANCE else 0.0
    else:
        score = 1.0 - std / (abs(mean) + CLOSE_ABSOLUTE_TOLERANCE)
    return float(max(0.0, min(1.0, score)))


def algorithm_metrics(name: str, algorithm: Any) -> dict[str, float | int | str]:
    snapshot = algorithm.snapshot()
    history = [_finite_float(value) for value in algorithm.history]
    initial_fitness = history[0] if history else _finite_float(snapshot.get("best_fitness"))
    best_fitness = min(history) if history else _finite_float(snapshot.get("best_fitness"))
    final_best_fitness = history[-1] if history else best_fitness
    execution_time = _finite_float(snapshot.get("execution_time"))
    average_fitness = _finite_float(snapshot.get("average_fitness"))
    iteration = int(snapshot.get("iteration", 0))
    return {
        "algorithm": name,
        "best_fitness": float(best_fitness),
        "final_best_fitness": float(final_best_fitness),
        "initial_fitness": float(initial_fitness),
        "average_fitness": float(average_fitness),
        "execution_time": float(execution_time),
        "convergence_speed": int(convergence_speed(history)),
        "consistency": float(consistency_score(history)),
        "improvement": float(initial_fitness - best_fitness),
        "iterations": iteration,
    }


def values_close(a: float, b: float) -> bool:
    difference = abs(a - b)
    scale = max(abs(a), abs(b), 1e-12)
    return difference <= max(CLOSE_ABSOLUTE_TOLERANCE, CLOSE_RELATIVE_TOLERANCE * scale)


def pick_lower(metric: str, pso: dict[str, Any], gwo: dict[str, Any]) -> str:
    pso_value = _finite_float(pso[metric])
    gwo_value = _finite_float(gwo[metric])
    if values_close(pso_value, gwo_value):
        return "Comparable"
    return "PSO" if pso_value < gwo_value else "GWO"


def pick_higher(metric: str, pso: dict[str, Any], gwo: dict[str, Any]) -> str:
    pso_value = _finite_float(pso[metric])
    gwo_value = _finite_float(gwo[metric])
    if values_close(pso_value, gwo_value):
        return "Comparable"
    return "PSO" if pso_value > gwo_value else "GWO"


def _format(value: float) -> str:
    value = _finite_float(value)
    if abs(value) < 1e-4 and value != 0:
        return f"{value:.3e}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _other(name: str) -> str:
    return "GWO" if name == "PSO" else "PSO"


def comparison_analysis(pso_metrics: dict[str, Any], gwo_metrics: dict[str, Any]) -> dict[str, Any]:
    metric_winners = {
        "best_fitness": pick_lower("best_fitness", pso_metrics, gwo_metrics),
        "average_fitness": pick_lower("average_fitness", pso_metrics, gwo_metrics),
        "execution_time": pick_lower("execution_time", pso_metrics, gwo_metrics),
        "convergence_speed": pick_lower("convergence_speed", pso_metrics, gwo_metrics),
        "consistency": pick_higher("consistency", pso_metrics, gwo_metrics),
    }

    best_winner = metric_winners["best_fitness"]
    speed_winner = metric_winners["convergence_speed"]
    execution_winner = metric_winners["execution_time"]

    if best_winner != "Comparable":
        overall_winner = best_winner
    elif speed_winner != "Comparable":
        overall_winner = speed_winner
    elif execution_winner != "Comparable":
        overall_winner = execution_winner
    else:
        overall_winner = "Comparable"

    pso_best = _finite_float(pso_metrics["best_fitness"])
    gwo_best = _finite_float(gwo_metrics["best_fitness"])
    pso_speed = int(pso_metrics["convergence_speed"])
    gwo_speed = int(gwo_metrics["convergence_speed"])

    if best_winner == "Comparable":
        if speed_winner in ALGORITHM_NAMES:
            other = _other(speed_winner)
            summary = (
                f"{speed_winner} converged faster than {other}, while final best "
                "fitness was comparable in this experiment."
            )
        elif execution_winner in ALGORITHM_NAMES:
            other = _other(execution_winner)
            summary = (
                f"Final best fitness was comparable, but {execution_winner} used "
                f"less execution time than {other}."
            )
        else:
            summary = (
                "PSO and GWO showed comparable performance; neither had a clear "
                "advantage in final fitness, convergence speed or execution time."
            )
    elif best_winner == "PSO":
        if speed_winner == "GWO":
            summary = (
                "GWO converged faster than PSO, but PSO achieved a better final "
                f"fitness value ({_format(pso_best)} versus {_format(gwo_best)})."
            )
        else:
            summary = (
                "PSO achieved a lower fitness value than GWO, indicating that it "
                "found a better solution in this experiment. "
                f"Best fitness: PSO {_format(pso_best)}, GWO {_format(gwo_best)}."
            )
    else:
        if speed_winner == "PSO":
            summary = (
                "PSO converged faster than GWO, but GWO achieved a better final "
                f"fitness value ({_format(gwo_best)} versus {_format(pso_best)})."
            )
        else:
            summary = (
                "GWO achieved a lower fitness value than PSO, indicating that it "
                "found a better solution in this experiment. "
                f"Best fitness: GWO {_format(gwo_best)}, PSO {_format(pso_best)}."
            )

    if speed_winner in ALGORITHM_NAMES and speed_winner != best_winner:
        speed_detail = (
            f" Convergence speed favoured {speed_winner}; it reached 99% of its "
            "improvement at the reported iteration."
        )
    else:
        speed_detail = ""

    return {
        "algorithms": {"PSO": pso_metrics, "GWO": gwo_metrics},
        "metric_winners": metric_winners,
        "overall_winner": overall_winner,
        "winner": overall_winner,
        "summary": summary + speed_detail,
        "close_threshold": CLOSE_RELATIVE_TOLERANCE,
        "convergence_speed_definition": (
            "Iteration at which 99% of total improvement is reached; lower is faster."
        ),
        "consistency_definition": (
            "Stability of the last 20% of convergence; higher is better. "
            "Run-to-run consistency is shown by RUN 10 EXPERIMENTS."
        ),
        "convergence_details": {
            "PSO": pso_speed,
            "GWO": gwo_speed,
        },
    }


def build_analysis(active: dict[str, Any]) -> dict[str, Any]:
    """Build automatic analysis from actual per-algorithm histories/results."""
    if "PSO" in active and "GWO" in active:
        return comparison_analysis(active["PSO"], active["GWO"])

    name, metrics = next(iter(active.items()))
    summary = (
        f"{name} finished with best fitness {_format(_finite_float(metrics['best_fitness']))}. "
        f"Convergence speed was {metrics['convergence_speed']} iterations; lower is faster. "
        f"Consistency score was {_format(_finite_float(metrics['consistency']))}; higher is better."
    )
    return {
        "algorithms": {name: metrics},
        "metric_winners": {},
        "overall_winner": name,
        "winner": name,
        "summary": summary,
        "convergence_speed_definition": (
            "Iteration at which 99% of total improvement is reached; lower is faster."
        ),
        "consistency_definition": "Stability of the last 20% of convergence; higher is better.",
    }


def summarize_experiments(values: list[float], execution_times: list[float]) -> dict[str, float | int]:
    """Statistics for one algorithm across independent experiments."""
    result = np.asarray(values, dtype=float)
    times = np.asarray(execution_times, dtype=float)
    if result.size == 0:
        raise ValueError("At least one experiment is required.")
    return {
        "average_best_fitness": float(np.mean(result)),
        "best_fitness": float(np.min(result)),
        "worst_fitness": float(np.max(result)),
        "standard_deviation": float(np.std(result, ddof=1)) if result.size > 1 else 0.0,
        "average_execution_time": float(np.mean(times)) if times.size else 0.0,
        "runs": int(result.size),
    }
