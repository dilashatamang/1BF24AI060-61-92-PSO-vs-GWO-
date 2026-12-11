"""Flask application: PSO vs GWO – Interactive Algorithm Comparison."""

from __future__ import annotations

import math
import threading
import uuid
from time import perf_counter
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request

from algorithms.analysis import algorithm_metrics, build_analysis, summarize_experiments
from algorithms.functions import (
    BOUNDS,
    FUNCTION_LABELS,
    FUNCTIONS,
    KNOWN_OPTIMA,
    validate_function_name,
)
from algorithms.gwo import GWO
from algorithms.pso import PSO

MODES = {"pso", "gwo", "compare"}
MAX_POPULATION_SIZE = 200
MAX_ITERATIONS_LIMIT = 2000
NUMBER_OF_EXPERIMENTS = 10

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Session registry.  At most one interactive simulation session may be active;
# create calls return HTTP 409 instead of accidentally creating duplicates.
SESSIONS: dict[str, "SimulationSession"] = {}
ACTIVE_SESSION_ID: str | None = None
SESSION_LOCK = threading.RLock()


def error_response(message: str, status: int = 400) -> tuple[Any, int]:
    return jsonify({"error": message, "ok": False}), status


def require_json() -> dict[str, Any]:
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    return payload


def parse_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    if value is None:
        raise ValueError(f"{name} is required.")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name} must be an integer.")
    integer = int(numeric)
    if integer < minimum or integer > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return integer


def parse_bounds(value: Any, function_name: str) -> tuple[float, float]:
    if value is None:
        return BOUNDS[function_name]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("bounds must be [lower, upper].")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("bounds must contain numbers.")
    try:
        lower = float(value[0])
        upper = float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("bounds must contain numbers.") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("bounds must be finite and lower must be less than upper.")
    return lower, upper


def parse_seed(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return parse_int(value, "seed", 0, 2**32 - 1)


def session_params(payload: dict[str, Any]) -> dict[str, Any]:
    function_name = validate_function_name(payload.get("function", payload.get("function_name", "sphere")))
    population_size = parse_int(
        payload.get("population_size", payload.get("population", 30)),
        "population_size",
        4,
        MAX_POPULATION_SIZE,
    )
    max_iterations = parse_int(
        payload.get("max_iterations", payload.get("iterations", 100)),
        "max_iterations",
        1,
        MAX_ITERATIONS_LIMIT,
    )
    bounds = parse_bounds(payload.get("bounds"), function_name)
    seed = parse_seed(payload.get("seed"))
    return {
        "function_name": function_name,
        "population_size": population_size,
        "max_iterations": max_iterations,
        "bounds": bounds,
        "seed": seed,
    }


class SimulationSession:
    """Synchronized PSO/GWO session sharing function, N, T, bounds and seed."""

    def __init__(
        self,
        mode: str,
        function_name: str,
        population_size: int,
        max_iterations: int,
        bounds: tuple[float, float],
        seed: int | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError("mode must be 'pso', 'gwo' or 'compare'.")
        self.id = uuid.uuid4().hex
        self.mode = mode
        self.function_name = function_name
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.bounds = bounds
        self.seed = seed
        self.iteration = 0
        self.paused = False
        self.status = "running"
        self.created_at = perf_counter()

        rng = np.random.default_rng(seed)
        lower, upper = bounds
        initial_positions = rng.uniform(
            lower, upper, size=(population_size, 2)
        )

        # In compare mode both receive the same initial population, seed,
        # function, population size, iteration limit and boundaries.  Hidden
        # experimental conditions are not changed between PSO and GWO.
        self.pso: PSO | None = None
        self.gwo: GWO | None = None
        if mode in {"pso", "compare"}:
            self.pso = PSO(
                population_size=population_size,
                max_iterations=max_iterations,
                function_name=function_name,
                bounds=bounds,
                seed=seed,
                initial_positions=initial_positions.copy(),
            )
        if mode in {"gwo", "compare"}:
            self.gwo = GWO(
                population_size=population_size,
                max_iterations=max_iterations,
                function_name=function_name,
                bounds=bounds,
                seed=seed,
                initial_positions=initial_positions.copy(),
            )

    @property
    def finished(self) -> bool:
        active = self.active_algorithms()
        return bool(active) and all(
            algorithm.iteration >= self.max_iterations for algorithm in active
        )

    def active_algorithms(self) -> list[PSO | GWO]:
        return [algorithm for algorithm in (self.pso, self.gwo) if algorithm is not None]

    def step(self, number_of_steps: int = 1) -> dict[str, Any]:
        if self.paused or self.finished:
            self.status = "finished" if self.finished else "paused"
            return self.snapshot()

        for _ in range(number_of_steps):
            if self.finished:
                break
            for algorithm in self.active_algorithms():
                if algorithm.iteration < self.max_iterations:
                    algorithm.step()
            self.iteration += 1

        if self.finished:
            self.status = "finished"
        else:
            self.status = "running"
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        if not self.finished:
            self.paused = True
            self.status = "paused"
        return self.snapshot()

    def resume(self) -> dict[str, Any]:
        if not self.finished:
            self.paused = False
            self.status = "running"
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        pso_state = self.pso.snapshot() if self.pso is not None else None
        gwo_state = self.gwo.snapshot() if self.gwo is not None else None
        iterations = [algorithm.iteration for algorithm in self.active_algorithms()]
        self.iteration = max(iterations, default=self.iteration)

        if self.finished:
            status = "finished"
        elif self.paused:
            status = "paused"
        else:
            status = "running"

        analysis = None
        if self.finished:
            metric_inputs: dict[str, Any] = {}
            if self.pso is not None:
                metric_inputs["PSO"] = algorithm_metrics("PSO", self.pso)
            if self.gwo is not None:
                metric_inputs["GWO"] = algorithm_metrics("GWO", self.gwo)
            analysis = build_analysis(metric_inputs)

        lower, upper = self.bounds
        return {
            "ok": True,
            "session_id": self.id,
            "mode": self.mode,
            "function": self.function_name,
            "function_label": FUNCTION_LABELS[self.function_name],
            "population_size": self.population_size,
            "max_iterations": self.max_iterations,
            "bounds": [lower, upper],
            "known_optimum": KNOWN_OPTIMA[self.function_name],
            "iteration": max(iterations, default=self.iteration),
            "paused": self.paused,
            "status": status,
            "finished": self.finished,
            "synchronized": self.mode != "compare"
            or pso_state is None
            or gwo_state is None
            or pso_state["iteration"] == gwo_state["iteration"],
            "pso": pso_state,
            "gwo": gwo_state,
            "analysis": analysis,
        }


def get_session(session_id: str) -> SimulationSession | None:
    with SESSION_LOCK:
        return SESSIONS.get(session_id)


def run_experiments(
    function_name: str,
    population_size: int,
    max_iterations: int,
    bounds: tuple[float, float],
    seed: int | None = None,
    n_experiments: int = NUMBER_OF_EXPERIMENTS,
) -> dict[str, Any]:
    """Run both algorithms n_experiments times under paired independent seeds."""
    if n_experiments != NUMBER_OF_EXPERIMENTS:
        raise ValueError("Exactly 10 experiments are required for this analysis.")
    function_name = validate_function_name(function_name)

    # Independent, reproducible random seeds for each experiment.  PSO and GWO
    # in experiment i share the same seed and initial population, while seeds
    # differ across i.  If no base seed is supplied, fresh entropy is used.
    seed_source = np.random.default_rng(seed)
    run_seeds: list[int] = []
    seen_seeds: set[int] = set()
    while len(run_seeds) < n_experiments:
        candidate = int(seed_source.integers(0, 2**32 - 1))
        if candidate in seen_seeds:
            continue
        seen_seeds.add(candidate)
        run_seeds.append(candidate)

    pso_fitness: list[float] = []
    gwo_fitness: list[float] = []
    pso_times: list[float] = []
    gwo_times: list[float] = []
    lower, upper = bounds

    for run_seed in run_seeds:
        initial_positions = np.random.default_rng(run_seed).uniform(
            lower, upper, size=(population_size, 2)
        )

        pso = PSO(
            population_size=population_size,
            max_iterations=max_iterations,
            function_name=function_name,
            bounds=bounds,
            seed=run_seed,
            initial_positions=initial_positions.copy(),
        )
        started = perf_counter()
        pso.run()
        pso_elapsed = perf_counter() - started
        pso_fitness.append(float(min(pso.history)))
        pso_times.append(float(pso_elapsed))

        gwo = GWO(
            population_size=population_size,
            max_iterations=max_iterations,
            function_name=function_name,
            bounds=bounds,
            seed=run_seed,
            initial_positions=initial_positions.copy(),
        )
        started = perf_counter()
        gwo.run()
        gwo_elapsed = perf_counter() - started
        gwo_fitness.append(float(min(gwo.history)))
        gwo_times.append(float(gwo_elapsed))

    pso_results = summarize_experiments(pso_fitness, pso_times)
    gwo_results = summarize_experiments(gwo_fitness, gwo_times)
    return {
        "ok": True,
        "experiments": n_experiments,
        "function": function_name,
        "population_size": population_size,
        "max_iterations": max_iterations,
        "bounds": [lower, upper],
        "identical_conditions": True,
        "independent_seeds": run_seeds,
        "results": {"PSO": pso_results, "GWO": gwo_results},
        "PSO": pso_results,
        "GWO": gwo_results,
    }


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/health")
def health() -> Any:
    return jsonify({"ok": True, "status": "healthy"})


@app.route("/api/functions")
def functions() -> Any:
    return jsonify(
        {
            "functions": [
                {
                    "id": name,
                    "name": FUNCTION_LABELS[name],
                    "bounds": list(BOUNDS[name]),
                    "known_optimum": KNOWN_OPTIMA[name],
                }
                for name in FUNCTIONS
            ],
            "bounds": {name: list(value) for name, value in BOUNDS.items()},
            "known_optima": KNOWN_OPTIMA,
        }
    )


@app.route("/api/session", methods=["POST"])
def create_session() -> Any:
    global ACTIVE_SESSION_ID

    try:
        payload = require_json()
        params = session_params(payload)
        mode = payload.get("mode", payload.get("simulation", "compare"))
        if not isinstance(mode, str) or mode.lower() not in MODES:
            raise ValueError("mode must be 'pso', 'gwo' or 'compare'.")
        mode = mode.lower()

        with SESSION_LOCK:
            if ACTIVE_SESSION_ID and ACTIVE_SESSION_ID in SESSIONS:
                active = SESSIONS[ACTIVE_SESSION_ID]
                if active.finished:
                    SESSIONS.pop(ACTIVE_SESSION_ID, None)
                    ACTIVE_SESSION_ID = None
                else:
                    return error_response(
                        "A simulation session is already active. Reset it before starting another.",
                        409,
                    )

            session = SimulationSession(mode=mode, **params)
            SESSIONS[session.id] = session
            ACTIVE_SESSION_ID = session.id
            return jsonify(session.snapshot()), 201
    except ValueError as exc:
        return error_response(str(exc), 400)
    except Exception as exc:  # Keep API failures readable; never hide errors silently.
        app.logger.exception("Failed to create simulation session")
        return error_response(f"Could not create simulation session: {exc}", 500)


@app.route("/api/session/<session_id>", methods=["GET"])
def session_state(session_id: str) -> Any:
    session = get_session(session_id)
    if session is None:
        return error_response("Simulation session not found.", 404)
    try:
        return jsonify(session.snapshot())
    except Exception as exc:
        app.logger.exception("Failed to read simulation state")
        return error_response(f"Could not read simulation state: {exc}", 500)


@app.route("/api/session/<session_id>/step", methods=["POST"])
def session_step(session_id: str) -> Any:
    session = get_session(session_id)
    if session is None:
        return error_response("Simulation session not found.", 404)
    try:
        payload = require_json()
        steps = parse_int(payload.get("steps", payload.get("step", 1)), "steps", 1, 50)
        with SESSION_LOCK:
            return jsonify(session.step(steps))
    except ValueError as exc:
        return error_response(str(exc), 400)
    except Exception as exc:
        app.logger.exception("Simulation step failed")
        return error_response(f"Simulation step failed: {exc}", 500)


@app.route("/api/session/<session_id>/pause", methods=["POST"])
def session_pause(session_id: str) -> Any:
    session = get_session(session_id)
    if session is None:
        return error_response("Simulation session not found.", 404)
    try:
        with SESSION_LOCK:
            return jsonify(session.pause())
    except Exception as exc:
        app.logger.exception("Pause failed")
        return error_response(f"Pause failed: {exc}", 500)


@app.route("/api/session/<session_id>/resume", methods=["POST"])
def session_resume(session_id: str) -> Any:
    session = get_session(session_id)
    if session is None:
        return error_response("Simulation session not found.", 404)
    try:
        with SESSION_LOCK:
            return jsonify(session.resume())
    except Exception as exc:
        app.logger.exception("Resume failed")
        return error_response(f"Resume failed: {exc}", 500)


@app.route("/api/session/<session_id>/reset", methods=["POST", "DELETE"])
@app.route("/api/session/<session_id>", methods=["DELETE"])
def session_reset(session_id: str) -> Any:
    global ACTIVE_SESSION_ID
    with SESSION_LOCK:
        removed = SESSIONS.pop(session_id, None)
        if ACTIVE_SESSION_ID == session_id:
            ACTIVE_SESSION_ID = None
    if removed is None:
        # Reset is intentionally idempotent for a clean dashboard.
        return jsonify({"ok": True, "reset": True})
    return jsonify({"ok": True, "reset": True, "session_id": session_id})


@app.route("/api/experiments", methods=["POST"])
@app.route("/api/experiments/run", methods=["POST"])
def experiments() -> Any:
    try:
        payload = require_json()
        params = session_params(payload)
        params.pop("seed", None)
        seed = parse_seed(payload.get("seed"))
        with SESSION_LOCK:
            if ACTIVE_SESSION_ID and ACTIVE_SESSION_ID in SESSIONS:
                active = SESSIONS[ACTIVE_SESSION_ID]
                if not active.finished:
                    return error_response(
                        "Reset the active simulation before running 10 experiments.", 409
                    )

        result = run_experiments(**params, seed=seed, n_experiments=NUMBER_OF_EXPERIMENTS)
        return jsonify(result)
    except ValueError as exc:
        return error_response(str(exc), 400)
    except Exception as exc:
        app.logger.exception("Multiple experiments failed")
        return error_response(f"Could not complete 10 experiments: {exc}", 500)


@app.errorhandler(404)
def not_found(exc: Exception) -> Any:
    if request.path.startswith("/api/"):
        return error_response("API endpoint or resource not found.", 404)
    return error_response("Page not found.", 404)


@app.errorhandler(405)
def method_not_allowed(exc: Exception) -> Any:
    if request.path.startswith("/api/"):
        return error_response("Method not allowed.", 405)
    return error_response("Method not allowed.", 405)


@app.errorhandler(500)
def internal_error(exc: Exception) -> Any:
    app.logger.exception("Unhandled server error", exc_info=exc)
    return error_response("Internal server error. Check the Flask console.", 500)


if __name__ == "__main__":
    # Localhost-only development server; no debugger or external exposure.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
