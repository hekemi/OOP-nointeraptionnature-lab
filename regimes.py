"""Automatic regime selection and classification for the laboratory plots."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from rosenzweig_macarthur import Parameters, State, simulate, simulate_lotka_volterra


@dataclass(frozen=True)
class Regime:
    name: str
    states: list[State]
    classification: str


def classify(states: list[State]) -> str:
    """Classify a trajectory using the amplitude of its final quarter."""
    tail = states[len(states) * 3 // 4 :]
    prey = [state.prey for state in tail]
    predator = [state.predator for state in tail]
    amplitude = hypot(max(prey) - min(prey), max(predator) - min(predator))
    if amplitude < 0.05:
        return "устойчивое равновесие"
    return "предельный цикл"


def _equilibrium(parameters: Parameters) -> tuple[float, float]:
    denominator = parameters.delta * parameters.maximum_consumption - parameters.gamma
    if denominator <= 0:
        raise ValueError("Parameters do not provide a positive coexistence equilibrium.")
    prey = parameters.gamma * parameters.handling_constant / denominator
    predator = (
        parameters.alpha
        * (1 - prey / parameters.carrying_capacity)
        * (parameters.handling_constant + prey)
        / parameters.maximum_consumption
    )
    if prey >= parameters.carrying_capacity or predator <= 0:
        raise ValueError("Parameters do not provide a positive coexistence equilibrium.")
    return prey, predator


def find_regimes(duration: float = 100.0, step: float = 0.05) -> dict[str, Regime]:
    """Create representative stable, balanced, and limit-cycle regimes."""
    stable_parameters = Parameters(carrying_capacity=6.0)
    stable_prey, stable_predator = _equilibrium(stable_parameters)
    stable = simulate(
        stable_parameters, stable_prey * 1.03, stable_predator * 0.97, duration, step
    )

    balanced = classical_lotka_volterra(duration, step)

    cycle_parameters = Parameters(carrying_capacity=10.0)
    cycle = simulate(cycle_parameters, 4.0, 1.5, duration, step)
    return {
        "stable": Regime("Устойчивое равновесие", stable, classify(stable)),
        "balanced": Regime("Сбалансированный режим", balanced, "сбалансированные циклы"),
        "cycle": Regime("Предельный цикл", cycle, classify(cycle)),
    }


def classical_lotka_volterra(duration: float = 100.0, step: float = 0.05) -> list[State]:
    """Return a neutral closed-orbit trajectory of the classical model."""
    return simulate_lotka_volterra(4.0, 1.5, duration, step)
