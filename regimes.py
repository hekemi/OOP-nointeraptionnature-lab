from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from rosenzweig_macarthur import Parameters, State, simulate, simulate_lotka_volterra


@dataclass(frozen=True)
class Regime:
    # Человекочитаемое название режима, его временной ряд и итоговая классификация.
    name: str
    states: list[State]
    classification: str


def classify(states: list[State]) -> str:
    # Начальный переходный процесс не учитывается: анализируется последняя четверть ряда.
    tail = states[len(states) * 3 // 4 :]
    prey = [state.prey for state in tail]
    predator = [state.predator for state in tail]
    # Общая амплитуда объединяет размах численности обоих видов в одну величину.
    amplitude = hypot(max(prey) - min(prey), max(predator) - min(predator))
    # Малый размах означает, что траектория практически сошлась к равновесию.
    if amplitude < 0.05:
        return "устойчивое равновесие"
    # Любые заметные колебания в хвосте считаются предельным циклом.
    return "предельный цикл"


def _equilibrium(parameters: Parameters) -> tuple[float, float]:
    # Из условия нулевого роста хищников находится равновесная численность жертв:
    # gamma = delta * m * prey / (handling_constant + prey).
    denominator = parameters.delta * parameters.maximum_consumption - parameters.gamma
    if denominator <= 0:
        raise ValueError("Parameters do not provide a positive coexistence equilibrium.")
    prey = parameters.gamma * parameters.handling_constant / denominator
    # Подставляем найденную численность жертв в уравнение нулевого роста жертв.
    predator = (
        parameters.alpha
        * (1 - prey / parameters.carrying_capacity)
        * (parameters.handling_constant + prey)
        / parameters.maximum_consumption
    )
    # Совместное сосуществование возможно только при положительных популяциях
    # и численности жертв ниже ёмкости среды.
    if prey >= parameters.carrying_capacity or predator <= 0:
        raise ValueError("Parameters do not provide a positive coexistence equilibrium.")
    return prey, predator


def find_regimes(duration: float = 100.0, step: float = 0.05) -> dict[str, Regime]:
    # Строим три примера для сравнения: устойчивое равновесие, классические
    # нейтральные циклы и устойчивый цикл модифицированной модели.
    stable_parameters = Parameters(carrying_capacity=6.0)
    stable_prey, stable_predator = _equilibrium(stable_parameters)
    # Небольшое отклонение от равновесия показывает возвращение к нему.
    stable = simulate(
        stable_parameters, stable_prey * 1.03, stable_predator * 0.97, duration, step
    )

    # В классической модели нет ограниченной ёмкости среды; орбиты вокруг
    # равновесия нейтральны и не стремятся к одной амплитуде.
    balanced = classical_lotka_volterra(duration, step)

    # При этих параметрах насыщение потребления приводит к устойчивым колебаниям.
    cycle_parameters = Parameters(carrying_capacity=10.0)
    cycle = simulate(cycle_parameters, 4.0, 1.5, duration, step)
    return {
        "stable": Regime("Устойчивое равновесие", stable, classify(stable)),
        "balanced": Regime("Сбалансированный режим", balanced, "сбалансированные циклы"),
        "cycle": Regime("Предельный цикл", cycle, classify(cycle)),
    }


def classical_lotka_volterra(duration: float = 100.0, step: float = 0.05) -> list[State]:
    # Начальные значения выбраны так, чтобы получить наглядную замкнутую орбиту.
    return simulate_lotka_volterra(4.0, 1.5, duration, step)
