import math
import unittest

from regimes import find_regimes
from rosenzweig_macarthur import (
    LotkaVolterraModel,
    Parameters,
    RosenzweigMacArthurModel,
    simulate,
)


class RosenzweigMacArthurTests(unittest.TestCase):
    # Проверяем, что обе скорости совпадают с формулами модели для заданного состояния.
    def test_derivatives_match_the_two_differential_equations(self):
        parameters = Parameters(
            alpha=2,
            gamma=0.5,
            delta=0.25,
            carrying_capacity=10,
            maximum_consumption=3,
            handling_constant=2,
        )
        prey, predator = 4, 1.5
        expected_consumption = 3 * prey * predator / (2 + prey)
        expected_prey = 2 * prey * (1 - prey / 10) - expected_consumption
        expected_predator = 0.25 * expected_consumption - 0.5 * predator

        actual = RosenzweigMacArthurModel(parameters).derivatives(prey, predator)

        self.assertAlmostEqual(actual[0], expected_prey)
        self.assertAlmostEqual(actual[1], expected_predator)

    def test_zero_populations_remain_zero(self):
        # При нулевых популяциях обе модели не создают популяцию из ничего.
        states = list(simulate(Parameters(), 0, 0, duration=2, step=0.1))
        self.assertTrue(all(state.prey == 0 and state.predator == 0 for state in states))

    def test_solver_reaches_requested_duration(self):
        # Длительность в 1.0 при шаге 0.3 требует короткого последнего шага.
        states = list(simulate(Parameters(), 4, 1.5, duration=1, step=0.3))
        self.assertEqual(len(states), 5)
        self.assertTrue(math.isclose(states[-1].time, 1))

    def test_invalid_initial_population_is_rejected(self):
        # Отрицательная начальная численность не имеет физического смысла.
        with self.assertRaises(ValueError):
            simulate(Parameters(), -1, 1, duration=1, step=0.1)

    def test_regime_finder_returns_the_three_requested_regimes(self):
        # У каждого демонстрационного сценария есть свой ожидаемый тип режима.
        regimes = find_regimes(duration=20, step=0.1)
        self.assertEqual(set(regimes), {"stable", "balanced", "cycle"})
        self.assertEqual(regimes["stable"].classification, "устойчивое равновесие")
        self.assertEqual(regimes["balanced"].classification, "сбалансированные циклы")
        self.assertEqual(regimes["cycle"].classification, "предельный цикл")

    def test_lotka_volterra_derivatives(self):
        # Проверяем классические уравнения отдельно от модифицированной модели.
        derivatives = LotkaVolterraModel().derivatives(4, 1.5)
        self.assertAlmostEqual(derivatives[0], 3.4)
        self.assertAlmostEqual(derivatives[1], -1.65)


if __name__ == "__main__":
    unittest.main()
