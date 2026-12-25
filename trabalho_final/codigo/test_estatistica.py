"""Confere estatistica.py com valores conhecidos.

Uso (a partir de trabalho_final/codigo):  python -m unittest
"""
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from estatistica import anova_blocos, anova_fatorial, holm, scott_knott, wilcoxon_exato


class TestEstatistica(unittest.TestCase):
    def test_wilcoxon_exato_confere_com_scipy(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(0, 1, 20), rng.normal(0.3, 1, 20)
        self.assertAlmostEqual(wilcoxon_exato(x, y)[0],
                               stats.wilcoxon(x, y, method="exact").pvalue)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])

    def test_scott_knott(self):
        M = np.random.default_rng(1).normal(0, 1, (30, 5)) + np.array([10, 10, 5, 0, 0.1])
        self.assertEqual(scott_knott(M).tolist(), [0, 0, 1, 2, 2])

    def test_anova_em_blocos_confere_com_a_fatorial(self):
        """A análise em blocos é a de dois fatores (método e semente) sem interação."""
        M = np.random.default_rng(1).normal(0, 1, (30, 5)) + np.array([10, 10, 5, 0, 0.1])
        df = pd.DataFrame([(s, m, M[s, m]) for s in range(30) for m in range(5)],
                          columns=["semente", "metodo", "y"])
        self.assertAlmostEqual(anova_blocos(M)["F"],
                               anova_fatorial(df, "y", ["metodo"], "semente").F.iloc[0])

    def test_fracoes_da_fatorial_somam_um(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame([(a, b, s, a + 0.5 * b + rng.normal()) for a in range(2)
                           for b in range(3) for s in range(10)], columns=["A", "B", "s", "y"])
        self.assertAlmostEqual(anova_fatorial(df, "y", ["A", "B"], "s").fracao_variacao.sum(), 1)


if __name__ == "__main__":
    unittest.main()
