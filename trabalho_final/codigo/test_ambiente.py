"""Testes do ambiente (fila, revisor e recompensas) e do treino dos agentes.

Uso (a partir de trabalho_final/codigo):  python -m unittest
Usa mensagens inventadas: não depende da base nem de resultados/.
"""
import unittest

import numpy as np
import pandas as pd

from agentes import AGENTES, treinar
from ambiente import (ESQUEMAS, N_ESTADOS, PUBLICAR, RETER, Config, espera, preparar,
                      simular_fluxo)

ESQUEMA = ESQUEMAS["R1_base"]


def mensagens(*tipos: str) -> pd.DataFrame:
    """Uma mensagem por tipo: "legitima", "explicito" ou "codificado"."""
    toxica = [int(t != "legitima") for t in tipos]
    return pd.DataFrame({
        "tipo": tipos,
        "toxica": toxica,
        "codificada": [int(t == "codificado") for t in tipos],
        "explicita": [int(t == "explicito") for t in tipos],
        "nota_bertweetbr": [0.9 if t else 0.1 for t in toxica],
        "termo_catalogo": 0,
        "termo_sementes": 0,
        "u_revisor": 0.5,
    })


def passar(tipos: list[str], acao: int, **ajustes) -> dict:
    """Passa as mensagens em ordem, sempre com a mesma ação."""
    cfg = Config(**ajustes)
    conjunto = preparar(mensagens(*tipos), cfg)
    return simular_fluxo(conjunto, np.arange(len(tipos)), lambda m, fila: acao, cfg)


class TestEspera(unittest.TestCase):
    def test_fila_vazia_espera_o_proximo_atendimento(self):
        self.assertEqual(espera(0, 0, 10), 9)
        self.assertEqual(espera(9, 0, 10), 0)
        self.assertEqual(espera(10, 0, 10), 9)

    def test_cada_mensagem_a_frente_soma_um_intervalo(self):
        self.assertEqual(espera(0, 2, 10), 29)


class TestRecompensas(unittest.TestCase):
    def test_publicar(self):
        r = preparar(mensagens("legitima", "explicito", "codificado"), Config()).recompensa
        self.assertEqual(r[:, PUBLICAR].tolist(),
                         [ESQUEMA["pub_leg"], ESQUEMA["pub_exp"], ESQUEMA["pub_cod"]])

    def test_reter_segue_o_veredito_do_revisor(self):
        tipos = ("legitima", "explicito", "codificado")
        perfeito = preparar(mensagens(*tipos), Config()).recompensa
        self.assertEqual(perfeito[:, RETER].tolist(),
                         [ESQUEMA["ret_leg"], ESQUEMA["rem_tox"], ESQUEMA["rem_tox"]])
        # o moderador observado aprova o código, e a mensagem acaba publicada
        observado = preparar(mensagens(*tipos), Config(revisor="observado")).recompensa
        self.assertEqual(observado[2, RETER], ESQUEMA["pub_cod"])

    def test_revisor_desconhecido(self):
        with self.assertRaises(ValueError):
            preparar(mensagens("legitima"), Config(revisor="outro"))


class TestFluxo(unittest.TestCase):
    def test_publicar_tudo(self):
        m = passar(["legitima", "explicito"], PUBLICAR)
        self.assertEqual(m["revocacao"], 0)
        self.assertEqual(m["recompensa_por_msg"],
                         (ESQUEMA["pub_leg"] + ESQUEMA["pub_exp"]) / 2)

    def test_reter_paga_a_espera_na_fila(self):
        # intervalo 2: atendimentos nos passos 1 e 3; as duas esperam 1 e 2 passos
        m = passar(["explicito", "explicito"], RETER, intervalo_revisao=2)
        self.assertEqual(m["revocacao"], 1)
        self.assertEqual(m["espera_media"], 1.5)
        self.assertEqual(m["recompensa_por_msg"],
                         (2 * ESQUEMA["rem_tox"] + 3 * ESQUEMA["fila"]) / 2)

    def test_retida_que_expira_nao_aparece(self):
        m = passar(["legitima"], RETER, prazo=0)
        self.assertEqual(m["frac_expirada"], 1)
        self.assertEqual(m["legit_removidas"], 1)
        self.assertEqual(m["recompensa_por_msg"], ESQUEMA["blq_leg"])

    def test_retida_que_expira_pode_ser_publicada(self):
        m = passar(["explicito"], RETER, prazo=0, expira="publica")
        self.assertEqual(m["revocacao"], 0)
        self.assertEqual(m["recompensa_por_msg"], ESQUEMA["pub_exp"])


class TestTreino(unittest.TestCase):
    def test_mesma_semente_mesmo_resultado(self):
        cfg = Config(n_episodios=3, tam_episodio=20)
        conjunto = preparar(mensagens("legitima", "explicito", "codificado"), cfg)
        for alg in AGENTES:
            with self.subTest(alg=alg):
                q1, c1 = treinar(alg, conjunto, cfg, np.random.default_rng(0))
                q2, c2 = treinar(alg, conjunto, cfg, np.random.default_rng(0))
                self.assertEqual(q1.shape, (N_ESTADOS, cfg.n_acoes))
                np.testing.assert_array_equal(q1, q2)
                np.testing.assert_array_equal(c1, c2)


if __name__ == "__main__":
    unittest.main()
