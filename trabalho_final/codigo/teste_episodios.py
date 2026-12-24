"""Teste rápido: efeito do número de episódios na configuração principal (5 sementes)."""
from dataclasses import replace
from multiprocessing import Pool

import pandas as pd

from ambiente import Config
from experimento import rodar

if __name__ == "__main__":
    variantes = {"a0.01_fixo": dict(alfa=0.01), "a1_decai": dict(alfa=1.0, alfa_decai=True),
                 "a0.5_decai": dict(alfa=0.5, alfa_decai=True)}
    tarefas = [(replace(Config(), n_episodios=n, nome=f"{v}_ep{n}", **kw,
                        metodos=("q_learning", "sarsa", "q_learning_g0")), s)
               for v, kw in variantes.items() for n in (3000, 10000) for s in range(5)]
    with Pool(10) as p:
        res = p.map(rodar, tarefas)
    d = pd.DataFrame([l for r in res for l in r[2]])
    cols = ['f1', 'rev_explicita', 'rev_codificada', 'legit_removidas', 'frac_retida',
            'frac_bloqueada', 'fila_media', 'recompensa_por_msg']
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(d.groupby(['config', 'metodo'])[cols].mean().round(3))
