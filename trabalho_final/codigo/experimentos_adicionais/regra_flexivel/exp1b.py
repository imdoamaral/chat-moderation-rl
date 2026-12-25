# Tabela do experimento 1: compara os agentes com as regras flexiveis. Le exp1_principal*.csv e
# resultados/resultados_brutos.csv. python3 exp1b.py
import glob

# exp1 (via teto) poe trabalho_final/codigo no caminho: importar antes de estatistica
from exp1 import N17
from teto import B

import numpy as np
import pandas as pd
from scipy import stats

from estatistica import holm, ic_bootstrap, t_corrigido, wilcoxon_exato

X = pd.concat([pd.read_csv(f) for f in glob.glob('exp1_principal*.csv')]).drop_duplicates(['cfg', 's'])
assert len(X) == 510
br = pd.read_csv(B + 'resultados/resultados_brutos.csv')
L = []
for c in N17:
    r = X[X.cfg == c].set_index('s').sort_index()
    x = br[br.config == c].pivot(
        index='semente', columns='metodo', values='recompensa_por_msg').loc[r.index]
    assert abs(r.regra - x.regra_retencao).max() < 1e-9
    M = .05 * abs(x.publicar_tudo.mean())            # margem de equivalencia
    for a in ('q_learning', 'sarsa', 'bandido_ucb', 'q_learning_g0', 'bandido_sem_fila',
              'regra_retencao'):
        d = x[a] - r.flex
        se = np.sqrt((1 / 30 + 3 / 7) * d.var())
        t = lambda z: stats.t.sf(z, 29)
        L.append(dict(
            c=c, a=a, regra=r.regra.mean(), flex=r.flex.mean(), fila=r.flex_fila.mean(),
            teto=r.teto.mean(), ag=x[a].mean(), d=d.mean(), ic=ic_bootstrap(x[a], r.flex),
            v=(d > 1e-9).sum(), pt=t_corrigido(x[a], r.flex, .3),
            pw=wilcoxon_exato(x[a], r.flex)[0],
            tost=(max(t((d.mean() + M) / se), t((M - d.mean()) / se)) if se > 0
                  else float(abs(d.mean()) >= M)),
            M=M, at=r['at'].value_counts().to_dict(), dfila=(x[a] - r.flex_fila).mean(),
            ptf=t_corrigido(x[a], r.flex_fila, .3)))
T = pd.DataFrame(L)
k = T.a.isin(['q_learning', 'sarsa'])
for q in ('pt', 'pw', 'ptf'):
    T.loc[k, q + 'h'] = holm(T[k][q])
T.loc[k, 'tosth'] = holm(T[k].tost)
pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 200)
print(T[k].drop(columns=['ptf', 'pt', 'pw', 'tost']).round(3).to_string())
print(T[~k][['c', 'a', 'ag', 'd', 'v', 'pt']].round(3).to_string())
T.to_csv('tabela_exp1.csv', index=False)
