# Testes e tabela do experimento 8. Le exp8_0_30.csv.
import pandas as pd

import comparacao
from comparacao import comp, tab

D = pd.read_csv('exp8_0_30.csv')
L = []
for (pv, ex, im), x in D.groupby(['prev', 'expira', 'implicita_dobro']):
    P = x.pivot(index='s', columns='met', values='rec')
    assert len(P) == 30
    comparacao.MARG = .05 * abs(P.publicar_tudo.mean())
    M = x.groupby('met')[['frac_expirada', 'tox_publicada', 'retida', 'fila']].mean()
    for m in P:
        for ref in ('flex', 'flex_fila'):
            L.append(dict(prev=pv, expira=ex, imp=im, met=m, ref=ref, rec=P[m].mean(),
                          **comp(P[m] - P[ref]), marg=comparacao.MARG, **M.loc[m]))
T = pd.DataFrame(L)
# comparacoes primarias: os dois agentes de AR nos quatro cenarios definidos antes de rodar
k = (T.met.isin(['q_learning', 'sarsa']) & (T.imp == 0)
     & (((T.prev != 'natural') & (T.expira == 'oculta'))
        | ((T.prev == 'natural') & (T.expira == 'publica'))))
assert k.sum() == 8
T = tab(L, k)
T.to_csv('tabela_exp8.csv', index=False)
print(T[k].round(3).to_string())
print(T[~k & (T.met != 'publicar_tudo')].drop(columns=['ph', 'pwh', 'tosth', 'pw'])
      .round(3).to_string())
