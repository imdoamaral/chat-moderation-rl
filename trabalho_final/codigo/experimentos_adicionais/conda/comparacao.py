# Comparacao pareada usada nas tabelas do CONDA: diferenca, IC e p do t corrigido, Wilcoxon,
# equivalencia (TOST, margem MARG) e correcao de Holm.
import base  # noqa: F401  (poe trabalho_final/codigo no caminho)

import numpy as np
import pandas as pd
from scipy import stats

from estatistica import holm, t_corrigido, wilcoxon_exato

MARG = 1.452   # margem de equivalencia; analise8.py troca pela de cada cenario


def comp(d):
    """Resume as diferencas pareadas d (uma por semente, 30 sementes)."""
    d = np.asarray(d, float)
    se = np.sqrt((1 / 30 + 3 / 7) * d.var(ddof=1))
    h = stats.t.ppf(.975, 29) * se
    return dict(
        dif=d.mean(), lo=d.mean() - h, hi=d.mean() + h, v=int((d > 1e-9).sum()),
        p=t_corrigido(d, np.zeros(len(d)), .3) if se > 0 else 1.,
        pw=wilcoxon_exato(d, 0 * d)[0],
        tost=(max(stats.t.sf((d.mean() + MARG) / se, 29), stats.t.sf((MARG - d.mean()) / se, 29))
              if se > 0 else 0.))


def tab(L, pr):
    """Tabela das linhas L, com os p de Holm nas linhas primarias (pr verdadeiro)."""
    T = pd.DataFrame(L)
    k = np.asarray(pr, bool)
    for q in ('p', 'pw', 'tost'):
        T.loc[k, q + 'h'] = holm(T[k][q])
    return T
