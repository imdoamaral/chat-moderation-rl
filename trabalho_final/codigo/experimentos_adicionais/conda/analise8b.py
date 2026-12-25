# Testes e tabela do experimento 8b; compara com o 8 e com o exploratorio.
# Le exp8b_0_30.csv, exp8_0_30.csv e expl8.csv.
import pandas as pd

# comparacao poe trabalho_final/codigo no caminho: importar antes de estatistica
from comparacao import comp, tab

from estatistica import ic_bootstrap

N = pd.read_csv('exp8b_0_30.csv')
V = pd.read_csv('exp8_0_30.csv')
V = V[V.implicita_dobro == 0]
E = pd.read_csv('expl8.csv')
C = (('4,5%', 'oculta'), ('natural', 'publica'))


def ic(x, y):
    return [round(float(z), 2) for z in ic_bootstrap(x, y)]


L = []
W = {}
for pv, ex in C:
    f = lambda D: D[(D.prev == pv) & (D.expira == ex)].pivot(index='s', columns='met', values='rec')
    P, O = f(N), f(V)
    assert len(P) == len(O) == 30 and abs(P.publicar_tudo - O.publicar_tudo).max() < 1e-9
    W[pv] = (P, O)
    for m in P:
        for r in ('flex', 'flex_fila'):
            L.append(dict(prev=pv, met=m, ref=r, rec=P[m].mean(), com_lex=O[m].mean(),
                          **comp(P[m] - P[r]), ic=ic(P[m], P[r])))
T = pd.DataFrame(L)
T = tab(L, T.met.isin(['q_learning', 'sarsa', 'bandido_ucb']))
T.to_csv('tabela_exp8b.csv', index=False)
print(T.dropna(subset=['ph'])[['prev', 'met', 'ref', 'rec', 'com_lex', 'dif', 'ic', 'v', 'ph',
                               'pwh']].round(3).to_string())
print(T[T.ref == 'flex'][['prev', 'met', 'rec', 'com_lex', 'dif', 'ic', 'v', 'p', 'pw']]
      .round(3).to_string())
for pv in W:
    P, O = W[pv]
    print('== sem - com lexico', pv)
    for m in P:
        if m != 'publicar_tudo':
            r = comp(P[m] - O[m])
            print(m, round(r['dif'], 2), ic(P[m], O[m]), r['v'], round(r['p'], 3))
    e = E[(E.prev == pv) & (E.met == 'dois_cortes')].set_index('s').rec
    for n, x in (('flex sem', P.flex), ('fila sem', P.flex_fila), ('Q sem', P.q_learning)):
        r = comp(x - e)
        print('  ', n, '- dois cortes com lex', round(r['dif'], 2), r['v'], round(r['p'], 3))
    for n in ('flex', 'flex_fila'):
        r = comp(O.q_learning - P[n])
        print('   Q com lexico -', n, 'sem lexico', round(r['dif'], 2), ic(O.q_learning, P[n]),
              r['v'], round(r['p'], 3), round(r['pw'], 4))
print(N[N.met.str.startswith('flex')].groupby(['prev', 'met']).par.agg(
    lambda x: dict(list(x.value_counts().items())[:3])).to_dict())
print(N.groupby(['prev', 'met'])[['tox_publicada', 'retida', 'frac_expirada', 'fila']]
      .mean().round(3).to_string())
