# Exploratorio, fora do registro: (1) regra com dois cortes, um para mensagens com termo e outro
# sem, com a fila; (2) agentes treinados em episodios de 2.000
import copy
from dataclasses import replace
from multiprocessing import Pool

# base poe trabalho_final/codigo no caminho: importar antes de ambiente
from base import GR, P0, Mem, avaliar, melhor, sorteios, treinar
from comparacao import comp
from comum8 import GF, dividir_conda, sortear_ordens
from exp8 import D

import numpy as np
import pandas as pd

from ambiente import Config, carregar_dados, dividir, preparar

G2 = np.array([(tb, 1.01, 1, b, 99) for b in (0., .02, .05, .1, .2)
               for tb in np.append(GR, 1.01)])
DEL = np.round(np.arange(-.9, 1.01, .1), 1)


def desl(c, d):
    """Soma d a nota das mensagens com termo: um corte unico passa a valer como dois."""
    z = copy.copy(c)
    z.nota = c.nota + d * c.termo
    z.nota = np.where(z.nota >= 1.01, 1.009, z.nota)
    z.termo = np.zeros_like(c.termo)
    return z


def dois(tr, te, Ot, tt, O, to, P):
    b = max(((melhor(G2, desl(tr, d), Ot, tt, P), d) for d in DEL),
            key=lambda k: avaliar(k[0], desl(tr, k[1]), Ot, tt, P)[0])
    return avaliar(b[0], desl(te, b[1]), O, to, P)[0], b


def run(s):
    R = []
    for prev, ex in (('4,5%', 'oculta'), ('natural', 'publica'), ('artigo', 'oculta')):
        # o mesmo sorteio de exp8: a ordem dos cenarios nao importa, cada um recria o gerador
        rng = np.random.default_rng(s)
        P = replace(Config(), expira=ex)
        if prev == 'artigo':
            tr, te = [preparar(x, P) for x in dividir(carregar_dados(), .3, rng)]
        else:
            tr, te = dividir_conda(D, rng, prev, 0, P)
        n, m_ = len(tr.nota), len(te.nota)
        O, to, Ot, tt = sortear_ordens(rng, s, n, m_)
        v, b = dois(tr, te, Ot, tt, O, to, P)
        R.append(dict(s=s, prev=prev, met='dois_cortes', rec=v,
                      par=str((b[0][0], b[0][3], b[1]))))
        f = melhor(GF, tr, Ot, tt, P)
        R.append(dict(s=s, prev=prev, met='flex_conf', rec=avaliar(f, te, O, to, P)[0]))
        if prev == 'natural':
            for j, a in enumerate(('q_learning', 'sarsa', 'sarsa_lambda', 'bandido_ucb')):
                m, u, ar = sorteios(np.random.default_rng([s, 33, j]), n, 300, 2000, 2)
                M = Mem(2)
                treinar(a, M, m, np.tile(np.arange(2001.), (300, 1)), u, ar, tr.estado_base,
                        tr.recompensa, tr.recompensa_expira, P, tr.custo_fila)
                R.append(dict(s=s, prev=prev, met=a + '_ep2000',
                              rec=avaliar(M.Q, te, O, to, P)[0]))
    return R


if __name__ == '__main__':
    with Pool(4) as q:
        E = pd.DataFrame(sum(q.map(run, range(30), chunksize=1), []))
    E.to_csv('expl8.csv', index=False)

    B = pd.read_csv('exp8_0_30.csv')
    B = B[B.implicita_dobro == 0]
    br = pd.read_csv(P0 + '/trabalho_final/resultados/resultados_brutos.csv')
    br = br[br.config == 'principal']
    for pv, ex in (('4,5%', 'oculta'), ('natural', 'publica'), ('artigo', '')):
        e = E[E.prev == pv].pivot(index='s', columns='met', values='rec')
        if pv == 'artigo':
            o = br.pivot(index='semente', columns='metodo', values='recompensa_por_msg')
            o = o.loc[e.index].rename(columns={'regra_retencao': 'flex'})
        else:
            o = B[(B.prev == pv) & (B.expira == ex)].pivot(index='s', columns='met', values='rec')
        print('==', pv, 'confere flex', abs(e.flex_conf - o.flex).max().round(6),
              e.mean().round(2).to_dict())
        for m in ('q_learning', 'sarsa', 'bandido_ucb', 'bandido_sem_fila', 'flex'):
            print('  ', m, '- dois_cortes',
                  {k: round(float(v), 3) for k, v in comp(o[m] - e.dois_cortes).items()
                   if k in ('dif', 'lo', 'hi', 'v', 'p')})
        if pv == 'natural':
            for m in [c for c in e if 'ep2000' in c]:
                print('  ', m, '- flex', round((e[m] - o.flex).mean(), 2), '- flex_fila',
                      {k: round(float(v), 3) for k, v in comp(e[m] - o.flex_fila).items()
                       if k in ('dif', 'lo', 'hi', 'v', 'p')})
    print(E[E.met == 'dois_cortes'].groupby('prev').par.agg(
        lambda x: x.value_counts().head(3).to_dict()).to_string())
