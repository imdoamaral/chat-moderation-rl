# O que os experimentos 8 e 8b (e o exploratorio) tem em comum: os dados do CONDA, a divisao por
# partidas, os sorteios e o treino e a avaliacao de um cenario.
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

# base poe trabalho_final/codigo no caminho: importar antes de ambiente
from base import Mem, avaliar, grade, melhor, sorteios, treinar

import numpy as np
import pandas as pd

from ambiente import Config, preparar

AL = ('q_learning', 'sarsa', 'q_learning_g0', 'bandido_ucb', 'bandido_sem_fila', 'q_diferencial',
      'sarsa_lambda')
GF, GQ = grade(2), grade(2, True)


def carregar_conda():
    """conda_min.csv (ou CONDA_MIN) com as colunas que ambiente.preparar espera."""
    D = pd.read_csv(os.environ.get('CONDA_MIN', 'conda_min.csv')).rename(
        columns={'nota': 'nota_bertweetbr', 'termo': 'termo_catalogo'})
    D['tipo'] = np.where(D.toxica == 1, 'explicito', 'legitima')
    D['codificada'] = 0
    D['explicita'] = D.toxica
    D['u_revisor'] = 0.
    D['implicita'] = (D.intentClass == 'I').astype(int)
    return D


def dividir_conda(D, rng, prev, implicita_dobro, cfg):
    """Treino e teste, com partidas inteiras no teste. Fora de prev == 'natural', reduz as
    toxicas a proporcao dos dados do TCC (157 para 3343 legitimas)."""
    pt = rng.permutation(D.matchId.unique())
    te_ = D.matchId.isin(pt[:int(.3 * len(pt))])
    cj = []
    for q in (~te_, te_):
        x = D[q]
        if prev != 'natural':
            leg, tox = x[x.toxica == 0], x[x.toxica == 1]
            x = pd.concat([leg, tox.iloc[rng.choice(len(tox), int(round(len(leg) * 157 / 3343)),
                                                    replace=False)]])
        if implicita_dobro:   # implicita custa o dobro, como a codificada do artigo
            x = x.assign(codificada=x.implicita, explicita=x.toxica - x.implicita)
        cj.append(preparar(x.reset_index(drop=True), cfg))
    return cj


def sortear_ordens(rng, s, n, m_):
    """Ordens e relogios do teste (5 passadas de m_) e do treino (2 passadas de n)."""
    O = np.array([rng.permutation(m_) for _ in range(5)])
    to = np.tile(np.arange(m_, dtype=float), (5, 1))
    r = np.random.default_rng([s, 31])
    Ot = np.array([r.permutation(n) for _ in range(2)])
    tt = np.tile(np.arange(n, dtype=float), (2, 1))
    return O, to, Ot, tt


def rodar_cenario(D, s, prev, ex, imp):
    """Uma linha por metodo (regras, publicar tudo e agentes) num cenario e numa semente."""
    rng = np.random.default_rng(s)
    P = replace(Config(), expira=ex)
    tr, te = dividir_conda(D, rng, prev, imp, P)
    n, m_ = len(tr.nota), len(te.nota)
    O, to, Ot, tt = sortear_ordens(rng, s, n, m_)
    pol = {'flex': melhor(GF, tr, Ot, tt, P), 'flex_fila': melhor(GQ, tr, Ot, tt, P),
           'publicar_tudo': np.array([1.01, 1.01, 0, 0, 99])}
    for j, a in enumerate(AL):
        m, u, ar = sorteios(np.random.default_rng([s, 32, j]), n, 3000, 200, 2)
        M = Mem(2)
        treinar(a, M, m, np.tile(np.arange(201.), (3000, 1)), u, ar, tr.estado_base,
                tr.recompensa, tr.recompensa_expira, P, tr.custo_fila)
        pol[a] = M.Q
    R = []
    for k, z in pol.items():
        v = avaliar(z, te, O, to, P)
        R.append(dict(
            s=s, prev=prev, expira=ex, implicita_dobro=imp, met=k, rec=v[0], frac_expirada=v[1],
            tox_publicada=v[2], retida=v[3], fila=v[4], n_teste=m_, tox_teste=int(te.toxica.sum()),
            par=str(z.round(2).tolist()) if k.startswith('flex') else ''))
    return R


def rodar_sementes(run, prefixo):
    """Roda run(semente) do primeiro ao ultimo argumento da linha de comando e grava o CSV."""
    a, b = map(int, sys.argv[1:3])
    with Pool(4) as q:
        linhas = sum(q.map(run, range(a, b), chunksize=1), [])
    pd.DataFrame(linhas).to_csv(f'{prefixo}_{a}_{b}.csv', index=False)
