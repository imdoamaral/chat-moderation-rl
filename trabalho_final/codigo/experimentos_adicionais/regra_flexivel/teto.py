# Teto e politicas por planejamento: programacao dinamica sobre o modelo medio de cada contexto, com a
# fila, e a regra cujo corte sobe com a fila. python3 teto.py <cenarios separados por virgula> <sementes>
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

B = os.environ['PROJETO'] + '/trabalho_final/'
sys.path.insert(0, B + 'codigo')
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from agentes import ajustar_retencao, politica_retencao
from ambiente import Config, carregar_dados, dividir, preparar, simular_fluxo
from experimento import METODOS_ID


def faixas(c, nb, usa):
    """Contexto de cada mensagem: faixa da nota (nb faixas) e presenca de termo."""
    return np.minimum((c.nota * nb).astype(int), nb - 1) * 2 + (c.termo if usa else 0)


def dp(ctx, c, cfg, nc, g=.999):
    """Iteracao de valor com duas acoes; politica indexada por [fase, fila, contexto]."""
    k, P = cfg.intervalo_revisao, cfg.prazo
    Q = P // k + 3
    n = np.bincount(ctx, minlength=nc).astype(float)
    w = n / n.sum()
    d = np.maximum(n, 1)
    m = lambda x: np.bincount(ctx, weights=x, minlength=nc) / d
    rp, rr, re = m(c.recompensa[:, 0]), m(c.recompensa[:, 1]), m(c.recompensa_expira)
    V = np.zeros((k + 1, Q + 1))
    pol = np.zeros((k, Q + 1, nc), int)
    q = np.arange(Q + 1)
    for it in range(1500):
        old = V[0].copy()
        V[k] = V[0]
        for t in range(k - 1, -1, -1):
            W = (k - 1 - t) + q * k
            ex = W > P
            dep = lambda z: np.maximum(z - 1, 0) if t == k - 1 else z
            q1 = np.where(ex, q, np.minimum(q + 1, Q))
            a0 = rp[None] + g * V[t + 1][dep(q)][:, None]
            a1 = (np.where(ex[:, None], re[None], rr[None] + c.custo_fila * W[:, None])
                  + g * V[t + 1][dep(q1)][:, None])
            pol[t] = (a1 > a0)
            V[t] = (np.maximum(a0, a1) * w).sum(1)
        if abs((V[0] - old) - (V[0] - old).mean()).max() < 1e-6 and it > 5:
            break
    return pol


def aval(te, ordens, cfg, f):
    """Recompensa media por mensagem da politica f(m, fila) nas ordens dadas."""
    return np.mean([simular_fluxo(te, o, f, cfg)['recompensa_por_msg'] for o in ordens])


class Fase:
    """Politica que tambem usa a fase do ciclo de revisao; conta os passos a cada chamada."""

    def __init__(s, pol, ctx, k):
        s.p, s.c, s.k, s.t = pol, ctx, k, -1

    def __call__(s, m, q):
        s.t += 1
        return int(s.p[s.t % s.k, min(q, s.p.shape[1] - 1), s.c[m]])


def fase_eval(te, ordens, cfg, pol, ctx):
    return np.mean([
        simular_fluxo(te, o, Fase(pol, ctx, cfg.intervalo_revisao), cfg)['recompensa_por_msg']
        for o in ordens])


def rfila(c, t0, b, tt, usa):
    """Regra cujo corte na nota sobe b a cada mensagem na fila."""
    def f(m, q):
        if usa and c.termo[m]:
            return int(q <= tt)
        return int(c.nota[m] >= t0 + b * q)
    return f


def ajusta_fila(tr, cfg, rng):
    ordens_treino = [rng.permutation(len(tr.nota))]
    best = (-9e9,)
    for t0 in np.round(np.arange(.2, 1.0, .1), 2):
        for b in (0, .02, .05, .1, .2):
            v = aval(tr, ordens_treino, cfg, rfila(tr, t0, b, 99, cfg.usa_catalogo))
            if v > best[0]:
                best = (v, t0, b, 99)
    return best[1:]


P0 = Config()
C = {'principal': P0,
     'capacidade_5pct': replace(P0, intervalo_revisao=20),
     'capacidade_20pct': replace(P0, intervalo_revisao=5),
     'sem_catalogo': replace(P0, usa_catalogo=False),
     'nota_detoxify': replace(P0, nota='nota_detoxify')}


def run(a):
    nome, s = a
    cfg = C[nome]
    rng = np.random.default_rng(s)
    a_, b_ = dividir(carregar_dados(), cfg.frac_teste, rng)
    tr, te = preparar(a_, cfg), preparar(b_, cfg)
    ordens = [rng.permutation(len(te.nota)) for _ in range(5)]
    o = {'s': s, 'cfg': nome}
    rm = np.random.default_rng([s, METODOS_ID['regra_retencao']])
    tb, ta = ajustar_retencao(tr, cfg, rm)
    o['regra'] = aval(te, ordens, cfg, politica_retencao(te, tb, ta, cfg.usa_catalogo))
    for nb in (5, 10, 20):
        ct, ce = faixas(tr, nb, cfg.usa_catalogo), faixas(te, nb, cfg.usa_catalogo)
        o[f'plan{nb}'] = fase_eval(te, ordens, cfg, dp(ct, tr, cfg, nb * 2), ce)
        if nb < 20:
            o[f'teto{nb}'] = fase_eval(te, ordens, cfg, dp(ce, te, cfg, nb * 2), ce)
    t = ajusta_fila(tr, cfg, np.random.default_rng([s, 99]))
    o['regra_fila'] = aval(te, ordens, cfg, rfila(te, *t, cfg.usa_catalogo))
    o['par'] = str(tuple(float(x) for x in t))
    o['ids'] = len(set(a_.idx_amostra) | set(b_.idx_amostra))
    o['h'] = hash(tuple(b_.idx_amostra))
    return o


if __name__ == '__main__':
    n = int(sys.argv[2])
    cs = sys.argv[1].split(',')
    with Pool(4) as p:
        R = pd.DataFrame(p.map(run, [(c, s) for c in cs for s in range(n)], chunksize=1))
    R.to_csv('teto_%s.csv' % cs[0], index=False)
    br = pd.read_csv(B + 'resultados/resultados_brutos.csv')
    for c in cs:
        r = R[R.cfg == c].set_index('s')
        x = br[br.config == c].pivot(
            index='semente', columns='metodo', values='recompensa_por_msg').loc[r.index]
        print(c, 'ids', r.ids.unique(), 'divisoes distintas', r.h.nunique(),
              'reproduz regra: maxdif', abs(r.regra - x.regra_retencao).max())
        r['q_learning'] = x.q_learning
        r['sarsa'] = x.sarsa
        for m in ['regra', 'regra_fila', 'plan5', 'plan10', 'plan20', 'teto5', 'teto10',
                  'q_learning', 'sarsa']:
            d = r[m] - r.regra
            sd = d.std()
            J = len(d)
            print(f"  {m:11s}{r[m].mean():8.2f}  dif vs regra {d.mean():6.2f} "
                  f"ganha {(d>1e-9).sum()}/{J}  "
                  f"t_corr {d.mean()/np.sqrt((1/J+3/7)*sd**2) if sd>0 else 0:.2f}")
        print('  par', r.par.value_counts().head(4).to_dict())
