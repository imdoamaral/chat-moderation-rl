# Base comum dos experimentos no CONDA: poe o codigo do artigo no caminho e faz a ponte com o
# simulador compilado (sim.c). Usa a variavel de ambiente PROJETO e o sim.so desta pasta.
import ctypes as C
import os
import sys

import numpy as np

P0 = os.environ['PROJETO']
sys.path.insert(0, P0 + '/trabalho_final/codigo')
sys.dont_write_bytecode = True

L = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sim.so'))
ALG = dict(q_learning=0, sarsa=1, q_learning_g0=2, bandido_ucb=3, bandido_sem_fila=4,
           q_diferencial=5, sarsa_lambda=6, dyna_q=7)
d_ = C.c_double
i_ = C.c_int
GR = np.round(np.arange(.1, 1, .1), 2)


def p(x, t):
    """Array contiguo no tipo t e o ponteiro para ele."""
    x = np.ascontiguousarray(x, t)
    return x, x.ctypes.data_as(C.c_void_p)


class Mem:
    """Tabela Q, contagens e memoria extra de um agente."""

    def __init__(s, na):
        s.Q = np.zeros((50, na))
        s.N = np.zeros((50, na))
        s.m = np.zeros(2 + 150 * 53)

    def copia(s):
        o = Mem.__new__(Mem)
        o.Q, o.N, o.m = s.Q.copy(), s.N.copy(), s.m.copy()
        return o


def treinar(alg, M, msgs, tau, u, ar, base, R, Rexp, cfg, cf, tmuda=2**30, alfa=None, expo=None,
            eps=None, gama=None, eta=.01, lam=.95, nplan=20, mem=1., desc=1., seed=0,
            continuo=False, cada=0):
    E, T1 = msgs.shape
    na = cfg.n_acoes
    amp = R[..., :na].max() - min(R[..., :na].min(), Rexp.min())
    n = len(base)
    ns = (T1 - 1) // cada if cada else 0
    S = np.zeros((max(ns, 1), 150))
    rw = np.zeros(ns if cada else E)
    a = [p(msgs, np.int32), p(tau, float), p(u, float), p(ar, np.int32), p(base, np.int32),
         p(R, float), p(Rexp, float)]
    L.treinar(
        ALG[alg], E, T1 - 1, na, *[x[1] for x in a[:5]], n, a[5][1], a[6][1], tmuda, d_(cf),
        cfg.intervalo_revisao, cfg.prazo,
        d_(cfg.epsilon if eps is None else eps),
        d_(cfg.alfa if alfa is None else alfa),
        d_(cfg.expoente_alfa if expo is None else expo),
        d_(cfg.gama if gama is None else gama),
        d_(eta), d_(lam), nplan, d_(mem), d_(desc), d_(amp), C.c_uint64(seed), int(continuo),
        int(cfg.custo_fila == 'por_passo'), M.Q.ctypes.data_as(C.c_void_p),
        M.N.ctypes.data_as(C.c_void_p), M.m.ctypes.data_as(C.c_void_p), cada,
        S.ctypes.data_as(C.c_void_p), rw.ctypes.data_as(C.c_void_p))
    if alg == 'bandido_sem_fila':
        M.Q = np.repeat(M.Q[::5], 5, 0)
    return S[:, :50 * na].reshape(-1, 50, na), rw


def avaliar(P, c, ordens, tau, cfg, R=None, Rexp=None, na=None):
    """Simula uma tabela Q (P com 2 dimensoes) ou uma regra (1 dimensao) nas ordens dadas."""
    ql = np.ndim(P) == 2
    na = cfg.n_acoes
    o = np.zeros(5)
    R = c.recompensa if R is None else R
    Rexp = c.recompensa_expira if Rexp is None else Rexp
    a = [p(P, float), p(ordens, np.int32), p(tau, float), p(c.estado_base, np.int32),
         p(c.nota, float), p(c.termo, np.int32), p(c.toxica, np.int32), p(R, float),
         p(Rexp, float)]
    L.avaliar(int(ql), a[0][1], *ordens.shape, na, *[x[1] for x in a[1:]],
              int(cfg.expira == 'publica'), d_(c.custo_fila), cfg.intervalo_revisao, cfg.prazo,
              o.ctypes.data_as(C.c_void_p))
    return o


def melhor(G, c, ordens, tau, cfg):
    """A linha da grade G de maior recompensa nas ordens dadas."""
    a = [p(G, float), p(ordens, np.int32), p(tau, float), p(c.estado_base, np.int32),
         p(c.nota, float), p(c.termo, np.int32), p(c.toxica, np.int32), p(c.recompensa, float),
         p(c.recompensa_expira, float)]
    return G[L.melhor(a[0][1], len(G), *ordens.shape, *[x[1] for x in a[1:]], d_(c.custo_fila),
                      cfg.intervalo_revisao, cfg.prazo)]


def sorteios(rng, n, E, T, na):   # mesma ordem de sorteios de agentes.treinar
    m, u, a = np.empty((E, T + 1), np.int32), np.empty((E, T + 1)), np.empty((E, T + 1), np.int32)
    for e in range(E):
        m[e] = rng.integers(0, n, T + 1)
        u[e] = rng.random(T + 1)
        a[e] = rng.integers(0, na, T + 1)
    return m, u, a


def grade(na, fila=False):   # colunas tb,ta,at,b,tt
    A = np.append(GR, 1.01) if na == 3 else [1.01]
    ats = (1, 0, 2) if na == 3 else (1, 0)
    g = []
    for b in ((0., .02, .05, .1, .2) if fila else (0.,)):
        for tt in ((99, 0, 1, 2, 4, 6) if fila else (99,)):
            for ta in A:
                for tb in np.append(GR[GR < ta], 1.01):
                    for at in ats:
                        if tt == 99 or at == 1:
                            g.append((tb, ta, at, b, tt))
    return np.array(g, float)
