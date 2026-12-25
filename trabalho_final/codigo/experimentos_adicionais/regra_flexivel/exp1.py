# Experimento 1: regra flexivel, regra flexivel com fila e teto, nos 17 cenarios do artigo.
# python3 exp1.py [cenarios separados por virgula]
import sys
from multiprocessing import Pool

# teto poe trabalho_final/codigo no caminho: importar antes dos modulos do experimento
from teto import aval, faixas, fase_eval

import numpy as np
import pandas as pd

from agentes import ajustar_retencao, politica_retencao
from ambiente import carregar_dados, dividir, preparar
from experimento import METODOS_ID, configuracoes

N17 = ['principal', 'esquema_R2_branda', 'esquema_R3_extrema', 'revisor_erro', 'revisor_observado',
       'sem_catalogo', 'nota_detoxify', 'nota_hatebr', 'nota_qwen_com_catalogo', 'capacidade_5pct',
       'capacidade_20pct', 'prazo_50', 'prazo_200', 'tres_acoes', 'tres_acoes_observado',
       'custo_por_passo', 'custo_por_passo_g0.99']
CF = {c.nome: c for c in configuracoes() if c.nome in N17}
assert len(CF) == 17
G = np.append(np.round(np.arange(.1, 1, .1), 2), 1.01)


def pol(c, tb, ta, at, b=0., usa=True):
    """Regra flexivel: bloqueia a partir de ta; com termo, acao at; senao retem a partir de
    tb, corte que sobe b a cada mensagem na fila."""
    nota, termo = c.nota.tolist(), c.termo.tolist()

    def f(m, q):
        x = nota[m]
        if x >= ta:
            return 2
        if usa and termo[m]:
            return at
        return 1 if x >= tb + b * q else 0
    return f


def dp3(ctx, c, cfg, nc, g=.999):
    """Como teto.dp, tambem com a acao de bloquear quando o cenario tem tres."""
    k, P = cfg.intervalo_revisao, cfg.prazo
    Q = P // k + 3
    n = np.bincount(ctx, minlength=nc).astype(float)
    w = n / n.sum()
    d = np.maximum(n, 1)
    m = lambda x: np.bincount(ctx, weights=x, minlength=nc) / d
    r = [m(c.recompensa[:, i]) for i in range(3)]
    re = m(c.recompensa_expira)
    V = np.zeros((k + 1, Q + 1))
    p = np.zeros((k, Q + 1, nc), int)
    q = np.arange(Q + 1)
    for it in range(1500):
        old = V[0].copy()
        V[k] = V[0]
        for t in range(k - 1, -1, -1):
            W = (k - 1 - t) + q * k
            ex = W > P
            dep = (lambda z: np.maximum(z - 1, 0)) if t == k - 1 else (lambda z: z)
            q1 = np.where(ex, q, np.minimum(q + 1, Q))
            v0 = g * V[t + 1][dep(q)][:, None]
            A = [r[0][None] + v0,
                 np.where(ex[:, None], re[None], r[1][None] + c.custo_fila * W[:, None])
                 + g * V[t + 1][dep(q1)][:, None]]
            if cfg.n_acoes == 3:
                A.append(r[2][None] + v0)
            A = np.stack(A)
            p[t] = A.argmax(0)
            V[t] = (A.max(0) * w).sum(1)
        z = V[0] - old
        if abs(z - z.mean()).max() < 1e-6 and it > 5:
            break
    return p


def run(a):
    nome, s = a
    cfg = CF[nome]
    rng = np.random.default_rng(s)
    x, y = dividir(carregar_dados(), cfg.frac_teste, rng)
    tr, te = preparar(x, cfg), preparar(y, cfg)
    ordens = [rng.permutation(len(te.nota)) for _ in range(5)]
    rid = [s, METODOS_ID['regra_retencao']]
    u = cfg.usa_catalogo
    o = dict(s=s, cfg=nome)
    tb, ta = ajustar_retencao(tr, cfg, np.random.default_rng(rid))
    o['regra'] = aval(te, ordens, cfg, politica_retencao(te, tb, ta, u))

    # regra flexivel: busca exaustiva no treino, com a mesma ordem usada pela regra
    ot = [np.random.default_rng(rid).permutation(len(tr.nota))]
    ats = (1, 0) + ((2,) if cfg.n_acoes == 3 else ()) if u else (1,)
    alt = G if cfg.n_acoes == 3 else [1.01]
    val = {}
    for b in (0., .02, .05, .1, .2):
        for ta in alt:
            for tb in np.append(G[G < min(ta, 1.0)], 1.01):
                for at in ats:
                    val[(tb, ta, at, b)] = aval(tr, ot, cfg, pol(tr, tb, ta, at, b, u))
    f = max((k for k in val if k[3] == 0), key=val.get)
    h = max(val, key=val.get)
    o['flex'] = aval(te, ordens, cfg, pol(te, *f, u))
    o['flex_fila'] = aval(te, ordens, cfg, pol(te, *h, u))
    o['at'] = f[2]
    o['b'] = h[3]
    ce = faixas(te, 5, u)
    o['teto'] = fase_eval(te, ordens, cfg, dp3(ce, te, cfg, 10), ce)
    return o


if __name__ == '__main__':
    cs = sys.argv[1].split(',') if len(sys.argv) > 1 else N17
    with Pool(4) as p:
        X = pd.DataFrame(p.map(run, [(c, s) for c in cs for s in range(30)], chunksize=1))
    X.to_csv('exp1_%s.csv' % cs[0], index=False)
