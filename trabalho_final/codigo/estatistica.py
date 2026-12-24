"""Validação estatística, apoiada nos métodos da disciplina.

Cada semente define a mesma divisão treino/teste e os mesmos sorteios para todos os
métodos, então as sementes funcionam como blocos e as comparações são pareadas.

Núcleo (o que vai para o artigo):
- Análise de variância em blocos e agrupamento de Scott e Knott (1974), como em
  Ottoni et al. (2020; 2022): separa os métodos (ou as combinações de parâmetros) em
  grupos sem sobreposição.
- Análise de variância fatorial do experimento com algoritmo, α, γ e ε (Ottoni et al.,
  2020; aula 6, slides 31–33).
- Wilcoxon pareado, exato, para as comparações das hipóteses (Demšar, 2006, já usado na
  Parte 1), com correção de Holm (1979) e intervalo de 95% da diferença média por
  reamostragem das sementes (Efron e Tibshirani, 1993).

Checagem de robustez (citada numa frase): teste t corrigido de Nadeau e Bengio (1999),
porque as 30 divisões reutilizam as mesmas mensagens e as sementes não são independentes.
"""
from itertools import combinations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- comparações pareadas
def wilcoxon_exato(x, y) -> tuple[float, int]:
    """Wilcoxon bilateral exato. Diferenças nulas são descartadas; empates recebem posto
    médio e a distribuição nula exata é condicionada a esses postos. Devolve (p, n)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0, 0
    postos = stats.rankdata(np.abs(d))
    p2 = np.round(2 * postos).astype(int)
    w = int(p2[d > 0].sum())
    dist = np.zeros(p2.sum() + 1)
    dist[0] = 1.0
    for r in p2:
        dist[r:] = dist[r:] + dist[:-r].copy()
    dist /= dist.sum()
    cdf = np.cumsum(dist)
    p = 2 * min(cdf[w], 1 - (cdf[w - 1] if w > 0 else 0.0))
    return float(min(p, 1.0)), n


def ic_bootstrap(x, y, n_reamostras: int = 10000, semente: int = 0) -> tuple[float, float]:
    """IC de 95% (percentil) da diferença média pareada, reamostrando as sementes."""
    d = np.asarray(x, float) - np.asarray(y, float)
    rng = np.random.default_rng(semente)
    medias = d[rng.integers(0, len(d), (n_reamostras, len(d)))].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def holm(p) -> np.ndarray:
    """p ajustados pelo método de Holm (passo a passo, controla o erro de família)."""
    p = np.asarray(p, float)
    m = len(p)
    ordem = np.argsort(p)
    aj = np.empty(m)
    acum = 0.0
    for i, idx in enumerate(ordem):
        acum = max(acum, (m - i) * p[idx])
        aj[idx] = min(acum, 1.0)
    return aj


def t_corrigido(x, y, frac_teste: float) -> float:
    """p bilateral do teste t corrigido de Nadeau e Bengio (1999) (checagem de robustez)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / J + frac_teste / (1 - frac_teste)) * var)
    return float(2 * stats.t.sf(abs(t), J - 1))


# ---------------------------------------------------------------- análise de variância
def anova_blocos(M: np.ndarray) -> dict:
    """Análise de variância com um fator (método) em blocos (semente).
    M: sementes × métodos. Devolve F, p e a variância residual (s²) com seus graus de
    liberdade, usados pelo Scott–Knott."""
    N, K = M.shape
    media = M.mean()
    sq_trat = N * ((M.mean(axis=0) - media) ** 2).sum()
    resid = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0) + media
    sq_res = (resid ** 2).sum()
    gl_trat, gl_res = K - 1, (N - 1) * (K - 1)
    qm_res = sq_res / gl_res
    F = (sq_trat / gl_trat) / qm_res
    return dict(F=float(F), p=float(stats.f.sf(F, gl_trat, gl_res)), qm_res=float(qm_res),
                gl_res=gl_res)


def anova_fatorial(df, resposta: str, fatores: list[str], bloco: str):
    """Análise de variância de um experimento fatorial completo e balanceado, com
    efeitos principais, interações de dois fatores e o bloco (semente).
    Devolve uma tabela com soma de quadrados, graus de liberdade, F, p e a fração da
    variação total explicada por cada termo (eta², para leitura simples)."""
    import pandas as pd
    y = df[resposta].to_numpy(float)
    media = y.mean()
    sq_total = ((y - media) ** 2).sum()
    linhas, explicado, gl_usado = [], 0.0, 0

    def sq_de(cols):
        g = df.groupby(cols)[resposta]
        return float((g.count() * (g.mean() - media) ** 2).sum()), g.ngroups

    sq_princ = {}
    termos = [[f] for f in fatores] + [list(c) for c in combinations(fatores, 2)] + [[bloco]]
    for cols in termos:
        sq, ng = sq_de(cols)
        if len(cols) == 2:                     # interação: tira os efeitos principais
            sq -= sq_princ[cols[0]][0] + sq_princ[cols[1]][0]
            gl = (sq_princ[cols[0]][1]) * (sq_princ[cols[1]][1])
        else:
            gl = ng - 1
            sq_princ[cols[0]] = (sq, gl)
        linhas.append(dict(termo=" × ".join(cols), sq=sq, gl=gl))
        explicado += sq
        gl_usado += gl
    sq_res = sq_total - explicado
    gl_res = len(y) - 1 - gl_usado
    qm_res = sq_res / gl_res
    t = pd.DataFrame(linhas)
    t["F"] = (t.sq / t.gl) / qm_res
    t["p"] = stats.f.sf(t.F, t.gl, gl_res)
    t["fracao_variacao"] = t.sq / sq_total
    t.loc[len(t)] = dict(termo="resíduo", sq=sq_res, gl=gl_res, F=np.nan, p=np.nan,
                         fracao_variacao=sq_res / sq_total)
    return t


def scott_knott(M: np.ndarray, alfa: float = 0.05, maior_melhor: bool = True) -> np.ndarray:
    """M: sementes (blocos) × tratamentos. Devolve o número do grupo de cada tratamento
    (0 = grupo das maiores médias, se maior_melhor).

    Ordena as médias; procura a divisão em dois que maximiza a soma de quadrados entre
    grupos (B0); testa com λ = π/(2(π−2)) · B0/σ0², aproximadamente χ² com k/(π−2) graus
    de liberdade (Scott e Knott, 1974), em que σ0² = [Σ(ȳ_i − ȳ)² + v·s²]/(k + v) e s² é a
    variância de uma média, estimada pelo resíduo da análise de variância em blocos, com
    v graus de liberdade. Repete em cada metade enquanto a divisão for significativa.
    """
    N, K = M.shape
    medias = M.mean(axis=0)
    a = anova_blocos(M)
    v = a["gl_res"]
    s2 = a["qm_res"] / N                       # variância de uma média
    ordem = np.argsort(-medias if maior_melhor else medias)
    grupos = np.zeros(K, dtype=int)

    def dividir(idx):
        k = len(idx)
        if k < 2:
            return [idx]
        y = medias[idx]
        tot = y.mean()
        melhor_b0, corte = -1.0, 1
        for c in range(1, k):
            b0 = c * (y[:c].mean() - tot) ** 2 + (k - c) * (y[c:].mean() - tot) ** 2
            if b0 > melhor_b0:
                melhor_b0, corte = b0, c
        sigma0 = (((y - tot) ** 2).sum() + v * s2) / (k + v)
        lam = np.pi / (2 * (np.pi - 2)) * melhor_b0 / sigma0
        if stats.chi2.sf(lam, k / (np.pi - 2)) < alfa:
            return dividir(idx[:corte]) + dividir(idx[corte:])
        return [idx]

    for g, idx in enumerate(dividir(ordem)):
        grupos[idx] = g
    return grupos


if __name__ == "__main__":
    import pandas as pd
    # Conferências com valores conhecidos.
    rng = np.random.default_rng(1)
    x, y = rng.normal(0, 1, 20), rng.normal(0.3, 1, 20)
    print(f"Wilcoxon exato: nosso {wilcoxon_exato(x, y)[0]:.6f}  "
          f"scipy {stats.wilcoxon(x, y, method='exact').pvalue:.6f}")
    print("Holm:", holm([0.01, 0.04, 0.03, 0.005]), "(esperado 0.03 0.06 0.06 0.02)")
    M = np.random.default_rng(1).normal(0, 1, (30, 5)) + np.array([10, 10, 5, 0, 0.1])
    print("Scott-Knott:", scott_knott(M), "(esperado [0 0 1 2 2])")
    # Análise de variância em blocos = de dois fatores sem interação; confere com a
    # fatorial (método + semente) na mesma tabela.
    df = pd.DataFrame([(s, m, M[s, m]) for s in range(30) for m in range(5)],
                      columns=["semente", "metodo", "y"])
    a1 = anova_blocos(M)
    a2 = anova_fatorial(df, "y", ["metodo"], "semente")
    print(f"ANOVA em blocos F={a1['F']:.4f}; fatorial F={a2.F.iloc[0]:.4f} (devem coincidir)")
    # Fatorial 2 × 3 balanceado: as frações da variação somam 1.
    df2 = pd.DataFrame([(a, b, s, a + 0.5 * b + rng.normal()) for a in range(2)
                        for b in range(3) for s in range(10)], columns=["A", "B", "s", "y"])
    t = anova_fatorial(df2, "y", ["A", "B"], "s")
    print("Soma das frações:", round(t.fracao_variacao.sum(), 10))
