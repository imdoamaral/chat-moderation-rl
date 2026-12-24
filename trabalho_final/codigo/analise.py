"""Tabelas, testes estatísticos e figuras a partir de resultados/resultados_brutos.csv.

Uso (a partir de trabalho_final/codigo):  python analise.py
Saídas em trabalho_final/resultados/: tabelas .md e .csv, testes_wilcoxon.csv e figuras/*.pdf|png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ambiente import N_FAIXAS, RAIZ, carregar_dados, dividir
from estatistica import (anova_blocos, anova_fatorial, holm, ic_bootstrap, scott_knott,
                         t_corrigido, wilcoxon_exato)

RES = RAIZ / "resultados"
FIG = RES / "figuras"

NOMES = {
    "q_learning": "Q-learning", "sarsa": "SARSA",
    "q_learning_g0": "Bandido ε-guloso (γ=0)", "bandido_ucb": "Bandido UCB",
    "bandido_sem_fila": "Bandido sem fila",
    "regra_retencao": "Regra de retenção", "limite_ajustado": "Corte na nota",
    "lista_termos": "Lista de termos", "lista_bloqueia": "Lista bloqueia",
    "limite_05": "Corte fixo em 0,5", "aleatoria": "Aleatória", "publicar_tudo": "Publicar tudo",
}
ORDEM = list(NOMES)
AGENTES = ("q_learning", "sarsa", "q_learning_g0", "bandido_ucb", "bandido_sem_fila")
# Paleta categórica de referência (modo claro), uma cor fixa por método (validada).
COR = {"q_learning": "#257de0", "sarsa": "#f47230", "q_learning_g0": "#00b894",
       "bandido_ucb": "#f2a600", "bandido_sem_fila": "#ee7fac", "regra_retencao": "#6a4ce2"}
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"
ACOES = ["publicar", "reter", "bloquear"]   # no modelo principal só as duas primeiras
COR_ACAO = ["#257de0", "#f2a600", "#ec4647"]
FRAC_TESTE = 0.3

MEDIDAS = {
    "f1": "F1", "precisao": "Precisão", "rev_explicita": "Rev. explícita",
    "rev_codificada": "Rev. codificada", "legit_removidas": "Legítimas removidas",
    "frac_retida": "Retidas", "frac_bloqueada": "Bloqueadas", "frac_expirada": "Expiradas",
    "fila_media": "Fila média",
    "espera_media": "Espera média", "recompensa_por_msg": "Recompensa/msg",
}


# ---------------------------------------------------------------- estatística
def pares_hipoteses(mets: list[str]) -> list[tuple[str, str]]:
    """Comparações planejadas, uma por hipótese do trabalho."""
    agentes_rl = [m for m in ("q_learning", "sarsa") if m in mets]
    bandidos = [m for m in ("q_learning_g0", "bandido_ucb", "bandido_sem_fila") if m in mets]
    regras = [m for m in ("regra_retencao", "limite_ajustado", "lista_termos", "lista_bloqueia")
              if m in mets]
    pares = []
    if len(agentes_rl) == 2:
        pares.append(("q_learning", "sarsa"))                       # Q-learning × SARSA
    pares += [(a, b) for a in agentes_rl for b in bandidos]          # AR × bandido
    pares += [(a, b) for a in agentes_rl for b in regras]            # AR × regras
    for base in ("aleatoria", "publicar_tudo"):                      # todos × acaso
        if base in mets:
            pares += [(a, base) for a in agentes_rl + bandidos + regras]
    return pares


def comparacoes(d: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon pareado (exato) nas comparações planejadas de cada configuração, com
    correção de Holm por família (configuração × medida), diferença média com IC de 95%
    e número de sementes em que o primeiro método venceu. O t corrigido de Nadeau e
    Bengio fica como checagem de robustez."""
    linhas = []
    for cfg in d.config.unique():
        sub = d[d.config == cfg]
        mets = [m for m in ORDEM if m in set(sub.metodo)]
        pares = pares_hipoteses(mets)
        if not pares:
            continue
        for med in ("recompensa_por_msg", "f1", "rev_codificada"):
            bloco = []
            for a, b in pares:
                A = sub[sub.metodo == a].set_index("semente")[med]
                B = sub[sub.metodo == b].set_index("semente")[med]
                comuns = A.index.intersection(B.index)
                x, y = A.loc[comuns].to_numpy(), B.loc[comuns].to_numpy()
                lo, hi = ic_bootstrap(x, y)
                bloco.append(dict(config=cfg, medida=med, a=a, b=b, media_a=x.mean(),
                                  media_b=y.mean(), dif=(x - y).mean(), ic95_inf=lo,
                                  ic95_sup=hi, vitorias=int((x > y).sum()),
                                  empates=int(np.isclose(x, y).sum()), n=len(x),
                                  p_wilcoxon=wilcoxon_exato(x, y)[0],
                                  p_t_corrigido=t_corrigido(x, y, FRAC_TESTE)))
            b = pd.DataFrame(bloco)
            b["p_holm"] = holm(b.p_wilcoxon)
            b["p_t_corrigido_holm"] = holm(b.p_t_corrigido)
            linhas.append(b)
    return pd.concat(linhas, ignore_index=True)


def legitimas_retidas(d: pd.DataFrame, cfgs: pd.DataFrame) -> pd.DataFrame:
    """Quantas mensagens legítimas cada método manda para a fila.

    Com moderador perfeito e retida expirada mantida oculta, toda tóxica retida termina
    removida, então legítimas retidas = retidas − tóxicas removidas, sem aproximação.
    A divisão é estratificada, logo o número de tóxicas no teste é o mesmo em toda semente.
    """
    dados = carregar_dados()
    _, teste = dividir(dados, FRAC_TESTE, np.random.default_rng(0))
    n, n_tox = len(teste), int(teste.toxica.sum())
    validas = cfgs[(cfgs.revisor == "perfeito") & (cfgs.expira == "oculta")].index
    sub = d[d.config.isin(validas)].copy()
    ret = sub.frac_retida * n
    leg = ret - sub.revocacao * n_tox
    sub["legit_retidas"] = leg / (n - n_tox)                       # fração das legítimas
    sub["retidas_legit"] = np.where(ret > 0, leg / ret.where(ret > 0, 1), np.nan)
    return sub.groupby(["config", "metodo"])[["legit_retidas", "retidas_legit",
                                              "espera_media"]].mean()


# Comparações citadas no texto do artigo (cenário, método a, método b), para conferência.
COMPARACOES_ARTIGO = [
    ("principal", [("q_learning", "publicar_tudo"), ("q_learning", "limite_ajustado"),
                   ("q_learning", "lista_termos"), ("q_learning", "q_learning_g0"),
                   ("q_learning", "regra_retencao")]),
    ("custo_por_passo_g0.99", [("sarsa", "bandido_ucb"), ("sarsa", "regra_retencao")]),
    ("tres_acoes_observado", [("q_learning", "regra_retencao")]),
    ("esquema_R2_branda", [("sarsa", "regra_retencao")]),
    ("revisor_erro", [("sarsa", "regra_retencao")]),
]


def tabela_comparacoes(cmp: pd.DataFrame):
    """Resumo das comparações pareadas citadas no texto (recompensa por mensagem)."""
    r = cmp[cmp.medida == "recompensa_por_msg"].set_index(["config", "a", "b"])
    plano = []
    for cfg, pares in COMPARACOES_ARTIGO:
        for a, b in pares:
            x = r.loc[(cfg, a, b)]
            plano.append(dict(cenario=cfg, a=a, b=b, dif=round(x.dif, 2),
                              ic95=f"[{x.ic95_inf:.2f}; {x.ic95_sup:.2f}]",
                              vitorias=x.vitorias, p_wilcoxon_holm=f"{x.p_holm:.2g}",
                              p_t_corrigido_holm=f"{x.p_t_corrigido_holm:.2g}"))
    salvar_tabela(pd.DataFrame(plano).set_index("cenario"), "tabela_comparacoes",
                  "Comparações pareadas citadas no artigo (recompensa por mensagem)")


def media_dp(d: pd.DataFrame, cols) -> pd.DataFrame:
    g = d.groupby("metodo")[cols]
    m, s = g.mean(), g.std()
    out = m.copy().astype(object)
    for c in cols:
        casas = 1 if c in ("fila_media", "espera_media", "recompensa_por_msg") else 3
        out[c] = [f"{a:.{casas}f} ± {b:.{casas}f}" for a, b in zip(m[c], s[c])]
    out = out.reindex([o for o in ORDEM if o in out.index])
    out.index = [NOMES[i] for i in out.index]
    return out.rename(columns=MEDIDAS)


def remocao_automatica(nota: str, corte: float = 0.5, n_sementes: int = 30) -> pd.DataFrame:
    """Referência sem fila nem moderador: bloqueia o que o detector marca (nota >= corte).

    Usa a mesma divisão das sementes do experimento (rng = default_rng(semente)) e a
    coluna Bloquear do esquema principal: legítima bloqueada -100, tóxica bloqueada +100,
    legítima publicada +1, explícita publicada -500, codificada publicada -1000.
    """
    dados = carregar_dados()
    linhas = []
    for s in range(n_sementes):
        _, te = dividir(dados, 0.3, np.random.default_rng(s))
        blq = (te[nota] >= corte).to_numpy()
        tox = te.toxica.to_numpy() == 1
        exp_ = te.explicita.to_numpy() == 1
        cod = te.codificada.to_numpy() == 1
        r = np.where(blq, np.where(tox, 100, -100),
                     np.where(cod, -1000, np.where(exp_, -500, 1)))
        linhas.append({"semente": s,
                       "precisao": (blq & tox).sum() / max(blq.sum(), 1),
                       "rev_explicita": (blq & exp_).sum() / exp_.sum(),
                       "rev_codificada": (blq & cod).sum() / cod.sum(),
                       "legit_removidas": (blq & ~tox).sum() / (~tox).sum(),
                       "recompensa_por_msg": r.mean()})
    return pd.DataFrame(linhas)


def tabela_retencao_precisao(d: pd.DataFrame) -> pd.DataFrame:
    """Remover o que o detector marca × reter tudo o que ele marca × escolher o que reter,
    com o detector principal e com o modelo de linguagem com o catálogo."""
    cols = ["precisao", "rev_explicita", "rev_codificada", "legit_removidas",
            "recompensa_por_msg"]
    partes = []
    for cfg, nota, rot in (("principal", "nota_bertweetbr", "BERTweet.BR"),
                           ("nota_qwen_com_catalogo", "nota_qwen_com_catalogo",
                            "Qwen com o catálogo")):
        auto = remocao_automatica(nota)[cols].mean().rename("Remover o que o detector marca")
        sub = d[(d.config == cfg) & d.metodo.isin(["limite_05", "limite_ajustado",
                                                    "regra_retencao", "q_learning", "sarsa"])]
        m = sub.groupby("metodo")[cols].mean()
        m.index = [{"limite_05": "Reter tudo o que o detector marca",
                    "limite_ajustado": "Corte na nota", "regra_retencao": "Regra de retenção", "q_learning": "Q-learning",
                    "sarsa": "SARSA"}[x] for x in m.index]
        t = pd.concat([auto.to_frame().T, m.loc[["Reter tudo o que o detector marca",
                                                 "Corte na nota", "Regra de retenção", "Q-learning", "SARSA"]]])
        t.insert(0, "detector", rot)
        partes.append(t)
    return pd.concat(partes)


def salvar_tabela(t: pd.DataFrame, nome: str, titulo: str):
    t.to_csv(RES / f"{nome}.csv")
    with open(RES / f"{nome}.md", "w", encoding="utf-8") as f:
        t = t.reset_index()
        linhas = ["| " + " | ".join(map(str, t.columns)) + " |",
                  "|" + "---|" * len(t.columns)]
        linhas += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
        f.write(f"# {titulo}\n\n" + "\n".join(linhas) + "\n")


# ---------------------------------------------------------------- figuras
def estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, labelsize=8)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def salvar_fig(fig, nome):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{nome}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_curvas(curvas):
    """Recompensa por mensagem no treino (com exploração): média entre sementes e
    faixa de 95% de confiança da média."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    janela = 50
    nucleo = np.ones(janela) / janela
    for met in AGENTES:
        chave = f"principal__{met}"
        if chave not in curvas:
            continue
        c = curvas[chave] / 200                       # sementes × episódios
        suav = np.array([np.convolve(l, nucleo, mode="valid") for l in c])
        m = suav.mean(axis=0)
        meia = 1.96 * suav.std(axis=0, ddof=1) / np.sqrt(len(suav))
        x = np.arange(len(m)) + janela
        ax.fill_between(x, m - meia, m + meia, color=COR[met], alpha=0.18, linewidth=0)
        ax.plot(x, m, color=COR[met], linewidth=1.3, label=NOMES[met])
    estilo(ax)
    ax.set_xlabel("Episódio de treino", fontsize=8, color=TEXTO)
    ax.set_ylabel("Recompensa por mensagem\n(média móvel de 50)", fontsize=8, color=TEXTO)
    ax.legend(fontsize=6.5, frameon=False, labelcolor=TEXTO, loc="lower right")
    salvar_fig(fig, "curvas_aprendizado")


CENARIOS_FUTURO = [
    ("principal", "Principal"),
    ("capacidade_20pct", "Revisão de 20%"),
    ("capacidade_5pct", "Revisão de 5%"),
    ("treino_10000", "10.000 episódios"),
    ("custo_por_passo", "Custo por passo"),
    ("custo_por_passo_g0.99", "Custo por passo, γ = 0,99"),
]


def fig_rl_vs_bandido(cmp: pd.DataFrame):
    """Diferença pareada de recompensa (agente de AR − bandido com γ = 0) com IC de 95%.
    O bandido com γ = 0 é o mesmo algoritmo com a mesma taxa de aprendizado, então a
    diferença isola o efeito de olhar para o futuro. Positivo: o agente é melhor."""
    comparacoes_fig = [("q_learning", "q_learning_g0"), ("sarsa", "q_learning_g0")]
    marcas = {"q_learning_g0": "o"}
    r = cmp[cmp.medida == "recompensa_por_msg"]
    cen = [(c, rot) for c, rot in CENARIOS_FUTURO if c in set(r.config)]
    fig, ax = plt.subplots(figsize=(3.5, 0.34 * len(cen) + 0.8))
    desloc = {par: (k - 0.5) * 0.24 for k, par in enumerate(comparacoes_fig)}
    for i, (c, _) in enumerate(cen):
        for (a, b) in comparacoes_fig:
            l = r[(r.config == c) & (r.a == a) & (r.b == b)]
            if l.empty:
                continue
            l = l.iloc[0]
            y = i + desloc[(a, b)]
            sig = l.p_holm < 0.05
            ax.plot([l.ic95_inf, l.ic95_sup], [y, y], color=COR[a], linewidth=1.2)
            ax.plot(l.dif, y, marcas[b], color=COR[a], markersize=4.5,
                    markerfacecolor=COR[a] if sig else "white", markeredgewidth=1)
    ax.axvline(0, color=TEXTO2, linewidth=0.8)
    ax.set_yticks(range(len(cen)), [rot for _, rot in cen], fontsize=6)
    ax.invert_yaxis()
    estilo(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    ax.set_xlabel("Diferença de recompensa por mensagem" + chr(10)
                  + "(agente − bandido com γ = 0; à direita, melhor o agente)",
                  fontsize=7, color=TEXTO)
    ax.tick_params(axis="both", labelsize=6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}".replace("-", "−").replace(".", ",")))
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=COR[a], marker=marcas[b], linestyle="-", markersize=4,
                  label=NOMES[a]) for a, b in comparacoes_fig]
    leg.append(Line2D([], [], color=TEXTO2, marker="o", markerfacecolor="white",
                      linestyle="none", markersize=4, label="marca vazia: p de Holm ≥ 0,05"))
    ax.legend(handles=leg, fontsize=6, frameon=False, labelcolor=TEXTO,
              loc="lower center", bbox_to_anchor=(0.3, 1.01), ncol=3)
    salvar_fig(fig, "rl_vs_bandido")


def fig_esquemas(d):
    esquemas = [("esquema_R2_branda", "R2 branda"), ("principal", "R1 base"),
                ("esquema_R3_extrema", "R3 extrema"), ("esquema_R0_parte1", "R0 parte 1")]
    medidas = [("rev_explicita", "Rev. explícita"), ("rev_codificada", "Rev. codificada"),
               ("frac_retida", "Retidas"), ("fila_media", "Fila média")]
    fig, axs = plt.subplots(1, len(medidas), figsize=(7.2, 2.2), sharey=False)
    x = np.arange(len(esquemas))
    larg = 0.38
    for ax, (col, rot) in zip(axs, medidas):
        for k, met in enumerate(("q_learning", "sarsa")):
            vals = [d[(d.config == c) & (d.metodo == met)][col].mean() for c, _ in esquemas]
            ax.bar(x + (k - 0.5) * (larg + 0.02), vals, width=larg, color=COR[met],
                   label=NOMES[met] if col == "rev_explicita" else None)
        estilo(ax)
        ax.set_title(rot, fontsize=8, color=TEXTO)
        ax.set_xticks(x, [r for _, r in esquemas], rotation=45, ha="right", fontsize=7)
    fig.legend(loc="upper center", ncol=2, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.08), labelcolor=TEXTO)
    fig.tight_layout()
    salvar_fig(fig, "esquemas_recompensa")


def fig_politica(pol):
    """Ação mais frequente entre as sementes, por faixa da nota e termo do catálogo."""
    niveis = [(0, "fila vazia"), (3, "fila com 6 a 10")]
    # Estados quase ausentes da base: a ação mostrada seria só o valor inicial, não aprendizado.
    dados = pd.read_csv(RAIZ / "dados" / "dados_experimento.csv")
    faixa = np.minimum((dados.nota_bertweetbr * N_FAIXAS).astype(int), N_FAIXAS - 1)
    n_msgs = dados.groupby([dados.termo_catalogo, faixa]).size()
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.4), sharex=True)
    for i, met in enumerate(("q_learning", "sarsa")):
        for j, (nv, rot) in enumerate(niveis):
            ax = axs[i, j]
            p = pol[(pol.config == "principal") & (pol.metodo == met) & (pol.nivel_fila == nv)]
            moda = p.groupby(["termo", "faixa"]).acao.agg(lambda s: s.value_counts().idxmax())
            conc = p.groupby(["termo", "faixa"]).acao.agg(lambda s: s.value_counts(normalize=True).max())
            for termo in (0, 1):
                for f in range(N_FAIXAS):
                    if n_msgs.get((termo, f), 0) < 3:
                        ax.add_patch(plt.Rectangle((f, termo), 0.96, 0.92, color=GRADE))
                        ax.text(f + 0.48, termo + 0.46, "—", ha="center", va="center",
                                fontsize=6.5, color=TEXTO2)
                        continue
                    a = int(moda.get((termo, f), 0))
                    ax.add_patch(plt.Rectangle((f, termo), 0.96, 0.92, color=COR_ACAO[a],
                                               alpha=0.35 + 0.65 * conc.get((termo, f), 0)))
                    ax.text(f + 0.48, termo + 0.46, ACOES[a][:3], ha="center", va="center",
                            fontsize=6.5, color=TEXTO)
            ax.set_xlim(0, N_FAIXAS); ax.set_ylim(0, 2)
            ax.set_yticks([0.46, 1.46], ["sem termo\ndo catálogo", "com termo\ndo catálogo"], fontsize=6.5)
            # Marcas nas bordas das faixas, com vírgula decimal: cabem na largura de uma coluna.
            ax.set_xticks(np.arange(N_FAIXAS + 1) - 0.02,
                          [f"{f/5:.1f}".replace(".", ",") for f in range(N_FAIXAS + 1)], fontsize=6)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0, colors=TEXTO2)
            ax.set_title(f"{NOMES[met]}, {rot}", fontsize=7, color=TEXTO)
    fig.supxlabel("Faixa da nota do detector (BERTweet.BR)\n"
                  "— : menos de 3 mensagens na base (estado sem aprendizado)",
                  fontsize=7, color=TEXTO)
    fig.tight_layout()
    salvar_fig(fig, "politica_aprendida")


def fig_parametros(d):
    alfas, gamas = [0.1, 0.5, 1.0], [0.5, 0.9, 0.99]
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.2))
    for ax, met in zip(axs, ("q_learning", "sarsa")):
        M = np.full((3, 3), np.nan)
        for i, a in enumerate(alfas):
            for j, g in enumerate(gamas):
                nome = "principal" if (a, g) == (0.5, 0.9) else f"param_a{a}_g{g}"
                M[i, j] = d[(d.config == nome) & (d.metodo == met)].recompensa_por_msg.mean()
        ax.imshow(M, cmap="Blues", aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > np.nanmean(M) else TEXTO)
        ax.set_xticks(range(3), [str(g) for g in gamas], fontsize=7)
        ax.set_yticks(range(3), [str(a) for a in alfas], fontsize=7)
        ax.set_xlabel("γ (desconto)", fontsize=7); ax.set_ylabel("α inicial", fontsize=7)
        ax.set_title(NOMES[met], fontsize=8, color=TEXTO)
        ax.tick_params(length=0, colors=TEXTO2)
    fig.suptitle("Recompensa média por mensagem no teste", fontsize=8, color=TEXTO)
    fig.tight_layout()
    salvar_fig(fig, "parametros")


# ---------------------------------------------------------------- metaaprendizado
# Cenários tratados como "tarefas" na recomendação de algoritmos por rankings
# (aula 6; Brazdil et al., 2022). Ficam de fora as variações de parâmetros dos agentes.
CENARIOS_RANKING = [
    ("principal", "Principal"),
    ("esquema_R2_branda", "Recompensa branda"), ("esquema_R3_extrema", "Recompensa extrema"),
    ("revisor_erro", "Moderador com 10% de erro"), ("revisor_observado", "Moderador tolerante ao código"),
    ("sem_catalogo", "Sem catálogo"), ("nota_detoxify", "Detector Detoxify"),
    ("nota_hatebr", "Detector HateBR"), ("nota_qwen_com_catalogo", "Detector Qwen"),
    ("capacidade_5pct", "Capacidade 5%"), ("capacidade_20pct", "Capacidade 20%"),
    ("prazo_50", "Prazo 50"), ("prazo_200", "Prazo 200"),
    ("tres_acoes", "3 ações"), ("tres_acoes_observado", "3 ações, moderador tolerante"),
    ("custo_por_passo", "Custo por passo"), ("custo_por_passo_g0.99", "Custo por passo, γ=0,99"),
]
METODOS_RANKING = ["q_learning", "sarsa", "q_learning_g0", "bandido_ucb", "bandido_sem_fila",
                   "regra_retencao", "limite_ajustado", "lista", "limite_05", "aleatoria",
                   "publicar_tudo"]
NOMES_RANK = {**NOMES, "lista": "Lista de termos"}
# Os sete métodos discutidos no artigo (os demais ficam nos resultados completos).
METODOS_ARTIGO = ["q_learning", "sarsa", "q_learning_g0", "regra_retencao", "limite_ajustado",
                  "publicar_tudo", "aleatoria"]


def metacaracteristicas(cfg: pd.Series) -> str:
    partes = [f"{int(cfg.n_acoes)} ações", f"capacidade {100 / cfg.intervalo_revisao:.0f}%",
              f"prazo {int(cfg.prazo)}"]
    if cfg.get("expira", "oculta") == "publica":
        partes.append("expirada publicada")
    if cfg.get("custo_fila", "na_retencao") == "por_passo":
        partes.append("custo da fila por passo")
    if cfg.revisor != "perfeito":
        partes.append("moderador " + {"observado": "tolerante ao código", "erro": "com 10% de erro"}.get(cfg.revisor, cfg.revisor))
    if cfg.nota != "nota_bertweetbr":
        partes.append(cfg.nota.replace("nota_", "detector "))
    if not cfg.usa_catalogo:
        partes.append("sem catálogo")
    if cfg.esquema != "R1_base":
        partes.append(f"esquema {cfg.esquema}")
    return "; ".join(partes)


def ranking_cenarios(d: pd.DataFrame, cfgs: pd.DataFrame, metodos=None):
    """Recomendação por rankings (aula 6; Brazdil et al., 2022): em cada cenário, a
    posição de cada método pela recompensa média e os grupos de Scott–Knott (após a
    análise de variância em blocos). O grupo 1 é o "subconjunto dos melhores"."""
    d = d.copy()
    d["metodo"] = d.metodo.replace({"lista_termos": "lista", "lista_bloqueia": "lista"})
    linhas, postos, grupos_sk = [], {}, {}
    for cfg, rot in CENARIOS_RANKING:
        sub = d[d.config == cfg]
        if sub.empty:
            continue
        M = sub.pivot(index="semente", columns="metodo", values="recompensa_por_msg").dropna()
        M = M[[m for m in (metodos or METODOS_RANKING) if m in M.columns]]
        medias = M.mean()
        postos[rot] = medias.rank(ascending=False).to_dict()
        g = scott_knott(M.to_numpy()) + 1
        grupos_sk[rot] = dict(zip(M.columns, g))
        topo = [m for m in medias.sort_values(ascending=False).index if grupos_sk[rot][m] == 1]
        a = anova_blocos(M.to_numpy())
        meta = cfgs.loc[cfg] if cfg in cfgs.index else None
        linhas.append({"cenário": rot,
                       "metacaracterísticas": metacaracteristicas(meta) if meta is not None else "",
                       "melhor": NOMES_RANK[topo[0]],
                       "grupo 1 de Scott–Knott": ", ".join(NOMES_RANK[m] for m in topo),
                       "nº de grupos": int(g.max()),
                       "p da análise de variância": f"{a['p']:.1g}",
                       "_topo": topo})
    P = pd.DataFrame(postos).T
    G = pd.DataFrame(grupos_sk).T
    tab = pd.DataFrame(linhas).set_index("cenário")
    geral = pd.DataFrame({
        "posição média": P.mean(),
        "vezes no grupo 1": (G == 1).sum(),
        "cenários": P.notna().sum(),
    }).sort_values("posição média")
    geral.index = [NOMES_RANK[m] for m in geral.index]
    return tab, P, G, geral


def fig_ranking(P: pd.DataFrame, tab: pd.DataFrame):
    """Mapa de postos (1 = melhor): uma linha por cenário, uma coluna por método.
    Números em negrito: método no subconjunto dos melhores daquele cenário."""
    cols = [m for m in METODOS_RANKING if m in P.columns]
    A = P[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.6, 0.24 * len(P) + 1.3))
    ax.imshow(A, cmap="Blues_r", aspect="auto", vmin=1, vmax=len(cols) + 2)
    for i, cen in enumerate(P.index):
        topo = tab.loc[cen, "_topo"]
        for j, m in enumerate(cols):
            if np.isnan(A[i, j]):
                continue
            ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if A[i, j] < 4 else TEXTO,
                    fontweight="bold" if m in topo else "normal")
    ax.set_xticks(range(len(cols)), [NOMES_RANK[m] for m in cols], rotation=40, ha="right",
                  fontsize=6)
    ax.set_yticks(range(len(P)), P.index, fontsize=6)
    ax.tick_params(length=0, colors=TEXTO)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_title("Posição pela recompensa média em cada cenário (1 = melhor; "
                 "negrito = grupo 1 de Scott–Knott)", fontsize=7, color=TEXTO)
    salvar_fig(fig, "ranking_cenarios")


NIVEIS_GRADE = (0.01, 0.3, 0.5, 0.75, 0.99)
EPS_GRADE = (0.01, 0.05, 0.1)


def analise_grade(d: pd.DataFrame):
    """Experimento fatorial 2 algoritmos × 5 α × 5 γ × 3 ε, agrupado por Scott–Knott."""
    g = d[d.config.str.startswith("grade_")].copy()
    if g.empty:
        return None
    g["trat"] = g.metodo + "|" + g.config
    M = g.pivot(index="semente", columns="trat", values="recompensa_por_msg").dropna()
    grupos = scott_knott(M.to_numpy()) + 1
    linhas = []
    for trat, grp in zip(M.columns, grupos):
        met, cfg = trat.split("|")
        a, gm, e = (float(x[1:]) for x in cfg.replace("grade_", "").split("_"))
        x = g[g.trat == trat]
        linhas.append(dict(algoritmo=NOMES[met], alfa=a, gama=gm, epsilon=e,
                           recompensa=x.recompensa_por_msg.mean(), f1=x.f1.mean(),
                           retidas=x.frac_retida.mean(), grupo_scott_knott=int(grp)))
    t = pd.DataFrame(linhas).sort_values("recompensa", ascending=False)
    t.to_csv(RES / "tabela_grade.csv", index=False)
    # Análise de variância fatorial (efeitos principais e interações de dois fatores)
    g["algoritmo"] = g.metodo
    for f, col in (("alfa", "alfa"), ("gama", "gama"), ("epsilon", "epsilon")):
        g[f] = g.config.str.extract({"alfa": r"_a([\d.]+)_", "gama": r"_g([\d.]+)_",
                                     "epsilon": r"_e([\d.]+)$"}[f]).astype(float)
    av = anova_fatorial(g, "recompensa_por_msg", ["algoritmo", "alfa", "gama", "epsilon"],
                        "semente")
    av.round(4).to_csv(RES / "tabela_anova_grade.csv", index=False)
    salvar_tabela(av.assign(p=av.p.map(lambda v: f"{v:.2g}" if pd.notna(v) else ""))
                  .round(3).set_index("termo"), "tabela_anova_grade",
                  "Análise de variância do experimento fatorial (recompensa por mensagem)")
    with open(RES / "grade_resumo.txt", "w", encoding="utf-8") as f:
        f.write(f"{t.grupo_scott_knott.nunique()} grupos de Scott-Knott entre "
                f"{len(t)} combinações\n\nGrupo 1 (melhores):\n")
        f.write(t[t.grupo_scott_knott == 1].round(3).to_string(index=False))
        f.write("\n\nMédia da recompensa por nível de cada fator:\n")
        for fator in ("algoritmo", "alfa", "gama", "epsilon"):
            f.write(t.groupby(fator).recompensa.mean().round(3).to_string() + "\n\n")
    fig_grade(t)
    return t


def fig_grade(t: pd.DataFrame):
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True)
    vmin, vmax = t.recompensa.min(), t.recompensa.max()
    for i, alg in enumerate(("Q-learning", "SARSA")):
        for j, e in enumerate(EPS_GRADE):
            ax = axs[i, j]
            s = t[(t.algoritmo == alg) & np.isclose(t.epsilon, e)]
            M = np.full((5, 5), np.nan)
            G = np.zeros((5, 5), int)
            for _, l in s.iterrows():
                ia = NIVEIS_GRADE.index(round(l.alfa, 2))
                ig = NIVEIS_GRADE.index(round(l.gama, 2))
                M[ia, ig], G[ia, ig] = l.recompensa, l.grupo_scott_knott
            ax.imshow(M, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
            for ia in range(5):
                for ig in range(5):
                    ax.text(ig, ia, f"{M[ia, ig]:.1f}", ha="center", va="center", fontsize=5.5,
                            color="white" if M[ia, ig] > vmin + 0.7 * (vmax - vmin) else TEXTO,
                            fontweight="bold" if G[ia, ig] == 1 else "normal")
            ax.set_xticks(range(5), [str(x) for x in NIVEIS_GRADE], fontsize=6)
            ax.set_yticks(range(5), [str(x) for x in NIVEIS_GRADE], fontsize=6)
            ax.tick_params(length=0, colors=TEXTO2)
            ax.set_title(f"{alg}, ε = {e}", fontsize=7, color=TEXTO)
            if i == 1:
                ax.set_xlabel("γ (desconto)", fontsize=7)
            if j == 0:
                ax.set_ylabel("α inicial", fontsize=7)
    fig.suptitle("Recompensa média por mensagem no teste (negrito = grupo 1 de Scott–Knott)",
                 fontsize=8, color=TEXTO)
    fig.tight_layout()
    salvar_fig(fig, "grade_fatorial")


# ---------------------------------------------------------------- principal
def main(sufixo: str = ""):
    d = pd.read_csv(RES / f"resultados_brutos{sufixo}.csv")
    comp = RES / "resultados_brutos_complemento.csv"
    if not sufixo and comp.exists():   # rodada complementar substitui as configurações que refez
        c = pd.read_csv(comp)
        d = pd.concat([d[~d.config.isin(c.config.unique())], c], ignore_index=True)
    # Cenário substituído pelo moderador com erro simulado (os rótulos da segunda anotadora
    # não são usados); as linhas antigas ficam no arquivo bruto, fora da análise.
    d = d[d.config != "revisor_anotadora2"]
    cols = list(MEDIDAS)

    # 1) Tabela principal
    salvar_tabela(media_dp(d[d.config == "principal"], cols), "tabela_principal",
                  "Configuração principal (média ± desvio entre 30 sementes)")

    # 2) Testes pareados (Wilcoxon exato, t corrigido, Holm, IC, efeito) e Friedman
    cmp = comparacoes(d)
    cmp.to_csv(RES / "testes_pareados.csv", index=False)

    # 2b) Comparação com o acaso e com não moderar (principal)
    base = cmp[(cmp.config == "principal") & cmp.b.isin(["aleatoria", "publicar_tudo"])]
    base = base[base.medida == "recompensa_por_msg"]
    t = pd.DataFrame({
        "método": [NOMES[a] for a in base.a], "contra": [NOMES[b] for b in base.b],
        "diferença [IC 95%]": [f"{r.dif:+.1f} [{r.ic95_inf:+.1f}; {r.ic95_sup:+.1f}]"
                               for r in base.itertuples()],
        "vitórias em 30": base.vitorias.to_numpy(),
        "p (Holm)": [f"{p:.1g}" for p in base.p_holm]}).set_index("método")
    salvar_tabela(t, "tabela_contra_acaso",
                  "Comparação com o acaso e com não moderar (configuração principal)")

    # 2c) Aprendizado por reforço × bandido contextual, por cenário
    lin = []
    for c, rot in CENARIOS_FUTURO:
        sub = d[d.config == c]
        if sub.empty:
            continue
        medias = sub.groupby("metodo").recompensa_por_msg.mean()
        l = {"cenário": rot.replace("\n", " ")}
        for m in ("q_learning", "sarsa", "q_learning_g0", "bandido_ucb", "bandido_sem_fila",
                  "regra_retencao"):
            l[NOMES[m]] = f"{medias[m]:.2f}" if m in medias else "—"
        for a in ("q_learning", "sarsa"):
            for b in ("bandido_ucb", "bandido_sem_fila"):
                x = cmp[(cmp.config == c) & (cmp.medida == "recompensa_por_msg")
                        & (cmp.a == a) & (cmp.b == b)]
                if not x.empty:
                    x = x.iloc[0]
                    l[f"{NOMES[a]} − {NOMES[b]}"] = (
                        f"{x.dif:+.2f} [{x.ic95_inf:+.2f}; {x.ic95_sup:+.2f}] "
                        f"p={x.p_holm:.2g} ({x.vitorias}/30)")
        lin.append(l)
    salvar_tabela(pd.DataFrame(lin).set_index("cenário"), "tabela_rl_vs_bandido",
                  "Recompensa por mensagem: aprendizado por reforço × bandidos contextuais "
                  "(diferença média [IC 95%], p de Wilcoxon com Holm, vitórias em 30 sementes)")

    # 2d) Comparações citadas no artigo e legítimas retidas
    tabela_comparacoes(cmp)
    cfgs_todas = pd.read_csv(RES / f"configuracoes{sufixo}.csv")
    if not sufixo and (RES / "configuracoes_complemento.csv").exists():
        cfgs_todas = pd.concat([cfgs_todas, pd.read_csv(RES / "configuracoes_complemento.csv")])
    cfgs_todas = cfgs_todas.drop_duplicates("nome", keep="last").set_index("nome")
    lr = legitimas_retidas(d, cfgs_todas)
    salvar_tabela(lr.round(4), "tabela_legitimas_retidas",
                  "Legítimas retidas: fração das legítimas que vai à fila, fração das retidas "
                  "que é legítima e espera média (moderador perfeito, expirada oculta)")

    # 3) Esquemas de recompensa
    esq = d[d.config.isin(["principal", "esquema_R0_parte1", "esquema_R1x01_escala",
                           "esquema_R2_branda", "esquema_R3_extrema"])
            & d.metodo.isin(["q_learning", "sarsa", "bandido_ucb", "regra_retencao"])]
    t = esq.groupby(["config", "metodo"])[["f1", "rev_explicita", "rev_codificada",
                                          "legit_removidas", "frac_retida", "frac_bloqueada",
                                          "recompensa_por_msg"]].mean()
    salvar_tabela(t.round(3).rename(columns=MEDIDAS), "tabela_esquemas",
                  "Esquemas de recompensa (médias de 30 sementes)")
    a = d[d.config == "principal"].set_index(["semente", "metodo"])
    b = d[d.config == "esquema_R1x01_escala"].set_index(["semente", "metodo"])
    comuns = a.index.intersection(b.index)
    dif = (a.loc[comuns, ["f1", "frac_retida", "frac_bloqueada"]]
           - b.loc[comuns, ["f1", "frac_retida", "frac_bloqueada"]]).abs()
    with open(RES / "invariancia_escala.txt", "w", encoding="utf-8") as f:
        f.write("Diferença absoluta entre R1 e R1×0,1 (mesmas sementes)\n")
        f.write(dif.groupby(level="metodo").agg(["mean", "max"]).to_string())

    # 3b) Cenário com bloqueio automático (3 ações)
    cen = d[d.config.isin(["principal", "tres_acoes", "esquema_R0_parte1", "tres_acoes_R0",
                           "esquema_R3_extrema", "tres_acoes_R3", "revisor_observado",
                           "tres_acoes_observado"])
            & d.metodo.isin(["q_learning", "sarsa", "bandido_ucb", "bandido_sem_fila",
                             "regra_retencao", "limite_ajustado", "lista_termos",
                             "lista_bloqueia"])]
    t = cen.groupby(["config", "metodo"])[["f1", "rev_explicita", "rev_codificada",
                                          "legit_removidas", "frac_retida", "frac_bloqueada",
                                          "recompensa_por_msg"]].mean()
    salvar_tabela(t.round(3).rename(columns=MEDIDAS), "tabela_cenario_bloqueio",
                  "Modelo do YouTube (2 ações) × cenário com bloqueio automático (3 ações)")

    # 4) Análises de sensibilidade
    sens = ["principal", "revisor_erro", "revisor_observado", "sem_catalogo",
            "nota_detoxify", "nota_hatebr", "nota_qwen_com_catalogo", "capacidade_5pct",
            "capacidade_20pct", "prazo_50", "prazo_200", "custo_por_passo",
            "custo_por_passo_g0.99", "expira_publica", "expira_publica_apertada",
            "treino_10000", "alfa_fixo_0.1"]
    s = d[d.config.isin(sens) & d.metodo.isin(list(AGENTES) + ["regra_retencao",
                                                               "limite_ajustado",
                                                               "lista_termos"])]
    t = s.groupby(["config", "metodo"])[["f1", "rev_explicita", "rev_codificada",
                                        "legit_removidas", "frac_retida", "frac_expirada",
                                        "fila_media", "recompensa_por_msg"]].mean()
    t = t.reindex(sens, level=0)
    salvar_tabela(t.round(3).rename(columns=MEDIDAS), "tabela_sensibilidade",
                  "Análises de sensibilidade (médias de 30 sementes)")

    # 4b) Recomendação por rankings (metaaprendizado) e experimento fatorial
    cfgs = pd.read_csv(RES / f"configuracoes{sufixo}.csv")
    if not sufixo and (RES / "configuracoes_complemento.csv").exists():
        cfgs = pd.concat([cfgs, pd.read_csv(RES / "configuracoes_complemento.csv")])
    cfgs = cfgs.drop_duplicates("nome", keep="last").set_index("nome")
    tab, P, G, geral = ranking_cenarios(d, cfgs)
    salvar_tabela(tab.drop(columns="_topo"), "tabela_ranking_cenarios",
                  "Melhor método e grupo 1 de Scott–Knott em cada cenário (recompensa)")
    G.rename(columns=NOMES_RANK).to_csv(RES / "tabela_grupos_scott_knott.csv")
    salvar_tabela(geral.round(2), "tabela_ranking_geral",
                  "Ranking médio dos métodos sobre os cenários (1 = melhor)")
    fig_ranking(P, tab)
    _, _, _, geral7 = ranking_cenarios(d, cfgs, METODOS_ARTIGO)
    salvar_tabela(geral7.round(2), "tabela_ranking_artigo",
                  "Ranking médio dos sete métodos do artigo sobre os cenários (1 = melhor)")
    analise_grade(d)

    # 4c) A retenção resolve a baixa precisão? (remover × reter tudo × escolher)
    salvar_tabela(tabela_retencao_precisao(d).round(3), "tabela_retencao_precisao",
                  "Remover o que o detector marca, reter tudo o que ele marca ou escolher o que "
                  "reter (médias de 30 sementes no teste; legítimas removidas = fração das "
                  "legítimas)")

    # 5) Figuras
    curvas = np.load(RES / f"curvas{sufixo}.npz")
    fig_curvas(curvas)
    fig_esquemas(d)
    fig_politica(pd.read_csv(RES / f"politicas{sufixo}.csv"))
    fig_parametros(d)
    fig_rl_vs_bandido(cmp)
    print("Análise concluída:", sorted(x.name for x in RES.glob("*.md")),
          sorted(x.name for x in FIG.glob("*.png")))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "")
