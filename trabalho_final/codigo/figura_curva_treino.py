"""Curva de treino do cenário principal: Q-learning, SARSA e bandido (γ = 0).

Mostra a perda por mensagem (a recompensa com o sinal trocado; quanto menor, melhor) ao longo
dos 3.000 episódios de treino, média das 30 sementes. A média móvel é centrada e tem até 50
episódios: no início a janela cresce com o episódio, para a curva começar no episódio 1 sem
salto, e no fim a curva para onde a janela inteira ainda cabe. O eixo dos episódios é
logarítmico, para mostrar a queda inicial.

Lê resultados/curvas.npz (gerado por experimento.py) e grava duas versões:
  artigo_latex/figuras/curva_treino.pdf    largura de uma coluna do artigo
  slides_latex/curvas_treino_slides.pdf    versão dos slides (apoio 21)

Uso: python codigo/figura_curva_treino.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ambiente import Config

RAIZ = Path(__file__).resolve().parent.parent
CURVAS = RAIZ / "resultados" / "curvas.npz"
FIG = RAIZ / "artigo_latex" / "figuras"
SLIDES = RAIZ / "slides_latex"

METODOS = ["q_learning", "sarsa", "q_learning_g0"]
COR = {"q_learning": "#257de0", "sarsa": "#f47230", "q_learning_g0": "#00b894"}
NOMES = {"q_learning": "Q-learning", "sarsa": "SARSA", "q_learning_g0": "Bandido (γ = 0)"}
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"
JANELA = 50
MSG_POR_EPISODIO = Config.tam_episodio


def curva_suavizada(bruta):
    """Perda por mensagem, média entre sementes, com a média móvel descrita acima."""
    c = -bruta / MSG_POR_EPISODIO                      # sementes × episódios
    acum = np.concatenate([np.zeros((len(c), 1)), np.cumsum(c, axis=1)], axis=1)
    T = c.shape[1]
    t = np.arange(1, T - JANELA // 2 + 1)
    h = np.minimum(JANELA // 2, (t - 1) // 2)
    suav = (acum[:, t + h] - acum[:, t - h - 1]) / (2 * h + 1)
    return t, suav.mean(axis=0)


def desenhar(tamanho, fonte, rotulo_y, destinos):
    d = np.load(CURVAS)
    fig, ax = plt.subplots(figsize=tamanho)
    for met in METODOS:
        x, m = curva_suavizada(d[f"principal__{met}"])
        ax.plot(x, m, color=COR[met], linewidth=1.4, label=NOMES[met])
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, labelsize=fonte - 0.5)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000, 3000], ["1", "10", "100", "1.000", "3.000"])
    ax.set_yticks([15, 20, 25, 30])
    ax.set_ylim(12, 32)
    ax.set_xlabel("Episódio de treino (200 mensagens cada)", fontsize=fonte, color=TEXTO)
    ax.set_ylabel(rotulo_y + "\n(média móvel de até 50 episódios)", fontsize=fonte, color=TEXTO)
    ax.legend(fontsize=fonte - 0.5, frameon=False, labelcolor=TEXTO, loc="upper right")
    for destino in destinos:
        fig.savefig(destino, bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar((3.5, 2.2), 7.5, "Perda por mensagem", [FIG / "curva_treino.pdf"])
    # nos slides, "pontos" no lugar de "recompensa", como no resto da apresentação
    desenhar((5.6, 2.7), 8.5, "Pontos perdidos por mensagem", [SLIDES / "curvas_treino_slides.pdf"])
