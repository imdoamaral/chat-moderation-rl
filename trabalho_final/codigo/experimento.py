"""Roda todas as configurações do experimento com várias sementes.

Uso (a partir de trabalho_final/codigo):
    python experimento.py            # completo, 30 sementes
    python experimento.py --rapido   # teste com 3 sementes e menos episódios

Saídas em trabalho_final/resultados/:
    resultados_brutos.csv  uma linha por configuração × semente × método
    curvas.npz             recompensa por episódio no treino (média e desvio entre sementes)
    politicas.csv          ação aprendida em cada estado (configuração principal)
"""
import argparse
import time
from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from agentes import (acao_intervencao, ajustar_limite, ajustar_retencao,
                     AGENTES, politica_aleatoria, politica_limite, politica_lista,
                     politica_publicar_tudo,
                     politica_lista_bloqueia, politica_q,
                     politica_retencao, treinar)
from ambiente import (METODOS_2, METODOS_3, N_FAIXAS, N_NIVEIS_FILA, RAIZ, Config,
                      carregar_dados, dividir, preparar, simular_fluxo)

SAIDA = RAIZ / "resultados"
# Semente estável por método (hash() de texto muda a cada execução do Python).
# A ordem é fixa: métodos novos entram no fim, para não mudar os sorteios dos antigos.
METODOS_ID = {m: i for i, m in enumerate((
    "q_learning", "sarsa", "q_learning_g0", "aleatoria", "limite_05", "limite_ajustado",
    "regra_retencao", "lista_termos", "lista_bloqueia",
    "bandido_ucb", "bandido_sem_fila", "publicar_tudo"))}


def configuracoes() -> list[Config]:
    p = Config()
    cfgs = [p]
    for esq in ("R0_parte1", "R1x01_escala", "R2_branda", "R3_extrema"):
        cfgs.append(replace(p, nome=f"esquema_{esq}", esquema=esq))
    cfgs.append(replace(p, nome="revisor_erro", revisor="erro"))
    cfgs.append(replace(p, nome="revisor_observado", revisor="observado"))
    cfgs.append(replace(p, nome="sem_catalogo", usa_catalogo=False))
    cfgs.append(replace(p, nome="catalogo_inicial", coluna_termo="termo_sementes"))
    cfgs.append(replace(p, nome="nota_detoxify", nota="nota_detoxify"))
    cfgs.append(replace(p, nome="nota_hatebr", nota="nota_hatebr"))
    cfgs.append(replace(p, nome="nota_qwen_com_catalogo", nota="nota_qwen_com_catalogo"))
    cfgs.append(replace(p, nome="capacidade_5pct", intervalo_revisao=20))
    cfgs.append(replace(p, nome="capacidade_20pct", intervalo_revisao=5))
    cfgs.append(replace(p, nome="prazo_50", prazo=50))
    cfgs.append(replace(p, nome="prazo_200", prazo=200))
    # Cenário de comparação: a máquina também pode bloquear (3 ações).
    for esq, nome in (("R1_base", "tres_acoes"), ("R0_parte1", "tres_acoes_R0"),
                      ("R3_extrema", "tres_acoes_R3")):
        cfgs.append(replace(p, nome=nome, n_acoes=3, esquema=esq, metodos=METODOS_3))
    cfgs.append(replace(p, nome="tres_acoes_observado", n_acoes=3, revisor="observado",
                        metodos=METODOS_3))
    # Quanto a decisão de agora pesa no futuro (aprendizado por reforço x bandido):
    # custo da fila sentido aos poucos, sem saber o ritmo do moderador.
    cfgs.append(replace(p, nome="custo_por_passo", custo_fila="por_passo"))
    cfgs.append(replace(p, nome="custo_por_passo_g0.99", custo_fila="por_passo", gama=0.99))
    # Plataforma que publica a retida não revista: encher a fila deixa passar tóxicas futuras.
    cfgs.append(replace(p, nome="expira_publica", expira="publica"))
    cfgs.append(replace(p, nome="expira_publica_apertada", expira="publica",
                        intervalo_revisao=20, prazo=50))
    # Treino 3,3 vezes mais longo: quanto cada agente melhora com mais experiência.
    cfgs.append(replace(p, nome="treino_10000", n_episodios=10000,
                        metodos=AGENTES + ("regra_retencao",)))
    cfgs.append(replace(p, nome="alfa_fixo_0.1", alfa=0.1, alfa_decai=False,
                        metodos=("q_learning", "sarsa", "q_learning_g0")))
    # Taxa de aprendizado da aula 5: 1/(1 + visitas).
    cfgs.append(replace(p, nome="alfa_aula", alfa=1.0, expoente_alfa=1.0,
                        metodos=("q_learning", "sarsa", "q_learning_g0")))
    # Experimento fatorial completo (aula 6, slide 33; Ottoni et al., 2020 e 2022):
    # alfa inicial e gama em cinco níveis, epsilon em três.
    niveis = (0.01, 0.30, 0.50, 0.75, 0.99)
    for a in niveis:
        for g in niveis:
            for e in (0.01, 0.05, 0.10):
                cfgs.append(replace(p, nome=f"grade_a{a}_g{g}_e{e}", alfa=a, gama=g,
                                    epsilon=e, metodos=("q_learning", "sarsa")))
    for a in (0.1, 0.5, 1.0):
        for g in (0.5, 0.9, 0.99):
            if (a, g) == (p.alfa, p.gama):
                continue
            cfgs.append(replace(p, nome=f"param_a{a}_g{g}", alfa=a, gama=g,
                                metodos=("q_learning", "sarsa")))
    return cfgs


def rodar(args):
    cfg, semente = args
    rng = np.random.default_rng(semente)          # mesma semente => mesma divisão e sorteios
    dados = carregar_dados()
    treino_df, teste_df = dividir(dados, cfg.frac_teste, rng)
    tr, te = preparar(treino_df, cfg), preparar(teste_df, cfg)
    ordens = [rng.permutation(len(te.nota)) for _ in range(cfg.n_passadas_teste)]

    linhas, curvas, politicas = [], {}, {}
    for metodo in cfg.metodos:
        rng_m = np.random.default_rng([semente, METODOS_ID[metodo]])
        extra = {}
        if metodo in AGENTES:
            Q, curva = treinar(metodo, tr, cfg, rng_m)
            pol = politica_q(Q, te)
            curvas[metodo] = curva
            politicas[metodo] = Q.argmax(axis=1)
        elif metodo == "aleatoria":
            pol = politica_aleatoria(rng_m, cfg.n_acoes)
        elif metodo == "publicar_tudo":
            pol = politica_publicar_tudo()
        elif metodo == "limite_05":
            pol = politica_limite(te, 0.5, acao_intervencao(cfg))
        elif metodo == "limite_ajustado":
            t = ajustar_limite(tr, cfg, rng_m)
            pol, extra = politica_limite(te, t, acao_intervencao(cfg)), {"t_alto": t}
        elif metodo == "lista_termos":
            pol = politica_lista(te)
        elif metodo == "lista_bloqueia":
            pol = politica_lista_bloqueia(te)
        elif metodo == "regra_retencao":
            tb, ta = ajustar_retencao(tr, cfg, rng_m)
            pol = politica_retencao(te, tb, ta, cfg.usa_catalogo)
            extra = {"t_baixo": tb, "t_alto": ta}
        medidas = [simular_fluxo(te, o, pol, cfg) for o in ordens]
        media = pd.DataFrame(medidas).mean().to_dict()
        linhas.append({"config": cfg.nome, "semente": semente, "metodo": metodo,
                       **media, **extra})
    return cfg.nome, semente, linhas, curvas, politicas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--sementes", type=int, default=30)
    ap.add_argument("--processos", type=int, default=10)
    ap.add_argument("--sufixo", default="_complemento",
                    help="sufixo dos arquivos de saída quando se usa --so")
    ap.add_argument("--so", default=None,
                    help="rodar só configurações cujo nome contém um destes textos (separados por vírgula); "
                         "a saída recebe o sufixo _complemento")
    a = ap.parse_args()

    cfgs = configuracoes()
    n_sem = a.sementes
    if a.rapido:
        cfgs = [c for c in cfgs if c.nome in ("principal", "tres_acoes", "tres_acoes_R0",
                                              "esquema_R1x01_escala")]
        n_sem = 3
    if a.so:
        cfgs = [c for c in cfgs if any(x in c.nome for x in a.so.split(","))]
    tarefas = [(c, s) for c in cfgs for s in range(n_sem)]
    print(f"{len(cfgs)} configurações × {n_sem} sementes = {len(tarefas)} tarefas")

    t0 = time.time()
    linhas, curvas, politicas = [], {}, []
    with Pool(a.processos) as pool:
        for i, (nome, sem, ls, cv, pl) in enumerate(pool.imap_unordered(rodar, tarefas), 1):
            linhas += ls
            for met, curva in cv.items():
                curvas.setdefault((nome, met), []).append(curva)
            if nome in ("principal", "tres_acoes"):
                for met, acoes in pl.items():
                    politicas.append(pd.DataFrame({"config": nome, "semente": sem, "metodo": met,
                                                   "estado": np.arange(len(acoes)),
                                                   "acao": acoes}))
            if i % 20 == 0 or i == len(tarefas):
                print(f"  {i}/{len(tarefas)} ({time.time() - t0:.0f} s)", flush=True)

    SAIDA.mkdir(exist_ok=True)
    sufixo = "_rapido" if a.rapido else ("" if not a.so else a.sufixo)
    pd.DataFrame(linhas).to_csv(SAIDA / f"resultados_brutos{sufixo}.csv", index=False)
    np.savez_compressed(
        SAIDA / f"curvas{sufixo}.npz",
        **{f"{n}__{m}": np.array(v) for (n, m), v in curvas.items()})
    if politicas:
        pol = pd.concat(politicas)
        e = pol.estado.to_numpy()
        pol["faixa"] = e // (2 * N_NIVEIS_FILA)
        pol["termo"] = (e // N_NIVEIS_FILA) % 2
        pol["nivel_fila"] = e % N_NIVEIS_FILA
        pol.to_csv(SAIDA / f"politicas{sufixo}.csv", index=False)
    pd.DataFrame([asdict(c) for c in cfgs]).to_csv(SAIDA / f"configuracoes{sufixo}.csv", index=False)
    print(f"Fim em {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
