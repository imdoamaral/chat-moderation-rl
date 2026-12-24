"""Q-learning e SARSA tabulares e as regras simples de comparação."""
import numpy as np

from ambiente import (BLOQUEAR, N_ESTADOS, N_NIVEIS_FILA, NIVEL_FILA, PUBLICAR, RETER,
                      Config, Conjunto, espera, simular_fluxo)


# Agentes que aprendem. Todos usam o mesmo ambiente, os mesmos episódios e os mesmos
# sorteios; mudam só (1) o que veem, (2) quanto olham para o futuro e (3) como exploram.
#   q_learning, sarsa   aprendizado por reforço: estado com fila, gama = cfg.gama.
#   q_learning_g0       bandido contextual ε-guloso: igual ao Q-learning, mas gama = 0.
#                       Sem o termo do futuro, a atualização só estima a recompensa
#                       imediata média de cada (contexto, ação) (Sutton e Barto, seção 2.9).
#   bandido_ucb         bandido contextual com limite superior de confiança (UCB1 de
#                       Auer et al., 2002, aplicado a cada contexto; é o LinUCB de Li et
#                       al., 2010, com variáveis indicadoras dos 50 estados).
#   bandido_sem_fila    bandido contextual ε-guloso que só vê a nota e o termo (10
#                       contextos), como nos usos industriais (Avadhanula et al., 2022;
#                       Morrier et al., 2025): não sabe o tamanho da fila.
AGENTES = ("q_learning", "sarsa", "q_learning_g0", "bandido_ucb", "bandido_sem_fila")


def treinar(alg: str, c: Conjunto, cfg: Config, rng: np.random.Generator):
    """Treina por episódios de `tam_episodio` mensagens sorteadas do treino.

    Devolve a tabela Q nos 50 estados (só as colunas das ações permitidas) e a
    recompensa total de cada episódio (com exploração).
    """
    gama = cfg.gama if alg in ("q_learning", "sarsa") else 0.0
    sarsa = alg == "sarsa"
    ucb = alg == "bandido_ucb"
    sem_fila = alg == "bandido_sem_fila"
    media_simples = alg in ("bandido_ucb", "bandido_sem_fila")   # passo 1/n
    n_ctx = N_ESTADOS // N_NIVEIS_FILA if sem_fila else N_ESTADOS
    por_passo = cfg.custo_fila == "por_passo"
    alfa, eps, k, prazo = cfg.alfa, cfg.epsilon, cfg.intervalo_revisao, cfg.prazo
    na = cfg.n_acoes
    Q = np.zeros((n_ctx, na))
    visitas = np.zeros((n_ctx, na))
    decai, expoente = cfg.alfa_decai, cfg.expoente_alfa
    R, R_exp, base, cf = c.recompensa, c.recompensa_expira, c.estado_base, c.custo_fila
    amplitude = float(R[:, :na].max() - min(R[:, :na].min(), R_exp.min()))   # escala do UCB
    n, T = len(base), cfg.tam_episodio
    curva = np.empty(cfg.n_episodios)

    def ctx(s):
        return s // N_NIVEIS_FILA if sem_fila else s

    def escolher(s, u, a_rand):
        x = ctx(s)
        if ucb:
            v = visitas[x]
            if v.min() == 0:
                return int(np.argmin(v))           # experimenta cada ação uma vez
            return int(np.argmax(Q[x] + amplitude * np.sqrt(2 * np.log(v.sum()) / v)))
        return a_rand if u < eps else int(np.argmax(Q[x]))

    for ep in range(cfg.n_episodios):
        msgs = rng.integers(0, n, T + 1)
        sorteio = rng.random(T + 1)
        a_rand = rng.integers(0, na, T + 1)
        fila, total = 0, 0.0
        s = base[msgs[0]]                      # fila vazia: nível 0
        a = escolher(s, sorteio[0], a_rand[0])
        for t in range(T):
            m = msgs[t]
            if a == RETER:
                w = espera(t, fila, k)
                if w > prazo:
                    r = R_exp[m]
                else:
                    r = R[m, a] + (0.0 if por_passo else cf * w)
                    fila += 1
            else:
                r = R[m, a]
            if t % k == k - 1 and fila:
                fila -= 1
            if por_passo:
                r += cf * fila                 # cada mensagem na fila custa a cada passo
            total += r
            s2 = base[msgs[t + 1]] + NIVEL_FILA[fila]
            a2 = escolher(s2, sorteio[t + 1], a_rand[t + 1])
            x = ctx(s)
            if t == T - 1 or gama == 0.0:
                alvo = r
            elif sarsa:
                alvo = r + gama * Q[s2, a2]
            else:
                alvo = r + gama * Q[s2].max()
            visitas[x, a] += 1
            if media_simples:
                Q[x, a] += (alvo - Q[x, a]) / visitas[x, a]
            elif decai:
                Q[x, a] += alfa / visitas[x, a] ** expoente * (alvo - Q[x, a])
            else:
                Q[x, a] += alfa * (alvo - Q[x, a])
            s, a = s2, a2
        curva[ep] = total
    if sem_fila:                               # mesma ação em todos os níveis da fila
        Q = np.repeat(Q, N_NIVEIS_FILA, axis=0)
    return Q, curva


def politica_q(Q: np.ndarray, c: Conjunto):
    base = c.estado_base
    return lambda m, fila: int(np.argmax(Q[base[m] + NIVEL_FILA[fila]]))


def acao_intervencao(cfg: Config) -> int:
    """Ação das regras quando a nota passa do limite: reter (2 ações) ou bloquear (3)."""
    return RETER if cfg.n_acoes == 2 else BLOQUEAR


def politica_limite(c: Conjunto, t: float, acao_alta: int):
    return lambda m, fila: acao_alta if c.nota[m] >= t else PUBLICAR


def politica_retencao(c: Conjunto, t_baixo: float, t_alto: float, usa_catalogo: bool):
    """Bloqueia acima de t_alto (só no cenário com bloqueio); retém se a nota passa de
    t_baixo ou se há termo do catálogo; senão publica."""
    def escolher(m, fila):
        if c.nota[m] >= t_alto:
            return BLOQUEAR
        if c.nota[m] >= t_baixo or (usa_catalogo and c.termo[m]):
            return RETER
        return PUBLICAR
    return escolher


def politica_lista(c: Conjunto):
    """Retém toda mensagem com termo do catálogo (como uma lista de palavras do canal)."""
    return lambda m, fila: RETER if c.termo[m] else PUBLICAR


def politica_lista_bloqueia(c: Conjunto):
    """Bloqueia toda mensagem com termo do catálogo, como as palavras bloqueadas do
    chat ao vivo do YouTube (que são bloqueadas direto, sem passar pelo moderador)."""
    return lambda m, fila: BLOQUEAR if c.termo[m] else PUBLICAR


def politica_publicar_tudo():
    """Nenhuma moderação automática (nível "Nenhum" do filtro do YouTube)."""
    return lambda m, fila: PUBLICAR


def politica_aleatoria(rng: np.random.Generator, n_acoes: int):
    return lambda m, fila: int(rng.integers(0, n_acoes))


GRADE = np.round(np.arange(0.1, 1.0, 0.1), 2)


def ajustar_limite(c: Conjunto, cfg: Config, rng: np.random.Generator) -> float:
    """Limite que maximiza a recompensa simulada (com fila) no treino."""
    ordem = rng.permutation(len(c.nota))
    acao_alta = acao_intervencao(cfg)
    melhor, t_best = -np.inf, 0.5
    for t in np.append(GRADE, 1.01):
        r = simular_fluxo(c, ordem, politica_limite(c, t, acao_alta), cfg)["recompensa_por_msg"]
        if r > melhor:
            melhor, t_best = r, t
    return float(t_best)


def ajustar_retencao(c: Conjunto, cfg: Config, rng: np.random.Generator):
    """(t_baixo, t_alto) que maximizam a recompensa simulada com fila no treino.
    Com 2 ações, t_alto fica fixo em 1,01 (nunca bloqueia)."""
    ordem = rng.permutation(len(c.nota))
    melhor, par = -np.inf, (0.5, 1.01)
    altos = np.append(GRADE, 1.01) if cfg.n_acoes == 3 else np.array([1.01])
    for t_alto in altos:
        for t_baixo in np.append(GRADE[GRADE < t_alto], 1.01):
            pol = politica_retencao(c, t_baixo, t_alto, cfg.usa_catalogo)
            r = simular_fluxo(c, ordem, pol, cfg)["recompensa_por_msg"]
            if r > melhor:
                melhor, par = r, (float(t_baixo), float(t_alto))
    return par
