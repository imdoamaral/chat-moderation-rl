"""Ambiente de moderação de chat ao vivo com fila de revisão humana.

Modelo principal (como o filtro padrão do YouTube): a máquina nunca remove nada.
A cada mensagem ela escolhe entre
    0 = publicar  e  1 = reter (a mensagem fica oculta e vai para a fila do moderador).
O moderador humano decide se a mensagem retida é liberada ou removida. Se ele não
chegar a ela dentro do prazo, a mensagem nunca aparece no chat (é como ignorar).
Cenário de comparação ("e se a máquina pudesse remover?"): ação extra 2 = bloquear.

Estado (tabela discreta, 50 estados):
    - faixa da nota do detector: 5 faixas de mesmo tamanho em [0, 1]
      (mesma discretização de Lykouris e Weng, 2024);
    - presença de termo do catálogo (0/1), ou sempre 0 na variante sem catálogo;
    - nível da fila: 0 | 1-2 | 3-5 | 6-10 | 11 ou mais.

Moderador simulado: revê uma mensagem a cada `intervalo_revisao` passos, por ordem
de chegada (capacidade = 1/intervalo da vazão do chat). Três perfis de veredito:
    perfeito    rótulo definitivo;
    erro        erra uma fração fixa das revisões (TAXA_ERRO_REVISOR), invertendo o
                rótulo definitivo; as mensagens erradas são sorteadas uma vez, com
                semente fixa, e são as mesmas em todas as repetições;
    observado   comportamento observado pelo autor como moderador desses canais:
                aprova legítimas, ignora explícitas (ficam ocultas) e aprova
                codificadas (tolera o código). Mistas são tratadas como explícitas.
Uma mensagem retida cuja revisão cairia depois de `prazo` passos expira: o moderador
não chega a ela, ela não ocupa a fila e nunca é publicada.

Recompensa: tabela por desfecho final da mensagem. Reter tem ainda um custo de
espera = `fila` × (passos até a revisão), cobrado no momento da retenção. A soma é a
mesma de cobrar "por mensagem na fila a cada passo", mas o custo passa a depender do
tamanho atual da fila, que está no estado; cobrado aos poucos, ele ficaria além do
horizonte do fator de desconto. Ver ESQUEMAS.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados" / "dados_experimento.csv"
TAXA_ERRO_REVISOR = 0.10        # fração das revisões em que o perfil "erro" se engana
SEMENTE_ERRO_REVISOR = 20261211

PUBLICAR, RETER, BLOQUEAR = 0, 1, 2
N_FAIXAS = 5
LIMITES_FILA = np.array([1, 3, 6, 11])          # níveis: 0 | 1-2 | 3-5 | 6-10 | 11+
N_NIVEIS_FILA = len(LIMITES_FILA) + 1
N_ESTADOS = N_FAIXAS * 2 * N_NIVEIS_FILA
NIVEL_FILA = np.digitize(np.arange(5000), LIMITES_FILA)   # tabela: tamanho -> nível

# Pontos por desfecho. Chaves:
#   pub_leg   legítima publicada            ret_leg  legítima retida e liberada pelo moderador
#   blq_leg   legítima que nunca aparece (bloqueada, removida pelo moderador ou expirada)
#   rem_tox   tóxica que nunca aparece (bloqueada, removida pelo moderador ou expirada)
#   pub_exp   tóxica explícita publicada    pub_cod  tóxica codificada ou mista publicada
#   fila      custo por passo de espera de uma mensagem retida
ESQUEMAS = {
    # Valores da Parte 1. No cenário com bloqueio, reter e bloquear valem o mesmo e
    # reter ainda paga fila -> reter é uma decisão dominada (Elkan, 2001).
    "R0_parte1": dict(pub_leg=1, ret_leg=-3, blq_leg=-3, rem_tox=2,
                      pub_exp=-5, pub_cod=-10, fila=-0.1),
    # Escala principal; reter uma legítima custa muito menos que perdê-la.
    "R1_base": dict(pub_leg=1, ret_leg=-10, blq_leg=-100, rem_tox=100,
                    pub_exp=-500, pub_cod=-1000, fila=-1),
    # R1 multiplicado por 0,1: mesma proporção, escala 10 vezes menor.
    "R1x01_escala": dict(pub_leg=0.1, ret_leg=-1, blq_leg=-10, rem_tox=10,
                         pub_exp=-50, pub_cod=-100, fila=-0.1),
    # Proporção branda: publicar tóxica custa pouco mais que perder uma legítima.
    "R2_branda": dict(pub_leg=1, ret_leg=-10, blq_leg=-100, rem_tox=100,
                      pub_exp=-100, pub_cod=-200, fila=-1),
    # Proporção extrema: publicar tóxica custa 10 vezes mais que em R1.
    "R3_extrema": dict(pub_leg=1, ret_leg=-10, blq_leg=-100, rem_tox=100,
                       pub_exp=-5000, pub_cod=-10000, fila=-1),
}

_APRENDEM = ("q_learning", "sarsa", "q_learning_g0", "bandido_ucb", "bandido_sem_fila")
_TRIVIAIS = ("aleatoria", "publicar_tudo")
METODOS_2 = _APRENDEM + _TRIVIAIS + ("limite_05", "limite_ajustado", "regra_retencao",
                                     "lista_termos")
METODOS_3 = _APRENDEM + _TRIVIAIS + ("limite_05", "limite_ajustado", "regra_retencao",
                                     "lista_bloqueia")


@dataclass
class Config:
    nome: str = "principal"
    n_acoes: int = 2                   # 2 = publicar/reter (YouTube); 3 = com bloqueio automático
    esquema: str = "R1_base"
    nota: str = "nota_bertweetbr"
    usa_catalogo: bool = True
    # Coluna do indicador de termo: "termo_catalogo" (catálogo final, 7 entradas) ou
    # "termo_sementes" (catálogo inicial, 2 termos definidos antes da amostra).
    coluna_termo: str = "termo_catalogo"
    revisor: str = "perfeito"          # "perfeito" | "erro" | "observado"
    intervalo_revisao: int = 10        # 1 revisão a cada 10 mensagens = 10% da vazão
    prazo: int = 100                   # passos (mensagens) até a retida expirar
    # Quando o agente sente o custo da fila durante o treino:
    #   "na_retencao"  tudo de uma vez ao reter (exige saber o ritmo do moderador);
    #   "por_passo"    um pouco a cada passo, conforme a fila existe (como na realidade).
    # A soma é a mesma; a avaliação no teste é idêntica nos dois casos.
    custo_fila: str = "na_retencao"
    # O que acontece com a retida que o moderador não revê a tempo:
    #   "oculta"   nunca aparece (YouTube: ignorar = manter oculta);
    #   "publica"  é liberada no chat (plataforma que prefere não silenciar).
    expira: str = "oculta"
    alfa: float = 0.5
    # Taxa de aprendizado de cada par (estado, ação) cai com as visitas: alfa / n^0.6
    # (soma infinita, soma dos quadrados finita; Watkins e Dayan, 1992).
    alfa_decai: bool = True
    # Expoente da queda. Com alfa = 1 e expoente 1, a taxa é 1/(1 + visitas anteriores),
    # a forma apresentada na aula 5 da disciplina.
    expoente_alfa: float = 0.6
    gama: float = 0.9
    epsilon: float = 0.1
    n_episodios: int = 3000
    tam_episodio: int = 200
    frac_teste: float = 0.3
    n_passadas_teste: int = 5
    metodos: tuple = field(default_factory=lambda: METODOS_2)


def carregar_dados() -> pd.DataFrame:
    d = pd.read_csv(DADOS)
    d["codificada"] = d.tipo.isin(["codificado", "misto"]).astype(int)
    d["explicita"] = (d.tipo == "explicito").astype(int)
    # Sorteio fixo de quais mensagens o moderador com erro julga errado (perfil "erro").
    d["u_revisor"] = np.random.default_rng(SEMENTE_ERRO_REVISOR).random(len(d))
    return d


def dividir(d: pd.DataFrame, frac_teste: float, rng: np.random.Generator):
    """Divisão estratificada por tipo (legítima / explícita / codificada+mista)."""
    estrato = np.where(d.codificada == 1, 2, np.where(d.explicita == 1, 1, 0))
    teste = np.zeros(len(d), dtype=bool)
    for e in np.unique(estrato):
        idx = np.flatnonzero(estrato == e)
        n_t = int(round(len(idx) * frac_teste))
        teste[rng.choice(idx, n_t, replace=False)] = True
    return d[~teste].reset_index(drop=True), d[teste].reset_index(drop=True)


@dataclass
class Conjunto:
    """Arrays pré-calculados de um conjunto de mensagens (treino ou teste)."""
    nota: np.ndarray
    estado_base: np.ndarray      # índice do estado sem o nível da fila
    recompensa: np.ndarray       # (n, 3) pontos do desfecho de cada ação, sem custo de espera
    removida_se: np.ndarray      # (n, 3) 1 se a mensagem acaba sem aparecer no chat
    recompensa_expira: np.ndarray  # pontos se a retida expirar (nunca aparece)
    toxica: np.ndarray
    codificada: np.ndarray
    explicita: np.ndarray
    termo: np.ndarray
    custo_fila: float


def preparar(d: pd.DataFrame, cfg: Config) -> Conjunto:
    esq = ESQUEMAS[cfg.esquema]
    nota = d[cfg.nota].to_numpy(float)
    faixa = np.minimum((nota * N_FAIXAS).astype(int), N_FAIXAS - 1)
    termo_msg = d[cfg.coluna_termo].to_numpy(int)
    termo = termo_msg if cfg.usa_catalogo else np.zeros(len(d), int)
    estado_base = (faixa * 2 + termo) * N_NIVEIS_FILA

    tox = d.toxica.to_numpy(int)
    cod = d.codificada.to_numpy(int)
    if cfg.revisor == "perfeito":
        veredito = tox
    elif cfg.revisor == "erro":
        veredito = np.where(d.u_revisor.to_numpy() < TAXA_ERRO_REVISOR, 1 - tox, tox)
    elif cfg.revisor == "observado":
        # 1 = a mensagem fica oculta (removida ou ignorada); 0 = o moderador aprova.
        veredito = d.tipo.isin(["explicito", "misto"]).to_numpy(int)
    else:
        raise ValueError(cfg.revisor)

    pub_tox = np.where(cod == 1, esq["pub_cod"], esq["pub_exp"])
    nunca_aparece = np.where(tox == 1, esq["rem_tox"], esq["blq_leg"])
    r_pub = np.where(tox == 1, pub_tox, esq["pub_leg"])
    # Reter: o desfecho é o veredito do moderador.
    r_ret = np.where(tox == 1,
                     np.where(veredito == 1, esq["rem_tox"], pub_tox),
                     np.where(veredito == 1, esq["blq_leg"], esq["ret_leg"]))
    recompensa = np.stack([r_pub, r_ret, nunca_aparece], axis=1).astype(float)
    removida = np.stack([np.zeros_like(tox), veredito, np.ones_like(tox)], axis=1)
    expira_r = r_pub if cfg.expira == "publica" else nunca_aparece
    return Conjunto(nota, estado_base, recompensa, removida, expira_r.astype(float),
                    tox, cod, d.explicita.to_numpy(int), termo_msg,
                    float(esq["fila"]))


def espera(t: int, fila_antes: int, intervalo: int) -> int:
    """Passos até a revisão de uma mensagem retida no passo t com `fila_antes` à frente.

    O moderador atende nos passos t com t % intervalo == intervalo - 1, por ordem de chegada.
    """
    proximo = t + (intervalo - 1 - t % intervalo)
    return proximo + fila_antes * intervalo - t


def simular_fluxo(c: Conjunto, ordem: np.ndarray, escolher, cfg: Config) -> dict:
    """Passa as mensagens em `ordem` pelo sistema com fila e devolve as medidas.

    `escolher(m, fila)` devolve a ação para a mensagem m com a fila de tamanho `fila`.
    Ao fim do fluxo, o moderador continua até esvaziar a fila (para medir a espera).
    """
    k, prazo = cfg.intervalo_revisao, cfg.prazo
    n = len(ordem)
    acao = np.empty(n, dtype=int)
    expirou = np.zeros(n, dtype=bool)
    fila = []                      # passos de chegada das retidas que serão revistas
    esperas, tamanhos = [], np.empty(n)
    recompensa = 0.0
    for t, m in enumerate(ordem):
        a = escolher(m, len(fila))
        acao[t] = a
        if a == RETER:
            w = espera(t, len(fila), k)
            if w > prazo:          # o moderador não chega a tempo: nunca aparece
                expirou[t] = True
                recompensa += c.recompensa_expira[m]
            else:
                recompensa += c.recompensa[m, a] + c.custo_fila * w
                fila.append(t)
        else:
            recompensa += c.recompensa[m, a]
        if t % k == k - 1 and fila:
            esperas.append(t - fila.pop(0))
        tamanhos[t] = len(fila)
    t = n
    while fila:                    # esvaziamento final (custo já cobrado na retenção)
        if t % k == k - 1:
            esperas.append(t - fila.pop(0))
        t += 1

    removida = np.where(expirou, int(cfg.expira == "oculta"), c.removida_se[ordem, acao])
    tox, cod, exp_ = c.toxica[ordem], c.codificada[ordem], c.explicita[ordem]
    vp = int((removida & tox).sum())
    fp = int((removida & (1 - tox)).sum())
    fn = int(((1 - removida) & tox).sum())
    prec = vp / (vp + fp) if vp + fp else 0.0
    rev = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * rev / (prec + rev) if prec + rev else 0.0
    return dict(
        f1=f1, precisao=prec, revocacao=rev,
        rev_explicita=(removida & exp_).sum() / max(exp_.sum(), 1),
        rev_codificada=(removida & cod).sum() / max(cod.sum(), 1),
        legit_removidas=fp / max((1 - tox).sum(), 1),
        frac_publicada=(acao == PUBLICAR).mean(),
        frac_retida=(acao == RETER).mean(),
        frac_bloqueada=(acao == BLOQUEAR).mean(),
        frac_expirada=expirou.mean(),
        fila_media=tamanhos.mean(), fila_max=tamanhos.max(),
        espera_media=float(np.mean(esperas)) if esperas else 0.0,
        recompensa_por_msg=recompensa / n,
    )
