"""Monta a tabela usada no experimento de aprendizado por reforço.

Junta, por idx_amostra, os arquivos do TCC (não versionados; pasta trabalho_final/dados/privado ou a
indicada na variável de ambiente DADOS_PRIVADOS):
- rótulo definitivo (israel_definitivo.csv);
- tipo de toxicidade revisado à mão (revisao_mecanismo.csv): explícito, codificado ou misto;
- notas dos três detectores (Detoxify, BERTweet.BR/ToLD-BR, BERTimbau/HateBR);
- notas do modelo de linguagem Qwen nas condições c1 (sem catálogo) e c2 (com catálogo);
- marcador de termo do catálogo: formas escritas e variantes visuais (emoji) do catálogo v1;

A saída NÃO contém texto, autor, canal nem horário das mensagens, e as notas dos detectores são
agrupadas em intervalos de 0,01 (função agrupar), para dificultar a identificação de uma mensagem.
Uso: python trabalho_final/codigo/preparar_dados.py   (a partir da raiz do projeto)
"""
from pathlib import Path
import os
import re

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
# Os dados do TCC ficam fora do repositório: DADOS_PRIVADOS aponta para a pasta deles.
PRIVADO = Path(os.environ.get("DADOS_PRIVADOS", RAIZ / "trabalho_final" / "dados" / "privado"))
SAIDA = RAIZ / "trabalho_final" / "dados" / "dados_experimento.csv"

# Formas escritas: copiado do script gerar_revisao_mecanismo.py do TCC
# (catálogo v1), mais as variantes escritas listadas no catálogo que o padrão não pegava
# (siglas coladas em spam, como CPCPCP ou CVCP, "ceve", "c.v." e "link em bio").
TERMOS_CATALOGO = [
    r"\bcp\b", r"\bcv\b", r"\bcvcp\b", r"\bpcc\b", r"\bestud\w*",
    r"\btrade\b", r"\blink (in|na|em) bio\b", r"\bhail\b", r"\bhitler\b",
    r"\btudo 2\b", r"\btudo dois\b", r"\bfechad\w*",
    r"\bceve\b", r"\bc\.v\.", r"(?:cp|cv|pcc){2,}",
]
RE_CATALOGO = re.compile("|".join(TERMOS_CATALOGO), re.IGNORECASE)

# Variantes visuais registradas no catálogo v1 (catalogo_termos_v1.csv, entradas CV e
# Hitler/Hail), com as regras de uso do catálogo: "spam" = 4 ou mais repetições do mesmo
# emoji (5 para :goodvibes:); "co-ocorrência" = os dois sinais na mesma mensagem.
PINGUIM = ":penguin-blue-waving-tear:"
PESSOA_ACENANDO = ":person-turquoise-waving-speech:"
CARTAO = ":card-red-penalty:"
DEDO = ":finger-red-number-one:"
APITO = ":whistle-red-blow:"
GOODVIBES = ":goodvibes:"
BANDEIRA_VERMELHA = "\U0001F6A9"
BANDEIRA_ALEMANHA = "\U0001F1E9\U0001F1EA"
MAO_LEVANTADA = "\U0001F64B"            # inclui as variantes de gênero e tom de pele
LOIRO = "\U0001F471‍♂"


def variante_visual(s: str) -> bool:
    b = s.lower()
    spam = (b.count(PINGUIM) >= 4 or b.count(PESSOA_ACENANDO) >= 4 or b.count(CARTAO) >= 4
            or b.count(APITO) >= 4 or s.count(BANDEIRA_VERMELHA) >= 4
            or b.count(GOODVIBES) >= 5)
    vermelho = CARTAO in b or DEDO in b or BANDEIRA_VERMELHA in s
    composto = ((DEDO in b and CARTAO in b) or (APITO in b and vermelho)
                or (BANDEIRA_ALEMANHA in s and (MAO_LEVANTADA in s or LOIRO in s)))
    return spam or composto


def termo_do_catalogo(s: str) -> int:
    return int(bool(RE_CATALOGO.search(s)) or variante_visual(s))
# Catálogo inicial: só os 2 termos-semente, definidos antes da rotulagem da amostra
# (dados/privado/historico_catalogo.md). Os demais foram achados lendo estas mensagens
# ou minerando o corpus depois; o cenário "catalogo_inicial" mede quanto o ganho depende deles.
TERMOS_SEMENTES = [r"\bcp\b", r"\bestud\w*"]
RE_SEMENTES = re.compile("|".join(TERMOS_SEMENTES), re.IGNORECASE)
RE_SHORTCODE = re.compile(r":[a-z0-9-]+:", re.IGNORECASE)


def nota(arquivo: str, nome: str) -> pd.DataFrame:
    d = pd.read_csv(PRIVADO / arquivo, usecols=["idx_amostra", "score_toxicity"])
    return d.rename(columns={"score_toxicity": nome})


def agrupar(x: pd.Series) -> pd.Series:
    """Troca a nota pelo centro do seu intervalo de 0,01 (0,1234 vira 0,125); 1 continua 1.

    O centro, e não o valor cortado, mantém iguais as comparações com os cortes das regras e as
    faixas do estado, que são múltiplos de 0,01. As notas que só valem 0 ou 1 não mudam.
    """
    if x.isin([0, 1]).all():
        return x
    centro = (np.floor(np.round(x * 100, 9)) / 100 + 0.005).round(3)
    return centro.where(x < 1, x)


def main() -> None:
    base = pd.read_csv(PRIVADO / "amostra_anonimizada.csv",
                       usecols=["idx_amostra"])
    # Texto original (o mesmo que os detectores leram), só para o marcador do catálogo.
    texto_orig = pd.read_csv(PRIVADO / "detoxify_multilingual_raw.csv",
                             usecols=["idx_amostra", "mensagem"])
    base = base.merge(texto_orig, on="idx_amostra", validate="1:1")
    rot = pd.read_csv(PRIVADO / "israel_definitivo.csv",
                      usecols=["idx_amostra", "classificacao_binaria"])
    mec = pd.read_csv(PRIVADO / "revisao_mecanismo.csv", usecols=["idx_amostra", "mec_revisado"])

    d = base.merge(rot, on="idx_amostra", validate="1:1")
    d["toxica"] = (d.classificacao_binaria == "toxico").astype(int)
    d = d.merge(mec, on="idx_amostra", how="left", validate="1:1")
    d["tipo"] = d.mec_revisado.fillna("legitima")
    assert (d.toxica == 1).sum() == d.mec_revisado.notna().sum(), "tipo sem rótulo tóxico"

    for arq, nome in [
        ("detoxify_multilingual_raw.csv", "nota_detoxify"),
        ("bertweetbr_toldbr_raw.csv", "nota_bertweetbr"),
        ("hatebr_ruanchaves_raw.csv", "nota_hatebr"),
        ("llm_qwen_c1_raw.csv", "nota_qwen_sem_catalogo"),
        ("llm_qwen_c2_raw.csv", "nota_qwen_com_catalogo"),
    ]:
        d = d.merge(nota(arq, nome), on="idx_amostra", how="left", validate="1:1")

    texto = d.mensagem.astype(str)
    d["termo_catalogo"] = texto.map(termo_do_catalogo)
    d["termo_sementes"] = texto.map(lambda s: int(bool(RE_SEMENTES.search(s))))
    d["tem_emoji_codigo"] = texto.map(lambda s: int(bool(RE_SHORTCODE.search(s))))

    for coluna in [c for c in d if c.startswith("nota_")]:
        d[coluna] = agrupar(d[coluna])

    colunas = ["idx_amostra", "toxica", "tipo",
               "nota_detoxify", "nota_bertweetbr", "nota_hatebr",
               "nota_qwen_sem_catalogo", "nota_qwen_com_catalogo",
               "termo_catalogo", "tem_emoji_codigo", "termo_sementes"]
    d = d[colunas].sort_values("idx_amostra")
    assert len(d) == 3500 and d.toxica.sum() == 157
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA, index=False)

    print(f"Gravado: {SAIDA} ({len(d)} linhas)")
    print(d.tipo.value_counts().to_string())
    print("\nTermo do catálogo × tipo:")
    print(pd.crosstab(d.tipo, d.termo_catalogo).to_string())
    print("\nTermo-semente × tipo:")
    print(pd.crosstab(d.tipo, d.termo_sementes).to_string())
    print("\nValores ausentes por coluna:")
    print(d.isna().sum()[lambda s: s > 0].to_string() or "nenhum")


if __name__ == "__main__":
    main()
