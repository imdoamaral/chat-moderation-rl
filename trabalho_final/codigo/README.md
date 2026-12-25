# Código do experimento

Requer Python 3.12 e os pacotes de `requirements.txt` (`pip install -r requirements.txt`). O numpy
precisa ser anterior à versão 2. Rodar a partir desta pasta.

| Arquivo | Função |
|---|---|
| `preparar_dados.py` | Junta os arquivos do TCC (`../dados/privado/`, ou a pasta em `DADOS_PRIVADOS`) em `../dados/dados_experimento.csv`, sem texto, autor, canal nem horário, e com as notas agrupadas em intervalos de 0,01 |
| `ambiente.py` | Estado, ações, esquemas de recompensa, fila e revisor simulado; simulação do fluxo de teste e medidas |
| `agentes.py` | Q-learning, SARSA, três bandidos contextuais (ε-guloso com γ = 0, UCB, sem fila) e regras de comparação (limite, retenção, lista, aleatória, publicar tudo) |
| `experimento.py` | Roda as 110 configurações × 30 sementes em paralelo |
| `estatistica.py` | Análise de variância (em blocos e fatorial), Scott–Knott, Wilcoxon exato, Holm, IC por reamostragem e t corrigido |
| `analise.py` | Tabelas, testes e figuras |
| `figura_curva_treino.py` | Curva de treino do artigo (`../artigo_latex/figuras/`) e dos slides (`../slides_latex/`) |
| `test_ambiente.py`, `test_estatistica.py` | Testes automáticos: `python -m unittest` (poucos segundos, sem a base nem `resultados/`) |
| `teste_episodios.py` | Teste usado para escolher a taxa de aprendizado e o número de episódios |
| `experimentos_adicionais/` | Regra flexível e repetição no conjunto CONDA (ver o `LEIA-ME.md` da pasta) |

Ordem:

```
python experimento.py            # cerca de 75 minutos com 10 processos
python analise.py                # menos de 1 minuto
python figura_curva_treino.py
```

As saídas vão para `../resultados/`, que não é versionada: as sementes são fixas, e os três comandos
a refazem a partir de `../dados/dados_experimento.csv`.

`preparar_dados.py` só é necessário para refazer esse arquivo e depende dos dados do TCC
(`../dados/privado/`), que não estão no repositório. Sem eles, o restante funciona normalmente.
