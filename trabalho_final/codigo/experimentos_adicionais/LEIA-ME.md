# Experimentos adicionais do artigo

- `regra_flexivel/`: a regra que também escolhe, no treino, a ação para a mensagem com termo do catálogo, nos 17 cenários (Seções III-C e IV-C).
- `conda/`: a repetição da comparação no conjunto CONDA (Seções III-E e IV-D). O `LEIA-ME.md` da pasta registra também uma primeira análise, que não está no artigo.

As duas pastas usam o código de `trabalho_final/codigo`. Defina a variável `PROJETO` com o caminho da raiz do projeto antes de rodar.
`exp1b.py`, `teto.py` e `expl8.py` também leem `trabalho_final/resultados/resultados_brutos.csv`, que não é versionado. Gere-o antes com `python experimento.py`, em `trabalho_final/codigo`.
Os arquivos `.csv` só têm números agregados. Os dados do CONDA não estão aqui, porque o repositório dele não informa licença.
