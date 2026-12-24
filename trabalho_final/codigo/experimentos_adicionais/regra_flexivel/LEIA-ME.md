# Experimento 1: regra flexível em 17 cenários

Rodar: defina PROJETO com o caminho da pasta do projeto (a que contém `trabalho_final`) e execute, nesta pasta:

    python3 exp1.py      # 17 cenários x 30 sementes, grava exp1_principal.csv
    python3 exp1b.py     # testes e tabela, grava tabela_exp1.csv

- `exp1_principal.csv`: recompensa média por mensagem de cada regra e do teto, por cenário e semente.
- `tabela_exp1.csv`: diferenças e valores de p. Colunas com `h` no fim têm a correção de Holm (34 comparações).
- Só há números agregados, sem mensagens, autores ou canais.
