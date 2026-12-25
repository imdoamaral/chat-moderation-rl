# Experimentos no CONDA

O artigo relata o experimento 8b. O experimento 8 veio antes e não aparece no artigo. O registro dos dois está abaixo.

## Registro das duas análises

1. **Experimento 8, a primeira análise.** Definida antes de rodar. O estado tinha a nota, a fila e um sinal de que a mensagem tem palavra da lista de palavras tóxicas publicada com o CONDA, no lugar do termo do catálogo. A regra retinha toda mensagem com esse sinal. Com 4,5% de tóxicas, o Q-learning superou a regra por 0,9 [0,7; 1,1], com vitória nas 30 sementes, e passou nos dois testes (p = 0,045 no t corrigido, com Holm). Com a fila sobrecarregada, perdeu por 5,0 [4,3; 5,7].
2. **Experimento 8b, a análise do artigo.** Definida depois de conhecido o resultado do experimento 8, com as previsões registradas antes de rodar. O sinal da lista saiu, e a regra é só o corte na nota. Com 4,5% de tóxicas, o Q-learning fica 0,3 [0,1; 0,6] abaixo da regra, e a diferença não passa no t corrigido. Com a fila sobrecarregada, perde por 14,7 [14,4; 14,9] nos dois testes.

**Por que a lista saiu:** o CONDA não marca toxicidade codificada, e a lista não faz o papel do catálogo do TCC. Ela cobre 78% das tóxicas explícitas e 3% das implícitas, e 23% das mensagens com palavra dela são legítimas. A troca inverteu a conclusão com 4,5% de tóxicas: a vantagem do Q-learning vinha de a regra ser obrigada a reter essas mensagens.

## Como rodar

`base.py` faz a ponte com `sim.c`; `comum8.py` tem o que os experimentos 8 e 8b compartilham; `comparacao.py`, os testes pareados.

Os dados não estão aqui, porque o repositório do CONDA não informa licença. Baixe de https://github.com/usydnlp/CONDA e cite Weld et al. (2021).

    git clone https://github.com/usydnlp/CONDA
    gcc -O3 -march=native -shared -fPIC -o sim.so sim.c -lm
    python3 -I conda_prep.py CONDA conda_min.csv     # detector e lista de palavras; precisa de scikit-learn
    export PROJETO=<pasta que contém trabalho_final>
    python3 exp8b.py 0 30       # análise do artigo, sem a lista
    python3 exp8.py 0 30        # primeira análise, com a lista
    python3 analise8.py         # testes e tabela do experimento 8
    python3 expl8.py            # exploratório: regra com dois cortes e episódios de 2.000
    python3 analise8b.py        # testes e tabela do 8b; compara com o 8 e o exploratório

- `prev`: proporção de tóxicas (4,5%, como nos dados do TCC, ou natural, 19%). `expira`: o que acontece com a mensagem que o moderador não revisa a tempo.
- `implicita_dobro` = 1: publicar uma tóxica implícita custa 1.000, e não 500.
- Os arquivos `.csv` só têm números agregados.
