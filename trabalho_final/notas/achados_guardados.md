# Achados guardados (fora do artigo por enquanto)

Resultados já rodados e conferidos que não entraram no texto. Ficam aqui para voltar a eles se
for preciso, por exemplo para responder a uma pergunta ou reforçar a Discussão.

## Catálogo inicial: o ganho não depende dos termos achados na própria amostra

**Registrado em 09/12/2026; atualizado no mesmo dia com o marcador ampliado.** Cenário
`catalogo_inicial` em `resultados_brutos.csv`, com 30 sementes. Ele fica fora do ranking de 17
cenários.

**A dúvida.** Segundo `dados/privado/historico_catalogo.md`, o catálogo começou com 2
termos-semente, vindos da imersão na comunidade e de vídeos em que ela explica seus códigos.
Na rotulagem piloto das mesmas 3.500 mensagens, passou de 2 para 6 entradas. Depois, com a
mineração por co-ocorrência no corpus de 1,7 milhão de mensagens, chegou às 7 entradas finais.
Como parte dos termos saiu destas mensagens, a cobertura e a precisão do indicador podiam estar
otimistas.

**O teste.** Novo indicador `termo_sementes`, com só os 2 termos definidos antes da amostra
(`codigo/preparar_dados.py`, `TERMOS_SEMENTES`). Agentes, bandido, regra e lista usam esse
indicador no lugar do catálogo final (`Config.coluna_termo`).

| Catálogo | Mensagens marcadas | Codificadas | Legítimas | Tóxicas entre as marcadas |
|---|---|---|---|---|
| Final (7 entradas, com as variantes visuais) | 74 | 52 de 55 | 22 | 70% |
| Inicial (2 termos) | 47 | 29 de 55 | 18 | 62% |

Recompensa média por mensagem no teste:

| Método | Sem termo | Catálogo inicial | Catálogo final |
|---|---|---|---|
| Regra de retenção | −23,9 | −15,5 | −9,0 |
| SARSA | −25,1 | −16,2 | −9,1 |
| Q-learning | −25,7 | −16,5 | −9,3 |
| Bandido (γ = 0) | −25,9 | −17,6 | −10,4 |
| Lista de termos | — | −20,4 | −13,4 |
| Limite ajustado | −23,9 | −23,9 | −23,9 |

- **Vantagem sobre o limite ajustado:** Q-learning +7,3, com intervalo de confiança de 95% de
  6,6 a 8,0, em todas as 30 sementes. A diferença é significativa no Wilcoxon com Holm e no teste
  t corrigido. Com o catálogo final, a vantagem é de 14,5, então cerca de metade dela se mantém
  (com o marcador antigo, só de formas escritas, eram 9,2 e cerca de 80%).
- **Codificadas removidas:** de cerca de 96% para cerca de 54%.
- **Ordem dos métodos:** a mesma. A regra fica à frente dos agentes (Q −1,0 e SARSA −0,7,
  significativas só no Wilcoxon), e os agentes ficam à frente do bandido. O SARSA supera o
  bandido por 1,4 em 26 sementes, sem se manter no teste t corrigido.
- **Precisão:** 1,0, como no principal.

**Como ler.** A conclusão da subseção IV-A ("aprender compensa, desde que o método saiba se a
mensagem tem termo do catálogo") se mantém com um catálogo que existia antes da amostra.

**O que o cenário não resolve.** A mesma pessoa definiu as sementes e rotulou as mensagens, e
algumas regras de rótulo dependem dos termos (sigla isolada = tóxica). Rótulo e catálogo
continuam ligados. Se o achado entrar no artigo, esse limite vai junto para a Discussão.

**Texto proposto, se for usado.**
- **Metodologia:** uma frase sobre como o catálogo foi construído e o que é o catálogo inicial.
  Chamar de "catálogo inicial", não de "sementes", para não confundir com as sementes aleatórias.
- **Resultados (IV-A):** com o catálogo inicial, o Q-learning fica em −16,5 e mantém
  cerca de metade da vantagem sobre o limite ajustado.
- **Discussão:** o limite da ligação entre o rótulo e o catálogo.

**Detalhe do código.** No cenário `sem_catalogo`, a lista de termos continua vendo o catálogo,
porque `Conjunto.termo` não é zerado por `usa_catalogo`. Só a regra e os agentes ficam sem o
termo. Isso não afeta o artigo, que não usa a lista nesse cenário.

## Marcador do catálogo ampliado para as variantes visuais (09/12/2026)

O marcador antigo era a expressão regular do TCC, que procura só as formas escritas do
catálogo. Ele marcava 35 das 55 codificadas (incluindo as 2 mistas). Das 20 que escapavam:

| O que eram | Quantas |
|---|---|
| Variantes visuais de Hitler/Hail (pinguim em spam, bandeira da Alemanha com marcador) | 10 |
| Variantes visuais de CV (cartão e dedo vermelhos, bandeira vermelha em spam, :goodvibes: em spam) | 6 |
| CP em forma que `\bcp\b` não pega (colado em spam, com sufixo, trocadilho) | 3 |
| Mista: palavrão explícito mais um emoji fora do catálogo | 1 |

O marcador novo (`preparar_dados.py`) aplica as variantes visuais com as regras de uso do
próprio catálogo (spam = 4 ou mais repetições, 5 para :goodvibes:; co-ocorrência na mesma
mensagem) e pega siglas coladas. Cobre 52 das 55 codificadas e mais 1 legítima (22 no total,
contra 21). Ficam de fora o CP com sufixo, o trocadilho e a mista, que não são formas
registradas no catálogo. Os resultados antigos estão em `resultados/antigo_marcador_textual/`.

O indicador genérico de código de emoji (`tem_emoji_codigo`, qualquer shortcode) continua sem
uso: aparece em 360 legítimas e não separa as classes. O que separa são os emojis específicos
do catálogo, nas regras de uso dele.

## Onde a fila fica (base da frase sobre os níveis da fila)

**Registrado em 09/12/2026.** Sustenta a frase da metodologia "mais estreitos perto de zero, onde
a fila fica quase o tempo todo". Medido no teste do cenário principal, sementes 0 a 4, uma
passagem por semente, contando o tamanho da fila que cada mensagem encontra.

| Nível da fila | 0 | 1 a 2 | 3 a 5 | 6 a 10 | 11+ |
|---|---|---|---|---|---|
| Regra de retenção | 49% | 45% | 6% | 0% | 0% |
| Q-learning | 5% | 71% | 23% | 0,6% | 0% |

Tamanho médio: 0,8 na regra e 1,8 no Q-learning; máximo de 6 e 7. Os níveis 6 a 10 e 11+
quase não aparecem no teste; no treino não foi medido.
