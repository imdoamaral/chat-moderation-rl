# Fichamento das referências

Leitura das partes essenciais (resumo, introdução, método, resultados e conclusão) de cada artigo, com foco no que o nosso trabalho precisa tirar dele. Os PDFs estão em `pdf/`, o texto extraído em `txt/` e os links de origem em `lista.txt`. As citações no artigo final devem usar as chaves de `../artigo_latex/referencias.bib`.

Em cada ficha: **o que esperávamos**, **o que o artigo diz** e **como usar no nosso artigo**.

---

## 1. Fundamentos

### Sutton e Barto (2018). *Reinforcement Learning: An Introduction*, 2ª ed. — `sutton2018`
- **O que esperávamos:** definição de Q-learning e SARSA; orientação sobre como desenhar recompensas.
- **O que diz:**
  - Seção 6.4 (SARSA, "dentro da política") e 6.5 (Q-learning, "fora da política").
  - **Exemplo 6.6, caminhada à beira do penhasco:** −1 por passo e −100 por cair no penhasco, com escolha ε-gulosa (ε = 0,1). O Q-learning aprende o caminho mais curto, rente ao penhasco, e por isso cai de vez em quando durante a exploração. O SARSA leva a exploração em conta e aprende um caminho mais longo e seguro, com recompensa acumulada melhor durante o treino.
  - **Seção 3.2 (objetivos e recompensas):** a recompensa deve dizer *o que* se quer alcançar, não *como*. Recompensar metas intermediárias pode levar o agente a cumprir a meta intermediária sem cumprir a real (exemplo do xadrez: capturar peças e perder o jogo).
  - **Notas do capítulo 6:** o SARSA foi introduzido por Rummery e Niranjan (1994), que o chamaram de "Modified Connectionist Q-learning". O nome "Sarsa" é de Sutton (1996). A prova de convergência do Q-learning é de Watkins e Dayan (1992).
- **Como usar:**
  - Fundamentação teórica (equações das duas atualizações).
  - **Hipótese para os resultados:** com penalidade grande para publicar uma tóxica codificada (−1000), o SARSA pode preferir uma política mais conservadora (reter mais) do que o Q-learning durante o treino. É o mesmo mecanismo do penhasco. Vale comparar as duas no treino e na avaliação sem exploração.
  - Justificar não recompensar "metas intermediárias", como bônus por reter.

### Watkins e Dayan (1992). *Q-learning*. Machine Learning 8. — `watkins1992`
- **O que esperávamos:** a garantia teórica do Q-learning.
- **O que diz:** o Q-learning converge para os valores ótimos com probabilidade 1, desde que todas as ações sejam experimentadas repetidamente em todos os estados, as recompensas sejam limitadas, a taxa de aprendizado decresça adequadamente e a tabela seja discreta (não vale, em geral, para outras representações).
- **Como usar:** justificar a tabela discreta (faixas da nota do detector, termo do catálogo, tamanho da fila) e a exploração ε-gulosa. Registrar como limitação que, com taxa de aprendizado fixa e episódios finitos, a convergência não é garantida na prática.

### Even-Dar e Mansour (2003). *Learning rates for Q-learning*. JMLR 5. — `evendar2003`
- **O que esperávamos:** uma base para o expoente 0,6 da taxa de aprendizado (α = 0,5/n^0,6).
- **O que diz:** compara a velocidade de convergência do Q-learning conforme a taxa de aprendizado.
  - Com taxa polinomial, 1/t^ω com ω entre 1/2 e 1, o tempo de convergência cresce de forma polinomial em 1/(1 − γ).
  - Com taxa linear, 1/t (a média simples), cresce de forma exponencial em 1/(1 − γ). Um exemplo construído mostra que esse custo é inerente à taxa linear.
  - Nos experimentos, com MDPs de 10 e 100 estados, o melhor expoente fica perto de 0,85. Com 10 estados, ω = 0,6 é melhor para precisão baixa e ω = 0,9 para precisão alta. A análise teórica, num dos casos, é otimizada perto de 0,77.
- **Como usar:** justificar o expoente no intervalo (0,5; 1) em vez de 1/n. Não afirma que 0,6 seja ótimo: o valor fica dentro do intervalo recomendado, abaixo do melhor experimental deles. Coerente com o nosso resultado: com γ = 0,9 e só 50 estados, a variação com 1/(1 + n) dá resultado parecido, porque a vantagem teórica cresce quando γ se aproxima de 1.

### Rummery e Niranjan (1994). Relatório técnico CUED/F-INFENG/TR 166. — `rummery1994`
- **O que esperávamos:** a origem do SARSA.
- **O que diz:** o texto do PDF não pôde ser extraído (fonte embutida). O resumo na página de Cambridge diz que o relatório propõe a atualização "em linha" (hoje SARSA) e que ela é mais robusta à escolha de parâmetros do que a repetição retroativa de episódios.
- **Como usar:** só como a citação de origem do SARSA, com a informação confirmada pelas notas de Sutton e Barto.

---

## 2. Desenho da recompensa e custo dos erros

### Ng, Harada e Russell (1999). *Policy invariance under reward transformations*. ICML. — `ng1999`
- **O que esperávamos:** base para dizer que mudar a escala da recompensa não muda a política.
- **O que diz:**
  - Multiplicar a recompensa por uma constante positiva (transformação linear positiva) preserva a política ótima. Além disso, só termos de "potencial" (diferença de uma função entre estados) podem ser somados sem mudar a política.
  - Exemplos de "defeitos" de recompensa mal desenhada: a bicicleta que aprende a andar em círculos porque ganhava por se aproximar e não perdia por se afastar; o robô de futebol que "vibra" junto da bola porque ganhava por tocá-la.
- **Como usar:**
  - Explicar, com base formal, que −1000 em vez de −10 só faz diferença se mudar a **proporção** entre os valores. Multiplicar tudo por 100 não muda a política ótima.
  - Cuidado: com taxa de aprendizado fixa e tabela começando em zero, a escala pode afetar a *velocidade* e a variação do aprendizado, mas não o ponto ótimo.
  - Os exemplos de defeitos justificam corrigir o problema "reter nunca compensa" e não dar bônus por reter.

### Elkan (2001). *The foundations of cost-sensitive learning*. IJCAI. — `elkan2001`
- **O que esperávamos:** a relação entre custos dos erros e limite de decisão.
- **O que diz:**
  - A decisão ótima é a que minimiza o custo esperado, e pode ser ótimo agir como se uma classe fosse verdadeira mesmo quando a outra é mais provável.
  - **Multiplicar todos os custos por uma constante positiva, ou somar uma constante, não muda as decisões ótimas.**
  - **Linha dominada:** se uma decisão custa sempre tanto ou mais que outra, qualquer que seja a classe verdadeira, ela nunca deve ser escolhida. Na nossa primeira tabela, "reter" era dominada por "bloquear" (mesmos pontos, e ainda custo de fila). Por isso o agente nunca retinha.
  - Com dois tipos de erro, o limite ótimo de probabilidade depende só da razão entre o custo do falso positivo e a soma dos dois custos (equação 2 do artigo).
  - Recomenda usar as probabilidades do classificador e aplicar o limite de custo diretamente, em vez de rebalancear os dados de treino.
- **Como usar:**
  - Fundamentar a tabela de recompensas e o conceito de "reter nunca compensa" com o termo dele (decisão dominada).
  - Mostrar que a proporção −1000 : −100 equivale a um limite de decisão e prever, antes de rodar, que proporções extremas levam a reter ou bloquear quase tudo.
  - Mostrar também que a regra simples de limite na nota do detector é o ponto de comparação natural.

---

## 3. Ajuste de parâmetros de Q-learning e SARSA

Os quatro artigos usam o mesmo esqueleto: tabela Q começando em zero, escolha ε-gulosa, comparação Q-learning × SARSA e escolha de parâmetros por **método estatístico, não por tentativa**. Para nós, servem de modelo de metodologia e de justificativa para os valores de parâmetros.

### Ottoni et al. (2016). Revista Brasileira de Computação Aplicada 8(2). — `ottoni2016`
- **O que esperávamos:** efeito da taxa de aprendizado (α) e do fator de desconto (γ) no Q-learning e no SARSA.
- **O que diz:**
  - Navegação autônoma em grade, em dois modelos: reativo e híbrido. Recompensa reativa por tabela estado × ação, com −100 por mover em direção a um obstáculo. No modelo híbrido, soma-se uma parcela igual a −(distância até o objetivo).
  - Regressão logística para estimar a chance de sucesso de cada par (α, γ).
  - **Conclusão:** pequenas variações em α e γ mudam o desempenho; Q-learning e SARSA, apesar de quase iguais no código, reagem de forma diferente. No modelo reativo, α perto de zero (0,01) foi melhor; no híbrido, foi o pior.
  - Observa que, com α constante (o mais comum), a condição de convergência não é satisfeita e o sistema pode nunca convergir.
- **Como usar:** justificar por que testamos mais de um par (α, γ) em vez de fixar valores da literatura. A melhor escolha depende do problema.

### Ottoni, Nepomuceno e Oliveira (2018). JCAES 29(3). — `ottoni2018`
- **O que esperávamos:** método sistemático para escolher α e γ.
- **O que diz:** superfície de resposta relacionando (α, γ) à distância média percorrida no caixeiro-viajante. Recompensa = −distância. Cinco repetições de 1.000 episódios por combinação, depois 10.000 episódios nos pontos estacionários. Os parâmetros escolhidos assim superam os valores fixos usados em outros trabalhos (α = 0,9 e γ = 1, entre outros).
- **Como usar:** citar como alternativa sistemática ao ajuste por tentativa. Pelo prazo, faremos uma grade pequena de (α, γ) e deixaremos a superfície de resposta como trabalho futuro.

### Ottoni et al. (2020). Soft Computing 24(6). — `ottoni2020`
- **O que esperávamos:** comparação de funções de recompensa; é o exemplo da aula 4.
- **O que diz:**
  - Problema de ordenação sequencial. Experimento fatorial completo: 2 algoritmos × 3 funções de recompensa (R1 = −d, R2 = 1/d, R3 = −d²) × 3 valores de ε (0,01; 0,05; 0,10). São 18 combinações, cada uma com 5 repetições de 10.000 episódios.
  - Análise de variância e método de Scott–Knott para agrupar as combinações.
  - **Conclusão:** o SARSA superou o Q-learning na maioria das instâncias (diferença significativa em 5 delas). **Não há uma função de recompensa nem um ε melhores para todos os casos:** cada instância teve a sua melhor combinação.
- **Como usar:**
  - É o precedente direto para tratar o esquema de recompensa como **fator do experimento** (nossos 3 ou 4 esquemas de proporção) e cruzá-lo com algoritmo e ε.
  - Permite comparar nossos resultados com os dele: o SARSA também é melhor aqui?

### Ottoni et al. (2022). Complex & Intelligent Systems 8. — `ottoni2022`
- **O que esperávamos:** aplicação mais recente da mesma metodologia.
- **O que diz:** caixeiro-viajante com reabastecimento, comparando Q-learning e SARSA. Ajuste por superfície de resposta, análise de variância e teste de Tukey. Melhor solução em 15 de 16 grupos. Recompensas diferentes funcionam melhor em dados diferentes; **ε = 0,01 deu as melhores soluções na maioria dos casos.**
- **Como usar:** reforça que o ajuste estatístico vale a pena e serve de referência para começar com ε pequeno (0,01 a 0,1). Também justifica usar análise de variância ou testes de comparação múltipla se tivermos mais de dois métodos.

---

## 4. Reter = delegar ao humano (base teórica da ação "reter")

### Chow (1970). IEEE Transactions on Information Theory 16(1). — `chow1970`
- **PDF não baixado:** está atrás de assinatura no IEEE Xplore. Pode ser obtido pelo Periódicos CAPES. Conferimos os dados pela página do IEEE e pelas citações em outros trabalhos.
- **O que diz (pelo resumo):** regra ótima de rejeição: o classificador se abstém quando a maior probabilidade de classe fica abaixo de um limite, que equilibra erro e rejeição. Só é ótima se as probabilidades forem exatas.
- **Como usar:** origem histórica da "opção de rejeitar". A nossa regra simples "reter se a nota estiver na faixa incerta" é uma versão dela. Como os detectores são mal calibrados (precisão de 7% a 25%), a condição de "probabilidades exatas" não vale. Isso motiva aprender a política em vez de fixar o limite.

### Madras, Pitassi e Zemel (2018). NeurIPS. — `madras2018`
- **O que esperávamos:** definição de "aprender a delegar".
- **O que diz:** o modelo pode dizer "PASSO" e repassar a decisão a um decisor externo. "Aprender a delegar" generaliza a rejeição porque leva em conta quem recebe o caso, inclusive um humano inconsistente ou enviesado. Delegar melhora a precisão e a justiça do sistema como um todo.
- **Como usar:**
  - Definir "reter" como delegar ao revisor humano.
  - Justificar o revisor que erra 5% e 10%: o artigo mostra que vale modelar um humano imperfeito.

### Mozannar e Sontag (2020). ICML. — `mozannar2020`
- **O que esperávamos:** formalização de delegar com custo.
- **O que diz:** transforma "prever ou delegar" em aprendizado sensível a custo, com a delegação como uma classe a mais. Cita a moderação de conteúdo como aplicação: o algoritmo filtra o que é fácil e o resto vai para moderadores humanos. Mede **cobertura** (fração decidida pela máquina) junto com acerto.
- **Como usar:**
  - Liga "reter" a Elkan: delegar é uma terceira decisão com custo próprio. A nossa tabela de recompensas é exatamente isso.
  - Sugere relatar a **fração retida** (complemento da cobertura), o que já está nas nossas métricas.
- **Limite comum a Madras e Mozannar (e que o A1 e o A3 corrigem):** supõem revisão humana sem limite de capacidade e sem demora. É o que justifica a fila no nosso ambiente.

---

## 5. Os cinco artigos da parte 1

### A1 — Lykouris e Weng (2024, preprint, v4 de 2025). arXiv:2402.12237. — `lykouris2024`
- **O que esperávamos:** modelo de moderação com fila de revisão.
- **O que diz:**
  - A heurística usual usa limites fixos na nota de risco para apagar automaticamente e para mandar à revisão. Ela ignora a incerteza da nota, a variação de chegadas e de capacidade, e o fato de os humanos só revisarem o que a máquina filtrou.
  - O modelo tem chegada de conteúdo, decisões de classificar e de admitir para revisão, e uma fila com capacidade limitada. A revisão revela o custo verdadeiro e serve de dado novo, mas chega atrasada pelo congestionamento.
  - Diferente do "aprender a delegar" clássico, **o custo de delegar não é fixo: depende do congestionamento.**
  - **Experimento (seção 6.3):**
    - Dados Jigsaw (Wikipedia) como conjunto prévio e Civil Comments como fluxo ao vivo.
    - **Notas de risco do Detoxify**, divididas em **5 faixas de mesmo tamanho.**
    - Custo +1 para violação e −1 para conteúdo legítimo.
    - Capacidade de revisão variando de 1% a 5% do conteúdo.
    - 50 repetições.
    - Comparação com um limite fixo (percentil 80 das notas das mensagens violadoras) somado à exploração por limite superior de confiança.
  - Resultado: o algoritmo deles erra de 10% a 17% menos que a heurística (de 7,3% para 6,1% de mensagens erradas, com revisão de 1%).
  - **Versões (conferido em 24/12/2026):** o "mais de 10%" está na v4 (12/08/2025). A v5 (17/12/2026) mudou o título para "Learning to Defer in Congested Systems: The Speed-Accuracy Interplay", relata perda em vez dessa tabela e não traz o número. O artigo cita a v4.
- **Como usar:**
  - **É o precedente mais próximo do nosso desenho:** mesmo detector, mesmas faixas de nota, fila com capacidade limitada e limite fixo como comparação.
  - Copiar a ideia de variar a capacidade do revisor como análise de sensibilidade.
  - Diferenças a declarar: eles usam um algoritmo próprio com garantia teórica, e nós usamos Q-learning e SARSA tabulares. Os dados deles são em inglês e os nossos são chat ao vivo em português, com mensagens codificadas.

### A3 — Saketos et al. (2026, preprint). arXiv:2610.15128. — `saketos2026`
- **O que esperávamos:** delegar com fila, versão recente.
- **O que diz:**
  - Para cada consulta, o sistema vê o nível de confiança do modelo de linguagem e decide responder ou delegar a especialistas com capacidade limitada. O retorno é seletivo (só o delegado é rotulado) e atrasado pela fila.
  - **Função de custo por passo:** custo de espera × tamanho da fila + custo de delegar × (delegou) + custo de erro × (não delegou e errou).
  - Experimentos variam o custo de espera (0,005 a 0,5) e o custo de delegar (0 a 3), com custo de erro igual a 2.
  - Resultado: aumentar o custo de espera de 0,005 para 0,5 reduz a fila média de 2,84 para 0,23 e a fração delegada de 49,6% para 22,9%.
- **Como usar:**
  - **Modelo direto para a nossa recompensa:** a fórmula tem os mesmos três termos que a nossa (erro, reter e espera na fila).
  - A análise de sensibilidade deles mostra o efeito esperado de cada termo, e podemos prever que o nosso −1 por mensagem na fila terá efeito parecido.
  - A proporção deles (custo de erro / custo de delegar ≈ 2 a 8) é bem menor do que a do nosso esquema principal (−1000 : −10). Isso dá uma referência de faixa para os esquemas.

### A5 — Avadhanula et al. (2022), oficina da NeurIPS. arXiv:2211.06516. — `avadhanula2022`
- **O que diz:** estratégia da Meta. Vários modelos de risco são combinados numa nota única, usada para priorizar a revisão humana. Um bandido contextual recalibra os pesos conforme mudam as tendências de violação. Ganho de 13% na métrica principal da empresa. Escala: mais de 2 milhões de revisões por dia, cerca de 15 mil revisores (dez. 2021).
- **Como usar:** contexto de escala e motivação da revisão humana como recurso escasso. É a heurística que o A1 usa como comparação. Mostra o uso de bandido contextual na prática, e o nosso trabalho precisa justificar por que vai além do bandido: a fila liga uma decisão à seguinte.

### A2 — Morrier, Kocielnik e Alvarez (2025, preprint). arXiv:2503.20968. — `morrier2025`
- **O que diz:**
  - Decidir quais jogadores monitorar por voz em *Call of Duty*.
  - **Tabela de recompensas:** monitorar custa um valor fixo *c* e rende 1 se houver toxicidade; não monitorar dá recompensa fixa.
  - Algoritmo bandido contextual (LinUCB) com poucas variáveis escolhidas por conhecimento do domínio. Supera as estratégias que usam só o histórico do jogador.
- **Como usar:**
  - Exemplo de recompensa em escala pequena (0 e 1 menos custo), mostrando que a escala absoluta não importa e a proporção sim.
  - Mostra que variáveis escolhidas por conhecimento do domínio (como o nosso catálogo de termos) ajudam.

### A4 — Shukla et al. (2025), ACL. — `shukla2025`
- **O que diz:**
  - Auditoria do AutoMod da Twitch com mais de 107 mil comentários enviados a chats ao vivo de teste.
  - Até 94% das mensagens de ódio passam sem bloqueio. Acrescentar insultos explícitos leva a 100% de remoção, ou seja, o AutoMod depende de palavras ofensivas.
  - Bloqueia até 89,5% das mensagens legítimas que usam palavras sensíveis em contexto educativo.
  - **O AutoMod "retém" a mensagem para o moderador aprovar ou negar**, com níveis de filtro de 0 a 4.
- **Como usar:**
  - **A ação "reter" do nosso modelo existe na prática:** é a fila do AutoMod.
  - Os números dão motivação forte. Dependência de palavras explícitas significa que mensagens codificadas escapam, que é o nosso problema central. O bloqueio de legítimas mostra que bloquear tem custo real.

---

## 6. Moderação com revisão humana (contexto)

### Gorwa, Binns e Katzenbach (2020). Big Data & Society 7(1). — `gorwa2020`
- **O que diz:**
  - Distingue sistemas de **correspondência** (impressões digitais de conteúdo já conhecido) e de **classificação** (aprendizado de máquina).
  - Filtros por palavra causam **bloqueio excessivo** quando a palavra é aceitável no contexto e não captam pistas de contexto.
  - Argumenta que a automação pode piorar a opacidade, complicar a justiça e esconder o caráter político das decisões. Defende supervisão humana.
- **Como usar:**
  - Introdução e discussão: por que não bloquear tudo automaticamente.
  - Ligação com o catálogo de termos: é um filtro de palavras, sujeito ao mesmo risco de bloqueio excessivo. Isso justifica usar o catálogo como sinal no estado, e não como regra de bloqueio direto.

### Lai et al. (2022). CHI. — `lai2022`
- **O que diz:** propõe "delegação condicional": humanos escrevem **regras por palavras-chave** que marcam regiões onde o modelo é confiável. O critério de sucesso é **precisão e cobertura**, não acurácia. Testado em moderação de comentários.
- **Como usar:**
  - O nosso catálogo de termos codificados é uma regra por palavras-chave criada por humanos, o mesmo tipo de conhecimento que Lai et al. usam.
  - Apoia não usar acurácia e relatar precisão e revocação.

### Makhijani et al. (2021, preprint). arXiv:2103.16816 (QUEST). — `makhijani2021`
- **O que diz:**
  - Simulador de filas da revisão humana do Facebook (teoria das filas e simulação de eventos discretos).
  - Conceitos de tempo de atendimento e acordo de nível de serviço (prazo máximo de revisão).
  - Observa que as hipóteses clássicas de filas (sistema estacionário e bem dimensionado) não valem na prática.
- **Atenção:** o DOI impresso no PDF (10.1145/1122445.1122456) é o exemplo padrão do modelo da ACM, e não um DOI real. **Citar como preprint do arXiv, não como KDD.**
- **Como usar:** justificar a fila simulada e o limite de revisões por intervalo. Uma métrica extra possível: fração de mensagens que esperaram mais que um prazo.

---

### Wang e Rachev (2026, preprint). arXiv:2601.22295. — `wang2026` (acrescentado em 24/12/2026)
- **O que esperávamos:** trabalho próximo na formulação, indicado pela busca de literatura.
- **O que diz:**
  - Cada tarefa chega com uma nota de risco, e o sistema decide entre automatizar e mandar a uma equipe humana com fila. O estado é o tamanho da fila e o nível de confiabilidade do detector.
  - **Teorema 2:** o corte ótimo não diminui quando a fila cresce.
  - A política ótima é calculada por iteração de valor, com o modelo conhecido. Não há aprendizado.
  - Simulação de um sistema de moderação com dados sintéticos. Custo médio de 26,05 na política ótima, 27,00 na que ignora a mudança de confiabilidade e 58,37 no corte fixo ajustado por grade (Tabela 1).
  - Supõe revisor perfeito e constante (seção 8.1).
- **Como usar:** precedente da decisão sequencial com fila em moderação. Lá o corte fixo ajustado perde; no nosso cenário principal, a regra de retenção não perde.
- **Leitura:** modelo, teoremas, simulação e limitações.

### Hjelmtveit (2023). Dissertação de mestrado, NTNU. — `hjelmtveit2023` (acrescentado em 24/12/2026)
- **O que esperávamos:** uso anterior de Q-learning em moderação.
- **O que diz:**
  - Q-learning tabular com o estado tirado da nota do Detoxify, de 0 a 100, e três ações: ignorar, marcar para revisão e bloquear ou apagar.
  - O teste usa conversas simuladas, com roteiro, entre dois usuários.
  - Não há fila nem limite de revisão no modelo.
- **Como usar:** o nosso trabalho não é o primeiro a usar Q-learning em moderação com ação de revisão. A diferença está na fila e na capacidade limitada.
- **Leitura:** resumo e partes do método e dos experimentos.

## 7. Dados e detectores em português; termos codificados

### Leite et al. (2020). ToLD-BR, AACL-IJCNLP. — `leite2020`
- **O que diz:**
  - 21 mil tuítes, cada um com 3 anotações, em 7 categorias. 60% dos tuítes foram coletados por **palavras-chave predefinidas**.
  - Divisão estratificada 80/10/10.
  - Modelos BERT chegam a 76% de F1 macro na tarefa binária.
  - Os autores dizem que **o pior erro é o falso negativo** (tóxica tratada como não tóxica).
- **Como usar:**
  - Origem do detector BERTweet.BR/ToLD-BR, o que melhor se comportou nos seus dados.
  - A ênfase no falso negativo apoia publicar uma tóxica ser o erro mais penalizado.
  - Possível explicação, a escrever com cautela: a coleta por palavras-chave pode ajudar a entender por que o detector reage a termos.

### Vargas et al. (2022). HateBR, LREC. — `vargas2022`
- **O que diz:** 7 mil comentários do Instagram de 6 contas de políticos brasileiros (3 de esquerda, 3 de direita), anotados por especialistas. **Balanceado de propósito: 3.500 ofensivos e 3.500 não ofensivos.** Nove grupos de discurso de ódio.
- **Como usar:**
  - Origem do detector BERTimbau/HateBR.
  - **Hipótese, a apresentar com cautela:** foi treinado com 50% de ofensivos e no domínio político. No chat ao vivo, com cerca de 4,5% de tóxicas, isso pode explicar por que ele marca 47,9% das mensagens. É um exemplo de mudança de distribuição.

### Magu, Joshi e Luo (2017). ICWSM. — `magu2017`
- **O que diz:**
  - "Operation Google": grupos racistas trocam nomes de comunidades por palavras inocentes ("Googles", "Skypes", "Bings"…) para escapar de filtros automáticos.
  - A mesma palavra pode ser inocente ("I skype my mom") ou código, dependendo do contexto.
  - Os autores separam com sucesso os dois usos.
- **Como usar:**
  - **Referência central para as mensagens codificadas.** O fenômeno é documentado e intencional (evasão de detectores).
  - Explica por que o catálogo ajuda mas não basta, já que o termo pode ter uso legítimo. Conecta-se com a limitação de circularidade do catálogo.

### Weld et al. (2021). CONDA, Findings of ACL-IJCNLP. — `weld2021` (acrescentado em 24/12/2026)
- **O que esperávamos:** um segundo conjunto de chat rotulado por pessoas, para repetir a comparação fora dos dados do TCC.
- **O que diz:**
  - 44.869 mensagens em inglês, de 12.152 conversas em 1.921 partidas de Dota 2. O chat bruto vem de um conjunto publicado no Kaggle.
  - Cada mensagem recebe uma de quatro classes: **toxicidade explícita (13,3%), toxicidade implícita (6,4%)**, ação (6,4%) e outras (73,9%). As duas tóxicas somam 19,7%.
  - **Implícita** é a que normalmente não se vê no texto e se percebe pelo contexto. O sinal mais comum é a gíria "ez" (de *easy*), usada para diminuir o adversário, com 1.932 ocorrências na classe.
  - A classe da mensagem foi rotulada por pessoas que jogam, com a conversa anterior à vista. No teste inicial, a concordância (kappa de Fleiss) foi de 0,785 só entre jogadores e de 0,755 no grupo todo.
  - O rótulo de cada palavra é automático, por léxico. O léxico tóxico junta listas de outros trabalhos e **palavras achadas nas próprias mensagens do conjunto**.
  - Mensagens seguidas do mesmo jogador foram unidas em uma só, com a marca `[SEPA]`.
  - O melhor dos cinco modelos (Joint BERT) tem F1 de 0,872 na explícita e de 0,768 na implícita.
- **Como usar:**
  - Origem do segundo conjunto do artigo (metodologia e resultados do CONDA). Tóxica = explícita ou implícita, a mesma junção que os autores fazem ao comparar com outros conjuntos.
  - O léxico tóxico não entra no artigo, porque o CONDA não marca toxicidade codificada. O registro da análise que o usou está em `codigo/experimentos_adicionais/conda/LEIA-ME.md`.
  - Os rótulos usaram a conversa anterior, e o nosso detector lê só a mensagem. Parte das implícitas pode ser invisível para ele.
  - A implícita se parece com a codificada do TCC no caso de "ez", mas inclui também ironia e indiretas. Por isso não a tratamos como equivalente.
  - O artigo não informa licença de uso. Os dados não entram no repositório.

---

## 8. Comparação estatística

### Demšar (2006). JMLR 7. — `demsar2006`
- **O que diz:** para comparar **dois** métodos em vários conjuntos de dados, recomenda o **teste de postos sinalizados de Wilcoxon**, mais seguro que o teste t: não supõe normalidade e é menos sensível a valores extremos. Para **vários** métodos, recomenda o teste de Friedman com testes posteriores, apresentados em diagramas de diferença crítica.
- **Como usar:**
  - Justificar o teste de Wilcoxon entre Q-learning e SARSA.
  - Como temos mais de dois métodos (dois algoritmos e três regras), considerar o teste de Friedman para a comparação geral.
  - **Cuidado:** Demšar trata de vários *conjuntos de dados*. Nós teremos várias *sementes* sobre o mesmo conjunto. Aplicar Wilcoxon sobre as sementes, pareando a mesma semente entre métodos, é prática comum, mas mede só a variação do algoritmo e da divisão dos dados. Declarar isso como limitação.

---

## 9. Síntese: o que a leitura muda no trabalho

1. **Escala × proporção da recompensa** (Ng 1999; Elkan 2001): multiplicar tudo por 100 não muda a política ótima. O que importa é a proporção. Podemos usar a escala −1000…+100, explicando, com base nos dois artigos, que o experimento compara **proporções**.
2. **"Reter nunca compensa" tem nome:** decisão dominada (Elkan 2001). Corrigir na tabela.
3. **Recompensa com três termos** (A3): erro + custo de reter + espera na fila. Já é o nosso desenho, agora com referência.
4. **Esquema de recompensa como fator do experimento** (Ottoni 2020): cruzar algoritmo × esquema × ε, com repetições e teste estatístico.
5. **SARSA × Q-learning** (Sutton e Barto, penhasco; Ottoni 2020): esperar o SARSA mais conservador durante o treino quando o erro grave custa muito. É uma hipótese testável.
6. **Estado com 5 faixas da nota do Detoxify** (A1): precedente direto. Também é razoável testar as faixas do BERTweet.BR.
7. **Capacidade do revisor como análise de sensibilidade** (A1, A3, QUEST).
8. **Revisor imperfeito** (Madras 2018): apoia testar erro de 5% e 10%.
9. **Motivação forte da introdução** (A4): o AutoMod da Twitch deixa passar até 94% do ódio sem palavras explícitas e retém mensagens para o moderador, que é a nossa ação "reter".
10. **Termos codificados** (Magu 2017; Gorwa 2020; Lai 2022): fenômeno documentado; filtro por palavras tem bloqueio excessivo; catálogo como sinal, não como regra.

## Pendências
- Conseguir o PDF de Chow (1970) pelo Periódicos CAPES (opcional).
- ~~Acrescentar ao `.bib` as entradas de A2, A3, A4 e A5.~~ Feito.
- ~~Corrigir no `.bib` a nota do QUEST.~~ Feito.

---

## 10. Moderação humana em chats ao vivo (acrescentado em 08/12/2026)

Ver também `../notas/moderacao_youtube.md`: o que a documentação oficial do YouTube diz sobre a moderação do chat ao vivo.

### Wohn (2019). CHI. — `wohn2019`
- **O que esperávamos:** quem são e como trabalham os moderadores de chat ao vivo.
- **O que diz:** entrevistas com 20 moderadores de canais pequenos da Twitch. A moderação do chat depende de **voluntários não pagos**. Mostra como eles chegam ao cargo, os estilos de moderação e o desgaste emocional de lidar com conteúdo negativo e com as relações com o *streamer* e o público.
- **Como usar:** justificar a **capacidade limitada** do moderador e por que retenções desnecessárias têm custo (trabalho voluntário e desgaste).

### Cai e Wohn (2022). CHI. — `cai2022`
- **O que diz:** entrevistas com 40 moderadores voluntários da Twitch sobre o trabalho em equipe: preparação fora da transmissão, colaboração em tempo real e construção conjunta das regras da comunidade.
- **Como usar:** contexto da moderação humana. Limitação a declarar: o nosso modelo tem um único moderador.

### Li, Cai e Wohn (2023). CHI, resumo estendido. — `li2023`
- **O que esperávamos:** se "ignorar" é uma prática real.
- **O que diz:** entrevistas com 19 moderadores da Twitch.
  - **Ignorar é parte essencial da moderação em tempo real.** Às vezes é involuntário (não viram a mensagem), às vezes intencional (para não dar atenção a quem provoca, ou porque o *streamer* não se incomoda).
  - A decisão de ignorar exige esforço cognitivo e trabalho invisível.
  - A moderação ao vivo é difícil pela interatividade e pelo caráter passageiro do chat.
- **Como usar:**
  - Apoia que o moderador nem sempre age sobre todas as mensagens.
  - **Diferença importante a explicar no artigo:** na Twitch, ignorar uma mensagem *publicada* a deixa no chat. No YouTube, ignorar uma mensagem *retida* a mantém oculta. No nosso modelo, "não revista a tempo" = nunca aparece, que é o caso do YouTube.

### Moon et al. (2023). EMNLP. — `moon2023`
- **O que esperávamos:** desempenho de detectores em chat ao vivo.
- **O que diz:**
  - Primeiro estudo de processamento de linguagem dedicado a violações de normas em chats ao vivo (Twitch e YouTube Live são citados). Anota 4.583 mensagens removidas por moderadores da Twitch.
  - **Modelos existentes de toxicidade vão mal nesse cenário**, porque cada mensagem fica visível por pouco tempo e não há estrutura de respostas.
  - Dar contexto (mensagens próximas no tempo) melhora o desempenho em 35%.
- **Como usar:**
  - Reforça o achado do TCC de que os detectores prontos falham no chat ao vivo.
  - O caráter passageiro do chat justifica o prazo do nosso modelo.
  - Trabalho futuro: incluir contexto no estado.

---

## 11. Bandidos contextuais (acrescentado em 08/12/2026)

> Por que esta seção: o trabalho precisa mostrar o que o aprendizado por reforço acrescenta em relação ao bandido contextual, que é o método mais usado na prática para decisões desse tipo (A2 e A5 usam bandidos).

**Ideia em uma frase.** No bandido contextual, o agente vê um contexto, escolhe uma ação e recebe uma recompensa que depende só desse contexto e dessa ação. A decisão de agora não muda as situações futuras. No aprendizado por reforço completo, a ação também muda o próximo estado, e com ele as recompensas futuras (Sutton e Barto, cap. 2 e seção 2.9, "busca associativa"). No nosso problema, a ponte entre os dois é a fila: reter agora ocupa o moderador e atrasa as próximas retidas.

### Li, Chu, Langford e Schapire (2010). WWW. — `li2010`
- **O que esperávamos:** definição formal de bandido contextual e o algoritmo LinUCB.
- **O que diz:**
  - Definição (seção 2.1): a cada rodada, o algoritmo observa o contexto, escolhe um braço e recebe uma recompensa cuja média depende do contexto e do braço. Não há retorno para os braços não escolhidos. O objetivo é maximizar a recompensa total (ou minimizar o arrependimento).
  - Nota de rodapé: bandidos contextuais também são chamados de "aprendizado por reforço associativo".
  - Compara ε-guloso e UCB, sem contexto, por segmento de usuário ("ucb (seg)", que é o UCB aplicado dentro de cada segmento) e com modelos lineares (LinUCB). O LinUCB rende 12,5% mais cliques que o bandido sem contexto, e a vantagem cresce quando há poucos dados.
- **Como usar:**
  - Definição de bandido contextual no artigo.
  - O nosso "bandido UCB" é exatamente o "ucb (seg)" deles, com os 50 estados no papel dos segmentos (equivale ao LinUCB com variáveis indicadoras). Isso dá uma referência direta para a linha de base.
  - A vantagem com poucos dados também apareceu no nosso trabalho: o bandido com só 10 contextos aprende mais rápido.

### Auer, Cesa-Bianchi e Fischer (2002). Machine Learning 47. — `auer2002`
- **O que esperávamos:** a regra UCB1.
- **O que diz:** a regra UCB1 escolhe o braço com maior "média observada + sqrt(2 ln n / n_j)", em que n é o total de jogadas e n_j as jogadas do braço j. A segunda parcela é o tamanho de um intervalo de confiança (desigualdade de Chernoff-Hoeffding). Garante arrependimento logarítmico para recompensas em [0, 1], sem conhecer as distribuições.
- **Como usar:** fórmula do bandido UCB. Como as nossas recompensas não estão em [0, 1], multiplicamos o bônus pela amplitude das recompensas do esquema (equivale a reescalar as recompensas para [0, 1]).

## 12. Avaliação estatística com várias sementes (acrescentado em 08/12/2026)

> **Decisão de 08/12/2026 (pedido do usuário: robustez sem densidade, apoiada na disciplina):** o artigo usa análise de variância + Scott–Knott (Ottoni et al., 2020; 2022), ranking médio (aula 6; Brazdil et al., 2022) e Wilcoxon pareado com Holm só nas comparações das hipóteses (Demšar, 2006). Nadeau e Bengio entram como checagem de robustez numa frase. Henderson, Colas e Agarwal servem para justificar as 30 sementes e o intervalo de confiança. Friedman, Nemenyi e Kerby ficaram de fora do artigo.

### Nadeau e Bengio (1999). NIPS 12. — `nadeau1999`
- **O que esperávamos:** correção do teste t quando as divisões treino/teste se sobrepõem.
- **O que diz:** quando o mesmo conjunto de dados é dividido J vezes ao acaso, as estimativas não são independentes, porque os conjuntos de treino compartilham exemplos. O teste t comum sobre as J repetições ("resampled t-test") rejeita a hipótese nula com frequência muito maior que a nominal. O "teste t reamostrado corrigido" troca o fator 1/J da variância por (1/J + n_teste/n_treino). Nas simulações, ele fica no tamanho certo ou levemente conservador.
- **Como usar:** é exatamente a nossa situação (30 divisões das mesmas 3500 mensagens). Usamos o teste corrigido como verificação de robustez do Wilcoxon: se uma diferença for significativa nos dois, a conclusão é mais segura. O PDF baixado é a versão de 1999; a versão ampliada saiu na Machine Learning 52 (2003).

### Henderson et al. (2018). AAAI. — `henderson2018`
- **O que esperávamos:** por que avaliar AR com muitas sementes e testes estatísticos.
- **O que diz:** os resultados de AR variam muito entre sementes. Médias de poucos ensaios, com sementes diferentes, podem levar a conclusões enganosas. Os autores defendem testes de significância, intervalos por reamostragem e relato completo do protocolo (sementes, parâmetros, linhas de base).
- **Como usar:** justificar as 30 sementes, a semente pareada entre métodos e a publicação do código.

### Colas, Sigaud e Oudeyer (2018). arXiv. — `colas2018`
- **O que esperávamos:** quantas sementes usar e quais testes.
- **O que diz:** tutorial que liga o número de sementes à chance de erro estatístico (falso positivo e falso negativo) para o teste t de Welch e o intervalo por reamostragem. Lembra que a taxa de falsos positivos cresce com o número de comparações, o que exige correção para comparações múltiplas. Desvios das hipóteses (por exemplo, distribuições assimétricas) tornam os erros reais maiores que os nominais.
- **Como usar:** justificar a correção de Holm e o uso de testes que não supõem normalidade (Wilcoxon). Nossas recompensas têm penalidades raras e grandes, ou seja, distribuições assimétricas.

### Agarwal et al. (2021). NeurIPS. — `agarwal2021`
- **O que esperávamos:** recomendações atuais de avaliação em AR.
- **O que diz:** com poucas execuções, as estimativas pontuais enganam. Recomenda relatar intervalos de confiança por reamostragem, a média interquartil e a "probabilidade de melhora" (a chance de um método superar o outro numa execução). Pede pensamento estatístico, e não só a regra "p < 0,05".
- **Como usar:** relatamos, para cada comparação, a diferença média com IC de 95% por reamostragem e a probabilidade de melhora, além do valor p. Isso evita que a conclusão dependa só do valor p.

### Referências citadas sem PDF
- **Holm (1979)**, Scandinavian Journal of Statistics 6(2). Correção passo a passo para comparações múltiplas: ordena os p e compara o i-ésimo menor com α/(m − i + 1). Controla a chance de pelo menos um falso positivo na família e é mais poderosa que a de Bonferroni. Recomendada por Demšar (2006). Sem PDF aberto (JSTOR).
- **Friedman (1937)**, JASA 32. Teste por postos para vários métodos medidos nos mesmos blocos (aqui, as sementes). Usado como em Demšar (2006), com o pós-teste de Nemenyi e o diagrama de diferença crítica. Sem PDF aberto.
- **Kerby (2014)**, Comprehensive Psychology 3. Tamanho de efeito para o Wilcoxon pareado: correlação bisserial de postos = (soma dos postos favoráveis − soma dos desfavoráveis) / soma total, entre −1 e +1. O site da editora bloqueou o download automático; a fórmula foi conferida na documentação do pacote `effectsize` do R, que cita o artigo.
- **Efron e Tibshirani (1993)**, livro. Intervalo de confiança por reamostragem (bootstrap percentil). Clássico, sem PDF.

## 13. Bibliografia da disciplina: aprendizado por reforço automatizado (acrescentado em 08/12/2026)

> Ligação com a aula 6 e com o plano de ensino.

### Hutter, Kotthoff e Vanschoren (orgs.) (2019). *Automated Machine Learning*. Springer (acesso aberto). — `hutter2019`
- **O que esperávamos:** base para a grade de parâmetros (aula 6, slides 26–37).
- **O que diz (cap. 1, Feurer e Hutter):**
  - A busca em grade é o método mais simples, também chamado de **experimento fatorial completo**. O número de avaliações cresce exponencialmente com o número de parâmetros.
  - A busca aleatória funciona melhor quando poucos parâmetros importam muito: com B avaliações e N parâmetros, a grade testa só B^(1/N) valores de cada um.
  - Seção 1.6.4: o ajuste de parâmetros pode **sobreajustar** ao conjunto usado para avaliar, porque ele é finito. Otimizar nele não garante generalizar para dados novos.
- **Como usar:**
  - Nome e justificativa do nosso experimento fatorial (5 α × 5 γ × 3 ε).
  - A ressalva do sobreajuste justifica tratar a grade como análise de sensibilidade, e não como escolha dos parâmetros no conjunto de teste.

### Brazdil, van Rijn, Soares e Vanschoren (2022). *Metalearning*, 2ª ed. Springer (acesso aberto). — `brazdil2022`
- **O que esperávamos:** o método de recomendação por rankings dos slides 15–25 da aula 6.
- **O que diz (cap. 2):**
  - **Ranking médio** (*average ranking*): ordena os algoritmos em cada conjunto de dados, faz a média dos postos e ordena as médias. É uma variante do método de Borda, inspirada na estatística de Friedman, e costuma servir de linha de base no metaaprendizado.
  - **Ranking quase linear:** algoritmos cujo desempenho não difere significativamente ficam empatados, marcados por uma linha sobre os nomes. Acontece quando os dados não bastam para separá-los ou quando eles são de fato equivalentes.
  - A recomendação "top-n" testa os algoritmos na ordem do ranking.
- **Como usar:**
  - Nossa tabela de ranking por cenário é exatamente o ranking médio, com os cenários no papel dos conjuntos de dados.
  - O "subconjunto dos melhores" é um ranking quase linear (os empatados com o melhor pelo Wilcoxon com Holm).
  - As metacaracterísticas dos cenários (capacidade, prazo, destino da retida, momento do custo da fila) servem para dizer em que tipo de cenário cada método é recomendado.

### Parker-Holder et al. (2022). *Automated Reinforcement Learning (AutoRL): A Survey and Open Problems*. JAIR 74. — `parkerholder2022`
- **O que esperávamos:** o panorama de aprendizado por reforço automatizado citado no plano de ensino.
- **O que diz:**
  - Os algoritmos de aprendizado por reforço são muito sensíveis a parâmetros e a escolhas de projeto. Muitos resultados de destaque dependem de ajuste intenso e não generalizam fora do domínio original.
  - A busca em grade ainda é o método mais usado em aprendizado por reforço, embora não seja o mais eficiente. Nem ela nem a busca aleatória consideram que o melhor parâmetro pode mudar ao longo do treino (não estacionariedade).
  - Seção 3.1: **desenhar a tarefa** (a função de recompensa e o que o agente observa) é a primeira decisão. Um exemplo dado é recompensar só no fim ou em metas intermediárias, e essas diferenças podem ter **impacto dramático** no aprendizado.
- **Como usar:**
  - Justificar a grade de parâmetros e a análise de sensibilidade.
  - **Ligação direta com um achado nosso:** cobrar o custo da fila na hora de reter ou aos poucos, passo a passo, é uma escolha de desenho da recompensa. Essa escolha mudou qual método vence, o que é um exemplo concreto da seção 3.1 do levantamento.

### Citadas sem PDF (bibliografia da disciplina e método estatístico)
- **Russell e Norvig (2022)**, *Inteligência Artificial: Uma Abordagem Moderna*, 4ª ed., LTC (bibliografia básica). Especificação do ambiente de tarefa e suas propriedades (episódico × sequencial), processos de decisão de Markov. Usado pelas aulas 2 e 5.
- **Mnih et al. (2015)**, *Nature* 518 (bibliografia complementar). Q-learning com rede neural profunda (DQN). Citar para justificar o uso de tabela: com 50 estados, não há necessidade de aproximar a função valor.
- **Scott e Knott (1974)**, *Biometrics* 30(3). Agrupamento de médias em grupos sem sobreposição, usado por Ottoni et al. (2020). Aplicado às 150 combinações do experimento fatorial.
