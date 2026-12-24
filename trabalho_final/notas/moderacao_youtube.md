# O que se sabe sobre a moderação do chat ao vivo do YouTube

Consulta em 08/12/2026 às páginas oficiais de ajuda do YouTube (em inglês). O sistema é fechado: as páginas descrevem as opções disponíveis para o criador, não o funcionamento interno do classificador. Nenhuma página mostra data de atualização.

Páginas consultadas:
- [Moderate live chat](https://support.google.com/youtube/answer/9826490?hl=en) — `youtube_moderar_chat`
- [Manage your channel's moderation settings](https://support.google.com/youtube/answer/16622701?hl=en)
- [How to use moderation tools for live chat](https://support.google.com/youtube/answer/10888907?hl=en) — `youtube_ferramentas_chat`
- [Learn about comment settings](https://support.google.com/youtube/answer/9483359?hl=en) — `youtube_config_comentarios`
- [Learn about Live Chat](https://support.google.com/youtube/answer/15268877?hl=en)

## 1. Retenção automática de mensagens ("hold potentially inappropriate messages")

- **É opcional:** "If you opt in, live chat messages that our system identifies will be held". O criador escolhe o nível:
  - **None:** não retém nada.
  - **Basic:** retém mensagens potencialmente inadequadas.
  - **Strict:** retém uma faixa mais ampla dessas mensagens.
- **A decisão final é humana:** "You have the final decision whether to show or hide these chat messages."
- **Ações sobre uma mensagem retida:** SHOW (mostrar), HIDE (ocultar) ou nenhuma ação.
- **Sem ação, a mensagem continua oculta:** "If you take no action: Chat messages remain hidden from viewers." **Confirma a experiência do Israel:** a mensagem retida e ignorada nunca aparece.
- **Mensagem liberada volta no horário original:** "displayed in the chat stream at the original time that they were entered." *Interpretação nossa, a declarar como tal:* num chat rápido, uma mensagem liberada minutos depois entra lá atrás no histórico e quase ninguém a vê. Isso apoia tratar a demora como custo e usar um prazo.
- **Quem altera as configurações automáticas:** o dono do canal ou um moderador gerente ("managing moderator"). A página não diz explicitamente se moderadores comuns revisam as mensagens retidas.
- **Precisão:** "No system is perfect". A página não diz como o sistema identifica as mensagens, nem para quais idiomas funciona.

## 2. Palavras bloqueadas e links

- **No chat ao vivo, bloqueia direto, sem reter:** "Live chat messages containing or closely matching these terms will also be blocked." A lista é criada pelo criador no YouTube Studio e vale também para termos "parecidos" ("closely matching").
- **Links:** "Live chat messages with URLs are also blocked" (quando a opção está ativa).
- Para **comentários** de vídeo, mensagens com palavras bloqueadas vão para a aba "Held" e podem ser aprovadas. **Para o chat ao vivo, nenhuma página diz** se a mensagem bloqueada pode ser vista ou aprovada.
- **Consequência para o modelo:** o YouTube tem bloqueio automático, mas só por listas definidas pelo criador (palavras e links). A lista começa vazia, o que é coerente com "por padrão nunca bloqueia". O cenário de 3 ações corresponde ao uso do catálogo como lista de palavras bloqueadas. Por isso acrescentamos a regra "lista bloqueia" ao cenário.

## 3. Outras ferramentas (fora do nosso modelo, que decide mensagem a mensagem)

- **Moderadores:** comum e gerente ("standard" e "managing"). Ficam no cargo até o criador removê-los.
- **Ações sobre mensagens publicadas:** apagar (permanente, com as respostas), suspensão temporária do usuário (10 s, 1 min, 5 min, 10 min, 30 min ou 24 h) e ocultar o usuário no canal (sem avisá-lo).
- **Modos do chat:** lento (intervalo mínimo entre mensagens de cada usuário), só inscritos (com tempo mínimo de inscrição), só membros e "comentário ao vivo" (só usuários aprovados).
- **Top chat:** filtro para quem assiste que deixa de mostrar conteúdo que o YouTube julga pouco relevante, sem removê-lo.
- **Diretrizes da comunidade:** com base em denúncias, o YouTube pode desligar o chat de uma transmissão. As páginas não dizem que ele remove mensagens do chat automaticamente, independentemente das configurações do criador.

## 4. Limites do que se pode saber

- O classificador é fechado: não se sabe o que ele considera "potencialmente inadequado", nem a diferença real entre Basic e Strict. Por isso o nosso modelo usa detectores abertos (BERTweet.BR, Detoxify, HateBR) como substitutos da nota do YouTube.
- O Institute for Strategic Dialogue (ISD) relata que o YouTube não oferece acesso efetivo a dados do chat ao vivo para pesquisa ([relatório sobre Super Chats](https://www.isdglobal.org/digital_dispatches/youtube-profits-from-misinformation-and-calls-for-violence-via-super-chats/)). Isso reforça a escolha por simulação.

## 5. O que muda no nosso modelo

| Fato documentado | Como entra no modelo |
|---|---|
| A máquina só retém; o humano decide | Modelo principal com 2 ações (publicar, reter) |
| Retida sem ação continua oculta | Retida não revista dentro do prazo = nunca aparece |
| Liberada volta no horário original | Custo de espera e prazo (interpretação nossa) |
| Níveis None / Basic / Strict | Equivalem a limites fixos na nota; o agente aprende o seu próprio "nível", ajustado à fila |
| Palavras bloqueadas são bloqueadas direto | Cenário de 3 ações e regra "lista bloqueia" |
| Suspensões, ocultar usuário, modo lento | Fora do escopo; declarar como limitação (decisões por usuário, não por mensagem) |
