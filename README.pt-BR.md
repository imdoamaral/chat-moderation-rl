# Moderação de chat ao vivo com aprendizado por reforço

[English](README.md) | **Português**

Trabalho final da disciplina de Aprendizado por Reforço (PPGCC/UFOP): moderação de chat com Q-learning e SARSA.

## Artigo e slides

- [Artigo](artigo.pdf), versão de 24/12/2026. Acrescenta à entregue em 11/12/2026 a regra flexível, a
  comparação com o bandido UCB e a repetição com o CONDA.
- [Slides](slides.pdf), entregues em 11/12/2026, com correções em 24/12/2026. Não incluem esses acréscimos.

## Onde está cada coisa

| Pasta em `trabalho_final/` | Conteúdo |
|---|---|
| `artigo_latex/` | Fontes do artigo, no modelo de conferência do IEEE |
| `slides_latex/` | Fontes dos slides, em Beamer |
| `codigo/` | Experimento, análise e figuras; o [README](trabalho_final/codigo/README.md) explica como rodar |
| `dados/` | Tabela usada no experimento, sem texto de mensagens nem nomes |
| `referencias/` | Fichamento dos artigos lidos e links para os PDFs |
| `notas/` | Achados fora do artigo |

## Gerar os PDFs

```
cd trabalho_final/artigo_latex && latexmk -pdf artigo.tex
cd trabalho_final/slides_latex && latexmk -pdf slides.tex
```

## Licença

- **Código** (`trabalho_final/codigo/`): [MIT](LICENSE).
- **Artigo, slides e notas**, com os fontes em LaTeX: [CC BY 4.0](LICENSE-paper-slides-and-notes.md), exceto os trechos citados de outras fontes.
- **Dados** (`trabalho_final/dados/`): fora das duas licenças. Os dados servem só para reproduzir este estudo. Não tente identificar os autores das mensagens.
