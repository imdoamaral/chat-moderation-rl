> [!NOTE]
> The paper, slides, code and notes are in Portuguese.

# Live chat moderation with reinforcement learning

**English** | [Português](README.pt-BR.md)

Chat moderation with Q-learning and SARSA. Final project for the Reinforcement Learning course, master's program in Computer Science (PPGCC/UFOP, Brazil).

## Paper and slides

- [Paper](artigo.pdf), version of December 24, 2026. It adds to the one submitted on December 11, 2026 the
  flexible rule, the comparison with the UCB bandit and the replication on CONDA.
- [Slides](slides.pdf), submitted on December 11, 2026, with corrections made on December 24, 2026. They do not include
  these additions.

## Where things are

| Folder in `trabalho_final/` | Contents |
|---|---|
| `artigo_latex/` | Paper sources, in the IEEE conference template |
| `slides_latex/` | Slide sources, in Beamer |
| `codigo/` | Experiment, analysis and figures; the [README](trabalho_final/codigo/README.md) explains how to run them |
| `dados/` | Table used in the experiment, without message text or names |
| `referencias/` | Reading notes on the papers and links to the PDFs |
| `notas/` | Findings not included in the paper |

## Building the PDFs

```
cd trabalho_final/artigo_latex && latexmk -pdf artigo.tex
cd trabalho_final/slides_latex && latexmk -pdf slides.tex
```

## License

- **Code** (`trabalho_final/codigo/`): [MIT](LICENSE).
- **Paper, slides and notes**, including the LaTeX sources: [CC BY 4.0](LICENSE-paper-slides-and-notes.md), except for passages quoted from other sources.
- **Data** (`trabalho_final/dados/`): not covered by either license. The data is provided only to reproduce this study. Do not try to identify the authors of the messages.
