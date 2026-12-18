# Documentation

| File | Content |
|---|---|
| `paper/No_Signal_No_Gain_IEEE.docx` | the paper, IEEE conference format (Word) |
| `paper/No_Signal_No_Gain_IEEE.pdf` | the same paper as PDF |
| `paper/ieee_source/` | how the Word paper is built: `content.js` (text), `refs.js` (references, alphabetical), `build.js` (layout, `node build.js out.docx`), and `figures/` (charts, network diagram and equations) |
| `paper/No_Signal_No_Gain_extended_report.pdf`, `.docx` | the full-length report with every result and table |
| `paper/latex/` | LaTeX source of the extended report: `main.tex`, `references.bib`, `figures/` (diagrams, charts and `make_figures.py`) |
| `presentation/No_Signal_No_Gain_presentation.pptx` | slides of the final presentation |

The extended report compiles with `latexmk -pdf main.tex` (pdfLaTeX and BibTeX) inside `paper/latex/`.
