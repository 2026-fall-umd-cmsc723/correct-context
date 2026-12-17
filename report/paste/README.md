# Paste guide for Overleaf

Each file is one block. Copy the whole file, paste it at the place given, done.
To put a file on the clipboard from the repo root: `pbcopy < report/paste/<file>`

| File | Where to paste in the Overleaf document |
|---|---|
| `1_baselines_eviction.tex` | Section "Baselines", subsection "Eviction": on a new line directly after the `\end{itemize}` that closes the bullet list (just above `\section{Your approach}`). |
| `2_main_experiments.tex` | Under `\subsubsection{Main Experiments}`: on a new line after the sentence "We implement the baseline methods we describe in section ...", above `\subsubsection{Probe-based Eviction}`. |
| `3_error_analysis_eviction.tex` | Section "Error analysis": on a new line directly above `\section{Contributions of group members}`. It brings its own `\subsection{Eviction}` heading. |
| `4_bib_entry.bib` | At the end of the bibliography file (`yourbib.bib`). |

Also upload the three PDFs from `report/figures/` into the Overleaf `figs/` folder:
`accuracy_vs_budget.pdf`, `cap_rate_vs_budget.pdf`, `accuracy_vs_kept.pdf`.

Captions are empty (`\caption{}`) in two tables and three figures; fill them in on Overleaf.
The text is Alexander's, copied from `report/draft.md`; only LaTeX escaping and `\ref` labels were added.
