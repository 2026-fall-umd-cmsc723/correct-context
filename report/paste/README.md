# Paste guide for Overleaf

Do the steps in order. Each numbered file is one block: copy the whole file, paste it at the
place given. To put a file on the clipboard from the repo root: `pbcopy < report/paste/<file>`

| Step | File | What to do in Overleaf |
|---|---|---|
| 0 | `0_fix_existing_lines.md` | Two small edits to bullets already in the document (find and replace). Read the file. |
| 1 | `1_baselines_eviction.tex` | Section "Baselines", subsection "Eviction": paste on a new line directly after the `\end{itemize}` that closes the bullet list (just above `\section{Your approach}`). |
| 2 | `2_main_experiments.tex` | Under `\subsubsection{Main Experiments}`: paste on a new line after the sentence "We implement the baseline methods we describe in section ...", above `\subsubsection{Probe-based Eviction}`. |
| 3 | `3_error_analysis_eviction.tex` | Section "Error analysis": paste on a new line directly above `\section{Contributions of group members}`. It brings its own `\subsection{Eviction}` heading. |
| 4 | `4_bib_entry.bib` | Paste at the end of the bibliography file (`yourbib.bib`). Two entries: PyTorch and Devoto et al. |
| 5 | figures | Upload the three PDFs from `report/figures/` into the Overleaf `figs/` folder: `eviction_accuracy_vs_budget.pdf`, `eviction_cap_rate_vs_budget.pdf`, `eviction_accuracy_vs_kept.pdf`. |

Captions are empty (`\caption{}`) in two tables and three figures; fill them in on Overleaf.
The text is Alexander's, copied from `report/draft.md`. Added: LaTeX escaping, `\ref` and `\cite`
commands, and two linking phrases in block 1 ("For the main experiments," and "(the windowed
eviction above with every prompt entry protected)").
