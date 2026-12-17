# Fixes to lines already in Overleaf (do these before pasting the blocks)

Three small edits in the bullet list under "Baselines > Eviction". Use Overleaf's search (Cmd+F)
to find each line.

## 1. Key-norm bullet: the direction is reversed and the citation is missing

Find:

    we remove KV cache entries with small key norm, following \todo{please add best citation, there are several}

Replace with:

    we remove KV cache entries with large key norm, following \citet{devoto2024l2norm}

Why: Devoto et al. keep the keys with the lowest norm, so the ones removed are the large-norm
ones. That is also what our code does. The bib entry is in `4_bib_entry.bib`.

## 2. Placeholder bullet: delete it

Delete this whole line:

    \item \todo{(will add more from Alex's draft in an hour)}

Why: the text it was waiting for is block 1, which goes below the list.

## 3. Windowed bullet: fill in the window sizes

Find:

    ($W \in \{128, 256, ...\}$ \todo{will add everything we tried},

Replace with:

    ($W \in \{16, 32, 64, 128, 256\}$),

Why: those are the budgets we ran. This also closes a bracket that was left open.
