# Final report outline

> **READ FIRST (found 2026-12-14): the main grid's baseline is depressed by a precision problem.**
> On the same 200 problems the model scores 135/200 in bfloat16 (the setting used for the MAIN and
> WINDOW runs on the Mac) and 176/200 in float32 (the setting used for the ATTN run). Reading the 65
> bfloat16 baseline failures shows 40 are a number copied wrongly from the question (25% becomes 5%,
> 23 becomes 3); 38 of those 40 are solved correctly in float32. Until MAIN and WINDOW are rerun in
> float32, treat every accuracy number below as provisional. The direction of the eviction effects
> may hold, but the sizes and the baseline cannot be reported as they stand.
>
> **Error analysis sheet:** `report/error_analysis.csv` (116 failures; `proposed_tag` is Claude's
> reading, `human_tag` is empty for the annotator). Proposed counts: baseline 65 = 40 misread_number,
> 12 misinterpretation, 9 reasoning, 2 degenerate, 2 gold_questionable. oldest-b64 losses 35 = 26
> lost_earlier_result, 7 reasoning, 1 degenerate, 1 misread_number. oldest-b128 losses 16 = 12
> lost_earlier_result, 2 reasoning, 1 misread_number, 1 answer_format.


Points to make for each section of `template.tex`. These are notes, not report text: fragments,
numbers and pointers to the files they come from. Write the prose yourself in `draft.md`.

Tags: **[E]** eviction half, data exists in this repo. **[S]** steering half, needs the steering
team (numbers here are from their 12/12 summary; confirm with Amey and Joshua). **[ALL]** everyone.

Results folders, all under `runs/`:
- `MAIN` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_default/` (summary.csv, one .jsonl per setting)
- `WINDOW` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_default_rf0.5/`
- `ATTN` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_eager/` (running as of 12/14)

## Requirements from the template (check before submitting)

- [ ] At least 8 pages excluding references, no filler
- [ ] Related work: at least 10 citations, at most 1.5 columns, reads as a story and not a list
- [ ] "Proposed vs. accomplished": at most one column, struck-through list format
- [ ] Multiple tables and/or plots with numbers
- [ ] Dataset section shows a couple of input/output pairs
- [ ] Any model-generated text goes in a figure (image), never in a table or in the body text
- [ ] Approach section names which files implement what we wrote ourselves
- [ ] Baselines section describes the train/validation/test split and how hyperparameters were set
- [ ] 100% Human on Pangram; limited submission attempts
- [ ] Public code link or zip emailed to the instructors, with a detailed README, no large data files
- [ ] Due Dec 18, 11:59pm ET, on Gradescope

## 1. Problem statement

- [ALL] Small language models reasoning step by step on math: long traces, errors, loops. Goal as
  titled: manage the KV cache to improve or preserve reasoning.
- [ALL] Two ways of editing the cache, one question each. Steering: can adding a direction to cache
  entries improve reasoning? Eviction: how much of the cache does the reasoning need, and which part?
- [E] Motivation for eviction: cache grows one entry per layer per generated token. For this model
  that is 28 layers x 2 KV heads x 128 dims x (key + value) = 14,336 numbers per token, about 28 KB
  in 16-bit floats. Median solution in our sample is 311 tokens.
- [E] Framing to settle with the team: the proposal framed eviction as removing erroneous steps to
  help the model. What was run measures how much cache the model can lose before it is hurt. Say
  which question the report answers.
- [ALL] One-sentence preview of findings: steering null within noise [S]; for eviction, recency
  determines accuracy and key norm adds nothing over random [E].

## 2. What you proposed vs. what you accomplished

Source for the proposed items: `project-proposal.tex` contribution list (around lines 89-107) and
schedule (lines 370-371). Check the submitted PDF, since the .tex has commented-out drafts.

- [S] Mean-difference and cPCA steering vectors: done. SAE-guided steering: confirm status.
- [S] Steering improves accuracy: not achieved (null result). Brief reason belongs here.
- [E] Compare against standard eviction methods: done for recency, random, key-norm; attention
  (H2O-style) running.
- [E] Probe-based eviction (probe confidence selects entries to evict): not done. Reason to state
  briefly (time; eviction was scheduled as a one-week "if time permits" item).
- [E] Eviction combined with steering: not done.
- [E] Layer-wise eviction analysis: code exists (`--layers`), not yet run. Decide whether to run.
- [ALL] Models and datasets: proposal listed more than were used. Used: Qwen2.5-Math-1.5B; GSM8K
  for eviction, MATH-500 and PRM800K for steering. Note the change.
- [ALL] Significant change since proposal: eviction became a budget study, not error removal.

## 3. Related work

Verify every reference against the paper itself before citing. Several are from the proposal's
bibliography; the rest I am recalling and may have details wrong.

Suggested story arc (three short movements, then the gap we fill):
1. Activation steering, then steering applied to the KV cache.
   - Belitsky et al., arXiv 2507.08799 (cache steering; the handoff notes an author mismatch to check)
   - earlier activation-steering work the steering team cites [S]
2. Compressing or evicting the KV cache to save memory.
   - H2O, Zhang et al. 2023: accumulated attention plus a recent window. Source of `attention`.
   - Devoto et al. 2024: low key norm correlates with attention. Source of `keynorm`.
   - StreamingLLM, Xiao et al. 2024: keep initial tokens plus a recent window. Closest published
     relative of our `oldest` (we keep the whole prompt plus a recent window).
   - Scissorhands, Liu et al. 2023, and FastGen, Ge et al. 2024: other importance-based schemes.
   - Dynamic Context Pruning, Anagnostidis et al.; Token Skipping, Chen et al. (in proposal bib)
3. Shortening or pruning reasoning traces.
   - PENCIL, Fan et al. 2025; InftyThink, Yan et al.; LightThinker, Zhang et al. 2025;
     Think Clearly, Zhou et al. 2025 (all in proposal bib)
4. Benchmarks and model: GSM8K (Cobbe et al. 2021), MATH (Hendrycks et al. 2021), PRM800K
   (Lightman et al. 2023), Qwen2.5 / Qwen2.5-Math.
- Gap to state: eviction papers mostly evaluate long-context language tasks; we test whether their
  scores still help when the thing being evicted is the model's own multi-step arithmetic.
- How ours differs from H2O and Devoto et al.: small math-tuned model, generated tokens only,
  prompt never evicted, paired design with a random control at every budget.

## 4. Your dataset

- [E] GSM8K: grade-school word problems, single numeric answer, worked solutions. Test split has
  1,319 problems. We use a seeded sample of 200 (`--seed 0`), same 200 for every setting.
- [E] Sample statistics (from `MAIN/baseline.jsonl`): questions 18-107 words, mean 44. Baseline
  solutions 117-1,024 generated tokens, median 311, mean 323.
- [E] Why it suits the task: needs several chained steps, so later steps depend on numbers produced
  earlier. That dependence is what eviction puts at risk. Answers are exactly checkable.
- [E] Why it is challenging here: budget is in tokens but problems differ in length, so a fixed
  budget is a different fraction of each problem. 140 of 200 baseline solutions exceed 256 tokens;
  199 exceed 128.
- [E] Input/output example: pick 1-2 problems from `MAIN/baseline.jsonl` (fields `question`,
  `answer`). The question is human-written dataset text and can go in the body; the model's
  solution must be an image.
- [S] MATH-500 (500 problems) for steering evaluation; PRM800K step pairs (2,000 pairs: 1,803
  train, 197 dev) for building steering vectors.

### 4.1 Data preprocessing
- [E] Gold answer = text after `####` in the GSM8K solution. Prompt = question plus the instruction
  "Please reason step by step, and put your final answer within \boxed{}." in the user turn of the
  model's chat template.
- [E] Answer extraction (`grading.py`): last `\boxed{}`, else `####`, else last number. Normalised
  (commas, units, `$`, `%`), compared numerically with relative tolerance 1e-6.
- [S] How PRM800K pairs were selected and split.

### 4.2 Data annotation
- No human annotation so far. Either delete the subsection or use it for the manual error
  analysis in section 7 if we label failures by hand.

## 5. Baselines

- [E] Full-cache baseline: same model, greedy decoding, 1,024 new-token cap. 67.5% (135/200),
  95% CI [61, 74]. 1% hit the cap.
- [E] Random eviction: the control. Any scored policy must beat it at equal budget.
- [E] Recency (`oldest`): simplest non-trivial policy; needs no information about the tokens.
- [E] Why these: they separate "how many entries" from "which entries".
- [E] Hyperparameters: budgets 16/32/64/128/256 chosen in advance as a doubling ladder that
  brackets the median solution length. Greedy decoding, so no sampling parameters. Seed 0.
- [E] Split: nothing is trained or tuned for eviction; GSM8K test is used for evaluation only.
  We report the whole grid and do not pick a best budget.
- [E] Caution to state honestly: the recent-window follow-up (window = half the budget, the H2O
  default) was designed after seeing the main grid on the same 200 problems. The comparisons
  between policies are therefore exploratory. A clean fix: rerun the final comparison on a fresh
  200-problem sample (different seed).
- [S] Steering baselines: unsteered model 76.4% on MATH-500; norm-matched random vector 76.2%.
  Vectors built on PRM800K train, layer and strength chosen on dev (confirm with the team).

Table to make (source `MAIN/summary.csv`):

| Budget | oldest | keynorm | random |
|---|---|---|---|
| 16 | 14.0 | 1.0 | 0.0 |
| 32 | 29.0 | 0.5 | 1.5 |
| 64 | 50.5 | 0.5 | 1.5 |
| 128 | 60.0 | 3.0 | 9.0 |
| 256 | 67.0 | 39.5 | 47.5 |

Accuracy in %, 200 problems, full-cache baseline 67.5.

## 6. Your approach

- [S] Steering method, vectors, layer 18, alpha 0.25, results: mean-difference 74.6%, cPCA 75.2%
  against baseline 76.4% and random 76.2% on MATH-500. Null result within noise.
- [E] Mechanism: after each generated token, if generated entries exceed the budget, score them
  and delete the lowest-scoring from every layer. Prompt entries are never evicted.
- [E] Policies beyond the baselines: `keynorm` (keep low key L2 norm, averaged over layers and
  heads); `attention` (accumulated attention, newest half of budget protected).
- [E] Two removal modes: `drop` (delete rows, real memory saving) and `mask` (hide with an
  attention mask; allows per-layer eviction). A test checks they give identical outputs.
- [E] Position handling: explicit position ids, so surviving entries keep their original positions.
- [E] Evaluation design: paired (same problems, greedy), Wilson 95% intervals, exact McNemar test
  on problems that flipped relative to the baseline.
- [E] Files we wrote: `src/correct_context/eviction.py` (policies, both modes), `generate.py`
  (decode loop with intervention hooks), `sweep.py` (grid, resume, statistics), `grading.py`,
  `metrics.py`, `evaluate.py`, `models.py`, `data.py`; tests in `tests/` (22). Existing libraries:
  PyTorch, Hugging Face transformers and datasets. Disclose AI coding assistance as the course allows.
- [E] Hardware: MacBook Pro (Apple silicon, MPS), bfloat16, about 60 tokens/s; the main grid
  (16 settings x 200 problems) took roughly 9 hours. [S] Steering ran on UMD Nexus via Slurm.
- [E] Issue found: reading attention weights (eager attention) in bfloat16 on MPS broke the model
  (3 of the first 6 baseline problems right, against 6 of 6 normally). Fixed by running attention
  sweeps in float32. Consequence: `ATTN` has its own baseline; compare drops from baseline.
- [E] Result 1 (`MAIN`): recency degrades smoothly. 256 matches baseline (1 win, 2 losses) while
  keeping 82% of generated entries. 128 keeps 44% and loses 7.5 points (1 win, 16 losses, p=0.0003).
- [E] Result 2 (`MAIN`): `keynorm` and `random` collapse. At budgets up to 64, 99-100% of outputs
  loop to the cap.
- [E] Result 3 (`WINDOW`): protecting the newest half of the budget removes the collapse
  (looping under 5%), so the collapse came from evicting the newest tokens.

| Budget | oldest | keynorm + window | random + window |
|---|---|---|---|
| 32 | 29.0 | 16.0 | 16.5 |
| 64 | 50.5 | 30.5 | 34.0 |
| 128 | 60.0 | 48.5 | 57.0 |
| 256 | 67.0 | 64.5 | 66.5 |

- [E] Result 4: `keynorm` + window never beats `random` + window; at 128 it is worse (9 problems
  only keynorm solved, 26 only random solved, p=0.006).
- [E] Result 5: spending the whole budget on recent tokens is at least as good as half recent plus
  half selected. `oldest`-64 beats `random`+window-64 (48 vs 15 discordant, p<0.0001).
- [E] Result 6 (pending): `attention` rows from `ATTN`.
- Plots to make: (a) accuracy vs budget, log-2 x axis, one line per policy, baseline as a
  horizontal band with its CI; (b) truncation or loop rate vs budget; (c) accuracy vs fraction of
  cache kept, which puts all policies on a memory axis.

## 7. Error analysis

Counts below are automatic, from flags in the .jsonl files. The template asks for a manual
analysis of 100-200 failures; the lists of failed problems are ready for someone to read.

- [E] Baseline failures: 65 of 200. Only 2 hit the cap and 1 had no answer, so the baseline
  mostly fails by finishing with a wrong number.
- [E] Two failure modes under eviction, with different causes:
  - Collapse into repetition: `keynorm`-64, 133 of 134 losses loop to the cap; `random`-64, 132 of
    132. Outputs end in one digit repeated hundreds of times.
  - Wrong answer, completed normally: `oldest`-64, 34 of 35 losses finished with a wrong answer;
    `oldest`-128, 15 of 16.
- [E] Recency at small budgets mixes both: `oldest`-16, 40 of 113 losses loop; `oldest`-32, 20 of 81.
- [E] Length effect (problems split into thirds by baseline solution length):

| Baseline length | Baseline acc | oldest-128 | oldest-64 |
|---|---|---|---|
| 117-271 tokens | 71.6 | 71.6 | 65.7 |
| 273-346 tokens | 76.1 | 64.2 | 55.2 |
| 347-1,024 tokens | 54.5 | 43.9 | 30.3 |

  Short solutions are untouched at 128; damage concentrates in the longer ones.
- [E] Manual analysis to do: read the 35 `oldest`-64 losses and the 16 `oldest`-128 losses. Label
  each: lost an earlier number, restarted the problem, changed method, arithmetic slip unrelated
  to eviction. Hypothesis to test: the model needs a quantity computed more than a budget ago.
- [E] Also worth reading: the wins (problems eviction fixed). Few (1-6 per setting); do they share
  anything, such as the baseline looping?
- [E] Any example completions shown must be screenshots or rendered images.
- [S] Steering error analysis: collapse rare in baseline (1.2% hit the cap); loop metrics hit_max,
  end_loop, repeated_32gram, fuzzy_step_loop.

## 8. Contributions of group members

- Each member writes their own line. For Alexander, items that are documented in this repo:
  evaluation harness, eviction implementation and tests, the GSM8K eviction grid, the
  recent-window follow-up, analysis of failure modes, report sections on eviction.
- Despoina and Dileesha ran eviction baselines separately; their code and results are not in this
  repo. Reconcile before writing this section.

## 9. Conclusion

- [E] Takeaway: for this model and task, how many recent tokens are kept decides accuracy;
  key-norm selection of older tokens does no better than random selection.
- [E] Practical reading: a recency window of about the median solution length is nearly free but
  saves little; halving the cache costs about 7 points.
- [E] Surprise worth naming: a published importance score ties with or loses to random here.
  Offer hypotheses, not conclusions (math-tuned small model; arithmetic depends on local context;
  our key-norm averages over layers and heads).
- [S] Steering takeaway: null result; what that says about mean-difference and cPCA directions.
- [ALL] What was hard: the steering null; precision problems on MPS; comparing across the two
  halves when they used different datasets and prompt formats.
- [ALL] Limits to state: one model, one dataset per half, 200 problems for eviction, policy
  comparisons exploratory.
- Future: the proposal's probe-guided eviction; eviction plus steering; layer-wise eviction;
  MATH-500 for eviction in the steering format; more models; ratio budgets so each problem loses
  the same fraction.
