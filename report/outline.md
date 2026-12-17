# Final report outline

> **READ FIRST (updated 2026-12-15): report the float32 runs, not the bfloat16 ones.**
> The first grid (`MAIN`, `WINDOW`) ran in bfloat16 on the Mac, where the baseline is 135/200. The
> same 200 problems in float32 give 176/200. Of the 65 bfloat16 baseline failures, 40 were a number
> copied wrongly from the question (25% becomes 5%, 23 becomes 3) and 38 of those 40 are solved in
> float32. Everything was rerun in float32 (`F32`, `F32W` below) with one shared baseline. All
> numbers in sections 5-7 are now float32. The bfloat16 runs are worth one sentence in the report
> as a pitfall (see section 6), nothing more.
>
> **All float32 runs finished 2026-12-15.** Tables come from
> `uv run python scripts/combine_summary.py runs/<dir>` (writes `summary_all.csv`).
>
> **Error analysis sheet:** `report/error_analysis.csv`, rebuilt on `F32` (91 failures: 24 baseline,
> 48 `oldest`-64 losses, 19 `oldest`-128 losses). `proposed_tag` and `proposed_note` are Claude's
> reading; `human_tag` was filled in by Alexander on 2026-12-16, who reviewed all 91 rows in batches
> and agreed with every proposed tag. The bfloat16 version is
> kept in `report/bf16/` for reference only.

Points to make for each section of `template.tex`. These are notes, not report text: fragments,
numbers and pointers to the files they come from. Write the prose yourself in `draft.md`.

Tags: **[E]** eviction half, data exists in this repo. **[S]** steering half, needs the steering
team (numbers here are from their 12/12 summary; confirm with Amey and Joshua). **[ALL]** everyone.

Results folders, all under `runs/`:
- `MAIN` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_default/` bfloat16, superseded
- `WINDOW` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_default_rf0.5/` bfloat16, superseded
- `F32` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_eager/` float32: baseline, oldest, keynorm,
  random, attention. **Report these.** Use `summary_all.csv`, not `summary.csv`.
- `F32W` = `evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_eager_rf0.5/` float32, keynorm and random
  with the newest half of the budget protected. **Report these.**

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
- [E] Compare against standard eviction methods: done for recency, random, key-norm and attention
  (H2O-style).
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
- [E] Sample statistics (from `F32/baseline.jsonl`): questions 18-107 words, mean 44. Baseline
  solutions 125-1,024 generated tokens, median 296, mean 311.
- [E] Why it suits the task: needs several chained steps, so later steps depend on numbers produced
  earlier. That dependence is what eviction puts at risk. Answers are exactly checkable.
- [E] Why it is challenging here: budget is in tokens but problems differ in length, so a fixed
  budget is a different fraction of each problem. 140 of 200 baseline solutions exceed 256 tokens;
  197 exceed 128.
- [E] Input/output example: pick 1-2 problems from `F32/baseline.jsonl` (fields `question`,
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

- [E] Full-cache baseline: same model, greedy decoding, 1,024 new-token cap, float32. 88.0%
  (176/200), 95% CI [83, 92]. 1% hit the cap. Median solution length 296 tokens.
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

Table to make (source `F32/summary_all.csv`):

| Budget | oldest | keynorm | random |
|---|---|---|---|
| 16 | 15.5 | 0.0 | 0.0 |
| 32 | 39.5 | 1.0 | 1.0 |
| 64 | 66.0 | 0.5 | 3.0 |
| 128 | 80.5 | 8.5 | 15.0 |
| 256 | 87.5 | 49.5 | 57.5 |

Accuracy in %, 200 problems, float32, full-cache baseline 88.0.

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
- [E] Hardware: MacBook Pro (M4 Max, MPS), float32, about 36 tokens/s for one run. The float32
  grid (27 settings x 200 problems) took roughly a day with up to three runs sharing the GPU.
  [S] Steering ran on UMD Nexus via Slurm.
- [E] Issue found (worth a short paragraph, it cost a full rerun): bfloat16 on MPS silently
  degrades this model. Baseline 135/200 in bfloat16 against 176/200 in float32 on the same
  problems; the extra failures are mostly numbers miscopied from the question. With eager
  attention bfloat16 was worse still (3 of the first 6 right). All reported runs use float32 and
  share one baseline, so every policy is compared on the same footing.
- [E] Result 1 (`F32`): recency degrades smoothly. 256 matches baseline (0 wins, 1 loss) while
  keeping 84% of generated entries. 128 keeps 46% and loses 7.5 points (4 wins, 19 losses,
  p=0.003). 64 keeps 22% and loses 22 points. 32 and 16 fall to 39.5% and 15.5%.
- [E] Result 2 (`F32`): plain `keynorm` collapses. Budget 64: 0.5% accuracy, 98.5% of outputs loop
  to the cap. 128: 8.5%, 79% loop. Even 256 (keeps 78% of entries) is 49.5% with 12.5% looping.
  Budgets 32 and 16: 1.0% and 0.0%.
  Plain `random` collapses the same way: 3.0% at 64 (99.5% loop), 15.0% at 128 (76% loop), 57.5%
  at 256 (16% loop). Budget 32: 1.0%. Budget 16: 0.0% (every output hits the cap).
  Plain `keynorm` is no better than plain `random` and is worse at 128 (5 vs 18 discordant,
  p=0.01) and 256 (16 vs 32, p=0.03).
- [E] Result 3 (`F32W`): protecting the newest half of the budget removes the collapse (looping
  7.5% or less at every budget, 3.5% or less from budget 32 up; outputs hitting the cap 12% or less
  from 32 up, 15.5% and 28.5% at budget 16), so the collapse came from evicting the newest tokens.

| Budget | oldest | attention | keynorm + window | random + window |
|---|---|---|---|---|
| 16 | 15.5 | 16.5 | 17.5 | 21.0 |
| 32 | 39.5 | 20.5 | 23.0 | 25.5 |
| 64 | 66.0 | 39.0 | 45.5 | 48.0 |
| 128 | 80.5 | 68.0 | 62.0 | 71.0 |
| 256 | 87.5 | 85.0 | 84.0 | 85.5 |

  Accuracy in %, baseline 88.0. `attention` protects the newest half of its budget too.
- [E] Result 4: `keynorm` + window never beats `random` + window. At 128 it is worse (12 problems
  only keynorm solved, 30 only random solved, p=0.008); at 32, 64 and 256 no difference (18 vs 23,
  29 vs 34, 2 vs 5).
- [E] Result 5: from budget 32 up, spending the whole budget on recent tokens beats half recent plus
  half selected, for every selector. At budget 16 it does not: `random`+window 21.0%, `keynorm`+window
  17.5%, `attention` 16.5%, `oldest` 15.5%, none of the gaps significant (`oldest` vs `random`+window
  13/24, p=0.10; `keynorm`+window vs `random`+window 9/16, p=0.23). Discordant pairs, `oldest` first:
  vs `random`+window: 46/18 at 32 (p=0.0006), 52/16 at 64 (p<0.0001), 30/11 at 128 (p=0.004), 5/1 at 256 (n.s.).
  vs `keynorm`+window: 47/14 at 32, 60/19 at 64, 45/8 at 128 (all p<0.0001), 8/1 at 256 (p=0.04).
  vs `attention`: 49/11 at 32, 62/8 at 64 (both p<0.0001), 37/12 at 128 (p=0.0005), 7/2 at 256 (n.s.).
- [E] Result 6: `attention` (H2O) does not beat the random selector either. vs `random`+window:
  15/25 at 32 (n.s.), 22/40 at 64 (p=0.03, attention worse), 19/25 at 128 (n.s.), 3/4 at 256 (n.s.). At 16 it ties
  `oldest` (14/12). At 32 and 64 it also hits the cap far more often than `oldest` (44.5% and 25%
  of outputs against 15.5% and 2.5%).
- [E] One-line summary of the eviction half: on this model and task, no scoring rule we tried
  picks old tokens better than chance, and keeping only the most recent tokens is the best policy
  at every budget. At 256 (84% of the generated cache) all windowed policies are within noise of
  baseline, so the memory saving available for free is small.
- [E] Caveats to state: one model, one dataset, 200 problems, greedy; budgets are absolute token
  counts on solutions with median 296 tokens, so 256 evicts little; H2O was designed for long
  prompts, and here the prompt is never evicted.
- Plots (made by `uv run --with matplotlib python scripts/plots.py`, files in `report/figures/` as
  PDF and PNG):
  `eviction_accuracy_vs_budget` (one line per policy, 95% intervals, baseline band),
  `eviction_cap_rate_vs_budget` (share of outputs hitting the token cap),
  `eviction_accuracy_vs_kept` (same accuracies against the share of generated cache kept).
  Dashed lines are the policies without a protected recent window.

## 7. Error analysis

Counts below are automatic, from flags in the .jsonl files. The template asks for a manual
analysis of 100-200 failures; the lists of failed problems are ready for someone to read.

- [E] Baseline failures: 24 of 200. 2 hit the cap and 1 had no answer, so the baseline mostly
  fails by finishing with a wrong number.
- [E] Two failure modes under eviction, with different causes:
  - Collapse into repetition: plain `keynorm`-64, 173 of 175 losses loop to the cap; `keynorm`-128,
    133 of 159. Outputs end in one digit repeated hundreds of times.
  - Wrong answer, completed normally: `oldest`-64, 46 of 48 losses finished with a wrong answer;
    `oldest`-128, 19 of 19; `attention`-128, 41 of 42.
- [E] Small budgets mix both: `oldest`-16, 57 of 147 losses hit the cap; `oldest`-32, 25 of 99;
  `attention`-32, 69 of 136; `attention`-64, 39 of 99.
- [E] Length effect (problems split into thirds by baseline solution length):

| Baseline length | Baseline acc | oldest-128 | oldest-64 | attention-128 |
|---|---|---|---|---|
| 125-263 tokens | 92.5 | 91.0 | 85.1 | 86.6 |
| 264-334 tokens | 94.0 | 82.1 | 64.2 | 64.2 |
| 335-1,024 tokens | 77.3 | 68.2 | 48.5 | 53.0 |

  Short solutions are nearly untouched at 128; damage concentrates in the longer ones.
- [E] Manual tags (all 91 confirmed by Alexander, 2026-12-16; `human_tag` in `error_analysis.csv`):

| Tag | Baseline (24) | oldest-64 losses (48) | oldest-128 losses (19) |
|---|---|---|---|
| lost_earlier_result | 0 | 37 | 13 |
| reasoning | 8 | 7 | 4 |
| misinterpretation | 11 | 1 | 1 |
| degenerate (loop to cap) | 2 | 2 | 0 |
| answer_format | 0 | 1 | 1 |
| gold_questionable | 3 | 0 | 0 |

  The 3 `gold_questionable` rows, checked against the dataset's own worked solutions: one is a
  plain dataset error (test item 454: solution says 4 + 1 = 5 apples a day, so 150; correct is 240),
  two are ambiguous questions where the model took the other reasonable reading (187: compound vs
  simple interest; 93: 10% faster speed vs 10% less time).

  `lost_earlier_result`: the solution computes a value correctly, then a later step uses a
  different number for it (often after restating a step it already did). It accounts for about
  three quarters of the eviction losses and none of the baseline failures. Baseline failures are
  instead misreadings of the question and ordinary reasoning slips.
- [E] Things seen while reading that may be worth a sentence: steps get repeated ("Next, we
  calculate..." for a quantity already computed) once the first computation leaves the window;
  the final sum is where the wrong value usually appears; proper names drift in a few outputs
  (the prompt is never evicted, so the name is still available, yet the model stops copying it).
- [E] Manual analysis to do: read the 48 `oldest`-64 losses and the 19 `oldest`-128 losses. Label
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
  neither key-norm nor accumulated attention selects older tokens better than random selection.
- [E] Practical reading: a recency window of about the median solution length is nearly free but
  saves little (256 keeps 84%); keeping 46% of the cache (budget 128) costs 7.5 points.
- [E] Surprise worth naming: two published importance scores tie with or lose to random here.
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
