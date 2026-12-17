# Final report draft (human-written only)

Alexander writes here, in his own words. Claude does not edit this file.
When a section is settled, paste it into Overleaf by hand.
Section order follows `template.tex`; points to cover are in `outline.md`.

## 1. Problem statement


## 2. What you proposed vs. what you accomplished


## 3. Related work


## 4. Your dataset

### 4.1 Data preprocessing

### 4.2 Data annotation


## 5. Baselines

We compared multiple KV cache eviction policies ranging from no eviction (baseline) to recency, random, keynorm, and attention based. The baseline which kept the KV cache fully intact was measured using a Qwen2.5-Math-1.5B-Instruct model against 200 GSM8K test set problems selected at random from the set's 1,319 problems with a seed of 0. For repeatability and comparability across policies, each policy attempted the same 200 randomly selected problems with greedy decoding at 1,024 max tokens. Our baseline had an accuracy of 88.0%, 176/200, with a 95% Wilson interval from 83-92%. Only 2 of the 200 problems, 1%, encountered the 1,024 max token length whereas the median solution length was 296 tokens. Hitting the token cap, at about three times the median solution length, says less about the response running out of room, and more about encountering a failure mode. Specifically, trials reaching the max token length were degenerate, responses that started clean but within the first sentence started repeating the same token until the cap.

For each policy, we applied a property called budget ranging from 16, 32, 64, 128, up to 256 (each doubling the previous).

The budget is the number of tokens the solution can hold before the eviction policy starts removing entries from the cache, never evicting prompt tokens.

These budget values were chosen using the median solution length of 296 tokens such that most of the cache remains intact at max budget while the minimum budget evicts almost everything.

As for the policies, we have a random policy which randomly removes cache entries and acts as our control group to demonstrate comparisons to the other policies.

Second, a recency or oldest policy which removes the oldest cache entries first (excluding the prompt).

Third, we experimented using the keynorm. Taking the average length of a key vector across each layer and attention head for a specific token gives us a keynorm. In the work of Devoto et al. (2024) it was shown that a small keynorm was correlated with receiving more attention later and we used that as a proxy for identifying tokens that should stay in the cache.

And, finally, an attention based eviction method. As a token is generated, each token attends to all the previous tokens in the cache. This policy adds up the attention of each entry, summed over all layers and attention heads and evicts the least attended tokens, protecting the most recent tokens from eviction as recommended by the H2O paper (Zhang et al., 2023).

With regard to tuning, the model was taken off-the-shelf and budgets were fixed before running and reporting all five experimental results. Additionally, we implemented the protected recent-window variant of the keynorm and random policies after seeing their less than 5% accuracy at budget 64 and observing most outputs were looping until they met their token cap.


## 6. Your approach

Unfortunately, none of the eviction policies beat baseline (Table 1). However, the evict oldest policy performed best compared to the other eviction strategies, while all of them had rapidly degrading performance as the budget decreased. For example, notice in Figure 2 that at budget 64 and below we start reaching the max token length for about 99% of plain keynorm and plain random's trials whose solutions eventually degenerate, looping on the same token until reaching the cap.

Notice our oldest policy only lost a single problem from baseline while evicting about 16% of the cache at max budget. At half that budget, 128, the same policy gained 4 problems and lost 19 against the baseline while evicting about 54% of the cache. Finally, observe plain keynorm and plain random whose accuracy never rose above 60% for any of the budgets and lowering to a staggering 0% on the minimum budget with high degeneracy.

Considering the impressively low accuracy, we decided to implement a protected recency window to the keynorm and random eviction methods to understand if those methods could perform better when excluding the most recent tokens from the eviction candidates. After implementing the protected recency window, the keynorm and random methods jumped from near zero to over 20% accuracy at budget 32 and up. There is also considerably less degeneracy at no more than 3.5% of outputs whereas degeneracy was observed on up to 99.5% of solutions without the protected window. Keynorm still never beats random with or without the protected window. Additionally, attention eviction was worse than both keynorm and random at lower budgets while winning over keynorm at higher budgets (128, 256) and still narrowly losing to random throughout. To confirm, oldest is still the best eviction policy from budget 32 up which leaves us pessimistic that we will find good eviction candidates using simple heuristics.

In our first set of trials, run with PyTorch \cite{paszke2019pytorch} on a MacBook GPU (Apple MPS), we noticed about 40 failures could be attributed to mapping numbers from a prompt to a response incorrectly (i.e. 25% in a prompt became 5% in the response!). In response, we increased the precision from bfloat16 to float32 which increased the baseline (no eviction) accuracy from 135 to 176 of 200 (41 problems better). Additionally, we reran all experiments under float32 which is reported herein sampling across 27 settings of the same 200 problems at roughly 36 tokens per second, taking roughly a day to complete an entire result set.


## 7. Error analysis

To understand how our eviction policies failed, we read and labelled 91 failures, categorizing them to compare baseline failures to policy failures. The 91 failures were broken down into 24 baseline failures which is the complement of the 176 of 200 correct answers the baseline produced, and further into two groups of the evict oldest policy (48 at budget 64 and 19 at budget 128) where they answered wrong and the baseline was correct. In the baseline's (no eviction) case, most failures were categorized as misreading the question (11 of 24) and an arithmetic or reasoning error (8 of 24) while less often were looping to the token cap (2) and stranger, three of the baseline's "failures" were not clearly the model's fault: in one the expected answer was actually incorrect and in two the question was ambiguous. In contrast, the evict oldest policy loses to baseline mostly because it lost track of a previous computation which makes perfect sense as those older tokens would be evicted. Even worse, the plain keynorm fails by looping to its token cap on almost every failure it had at budget 64. Ultimately, our eviction policies fail in various ways ranging from predictable such as losing a long-range intermediate result to a degenerate behavior.

Digging further, if we note the baseline solution's length versus the evict oldest policy's budget, we find a clear pattern. For the longer two thirds of solutions, the evict oldest budget decreases the accuracy far more than for the shortest third (Table 2). This follows from the observed failure category as well: the evict oldest simply removed intermediate results from the reasoning and the model could not recover the values to produce the final result. All this shows we need a more sophisticated approach to evicting entries if we want to maintain performance. One future approach could be a probe, perhaps another, smaller model that predicts which cache entries are least likely to affect performance when evicted or perhaps evicting in only some layers as opposed to every entry across the model. This is follow-up work.


## 8. Contributions of group members


## 9. Conclusion

