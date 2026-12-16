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


## 6. Your approach


## 7. Error analysis


## 8. Contributions of group members


## 9. Conclusion

