# Adaptive Cost-Aware Query Routing for LLMs

When does it pay to route a query to a cheaper LLM, and what signal should drive that decision? This project measures it end to end on real model calls (nothing simulated or estimated): three Groq-hosted models, four benchmarks, real per-token prices, and a statistical comparison against the right baseline, which is randomly mixing the cheap and the expensive model. A second pool of two Gemini models, with a much larger price and accuracy gap, is reported after the Groq results.

**Status:** complete. Main benchmark (510 questions x 3 models), held-out validation, HumanEval (164 problems x 3 models) and a second model pool on Gemini (275 multiple-choice questions x 2 models) are all done.

**Headline:** on the Groq pool (1.3x realized price ratio, no accuracy gap beyond truncation) routing does not beat random mixing at real prices. On the Gemini pool (85x cost ratio, 15-point accuracy gap) a learned embedding router beats random mixing by 3 to 5 accuracy points at 20 to 50% of questions escalated in cross-validation; a frozen test on later questions agrees in direction but is weaker and mostly not distinguishable from zero.

## Model pool and benchmark

| tier | model | price per 1M tokens (prompt / completion) |
|---|---|---|
| small | openai/gpt-oss-20b | $0.075 / $0.30 |
| large | openai/gpt-oss-120b | $0.15 / $0.60 |
| premium | qwen/qwen3.8-27b | $0.80 / $4.00 |

- 510 questions, seed 42: MMLU 80, GSM8K 80, MMLU-Pro 200, MATH-500 numeric-answer subset 150.
- Every question is answered by every model, scored programmatically. Cost is computed from the token counts the API returns.
- Each call is capped at 4096 completion tokens. A truncated answer counts as wrong, and truncation rates are reported.

## Findings (510 questions: 80 MMLU, 80 GSM8K, 200 MMLU-Pro, 150 MATH)

| policy | accuracy | cost |
|---|---|---|
| always-small | 0.827 | $0.1321 |
| always-large | 0.886 | $0.1740 |
| always-premium | 0.812 | $0.7800 |
| oracle (any of the 3 correct) | 0.939 | - |

1. **A learned router does not robustly beat random mixing at real prices.** Correctness predictors on MiniLM question embeddings reach AUC 0.64 for the small model (0.5 is chance). Adding the small model's own output length gives 0.70 alone and 0.81 combined with the embedding. With the decision threshold chosen on training folds only, none of these policies beats randomly mixing small and large at the same accuracy: five of the six 95%/98%-target comparisons have confidence intervals that include zero, and the sixth (embedding + length cascade at the 95% target: +3.6 points of large cost, CI [+0.2, +10.5]) is not robust to multiple comparisons.
2. **Large's advantage is mostly finishing.** 31 of 510 small answers (6.1%) hit the 4096-token cap (MATH 12/150, MMLU-Pro 19/200, none on MMLU or GSM8K). Small is 0% correct on those, large is 84%. On answers that finished, small is 0.881 and large 0.889.
3. **A one-line rule captures it:** escalate to large only if small hits the cap. Accuracy 0.878, which is 99.1% of always-large (paired test vs always-large: 14 vs 18 discordant questions, McNemar p = 0.60).
4. **Whether it saves money depends on how much costlier the large model is.** The ratio below is the measured cost of large over small on this benchmark. Large's per-token price is 2x small's, but it spends fewer reasoning tokens, so the realized ratio at real prices is 1.3x. Other rows scale large's price (hypothetical; accuracy and token counts stay measured):

| large/small cost ratio | saved vs always-large | vs random mix at same accuracy (pts of large cost, 95% CI) |
|---|---|---|
| 1.3x (real) | 3.6% | +0.0 [-9.4, +11.0] |
| 1.6x | 18.8% | +13.3 [+1.6, +25.3] |
| 2.0x | 28.9% | +22.1 [+8.5, +34.9] |
| 2.6x | 41.5% | +33.1 [+16.7, +47.0] |
| 5.3x | 60.5% | +49.4 [+28.6, +65.6] |
| 21.1x | 74.8% | +61.8 [+37.2, +79.6] |

   The rule is neutral at the real 1.3x ratio and significantly better than mixing from about 1.6x.
5. **Why:** a cascade pays for the small call on every question, so it beats mixing only if it escalates fewer than (1 - cost_small / cost_large) as many questions as mixing needs for the same accuracy. That is easy when the big model is clearly costlier and hard when it is barely costlier.

### Held-out validation

The rule was frozen in git (commit e1ca13d) after the first 342 questions were labelled and before the remaining 168 were. On those 168 (MATH 68, MMLU-Pro 100; no MMLU or GSM8K rows, since all of those were in the first 342): always-small 0.815, always-large 0.869, cascade 0.869 (4 vs 4 discordant questions, p = 1.0). 11 small answers (6.5%) hit the cap; small got none right, large 82%. Versus random mixing: +1.1 [-14.9, +17.5] at the real cost ratio (1.4x on this subset), +34.9 [+11.2, +52.1] at 2.8x, +65.4 [+29.8, +82.8] at 22.1x. The pattern matches the development set.

Honesty notes:
- The cap rule was found by inspecting the development set (a learned token-count model turned out to learn mostly "hit the cap"), then frozen and tested on unseen questions.
- Price multipliers are hypothetical. Accuracy and token counts are measured.
- The held-out subset contains only MATH and MMLU-Pro, so its truncation rate is higher than the full set's.

### Code (HumanEval, 164 problems, all three tiers)

| tier | pass | truncated | mean completion tokens | cost |
|---|---|---|---|---|
| small | 0.988 (162/164) | 2 | 647 | $0.0347 |
| large | 0.988 (162/164) | 0 | 483 | $0.0533 |
| premium | 0.957 (157/164) | 0 | 211 | $0.1625 |

Small and large pass exactly the same 162 problems; the other two fail on every model (oracle = 162/164). With no accuracy gap there is nothing for a router to exploit: always-small is about 35% cheaper than always-large at identical accuracy, and the cap rule saves 30.5% because it pays for two escalations that do not help. Routing needs both a price gap and an accuracy gap. On MATH and MMLU-Pro the accuracy gap comes almost entirely from truncation; on HumanEval there is none.

Generated code runs against the official tests in a locked-down subprocess. The grader was checked by running all 164 canonical solutions (all pass) plus two negative controls (src/check_harness.py). These runs happened after the rule was frozen.

## Second pool: Gemini (275 multiple-choice questions)

The Groq pool has almost no price gap and no accuracy gap beyond truncation, so there was little for a router to exploit. A second pool pairs a cheap non-thinking model with a costlier thinking model from the same family:

| tier | model | list price per 1M tokens (input / output incl. thinking) |
|---|---|---|
| small | gemini-3.1-flash-lite | $0.25 / $1.50 |
| large | gemini-3.5-flash | $1.50 / $9.00 |

- Scope: the same multiple-choice prompts and parsers as the Groq runs, 200 MMLU-Pro and 75 MMLU questions. The last 5 of the 80 MMLU questions could not be run (free-tier limit of about 20 large calls a day, plus service overloads). GSM8K and MATH are not routed: the small model already scores 0.975 and 0.960 there.
- Cost is computed at list price from the returned token counts (answer + thinking). The free tier billed $0, so these are notional costs. Each call is capped at 4096 completion tokens; 2 large answers were truncated, no small ones.

| source | n | small acc | large acc | large/small cost |
|---|---|---|---|---|
| MMLU | 75 | 0.853 | 0.907 | 126x |
| MMLU-Pro | 200 | 0.710 | 0.890 | 79.5x |
| all | 275 | 0.749 | 0.895 | 85.1x |

**Headroom.** Small wrong and large right on 49 questions (17.8%); small right and large wrong on 9; both right on 197; both wrong on 20. The oracle (cheapest correct model) scores 0.927 at 0.246x of always-large's cost.

**Learned router.** Logistic regression on MiniLM question embeddings, escalating the lowest predicted P(small correct) first. Scores are 5-fold out-of-fold, averaged over 5 fold seeds. Gaps are accuracy points above the random-mix line at equal cost (the Groq tables above report cost points), with bootstrap 95% CIs that resample questions.

| escalated | cost (x always-large) | accuracy | random mix | gap [95% CI] |
|---|---|---|---|---|
| 10% | 0.15 | 0.778 | 0.769 | +0.9 [-0.9, +2.7] |
| 20% | 0.29 | 0.822 | 0.790 | +3.2 [+0.8, +5.6] |
| 30% | 0.38 | 0.847 | 0.804 | +4.4 [+1.7, +6.9] |
| 40% | 0.49 | 0.869 | 0.820 | +4.9 [+2.3, +7.4] |
| 50% | 0.60 | 0.873 | 0.835 | +3.8 [+1.3, +6.2] |

At 40% escalated the router recovers 82% of the gap between always-small (0.749) and always-large (0.895) for 49% of large's cost. The oracle is still far ahead, so most of the headroom is uncaptured.

**Frozen test.** The router was also fit once on the first 135 questions (those with large results at the first look) and scored on the 140 later ones, with nothing tuned on them. On the later questions always-small scores 0.786 and always-large 0.900. The AUC for "small is correct" is 0.606.

| escalated | cost (x always-large) | accuracy | random mix | gap [95% CI] |
|---|---|---|---|---|
| 10% | 0.13 | 0.829 | 0.800 | +2.9 [+0.3, +5.7] |
| 20% | 0.28 | 0.843 | 0.816 | +2.7 [-0.1, +5.8] |
| 30% | 0.37 | 0.850 | 0.827 | +2.3 [-0.8, +5.6] |
| 40% | 0.44 | 0.864 | 0.835 | +3.0 [-0.4, +6.2] |
| 50% | 0.50 | 0.857 | 0.843 | +1.4 [-1.7, +4.5] |

All five fractions are above the random-mix line, but only the 10% interval excludes zero. This is weaker than the cross-validated table, which is expected with 135 training questions, and 140 test questions are too few to confirm it on their own. For reference, the cross-validated scores restricted to the same 140 questions (a post-hoc view, not a held-out result) give +1.5 to +4.6 points, with 3 of 5 fractions clearing zero.

**Self-consistency.** The small model answers 5 times (the original plus 4 extra samples at default temperature); escalate when the answers disagree. Disagreement is informative: unanimous answers are right 82.3% of the time (231 questions), disagreeing ones 36.4% (16 of 44). As a routing rule it was not confirmed. The thresholds (escalate if agreement is below 1.0, 0.8 or 0.6) were fixed before looking at any results, and the sampling cost (roughly 4 to 6% of always-large) is charged. Pooled over 275 questions the rule "escalate unless unanimous" gains +2.8 points over mixing [+0.1, +5.4], at 0.34x cost. Split by when the large results existed:

- first 135 questions, already labelled when the signal was first inspected: +4.7 [-0.0, +9.0]
- 140 later questions (held out): +0.8 [-1.9, +3.9]; none of the 21 held-out rows (thresholds, fractions and the combined model) is distinguishable from zero

Combining agreement with the embedding score in one logistic model did not beat the embedding router alone (1 of 5 fractions clears zero).

Honesty notes:
- An early look at 91 questions found the learned router indistinguishable from mixing. With 275 it clears zero at 4 of 5 fractions. The method did not change; the earlier run was underpowered.
- The router table above is cross-validated over all 275 questions. The frozen version (fit on the first 135, scored on the 140 later ones) is weaker and mostly not distinguishable from zero.
- 4 of 5 fractions clearing zero are adjacent and correlated points, not independent confirmations.

## Demo

    streamlit run app.py

Four tabs:

- "Live cascade": the small Groq model answers, and the app escalates to the large model only if the small one runs out of its token budget; it shows tokens and measured cost for each step. This is the only tab that calls an API and needs `GROQ_API_KEY` in `.env`.
- "Benchmark evidence": the table and cost-vs-price chart above, from the logged Groq data.
- "Question trace": replays one recorded Groq benchmark question, with the cap rule applied step by step.
- "Gemini pool": replays the Gemini results: pool table, headroom counts, the learned-router table, and a per-question trace of the self-consistency rule (5 small answers, escalate on disagreement) with its cost.

All tabs except "Live cascade" replay recorded results and need no key. A sidebar slider lowers the small model's cap for demonstration only, so an escalation can be shown live; the sidebar price multiplier applies to the Groq tabs only.

## Layout

    app.py            Streamlit demo
    src/              pipeline, evaluation runners and analysis scripts (run from the project root)
    data/             benchmark_v2.json, router_features_v2.npz, dev_ids.json (frozen development set)
    results/          raw model results (run_results_*.jsonl, run_samples_gemini.jsonl), sweep outputs
    review1/          first-review scripts, data and results (2 tiers, 160 questions)

## Reproduce

    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    echo "GROQ_API_KEY=your_key" > .env
    python3 src/build_dataset_v2.py
    python3 src/run_eval_v2.py small        # also: large, premium
    python3 src/build_features_v2.py
    python3 src/compare_policies.py     # nested threshold selection + bootstrap vs random mix
    python3 src/price_sensitivity.py
    python3 src/truncation_rule.py
    python3 src/final_eval.py           # held-out validation on rows outside data/dev_ids.json
    python3 src/check_harness.py        # grader check: canonical solutions must pass
    python3 src/run_eval_code.py small      # HumanEval; also: large, premium
    echo "GEMINI_API_KEY=your_key" >> .env
    python3 src/run_eval_gemini.py small    # Gemini pair; also: large (resumable, free tier allows about 20 large calls a day)
    python3 src/run_samples_gemini.py       # 4 extra small-model answers per multiple-choice question
    python3 src/gemini_eval.py              # headroom and learned router vs random mixing
    python3 src/gemini_consistency_eval.py all   # self-consistency; also: discovery, confirm
    python3 src/gemini_router_holdout.py    # frozen router test: fit on 135 questions, score the 140 later ones

## Limitations

- Accuracy is within a 4096-token budget. With a larger cap the small model might finish more questions.
- MATH-500 is limited to numeric answers (316 of 500 are numeric; 150 sampled).
- 342 development questions give wide confidence intervals.
- Models run on Groq's free tier, which has shared daily token limits.
- Generated code runs in a locked-down subprocess (timeout, memory and file limits, empty environment). This is a guard, not a hard sandbox.
- The last 40 large-model HumanEval problems were run under a different Groq account, because the free-tier quota was shared with another project. The model and prices are identical.
- Gemini pool: free tier, so costs are list price and not billed; the temperature was left at the API default, so reruns can differ slightly; the small model does not think while the large one does, so part of the 85x cost ratio is thinking tokens (the per-token price ratio is 6x).
- Gemini pool: 5 of 80 MMLU questions are missing, only multiple-choice questions were routed, and the benchmarks are public, so training-data contamination is possible. Free-tier content may be used by the provider.
