# Project summary: Adaptive Cost-Aware Query Routing for LLMs

Repository: github.com/nitishpatil18/llm-query-routing

## 1. The question

When does it pay to route a query to a cheaper LLM instead of a stronger one, and what signal should drive that decision? The project measures this end to end on real model calls (no simulated or estimated outputs) and compares every routing idea against the correct baseline: randomly mixing the cheap and the expensive model at the same accuracy.

Headline: on the Groq pool (1.3x realized price ratio, no accuracy gap beyond truncation) routing does not beat random mixing at real prices. On a second pool of two Gemini models (85x cost ratio at list price, 15-point accuracy gap) a learned embedding router beats random mixing by about 3 to 5 accuracy points at 20 to 50% of questions escalated in cross-validation; a frozen test on later questions agrees in direction but is weaker and mostly not distinguishable from zero.

## 2. What was delivered

- Review-1 (16/11/2026): synopsis, a 9-slide deck, a demo-guide document, and a first working two-tier router.
- A 3-model, 510-question benchmark with real per-token prices (data/benchmark_v2.json, results/run_results_v2.jsonl).
- A statistical evaluation harness: out-of-fold predictions, nested threshold selection, bootstrap confidence intervals against random mixing, paired McNemar tests.
- A frozen routing rule, validated on questions it had never seen.
- A HumanEval code benchmark (164 problems x 3 models) with a verified test-execution grader.
- A Streamlit demo (live cascade + benchmark evidence tabs).
- A second model pool on Gemini (275 multiple-choice questions x 2 models) with a learned router, a self-consistency study and a held-out check of it.
- A reproducible repository: README, requirements, scripts organised by role.

## 3. Timeline of the work

1. **Review-1 (two tiers).** 160 questions sampled with seed 42 from MMLU and GSM8K (159 usable; one call failed). Tiers: openai/gpt-oss-20b (small) and openai/gpt-oss-120b (large) on Groq. MiniLM embeddings (384-d), XGBoost and kNN routers, 5-fold stratified cross-validation. Result: always-small 88.1% ($0.0193), always-large 91.2% ($0.0294), random 89.6% ($0.0244), kNN 88.1%, XGBoost 88.7% ($0.0195, 33.7% cheaper than always-large). The router's +0.6 point edge over always-small was not significant (bootstrap CI 0.0 to 1.9 points, McNemar p = 1.00). Reported as a null result.
2. **Why the scope grew.** The two tiers differed by only 3.1 points, so there was little for a router to win. The pool was widened with a third model (qwen/qwen3.8-27b, "premium") and the benchmark with harder questions.
3. **Benchmark v2 (510 questions).** MMLU 80, GSM8K 80, MMLU-Pro 200, MATH-500 numeric-answer subset 150. Every question answered by all three models. A resumable runner handles Groq's free-tier limits (30 requests/min, 8K tokens/min, 200K tokens/day per model, with the daily budget refilling continuously at about 8,300 tokens per hour). Each call is capped at 4096 completion tokens; truncated answers count as wrong and are reported.
4. **Analysis.** Oracle headroom, learned pre-call routers, predicted-cost routing, cascades on the small model's output length, nested threshold selection, bootstrap against random mixing, price-sensitivity sweep, and a break-even search.
5. **Rule discovery and freeze.** A learned token-count model turned out to learn mostly one fact: whether the small model hit the 4096-token cap. The plain rule "escalate to large only if small hits the cap" was frozen in git (commit e1ca13d) after the first 342 questions were labelled and before the remaining 168 were.
6. **Held-out validation.** The rule was evaluated on the 168 questions it had never seen.
7. **Code benchmark.** HumanEval on all three tiers, after the grader was verified.
8. **Demo, documentation, repository organisation.**
9. **Second pool (Gemini).** The Groq pool had no routing headroom, so a second pair was run on the same multiple-choice prompts: gemini-3.1-flash-lite (small) and gemini-3.5-flash (large), 275 questions (200 MMLU-Pro, 75 MMLU). A resumable runner handles the free tier's limit of about 20 large calls a day, so the large run took several days.
10. **Learned router and self-consistency on Gemini.** An early look at 91 questions found nothing; with 275 the embedding router beat random mixing. Self-consistency (4 extra small-model answers per question) was analysed with thresholds fixed in advance, split into a discovery set (the first 135 questions) and a held-out confirmation set (140 later questions). It did not hold up on the held-out set.

## 4. Final experimental setup

| tier | model | price per 1M tokens (prompt / completion) |
|---|---|---|
| small | openai/gpt-oss-20b | $0.075 / $0.30 |
| large | openai/gpt-oss-120b | $0.15 / $0.60 |
| premium | qwen/qwen3.8-27b | $0.80 / $4.00 |

A fourth model on the account (allam-2-7b) was excluded because it had no listed price.

Second pool (Gemini, free tier, costs computed at list price):

| tier | model | price per 1M tokens (input / output incl. thinking) |
|---|---|---|
| small | gemini-3.1-flash-lite | $0.25 / $1.50 |
| large | gemini-3.5-flash | $1.50 / $9.00 |

The small model does not think; the large model thinks by default. Each call is capped at 4096 completion tokens (answer plus thinking). The temperature is the API default.

## 5. Results

### 5.1 Main benchmark (510 questions)

| policy | accuracy | cost |
|---|---|---|
| always-small | 0.827 | $0.1321 |
| always-large | 0.886 | $0.1740 |
| always-premium | 0.812 | $0.7800 |
| oracle (any of the 3 correct) | 0.939 | - |

The premium tier is dominated: it costs about 4.5x large and is 7.4 points less accurate.

### 5.2 Learned routers (threshold chosen on training folds only, vs random mixing, points of large cost, 95% CI)

| policy | AUC | 98% accuracy target | 95% accuracy target |
|---|---|---|---|
| pre-call router (question embedding) | 0.641 | +5.3 [-2.5, +12.2] | -0.6 [-4.2, +5.7] |
| cascade on small's output length | 0.701 | +1.2 [-7.2, +12.6] | +1.4 [-5.1, +11.4] |
| cascade on embedding + length | 0.808 | -4.3 [-12.2, +6.5] | +3.6 [+0.2, +10.5] |

None of the six comparisons is robustly better than random mixing (the one interval that excludes zero has a lower bound of +0.2 and is one of six). On the earlier 342-row subset the embedding router was significantly worse than mixing at the 98% target (-6.1 [-17.8, -0.2]); with 510 rows that is no longer significant. Predicting each question's cost to improve routing did not help (cost R-squared 0.11 for small, 0.31 for large, 0.55 for premium on the 223-row interim data).

### 5.3 Where large's advantage comes from

- 31 of 510 small answers (6.1%) hit the 4096-token cap: MATH 12/150, MMLU-Pro 19/200, none on MMLU or GSM8K.
- On those, small is 0% correct and large is 84%.
- On answers that finished, small is 0.881 and large 0.889.
- So large's edge under a 4096-token cap is mostly that it finishes.

### 5.4 The cap rule

Escalate to large only if small hits the cap. Accuracy 0.878 (99.1% of always-large); paired test vs always-large: 14 vs 18 discordant questions, McNemar p = 0.60.

| large/small cost ratio | saved vs always-large | vs random mix at same accuracy (pts of large cost, 95% CI) |
|---|---|---|
| 1.3x (real) | 3.6% | +0.0 [-9.4, +11.0] |
| 1.6x | 18.8% | +13.3 [+1.6, +25.3] |
| 2.0x | 28.9% | +22.1 [+8.5, +34.9] |
| 2.6x | 41.5% | +33.1 [+16.7, +47.0] |
| 5.3x | 60.5% | +49.4 [+28.6, +65.6] |
| 21.1x | 74.8% | +61.8 [+37.2, +79.6] |

The ratio is the realized cost of large over small on this benchmark. Large's per-token price is 2x small's, but it spends fewer reasoning tokens, so the realized ratio at real prices is 1.3x. Rows with other ratios scale large's price and are hypothetical; accuracy and token counts are measured. The rule is neutral at the real ratio and clearly better than mixing from about 1.6x.

### 5.5 Held-out validation (168 questions: MATH 68, MMLU-Pro 100)

- Accuracy: always-small 0.815, always-large 0.869, cascade 0.869 (4 vs 4 discordant questions, p = 1.0).
- 11 small answers (6.5%) hit the cap; small got none right, large 82%.
- Versus random mixing: +1.1 [-14.9, +17.5] at the real ratio (1.4x on this subset), +34.9 [+11.2, +52.1] at 2.8x, +65.4 [+29.8, +82.8] at 22.1x.
- The pattern matches the development set. The held-out set has no MMLU or GSM8K rows (those were all in the first 342), so its truncation rate is higher.

### 5.6 Code (HumanEval, 164 problems)

| tier | pass | truncated | mean completion tokens | cost |
|---|---|---|---|---|
| small | 0.988 (162/164) | 2 | 647 | $0.0347 |
| large | 0.988 (162/164) | 0 | 483 | $0.0533 |
| premium | 0.957 (157/164) | 0 | 211 | $0.1625 |

Small and large pass exactly the same 162 problems; the other two fail on every model. With no accuracy gap there is nothing to route: always-small is about 35% cheaper than always-large at identical accuracy, and the cap rule saves 30.5% because it pays for two escalations that do not help. The grader was checked by running all 164 canonical solutions (all pass) and two negative controls (a stub that must fail, an infinite loop that must not pass).

### 5.7 Second pool: Gemini (275 multiple-choice questions)

Why: the Groq pool had a 1.3x realized price ratio and no accuracy gap beyond truncation. This pool pairs a cheap non-thinking model with a costlier thinking one.

Scope: 200 MMLU-Pro and 75 MMLU questions (5 of the 80 MMLU questions could not be run under the free-tier daily limit). GSM8K and MATH are not routed because the small model already scores 0.975 and 0.960 there. The free tier billed $0, so costs are list price computed from the returned token counts.

| source | n | small acc | large acc | large/small cost |
|---|---|---|---|---|
| MMLU | 75 | 0.853 | 0.907 | 126x |
| MMLU-Pro | 200 | 0.710 | 0.890 | 79.5x |
| all | 275 | 0.749 | 0.895 | 85.1x |

Part of the 85x cost ratio is the large model's thinking tokens; the per-token price ratio is 6x.

Headroom: small wrong and large right on 49 questions (17.8%); small right and large wrong on 9; both right on 197; both wrong on 20. The oracle (cheapest correct model) scores 0.927 at 0.246x of always-large's cost.

Learned router (logistic regression on MiniLM question embeddings, escalating the lowest predicted P(small correct) first; 5-fold out-of-fold scores averaged over 5 fold seeds). Gaps are accuracy points above the random-mix line at equal cost, with bootstrap 95% CIs that resample questions only:

| escalated | cost (x always-large) | accuracy | random mix | gap [95% CI] |
|---|---|---|---|---|
| 10% | 0.15 | 0.778 | 0.769 | +0.9 [-0.9, +2.7] |
| 20% | 0.29 | 0.822 | 0.790 | +3.2 [+0.8, +5.6] |
| 30% | 0.38 | 0.847 | 0.804 | +4.4 [+1.7, +6.9] |
| 40% | 0.49 | 0.869 | 0.820 | +4.9 [+2.3, +7.4] |
| 50% | 0.60 | 0.873 | 0.835 | +3.8 [+1.3, +6.2] |

At 40% escalated the router recovers 82% of the gap between always-small (0.749) and always-large (0.895) for 49% of large's cost. Four of five fractions clear zero; they are adjacent and correlated, not independent confirmations. An earlier look at 91 questions was indistinguishable from mixing; the method did not change, the run was underpowered.

**Frozen test.** The router was also fit once on the first 135 questions (those with large results at the first look) and scored on the 140 later ones, with nothing tuned on them. On the later questions always-small scores 0.786 and always-large 0.900. The AUC for "small is correct" is 0.606.

| escalated | cost (x always-large) | accuracy | random mix | gap [95% CI] |
|---|---|---|---|---|
| 10% | 0.13 | 0.829 | 0.800 | +2.9 [+0.3, +5.7] |
| 20% | 0.28 | 0.843 | 0.816 | +2.7 [-0.1, +5.8] |
| 30% | 0.37 | 0.850 | 0.827 | +2.3 [-0.8, +5.6] |
| 40% | 0.44 | 0.864 | 0.835 | +3.0 [-0.4, +6.2] |
| 50% | 0.50 | 0.857 | 0.843 | +1.4 [-1.7, +4.5] |

All five fractions are above the random-mix line, but only the 10% interval excludes zero. This is weaker than the cross-validated table, which is expected with 135 training questions, and 140 test questions are too few to confirm it on their own. For reference, the cross-validated scores restricted to the same 140 questions (a post-hoc view, not a held-out result) give +1.5 to +4.6 points, with 3 of 5 fractions clearing zero.

Self-consistency: the small model answers 5 times (the original plus 4 extra samples); escalate when the answers disagree. Sampling overhead is about 4 to 6% of always-large's cost and is charged.

- Calibration: unanimous answers are right 82.3% of the time (231 questions); disagreeing ones 36.4% (16 of 44). The majority vote of 5 with no escalation scores 0.760.
- Thresholds (escalate if agreement is below 1.0, 0.8 or 0.6) were fixed before looking at results. Pooled over 275, "escalate unless unanimous" gains +2.8 points over mixing [+0.1, +5.4] at 0.34x cost.
- Discovery set (first 135 questions, already labelled when the signal was first inspected): +4.7 [-0.0, +9.0].
- Held-out set (140 later questions, frozen rule): escalates 16 (11.4%), accuracy 0.829 at 0.31x, mix 0.820, +0.8 [-1.9, +3.9]. None of the 21 held-out rows is distinguishable from zero. Not confirmed as a routing rule.
- Combining agreement with the embedding score in one logistic model did not beat the embedding router alone (1 of 5 fractions clears zero).

### 5.8 Online bandit replay (Groq pool, negative result)

src/bandit_replay.py replays the 510 logged questions as a stream, in 100 random orders. A UCB bandit picks one of four arms per question (always-small, always-large, always-premium, cap-cascade), using 8 question clusters (k-means on the embeddings) as context, and learns from the logged outcome. Utility is accuracy minus lambda times cost, with cost in units of always-large's average cost.

Fixed arms: small 0.827 at 0.76x, large 0.886 at 1.00x, premium 0.812 at 4.48x, cap-cascade 0.878 at 0.96x. The best fixed arm in hindsight is always-small at both lambdas (utility 0.638 at lambda 0.25, 0.068 at lambda 1.0).

| lambda | UCB c | accuracy | cost | utility | vs random mix at same cost (pts) [95% CI] |
|---|---|---|---|---|---|
| 0.25 | 0.1 | 0.866 | 0.99x | 0.619 | -1.4 [-3.7, +0.4] |
| 0.25 | 0.5 | 0.861 | 1.01x | 0.608 | -2.2 [-4.2, -0.3] |
| 0.25 | 1.0 | 0.856 | 1.05x | 0.594 | -2.9 [-4.4, -1.2] |
| 1.0 | 0.1 | 0.851 | 0.97x | -0.116 | -2.4 [-6.5, +0.3] |
| 1.0 | 0.5 | 0.850 | 0.97x | -0.121 | -2.7 [-6.3, -0.0] |
| 1.0 | 1.0 | 0.850 | 0.97x | -0.124 | -2.7 [-5.1, -0.0] |

In all six settings the bandit has lower utility than always-small and scores below the random-mix line. The interval excludes zero clearly in 2 settings, touches zero in 2 and includes it in 2. It keeps spending 13 to 16% of its picks on the dominated premium arm. The intervals reflect variation across stream orders only, not sampling uncertainty over questions.

## 6. What the results mean

1. Routing needs both a price gap and an accuracy gap. In this pool the price gap is small (1.3x) and the accuracy gap on knowledge and math comes almost entirely from truncation. On code there is no accuracy gap.
2. A learned pre-call router, which sees only the question text, has weak signal (AUC 0.64) and does not robustly beat random mixing.
3. A cascade pays for the small call on every question, so it beats mixing only if it escalates fewer than (1 - cost_small / cost_large) as many questions as mixing needs for the same accuracy. That is easy when the large model is clearly costlier and hard when it is barely costlier.
4. The simplest rule (escalate when the small model fails to finish) matches always-large accuracy and wins clearly once the large model costs about 1.6x or more.
5. When a real accuracy gap exists (Gemini pool: 0.749 vs 0.895 at an 85x list-price cost ratio), a learned embedding router does beat random mixing: about +3 to +5 accuracy points at 20 to 50% escalated, recovering 82% of the gap at 40% for 49% of the large model's cost. This is consistent with the Groq null results being a property of that pool, not evidence that routing cannot work. A frozen test on later questions agrees in direction but is weaker (+1.4 to +3.0 points, 1 of 5 fractions clears zero).
6. The small model's own disagreement across 5 samples carries signal (unanimous answers 82.3% right, disagreeing ones 36.4%), but as a routing rule it was not confirmed on held-out questions (+0.8 [-1.9, +3.9]), and adding it to the embedding score did not help.
7. Most of the oracle headroom is still uncaptured (oracle 0.927 at 0.246x of large's cost; the router reaches 0.869 at 0.49x).

## 7. Rigor

- Out-of-fold predictions everywhere; the decision threshold is chosen on training folds and scored on held-out folds.
- Bootstrap 95% intervals on the saving versus the random-mixing line, not versus the trivial endpoints.
- A rule found by inspecting the development set was frozen in git and then tested on unseen questions.
- The McNemar test against always-small is true by construction (the cascade only differs from small on truncated rows, where small is always wrong), so it is not cited as evidence.
- Truncation rates are reported and truncated answers count as wrong.
- Only logged API results are used; no number in the repository is estimated or placeholder.
- Gemini router: 5-fold out-of-fold scores averaged over 5 fold seeds; bootstrap CIs resample questions only (routing decisions fixed); consistency thresholds fixed before looking at results.
- The discovery and held-out sets for self-consistency are split by when large results existed, not by a pre-registered split, and are reported separately. An early null result (91 questions) is reported alongside the larger run.

## 8. Problems met and how they were handled

- Python 3.13 from python.org lacked system certificates; HTTP calls were switched to httpx/certifi.
- `load_dotenv()` failed when run from stdin; fixed by passing the path explicitly.
- Groq daily token limits stalled long runs; the runner parses the "try again in" time, waits, and resumes.
- A provider error message containing an organisation id had been saved in the results; it was removed with a same-length replacement before the first push, and a secret-scan guard runs before every commit.
- The 120B model's quota was shared with another project, which slowed the runs; the last 40 large-model HumanEval problems were run under a second Groq account. Rate limits delay calls but do not change answers.
- A first idea (predicting per-question cost) and a second (cascade on output length with a learned model) did not improve on simpler baselines; both are reported as such.
- The Gemini large model allows about 20 requests a day on the free tier (per project and model), so its run took several days. The runner is resumable, waits out per-minute limits, and stops on the daily limit.
- Random "overloaded" (503) errors from the service: one retry, a pause, and a stop after two in a row; the run is resumed later.
- The API refused logprobs and multiple candidates for the small model, so the confidence signal is self-consistency over repeated samples.
- The raw Gemini result files contained logged error lines (rate limit and overload). They were removed, keeping the successful records in original order; the analysis output was identical before and after. The data files were checked to contain no API key.

## 9. Limitations

- Accuracy is within a 4096-token budget; with a larger cap the small model might finish more questions.
- MATH-500 is limited to numeric answers (316 of 500 are numeric; 150 sampled).
- Groq pool: price multipliers are hypothetical and the real price gap between the models used is small (see 5.7 for the Gemini pool, where the list-price gap is large).
- The held-out set contains only MATH and MMLU-Pro questions; confidence intervals are wide at this size.
- Models ran on Groq's free tier with shared daily limits.
- The code grader runs generated code in a locked-down subprocess (timeout, memory and file limits, empty environment); it is a guard, not a hard sandbox.
- Gemini pool: free tier, so costs are list price and not billed; temperature left at the API default, so reruns can differ slightly; the small model does not think while the large one does.
- Gemini pool: 5 of 80 MMLU questions are missing; only multiple-choice questions were routed; the benchmarks are public, so training-data contamination is possible; free-tier content may be used by the provider.
- The Gemini router table is cross-validated over all 275 questions. A frozen version (fit on the first 135, tested on the 140 later ones) is weaker and mostly not distinguishable from zero (5.7). The discovery and held-out split is by when large results existed, not pre-registered.

## 10. Not done (future work)

- A frontier-model tier above the large model. The Gemini pool supplies a costlier and more accurate large model, but only two tiers were run.
- Calibration analysis (ECE, Brier score) of the routers' confidence.
- A semantic caching layer before routing.
- A three-tier cascade (small, large, premium).
- Other code benchmarks and harder code tasks.
- A larger or pre-registered frozen test of the Gemini router (the 135-question training set was small).
- Routing GSM8K and MATH in the Gemini pool, and running the 5 missing MMLU questions.

## 11. Repository map and key commits

    app.py            Streamlit demo
    src/              pipeline, evaluation runners and analysis scripts (run from the project root)
    data/             benchmark_v2.json, router_features_v2.npz, dev_ids.json (frozen development set)
    results/          raw model results (run_results_*.jsonl, run_samples_gemini.jsonl), sweep outputs
    review1/          first-review scripts, data and results (2 tiers, 160 questions)
    README.md, requirements.txt, PROJECT_SUMMARY.md

Key commits: 6ab9cfe (first push), 5224c09 (cascade vs router comparison, nested thresholds, price sensitivity), e1ca13d (rule frozen), 759e41c (demo), 78bb659 (layout), e2fd69d (README), 1a428cb (final results and held-out validation), b59f163 (HumanEval), a3a8761 (final file layout), 745a390 (self-consistency sampler and cascade analysis for the Gemini pair), af3dee7 (discovery and confirmation split, combined signal), ab3998c (Gemini results and samples), d143b24 (README Gemini section), f436a5d (bandit replay).

## 12. How to reproduce

    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    echo "GROQ_API_KEY=your_key" > .env
    python3 src/build_dataset_v2.py
    python3 src/run_eval_v2.py small        # also: large, premium
    python3 src/build_features_v2.py
    python3 src/compare_policies.py
    python3 src/price_sensitivity.py
    python3 src/truncation_rule.py
    python3 src/final_eval.py
    python3 src/check_harness.py
    python3 src/run_eval_code.py small      # also: large, premium
    python3 src/code_eval.py
    echo "GEMINI_API_KEY=your_key" >> .env
    python3 src/run_eval_gemini.py small    # Gemini pair; also: large (resumable, about 20 large calls a day on the free tier)
    python3 src/run_samples_gemini.py       # 4 extra small-model answers per multiple-choice question
    python3 src/gemini_eval.py              # headroom and learned router vs random mixing
    python3 src/gemini_consistency_eval.py all   # self-consistency; also: discovery, confirm
    python3 src/gemini_router_holdout.py    # frozen router test: fit on 135 questions, score the 140 later ones
    streamlit run app.py
