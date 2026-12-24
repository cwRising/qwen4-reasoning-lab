# How runs are compared

Decided before any training, so the rules cannot bend to the results.

## What the test sets can show

Two models are given the same problems. What matters is how many verdicts **flip**: problems that exactly one of the two
models gets right. The table gives the smallest true gain, in points, that the exact McNemar test finds in 80% of
experiments (`python -m qwen4lab.stats` computes it).

| Problems whose verdict flips | 4% | 8% | 15% | 20% | 30% |
|:--|--:|--:|--:|--:|--:|
| **All four, pooled** (3,642) | 0.9 | 1.3 | 1.8 | 2.1 | 2.6 |
| GSM8K (1,319) | 1.6 | 2.2 | 3.0 | 3.5 | 4.3 |
| ARC-Challenge (1,172) | 1.7 | 2.4 | 3.2 | 3.7 | 4.6 |
| LogiQA (651) | 2.3 | 3.2 | 4.4 | 5.0 | 6.1 |
| MATH-500 (500) | 2.6 | 3.7 | 5.0 | 5.7 | 7.0 |

A true two-point gain is invisible on MATH-500 alone. Pooled over all four sets it is within reach, which is why the pooled
comparison is the primary result.

## The rules

1. **Primary test.** One per training arm: accuracy over all 3,642 problems, trained model against the untouched one, in the
   mode that was trained. Two-sided, 5%, Holm-adjusted for the two arms. If the baseline leaves no room in accuracy, an answer
   counts as right only within the length limit of its kind ([research_plan.md](research_plan.md)); the test stays the same.
2. **Per benchmark.** Always shown, all four, with Holm-adjusted p-values. Checking four benchmarks at 5% each and reporting
   the best one would find a "gain" in about 10% of experiments with no real effect.
3. **Losses use the same tests as gains.** The confidence interval of each benchmark also says how large a loss the data
   cannot rule out. A rule like "no benchmark may drop by more than 1 point" is not used, because no benchmark here could
   check it: seeing a 1-point change at 8% flips takes about 6,500 problems.
4. **Accuracy is shown next to answer length.** Writing more is the easiest way to score higher, so a gain that comes with
   longer answers is reported as exactly that.
5. **The test sets are used once per arm.** Checkpoints are chosen on 1,000 validation problems drawn from official training
   splits (`scripts/select_checkpoint.py`).
6. **Final runs sample each problem 8 times.** Sampling at temperature 1 flips verdicts even between two runs of the same
   model; averaging over samples removes most of that noise.

## Which test, when

| Data | Interval | Test |
|---|---|---|
| one run, one answer per problem | Wilson | |
| one run, several answers per problem | bootstrap over problems | |
| two runs, one answer per problem | bootstrap over problems, paired | exact McNemar |
| two runs, several answers per problem | bootstrap over problems, paired | sign-flip permutation on per-problem differences |

Wilson matters near 100%: 12 right answers out of 12 give [75.8%, 100%], where a bootstrap can only return [100%, 100%].
Problems, not answers, are resampled: eight answers to one problem are not eight independent observations.

## A public example

The Hugging Face post that introduces Qwen4 with TRL compares adapters on 12 held-out tasks: the base model passes 4, the
adapter after 50 updates 6, after 100 updates 3. The post is careful to say "on this sample", and rightly: even if the tasks
flipped in the most favourable way, 4 against 6 gives p = 0.50 and 6 against 3 gives p = 0.25. With 12 tasks at least six
would have to flip, all in the same direction, to reach p < 0.05.
