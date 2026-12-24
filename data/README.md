# Data

Nothing in this directory is committed. Two scripts rebuild it, and every source is pinned to a revision or a sha256:

```bash
python scripts/fetch_eval_sets.py     # the four official test sets, from their original releases
```

```bash
python scripts/prepare_data.py        # training and validation data, cleaned of anything that overlaps a test set
```

| Use | Source | Rows | Licence |
|:--|:--|--:|:--|
| train | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), train | 7,473 | MIT |
| train | [`SevenAIGmbH/MATH-lighteval`](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval) (formerly DigitalLearningGmbH), train | 7,500 | MIT |
| train | [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc), ARC-Challenge, train | 1,119 | CC BY-SA 4.0 |
| train | [LogiQA](https://github.com/lgw863/LogiQA-dataset), Train.txt | 7,376 | none stated |
| test | [GSM8K](https://github.com/openai/grade-school-math), test | 1,319 | MIT |
| test | [MATH-500](https://github.com/openai/prm800k/tree/main/prm800k/math_splits), test | 500 | MIT |
| test | ARC-Challenge, test, from AI2's ARC-V1-Feb2018 release | 1,172 | CC BY-SA 4.0 |
| test | [LogiQA](https://github.com/lgw863/LogiQA-dataset), Test.txt | 651 | none stated |

Because LogiQA states no licence, the problems themselves are never published here. Run directories under `results/` hold problem
ids, the gold answer, and what the model wrote.

Files in `data/processed/`:

| File | Contents |
|:--|:--|
| `eval_<benchmark>.jsonl` | the test sets, with `manifest_eval.json` |
| `train.jsonl`, `val.jsonl` | 9,000 and 1,000 problems; `manifest.json` lists every dropped row |
| `eval_val.jsonl` | the validation problems for `scripts/select_checkpoint.py` |
| `sft_rft.jsonl`, `sft_rft_val.jsonl`, `grpo_prompts.jsonl` | what `scripts/sample_rft.py` makes for the two training arms |

One row: `id, source, category, difficulty, kind (math or choice), problem, choices, answer, solution, verified`. `verified`
means that the gold answer parses into a form a program can check. It does not mean that the label is right.
