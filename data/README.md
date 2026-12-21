# Data sources and licenses

Raw and processed data are **not committed** (size, licensing). `scripts/prepare_data.py` rebuilds them and writes
`data/processed/manifest.json` (counts, drop statistics, SHA-256 of every file).

| Use | Dataset (Hugging Face id) | Split used | Existence | License - **confirm on the dataset card before release** |
|---|---|---|---|---|
| train + test | `openai/gsm8k` (`main`) | train / test | verified | believed MIT |
| train | `DigitalLearningGmbH/MATH-lighteval` | train (7,500) | verified | believed MIT (MATH) |
| test | `HuggingFaceH4/MATH-500` | test (500) | verified | derived from MATH |
| train + test | `allenai/ai2_arc` (`ARC-Challenge`) | train / test | not verified here | believed CC BY-SA 4.0 |
| train + test | `lucasmccabe/logiqa` | train / test | not verified here | **unclear - check before using** |

"Verified" = confirmed to exist while writing the repo; the loaders' field names follow the public schemas and are
exercised by tests on synthetic rows only. If a license does not permit redistribution of derived data, publish only the
adapters and the manifest, not the processed files.

Unified row schema: `id, source, category, difficulty, kind (math|choice), problem, choices, answer, solution, verified`.
`verified` means the gold answer is parsed into a machine-checkable form from the dataset's own label; it does not
certify that the label itself is error-free.
