# Arabic punctuation restoration: training kit

Open `colab_train.ipynb` in Colab (T4 runtime) and run it top to bottom. It trains a 3-member ensemble that fits the
600M parameter cap as a whole: AraBERTv02-large (368.4M) + CAMeLBERT-MSA (108.5M) + CAMeLBERT-mix (108.5M) = 585.4M.
Members that are already trained are skipped. `experiments.ipynb` is round 2: deep error analysis of the trained runs,
cheap ablations on CAMeLBERT-MSA, ensemble candidates with class-wise weights on clean dev. `ensemble_search.ipynb` is round 3:
non-BERT architectures (ELECTRA, ModernBERT, DeBERTa-v3, character-level CANINE) and a search over every ensemble under 600M. This folder must be at
`MyDrive/arabic-punct`, with the Kaggle download `exai-2026-arabic-punctuation.zip` inside it (the notebooks unzip it).

| file | role |
|---|---|
| `common.py` | data loading, exact competition metric, windowing, submission validator |
| `ceiling.py` | data stats + per-class ceiling estimate from train labels (CPU) |
| `budget.py` | exact parameter count of each member + total, fails if over the 600M cap (no weights downloaded) |
| `train.py` | fine-tunes a pretrained encoder, keeps the best dev checkpoint; skips runs that are already finished |
| `calibrate.py` | tunes per-class biases (and ensemble weights) for macro F1 on dev; review, diversity between members |
| `predict.py` | test predictions (1 model or a weighted ensemble), 600M guard, safety net for Q/D, validated `submission.csv` |
| `deep_analysis.py` | deep error analysis of members + ensemble on clean dev: error taxonomy with the macro cost of each category, member strengths, agreement, margins, tokenization, label-noise floor, ranked opportunities (CPU) |
| `select_ensemble.py` | screens every set of trained runs under 600M on clean dev (equal weights + biases, error correlation), passes the best to full calibration |
| `analyze.py` | dev error analysis: F1 intervals, cost of each class and slice, model error vs label ambiguity (checked against train), connector words, confidence, ensemble vs members, examples (`errors.md`, `errors.csv`) |

Choices, in one line each:
- token classification, label on each word's last subword, X gaps masked out of the loss
- passage-level 90/10 dev split by id hash (identical across runs, so models can be ensembled)
- class-weighted cross-entropy (weight = (freq_N / freq_c)^0.3, capped at 5); `--loss focal` available
- per-class bias tuning on dev; the honest score is the 2-fold cross-fitted one
- best checkpoint picked on the bias-tuned dev score (how submissions are decoded), not on argmax
- ensemble: weighted average of log-probs, weights tuned on dev with the biases (`calibrate.py --tune_weights scalar|classwise`), plus an error-correlation report
- clean dev: 118 dev passages share text with train (test was deduplicated); `--exclude_leaked` scores without them, and checkpoints are selected without them
- tokenized windows cached with `--cache_dir` (train and predict)
- passages over 510 subwords: overlapping windows, each word read from the window where it is most central
- Arabic diacritics and tatweel are stripped from the model input only (AraBERT's vocabulary has none: keeping them made 2.2% of subwords [UNK])
- 3-member ensemble under the 600M cap; submitted if its cross-fitted dev score is at least AraBERT-large's alone

Pretrained weights are allowed; the 600M cap covers the ensemble as a whole.
