# Arabic punctuation restoration (EXAI 2026 Kaggle challenge)

Predict, for every gap between whitespace words, one of N (none) / P (period) / C (comma) / Q (question mark) /
D (colon). X gaps (mostly quote marks) are unscored and masked out of the loss. Metric: macro F1 over P, C, Q, D,
pooled over all gaps. Q (~0.07% of gaps) and D (~0.1%) are half the score; dev holds only ~70 Q and ~85 D, so
differences of a few points on those classes are noise. Leaderboard is tight (~0.79-0.81).

## Layout
- `common.py`: data loading, exact metric, windowing, submission validator. Dev split = md5(id) % 10 == 0, identical
  for every run (required for ensembling).
- `budget.py` / `common.count_params`: exact parameter counts from configs (meta device), 600M cap check.
- `train.py`: token classification on each word's last subword; best checkpoint by **bias-tuned** dev macro F1;
  writes `runs/<run>/best/` (fp16), `dev_logits.npz`, `done.json`; skips a finished run unless `--force`.
- `calibrate.py`: per-class bias tuning, honest 2-fold cross-fitted score, ensemble weights (`--tune_weights`),
  ensemble diversity table, paired bootstrap vs a baseline (`--compare`). Writes `cal/biases.json` + `review.md`.
- `deep_analysis.py`: deep analysis of members + ensemble (taxonomy with macro cost, member strengths, agreement,
  margins, tokenization, label-noise floor) -> `runs/deep_analysis*/report.md`. `experiments.ipynb` runs round 2 and
  collects every table in `runs/round2_summary.md` (the file the user shares back).
- `select_ensemble.py`: screens every set of trained runs under 600M on clean dev (equal weights + biases, error
  correlation) -> `runs/ensemble_search/screen.md` + `candidates.json`. `ensemble_search.ipynb` (round 3) trains
  non-BERT architectures (AraELECTRA 134.6M, AraModernBERT 149.5M, mDeBERTa-v3-base 278.2M, CANINE-s 132.1M), runs
  the search, fully calibrates the top sets (class-wise weights, cross-fitted, compared with the submitted ensemble3
  via `calibrate.py --compare runs/ensemble3/biases.json`) and predicts with the winner -> `runs/round3_summary.md`.
- Tokenization: words are tokenized one by one; `common.needs_space_prefix` adds a leading space for byte-BPE
  (ModernBERT) and character (CANINE) tokenizers, WordPiece is unchanged (existing runs stay valid). AraT5 dropped:
  tokenizer fails to load in current transformers, T5 is fp16-unstable on T4. Layer-wise LR handles `layer.N` and
  `layers.N` (ModernBERT); CANINE trains with `--llrd 1.0`.
- `analyze.py`: dev error analysis -> `errors.md` + `errors.csv`: per-class F1 intervals, macro cost per class and
  slice, model error vs label ambiguity (each error's context looked up in the train split), connector words,
  confidence bins, ensemble vs members.
- `predict.py`: test predictions with weights + biases from `biases.json`, Q/D safety net, validated submission.
- `colab_train.ipynb`: the run order on a Colab T4. The project lives at `MyDrive/arabic-punct` on Google Drive.

## Working here
- No GPU locally: training only runs on Colab. Local checks: `python -m py_compile *.py`; numpy-only scripts
  (`calibrate.py`, `analyze.py`) can be run on synthetic or downloaded `dev_logits.npz`.
- Competition data (`*.csv`, `*.zip`) must never be committed (see `.gitignore`; competition rules).
- Rules: pretrained weights allowed; the 600M parameter cap covers the ensemble as a whole. Current members:
  AraBERT-large 368.4M + CAMeLBERT-MSA 108.5M + CAMeLBERT-mix 108.5M = 585.4M. XLM-R large (558.8M) cannot join.
- Results: AraBERT-large alone 0.813 cross-fitted dev; ensemble3 (AraBERT-large 0.6 / CAMeLBERT-MSA 0.3 / mix 0.1)
  0.8255 dev, **0.80021 public LB**. C is the weak class (F1 0.69); Q/D dev scores rest on 68/84 examples.
- Dev is optimistic: 118 dev passages share 8-word runs with train, test does not (host deduplicated it). Use clean
  dev (`--exclude_leaked`, `common.leaked_ids`) for decisions. Members' errors correlate ~0.7; training plateaus by
  epoch 2-3; CAMeLBERT base trains in ~11 min on a T4 vs ~40 min for AraBERT-large.
- Round 2 (clean dev, cross-fitted): AraBERT-large + msa_s7 + msa_cw015 = 0.8270; `--cw_power 0.15` was the best
  recipe. Swapping CAMeLBERT-mix for a second MSA made members more alike (errors all members share 2,206 -> 2,583),
  hence round 3's different architectures. Round 2's ensemble scored marginally below 0.80021 on the LB: dev gains
  under ~0.01 are noise, so round 3 only recommends SUBMIT when the paired-bootstrap interval vs ensemble3 is > 0.
- Workflow: edit locally -> upload to Drive -> the user runs Colab and shares `runs/round<N>_summary.md`.
- Any change to decoding must stay identical between `calibrate.py`/`analyze.py` (dev) and `predict.py` (test).
- After editing scripts, re-upload them to the Drive folder so Colab uses the new versions, but only when the user
  says no Colab run is in progress (replacing files under a running notebook breaks it).
