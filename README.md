# Arabic punctuation restoration: training kit

Open `colab_train.ipynb` in Colab (T4 runtime) and run it top to bottom. This folder must be at `MyDrive/arabic-punct`,
with the Kaggle download `exai-2026-arabic-punctuation.zip` inside it (the notebook unzips it).

| file | role |
|---|---|
| `common.py` | data loading, exact competition metric, windowing, submission validator |
| `ceiling.py` | data stats + per-class ceiling estimate from train labels (CPU) |
| `train.py` | fine-tunes a pretrained encoder (default AraBERTv02-large), keeps the best dev checkpoint |
| `calibrate.py` | tunes per-class biases for macro F1 on dev; review table vs the ceiling |
| `predict.py` | test predictions (1 model or an ensemble), safety net for Q/D, validated `submission.csv` |

Choices, in one line each:
- token classification, label on each word's last subword, X gaps masked out of the loss
- passage-level 90/10 dev split by id hash (identical across runs, so models can be ensembled)
- class-weighted cross-entropy (weight = (freq_N / freq_c)^0.3, capped at 5); `--loss focal` available
- per-class bias tuning on dev; the honest score is the 2-fold cross-fitted one
- passages over 510 subwords: overlapping windows, each word read from the window where it is most central
- Arabic diacritics and tatweel are stripped from the model input only (AraBERT's vocabulary has none: keeping them made 2.2% of subwords [UNK])
- two single models (AraBERTv02-large, XLM-R large), winner picked by a paired bootstrap on dev

Pretrained weights are confirmed allowed (2026-12-03): plan A. Open: does the 600M cap apply to an ensemble as a whole?
