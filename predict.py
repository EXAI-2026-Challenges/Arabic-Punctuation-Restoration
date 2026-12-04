"""Predict test marks with one or more trained models + the dev-tuned biases, then validate the file.

usage: python predict.py --data_dir DATA --models OUT1/best [OUT2/best] --biases CAL/biases.json --out submission.csv
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from common import L2I, LABELS, PARAM_CAP, find_files, load_test, read_csv, to_marks, usable_len, validate_submission
from train import cached_featurize, infer


def safety_net(lps, rate, cls):
    """If a class got zero predictions, give it the gaps where it is most likely relative to the current choice,
    as many as its dev prediction rate implies (at least 1). Never fires when the model already predicts it."""
    k = L2I[cls]
    flat = np.concatenate(lps)
    pred = flat.argmax(1)
    if (pred == k).any():
        return lps, 0
    n = max(1, int(round(rate * len(flat))))
    margin = flat[:, k] - flat.max(1)
    top = np.argsort(-margin)[:n]
    flat = flat.copy()
    flat[top, k] = flat.max(1)[top] + 1.0
    out, s = [], 0
    for lp in lps:
        out.append(flat[s : s + len(lp)]); s += len(lp)
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--biases", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--save_logits", default=None)
    ap.add_argument("--cache_dir", default="", help="reuse tokenized test windows across runs (e.g. /content/feat_cache)")
    ap.add_argument("--max_params", type=float, default=PARAM_CAP, help="refuse to predict if the models together exceed this")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = find_files(a.data_dir)
    test = load_test(files["test"])
    template_ids = [r["id"] for r in read_csv(files["template"])]
    cal = json.load(open(a.biases))
    assert cal["labels"] == LABELS
    # weights are applied by position: --models must list the runs in the same order as calibrate.py's --logits
    model_runs = [os.path.basename(os.path.dirname(os.path.normpath(m))) for m in a.models]          # runs/X/best -> X
    logit_runs = [os.path.basename(os.path.dirname(os.path.normpath(p))) for p in cal["logits"]]     # runs/X/dev_logits.npz -> X
    assert model_runs == logit_runs, (f"--models {model_runs} do not match the runs the biases were tuned on "
                                      f"{logit_runs} (same runs, same order)")

    all_lps, n_params = [], 0
    for m in a.models:
        tok = AutoTokenizer.from_pretrained(m, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(m).to(device)
        n_params += sum(p.numel() for p in model.parameters())
        assert n_params <= a.max_params, (f"models so far total {n_params / 1e6:.1f}M parameters, over the "
                                          f"{a.max_params / 1e6:.0f}M cap: this submission would break the rules")
        ex = cached_featurize(a.cache_dir, m, test, tok, usable_len(model.config, a.max_len), a.overlap, 0, train=False)
        all_lps.append(infer(model, ex, test, tok.pad_token_id, device))
        print(f"{m}: {len(ex)} windows")
        del model; torch.cuda.empty_cache()
    print(f"total parameters {n_params / 1e6:.1f}M (cap {a.max_params / 1e6:.0f}M)")
    w = np.asarray(cal.get("weights", [1.0] * len(a.models)), dtype=np.float32)
    assert len(w) == len(a.models) and (w >= 0).all() and (w.sum(0) > 0).all(), "invalid ensemble weights"
    w = w / w.sum(0)                         # (models,) or class-wise (models, classes): same normalisation as calibrate
    lps = [sum(wi * x[i] for wi, x in zip(w, all_lps)) for i in range(len(test))]
    if a.save_logits:
        np.savez_compressed(a.save_logits, ids=np.array([r["id"] for r in test]),
                            lengths=np.array([len(x) for x in lps]), logp=np.concatenate(lps))

    b = np.array(cal["bias"], dtype=np.float32)
    lps = [lp + b for lp in lps]
    for c in ("Q", "D"):
        lps, forced = safety_net(lps, cal["dev_pred_rate"][c], c)
        if forced:
            print(f"SAFETY NET: model predicted no {c} on test; forced {forced} most likely gaps")

    marks = {r["id"]: to_marks(lp.argmax(1)) for r, lp in zip(test, lps)}
    sub = [{"id": i, "marks": marks[i]} for i in template_ids]
    validate_submission(sub, test, template_ids)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "marks"])
        w.writeheader(); w.writerows(sub)
    allm = "".join(marks.values())
    dist = {c: round(allm.count(c) / max(1, len(allm)), 4) for c in LABELS}
    print(f"wrote {a.out}: {len(sub)} rows, validated. test prediction rates {dist}")
    print("dev prediction rates     ", {c: round(v, 4) for c, v in cal["dev_pred_rate"].items()})
    print("(large differences between the two lines mean test differs from train/dev: check before submitting)")


if __name__ == "__main__":
    main()
