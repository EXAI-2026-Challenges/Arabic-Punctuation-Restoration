"""Tune per-class logit biases on dev for macro F1, then review the model against the ceiling.

Why biases: argmax is not F1-optimal for rare classes. For calibrated probabilities the
F1-optimal threshold is F1*/2 (Lipton et al. 2014), well below 0.5 for hard classes like Q / D.
We add a bias b_c to each class log-prob and pick b by coordinate ascent on dev macro F1.

Honest number: biases tuned on dev and scored on the same dev are optimistic, so we also report
a 2-fold cross-fitted score (tune on half A, score half B, and vice versa, pooled).

usage: python calibrate.py --logits OUT1/dev_logits.npz [OUT2/dev_logits.npz ...] --ceiling ceiling.json --out_dir OUT
"""
import argparse
import json
import os

import numpy as np

from common import IGNORE, LABELS, SCORED, L2I, counts, f1, score

GRID = np.round(np.arange(-3.0, 5.01, 0.1), 2)


def load(paths, weights=None):
    zs = [np.load(p) for p in paths]
    for z in zs[1:]:
        assert (z["ids"] == zs[0]["ids"]).all(), "dev splits differ between models; ensembling needs the same dev"
    if weights is None:
        w = np.ones(len(zs), dtype=np.float64) / len(zs)
    else:
        w = np.asarray(weights, dtype=np.float64)
        assert len(w) == len(zs) and (w >= 0).all() and w.sum() > 0, "invalid ensemble weights"
        w = w / w.sum()
    lp = sum(wi * z["logp"] for wi, z in zip(w, zs))    # weighted average of log-probs (geometric-mean ensemble)
    return zs[0]["ids"], zs[0]["lengths"], lp, zs[0]["y"], w.tolist()


def tune(lp, y, rounds=3):
    keep = y != IGNORE
    lp, y = lp[keep], y[keep]
    b = np.zeros(len(LABELS))
    best = score(y, lp.argmax(1))[0]
    for _ in range(rounds):
        for c in SCORED:
            k = L2I[c]
            for v in GRID:
                bb = b.copy(); bb[k] = v
                m = score(y, (lp + bb).argmax(1))[0]
                if m > best + 1e-9:
                    best, b = m, bb
    return b, best


def crossfit(lp, y, lengths):
    """2-fold by passage: tune on one half, apply to the other; pool the counts."""
    starts = np.concatenate([[0], np.cumsum(lengths)])
    fold = np.zeros(len(y), dtype=int)
    for i in range(len(lengths)):
        fold[starts[i]:starts[i + 1]] = i % 2
    pred = np.zeros(len(y), dtype=int)
    for f in (0, 1):
        b, _ = tune(lp[fold != f], y[fold != f])
        pred[fold == f] = (lp[fold == f] + b).argmax(1)
    return score(y, pred) + (pred,)


def bootstrap_diff(y, pred_a, pred_b, lengths, n=1000, seed=0):
    """Paired bootstrap over dev passages: distribution of macro(a) - macro(b). Pooled counts, like the metric."""
    starts = np.concatenate([[0], np.cumsum(lengths)])
    keep = y != IGNORE
    per = np.zeros((len(lengths), 2, len(SCORED), 3))      # passage x system x class x (tp, fp, fn)
    for i in range(len(lengths)):
        sl = slice(starts[i], starts[i + 1])
        for j, p in enumerate((pred_a, pred_b)):
            c = counts(y[sl], p[sl])
            per[i, j] = [c[k] for k in SCORED]
    rng = np.random.default_rng(seed)
    def macro(t):
        tp, fp, fn = t[..., 0], t[..., 1], t[..., 2]
        d = 2 * tp + fp + fn
        return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
    diffs = []
    for _ in range(n):
        tot = per[rng.integers(0, len(lengths), len(lengths))].sum(0)
        m = macro(tot)
        diffs.append(m[0] - m[1])
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs > 0).mean())


def lipton_check(lp, y):
    """One-vs-rest: best threshold on p(c) vs the F1*/2 rule. Close agreement = well-calibrated probabilities."""
    keep = y != IGNORE
    p, y = np.exp(lp[keep]), y[keep]
    out = {}
    for c in SCORED:
        k = L2I[c]
        order = np.argsort(-p[:, k])
        hit = (y[order] == k).astype(np.int64)
        tp = np.cumsum(hit); fp = np.cumsum(1 - hit); fn = hit.sum() - tp
        f = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        i = int(f.argmax())
        out[c] = {"best_f1_ovr": round(float(f[i]), 4), "best_threshold": round(float(p[order[i], k]), 4),
                  "lipton_threshold_F1/2": round(float(f[i]) / 2, 4)}
    return out


def confusion(y, pred):
    keep = y != IGNORE
    m = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(m, (y[keep], pred[keep]), 1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="optional ensemble weights per logits file")
    ap.add_argument("--ceiling", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--compare", nargs="+", default=None, help="baseline dev_logits to compare against (paired bootstrap)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    ids, lengths, lp, y, w = load(a.logits, a.weights)
    m0, per0 = score(y, lp.argmax(1))
    b, m_in = tune(lp, y)
    pred = (lp + b).argmax(1)
    _, per_in = score(y, pred)
    m_cf, per_cf, pred_cf = crossfit(lp, y, lengths)
    lip = lipton_check(lp, y)
    cm = confusion(y, pred)

    ceil = None
    if a.ceiling and os.path.exists(a.ceiling):
        ceil = json.load(open(a.ceiling, encoding="utf-8"))

    L = []
    L.append(f"# Dev review ({len(a.logits)} model(s), {len(ids)} dev passages, {int((y != IGNORE).sum())} scored gaps)\n")
    L.append("| class | argmax F1 | tuned F1 (in-sample) | tuned F1 (cross-fitted) | ceiling est. | gap to ceiling | Lipton: best thr / F1*/2 |")
    L.append("|---|---|---|---|---|---|---|")
    for c in SCORED:
        ce = (ceil or {}).get("ceiling_estimate", {}).get("per_class", {}).get(c)
        ce_s = f"{ce['f1']:.3f} (k={ce['k']})" if ce else "n/a"
        gap = f"{ce['f1'] - per_cf[c]:+.3f}" if ce else ""
        L.append(f"| {c} | {per0[c]:.4f} | {per_in[c]:.4f} | {per_cf[c]:.4f} | {ce_s} | {gap} | "
                 f"{lip[c]['best_threshold']:.3f} / {lip[c]['lipton_threshold_F1/2']:.3f} |")
    cm_macro = (ceil or {}).get("ceiling_estimate", {}).get("macro")
    L.append(f"| **macro** | {m0:.4f} | {m_in:.4f} | **{m_cf:.4f}** | {cm_macro if cm_macro else 'n/a'} | | |\n")
    L.append("biases (added to log-probs): " + ", ".join(f"{c} {b[L2I[c]]:+.1f}" for c in LABELS) + "\n")
    L.append("confusion (rows = truth, cols = prediction, after biases):\n")
    L.append("| | " + " | ".join(LABELS) + " |")
    L.append("|---" * (len(LABELS) + 1) + "|")
    for i, c in enumerate(LABELS):
        L.append(f"| **{c}** | " + " | ".join(str(v) for v in cm[i]) + " |")
    L.append("\n## How to read this\n")
    L.append("- Use the **cross-fitted** column as the expected leaderboard score; in-sample is optimistic.")
    L.append("- **Gap to ceiling** per class says where effort pays. A class far below its ceiling is a modelling problem "
             "(more epochs, bigger/other backbone, ensemble). A class at or above its ceiling estimate is limited by how "
             "consistently the writers used that mark: more training will not move it much.")
    L.append("- The ceiling estimate comes from repeated +-k-word contexts in train. Those are mostly formulaic phrases, which "
             "writers punctuate more consistently than free text, so treat it as OPTIMISTIC: a real gap of 0.1-0.2 to it can be "
             "normal. n/a = the class is too rare to repeat in identical contexts (expected for Q and D here).")
    L.append("- **Lipton check**: if the best one-vs-rest threshold is close to F1*/2 the probabilities are calibrated and the "
             "tuned biases should transfer to test. A large mismatch means the biases are compensating for miscalibration; "
             "trust the cross-fitted score over the in-sample one.")
    cmp = None
    if a.compare:
        ids_b, len_b, lp_b, y_b, _ = load(a.compare)
        assert (ids_b == ids).all() and (y_b == y).all(), "baseline was scored on a different dev split"
        m_b, _, pred_b = crossfit(lp_b, y, lengths)
        mean, lo, hi, pwin = bootstrap_diff(y, pred_cf, pred_b, lengths)
        verdict = "clearly better" if lo > 0 else ("clearly worse" if hi < 0 else "NOT distinguishable from noise")
        cmp = {"baseline": a.compare, "baseline_crossfit": m_b, "diff": mean, "ci95": [lo, hi], "p_better": pwin, "verdict": verdict}
        L.append(f"\n## Comparison vs baseline ({', '.join(a.compare)})\n")
        L.append(f"cross-fitted macro F1: this {m_cf:.4f} vs baseline {m_b:.4f}. Paired bootstrap over dev passages "
                 f"(1000 resamples): diff {mean:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}], better in {pwin:.0%} of resamples "
                 f"-> **{verdict}**.\n")
    for c in ("Q", "D"):
        k = L2I[c]
        if cm[:, k].sum() == 0:
            L.append(f"- WARNING: no {c} predicted on dev. The class scores 0; the predict.py safety net will force some.")
    report = "\n".join(L)
    print(report)
    with open(os.path.join(a.out_dir, "review.md"), "w", encoding="utf-8") as f:
        f.write(report)
    pred_rate = {c: float((pred[y != IGNORE] == L2I[c]).mean()) for c in SCORED}
    with open(os.path.join(a.out_dir, "biases.json"), "w") as f:
        json.dump({"bias": b.tolist(), "labels": LABELS, "weights": w, "dev_pred_rate": pred_rate, "dev_macro_crossfit": m_cf,
                   "dev_macro_insample": m_in, "dev_macro_argmax": m0, "logits": a.logits, "lipton": lip,
                   "per_class_crossfit": per_cf, "compare": cmp}, f, indent=1)
    print("\nwrote", os.path.join(a.out_dir, "biases.json"), "and review.md")


if __name__ == "__main__":
    main()
