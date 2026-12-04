"""Tune per-class logit biases on dev for macro F1, then review the model against the ceiling.

Why biases: argmax is not F1-optimal for rare classes. For calibrated probabilities the
F1-optimal threshold is F1*/2 (Lipton et al. 2014), well below 0.5 for hard classes like Q / D.
We add a bias b_c to each class log-prob and pick b by coordinate ascent on dev macro F1.

Honest number: biases tuned on dev and scored on the same dev are optimistic, so we also report
a 2-fold cross-fitted score (tune on half A, score half B, and vice versa, pooled).

usage: python calibrate.py --logits OUT1/dev_logits.npz [OUT2/dev_logits.npz ...] [--tune_weights] --ceiling ceiling.json --out_dir OUT
"""
import argparse
import json
import os

import numpy as np

from common import IGNORE, LABELS, SCORED, L2I, counts, f1, find_files, leaked_ids, load_train, mask_leaked, score, split

GRID = np.round(np.arange(-3.0, 5.01, 0.1), 2)


def load_all(paths):
    """Per-model dev log-probs, checked to be on the same dev gaps."""
    zs = [np.load(p) for p in paths]
    for z in zs[1:]:
        assert (z["ids"] == zs[0]["ids"]).all(), "dev splits differ between models; ensembling needs the same dev"
    return zs[0]["ids"], zs[0]["lengths"], [z["logp"] for z in zs], zs[0]["y"]


def norm_weights(weights, k):
    """Scalar weights (k,) normalised to sum 1, or class-wise weights (k, n_labels) normalised per class column."""
    w = np.ones(k) if weights is None else np.asarray(weights, dtype=np.float64)
    assert len(w) == k and (w >= 0).all() and (w.sum(0) > 0).all(), "invalid ensemble weights"
    return w / w.sum(0)


def combine(lps, w):
    """Weighted average of log-probs (geometric-mean ensemble). w: one weight per model, or a (models x classes)
    matrix: class-wise weights, so each class score can lean on the member that is best at that class."""
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 1:
        return sum(wi * x for wi, x in zip(w, lps))
    return sum(x * wi[None, :] for wi, x in zip(w, lps))


def load(paths, weights=None):
    ids, lengths, lps, y = load_all(paths)
    w = norm_weights(weights, len(lps))
    return ids, lengths, combine(lps, w), y, w.tolist()


def weight_grid(k, step=0.1):
    """All weight vectors on the simplex with the given step (k=2: 11 points, k=3: 66)."""
    n = int(round(1 / step))
    def rec(k, left):
        if k == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in rec(k - 1, left - i):
                yield (i,) + rest
    return [np.array(v, dtype=np.float64) / n for v in rec(k, n)]


def tune_weights(lps, y, keep=None, mode="scalar"):
    """Pick ensemble weights + biases jointly by tuned macro F1. keep: optional boolean mask of gaps to tune on.
    mode 'scalar': one weight per member. mode 'classwise': start from the scalar optimum, then coordinate ascent over
    each class column of a (members x classes) weight matrix, biases re-tuned every time.
    Grids get coarser with more members so the search stays a few minutes on Colab's CPU:
    scalar 0.1 (<= 3 members: 66 points) / 0.2 (4-5 members: 35 / 126); class-wise 0.2 / 0.25 / 0.5."""
    if keep is not None:
        lps, y = [x[keep] for x in lps], y[keep]
    k_m = len(lps)
    best = (-1.0, None, None)
    for w in weight_grid(k_m, step=0.1 if k_m <= 3 else 0.2):
        b, m = tune(combine(lps, w), y, rounds=2)
        if m > best[0] + 1e-9:
            best = (m, w, b)
    if mode != "classwise":
        return best[1], best[2], best[0]
    m_best, W = best[0], np.tile(best[1][:, None], (1, len(LABELS)))
    grid = weight_grid(k_m, step=0.2 if k_m <= 3 else (0.25 if k_m == 4 else 0.5))
    for k in range(len(LABELS)):
        for g in grid:
            W2 = W.copy(); W2[:, k] = g
            _, m = tune(combine(lps, W2), y, rounds=1)
            if m > m_best + 1e-9:
                m_best, W = m, W2
    b, m = tune(combine(lps, W), y)
    return W, b, m


_SC = np.array([L2I[c] for c in SCORED])


def fast_macro(y, pred):
    """Same value as common.score()[0] for y without IGNORE, from one confusion matrix."""
    K = len(LABELS)
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)                         # = 2tp + fp + fn
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)[_SC].mean())


def macro_from_cm(cm):
    """cm: (..., K, K) confusion matrices -> macro F1 over the scored classes, vectorised over leading dims."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    d = cm.sum(-2) + cm.sum(-1)                       # = 2tp + fp + fn per class
    return (np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)[..., _SC]).mean(-1)


def tune(lp, y, rounds=3):
    """Coordinate ascent on per-class biases, same result as trying every grid value with a full argmax.
    While class k's bias v moves, the other columns are fixed, so a gap goes to k iff margin = lp_k - max_other > -v.
    Sorting the gaps by margin once gives the confusion matrix for every v from cumulative counts: O(n log n) per
    class instead of one full argmax + scoring per grid value."""
    K = len(LABELS)
    keep = y != IGNORE
    lp, y = lp[keep].astype(np.float64), y[keep]
    b = np.zeros(K)
    best = fast_macro(y, lp.argmax(1))
    rows = np.arange(len(y))
    for _ in range(rounds):
        for c in SCORED:
            k = L2I[c]
            other = lp + b
            other[:, k] = -np.inf
            o_arg = other.argmax(1)
            margin = lp[:, k] - other[rows, o_arg]
            cat = y * K + o_arg                                   # cell each gap occupies when it does NOT go to k
            base = np.bincount(cat, minlength=K * K).reshape(K, K)
            order = np.argsort(margin)[::-1]                       # largest margin first = first to switch to k
            n_win = np.searchsorted(-margin[order], GRID, side="left")   # number of gaps with margin > -v
            cs = cat[order]
            mv = np.zeros((len(GRID), K * K), dtype=np.int64)    # cells of the n_win largest-margin gaps, per v
            for cell in np.unique(cs):
                mv[:, cell] = np.searchsorted(np.flatnonzero(cs == cell), n_win)
            mv = mv.reshape(len(GRID), K, K)
            cm = base[None] - mv
            cm[:, :, k] += mv.sum(2)                               # those gaps now predict k, truth unchanged
            scores = macro_from_cm(cm)
            for v, m in zip(GRID, scores):                         # same scan order and tolerance as a plain loop
                if m > best + 1e-9:
                    best = float(m)
                    b = b.copy(); b[k] = v
    return b, best


def folds(lengths, n):
    starts = np.concatenate([[0], np.cumsum(lengths)])
    fold = np.zeros(n, dtype=int)
    for i in range(len(lengths)):
        fold[starts[i]:starts[i + 1]] = i % 2
    return fold


def crossfit(lp, y, lengths, lps=None, mode="scalar"):
    """2-fold by passage: tune on one half, apply to the other; pool the counts.
    With lps (per-model log-probs), the ensemble weights are tuned inside each fold too, so the score stays honest."""
    fold = folds(lengths, len(y))
    pred = np.zeros(len(y), dtype=int)
    for f in (0, 1):
        if lps is None:
            b, _ = tune(lp[fold != f], y[fold != f])
            pred[fold == f] = (lp[fold == f] + b).argmax(1)
        else:
            w, b, _ = tune_weights(lps, y, keep=fold != f, mode=mode)
            pred[fold == f] = (combine(lps, w)[fold == f] + b).argmax(1)
    return score(y, pred) + (pred,)


def diversity(lps, y, names):
    """Do the members make different mistakes? Each member decoded with its own tuned biases.
    Error correlation = Pearson correlation of two members' error indicators over all scored gaps (per pair).
    Per class: true gaps that every member misses vs that at least one member gets (what an ensemble could reach)."""
    keep = y != IGNORE
    yk = y[keep]
    preds = []
    for lp in lps:
        b, _ = tune(lp[keep], yk, rounds=2)
        preds.append((lp[keep] + b).argmax(1))
    errs = [p != yk for p in preds]
    L = ["\n## Ensemble diversity (each member with its own tuned biases)\n"]
    L.append("| member | tuned macro F1 (in-sample) | " + " | ".join(SCORED) + " |")
    L.append("|---" * (len(SCORED) + 2) + "|")
    for n, p in zip(names, preds):
        m, per = score(yk, p)
        L.append(f"| {n} | {m:.4f} | " + " | ".join(f"{per[c]:.4f}" for c in SCORED) + " |")
    out = {"pairs": {}, "per_class": {}}
    L.append("\n| pair | error correlation | " + " | ".join(f"{c}: both / only first / only second wrong" for c in SCORED) + " |")
    L.append("|---" * (len(SCORED) + 2) + "|")
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            ea, eb = errs[i], errs[j]
            corr = float(np.corrcoef(ea, eb)[0, 1]) if ea.any() and eb.any() else float("nan")
            cells = []
            for c in SCORED:
                k = L2I[c]
                rel = (yk == k) | (preds[i] == k) | (preds[j] == k)
                cells.append(f"{(ea & eb & rel).sum()} / {(ea & ~eb & rel).sum()} / {(~ea & eb & rel).sum()}")
            L.append(f"| {names[i]} + {names[j]} | **{corr:.3f}** | " + " | ".join(cells) + " |")
            out["pairs"][f"{names[i]}+{names[j]}"] = corr
    L.append("\n| class | true gaps | recall per member | every member misses | recall if any member is right |")
    L.append("|---|---|---|---|---|")
    for c in SCORED:
        k = L2I[c]
        t = yk == k
        hits = np.stack([p[t] == k for p in preds])
        L.append(f"| {c} | {int(t.sum())} | " + ", ".join(f"{h.mean():.3f}" for h in hits) +
                 f" | {int((~hits.any(0)).sum())} | {hits.any(0).mean():.3f} |")
        out["per_class"][c] = {"all_miss": int((~hits.any(0)).sum()), "any_right_recall": float(hits.any(0).mean())}
    L.append("\nError correlation: 1 = same mistakes (nothing to gain), lower = more complementary. 'Recall if any member "
             "is right' well above every member's own recall = room for the ensemble; gaps every member misses are out "
             "of reach for this ensemble (often label noise, see analyze.py).")
    return "\n".join(L), out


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
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="fixed ensemble weights per logits file")
    ap.add_argument("--tune_weights", nargs="?", const="scalar", default=None, choices=["scalar", "classwise"],
                    help="search ensemble weights on dev jointly with the biases (cross-fitted score stays honest): "
                         "'scalar' = one weight per member, 'classwise' = one weight per member and class")
    ap.add_argument("--exclude_leaked", action="store_true",
                    help="tune and score on dev minus the passages that share text with train (needs --data_dir); "
                         "test was deduplicated against train, so this tracks the leaderboard better")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--ceiling", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--compare", nargs="+", default=None,
                    help="baseline to compare against (paired bootstrap): dev_logits.npz file(s), equally weighted, or one "
                         "biases.json of an earlier ensemble, decoded with its own weights (e.g. the submitted one)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    assert not (a.weights and a.tune_weights), "--weights and --tune_weights are exclusive"

    ids, lengths, lps, y = load_all(a.logits)
    leaked = set()
    if a.exclude_leaked:
        assert a.data_dir, "--exclude_leaked needs --data_dir"
        tr, dv = split(load_train(find_files(a.data_dir)["train"]))
        leaked = leaked_ids(tr, dv)
        y = mask_leaked(y, ids, lengths, leaked)
        print(f"excluding {len(leaked)} dev passages that share text with train ({int((y != IGNORE).sum())} gaps left)")
    tuned_w = a.tune_weights if len(lps) > 1 else None
    if tuned_w:
        w, _, _ = tune_weights(lps, y, mode=tuned_w)
        print("tuned ensemble weights:", np.round(w, 2).tolist())
    else:
        w = norm_weights(a.weights, len(lps))
    w = w.tolist()
    lp = combine(lps, w)
    m0, per0 = score(y, lp.argmax(1))
    b, m_in = tune(lp, y)
    pred = (lp + b).argmax(1)
    _, per_in = score(y, pred)
    m_cf, per_cf, pred_cf = crossfit(lp, y, lengths, lps if tuned_w else None, mode=tuned_w or "scalar")
    lip = lipton_check(lp, y)
    cm = confusion(y, pred)

    ceil = None
    if a.ceiling and os.path.exists(a.ceiling):
        ceil = json.load(open(a.ceiling, encoding="utf-8"))

    L = []
    L.append(f"# Dev review ({len(a.logits)} model(s), {len(ids) - len(leaked)} dev passages"
             + (f", {len(leaked)} leaked ones excluded" if leaked else "") + f", {int((y != IGNORE).sum())} scored gaps)\n")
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
    if len(lps) > 1:
        L.append(f"ensemble weights ({tuned_w or 'fixed'}" + ("; tuned on dev, cross-fitted score re-tunes them per fold" if tuned_w else "")
                 + "):\n")
        for p, wi in zip(a.logits, w):
            name = os.path.basename(os.path.dirname(os.path.abspath(p)))
            L.append(f"- {name}: " + (", ".join(f"{c} {v:.2f}" for c, v in zip(LABELS, wi)) if isinstance(wi, list) else f"{wi:.2f}"))
        L.append("")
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
        if len(a.compare) == 1 and a.compare[0].endswith(".json"):
            ref = json.load(open(a.compare[0]))
            ids_b, len_b, lps_b, y_b = load_all(ref["logits"])
            lp_b = combine(lps_b, norm_weights(ref["weights"], len(lps_b)))
        else:
            ids_b, len_b, lp_b, y_b, _ = load(a.compare)
        y_b = mask_leaked(y_b, ids_b, len_b, leaked)
        assert (ids_b == ids).all() and (y_b == y).all(), "baseline was scored on a different dev split"
        m_b, _, pred_b = crossfit(lp_b, y, lengths)
        mean, lo, hi, pwin = bootstrap_diff(y, pred_cf, pred_b, lengths)
        verdict = "clearly better" if lo > 0 else ("clearly worse" if hi < 0 else "NOT distinguishable from noise")
        cmp = {"baseline": a.compare, "baseline_crossfit": m_b, "diff": mean, "ci95": [lo, hi], "p_better": pwin, "verdict": verdict}
        L.append(f"\n## Comparison vs baseline ({', '.join(a.compare)})\n")
        L.append(f"cross-fitted macro F1: this {m_cf:.4f} vs baseline {m_b:.4f}. Paired bootstrap over dev passages "
                 f"(1000 resamples): diff {mean:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}], better in {pwin:.0%} of resamples "
                 f"-> **{verdict}**.\n")
    div = None
    if len(lps) > 1:
        names = [os.path.basename(os.path.dirname(os.path.abspath(p))) for p in a.logits]
        txt, div = diversity(lps, y, names)
        L.append(txt)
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
                   "per_class_crossfit": per_cf, "compare": cmp, "diversity": div, "weight_mode": tuned_w or "fixed",
                   "excluded_leaked": sorted(leaked)}, f, indent=1)
    print("\nwrote", os.path.join(a.out_dir, "biases.json"), "and review.md")


if __name__ == "__main__":
    main()
