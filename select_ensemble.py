"""Screen every ensemble of trained runs that fits the 600M parameter cap, on clean dev, and rank them.

Fast screen (CPU, ~1 s per set): equal weights + per-class biases tuned on clean dev (dev minus passages that share
text with train). Each set is also described by how different its members' errors are (mean pairwise error
correlation, each member with its own biases): the ensemble only helps where members disagree.
The top --top sets go to candidates.json; the notebook then runs the full calibrate.py on them (class-wise weights,
cross-fitted), which is the number to decide on.

Parameter counts are exact, read from each run's best/config.json (encoder + our 5-class head).

usage: python select_ensemble.py --data_dir DATA --runs_dir RUNS --out_dir RUNS/ensemble_search [--runs a b c]
"""
import argparse
import itertools
import json
import os

import numpy as np

from calibrate import combine, load_all, tune
from common import IGNORE, PARAM_CAP, count_params, find_files, leaked_ids, load_train, mask_leaked, split


def trained_runs(runs_dir):
    """Runs with dev logits and a saved best checkpoint."""
    out = []
    for r in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, r)
        if os.path.exists(os.path.join(d, "dev_logits.npz")) and os.path.exists(os.path.join(d, "best", "config.json")):
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="restrict the pool (default: every trained run in runs_dir)")
    ap.add_argument("--max_members", type=int, default=5)
    ap.add_argument("--cap", type=float, default=PARAM_CAP)
    ap.add_argument("--top", type=int, default=6, help="sets passed on to the full cross-fitted calibration")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    pool = a.runs or trained_runs(a.runs_dir)
    params = {r: count_params(os.path.join(a.runs_dir, r, "best")) for r in pool}
    pool = [r for r in pool if params[r] <= a.cap]
    ids, lengths, lps, y = load_all([os.path.join(a.runs_dir, r, "dev_logits.npz") for r in pool])
    tr, dv = split(load_train(find_files(a.data_dir)["train"]))
    leaked = leaked_ids(tr, dv)
    y = mask_leaked(y, ids, lengths, leaked)
    keep = y != IGNORE
    yk = y[keep]
    lp = {r: x[keep] for r, x in zip(pool, lps)}
    print(f"pool: {len(pool)} runs, clean dev {int(keep.sum())} gaps ({len(leaked)} leaked passages excluded)")

    # each member alone, with its own biases
    solo, err = {}, {}
    for r in pool:
        b, m = tune(lp[r], yk, rounds=2)
        solo[r] = m
        err[r] = (lp[r] + b).argmax(1) != yk

    sets = [c for k in range(2, a.max_members + 1) for c in itertools.combinations(pool, k)
            if sum(params[r] for r in c) <= a.cap]
    print(f"{len(sets)} sets fit under {a.cap / 1e6:.0f}M parameters")
    rows = []
    for c in sets:
        _, m = tune(combine([lp[r] for r in c], np.ones(len(c)) / len(c)), yk, rounds=2)
        corr = np.mean([np.corrcoef(err[i], err[j])[0, 1] for i, j in itertools.combinations(c, 2)])
        all_wrong = int(np.all([err[r] for r in c], 0).sum())
        rows.append({"members": list(c), "params_m": round(sum(params[r] for r in c) / 1e6, 1), "screen_macro": m,
                     "mean_error_corr": float(corr), "all_members_wrong": all_wrong})
    rows.sort(key=lambda r: -r["screen_macro"])

    # top sets, plus the best set of each size if it screens within 0.004 of the best, so a smaller ensemble that is
    # nearly as good still gets a full evaluation (full calibration of a 5-member set costs minutes of CPU)
    top = rows[: a.top]
    for k in range(2, a.max_members + 1):
        best_k = next((r for r in rows if len(r["members"]) == k), None)
        if best_k and best_k not in top and best_k["screen_macro"] >= rows[0]["screen_macro"] - 0.004:
            top.append(best_k)
    with open(os.path.join(a.out_dir, "candidates.json"), "w") as f:
        json.dump({"candidates": top, "params": {r: params[r] / 1e6 for r in pool}}, f, indent=1)

    L = ["# Ensemble search (clean dev, fast screen: equal weights + tuned biases, in-sample)\n",
         f"{len(pool)} trained runs, {len(sets)} sets under {a.cap / 1e6:.0f}M. Clean dev: {int(keep.sum())} gaps.\n",
         "## Members alone (own biases, in-sample)\n", "| run | params | macro |", "|---|---|---|"]
    L += [f"| {r} | {params[r] / 1e6:.1f}M | {solo[r]:.4f} |" for r in sorted(pool, key=lambda r: -solo[r])]
    L += ["\n## Error correlation between members (1 = identical mistakes)\n",
          "| | " + " | ".join(pool) + " |", "|---" * (len(pool) + 1) + "|"]
    for i in pool:
        L.append(f"| {i} | " + " | ".join(f"{np.corrcoef(err[i], err[j])[0, 1]:.2f}" for j in pool) + " |")
    L += ["\n## Best 25 sets\n", "| members | params | screen macro | mean error corr | gaps all members miss |",
          "|---|---|---|---|---|"]
    L += [f"| {' + '.join(r['members'])} | {r['params_m']}M | {r['screen_macro']:.4f} | {r['mean_error_corr']:.2f} | "
          f"{r['all_members_wrong']} |" for r in rows[:25]]
    L.append(f"\nPassed on for full calibration (class-wise weights, cross-fitted): {len(top)} sets.")
    report = "\n".join(L)
    with open(os.path.join(a.out_dir, "screen.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
