"""Data stats + ceiling estimates from the training labels alone (CPU, no model).

Two estimates, per class (the metric is macro, so each class gets its own ceiling):

1. Self-consistency F1 at context width k.
   Group every scored gap by its +-k word context. Inside a group the words are identical, so
   any label disagreement is writer inconsistency that no model seeing only those 2k words can
   remove. Treat each pair of occurrences as (truth, prediction) and pool the counts -> F1.
   That is an inter-annotator style ceiling. As k grows the context gets more informative
   (estimate goes up) but fewer gaps repeat (coverage goes down). Read the widest k that still
   has a few hundred pairs per class.

2. Majority-label oracle at context width k: the best any +-k-word model could do on repeated
   contexts (predict the group majority). An optimistic companion to (1).

3. Full-context self-consistency: passages whose whole text appears more than once in train.
   Same words, whole context -> any disagreement is pure annotation noise. Usually few such
   passages, but when they exist this is the most faithful estimate.

Caveat for (1)/(2): a +-k window cannot see long-range cues (a question word several words
before the ?). For classes that need such cues, small-k numbers are far BELOW what a full-passage
model can reach. So the ceiling estimate only uses k >= 3, and is reported as n/a otherwise.

None of these is a bound on the full-context Bayes limit; they are estimates. Lipton et al. 2014 is
checked separately, against the model's probabilities, in calibrate.py.

usage: python ceiling.py --data_dir DATA --out ceiling.json
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from common import IGNORE, LABELS, SCORED, L2I, f1, find_files, load_test, load_train


def stats(rows, test_rows):
    lens = np.array([len(r["words"]) for r in rows])
    allm = Counter("".join(r["marks"] for r in rows))
    tot = sum(allm.values())
    tl = np.array([len(r["words"]) for r in test_rows])
    s = {
        "train_passages": len(rows),
        "test_passages": len(test_rows),
        "train_words": int(lens.sum()),
        "test_words": int(tl.sum()),
        "words_per_passage_train": {q: int(np.percentile(lens, q)) for q in (50, 90, 99, 100)},
        "words_per_passage_test": {q: int(np.percentile(tl, q)) for q in (50, 90, 99, 100)},
        "gap_label_share": {c: round(allm[c] / tot, 5) for c in "NPCQDX"},
        "gap_label_count": {c: allm[c] for c in "NPCQDX"},
        "passages_with_Q": sum("Q" in r["marks"] for r in rows),
        "passages_with_D": sum("D" in r["marks"] for r in rows),
    }
    # what does X sit next to? (helps guess what X stands for, e.g. ! or ;)
    nxt = Counter()
    for r in rows:
        for i, c in enumerate(r["marks"]):
            if c == "X":
                nxt[r["words"][i + 1][:6]] += 1
    s["X_next_word_top"] = nxt.most_common(10)
    return s


def context_groups(rows, k):
    g = defaultdict(list)
    for r in rows:
        w = ["<s>"] * k + r["words"] + ["</s>"] * k
        for i, y in enumerate(r["labels"][:-1]):
            if y == IGNORE:
                continue
            j = i + k
            g[(tuple(w[j - k + 1 : j + 1]), tuple(w[j + 1 : j + 1 + k]))].append(int(y))
    return [v for v in g.values() if len(v) > 1]


def pair_f1(groups):
    """Pool (truth, pred) over all ordered pairs inside each group, in O(groups * classes)."""
    res, n_pairs = {}, 0
    for c in SCORED:
        k = L2I[c]
        tp = fp = 0
        for v in groups:
            m = len(v)
            a = sum(1 for y in v if y == k)
            tp += a * (a - 1)            # ordered pairs where both are c
            fp += a * (m - a)            # pred c, truth not c (fn is symmetric)
        res[c] = {"f1": round(f1(tp, fp, fp), 4), "occurrences_in_repeats": sum(v.count(k) for v in groups)}
    n_pairs = sum(len(v) * (len(v) - 1) for v in groups)
    return res, n_pairs


def passage_groups(rows):
    """Gaps of passages whose full text repeats; each gap position is its own group across the copies."""
    by_text = defaultdict(list)
    for r in rows:
        by_text[" ".join(r["words"])].append(r["labels"][:-1])
    groups = []
    for labs in by_text.values():
        if len(labs) < 2:
            continue
        for j in range(len(labs[0])):
            v = [int(l[j]) for l in labs if l[j] != IGNORE]
            if len(v) > 1:
                groups.append(v)
    return groups, sum(len(v) > 1 for v in by_text.values())


def majority_oracle(groups):
    t, p = [], []
    for v in groups:
        maj = Counter(v).most_common(1)[0][0]
        t += v
        p += [maj] * len(v)
    t, p = np.array(t), np.array(p)
    out = {}
    for c in SCORED:
        k = L2I[c]
        out[c] = round(f1(int(((t == k) & (p == k)).sum()), int(((t != k) & (p == k)).sum()),
                          int(((t == k) & (p != k)).sum())), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="ceiling.json")
    ap.add_argument("--ks", default="1,2,3,4,5,6")
    a = ap.parse_args()

    files = find_files(a.data_dir)
    rows = load_train(files["train"])
    test_rows = load_test(files["test"])
    out = {"files": files, "stats": stats(rows, test_rows), "by_k": {}}
    s = out["stats"]
    print(json.dumps(s, ensure_ascii=False, indent=1))

    print("\nk | gaps in repeated contexts | pairs | self-consistency F1 P C Q D (n occurrences) | majority oracle P C Q D")
    for k in map(int, a.ks.split(",")):
        groups = context_groups(rows, k)
        pf, npairs = pair_f1(groups)
        mo = majority_oracle(groups)
        cov = sum(len(v) for v in groups)
        out["by_k"][k] = {"gaps_covered": cov, "pairs": npairs, "self_consistency": pf, "majority_oracle": mo}
        line = " ".join(f"{c}={pf[c]['f1']:.3f}({pf[c]['occurrences_in_repeats']})" for c in SCORED)
        print(f"{k} | {cov} | {npairs} | {line} | " + " ".join(f"{mo[c]:.3f}" for c in SCORED))

    pg, n_dup = passage_groups(rows)
    ppf, _ = pair_f1(pg)
    out["full_passage"] = {"duplicated_texts": n_dup, "self_consistency": ppf}
    print(f"\nfull-passage duplicates: {n_dup} texts repeat | " +
          " ".join(f"{c}={ppf[c]['f1']:.3f}({ppf[c]['occurrences_in_repeats']})" for c in SCORED))

    # Per class: full-passage estimate if it has >= 50 occurrences, else the widest k >= 3 with >= 100.
    est = {}
    for c in SCORED:
        best = None
        if ppf[c]["occurrences_in_repeats"] >= 50:
            best = ("full", ppf[c]["f1"])
        else:
            for k, v in sorted(out["by_k"].items()):
                if k >= 3 and v["self_consistency"][c]["occurrences_in_repeats"] >= 100:
                    best = (k, v["self_consistency"][c]["f1"])
        est[c] = {"k": best[0], "f1": best[1]} if best else None
    vals = [v["f1"] for v in est.values() if v]
    out["ceiling_estimate"] = {"per_class": est, "macro": round(sum(vals) / 4, 4) if len(vals) == 4 else None}
    print("\nceiling estimate (full passage if enough repeats, else widest k>=3; null = not enough data):",
          json.dumps(out["ceiling_estimate"]))
    print("k=1,2 rows above are NOT ceilings: they show how much a class depends on context beyond 1-2 words.")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
