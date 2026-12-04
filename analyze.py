"""Error analysis on dev: where does the (calibrated) model or ensemble go wrong, what does it cost, and is it fixable?

Decodes dev exactly like predict.py (ensemble weights + per-class biases from calibrate.py's biases.json), joins the
predictions back to the dev words, and reports:
1. where the points are: per-class F1 with a bootstrap 95% interval, and how much macro F1 each class's errors cost
2. model error or label ambiguity? Every error is looked up in the TRAIN split: the same 2 words on each side, else
   the word pair around the gap (only counted when train is genuinely split there). Where train punctuates the context
   both ways, the writers are inconsistent and no model can be right on both. Gives a noise-adjusted macro F1.
3. connector words (و / كما / لكن ...): how train itself splits P / C / N before them, next to the dev error rate
4. slices (position, length, distance to last boundary, digits, question word, speech verb), each with the macro
   F1 gained if that slice's errors were fixed, so the patterns are ranked by what they cost
5. confidence: precision per confidence bin per class, and how many errors are confident
6. words over-represented around misses and false alarms
7. ensembles: each member with its own biases vs the ensemble, per class: errors fixed, errors introduced
8. examples grouped by the check in 2: likely model errors first (worth reading), then not checkable, then likely
   label ambiguity; errors.csv holds every error with its verdict, train context counts and member predictions

The in-sample biases are tuned on this same dev, so absolute numbers are slightly optimistic; read the patterns.

usage: python analyze.py --data_dir DATA --biases RUN/cal/biases.json --out_dir RUN/analysis
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from calibrate import combine, fast_macro, load_all, tune
from common import IGNORE, L2I, LABELS, SCORED, find_files, load_train, model_view, split

# unambiguous interrogatives only: ما / من / أم / لم / أي are far more often "what/which", "from", "or", negation
QUESTION_WORDS = {"هل", "ماذا", "لماذا", "كيف", "متى", "أين", "كم", "أليس", "ماهي", "ماهو", "أيهما", "كيفية"}
SPEECH_VERBS = re.compile(r"^(و|ف)?(قال|يقول|تقول|أضاف|يضيف|تضيف|تابع|يتابع|قائلا|قائلة|مضيفا|مضيفة|أوضح|يوضح|أكد|يؤكد|"
                          r"كتب|غرد|ذكر|أعلن|صرح|جاء|نص|ونص|التالي|الآتي|يلي|كالتالي|كالآتي)")
DIGIT = re.compile(r"\d")
CTX = 8
K = len(LABELS)
SC = np.array([L2I[c] for c in SCORED])


def norm(w):
    return model_view(w).strip("«»\"'()[]")


def has_qword(words, i, marks_true):
    """Question word since the last sentence boundary (true P/Q/D) before gap i, within 25 words."""
    for j in range(i, max(-1, i - 25), -1):
        if j < i and marks_true[j] in "PQD":
            return False
        w = norm(words[j])
        if w in QUESTION_WORDS or (w[:1] in "وف" and w[1:] in QUESTION_WORDS):
            return True
    return False


def f1s(t, p):
    """Per-class F1 for all labels (index = class id), from one confusion matrix."""
    cm = np.bincount(t * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def gain_if_fixed(t, p, mask):
    """Macro F1 gained if the errors inside mask were predicted correctly."""
    p2 = p.copy()
    p2[mask] = t[mask]
    return fast_macro(t, p2) - fast_macro(t, p)


def bootstrap_f1(t, p, pidx, n_pass, B=1000, seed=0):
    """95% interval of each scored class's F1 and of macro F1, resampling dev passages (pooled counts, like the metric)."""
    per = np.zeros((n_pass, len(SC), 3))
    for j, k in enumerate(SC):
        per[:, j, 0] = np.bincount(pidx, weights=(t == k) & (p == k), minlength=n_pass)
        per[:, j, 1] = np.bincount(pidx, weights=(t != k) & (p == k), minlength=n_pass)
        per[:, j, 2] = np.bincount(pidx, weights=(t == k) & (p != k), minlength=n_pass)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B // 100):
        tot = per[rng.integers(0, n_pass, (100, n_pass))].sum(1)            # 100 x class x (tp, fp, fn)
        d = 2 * tot[..., 0] + tot[..., 1] + tot[..., 2]
        out.append(np.where(d > 0, 2 * tot[..., 0] / np.maximum(d, 1), 0))
    f = np.concatenate(out)                                                   # B x class
    f = np.concatenate([f, f.mean(1, keepdims=True)], 1)                      # + macro
    return np.percentile(f, 2.5, 0), np.percentile(f, 97.5, 0)


def train_contexts(rows):
    """Label counts of every scored train gap, keyed by its +-2-word context, its word pair, and the word after it."""
    c2, c1 = defaultdict(lambda: np.zeros(K, dtype=np.int64)), defaultdict(lambda: np.zeros(K, dtype=np.int64))
    nxt = defaultdict(lambda: np.zeros(K, dtype=np.int64))
    for r in rows:
        w = ["<s>"] + [norm(x) for x in r["words"]] + ["</s>"]
        for i, y in enumerate(r["labels"][:-1]):
            if y == IGNORE:
                continue
            j = i + 1                                   # w[j] = word before the gap, w[j+1] = word after
            c2[(w[j - 1], w[j], w[j + 1], w[j + 2])][y] += 1
            c1[(w[j], w[j + 1])][y] += 1
            nxt[w[j + 1]][y] += 1
    return c2, c1, nxt


AMBIGUOUS = ("same context: train agrees with model", "same context: tie", "word pair: split in train")


def train_verdict(c2, c1, w, i, t, p):
    """How does train label this gap's context? Returns (verdict, counts used).
    1. Same 2 words before and after, seen >= 2 times: which of the two marks (label t, prediction p) train prefers.
    2. Otherwise the word pair around the gap, seen >= 5 times. Almost every word pair is mostly N, so a pair only
       counts as evidence of ambiguity when train is genuinely split: both marks have >= 25% of its occurrences."""
    ww = ["<s>"] + w + ["</s>"]
    j = i + 1
    v = c2.get((ww[j - 1], ww[j], ww[j + 1], ww[j + 2]))
    if v is not None and v.sum() >= 2:
        if v[p] > v[t]:
            return "same context: train agrees with model", v
        return ("same context: train agrees with label" if v[t] > v[p] else "same context: tie"), v
    v = c1.get((ww[j], ww[j + 1]))
    if v is not None and v.sum() >= 5:
        st, sp = v[t] / v.sum(), v[p] / v.sum()
        if min(st, sp) >= 0.25:
            return "word pair: split in train", v
        return ("word pair: train agrees with label" if st > sp else "word pair: train agrees with model"), v
    return "unseen", None


def fmt_counts(v):
    return " ".join(f"{LABELS[k]}:{int(v[k])}" for k in range(K) if v[k]) if v is not None else ""


def slice_table(title, keys, t, p):
    """Recall / precision per scored class for each slice value, plus the macro F1 its errors cost."""
    L = [f"\n### {title}\n", "| slice | gaps | " + " | ".join(f"{c} n / R / P" for c in SCORED) + " | macro gain if fixed |",
         "|---" * (len(SCORED) + 3) + "|"]
    for v in sorted(set(keys), key=str):
        s = keys == v
        cells = []
        for c in SCORED:
            k = L2I[c]
            n = int((t[s] == k).sum())
            np_ = int((p[s] == k).sum())
            tp = int(((t[s] == k) & (p[s] == k)).sum())
            cells.append(f"{n} / {f'{tp / n:.2f}' if n else '-'} / {f'{tp / np_:.2f}' if np_ else '-'}")
        g = gain_if_fixed(t, p, s & (t != p))
        L.append(f"| {v} | {int(s.sum())} | " + " | ".join(cells) + f" | {g:+.4f} |")
    return L


def overrep(words_at, mask, base_mask, top=12, min_n=4):
    """Words most over-represented in mask vs base_mask (lift = share in mask / share in base)."""
    a, b = Counter(words_at[mask]), Counter(words_at[base_mask])
    na, nb = max(1, mask.sum()), max(1, base_mask.sum())
    rows = [(w, n, n / na / ((b[w] + 1) / nb)) for w, n in a.items() if n >= min_n]
    rows.sort(key=lambda r: (-r[1] * np.log(max(r[2], 1.0001)), -r[1]))
    return ", ".join(f"{w} ({n}, x{lift:.1f})" for w, n, lift in rows[:top]) or "(none with >= %d)" % min_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--biases", required=True, help="biases.json from calibrate.py (single model or ensemble)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--examples", type=int, default=10, help="examples shown per class, error type and verdict")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cal = json.load(open(a.biases))
    ids, lengths, lps, y = load_all(cal["logits"])
    w_ens = np.asarray(cal.get("weights", [1.0 / len(lps)] * len(lps)))
    lp = combine(lps, w_ens) + np.asarray(cal["bias"])
    pred = lp.argmax(1)
    prob = np.exp(lp - lp.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    names = [os.path.basename(os.path.dirname(os.path.abspath(p))) for p in cal["logits"]]

    tr, dv = split(load_train(find_files(a.data_dir)["train"]))
    by_id = {r["id"]: r for r in dv}
    rows = [by_id[i] for i in ids]
    assert [len(r["words"]) - 1 for r in rows] == list(lengths), "dev rows do not match the logits"
    c2, c1, nxt_train = train_contexts(tr)

    # one record per gap
    feats = defaultdict(list)
    for pi, r in enumerate(rows):
        w, m = r["words"], r["marks"]
        wn = [norm(x) for x in w]
        n = len(m)
        last = -1
        for i in range(n):
            feats["prev"].append(wn[i]); feats["next"].append(wn[i + 1])
            rel = i / max(1, n - 1)
            feats["pos"].append("1 first 10%" if rel < 0.1 else ("3 last 10%" if rel > 0.9 else "2 middle"))
            feats["plen"].append("1 <=30 words" if n < 30 else ("2 30-80" if n < 80 else ("3 80-150" if n < 150 else "4 >150")))
            d = i - last
            feats["dist"].append("1 <=3" if d <= 3 else ("2 4-10" if d <= 10 else ("3 11-25" if d <= 25 else "4 >25")))
            if m[i] in "PQD":
                last = i
            feats["num"].append("digit next to gap" if DIGIT.search(w[i]) or DIGIT.search(w[i + 1]) else "no digit")
            feats["cue_q"].append("question word in clause" if has_qword(w, i, m) else "no question word")
            feats["cue_d"].append("speech verb / 'following' before" if SPEECH_VERBS.match(wn[i]) or
                                  (i > 0 and SPEECH_VERBS.match(wn[i - 1])) else "no speech verb")
            feats["pid"].append(r["id"]); feats["pidx"].append(pi); feats["gi"].append(i)
    keep = y != IGNORE
    F = {k: np.array(v)[keep] for k, v in feats.items()}
    t, p, pr = y[keep], pred[keep], prob[keep]
    err = t != p
    base_macro = fast_macro(t, p)
    rows_by_id = {r["id"]: r for r in rows}

    # train-context verdict for every error
    verdict = np.array([""] * len(t), dtype=object)
    ctx_str = np.array([""] * len(t), dtype=object)
    for j in np.where(err)[0]:
        r = rows_by_id[F["pid"][j]]
        verdict[j], v = train_verdict(c2, c1, [norm(x) for x in r["words"]], F["gi"][j], t[j], p[j])
        ctx_str[j] = fmt_counts(v)
    ambiguous = err & np.isin(verdict, AMBIGUOUS)
    model_err = err & np.char.endswith(verdict.astype(str), "agrees with label")

    L = [f"# Dev error analysis ({len(rows)} passages, {int(keep.sum())} scored gaps)\n",
         f"models: {', '.join(names)}  weights: {np.round(w_ens, 2).tolist()}  biases: "
         + ", ".join(f"{c} {b:+.1f}" for c, b in zip(LABELS, cal['bias'])) + "\n"]

    # 1. where the points are
    lo, hi = bootstrap_f1(t, p, F["pidx"], len(rows))
    f = f1s(t, p)
    L.append("## 1. Where the points are\n")
    L.append("| class | true n | F1 | 95% interval | misses | false alarms | macro gain if all its errors fixed | "
             "of its errors, ambiguous in train | macro gain if only the others fixed |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for j, c in enumerate(SCORED):
        k = L2I[c]
        rel = err & ((t == k) | (p == k))
        L.append(f"| {c} | {int((t == k).sum())} | {f[k]:.4f} | [{lo[j]:.3f}, {hi[j]:.3f}] | {int((err & (t == k)).sum())} | "
                 f"{int((err & (p == k)).sum())} | {gain_if_fixed(t, p, rel):+.4f} | "
                 f"{(ambiguous & rel).sum() / max(1, rel.sum()):.0%} | {gain_if_fixed(t, p, rel & ~ambiguous):+.4f} |")
    adj = fast_macro(t, np.where(ambiguous, t, p))
    L.append(f"| **macro** | | **{base_macro:.4f}** | [{lo[-1]:.3f}, {hi[-1]:.3f}] | | | | | |\n")
    L.append(f"Noise-adjusted macro F1 (errors in contexts that train itself labels ambiguously counted as right, see section 2): "
             f"**{adj:.4f}** ({adj - base_macro:+.4f}). It is a lower bound on label noise: most errors have no repeated "
             "context to check. 'Gain if only the others fixed' = headroom left for modelling work on that class.")

    # 2. model error or label ambiguity
    L.append("\n## 2. Model error or label ambiguity? (each error looked up in the train split)\n")
    L.append("Level 1: the same 2 words before and 2 after the gap, seen >= 2 times in train. Level 2 (if level 1 is unseen): "
             "the word pair around the gap, seen >= 5 times, counted as ambiguous only if train is split (both marks >= 25%). "
             "Local context only: a mark decided by words further away can look inconsistent here.\n")
    L.append("| class | error type | n | same context seen | of those: train agrees with model / label / tie | "
             "word pair seen | of those: split in train | ambiguous overall | likely model error overall |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    vs = verdict.astype(str)
    for c in SCORED:
        k = L2I[c]
        for kind, m in (("miss", err & (t == k)), ("false alarm", err & (p == k))):
            n = int(m.sum())
            if not n:
                continue
            s1 = m & np.char.startswith(vs, "same context")
            s2 = m & np.char.startswith(vs, "word pair")
            pc = lambda a_, b_: f"{a_.sum() / max(1, b_.sum()):.0%}"
            L.append(f"| {c} | {kind} | {n} | {pc(s1, m)} | {pc(m & (vs == AMBIGUOUS[0]), s1)} / "
                     f"{pc(m & (vs == 'same context: train agrees with label'), s1)} / {pc(m & (vs == AMBIGUOUS[1]), s1)} | "
                     f"{pc(s2, m)} | {pc(m & (vs == AMBIGUOUS[2]), s2)} | {pc(m & ambiguous, m)} | {pc(m & model_err, m)} |")
    L.append("\n'Ambiguous' errors sit in contexts that train itself punctuates both ways: no model can be right on both "
             "copies. 'Likely model error' = train clearly prefers the dev label there: those are the errors to study.")

    # where the misses go
    L.append("\n## Where the misses go (rows = truth, % of that class)\n")
    L.append("| truth | n | " + " | ".join(f"-> {c}" for c in LABELS) + " |")
    L.append("|---" * (len(LABELS) + 2) + "|")
    for c in LABELS:
        k = L2I[c]
        n = int((t == k).sum())
        L.append(f"| {c} | {n} | " + " | ".join(f"{(p[t == k] == L2I[d]).mean():.1%}" if n else "-" for d in LABELS) + " |")

    # 3. connector words
    L.append("\n## 3. Words after the gap that drive P / C / N confusions\n")
    L.append("How train itself punctuates before each word, next to dev errors there. When train splits evenly, the mark is "
             "a style choice and errors are expected.\n")
    L.append("| word after gap | dev gaps | dev errors | error rate | train before it: N / P / C share | most common dev confusion |")
    L.append("|---|---|---|---|---|---|")
    conf = err & np.isin(t, [L2I["N"], L2I["P"], L2I["C"]]) & np.isin(p, [L2I["N"], L2I["P"], L2I["C"]])
    for wd, ne in Counter(F["next"][conf]).most_common(15):
        s = F["next"] == wd
        v = nxt_train.get(wd, np.zeros(K))
        tot = max(1, v.sum())
        pairs = Counter(f"{LABELS[a_]}->{LABELS[b_]}" for a_, b_ in zip(t[s & conf], p[s & conf])).most_common(1)[0]
        L.append(f"| {wd} | {int(s.sum())} | {ne} | {ne / s.sum():.0%} | {v[0] / tot:.0%} / {v[1] / tot:.0%} / {v[2] / tot:.0%} | "
                 f"{pairs[0]} ({pairs[1]}) |")

    # 4. slices
    L.append("\n## 4. Slices (n = true count, R = recall, P = precision; last column ranks what each slice costs)")
    L += slice_table("position of the gap in the passage", F["pos"], t, p)
    L += slice_table("passage length", F["plen"], t, p)
    L += slice_table("words since the previous true P / Q / D", F["dist"], t, p)
    L += slice_table("digits next to the gap", F["num"], t, p)
    L += slice_table("Q cue: question word earlier in the same sentence", F["cue_q"], t, p)
    L += slice_table("D cue: speech verb or 'the following' right before the gap", F["cue_d"], t, p)

    # 5. confidence
    L.append("\n## 5. Confidence: when the model predicts a class with probability p, how often is it right?\n")
    bins = [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]
    L.append("| class | " + " | ".join(f"p {a_:.1f}-{min(b_, 1):.1f}: n / precision" for a_, b_ in bins) + " | errors with p >= 0.9 |")
    L.append("|---" * (len(bins) + 2) + "|")
    for c in SCORED:
        k = L2I[c]
        s = p == k
        cells = []
        for a_, b_ in bins:
            m = s & (pr[:, k] >= a_) & (pr[:, k] < b_)
            cells.append(f"{int(m.sum())} / {f'{(t[m] == k).mean():.2f}' if m.any() else '-'}")
        e = err & ((t == k) | (p == k))
        conf_e = e & (pr[np.arange(len(p)), p] >= 0.9)
        L.append(f"| {c} | " + " | ".join(cells) + f" | {int(conf_e.sum())} of {int(e.sum())} |")
    L.append("\nPrecision should rise with p. Many errors at p >= 0.9 usually means label noise (see section 2) rather than "
             "an uncertain model.")

    # 6. words around errors
    L.append("\n## 6. Words over-represented around errors (count, lift vs. all gaps of that true class)\n")
    for c in SCORED:
        k = L2I[c]
        miss, hit = (t == k) & (p != k), (t == k)
        fa, notc = (t != k) & (p == k), (t != k)
        L.append(f"**{c}**  ")
        L.append(f"- misses ({int(miss.sum())}), word before: {overrep(F['prev'], miss, hit)}  ")
        L.append(f"- misses, word after: {overrep(F['next'], miss, hit)}  ")
        L.append(f"- false alarms ({int(fa.sum())}), word before: {overrep(F['prev'], fa, notc)}  ")
        L.append(f"- false alarms, word after: {overrep(F['next'], fa, notc)}\n")

    # 7. ensemble vs members
    member_preds = []
    if len(lps) > 1:
        for lpm in lps:
            b, _ = tune(lpm, y, rounds=2)
            member_preds.append((lpm + b).argmax(1)[keep])
        L.append("## 7. Ensemble vs its members (each member with its own tuned biases)\n")
        L.append("| member | weight | macro F1 | " + " | ".join(f"{c}: F1 / fixed by ensemble / broken by ensemble" for c in SCORED) + " |")
        L.append("|---" * (len(SCORED) + 3) + "|")
        for nm, wi, pm in zip(names, w_ens, member_preds):
            fm = f1s(t, pm)
            cells = []
            for c in SCORED:
                k = L2I[c]
                rel = (t == k) | (pm == k) | (p == k)
                cells.append(f"{fm[k]:.3f} / {int((rel & (pm != t) & (p == t)).sum())} / {int((rel & (pm == t) & (p != t)).sum())}")
            wtxt = f"{wi:.2f}" if np.ndim(wi) == 0 else "/".join(f"{v:.1f}" for v in wi)   # class-wise: N/P/C/Q/D
            L.append(f"| {nm} | {wtxt} | {fast_macro(t, pm):.4f} | " + " | ".join(cells) + " |")
        L.append(f"| **ensemble** | | **{base_macro:.4f}** | " + " | ".join(f"{f[L2I[c]]:.3f}" for c in SCORED) + " |")
        allw = np.all([pm != t for pm in member_preds], 0)
        L.append(f"\n{int(allw.sum())} scored gaps are wrong in every member ({int((allw & err).sum())} of them also in the ensemble); "
                 f"{int((err & ~allw).sum())} ensemble errors are gaps that at least one member got right.")

    # 8. examples + errors.csv
    def context(rid, i):
        r = rows_by_id[rid]
        w, m = r["words"], r["marks"]
        s, e = max(0, i - CTX), min(len(w), i + CTX + 2)
        out = []
        for j in range(s, e):
            tok = w[j]
            if j == i:
                tok += " ⟦?⟧"
            elif j < len(m) and m[j] != "N":
                tok += f"[{m[j]}]"
            out.append(tok)
        return " ".join(out)

    with open(os.path.join(a.out_dir, "errors.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "gap", "true", "pred", "p_true", "p_pred", "verdict", "train_context_labels",
                     "word_before", "word_after"] + [f"pred_{n}" for n in names if len(lps) > 1] + ["context"])
        for j in np.where(err)[0]:
            wr.writerow([F["pid"][j], F["gi"][j], LABELS[t[j]], LABELS[p[j]], f"{pr[j, t[j]]:.3f}", f"{pr[j, p[j]]:.3f}",
                         verdict[j], ctx_str[j], F["prev"][j], F["next"][j]]
                        + [LABELS[pm[j]] for pm in member_preds] + [context(F["pid"][j], F["gi"][j])])
    L.append("\n## 8. Examples (⟦?⟧ = the gap; other true marks in brackets; most confident first)\n")
    L.append("Grouped by section 2's check. Read the 'likely model error' groups first: those are what a better model or "
             "ensemble can still fix.\n")
    for c in SCORED:
        k = L2I[c]
        for kind, mask in (("missed", (t == k) & err), ("false alarm", (p == k) & err)):
            for grp, gm in (("likely model error (train prefers the label)", model_err),
                            ("not checkable (context unseen or one-sided pair)", ~model_err & ~ambiguous),
                            ("likely label ambiguity (train punctuates this context both ways)", ambiguous)):
                ix = np.where(mask & gm)[0]
                if not len(ix):
                    continue
                ix = ix[np.argsort(-pr[ix, p[ix]])][: a.examples]
                L.append(f"\n**{c} {kind}: {grp}** ({len(np.where(mask & gm)[0])})\n")
                for j in ix:
                    L.append(f"- true {LABELS[t[j]]}, pred {LABELS[p[j]]} ({pr[j, p[j]]:.2f}) [train: {ctx_str[j] or '-'}]: "
                             f"{context(F['pid'][j], F['gi'][j])}")

    report = "\n".join(L)
    with open(os.path.join(a.out_dir, "errors.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    print("\nwrote", os.path.join(a.out_dir, "errors.md"), "and errors.csv")


if __name__ == "__main__":
    main()
