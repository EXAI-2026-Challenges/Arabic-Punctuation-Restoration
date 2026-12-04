"""Deep error analysis of the members and the ensemble, to decide what to change next. CPU only, uses dev_logits.

Writes OUT/report.md, OUT/summary.json and OUT/category_errors.csv:
1. honest scores: each member and the ensemble on all of dev and on clean dev (dev minus passages that share text
   with train; test was deduplicated against train, so clean dev is what tracks the leaderboard)
2. error taxonomy: every gap is tagged with linguistic context categories (connector after the gap, relative pronoun,
   time expression before, title/apposition, list و, speech verb, question word, digits/Latin, passage start/end,
   short/long sentence, near a quote). Per category: per-class recall/precision, macro F1 cost, how many errors are
   near the decision boundary (threshold-fixable) and which member makes the fewest errors there
3. what the models do well: the categories and classes with the best results
4. member strengths per class: where a class-wise weighting could help
5. member agreement: accuracy when all members agree vs disagree (what a better combiner could gain)
6. margins: how far each error is from the decision boundary, per class
7. tokenization (optional, needs transformers + each member's best/ tokenizer): error rate by subword count of the
   word before the gap
8. label-noise floor: punctuation agreement between exact duplicate passages in train
9. ranked recommendations computed from the numbers above

usage: python deep_analysis.py --data_dir DATA --ensemble runs/ensemble3/biases.json --out_dir runs/deep_analysis
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from analyze import DIGIT, QUESTION_WORDS, SPEECH_VERBS, bootstrap_f1, f1s, gain_if_fixed, norm
from calibrate import combine, crossfit, fast_macro, load_all, tune
from common import IGNORE, L2I, LABELS, SCORED, find_files, leaked_ids, load_train, mask_leaked, model_view, split

K = len(LABELS)
CONNECTORS = {"كما", "لكن", "ولكن", "بينما", "حيث", "وهو", "وهي", "وذلك", "فيما", "أما", "إذ", "إلا", "بل", "ثم", "لذلك",
              "وبالتالي", "كذلك", "أيضا", "فقد", "وقد", "لقد", "إذا", "وإذا", "حتى", "غير", "رغم", "بعدما", "عندما", "حين"}
RELATIVE = {"الذي", "التي", "الذين", "اللذين", "اللتين", "اللواتي", "اللاتي", "أن", "إن", "أنه", "أنها", "إنه", "إنها", "أو",
            "ما", "مما", "والذي", "والتي", "الذى"}
PREPS = {"في", "من", "على", "إلى", "عن", "مع", "بعد", "قبل", "خلال", "منذ", "عبر", "بين", "حول", "لدى", "عند", "نحو", "ضد",
         "بسبب", "وفق", "حسب"}
TIME = re.compile(r"^(و|ف)?(ال)?(سبت|أحد|احد|اثنين|إثنين|ثلاثاء|أربعاء|اربعاء|خميس|جمعة|يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|"
                  r"يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|كانون|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|"
                  r"تشرين|ماضي|ماضية|مقبل|مقبلة|حالي|حالية|يوم|اليوم|أمس|غدا|صباح|مساء|عام|العام|الأسبوع|الشهر)$|^(19|20)\d\d$")
TITLES = {"الرئيس", "رئيس", "وزير", "وزيرة", "المتحدث", "المتحدثة", "الأمين", "مدير", "مديرة", "السفير", "الملك", "الأمير",
          "الشيخ", "الدكتور", "د", "النائب", "القائد", "قائد", "المدير", "الناطق", "رئيسة", "زعيم", "المستشار", "الجنرال",
          "اللواء", "العميد", "العقيد", "المبعوث", "مندوب", "المرشح", "المدرب", "اللاعب", "الكاتب", "الباحث", "الخبير"}
NISBA = re.compile(r"^ال.{2,}ي$")            # الروسي, الأمريكي: nationality adjective, often right before a name


def categories(w, i, m, last_boundary):
    """Context categories of gap i (between w[i] and w[i+1]); w normalized words, m true marks. Non-exclusive."""
    nxt, prv = w[i + 1], w[i]
    prv2 = w[i - 1] if i > 0 else ""
    n = len(m)
    cats = []
    if nxt in CONNECTORS:
        cats.append("next: clause connector (كما/لكن/حيث/وهو...)")
    elif nxt in RELATIVE:
        cats.append("next: relative/complement (الذي/التي/أن/إن/أو)")
    elif nxt in PREPS:
        cats.append("next: preposition (في/من/على/بعد...)")
    elif nxt.startswith("و") and len(nxt) > 2:
        cats.append("next: و-word (new clause or list item)")
    if TIME.match(prv):
        cats.append("before: time expression (day/month/year/الماضي)")
    if prv in TITLES or prv2 in TITLES or NISBA.match(prv):
        cats.append("apposition: title/nationality before a name")
    if SPEECH_VERBS.match(prv) or SPEECH_VERBS.match(prv2):
        cats.append("speech verb / 'the following' just before")
    j, has_q = i, False
    while j >= 0 and i - j < 25 and not (j < i and m[j] in "PQD"):
        wj = w[j]
        if wj in QUESTION_WORDS or (wj[:1] in "وف" and wj[1:] in QUESTION_WORDS):
            has_q = True
            break
        j -= 1
    if has_q:
        cats.append("question word earlier in the sentence")
    if DIGIT.search(prv) or DIGIT.search(nxt):
        cats.append("digits next to the gap")
    if re.search(r"[A-Za-z]", prv + nxt):
        cats.append("Latin script next to the gap")
    if i < 3:
        cats.append("passage start (first 3 gaps)")
    if i >= n - 3:
        cats.append("passage end (last 3 gaps)")
    d = i - last_boundary
    if d <= 10:
        cats.append("short sentence so far (<=10 words)")
    elif d > 25:
        cats.append("long sentence so far (>25 words)")
    if any(m[k] == "X" for k in range(max(0, i - 3), min(n, i + 4)) if k != i):
        cats.append("near a quote mark (X within 3 gaps)")
    return cats


def per_class_table(t, p):
    f = f1s(t, p)
    cells = []
    for c in SCORED:
        k = L2I[c]
        n, np_ = int((t == k).sum()), int((p == k).sum())
        tp = int(((t == k) & (p == k)).sum())
        cells.append(f"{n} / {f'{tp / n:.2f}' if n else '-'} / {f'{tp / np_:.2f}' if np_ else '-'}")
    return f, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ensemble", required=True, help="biases.json of the ensemble (from calibrate.py)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--no_tokenizers", action="store_true", help="skip section 7 (needs transformers + best/ dirs)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cal = json.load(open(a.ensemble))
    ids, lengths, lps, y_full = load_all(cal["logits"])
    names = [os.path.basename(os.path.dirname(os.path.abspath(p))) for p in cal["logits"]]
    W = np.asarray(cal["weights"])
    tr, dv = split(load_train(find_files(a.data_dir)["train"]))
    by_id = {r["id"]: r for r in dv}
    rows = [by_id[i] for i in ids]
    assert [len(r["words"]) - 1 for r in rows] == list(lengths), "dev rows do not match the logits"
    leaked = leaked_ids(tr, dv)
    y_clean = mask_leaked(y_full, ids, lengths, leaked)

    # ---- decode every model (members with their own biases tuned on clean dev, ensemble with its biases)
    ens_lp = combine(lps, W) + np.asarray(cal["bias"])
    systems = {}
    for nm, lp in zip(names, lps):
        b, _ = tune(lp, y_clean)
        systems[nm] = lp + b
    systems["ENSEMBLE"] = ens_lp
    preds = {k: v.argmax(1) for k, v in systems.items()}

    keep = y_clean != IGNORE
    t = y_clean[keep]
    P = {k: v[keep] for k, v in preds.items()}
    p = P["ENSEMBLE"]
    lpk = ens_lp[keep]
    err = t != p
    margin = np.where(err, lpk[np.arange(len(t)), t] - lpk[np.arange(len(t)), p], 0.0)     # < 0 for errors
    near = err & (margin > -0.5)

    # ---- gap features
    cats_all, pidx, gidx, pids = [], [], [], []
    for pi, r in enumerate(rows):
        w = [norm(x) for x in r["words"]]
        m = r["marks"]
        last = -1
        for i in range(len(m)):
            cats_all.append(categories(w, i, m, last))
            if m[i] in "PQD":
                last = i
            pidx.append(pi); gidx.append(i); pids.append(r["id"])
    sel = np.where(keep)[0]
    cats = [cats_all[j] for j in sel]
    pidx, gidx, pids = np.array(pidx)[keep], np.array(gidx)[keep], np.array(pids)[keep]
    cat_names = sorted({c for cs in cats for c in cs})
    cat_mask = {c: np.array([c in cs for cs in cats]) for c in cat_names}

    L = [f"# Deep error analysis\n",
         f"dev: {len(rows)} passages, {len(leaked)} share text with train and are excluded below (clean dev: "
         f"{len(rows) - len(leaked)} passages, {int(keep.sum())} scored gaps). Members: {', '.join(names)}.\n"]
    summary = {"leaked_dev_passages": len(leaked)}

    # 1. honest scores
    L.append("## 1. Scores: all of dev vs clean dev (in-sample biases; cross-fitted macro in the last column)\n")
    L.append("| system | macro (all dev) | macro (clean dev) | P | C | Q | D | macro clean, cross-fitted |")
    L.append("|---|---|---|---|---|---|---|---|")
    summary["scores"] = {}
    for nm, lp in systems.items():
        yk_full = y_full != IGNORE
        m_all = fast_macro(y_full[yk_full], preds[nm][yk_full])
        f = f1s(t, P[nm])
        raw = combine(lps, W) if nm == "ENSEMBLE" else lps[names.index(nm)]
        m_cf = crossfit(raw, y_clean, lengths)[0]
        L.append(f"| {nm} | {m_all:.4f} | {fast_macro(t, P[nm]):.4f} | " + " | ".join(f"{f[L2I[c]]:.4f}" for c in SCORED)
                 + f" | {m_cf:.4f} |")
        summary["scores"][nm] = {"all_dev": m_all, "clean_dev": fast_macro(t, P[nm]), "clean_crossfit": m_cf,
                                 **{c: float(f[L2I[c]]) for c in SCORED}}
    lo, hi = bootstrap_f1(t, p, pidx, len(rows))
    L.append(f"\nEnsemble 95% interval on clean dev (passage bootstrap): macro [{lo[-1]:.3f}, {hi[-1]:.3f}]; "
             + ", ".join(f"{c} [{lo[j]:.3f}, {hi[j]:.3f}]" for j, c in enumerate(SCORED))
             + ". The public leaderboard was 0.800 for this ensemble.")

    # 2. taxonomy
    L.append("\n## 2. Error taxonomy (ensemble, clean dev)\n")
    L.append("Categories overlap. 'Cost' = macro F1 gained if every ensemble error in the category were fixed. "
             "'Near boundary' = errors whose correct class is within 0.5 nats of the predicted one (a threshold or "
             "ensemble change can flip them); the rest are confident errors (model conviction or label noise).\n")
    L.append("| category | gaps | errors | error rate | P n / R / P | C n / R / P | Q n / R / P | D n / R / P | cost | "
             "near boundary | fewest errors (member) |")
    L.append("|---" * 11 + "|")
    rows_cat = []
    for c in cat_names:
        s = cat_mask[c]
        e = s & err
        _, cells = per_class_table(t[s], p[s])
        member_err = {nm: int((s & (P[nm] != t)).sum()) for nm in names}
        best_m = min(member_err, key=member_err.get)
        cost = gain_if_fixed(t, p, e)
        rows_cat.append((cost, c, s, e, cells, best_m, member_err))
    rows_cat.sort(key=lambda r: -r[0])
    summary["categories"] = {}
    for cost, c, s, e, cells, best_m, member_err in rows_cat:
        L.append(f"| {c} | {int(s.sum())} | {int(e.sum())} | {e.sum() / max(1, s.sum()):.1%} | " + " | ".join(cells)
                 + f" | {cost:+.4f} | {(near & s).sum() / max(1, e.sum()):.0%} | {best_m} ({member_err[best_m]} vs ens {int(e.sum())}) |")
        summary["categories"][c] = {"gaps": int(s.sum()), "errors": int(e.sum()), "cost": cost,
                                    "near_boundary": int((near & s).sum()), "member_errors": member_err}
    other = ~np.any(np.stack([cat_mask[c] for c in cat_names]), 0)
    L.append(f"\nGaps in no category: {int(other.sum())} ({int((other & err).sum())} errors, cost "
             f"{gain_if_fixed(t, p, other & err):+.4f}).")

    # 2b. error type x category for commas (the bottleneck)
    L.append("\n### Comma errors by category: false alarms (N->C, P->C) vs misses (C->N, C->P)\n")
    L.append("| category | N->C | P->C | C->N | C->P | C cost |")
    L.append("|---|---|---|---|---|---|")
    kN, kP, kC = L2I["N"], L2I["P"], L2I["C"]
    for cost, c, s, e, *_ in rows_cat:
        cc = s & err & ((t == kC) | (p == kC))
        if cc.sum() < 20:
            continue
        L.append(f"| {c} | {int((s & (t == kN) & (p == kC)).sum())} | {int((s & (t == kP) & (p == kC)).sum())} | "
                 f"{int((s & (t == kC) & (p == kN)).sum())} | {int((s & (t == kC) & (p == kP)).sum())} | "
                 f"{gain_if_fixed(t, p, cc):+.4f} |")

    # 3. what works
    L.append("\n## 3. What the models do well\n")
    good = []
    for c in cat_names:
        s = cat_mask[c]
        f = f1s(t[s], p[s])
        for cl in SCORED:
            k = L2I[cl]
            if (t[s] == k).sum() >= 15 and f[k] >= 0.9:
                good.append((f[k], cl, c, int((t[s] == k).sum())))
    good.sort(reverse=True)
    for f, cl, c, n in good[:15]:
        L.append(f"- {cl} in '{c}': F1 {f:.3f} (n={n})")
    if not good:
        L.append("- no category/class pair reaches F1 0.9 with n >= 15")
    fa = f1s(t, p)
    L.append(f"\nOverall: N is near-perfect (recall {((p == kN) & (t == kN)).sum() / max(1, (t == kN).sum()):.3f}); "
             f"Q {fa[L2I['Q']]:.3f} and D {fa[L2I['D']]:.3f} are strong; P {fa[kP]:.3f}; C {fa[kC]:.3f} is the bottleneck.")

    # 4. member strengths per class
    L.append("\n## 4. Member strengths per class (clean dev, each with its own biases)\n")
    L.append("| member | " + " | ".join(f"{c} F1" for c in SCORED) + " | macro |")
    L.append("|---" * (len(SCORED) + 2) + "|")
    best_per_class = {}
    for nm in names + ["ENSEMBLE"]:
        f = f1s(t, P[nm])
        L.append(f"| {nm} | " + " | ".join(f"{f[L2I[c]]:.4f}" for c in SCORED) + f" | {fast_macro(t, P[nm]):.4f} |")
    for c in SCORED:
        best_per_class[c] = max(names, key=lambda nm: f1s(t, P[nm])[L2I[c]])
    L.append("\nBest member per class: " + ", ".join(f"{c}: {m}" for c, m in best_per_class.items())
             + ". Different winners per class = room for class-wise ensemble weights (`calibrate.py --tune_weights classwise`).")
    summary["best_member_per_class"] = best_per_class

    # 5. agreement
    L.append("\n## 5. Member agreement\n")
    stack = np.stack([P[nm] for nm in names])
    n_agree = (stack == stack[0]).all(0)
    any_right = (stack == t).any(0)
    L.append("| members | gaps | ensemble accuracy | ensemble errors | of those, some member was right |")
    L.append("|---|---|---|---|---|")
    for lab, msk in (("all agree", n_agree), ("disagree", ~n_agree)):
        L.append(f"| {lab} | {int(msk.sum())} | {(p[msk] == t[msk]).mean():.4f} | {int((msk & err).sum())} | "
                 f"{int((msk & err & any_right).sum())} |")
    L.append(f"\nOracle (pick the right member whenever one is right): macro "
             f"{fast_macro(t, np.where(err & any_right, t, p)):.4f} vs ensemble {fast_macro(t, p):.4f}: the ceiling for any "
             "re-weighting of these members. When all members agree and are wrong, only new models or new information help.")
    summary["oracle_macro"] = fast_macro(t, np.where(err & any_right, t, p))
    summary["agree_wrong"] = int((n_agree & err).sum())

    # 6. margins
    L.append("\n## 6. How far are the errors from the decision boundary? (ensemble log-prob of truth minus prediction)\n")
    bins = [(-0.25, 0), (-0.5, -0.25), (-1, -0.5), (-2, -1), (-99, -2)]
    L.append("| truth class | errors | " + " | ".join(f"{lo_}..{hi_}" for lo_, hi_ in bins) + " |")
    L.append("|---" * (len(bins) + 2) + "|")
    for c in LABELS:
        k = L2I[c]
        e = err & (t == k)
        L.append(f"| {c} | {int(e.sum())} | " + " | ".join(str(int((e & (margin > lo_) & (margin <= hi_)).sum())) for lo_, hi_ in bins) + " |")
    L.append("\nErrors in the first two columns are cheap to flip (better thresholds, ensembling, small model changes); "
             "errors below -2 are confident: either a systematic model blind spot or label noise.")

    # 7. tokenization
    if not a.no_tokenizers:
        try:
            from transformers import AutoTokenizer
            L.append("\n## 7. Tokenization: error rate by subword count of the word before the gap (per member)\n")
            L.append("| member | 1 subword | 2 | 3 | 4+ | [UNK] in word |")
            L.append("|---|---|---|---|---|---|")
            words_before = [rows[pi]["words"][gi] for pi, gi in zip(pidx, gidx)]
            for nm in names:
                tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(os.path.abspath(cal["logits"][names.index(nm)])), "best"))
                uniq = sorted(set(words_before))
                enc = tok([model_view(x) for x in uniq], add_special_tokens=False)["input_ids"]
                nsub = {wd: len(e_) for wd, e_ in zip(uniq, enc)}
                unk = {wd: tok.unk_token_id in e_ for wd, e_ in zip(uniq, enc)}
                ns = np.array([nsub[x] for x in words_before])
                uk = np.array([unk[x] for x in words_before])
                e_m = P[nm] != t
                cells = []
                for lo_, hi_ in ((1, 1), (2, 2), (3, 3), (4, 99)):
                    s = (ns >= lo_) & (ns <= hi_)
                    cells.append(f"{e_m[s].mean():.2%} (n={int(s.sum())})")
                cells.append(f"{e_m[uk].mean():.2%} (n={int(uk.sum())})" if uk.any() else "-")
                L.append(f"| {nm} | " + " | ".join(cells) + " |")
        except Exception as ex:          # keep the report even if a tokenizer is missing
            L.append(f"\n## 7. Tokenization: skipped ({type(ex).__name__}: {ex})")

    # 8. label-noise floor from exact duplicates in train
    L.append("\n## 8. Label-noise floor: exact duplicate passages in train\n")
    groups = defaultdict(list)
    for r in tr:
        groups[" ".join(r["words"])].append(r["marks"])
    pairs = Counter()
    for ms in groups.values():
        for i_ in range(len(ms)):
            for j_ in range(len(ms)):
                if i_ != j_:
                    for x, y_ in zip(ms[i_], ms[j_]):
                        if x != "X" and y_ != "X":
                            pairs[(x, y_)] += 1
    n_dup = sum(len(v) > 1 for v in groups.values())
    if n_dup:
        cons = []
        for c in SCORED:
            tp = pairs[(c, c)]
            d = 2 * tp + sum(v for (x, y_), v in pairs.items() if (x == c) != (y_ == c))
            cons.append(f"{c} {2 * tp / d:.3f}" if d else f"{c} n/a")
        L.append(f"{n_dup} texts appear more than once in train. Agreement between copies (pairwise F1): " + ", ".join(cons)
                 + ". Below 1.0 = the annotation itself is inconsistent for identical text: no model can beat that.")
    else:
        L.append("No exact duplicate passages in train.")

    # 9. recommendations
    L.append("\n## 9. Ranked opportunities (computed)\n")
    opp = []
    for cost, c, s, e, cells, best_m, member_err in rows_cat:
        fixable = gain_if_fixed(t, p, e & near)
        opp.append((fixable, c, cost, int(e.sum()), int((e & near).sum())))
    opp.sort(reverse=True)
    for fx, c, cost, ne, nn in opp[:8]:
        L.append(f"- **{c}**: {ne} errors, total cost {cost:+.4f}; {nn} near the boundary worth {fx:+.4f}")
    L.append(f"- **Re-weighting ceiling**: oracle over members is {summary['oracle_macro']:.4f} vs ensemble "
             f"{fast_macro(t, p):.4f}; {summary['agree_wrong']} errors are shared by all members (need new models or data).")
    summary["opportunities"] = [{"category": c, "near_boundary_gain": fx, "cost": cost} for fx, c, cost, *_ in opp[:8]]

    # csv of every error with categories and member predictions
    with open(os.path.join(a.out_dir, "category_errors.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "gap", "true", "pred", "margin", "categories"] + [f"pred_{nm}" for nm in names] + ["context"])
        for j in np.where(err)[0]:
            r = rows[pidx[j]]
            i = gidx[j]
            ctx = " ".join(x + (" ⟦?⟧" if k_ == i else (f"[{r['marks'][k_]}]" if k_ < len(r["marks"]) and r["marks"][k_] != "N" else ""))
                           for k_, x in enumerate(r["words"]) if i - 8 <= k_ <= i + 9)
            wr.writerow([pids[j], i, LABELS[t[j]], LABELS[p[j]], f"{margin[j]:.2f}", "; ".join(cats[j])]
                        + [LABELS[P[nm][j]] for nm in names] + [ctx])

    report = "\n".join(L)
    with open(os.path.join(a.out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False, default=float)
    print(report)
    print("\nwrote", a.out_dir)


if __name__ == "__main__":
    main()
