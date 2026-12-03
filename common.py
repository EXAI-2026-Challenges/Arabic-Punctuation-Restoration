"""Shared pieces: data loading, the exact competition metric, windowing, validation.

Label convention: one label per whitespace word = the gap AFTER that word.
The last word of a passage has no gap (label IGNORE). X gaps are IGNORE too.
"""
import csv
import hashlib
import os
import re

import numpy as np

LABELS = ["N", "P", "C", "Q", "D"]          # model classes, index = class id
SCORED = ["P", "C", "Q", "D"]               # classes in the macro F1
L2I = {c: i for i, c in enumerate(LABELS)}
IGNORE = -100                               # X gaps and the final word


# ----------------------------------------------------------------------------- data

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_files(data_dir):
    """Locate train / test / template CSVs by their columns (Kaggle file names are not fixed)."""
    found = {}
    for root, _, files in os.walk(data_dir):
        for name in files:
            if not name.lower().endswith(".csv"):
                continue
            path = os.path.join(root, name)
            with open(path, newline="", encoding="utf-8") as f:
                cols = set(next(csv.reader(f), []))
            if {"id", "text", "marks"} <= cols:
                found.setdefault("train", path)
            elif {"id", "text"} <= cols:
                found.setdefault("test", path)
            elif {"id", "marks"} <= cols:
                found.setdefault("template", path)
    missing = {"train", "test", "template"} - set(found)
    if missing:
        raise FileNotFoundError(f"could not find {sorted(missing)} CSV(s) under {data_dir}; found {found}")
    return found


def words_of(text):
    return text.split()


def load_train(path):
    """Return list of dicts {id, words, labels(np.int64, len n, last = IGNORE), marks}. Bad rows are reported and dropped."""
    rows, bad = [], []
    for r in read_csv(path):
        w = words_of(r["text"])
        m = r["marks"].strip()
        if len(w) < 1 or len(m) != len(w) - 1 or any(c not in "NPCQDX" for c in m):
            bad.append(r["id"])
            continue
        lab = np.full(len(w), IGNORE, dtype=np.int64)
        for i, c in enumerate(m):
            if c != "X":
                lab[i] = L2I[c]
        rows.append({"id": r["id"], "words": w, "labels": lab, "marks": m})
    if bad:
        print(f"[load_train] dropped {len(bad)} malformed rows, e.g. {bad[:5]}")
    return rows


def load_test(path):
    return [{"id": r["id"], "words": words_of(r["text"])} for r in read_csv(path)]


def is_dev(pid, dev_mod=10):
    """Deterministic passage-level split: same dev set for every run and every model (needed for ensembling)."""
    return int(hashlib.md5(pid.encode()).hexdigest(), 16) % dev_mod == 0


def split(rows, dev_mod=10):
    tr = [r for r in rows if not is_dev(r["id"], dev_mod)]
    dv = [r for r in rows if is_dev(r["id"], dev_mod)]
    return tr, dv


# ----------------------------------------------------------------------------- metric

def counts(y_true, y_pred):
    """y_true/y_pred: flat int arrays of class ids; y_true IGNORE entries are skipped. Pooled over all gaps."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    keep = y_true != IGNORE
    t, p = y_true[keep], y_pred[keep]
    out = {}
    for c in SCORED:
        k = L2I[c]
        tp = int(((t == k) & (p == k)).sum())
        fp = int(((t != k) & (p == k)).sum())
        fn = int(((t == k) & (p != k)).sum())
        out[c] = (tp, fp, fn)
    return out


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 0.0 if d == 0 else 2 * tp / d          # no true and no predicted -> 0, as the host scores it


def score(y_true, y_pred):
    """Return (macro_f1, {class: f1}) exactly as the competition defines it."""
    per = {c: f1(*v) for c, v in counts(y_true, y_pred).items()}
    return sum(per.values()) / len(SCORED), per


def score_marks(true_marks, pred_marks):
    """Score lists of mark strings (true may contain X)."""
    t, p = [], []
    for a, b in zip(true_marks, pred_marks):
        assert len(a) == len(b), (len(a), len(b))
        t += [IGNORE if c == "X" else L2I[c] for c in a]
        p += [L2I[c] for c in b]
    return score(t, p)


# ----------------------------------------------------------------------------- tokenisation / windows

# Arabic diacritics (tashkeel, Quranic marks, superscript alef) and tatweel. AraBERT v02 / CAMeLBERT vocabularies
# were built on undiacritised text, so e.g. "أيضاً" or "أنّ" would otherwise become a single [UNK].
_DIAC = re.compile("[%s-%s%s-%s%s%s-%s%s]" % tuple(map(chr, (0x0610, 0x061A, 0x064B, 0x065F, 0x0670, 0x06D6, 0x06ED, 0x0640))))


def model_view(word):
    """What the model sees for a word. Only the model input changes; words, labels and the submission do not."""
    return _DIAC.sub("", word) or word


def word_subwords(tokenizer, words, max_word_sub=16):
    """Subword ids per whitespace word. Words that vanish map to [UNK]; very long words are capped
    (keeping the final subword, where the label sits)."""
    enc = tokenizer([model_view(w) for w in words], add_special_tokens=False)["input_ids"]
    out = []
    for ids in enc:
        if not ids:
            ids = [tokenizer.unk_token_id]
        if len(ids) > max_word_sub:
            ids = ids[: max_word_sub - 1] + ids[-1:]
        out.append(ids)
    return out


def make_windows(sub_lens, max_content, overlap):
    """Split a passage into word spans [s, e) whose subword total fits max_content, overlapping by ~overlap subwords."""
    n = len(sub_lens)
    wins, s = [], 0
    while True:
        tot, e = 0, s
        while e < n and tot + sub_lens[e] <= max_content:
            tot += sub_lens[e]
            e += 1
        e = max(e, s + 1)
        wins.append((s, e))
        if e >= n:
            return wins
        back, ns = 0, e
        while ns > s + 1 and back + sub_lens[ns - 1] <= overlap:
            back += sub_lens[ns - 1]
            ns -= 1
        s = ns


def build_window(tokenizer, subs, s, e):
    """Return input_ids and, per word in [s,e), the token position of its last subword."""
    ids = [tokenizer.cls_token_id]
    last_pos = []
    for w in range(s, e):
        ids.extend(subs[w])
        last_pos.append(len(ids) - 1)
    ids.append(tokenizer.sep_token_id)
    return ids, last_pos


# ----------------------------------------------------------------------------- submission

def to_marks(pred_ids):
    return "".join(LABELS[i] for i in pred_ids)


def validate_submission(sub_rows, test_rows, template_ids=None):
    """Raise if anything would make Kaggle reject or mis-score the file."""
    by_id = {r["id"]: r for r in test_rows}
    ids = [r["id"] for r in sub_rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    want = template_ids if template_ids is not None else list(by_id)
    assert set(ids) == set(want), f"id mismatch: missing {len(set(want) - set(ids))}, extra {len(set(ids) - set(want))}"
    n_q = n_d = 0
    for r in sub_rows:
        m = r["marks"]
        n = len(by_id[r["id"]]["words"])
        assert len(m) == n - 1, f"{r['id']}: {len(m)} codes for {n} tokens"
        assert set(m) <= set("NPCQD"), f"{r['id']}: bad chars {set(m) - set('NPCQD')}"
        n_q += m.count("Q")
        n_d += m.count("D")
    assert n_q > 0 and n_d > 0, f"safety net: Q={n_q} D={n_d} predictions; a class with zero predictions scores 0"
    return True
