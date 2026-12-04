"""Fine-tune a pretrained encoder for gap labelling (token classification on each word's last subword).

- passage-level dev split (common.is_dev), the exact competition metric, best checkpoint by bias-tuned dev macro F1
- long passages -> overlapping windows; at inference each word is read from the window where it is most central
- class-weighted CE (or focal) so the rare Q / D classes get gradient; final decision thresholds are tuned later
- fp16 on T4, token-budget batches, layer-wise LR decay, wall-clock budget, resumable checkpoints (Colab can disconnect)

usage: python train.py --data_dir DATA --out_dir OUT [--model aubmindlab/bert-large-arabertv02]
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from calibrate import tune
from common import (IGNORE, LABELS, SCORED, build_window, find_files, leaked_ids, load_train, make_windows, mask_leaked,
                    score, split, usable_len, word_subwords)


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="aubmindlab/bert-large-arabertv02")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=128, help="subword overlap between windows")
    ap.add_argument("--edge", type=int, default=32, help="train: ignore labels this close to a cut window edge")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=16, help="max passages (windows) per forward pass")
    ap.add_argument("--max_tokens", type=int, default=4096,
                    help="max padded tokens per forward pass (0 = off); fills batches of short passages up to bs")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--llrd", type=float, default=0.9, help="layer-wise LR decay (1 = off)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--cw_power", type=float, default=0.3, help="class weight = (freq_N/freq_c)^power, 0 = unweighted")
    ap.add_argument("--cw_max", type=float, default=5.0)
    ap.add_argument("--label_smoothing", type=float, default=0.0, help="CE label smoothing (noisy comma labels)")
    ap.add_argument("--select_on_full_dev", action="store_true",
                    help="pick the checkpoint on all of dev (default: dev minus passages that share text with train)")
    ap.add_argument("--cache_dir", default="", help="cache tokenized windows here (e.g. /content/feat_cache)")
    ap.add_argument("--evals_per_epoch", type=int, default=2)
    ap.add_argument("--budget_min", type=float, default=240, help="stop training after this many minutes")
    ap.add_argument("--train_frac", type=float, default=1.0, help="<1 for learning-curve runs")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--no_resume_ckpt", action="store_true", help="do not write the (large) resumable checkpoint")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain even if out_dir already holds a finished run")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many passages")
    return ap.parse_args()


# ----------------------------------------------------------------------------- features

def featurize(rows, tok, max_len, overlap, edge, train):
    """Each row -> windows. Returns list of examples {ids, pos, wid, pid, labels}."""
    max_content = max_len - 2
    ex = []
    for pi, r in enumerate(rows):
        subs = word_subwords(tok, r["words"])
        n = len(subs)
        for s, e in make_windows([len(x) for x in subs], max_content, overlap):
            ids, pos = build_window(tok, subs, s, e)
            lab = np.full(len(ids), IGNORE, dtype=np.int64)
            if "labels" in r:
                for j, w in enumerate(range(s, e)):
                    if train and ((s > 0 and pos[j] < edge) or (e < n and len(ids) - 1 - pos[j] <= edge)):
                        continue                     # too little context on a cut side
                    lab[pos[j]] = r["labels"][w]
            ex.append({"ids": ids, "pos": pos, "s": s, "e": e, "n": n, "pi": pi, "labels": lab})
    return ex


def cached_featurize(cache_dir, model_id, rows, tok, max_len, overlap, edge, train):
    """featurize() with an on-disk cache keyed by model, windowing settings and the exact passage ids, so re-runs,
    resumes and predict.py skip tokenization (minutes for the 83k test passages)."""
    if not cache_dir:
        return featurize(rows, tok, max_len, overlap, edge, train)
    ids = hashlib.md5("\n".join(r["id"] for r in rows).encode()).hexdigest()
    key = hashlib.md5(f"{model_id}|{max_len}|{overlap}|{edge}|{train}|{ids}".encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"feat_{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            print(f"[cache] tokenized windows loaded from {path}")
            return pickle.load(f)
    ex = featurize(rows, tok, max_len, overlap, edge, train)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(ex, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)
    return ex


def pack(order, ex, bs, max_tokens):
    """Cut a length-sorted index list into batches of at most bs examples and at most max_tokens padded tokens."""
    out, cur, longest = [], [], 0
    for k in order:
        n = len(ex[k]["ids"])
        if cur and (len(cur) == bs or (max_tokens and max(longest, n) * (len(cur) + 1) > max_tokens)):
            out.append(cur); cur, longest = [], 0
        cur.append(k); longest = max(longest, n)
    if cur:
        out.append(cur)
    return out


def batches(ex, bs, shuffle, rng, max_tokens=0):
    """Length-grouped batches (less padding), optionally capped by a padded-token budget so short passages share one
    big forward pass instead of several small accumulated ones. Deterministic given rng state."""
    idx = list(range(len(ex)))
    if shuffle:
        rng.shuffle(idx)
        chunks = [sorted(idx[i : i + bs * 50], key=lambda k: len(ex[k]["ids"])) for i in range(0, len(idx), bs * 50)]
        out = [b for c in chunks for b in pack(c, ex, bs, max_tokens)]
        rng.shuffle(out)
        return out
    idx.sort(key=lambda k: len(ex[k]["ids"]))
    return pack(idx, ex, bs, max_tokens)


def collate(ex, b, pad_id, device):
    L = max(len(ex[k]["ids"]) for k in b)
    ids = torch.full((len(b), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    lab = torch.full((len(b), L), IGNORE, dtype=torch.long)
    for i, k in enumerate(b):
        n = len(ex[k]["ids"])
        ids[i, :n] = torch.tensor(ex[k]["ids"])
        att[i, :n] = 1
        lab[i, :n] = torch.from_numpy(ex[k]["labels"])
    return ids.to(device), att.to(device), lab.to(device)


# ----------------------------------------------------------------------------- inference (shared with predict.py)

@torch.no_grad()
def infer(model, ex, rows, pad_id, device, bs=128, fp16=True, max_tokens=16384):
    """Per passage: (n-1, 5) log-probs. Each word is taken from the window where it is most central."""
    model.eval()
    out = [np.zeros((max(len(r["words"]) - 1, 0), len(LABELS)), dtype=np.float32) for r in rows]
    best = [np.full(len(r["words"]), -1.0) for r in rows]
    for b in batches(ex, bs, False, None, max_tokens):
        ids, att, _ = collate(ex, b, pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=att).logits
        lp = F.log_softmax(logits.float(), -1).cpu().numpy()
        for i, k in enumerate(b):
            e = ex[k]
            L = len(e["ids"])
            for j, w in enumerate(range(e["s"], e["e"])):
                if w >= e["n"] - 1:
                    continue                          # last word: no gap
                p = e["pos"][j]
                left = math.inf if e["s"] == 0 else p
                right = math.inf if e["e"] == e["n"] else L - 1 - p
                c = min(left, right)
                if c > best[e["pi"]][w]:
                    best[e["pi"]][w] = c
                    out[e["pi"]][w] = lp[i, p]
    return out


def flat_true(rows):
    return np.concatenate([r["labels"][:-1] for r in rows]) if rows else np.zeros(0, dtype=np.int64)


def save_logits(path, rows, lps):
    np.savez_compressed(path, ids=np.array([r["id"] for r in rows]), lengths=np.array([len(x) for x in lps]),
                        logp=np.concatenate(lps), y=flat_true(rows) if "labels" in rows[0] else np.zeros(0))


# ----------------------------------------------------------------------------- training

def param_groups(model, a):
    """One group per (lr, weight decay): ~50 groups instead of one per tensor, so the fused optimizer step stays cheap."""
    nl = model.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = re.search(r"\.layers?\.(\d+)\.", n)          # BERT/ELECTRA/DeBERTa "layer.N", ModernBERT "layers.N"
        if "classifier" in n or n.startswith("head."):    # ModernBERT puts a dense "head" before the classifier
            lr = a.head_lr
        elif m:
            lr = a.lr * a.llrd ** (nl - 1 - int(m.group(1)))
        else:                                            # embeddings
            lr = a.lr * a.llrd ** nl
        wd = 0.0 if (n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n) else a.wd
        groups.setdefault((lr, wd), {"params": [], "lr": lr, "weight_decay": wd})["params"].append(p)
    return list(groups.values())


def loss_fn(logits, labels, weight, a):
    logits = logits.float().view(-1, logits.size(-1))
    labels = labels.view(-1)
    keep = labels != IGNORE
    logits, labels = logits[keep], labels[keep]
    if labels.numel() == 0:
        return logits.sum() * 0
    if a.loss == "ce":
        return F.cross_entropy(logits, labels, weight=weight, label_smoothing=a.label_smoothing)
    lp = F.log_softmax(logits, -1)
    lpt = lp.gather(1, labels[:, None]).squeeze(1)
    w = weight[labels]
    return (-(1 - lpt.exp()) ** a.gamma * lpt * w).sum() / w.sum()


def finished(out_dir):
    """A run is finished if it wrote done.json, or (runs from before that marker) if it has its best checkpoint and
    dev logits and the resumable checkpoint was already removed, which the notebook only does after training."""
    if os.path.exists(os.path.join(out_dir, "done.json")):
        return True
    return (os.path.exists(os.path.join(out_dir, "best", "config.json"))
            and os.path.exists(os.path.join(out_dir, "dev_logits.npz"))
            and not os.path.exists(os.path.join(out_dir, "last.pt")))


def main():
    a = args()
    if finished(a.out_dir) and not a.force:
        print(f"{a.out_dir} is already trained (best/ + dev_logits.npz); skipping. Use --force to retrain.")
        return
    os.makedirs(a.out_dir, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = device.type == "cuda"
    t0 = time.time()

    files = find_files(a.data_dir)
    rows = load_train(files["train"])
    if a.limit:
        rows = rows[: a.limit]
    tr, dv = split(rows)
    if a.train_frac < 1:
        tr = random.Random(0).sample(tr, int(len(tr) * a.train_frac))
    print(f"train passages {len(tr)}  dev passages {len(dv)}")

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    max_len = usable_len(AutoConfig.from_pretrained(a.model), a.max_len)
    if max_len != a.max_len:
        print(f"max_len {a.max_len} -> {max_len} (model position limit)")
        a.max_len = max_len
    tr_ex = cached_featurize(a.cache_dir, a.model, tr, tok, a.max_len, a.overlap, a.edge, train=True)
    dv_ex = cached_featurize(a.cache_dir, a.model, dv, tok, a.max_len, a.overlap, a.edge, train=False)
    leaked = set() if a.select_on_full_dev else leaked_ids(tr, dv)
    y_sel = mask_leaked(flat_true(dv), [r["id"] for r in dv], [len(r["words"]) - 1 for r in dv], leaked)
    print(f"checkpoint selection on {len(dv) - len(leaked)} dev passages"
          + (f" ({len(leaked)} sharing text with train excluded)" if leaked else ""))
    n_sub = sum(len(e["ids"]) for e in tr_ex)
    print(f"train windows {len(tr_ex)} ({n_sub/1e6:.2f}M subwords)  dev windows {len(dv_ex)}  [{time.time()-t0:.0f}s]")

    y = flat_true(tr)
    freq = np.array([(y == k).sum() for k in range(len(LABELS))], dtype=np.float64) + 1
    w = np.minimum((freq[0] / freq) ** a.cw_power, a.cw_max) if a.cw_power > 0 else np.ones(len(LABELS))
    weight = torch.tensor(w, dtype=torch.float32, device=device)
    print("class counts", dict(zip(LABELS, freq.astype(int) - 1)), " weights", dict(zip(LABELS, np.round(w, 2))))

    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={c: i for i, c in enumerate(LABELS)},
        ignore_mismatched_sizes=True)       # a checkpoint that already has a head with another label count gets a fresh one
    model.float()   # recent transformers keep the checkpoint dtype (mDeBERTa is stored fp16); AMP needs fp32 master weights
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.0f}M (limit 600M)")

    n_batches = len(batches(tr_ex, a.bs, True, random.Random(0), a.max_tokens))
    steps_per_epoch = math.ceil(n_batches / a.accum)
    print(f"{n_batches} batches per epoch ({len(tr_ex) / n_batches:.1f} windows each on average)")
    total = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW(param_groups(model, a), lr=a.lr, fused=device.type == "cuda")
    plan = {"total": total, "warm": max(1, int(a.warmup * total))}   # mutable: shrunk to fit the time budget
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / plan["warm"], max(0.0, (plan["total"] - s) / max(1, plan["total"] - plan["warm"]))))
    scaler = torch.amp.GradScaler(enabled=fp16)
    eval_every = max(1, steps_per_epoch // a.evals_per_epoch)

    ck = os.path.join(a.out_dir, "last.pt")
    step, epoch, skip, best = 0, 0, 0, -1.0
    hist = []
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        scaler.load_state_dict(st["scaler"])
        step, epoch, skip, best, hist = st["step"], st["epoch"], st["batch_in_epoch"], st["best"], st["hist"]
        plan.update(st["plan"]); total = plan["total"]
        print(f"resumed at step {step} (epoch {epoch}, batch {skip}), best {best:.4f}")
    with open(os.path.join(a.out_dir, "config.json"), "w") as f:
        json.dump(vars(a) | {"class_weights": w.tolist(), "steps_total": total}, f, indent=1)

    def evaluate():
        """Argmax score for the log, plus the score after per-class bias tuning, which is how every submission
        decodes. Checkpoints are selected on the tuned score: argmax under-predicts Q / D, so the best argmax
        checkpoint is not necessarily the best one after calibration."""
        lps = infer(model, dv_ex, dv, tok.pad_token_id, device, fp16=fp16)
        lp = np.concatenate(lps)
        m, per = score(y_sel, lp.argmax(-1))
        _, m_tuned = tune(lp, y_sel, rounds=2)
        return m, per, m_tuned, lps

    def save_resume(end_of_epoch, batch_in_epoch):
        if a.no_resume_ckpt:
            return
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "epoch": epoch + end_of_epoch,
                    "batch_in_epoch": 0 if end_of_epoch else batch_in_epoch,
                    "best": best, "hist": hist, "plan": plan}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    model.train()
    stop, t_train, run_loss, nb, step0 = False, time.time(), 0.0, 0, step
    while step < total and not stop:
        bl = batches(tr_ex, a.bs, True, random.Random(a.seed * 1000 + epoch), a.max_tokens)
        for bi, b in enumerate(bl):
            if bi < skip:
                continue
            ids, att, lab = collate(tr_ex, b, tok.pad_token_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = loss_fn(logits, lab, weight, a) / a.accum
            scaler.scale(loss).backward()
            run_loss += loss.detach() * a.accum; nb += 1        # stays on the GPU: no sync per batch
            if (bi + 1) % a.accum and bi + 1 != len(bl):
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            step += 1
            el = (time.time() - t0) / 60
            if step == step0 + 30:
                # fit the schedule into the budget (x1.15 for evals), so LR decays fully instead of being cut off
                sec = (time.time() - t_train) / 30 * 1.15
                fit = step + int((a.budget_min * 60 - (time.time() - t0)) / sec)
                if fit < total:
                    print(f"[budget] {total} steps won't fit in {a.budget_min} min at {sec:.2f}s/step; "
                          f"shrinking schedule to {fit} steps ({fit/steps_per_epoch:.2f} epochs)")
                    total = plan["total"] = fit
                    plan["warm"] = min(plan["warm"], max(1, int(a.warmup * total)))
                    eval_every = max(1, min(eval_every, (total - step) // 4))
            if step % 50 == 0 or step == 10:
                eta = (total - step) * (time.time() - t_train) / (step - step0) / 60
                print(f"step {step}/{total} ep {epoch} loss {float(run_loss)/nb:.4f}  {el:.1f} min elapsed, "
                      f"ETA {eta:.0f} min (training only)", flush=True)
                run_loss, nb = 0.0, 0
            last_of_epoch = bi + 1 == len(bl)
            if step % eval_every == 0 or last_of_epoch or step >= total or el > a.budget_min:
                m, per, m_tuned, lps = evaluate()
                hist.append({"step": step, "epoch": epoch, "dev_macro": m, "dev_macro_tuned": m_tuned,
                             **{f"dev_{c}": v for c, v in per.items()}, "minutes": el})
                tag = ""
                if m_tuned > best:
                    best, tag = m_tuned, "  <- best"
                    sd = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
                    model.save_pretrained(os.path.join(a.out_dir, "best"), state_dict=sd)   # fp16 on disk: half the Drive space
                    tok.save_pretrained(os.path.join(a.out_dir, "best"))
                    save_logits(os.path.join(a.out_dir, "dev_logits.npz"), dv, lps)
                print(f"[eval] step {step} dev macro F1 argmax {m:.4f} tuned {m_tuned:.4f} | "
                      + " ".join(f"{c} {per[c]:.4f}" for c in SCORED) + tag, flush=True)
                with open(os.path.join(a.out_dir, "history.json"), "w") as f:
                    json.dump(hist, f, indent=1)
                save_resume(last_of_epoch, bi + 1)
                model.train()
                if el > a.budget_min:
                    print(f"time budget of {a.budget_min} min reached; stopping"); stop = True
            if step >= total or stop:
                break
        if not stop:
            epoch += 1; skip = 0
    with open(os.path.join(a.out_dir, "done.json"), "w") as f:
        json.dump({"best_dev_macro_tuned": best, "steps": step, "minutes": (time.time() - t0) / 60}, f)
    print(f"done. best dev macro F1 (bias-tuned in-sample, optimistic; calibrate.py gives the honest one) {best:.4f}  "
          f"total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
