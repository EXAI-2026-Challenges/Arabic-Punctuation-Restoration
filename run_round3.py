"""Round 3 end to end on any machine with an NVIDIA GPU (same steps as ensemble_search.ipynb, no notebook needed).

Waits until the GPU is idle before every GPU job (each training run and the test prediction), so it can be started on
a shared machine and only takes the GPU when nobody else is using it. Steps:
1. train the 4 new architectures (AraELECTRA, AraModernBERT, mDeBERTa-v3, CANINE); finished runs are skipped,
   interrupted ones resume
2. every trained run alone on clean dev
3. screen every ensemble under 600M, fully calibrate the best ones (class-wise weights, cross-fitted), compare with the
   submitted ensemble3 (paired bootstrap) -> SUBMIT / DO NOT SUBMIT verdict
4. deep analysis of the winner and test predictions -> submissions/sub_round3.csv
Everything goes to RUNS/round3_summary.md.

usage: python run_round3.py --data_dir data --runs_dir runs [--idle_util 10 --idle_mem_mb 1500 --idle_checks 3]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

NEW = {
    "araelectra": ("aubmindlab/araelectra-base-discriminator", "--max_tokens 8192"),
    "aramodernbert": ("NAMAA-Space/AraModernBert-Base-V1.0", "--max_tokens 8192"),
    "mdeberta": ("microsoft/mdeberta-v3-base", "--max_tokens 4096 --lr 3e-5"),
    "canine": ("google/canine-s", "--max_tokens 4096 --llrd 1.0"),
}
RECIPE = "--epochs 3 --bs 16 --lr 5e-5 --cw_power 0.15 --budget_min 30 --seed 7"
REFS = [("arabert_large", "camelbert_msa", "camelbert_mix"), ("arabert_large", "msa_s7", "msa_cw015")]


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--cache_dir", default="feat_cache")
    ap.add_argument("--out", default="submissions/sub_round3.csv")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index to watch and use")
    ap.add_argument("--idle_util", type=float, default=10, help="idle = utilization below this %%")
    ap.add_argument("--idle_mem_mb", type=float, default=1500, help="idle = memory used below this (MB)")
    ap.add_argument("--idle_checks", type=int, default=3, help="consecutive idle readings required")
    ap.add_argument("--poll_sec", type=int, default=60)
    ap.add_argument("--no_wait", action="store_true", help="do not wait for an idle GPU")
    ap.add_argument("--dry_run", action="store_true", help="print the commands only")
    ap.add_argument("--only", nargs="*", default=None, help="train only these new members")
    return ap.parse_args()


A = args()
RUNS = A.runs_dir
SUMMARY = os.path.join(RUNS, "round3_summary.md")


def gpu_state():
    out = subprocess.run(["nvidia-smi", f"--id={A.gpu}", "--query-gpu=utilization.gpu,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    util, mem = (float(x) for x in out.strip().split(","))
    return util, mem


def wait_for_idle_gpu(what):
    """Block until the GPU has been idle for idle_checks consecutive readings, poll_sec apart."""
    if A.no_wait or A.dry_run:
        return
    ok, t0 = 0, time.time()
    while ok < A.idle_checks:
        util, mem = gpu_state()
        if util < A.idle_util and mem < A.idle_mem_mb:
            ok += 1
        else:
            if ok or (time.time() - t0) < A.poll_sec:
                print(f"[wait] GPU {A.gpu} busy ({util:.0f}% util, {mem:.0f} MB used); waiting before {what}", flush=True)
            ok = 0
        if ok < A.idle_checks:
            time.sleep(A.poll_sec)
    print(f"[wait] GPU {A.gpu} idle ({A.idle_checks} readings); starting {what} "
          f"(waited {(time.time() - t0) / 60:.0f} min)", flush=True)


def sh(cmd):
    print("$", cmd, flush=True)
    if A.dry_run:
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(A.gpu))
    if subprocess.run(cmd, shell=True, env=env).returncode:
        sys.exit(f"command failed: {cmd}")


def note(text):
    os.makedirs(RUNS, exist_ok=True)
    with open(SUMMARY, "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n\n")
    print(text, flush=True)


def finished(run):
    d = os.path.join(RUNS, run)
    return os.path.exists(f"{d}/done.json") or (os.path.exists(f"{d}/best/config.json")
                                                 and os.path.exists(f"{d}/dev_logits.npz") and not os.path.exists(f"{d}/last.pt"))


def trained_runs():
    return sorted(r for r in os.listdir(RUNS) if os.path.exists(f"{RUNS}/{r}/dev_logits.npz")
                  and os.path.exists(f"{RUNS}/{r}/best/config.json"))


def local_biases(path):
    """biases.json files written on Colab hold /content/drive/... paths; rewrite them to this runs dir."""
    if not os.path.exists(path):
        return None
    cal = json.load(open(path))
    fixed = [os.path.join(RUNS, os.path.basename(os.path.dirname(p)), "dev_logits.npz") for p in cal["logits"]]
    if fixed == cal["logits"]:
        return path
    if not all(os.path.exists(p) for p in fixed):
        return None
    cal["logits"] = fixed
    out = path.replace(".json", ".local.json")
    json.dump(cal, open(out, "w"), indent=1)
    return out


def calibrate(run_logits, out_dir, extra=""):
    sh(f"python calibrate.py --logits {run_logits} --exclude_leaked --data_dir {A.data_dir} --out_dir {out_dir} {extra} > /dev/null")
    return None if A.dry_run else json.load(open(f"{out_dir}/biases.json"))


def main():
    assert shutil.which("nvidia-smi") or A.no_wait or A.dry_run, "nvidia-smi not found: is there an NVIDIA GPU?"
    if os.path.exists(SUMMARY) and not A.dry_run:
        os.replace(SUMMARY, SUMMARY + ".prev")
    note("# Round 3 summary: ensembles from different model families")

    # 1. new members
    for run, (model, extra) in NEW.items():
        if A.only and run not in A.only:
            continue
        if finished(run):
            print(f"{run}: already trained, skipping", flush=True)
            continue
        wait_for_idle_gpu(f"training {run}")
        sh(f"python train.py --data_dir {A.data_dir} --out_dir {RUNS}/{run} --model {model} {RECIPE} {extra} "
           f"--cache_dir {A.cache_dir} --resume")
        if os.path.exists(f"{RUNS}/{run}/last.pt"):
            os.remove(f"{RUNS}/{run}/last.pt")
    if A.dry_run:
        return

    # 2. every member alone
    rows = []
    for run in trained_runs():
        b = calibrate(f"{RUNS}/{run}/dev_logits.npz", f"{RUNS}/{run}/cal_clean")
        rows.append((b["dev_macro_crossfit"], f"| {run} | {b['dev_macro_crossfit']:.4f} | "
                     + " | ".join(f"{b['per_class_crossfit'][c]:.4f}" for c in "PCQD") + f" | {b['dev_pred_rate']['C']:.2%} |"))
    note("## Every member alone (clean dev, cross-fitted)\n\n| run | macro | P | C | Q | D | predicted C rate |\n"
         "|---|---|---|---|---|---|---|\n" + "\n".join(r for _, r in sorted(rows, reverse=True)))

    # 3. search + full calibration vs the submitted ensemble3
    sh(f"python select_ensemble.py --data_dir {A.data_dir} --runs_dir {RUNS} --out_dir {RUNS}/ensemble_search --top 4 > /dev/null")
    note(open(f"{RUNS}/ensemble_search/screen.md", encoding="utf-8").read())
    search = json.load(open(f"{RUNS}/ensemble_search/candidates.json"))
    params = search["params"]
    sets = [tuple(c["members"]) for c in search["candidates"]]
    sets += [r for r in REFS if r not in sets and all(x in params for x in r)]
    ref = local_biases(f"{RUNS}/ensemble3/biases.json")
    cmp_arg = f"--compare {ref}" if ref else ""
    if not ref:
        print("runs/ensemble3 not found: no comparison with the submitted ensemble (verdict unavailable)", flush=True)
    results = []
    for members in sets:
        out = f"{RUNS}/ens_{'+'.join(members)}"
        b = calibrate(" ".join(f"{RUNS}/{r}/dev_logits.npz" for r in members), out, f"--tune_weights classwise {cmp_arg}")
        results.append((b["dev_macro_crossfit"], members, out, b))
        print(f"{b['dev_macro_crossfit']:.4f}  {' + '.join(members)}", flush=True)
    results.sort(key=lambda r: -r[0])
    fmt_cmp = lambda b: (f"{b['compare']['diff']:+.4f} [{b['compare']['ci95'][0]:+.4f}, {b['compare']['ci95'][1]:+.4f}]"
                         if b.get("compare") else "n/a")
    note("## Full calibration (class-wise weights, cross-fitted, clean dev)\n\n"
         "| members | params | macro | P | C | Q | D | vs submitted ensemble3: diff [95% interval] |\n|---|---|---|---|---|---|---|---|\n"
         + "\n".join(f"| {' + '.join(m)} | {sum(params[x] for x in m):.1f}M | {s:.4f} | "
                     + " | ".join(f"{b['per_class_crossfit'][c]:.4f}" for c in "PCQD") + f" | {fmt_cmp(b)} |"
                     for s, m, _, b in results))
    best_score, best, best_dir, b = results[0]
    assert sum(params[x] for x in best) <= 600
    if b.get("compare"):
        lo, hi = b["compare"]["ci95"]
        verdict = ("SUBMIT: clearly better than the submitted ensemble3" if lo > 0 else
                   "DO NOT SUBMIT YET: not distinguishable from the submitted ensemble3" if hi > 0 else
                   "DO NOT SUBMIT: worse than the submitted ensemble3")
        verdict += f" (diff {b['compare']['diff']:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}])"
    else:
        verdict = "NO VERDICT: the submitted ensemble3 run was not available for comparison"
    note(f"**Chosen ensemble:** {' + '.join(best)} ({sum(params[x] for x in best):.1f}M, {best_score:.4f} cross-fitted on "
         f"clean dev)\n\n**{verdict}**")

    # 4. analysis + test predictions
    sh(f"python deep_analysis.py --data_dir {A.data_dir} --ensemble {best_dir}/biases.json "
       f"--out_dir {RUNS}/deep_analysis_round3 > /dev/null")
    note("# Deep analysis of the chosen ensemble\n\n" + open(f"{RUNS}/deep_analysis_round3/report.md", encoding="utf-8").read())
    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
    wait_for_idle_gpu("test prediction")
    sh(f"python predict.py --data_dir {A.data_dir} --models {' '.join(f'{RUNS}/{r}/best' for r in best)} "
       f"--biases {best_dir}/biases.json --out {A.out} --cache_dir {A.cache_dir}")
    note(f"Submission written to `{A.out}`. {verdict}")


if __name__ == "__main__":
    main()
