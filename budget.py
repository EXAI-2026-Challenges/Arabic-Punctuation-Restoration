"""Check that an ensemble fits the 600M parameter cap before spending GPU time on it.

Counts each member exactly (encoder + our 5-class head) from its config, without downloading weights.
Exits with status 1 if the total is over the cap.

usage: python budget.py MODEL_ID_OR_DIR [MODEL_ID_OR_DIR ...]
"""
import sys

from common import PARAM_CAP, count_params


def main():
    models = sys.argv[1:]
    if not models:
        sys.exit(__doc__)
    total = 0
    for m in models:
        n = count_params(m)
        total += n
        print(f"{n / 1e6:8.1f}M  {m}")
    ok = total <= PARAM_CAP
    print(f"{total / 1e6:8.1f}M  total (cap {PARAM_CAP / 1e6:.0f}M, {(PARAM_CAP - total) / 1e6:+.1f}M left) -> "
          + ("OK" if ok else "OVER THE CAP"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
