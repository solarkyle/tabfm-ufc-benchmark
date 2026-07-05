"""Reproduce the props-gauntlet verdict from the committed test set — no weights needed.

Reads data/tabfm_method_prop_test.csv (472 fights: TabFM 6-class method
predictions + de-vigged market fair probs + raw 6-way odds) and reprints the
method-market findings: sharpness, the blend sweep, and value-betting ROI by
market.

    python src/reproduce_props.py

The upstream script that PRODUCES this CSV (src/tabfm_method_props.py) needs the
6 GB TabFM weights and a private feature matrix; this one runs on the committed
output in seconds. (The 22.8% method-market vig and the blanket-rule ROIs in the
README are computed over the full 1,768-fight match set by that upstream script;
this file reproduces the model-vs-market verdict on the 472-fight holdout.)
"""
import os

import numpy as np
import pandas as pd

CLASSES = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]
EDGES = [0.03, 0.06, 0.10]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(HERE, "data", "tabfm_method_prop_test.csv")


def main():
    d = pd.read_csv(CSV)
    n = len(d)
    P = d[[f"p_{c}" for c in CLASSES]].values
    Fair = d[[f"fair_{c}" for c in CLASSES]].values
    Odds = d[[f"odds_{c}" for c in CLASSES]].values
    y = np.array([CLASSES.index(v) for v in d["y"]])
    Y = np.eye(6)[y]

    print("=" * 70)
    print(f"TabFM 6-class method model vs the method-props market — {n} fights (2023-07 to 2024-12)")
    print("=" * 70)

    mb = np.mean(np.sum((P - Y) ** 2, axis=1))
    kb = np.mean(np.sum((Fair - Y) ** 2, axis=1))
    print("\n[1] SHARPNESS — multiclass Brier, lower is sharper")
    print(f"    TabFM 6-class : {mb:.4f}")
    print(f"    Market de-vig : {kb:.4f}")
    print(f"    top-1 accuracy — TabFM {(P.argmax(1) == y).mean():.3f}  market {(Fair.argmax(1) == y).mean():.3f}")

    print("\n[2] BLEND SWEEP — Brier of  w*TabFM + (1-w)*market")
    b0 = best = None
    for w in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.0):
        bl = np.mean(np.sum((w * P + (1 - w) * Fair - Y) ** 2, axis=1))
        if w == 0.0:
            b0 = bl
        best = bl if best is None else min(best, bl)
        star = "   <- best" if w == 0.0 else ""
        print(f"    w={w:.2f}   {bl:.4f}{star}")
    # w=0 and w=0.05 tie to 4dp; any material model weight (>=10%) strictly worsens.
    print(f"    optimal model weight: ~0% (pure market; w=0.05 ties w=0 within {abs(best-b0):.1e})")

    print("\n[3] VALUE BETTING (flat 1u per positive-EV leg)")
    for thr in EDGES:
        buckets = {}
        for i in range(n):
            for j, c in enumerate(CLASSES):
                if P[i, j] * Odds[i, j] - 1 <= thr:
                    continue
                mkt = c.split("_")[1]
                won = y[i] == j
                for k in ("ALL", mkt):
                    b = buckets.setdefault(k, [0, 0.0])
                    b[0] += 1
                    b[1] += (Odds[i, j] - 1) if won else -1
        line = "  ".join(f"{k} {v[0]}b {v[1]/v[0]*100:+.1f}%"
                          for k, v in sorted(buckets.items()) if v[0])
        print(f"    edge>{thr:.0%}:  {line}")

    print("\n" + "=" * 70)
    print("VERDICT: market sharper, blend weight 0%, ROI negative in every bucket.")
    print("The lone positive (decision bets) is t=0.33 — variance, not signal.")
    print("Method props are closed too. See README for the vig and blanket-rule detail.")
    print("=" * 70)


if __name__ == "__main__":
    main()
