"""ROI backtest — join TabFM predictions to real multi-book odds, test for edge.

Takes the per-fight test predictions from tabfm_benchmark.py and joins them to a
historical odds table (many books x many snapshots) by normalized fighter names +
event date. Builds a consensus closing line (latest snapshot per book, median
across books) and a Pinnacle line, then reports market-vs-model sharpness, value-
betting ROI at several edge thresholds, and a closing-line-value proxy.

Requires (not committed — bring your own):
  PREDS_CSV   per-fight predictions from tabfm_benchmark.py
  ODDS_CSV    odds table with columns: fighter_1, fighter_2, odds_1, odds_2,
              event_date, adding_date (snapshot time), source (book name)

To reproduce the published numbers WITHOUT the raw odds table, run
src/reproduce_results.py instead — it reads the committed, already-joined
data/tabfm_roi_matched.csv.
"""
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

PREDS_CSV = os.environ.get("PREDS_CSV", "data/tabfm_test_predictions.csv")
ODDS_CSV = os.environ.get("ODDS_CSV", "UFC_betting_odds.csv")
OUT_CSV = os.environ.get("MATCHED_CSV", "data/tabfm_roi_matched.csv")
DATE_TOL_DAYS = 3
EDGE_THRESHOLDS = [0.02, 0.05, 0.08]
KELLY_FRACTION = 0.25
MAX_BET_FRAC = 0.03


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def devig(o1, o2):
    p1, p2 = 1.0 / o1, 1.0 / o2
    return p1 / (p1 + p2)


def main():
    preds = pd.read_csv(PREDS_CSV)
    preds["date"] = pd.to_datetime(preds["date"])
    ab = preds["fighters"].str.split(" vs ", expand=True)
    preds["a_norm"], preds["b_norm"] = ab[0].map(norm_name), ab[1].map(norm_name)

    odds = pd.read_csv(ODDS_CSV, low_memory=False)
    odds["event_date"] = pd.to_datetime(odds["event_date"], errors="coerce")
    odds["adding_date"] = pd.to_datetime(odds["adding_date"], errors="coerce", utc=True)
    lo = preds["date"].min() - pd.Timedelta(days=DATE_TOL_DAYS)
    hi = preds["date"].max() + pd.Timedelta(days=DATE_TOL_DAYS)
    odds = odds[(odds["event_date"] >= lo) & (odds["event_date"] <= hi)]
    odds = odds.dropna(subset=["odds_1", "odds_2", "event_date"])
    odds = odds[(odds["odds_1"] > 1.0) & (odds["odds_2"] > 1.0)].copy()
    odds["f1_norm"] = odds["fighter_1"].map(norm_name)
    odds["f2_norm"] = odds["fighter_2"].map(norm_name)

    rows = []
    for p in preds.itertuples():
        cand = odds[abs(odds["event_date"] - p.date).dt.days <= DATE_TOL_DAYS]
        fwd = cand[(cand["f1_norm"] == p.a_norm) & (cand["f2_norm"] == p.b_norm)]
        rev = cand[(cand["f1_norm"] == p.b_norm) & (cand["f2_norm"] == p.a_norm)]
        m = pd.concat([fwd.assign(_flip=False), rev.assign(_flip=True)])
        if m.empty:
            continue
        m["oa"] = np.where(m["_flip"], m["odds_2"], m["odds_1"])   # fighter-A price
        m["ob"] = np.where(m["_flip"], m["odds_1"], m["odds_2"])
        close = m.sort_values("adding_date").groupby("source").tail(1)
        open_ = m.sort_values("adding_date").groupby("source").head(1)
        pin = close[close["source"] == "Pinnacle"]
        rows.append({
            "date": p.date, "fighters": p.fighters, "y_true": p.y_true,
            "p_model": p.tabfm_prob_raw,
            "oa_close": close["oa"].median(), "ob_close": close["ob"].median(),
            "oa_open": open_["oa"].median(), "ob_open": open_["ob"].median(),
            "oa_pinn": pin["oa"].median() if len(pin) else np.nan,
            "ob_pinn": pin["ob"].median() if len(pin) else np.nan,
            "n_books": close["source"].nunique(),
        })

    df = pd.DataFrame(rows)
    print(f"matched {len(df)}/{len(preds)} fights ({df['n_books'].median():.0f} books median)")
    if df.empty:
        sys.exit("no matches — check name normalization / date tolerance")

    df["p_mkt"] = [devig(a, b) for a, b in zip(df["oa_close"], df["ob_close"])]
    b = lambda p, y: float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))
    print(f"Brier — TabFM {b(df.p_model, df.y_true):.4f}  market {b(df.p_mkt, df.y_true):.4f}")

    for thr in EDGE_THRESHOLDS:
        profit = staked = 0.0
        wins = bets = 0
        for r in df.itertuples():
            for p, o in ((r.p_model, r.oa_close), (1 - r.p_model, r.ob_close)):
                if p * o - 1 <= thr:
                    continue
                won = (r.y_true == 1) if p == r.p_model else (r.y_true == 0)
                bets, wins, staked = bets + 1, wins + won, staked + 1
                profit += (o - 1) if won else -1
        roi = profit / staked * 100 if staked else 0
        print(f"edge>{thr:.0%}: {bets:3d} bets | win% {wins/bets*100:4.1f} | ROI {roi:+6.1f}%")

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"saved -> {OUT_CSV}  (feed to src/reproduce_results.py)")


if __name__ == "__main__":
    sys.exit(main())
