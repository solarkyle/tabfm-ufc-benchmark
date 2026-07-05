"""Props gauntlet — TabFM 6-class method model vs real method-prop odds.

The moneyline door is closed (see README Result 2). This tests the one market
left: method-of-victory props, which books price more loosely than moneylines.
TabFM is trained as a 6-class model (winner x {KO, submission, decision}) — well
under its 10-class limit — and scored on fights carrying a full 6-way method
market.

Requires (not committed — bring your own):
  TABFM_WEIGHTS   classification/model.safetensors (~6 GB)
  UFC_CSV         feature matrix with feature cols + `method`, `winner`,
                  `event_date`, `fighter_a`, `fighter_b`, `weight_class`
  ODDS_CSV        odds table with a 6-way method market: fighter_1/2,
                  f1_ko_odds/f1_sub_odds/f1_dec_odds (+ f2_*), event_date

Findings on the author's data (472-fight temporal holdout, 2023-07 to 2024-12):
  * method-market vig = 22.8% (6-way overround 1.228) vs ~5% on the moneyline
  * market Brier 0.7373 vs TabFM 0.7857; blend weight ~0; value-bet ROI -19..-50%
  * every historical "edge" (women's decision, sub specialists, HW KO) went
    negative once tested against the real 6-way price.
Run src/reproduce_props.py to reprint the model-vs-market verdict without weights.
"""
import os
import re
import time
import unicodedata
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

WEIGHTS = os.environ.get("TABFM_WEIGHTS", "tabfm/classification/model.safetensors")
UFC_CSV = os.environ.get("UFC_CSV", "ufc_training_data.csv")
ODDS_CSV = os.environ.get("ODDS_CSV", "UFC_betting_odds.csv")
OUT_CSV = os.environ.get("PROP_OUT", "data/tabfm_method_prop_test.csv")
TEST_START = os.environ.get("TEST_START", "2023-07-01")
N_ESTIMATORS = int(os.environ.get("TABFM_N_ESTIMATORS", "32"))
SEED = 42
EDGES = [0.03, 0.06, 0.10]
CLASSES = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]

try:
    from models.train_stacking_ensemble import get_feature_columns
except Exception:
    def get_feature_columns(df):
        drop = {"winner", "_y", "y", "cls", "grp", "event_date", "d", "a_n", "b_n",
                "fighter_a", "fighter_b", "event_name", "winner_name", "method",
                "weight_class"}
        return [c for c in df.columns
                if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def method_group(s):
    s = str(s)
    if "KO" in s:
        return "KO"
    if "Submission" in s:
        return "SUB"
    if "Decision" in s:
        return "DEC"
    return None


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    m = pd.read_csv(UFC_CSV)
    m["d"] = pd.to_datetime(m.event_date, format="mixed")
    m["grp"] = m.method.map(method_group)
    m = m[m.winner.isin([0.0, 1.0]) & m.grp.notna()].copy()
    m["cls"] = np.where(m.winner == 1.0, "A_", "B_") + m.grp
    m["y"] = m.cls.map({c: i for i, c in enumerate(CLASSES)})
    feats = get_feature_columns(m)
    m = m[m[feats].notna().sum(axis=1) > len(feats) * 0.3]
    m = m.sort_values("d", kind="stable").reset_index(drop=True)
    m["a_n"], m["b_n"] = m.fighter_a.map(norm), m.fighter_b.map(norm)
    print(f"labeled fights: {len(m)} | features: {len(feats)}")

    o = pd.read_csv(ODDS_CSV, low_memory=False)
    o["ed"] = pd.to_datetime(o.event_date, errors="coerce")
    PC = ["f1_ko_odds", "f1_sub_odds", "f1_dec_odds", "f2_ko_odds", "f2_sub_odds", "f2_dec_odds"]
    p = o.dropna(subset=PC).copy()
    p = p[(p[PC] > 1.0).all(axis=1)]
    p["f1n"], p["f2n"] = p.fighter_1.map(norm), p.fighter_2.map(norm)

    mkey = {}
    for r in m.itertuples():
        mkey[(r.a_n, r.b_n, r.d.date())] = (r.Index, False)
        mkey[(r.b_n, r.a_n, r.d.date())] = (r.Index, True)
    rows = []
    for r in p.itertuples():
        k = (r.f1n, r.f2n, r.ed.date())
        if k not in mkey:
            continue
        idx, flip = mkey[k]
        v = [r.f1_ko_odds, r.f1_sub_odds, r.f1_dec_odds, r.f2_ko_odds, r.f2_sub_odds, r.f2_dec_odds]
        if flip:
            v = v[3:] + v[:3]
        rows.append({"midx": idx, **{c: v[i] for i, c in enumerate(CLASSES)}})
    props = pd.DataFrame(rows).drop_duplicates("midx").set_index("midx")
    inv = 1.0 / props[CLASSES].values
    overround = inv.sum(axis=1)
    fair = inv / overround[:, None]
    for i, c in enumerate(CLASSES):
        props[f"fair_{c}"] = fair[:, i]
    print(f"matched prop fights: {len(props)} | median 6-way overround "
          f"{np.median(overround):.3f} (vig {np.median(overround)-1:+.1%})")

    ts = pd.Timestamp(TEST_START)
    ctx = m[m.d < ts]
    test = m[(m.d >= ts) & m.index.isin(props.index)]
    Xc = ctx[feats].fillna(0).values.astype(np.float32)
    Xt = test[feats].fillna(0).values.astype(np.float32)
    yt = test.y.values.astype(int)
    print(f"context {len(ctx)} (<{TEST_START}) | test {len(test)} "
          f"{test.d.min().date()}..{test.d.max().date()}")

    from tabfm import TabFMClassifier
    from tabfm.src.pytorch.model import TabFM
    from tabfm.src.pytorch.tabfm_v1_0_0 import ClassificationConfig
    model = TabFM(**ClassificationConfig().to_dict())
    miss, unexp = model.load_state_dict(load_file(WEIGHTS), strict=False)
    assert not miss and not unexp
    clf = TabFMClassifier(model=model.to(device).eval(), n_estimators=N_ESTIMATORS, random_state=SEED)
    clf.fit(Xc, ctx.y.values.astype(int))
    t0 = time.time()
    P = clf.predict_proba(Xt)
    print(f"TabFM 6-class predict: {time.time()-t0:.0f}s on {device}")

    F_ = props.loc[test.index, [f"fair_{c}" for c in CLASSES]].values
    O = props.loc[test.index, CLASSES].values
    Y = np.eye(6)[yt]
    print(f"\nSHARPNESS  TabFM {np.mean(np.sum((P-Y)**2,1)):.4f}  market {np.mean(np.sum((F_-Y)**2,1)):.4f}")
    print(f"accuracy   TabFM {(P.argmax(1)==yt).mean():.3f}  market {(F_.argmax(1)==yt).mean():.3f}")
    print("BLEND", {round(w,2): round(float(np.mean(np.sum((w*P+(1-w)*F_-Y)**2,1))), 4)
                    for w in (0, .05, .1, .3, .5, 1)})

    out = pd.DataFrame({"date": test.d.dt.strftime("%Y-%m-%d").values,
                        "fighters": (test.fighter_a + " vs " + test.fighter_b).values,
                        "y": [CLASSES[i] for i in yt]})
    for j, c in enumerate(CLASSES):
        out[f"p_{c}"], out[f"fair_{c}"], out[f"odds_{c}"] = P[:, j], F_[:, j], O[:, j]
    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"saved {len(out)} rows -> {OUT_CSV}  (feed to src/reproduce_props.py)")


if __name__ == "__main__":
    main()
