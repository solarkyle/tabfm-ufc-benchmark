"""
TabFM volume-prop model: sig strikes / takedowns / fight duration.
====================================================================
The lesson from TABFM_PLAN.md stands: no moneyline/method edge vs the market.
Volume props were NEVER tested (no odds data existed). This builds the
projection engine BoutPicks displays and the weekly PrizePicks-grading
flywheel measures prospectively.

Design (fixes the old sig_strikes_model.py failure, MAE 58 on totals):
  * predict per-minute RATE and DURATION separately, compose totals.
  * rows = one per fighter per fight; features are STRICTLY prior-fight
    aggregates (recency-weighted) + opponent's mirrored aggregates.
  * temporal split: test = fights on/after TEST_FROM.
  * baselines: prior-mean rate/TD/duration (what a naive bettor uses).

Outputs:
  experiments/tabfm_props_results.txt        metrics summary
  experiments/tabfm_props_test_preds.csv     per-row test predictions
  experiments/tabfm_props_okc_card.json      July 18 card projections
"""
import json
import os
import re
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

# Point these at your local copies (see README setup notes). The scrape CSVs
# come from the public scrape_ufc_stats pipeline (not redistributed here); the
# TabFM regression weights from the model's Hugging Face repo.
PROJECT = os.environ.get("UFC_PROJECT", ".")
SCRAPE = os.environ.get("UFC_SCRAPE", os.path.join(PROJECT, "scrape_ufc_stats"))
OUT_TXT = os.path.join(PROJECT, "tabfm_props_results.txt")
OUT_CSV = os.path.join(PROJECT, "tabfm_props_test_preds.csv")
OUT_JSON = os.path.join(PROJECT, "tabfm_props_card.json")
REG_WEIGHTS = os.environ.get("TABFM_REG_WEIGHTS", "model.safetensors")

TEST_FROM = "2025-07-01"
N_EST = int(os.environ.get("TABFM_N_ESTIMATORS", "8"))
MAX_TRAIN = int(os.environ.get("TABFM_MAX_TRAIN", "9000"))
HALF_LIFE = 2.0          # EWMA half-life in fights
SEED = 42

LOG_LINES = []
def log(msg=""):
    print(msg, flush=True)
    LOG_LINES.append(str(msg))

# ---------------------------------------------------------------------------
# 1. Load + aggregate round rows into fighter-fight rows
# ---------------------------------------------------------------------------
def of_pair(v):
    if pd.isna(v):
        return (np.nan, np.nan)
    m = re.match(r"\s*(\d+)\s+of\s+(\d+)", str(v))
    return (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)

def mmss(v):
    m = re.match(r"\s*(\d+):(\d+)", str(v))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0

log("Loading scrape CSVs ...")
fs = pd.read_csv(os.path.join(SCRAPE, "ufc_fight_stats.csv"))
res = pd.read_csv(os.path.join(SCRAPE, "ufc_fight_results.csv"))
evd = pd.read_csv(os.path.join(SCRAPE, "ufc_event_details.csv"))
tott = pd.read_csv(os.path.join(SCRAPE, "ufc_fighter_tott.csv"))

for c in ("EVENT", "BOUT", "FIGHTER"):
    if c in fs.columns:
        fs[c] = fs[c].astype(str).str.strip()
for c in ("EVENT", "BOUT"):
    res[c] = res[c].astype(str).str.strip()
evd["EVENT"] = evd["EVENT"].astype(str).str.strip()
tott["FIGHTER"] = tott["FIGHTER"].astype(str).str.strip()

fs[["sig_l", "sig_a"]] = fs["SIG.STR."].apply(of_pair).tolist()
fs[["td_l", "td_a"]] = fs["TD"].apply(of_pair).tolist()
fs["ctrl_s"] = fs["CTRL"].apply(mmss)
fs["kd"] = pd.to_numeric(fs["KD"], errors="coerce").fillna(0)
fs["sub_att"] = pd.to_numeric(fs["SUB.ATT"], errors="coerce").fillna(0)

agg = fs.groupby(["EVENT", "BOUT", "FIGHTER"], as_index=False).agg(
    sig_l=("sig_l", "sum"), sig_a=("sig_a", "sum"),
    td_l=("td_l", "sum"), td_a=("td_a", "sum"),
    ctrl_s=("ctrl_s", "sum"), kd=("kd", "sum"), sub_att=("sub_att", "sum"),
)

# fight-level info
res["dur_s"] = (pd.to_numeric(res["ROUND"], errors="coerce").fillna(1) - 1) * 300 + res["TIME"].apply(mmss)
res["sched_rounds"] = res["TIME FORMAT"].astype(str).str.extract(r"^(\d)").astype(float).fillna(3)
res["method_c"] = res["METHOD"].astype(str).str.strip().map(
    lambda m: "ko" if m.upper().startswith("KO") else ("sub" if m.upper().startswith("SUB") else "dec"))
evd["date"] = pd.to_datetime(evd["DATE"], errors="coerce")
res = res.merge(evd[["EVENT", "date"]], on="EVENT", how="left")

fights = res[["EVENT", "BOUT", "date", "WEIGHTCLASS", "dur_s", "sched_rounds", "method_c"]].copy()
rows = agg.merge(fights, on=["EVENT", "BOUT"], how="inner")
rows = rows.dropna(subset=["date", "sig_l"])
rows = rows[rows["dur_s"] > 0]
rows["min"] = rows["dur_s"] / 60.0

# opponent join (two fighters per bout)
opp = rows[["EVENT", "BOUT", "FIGHTER", "sig_l", "sig_a", "td_l", "td_a", "ctrl_s", "kd", "sub_att"]].copy()
opp.columns = ["EVENT", "BOUT", "opp_name", "opp_sig_l", "opp_sig_a", "opp_td_l", "opp_td_a", "opp_ctrl_s", "opp_kd", "opp_sub_att"]
rows = rows.merge(opp, on=["EVENT", "BOUT"])
rows = rows[rows["FIGHTER"] != rows["opp_name"]]
log(f"fighter-fight rows: {len(rows)} across {rows['BOUT'].nunique()} bouts, "
    f"{rows['date'].min().date()} -> {rows['date'].max().date()}")

# ---------------------------------------------------------------------------
# 2. Prior-fight (leak-free) features per fighter, EWMA-weighted
# ---------------------------------------------------------------------------
rows = rows.sort_values(["date", "EVENT", "BOUT"]).reset_index(drop=True)
rows["sig_rate"] = rows["sig_l"] / rows["min"]                  # target 1
rows["abs_rate"] = rows["opp_sig_l"] / rows["min"]              # absorbed
rows["td15"] = rows["td_l"] / rows["min"] * 15
rows["tda15"] = rows["td_a"] / rows["min"] * 15
rows["ctrl_frac"] = rows["ctrl_s"] / rows["dur_s"]
rows["sub15"] = rows["sub_att"] / rows["min"] * 15
rows["opp_td_def"] = 1 - (rows["opp_td_l"] / rows["opp_td_a"].replace(0, np.nan))

STAT_COLS = ["sig_rate", "abs_rate", "td15", "tda15", "ctrl_frac", "sub15", "kd", "min"]
decay = np.log(2) / HALF_LIFE

hist = {}  # fighter -> list of (date, {stat dict}, win)
feat_records = []
res_by_bout = {}
for _, r in rows.iterrows():
    f = r["FIGHTER"]
    h = hist.get(f, [])
    rec = {"n_prior": len(h)}
    if h:
        w = np.exp(-decay * np.arange(len(h) - 1, -1, -1))  # newest highest
        w = w / w.sum()
        for c in STAT_COLS:
            vals = np.array([x[1][c] for x in h], dtype=float)
            mask = ~np.isnan(vals)
            rec[f"ew_{c}"] = float(np.average(vals[mask], weights=w[mask])) if mask.any() else np.nan
        rec["days_since"] = (r["date"] - h[-1][0]).days
        rec["win5"] = float(np.mean([x[2] for x in h[-5:]]))
    else:
        for c in STAT_COLS:
            rec[f"ew_{c}"] = np.nan
        rec["days_since"] = np.nan
        rec["win5"] = np.nan
    feat_records.append(rec)
    # store this fight into history AFTER features (leak-free)
    won = 1.0 if r["sig_l"] >= r["opp_sig_l"] else 0.0  # proxy; real W/L not needed for rates
    hist.setdefault(f, []).append((r["date"], {c: r[c] for c in STAT_COLS}, won))

feat = pd.DataFrame(feat_records)
rows = pd.concat([rows.reset_index(drop=True), feat], axis=1)

# opponent's prior features (merge on opponent row of same bout)
own_cols = ["n_prior", "days_since", "win5"] + [f"ew_{c}" for c in STAT_COLS]
opp_feat = rows[["EVENT", "BOUT", "FIGHTER"] + own_cols].copy()
opp_feat.columns = ["EVENT", "BOUT", "opp_name"] + [f"o_{c}" for c in own_cols]
rows = rows.merge(opp_feat, on=["EVENT", "BOUT", "opp_name"], how="left")

# static physicals
def inches(v):
    m = re.match(r"\s*(\d+)'\s*(\d+)", str(v))
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan
tott["hgt"] = tott["HEIGHT"].apply(inches)
tott["rch"] = pd.to_numeric(tott["REACH"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
tott["dob"] = pd.to_datetime(tott["DOB"], errors="coerce")
tott["southpaw"] = (tott["STANCE"].astype(str).str.lower() == "southpaw").astype(float)
ph = tott.drop_duplicates("FIGHTER").set_index("FIGHTER")[["hgt", "rch", "dob", "southpaw"]]
for side, pre in (("FIGHTER", ""), ("opp_name", "o_")):
    j = rows[side].map(ph["hgt"]); rows[pre + "hgt"] = j
    rows[pre + "rch"] = rows[side].map(ph["rch"])
    rows[pre + "southpaw"] = rows[side].map(ph["southpaw"])
    dob = rows[side].map(ph["dob"])
    rows[pre + "age"] = (rows["date"] - dob).dt.days / 365.25

WCLASS_LB = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145,
             "Lightweight": 155, "Welterweight": 170, "Middleweight": 185,
             "Light Heavyweight": 205, "Heavyweight": 240}
def wc_lb(s):
    s = str(s)
    for k, v in WCLASS_LB.items():
        if k.lower() in s.lower() and not (k == "Heavyweight" and "light" in s.lower()):
            return v
    return 170
rows["wclass_lb"] = rows["WEIGHTCLASS"].apply(wc_lb)

FEATURES = (
    ["n_prior", "days_since", "win5"] + [f"ew_{c}" for c in STAT_COLS] +
    [f"o_{c}" for c in own_cols] +
    ["hgt", "rch", "southpaw", "age", "o_hgt", "o_rch", "o_southpaw", "o_age",
     "wclass_lb", "sched_rounds"]
)

# require some history on both sides for train/test rows
model_rows = rows[(rows["n_prior"] >= 2) & (rows["o_n_prior"] >= 2)].copy()
log(f"rows with >=2 prior fights both sides: {len(model_rows)}")

train = model_rows[model_rows["date"] < TEST_FROM]
test = model_rows[model_rows["date"] >= TEST_FROM]
log(f"train: {len(train)}  test: {len(test)} (from {TEST_FROM})")
if len(train) > MAX_TRAIN:
    train = train.tail(MAX_TRAIN)
    log(f"train capped to most recent {MAX_TRAIN}")

Xtr = train[FEATURES].astype(float).fillna(-1).values.astype(np.float32)
Xte = test[FEATURES].astype(float).fillna(-1).values.astype(np.float32)

# ---------------------------------------------------------------------------
# 3. TabFM regression on: sig_rate, td_l, dur_s(fight)
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
log(f"\ntorch {torch.__version__} on {device} | n_estimators={N_EST}")

from tabfm.src.pytorch.model import TabFM
from tabfm.src.pytorch.tabfm_v1_0_0 import RegressionConfig
from tabfm import TabFMRegressor

t0 = time.time()
reg_model = TabFM(**RegressionConfig().to_dict())
miss, unexp = reg_model.load_state_dict(load_file(REG_WEIGHTS), strict=False)
assert not miss and not unexp, f"weights mismatch: {miss} / {unexp}"
reg_model = reg_model.to(device).eval()
log(f"TabFM regression weights loaded in {time.time()-t0:.1f}s")

def fit_predict(target_tr, name):
    t = time.time()
    r = TabFMRegressor(model=reg_model, n_estimators=N_EST, random_state=SEED)
    r.fit(Xtr, target_tr.astype(np.float32))
    p = r.predict(Xte)
    log(f"  {name}: fit+predict {time.time()-t:.0f}s")
    return np.asarray(p, dtype=float)

log("\nFitting TabFM regressors ...")
p_rate = fit_predict(train["sig_rate"].values, "sig_rate")
p_td = fit_predict(train["td_l"].values, "takedowns")
p_dur = fit_predict(train["dur_s"].values, "duration_s")

# ---------------------------------------------------------------------------
# 4. Metrics vs baselines
# ---------------------------------------------------------------------------
def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.nanmean(np.abs(a - b)))

y_rate = test["sig_rate"].values
y_td = test["td_l"].values
y_dur = test["dur_s"].values
y_tot = test["sig_l"].values

bl_rate = test["ew_sig_rate"].values                      # prior EWMA rate
bl_td = test["ew_td15"].values * (test["min"].values / 15)  # oracle-duration naive
bl_dur = np.full(len(test), float(np.nanmedian(train["dur_s"])))

# composed totals (deployable: predicted rate x predicted duration)
p_tot = p_rate * (p_dur / 60.0)
bl_tot = bl_rate * (bl_dur / 60.0)
# rate quality isolated (oracle duration)
p_tot_oracle = p_rate * test["min"].values
bl_tot_oracle = bl_rate * test["min"].values

log("\n" + "=" * 66)
log("RESULTS (test = fights since %s, n=%d fighter-rows)" % (TEST_FROM, len(test)))
log("=" * 66)
log(f"{'metric':<34}{'TabFM':>10}{'naive':>10}")
log(f"{'sig strike RATE MAE (per min)':<34}{mae(p_rate, y_rate):>10.2f}{mae(bl_rate, y_rate):>10.2f}")
log(f"{'sig TOTAL MAE (oracle duration)':<34}{mae(p_tot_oracle, y_tot):>10.1f}{mae(bl_tot_oracle, y_tot):>10.1f}")
log(f"{'sig TOTAL MAE (composed, deploy)':<34}{mae(p_tot, y_tot):>10.1f}{mae(bl_tot, y_tot):>10.1f}")
log(f"{'  old sig_strikes_model baseline':<34}{'':>10}{'58.2':>10}")
log(f"{'takedowns MAE':<34}{mae(p_td, y_td):>10.2f}{mae(bl_td, y_td):>10.2f}")
log(f"{'duration MAE (seconds)':<34}{mae(p_dur, y_dur):>10.0f}{mae(bl_dur, y_dur):>10.0f}")

# duration over/under skill: P(over 2.5R) style — compare lean accuracy at line 7.5min(3R)/ 12.5m... use scheduled-aware line
line_s = np.where(test["sched_rounds"].values >= 5, 12.5 * 60, 7.5 * 60)
model_over = p_dur > line_s
naive_over = bl_dur > line_s
true_over = y_dur > line_s
log(f"{'O/U lean accuracy (2.5/3.5 line)':<34}{np.mean(model_over == true_over):>10.1%}{np.mean(naive_over == true_over):>10.1%}")

pd.DataFrame({
    "event": test["EVENT"].values, "bout": test["BOUT"].values, "fighter": test["FIGHTER"].values,
    "date": test["date"].dt.date.values,
    "y_sig_total": y_tot, "p_sig_total": p_tot.round(1),
    "y_td": y_td, "p_td": p_td.round(2),
    "y_dur_s": y_dur, "p_dur_s": p_dur.round(0),
}).to_csv(OUT_CSV, index=False)
log(f"\ntest predictions -> {OUT_CSV}")

# ---------------------------------------------------------------------------
# 5. July 18 card inference
# ---------------------------------------------------------------------------
CARD = [  # (red, blue, weightclass, sched_rounds)
    ("Dricus Du Plessis", "Kamaru Usman", "Middleweight", 5),
    ("Jared Cannonier", "Christian Leroy Duncan", "Middleweight", 3),
    ("Chase Hooper", "Mitch Ramirez", "Lightweight", 3),
    ("Tabatha Ricci", "Fatima Kline", "Women's Strawweight", 3),
    ("Tommy McMillen", "Alberto Montes", "Featherweight", 3),
    ("Austin Bashi", "Jose Delgado", "Featherweight", 3),
    ("Jean-Paul Lebosnoyani", "Seokhyeon Ko", "Welterweight", 3),
    ("Levi Rodrigues Jr.", "Felipe Franco", "Heavyweight", 3),
    ("Alden Coria", "Stewart Nicoll", "Flyweight", 3),
    ("RJ Harris", "Alvin Hines", "Heavyweight", 3),
    ("Anna Melisano", "Dione Barbosa", "Women's Flyweight", 3),
]
CARD_DATE = pd.Timestamp("2026-07-18")

def latest_feats(name):
    """EWMA features from a fighter's full history; None if <2 prior fights."""
    # match name loosely against history keys
    key = None
    nl = name.lower()
    for k in hist:
        kl = k.lower()
        if kl == nl or set(nl.split()) <= set(kl.split()) or set(kl.split()) <= set(nl.split()):
            key = k
            break
    if key is None or len(hist[key]) < 2:
        return None, key
    h = hist[key]
    w = np.exp(-decay * np.arange(len(h) - 1, -1, -1)); w = w / w.sum()
    rec = {"n_prior": len(h)}
    for c in STAT_COLS:
        vals = np.array([x[1][c] for x in h], dtype=float)
        mask = ~np.isnan(vals)
        rec[f"ew_{c}"] = float(np.average(vals[mask], weights=w[mask])) if mask.any() else np.nan
    rec["days_since"] = (CARD_DATE - h[-1][0]).days
    rec["win5"] = float(np.mean([x[2] for x in h[-5:]]))
    return rec, key

def phys(name):
    m = ph[ph.index.str.lower() == name.lower()]
    if m.empty:
        cand = [i for i in ph.index if set(name.lower().split()) <= set(i.lower().split())]
        m = ph.loc[cand[:1]] if cand else m
    if m.empty:
        return {"hgt": np.nan, "rch": np.nan, "southpaw": np.nan, "age": np.nan}
    r = m.iloc[0]
    age = (CARD_DATE - r["dob"]).days / 365.25 if pd.notna(r["dob"]) else np.nan
    return {"hgt": r["hgt"], "rch": r["rch"], "southpaw": r["southpaw"], "age": age}

card_rows, card_meta = [], []
for red, blue, wc, sr in CARD:
    for me, them in ((red, blue), (blue, red)):
        mf, mkey = latest_feats(me)
        tf, tkey = latest_feats(them)
        meta = {"fight": f"{red} vs {blue}", "fighter": me, "matched": mkey, "opp_matched": tkey,
                "n_prior": (mf or {}).get("n_prior", 0)}
        if mf is None:
            card_meta.append({**meta, "skipped": "insufficient history"})
            continue
        row = dict(mf)
        if tf:
            for k, v in tf.items():
                row[f"o_{k}"] = v
        p_me, p_th = phys(me), phys(them)
        row.update({"hgt": p_me["hgt"], "rch": p_me["rch"], "southpaw": p_me["southpaw"], "age": p_me["age"],
                    "o_hgt": p_th["hgt"], "o_rch": p_th["rch"], "o_southpaw": p_th["southpaw"], "o_age": p_th["age"],
                    "wclass_lb": wc_lb(wc), "sched_rounds": sr})
        card_rows.append((meta, row))

if card_rows:
    Xc = pd.DataFrame([r for _, r in card_rows]).reindex(columns=FEATURES).astype(float).fillna(-1).values.astype(np.float32)
    c_rate = fit_predict_card = None
    r1 = TabFMRegressor(model=reg_model, n_estimators=N_EST, random_state=SEED); r1.fit(Xtr, train["sig_rate"].values.astype(np.float32)); c_rate = np.asarray(r1.predict(Xc), float)
    r2 = TabFMRegressor(model=reg_model, n_estimators=N_EST, random_state=SEED); r2.fit(Xtr, train["td_l"].values.astype(np.float32)); c_td = np.asarray(r2.predict(Xc), float)
    r3 = TabFMRegressor(model=reg_model, n_estimators=N_EST, random_state=SEED); r3.fit(Xtr, train["dur_s"].values.astype(np.float32)); c_dur = np.asarray(r3.predict(Xc), float)

    out = []
    for (meta, _), rate, td, dur in zip(card_rows, c_rate, c_td, c_dur):
        mins = dur / 60.0
        out.append({**meta,
                    "sig_rate_pm": round(float(rate), 2),
                    "pred_duration_min": round(float(mins), 1),
                    "pred_sig_total": round(float(rate * mins), 1),
                    "pred_takedowns": round(float(td), 2)})
    with open(OUT_JSON, "w") as fh:
        json.dump({"card": "UFC Fight Night: Du Plessis vs Usman 2026-07-18",
                   "note": "duration predicted per-fighter-row; average the two rows of a fight for the fight-level estimate",
                   "skipped": [m for m in card_meta if "skipped" in m],
                   "projections": out}, fh, indent=2)
    log(f"card projections -> {OUT_JSON} ({len(out)} fighter rows, {len([m for m in card_meta if 'skipped' in m])} skipped)")

with open(OUT_TXT, "w") as fh:
    fh.write("\n".join(LOG_LINES))
log("\nDONE.")
