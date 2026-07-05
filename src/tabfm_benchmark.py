"""TabFM benchmark for UFC fight prediction — model quality gate.

Loads Google's TabFM (tabular foundation model, in-context learning, zero training)
from local safetensors weights, fits it on a UFC feature matrix, and scores it on a
CHRONOLOGICAL held-out split against a faithfully-retrained 5-model stacking ensemble.
Betting evaluation must be temporal, so the split is never shuffled.

Requires (not committed — bring your own):
  * TabFM classification weights (~6 GB): https://huggingface.co/google/tabfm-1.0.0-pytorch
  * A UFC feature matrix CSV with numeric feature columns, a binary `winner`
    (1 = fighter_a won), plus `event_date`, `fighter_a`, `fighter_b`.

Configure via environment variables:
  TABFM_WEIGHTS   path to classification/model.safetensors
  UFC_CSV         path to the feature-matrix CSV
  OUT_CSV         where to write per-fight test predictions
  TABFM_N_ESTIMATORS   ensemble members per prediction (default 32)

Result on the author's data (554-fight temporal test, RTX 5060 Ti):
  TabFM raw (full context)  acc 0.6372  brier 0.2220   <- best model
  Stacking (same split)     acc 0.6191  brier 0.2267
Isotonic calibration HURT TabFM (its raw probabilities are already calibrated).
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

WEIGHTS = os.environ.get("TABFM_WEIGHTS", "tabfm/classification/model.safetensors")
CSV = os.environ.get("UFC_CSV", "ufc_training_data.csv")
OUT_CSV = os.environ.get("OUT_CSV", "data/tabfm_test_predictions.csv")
N_ESTIMATORS = int(os.environ.get("TABFM_N_ESTIMATORS", "32"))
TEST_FRAC = 0.20
VAL_FRAC_OF_TRAIN = 0.125          # last 12.5% of the 80% train  (~10% overall)
SEED = 42

# Optional apples-to-apples baseline. If you have your own stacking module,
# expose get_feature_columns(df) and a StackingEnsemble; otherwise we fall back
# to auto-detected numeric features and skip the retrained-stacking row.
try:
    from models.train_stacking_ensemble import StackingEnsemble, get_feature_columns
    HAVE_STACK = True
except Exception:
    HAVE_STACK = False

    def get_feature_columns(df):
        drop = {"winner", "_y", "event_date", "_date", "fighter_a", "fighter_b",
                "event_name", "winner_name"}
        return [c for c in df.columns
                if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


def metrics(y_true, p):
    p = np.asarray(p, dtype=float)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "accuracy": accuracy_score(y_true, (p >= 0.5).astype(int)),
        "brier": brier_score_loss(y_true, p),
        "log_loss": log_loss(y_true, pc),
        "auc": roc_auc_score(y_true, p),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | cuda_built {torch.version.cuda} | device {device}")

    df = pd.read_csv(CSV)
    feature_cols = get_feature_columns(df)
    print(f"Loaded {len(df)} rows, {len(feature_cols)} feature columns "
          f"({'private stacking module' if HAVE_STACK else 'auto-detected numeric'})")

    df = df.dropna(subset=["winner"])
    df = df[df["winner"] != 0.5]                       # drop draws / no-contests
    df["_y"] = df["winner"].astype(int)
    valid = df[feature_cols].notna().sum(axis=1) > len(feature_cols) * 0.3
    df = df[valid].copy()
    df["_date"] = pd.to_datetime(df["event_date"], errors="coerce", format="mixed")
    df = df.sort_values("_date", kind="stable").reset_index(drop=True)

    n = len(df)
    n_test = int(round(n * TEST_FRAC))
    n_train_full = n - n_test
    n_val = int(round(n_train_full * VAL_FRAC_OF_TRAIN))
    n_core = n_train_full - n_val
    core, val = df.iloc[:n_core], df.iloc[n_core:n_train_full]
    train_full, test = df.iloc[:n_train_full], df.iloc[n_train_full:]

    def XY(part):
        return (part[feature_cols].fillna(0).values.astype(np.float32),
                part["_y"].values.astype(int))

    Xcore, ycore = XY(core)
    Xval, yval = XY(val)
    Xtf, ytf = XY(train_full)
    Xtest, ytest = XY(test)

    print(f"\nChronological split (never shuffled):")
    print(f"  core  {n_core:5d}  {core['_date'].min().date()} -> {core['_date'].max().date()}")
    print(f"  val   {n_val:5d}  {val['_date'].min().date()} -> {val['_date'].max().date()}")
    print(f"  test  {n_test:5d}  {test['_date'].min().date()} -> {test['_date'].max().date()}")

    # ---- Load TabFM from local safetensors ------------------------------
    # NOTE: this pip build has no TabFM_HF.from_pretrained and load() expects a
    # .bin; the working incantation is to build the module and load safetensors.
    from tabfm import TabFMClassifier
    from tabfm.src.pytorch.model import TabFM
    from tabfm.src.pytorch.tabfm_v1_0_0 import ClassificationConfig

    t0 = time.time()
    model = TabFM(**ClassificationConfig().to_dict())
    miss, unexp = model.load_state_dict(load_file(WEIGHTS), strict=False)
    assert not miss and not unexp, f"state_dict mismatch: {len(miss)}/{len(unexp)}"
    model = model.to(device).eval()
    print(f"\nTabFM loaded (exact state_dict match) in {time.time()-t0:.1f}s")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    clf = TabFMClassifier(model=model, n_estimators=N_ESTIMATORS, random_state=SEED)
    clf.fit(Xcore, ycore)                              # in-context: instant
    t1 = time.time()
    raw_val = clf.predict_proba(Xval)[:, 1]
    raw_test = clf.predict_proba(Xtest)[:, 1]
    pred_s = time.time() - t1

    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_val, yval)
    cal_test = iso.predict(raw_test)

    clf_full = TabFMClassifier(model=model, n_estimators=N_ESTIMATORS, random_state=SEED)
    clf_full.fit(Xtf, ytf)
    raw_full = clf_full.predict_proba(Xtest)[:, 1]
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    # ---- Faithful stacking baseline on the SAME split -------------------
    m_stack = None
    if HAVE_STACK:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler
        se = StackingEnsemble(n_folds=5, random_state=SEED)
        names = list(se._create_base_models().keys())
        sc = StandardScaler().fit(Xtf)
        Xtf_s, Xte_s = sc.transform(Xtf), sc.transform(Xtest)
        oof = np.zeros((len(Xtf_s), len(names)))
        for tr, va in KFold(5, shuffle=True, random_state=SEED).split(Xtf_s):
            for j, nm in enumerate(names):
                mdl = se._create_base_models()[nm].fit(Xtf_s[tr], ytf[tr])
                oof[va, j] = mdl.predict_proba(Xtf_s[va])[:, 1]
        ts = np.column_stack([se._create_base_models()[nm].fit(Xtf_s, ytf)
                              .predict_proba(Xte_s)[:, 1] for nm in names])
        meta = LogisticRegression(max_iter=1000, random_state=SEED).fit(oof, ytf)
        m_stack = metrics(ytest, meta.predict_proba(ts)[:, 1])

    # ---- Report ---------------------------------------------------------
    print(f"\nRESULTS (held-out temporal test, n={n_test})")
    print(f"{'Model':<38}{'Acc':>8}{'Brier':>9}{'LogLoss':>9}{'AUC':>8}")
    print("-" * 72)

    def row(name, m):
        print(f"{name:<38}{m['accuracy']:>8.4f}{m['brier']:>9.4f}"
              f"{m['log_loss']:>9.4f}{m['auc']:>8.4f}")

    row("TabFM raw (full 80% context)", metrics(ytest, raw_full))
    row("TabFM raw (70% core context)", metrics(ytest, raw_test))
    row("TabFM calibrated (isotonic)", metrics(ytest, cal_test))
    if m_stack:
        row("Stacking (same temporal split)", m_stack)
    print(f"\npredict(val+test)={pred_s:.1f}s"
          + (f" | peak VRAM {peak:.2f} GB" if device == "cuda" else ""))

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    pd.DataFrame({
        "date": test["_date"].dt.strftime("%Y-%m-%d").values,
        "fighters": (test["fighter_a"].astype(str) + " vs "
                     + test["fighter_b"].astype(str)).values,
        "y_true": ytest,
        "tabfm_prob_raw": raw_test,
        "tabfm_prob_calibrated": cal_test,
    }).to_csv(OUT_CSV, index=False)
    print(f"Saved {n_test} predictions -> {OUT_CSV}")


if __name__ == "__main__":
    sys.exit(main())
