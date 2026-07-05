# TabFM vs. the UFC betting market

Benchmarking Google's [**TabFM**](https://huggingface.co/google/tabfm-1.0.0-pytorch) — a
tabular foundation model that predicts via in-context learning with **zero training** — on
UFC fight prediction, then testing whether it produces a betting edge against real closing
lines.

**Two findings, and the second one is the point:**

1. **TabFM beats a tuned, 5-model stacking ensemble** on the same data, out of the box, with no
   hyperparameter search and no calibration step.
2. **It still loses decisively to the betting market.** A frontier model extracting the maximum
   signal from public fight statistics is *not sharp enough to beat the closing line* — which
   is a clean, useful result about the ceiling of public-data sports modeling.

Reproduce the headline numbers in ~2 seconds, no model weights or private data required:

```bash
pip install pandas numpy
python src/reproduce_results.py
```

---

## Result 1 — TabFM is the best model the feature set has ever had

554-fight **chronological** held-out test (never shuffled — betting evaluation must respect
time). Trained on ~2,200 fights, ~46 numeric features, RTX 5060 Ti (16 GB).

| Model | Accuracy | Brier ↓ | Log loss ↓ | AUC |
|---|---|---|---|---|
| **TabFM raw** (full context) | **0.6372** | **0.2220** | **0.6347** | **0.6932** |
| TabFM raw (70% context) | 0.6318 | 0.2235 | 0.6383 | 0.6893 |
| TabFM + isotonic calibration | 0.6047 | 0.2306 | 0.7726 | 0.6789 |
| Stacking ensemble (same split) | 0.6191 | 0.2267 | 0.6451 | 0.6782 |

The stacking baseline is XGBoost + LightGBM + RandomForest + neural net + logistic regression
with a logistic meta-learner — retrained faithfully on the identical temporal split. TabFM beats
it on **every** metric.

Two things worth noting:

- **`fit()` is instant.** TabFM does no training — your rows become in-context examples and it
  predicts in a single forward pass. All the cost is at predict time (~97 s for 831 fights at
  `n_estimators=32` on GPU; peak VRAM 8.2 GB).
- **Calibrating it made it worse.** Isotonic regression on a validation fold *hurt* Brier and log
  loss — TabFM's raw probabilities are already well-calibrated. Use them raw.

## Result 2 — the market is sharper, and TabFM adds nothing to it

TabFM's 554 predictions were joined to a **21-book consensus closing line** (median across books,
including Pinnacle) for 332 matched fights.

**Sharpness (Brier, lower = sharper):**

| | Brier | Accuracy |
|---|---|---|
| Consensus closing line | **0.1969** | **0.684** |
| Pinnacle close (n=180) | 0.2110 | — |
| TabFM | 0.2270 | 0.605 |

The gap between TabFM and the market is *larger* than the gap between TabFM and the ensemble it
beat. On the 94 fights where TabFM disagreed with the market on the winner, **the market was right
64% of the time.**

**The kill shot — the blend sweep.** If TabFM held *any* information the market lacked, mixing some
of it into the market probability would improve the combined Brier. It doesn't. The optimum is 0%
model weight:

```
w=0.00   0.1969   <- best
w=0.05   0.1971
w=0.10   0.1974
w=0.20   0.1985
w=0.50   0.2051
w=1.00   0.2270
```

**Value betting (flat stakes vs. consensus close):**

| Edge threshold | Bets | Win % | ROI | CLV (line moved to us) |
|---|---|---|---|---|
| > 2% | 291 | 32.0% | **−19.1%** | 15.8% |
| > 5% | 271 | 31.0% | **−20.0%** | 14.0% |
| > 8% | 246 | 30.1% | **−19.0%** | 13.8% |

Every "positive-EV" bucket loses ~19% — worse than the ~5% you'd lose betting randomly into the
vig. That's the winner's-curse signature: a noisier-than-market model's disagreements cluster
exactly where it's most wrong. And closing-line value is an *anti*-signal — the line moved toward
our bets only ~15% of the time, meaning sharp money was on the other side.

## Why this is a useful result, not a failure

Because TabFM needs no tuning, this removes the usual escape hatch ("maybe my model just wasn't
good enough"). It's a statement about the **data**: everything public UFCStats-derived features
know is already priced into the closing line, plus information the market has and the features
don't (injuries, camp reports, sharp order flow). UFC betting markets are among the *softer* major
markets — if the edge isn't here, it isn't in public moneyline data anywhere.

The one door this doesn't close: **prop markets** (method-of-victory, round totals), which are
priced far more loosely than moneylines and were untestable here for lack of prop odds data.

## Repo layout

```
src/reproduce_results.py   self-contained — reprints every number from the committed CSV
src/tabfm_benchmark.py     Result 1: load TabFM from safetensors, benchmark vs stacking
src/roi_backtest.py        Result 2: join predictions to odds, test for edge
data/tabfm_test_predictions.csv   554 held-out predictions (model output)
data/tabfm_roi_matched.csv        332 fights joined to consensus/Pinnacle odds
```

`reproduce_results.py` runs on the committed data. The two upstream scripts require the
[TabFM weights](https://huggingface.co/google/tabfm-1.0.0-pytorch) (~6 GB) and your own UFC
feature matrix + odds table — schemas are documented in each script's header.

## Setup notes for the TabFM weights

- No `TabFM_HF.from_pretrained` in the pip build, and `load()` expects a `.bin`; the weights ship
  as `.safetensors`. Working load: build the module and load the state dict directly (see
  `src/tabfm_benchmark.py`).
- On a Blackwell GPU (RTX 50-series, `sm_120`), `pip install tabfm[pytorch]` pulls a CPU-only
  torch. Pin a CUDA build: `torch==2.11.0+cu128`.

## License & honesty

Code: MIT. The TabFM **weights** are under Google's non-commercial license — this repo does **not**
redistribute them. Not betting advice; this documents a negative result. Sample sizes are small
(≤300 bets), so weight the calibration and blend results over raw ROI — though all three agree.
