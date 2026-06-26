# TabPFN Football Forecast — Claude Code Working Brief

## Goal
Win the Prior Labs TabPFN World Cup leaderboard. Metric is **multi-class log-loss**
on the **90-minute** result (home_win / draw / away_win). Lower is better.
Calibration beats sharpness. Accuracy is a distraction — never select on it.

## Hard constraints
- Pipeline **must use TabPFN** (local `tabpfn` package, GPU). It can be one member
  of an ensemble; it does not have to be the only model.
- Public, reproducible repo. Seed everything. Commit `requirements.txt` with pinned versions.
- Submission scored on the 90-min 1X2 only. In knockout fixtures a 90-min draw is a
  real, scored outcome even though the match continues — keep draw probability honest.
- Auth: license accepted at ux.priorlabs.ai, `TABPFN_TOKEN` env var set. Weights cache
  after first fit. Do NOT commit the token.

## Current state
`predict.py` has: leak-free feature builder (single chronological pass), a 5-model zoo
(tabpfn/xgb/cat/et/rf) behind a uniform interface, walk-forward log-loss backtest with
pooled OOS, canonical class alignment, 3 ensemble variants (arith/geo/weighted), a
feature-group ablation harness, and an optional LogReg stacker. Validated end-to-end on
CPU (rf/et). TabPFN + GBDT GPU paths are wired but unmeasured.

## Priorities, highest leverage first

### 1. Establish a trustworthy baseline
- Run the full 8–12 fold backtest with all 5 models on GPU. Record per-model log-loss.
- Confirm TabPFN and the GBDTs actually use the GPU (watch nvidia-smi).
- Sanity floor: a "always predict base rates" model and an "Elo-only logistic" model.
  Any learned model must beat both, or something is wrong.

### 2. Tune the rating system (biggest single lever)
`elo_diff` dominates feature importance, so the Elo system's magic numbers matter more
than any new feature. These are currently hardcoded: `HOME_ADV` (65), the `importance()`
K-weights, and the `GD_MULT` goal-difference multiplier.
- Outer loop: param set -> `build_features()` -> walk_forward log-loss. Features depend
  on Elo, so each trial must rebuild features. Use **xgb as a fast proxy** during the
  search, then re-confirm with TabPFN. Optuna, ~50–100 trials.
- Add a **dual Elo** (separate attack/defence ratings updated from goals) as a feature
  group and ablate it. This is the strongest untested feature idea because it informs
  the draw structure directly.

### 3. Calibration (where log-loss is won)
- Per-model temperature scaling: fit a single scalar T on a held-out fold, divide logits
  by T. GBDTs/forests are usually overconfident on 3-class; TabPFN is usually close.
- Compare reliability diagrams pre/post. Report log-loss delta.
- The convex weight-blender already downweights miscalibrated members — but calibrate
  first, then blend, then verify on a fold the blender never saw (nested validation; the
  current pooled-OOS weighting is mildly optimistic).

### 4. Add a score model (decorrelated member, better draws)
- Build a Poisson / bivariate-Poisson (Dixon-Coles) member: predict home/away goals,
  derive 1X2 from the score matrix. Draw probability falls out of the distribution.
- Also build a `TabPFNRegressor` version: regress home_score and away_score, Poisson-ize.
  This satisfies "must use TabPFN" via a different modeling angle and ensembles well with
  the classifier.

### 5. TabPFN-specific variance reduction (cheap on a 5090)
- Ensemble TabPFN over multiple seeds and/or feature subsamples; average probabilities.
- Try the experimental checkpoints (large-samples, real-data variants) as extra members.
- Sweep `TABPFN_TRAIN_CAP` (5k / 10k / 20k) on OOS log-loss — recency vs. sample size.

### 6. Feature ablation (prune, don't pile)
- Run `--ablation` per model. Drop any group with non-positive log-loss delta.
- Candidate adds to test (only keep what the ablation rewards): confederation matchup,
  fixture congestion, opponent-adjusted form (form weighted by opponent Elo).

### 7. Submission mechanics
- When submissions open (27 Jun), pull the **official fixture list** — do not assume the
  martj42 future rows equal the competition fixtures. Map team names exactly.
- Match their required column names/format. Re-fit the final chosen blend on ALL played
  data before predicting.

## Validation discipline
- Never let any fold's training window include data at/after the fold start.
- Keep one final hold-out fold the blender/stacker never touches; report the final number
  on that fold only.
- Log every experiment (params + OOS log-loss) to a CSV so results are comparable and the
  run is reproducible.

## Watch-outs
- `--quick` overrides `--models` (forces rf/et). Don't use it for real runs.
- Class column order: always go through `aligned_proba`. Never index proba by position
  assuming a model's class order.
- Geometric-mean blends need clipping (already done) to avoid log(0).
