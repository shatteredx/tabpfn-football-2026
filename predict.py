"""
Predict international football fixtures (home_win / draw / away_win) and optimize
for multi-class LOG-LOSS, which is what the Prior Labs competition actually scores.

What changed vs. the default script
------------------------------------
1. Model ZOO behind a uniform interface: TabPFN (local, GPU), XGBoost (GPU),
   CatBoost (GPU), ExtraTrees, RandomForest, plus probability ensembles.
2. Real validation: time-ordered WALK-FORWARD backtest over many folds, scored on
   log-loss (primary) + accuracy + Brier. One month is too noisy to rank models.
3. Canonical class alignment so every model's predict_proba is in the SAME column
   order before we average or score it (a classic silent ensemble bug).
4. Per-model train policy: TabPFN gets a capped recent window (its sweet spot),
   tree models get full history.
5. Feature engineering is GROUPED and toggleable, with an ablation harness so you
   can measure each group's marginal log-loss contribution instead of guessing.
6. Optional stacking meta-learner (cheap LogisticRegression over OOF probs).

Run examples
------------
  python predict.py --refresh                 # download data, full backtest + predict
  python predict.py --models tabpfn xgb cat   # subset of models
  python predict.py --ablation                # run feature-group ablation
  python predict.py --stack                   # add stacking meta-learner
  python predict.py --quick                    # CPU-only smoke test (no GPU/TabPFN)
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import accuracy_score, log_loss
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

# ----------------------------------------------------------------------------- #
# Config
# ----------------------------------------------------------------------------- #
TODAY = pd.Timestamp.now().normalize()
TRAIN_START = pd.Timestamp("2010-01-01")   # tree models train from here forward
TABPFN_TRAIN_CAP = 20000                   # TabPFN: most recent N rows only (perf/relevance)
HOME_ADV = 65.0                            # Elo home bonus for non-neutral venues
SEED = 42
DATA = "results.csv"
RAW_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"

# CANONICAL class order. Everything (proba columns, log_loss labels) uses this.
CLASSES = ["away_win", "draw", "home_win"]
# Integer encoding for model training. XGBoost's sklearn wrapper rejects string
# multiclass labels, so we encode y to ints for ALL models using this fixed order.
# Because the encoding follows CLASSES order, encoded class i == CLASSES[i], which
# keeps predict_proba columns aligned. Scoring still uses the string labels.
ENCODE = {c: i for i, c in enumerate(CLASSES)}

# Goal-difference multiplier knots for the Elo update (FIFA-style).
GD_MULT = {1: 1.0, 2: 1.5}  # >2 handled by formula below

# ----------------------------------------------------------------------------- #
# Feature groups. Toggle these on/off for ablation. The base group is always on.
# ----------------------------------------------------------------------------- #
FEATURE_GROUPS = {
    "base_elo":   ["elo_diff", "home_elo", "away_elo"],
    "form":       ["form5_diff", "form10_diff", "home_form5", "away_form5",
                   "home_winrate", "away_winrate"],
    "goals":      ["home_gf5", "away_gf5", "home_ga5", "away_ga5", "gd10_diff"],
    "streak_rest":["home_streak", "away_streak", "home_rest", "away_rest",
                   "rest_diff"],
    "played":     ["home_played", "away_played"],
    "h2h":        ["h2h_n", "h2h_home_winrate", "h2h_draw_rate", "h2h_gd"],
    "context":    ["neutral", "importance"],
    # --- candidate groups (default ON; ablation tells you if they earn their keep) ---
    "draw_tend":  ["home_drawrate", "away_drawrate"],        # helps the hard draw class
    "sos":        ["home_sos", "away_sos", "sos_diff"],       # strength of schedule
    "momentum":   ["home_elo_mom", "away_elo_mom"],           # Elo change over last 5
}
ACTIVE_GROUPS = list(FEATURE_GROUPS.keys())  # overridden by ablation harness


def active_features(groups=None):
    """Flatten the active feature groups into a single ordered feature list."""
    groups = groups or ACTIVE_GROUPS
    feats = []
    for g in groups:
        feats.extend(FEATURE_GROUPS[g])
    return feats


# ----------------------------------------------------------------------------- #
# Data loading
# ----------------------------------------------------------------------------- #
def importance(t):
    """Map tournament name to an Elo K-factor weight; higher => bigger rating swings."""
    t = t.lower()
    if "world cup" in t and "qual" not in t:
        return 60.0
    if "confederations" in t:
        return 50.0
    if any(k in t for k in ["uefa euro", "copa am", "african cup", "asian cup",
                            "gold cup", "nations league", "oceania nations"]):
        return 45.0
    if "qualif" in t:
        return 35.0
    if "friendly" in t:
        return 20.0
    return 30.0


def load_data(refresh=False):
    """Load and lightly clean the results CSV, downloading it if missing or refresh=True."""
    if refresh or not os.path.exists(DATA):
        df = pd.read_csv(RAW_URL)
        df.to_csv(DATA, index=False)
    else:
        df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE").astype(int)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    # 3-class outcome, NaN where the match hasn't been played (future fixtures).
    df["outcome"] = np.select(
        [df["home_score"] > df["away_score"], df["home_score"] < df["away_score"]],
        ["home_win", "away_win"], default="draw")
    df.loc[df["home_score"].isna(), "outcome"] = np.nan
    df["importance"] = df["tournament"].apply(importance)
    return df


# ----------------------------------------------------------------------------- #
# Feature engineering: one chronological pass, strictly no future leakage.
# Every feature for a match uses ONLY matches that kicked off before it.
# ----------------------------------------------------------------------------- #
def build_features(df):
    """Walk the data in date order, accumulating per-team state, and emit pre-match features."""
    elo = defaultdict(lambda: 1500.0)
    res = defaultdict(list)          # per team: list of (points, gf, ga, won, drew)
    opp_elo_hist = defaultdict(list) # per team: opponent Elo faced (for strength-of-schedule)
    elo_hist = defaultdict(list)     # per team: own Elo after each match (for momentum)
    last_date, h2h = {}, defaultdict(list)

    def team_feats(team):
        """Pre-match stats for a team. Defaults = a mid-table team with no history."""
        r = res[team]
        if not r:
            # elo, form5, form10, winrate, gf5, ga5, gd10, streak, played,
            # drawrate, sos, elo_momentum
            return (elo[team], 1.3, 1.3, 0.33, 1.3, 1.3, 0.0, 0, 0, 0.25, 1500.0, 0.0)
        last5, last10 = r[-5:], r[-10:]
        # Winning streak: walk back from most recent until a non-win.
        streak = 0
        for entry in reversed(r):
            if entry[0] < 3:   # points < 3 means not a win
                break
            streak += 1
        # Strength of schedule: average opponent Elo over last 5 matches.
        sos = np.mean(opp_elo_hist[team][-5:]) if opp_elo_hist[team] else 1500.0
        # Elo momentum: own Elo now minus own Elo ~5 matches ago.
        eh = elo_hist[team]
        mom = (eh[-1] - eh[-6]) if len(eh) >= 6 else (eh[-1] - eh[0] if eh else 0.0)
        return (elo[team],
                np.mean([p for p, *_ in last5]),                 # form5 (points/game)
                np.mean([p for p, *_ in last10]),                # form10
                np.mean([w for *_, won, drew in last10 for w in [won]]),  # winrate (last10)
                np.mean([g for _, g, _, _, _ in last5]),         # gf5
                np.mean([a for _, _, a, _, _ in last5]),         # ga5
                np.mean([g - a for _, g, a, _, _ in last10]),    # gd10
                streak,
                len(r),                                          # games played
                np.mean([d for *_, d in last10]),                # draw rate (last10)
                sos,
                mom)

    def h2h_feats(home, away):
        """Head-to-head record, keyed by sorted pair so order doesn't matter.
        GD is flipped for matches where `home` was actually the away side."""
        m = h2h[tuple(sorted((home, away)))]
        if not m:
            return 0, 0.5, 0.25, 0.0
        n = len(m)
        return (n,
                sum(w == home for _, _, w in m) / n,
                sum(w == "draw" for _, _, w in m) / n,
                np.mean([g if h == home else -g for h, g, _ in m]))

    rows = []
    for r in df.itertuples():
        h, a, adj = r.home_team, r.away_team, HOME_ADV * (1 - r.neutral)
        (he, hf5, hf10, hwr, hgf, hga, hgd, hstk, hn, hdr, hsos, hmom) = team_feats(h)
        (ae, af5, af10, awr, agf, aga, agd, astk, an, adr, asos, amom) = team_feats(a)
        nm, h2h_wr, h2h_dr, h2h_gd = h2h_feats(h, a)
        h_rest = min((r.date - last_date[h]).days, 90) if h in last_date else 30
        a_rest = min((r.date - last_date[a]).days, 90) if a in last_date else 30

        rows.append({
            # base Elo
            "elo_diff": he + adj - ae, "home_elo": he, "away_elo": ae,
            # form
            "form5_diff": hf5 - af5, "form10_diff": hf10 - af10,
            "home_form5": hf5, "away_form5": af5,
            "home_winrate": hwr, "away_winrate": awr,
            # goals
            "home_gf5": hgf, "away_gf5": agf, "home_ga5": hga, "away_ga5": aga,
            "gd10_diff": hgd - agd,
            # streak / rest
            "home_streak": hstk, "away_streak": astk,
            "home_rest": h_rest, "away_rest": a_rest, "rest_diff": h_rest - a_rest,
            # played
            "home_played": hn, "away_played": an,
            # head to head
            "h2h_n": nm, "h2h_home_winrate": h2h_wr, "h2h_draw_rate": h2h_dr, "h2h_gd": h2h_gd,
            # context: 'neutral' and 'importance' already exist on df (see load_data),
            # so they are NOT re-emitted here to avoid a join collision.
            # candidate features
            "home_drawrate": hdr, "away_drawrate": adr,
            "home_sos": hsos, "away_sos": asos, "sos_diff": hsos - asos,
            "home_elo_mom": hmom, "away_elo_mom": amom,
        })

        # --- update state AFTER emitting features (so this match never leaks into itself) ---
        if not np.isnan(r.home_score):
            gd = r.home_score - r.away_score
            # Standard Elo expected score from home's perspective; home adv baked into adj.
            exp = 1 / (1 + 10 ** ((ae - he - adj) / 400))
            s = 1.0 if gd > 0 else (0.0 if gd < 0 else 0.5)
            # Goal-difference multiplier: bigger wins move ratings more.
            absgd = abs(gd)
            g = GD_MULT.get(absgd, (11 + absgd) / 8) if absgd >= 1 else 1.0
            delta = r.importance * g * (s - exp)
            elo[h] += delta
            elo[a] -= delta
            # res entry: (points, gf, ga, won_flag, drew_flag)
            res[h].append((3 if gd > 0 else (1 if gd == 0 else 0),
                           r.home_score, r.away_score, int(gd > 0), int(gd == 0)))
            res[a].append((3 if gd < 0 else (1 if gd == 0 else 0),
                           r.away_score, r.home_score, int(gd < 0), int(gd == 0)))
            opp_elo_hist[h].append(ae)
            opp_elo_hist[a].append(he)
            elo_hist[h].append(elo[h])
            elo_hist[a].append(elo[a])
            last_date[h] = last_date[a] = r.date
            h2h[tuple(sorted((h, a)))].append(
                (h, gd, h if gd > 0 else (a if gd < 0 else "draw")))

    return df.join(pd.DataFrame(rows, index=df.index))


# ----------------------------------------------------------------------------- #
# Model registry. Each factory returns a FRESH estimator (no state across folds).
# `use_gpu` flips device flags for the GBDTs; sklearn forests are CPU (n_jobs=-1).
# ----------------------------------------------------------------------------- #
def make_models(names, use_gpu=True):
    """Return {name: (factory, train_policy)} for the requested model names.
    train_policy is 'tabpfn' (capped recent window) or 'full' (all history)."""
    reg = {}

    if "tabpfn" in names:
        # Local TabPFN (GPU). Import here so CPU-only smoke tests don't require it.
        from tabpfn import TabPFNClassifier
        reg["tabpfn"] = (
            lambda: TabPFNClassifier(
                device="cuda" if use_gpu else "cpu",
                ignore_pretraining_limits=True,  # allow >max rows; we cap separately
                random_state=SEED),
            "tabpfn")

    if "xgb" in names:
        from xgboost import XGBClassifier
        reg["xgb"] = (
            lambda: XGBClassifier(
                n_estimators=600, max_depth=5, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                reg_lambda=1.0, objective="multi:softprob",
                tree_method="hist",
                device="cuda" if use_gpu else "cpu",
                eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
            "full")

    if "cat" in names:
        from catboost import CatBoostClassifier
        reg["cat"] = (
            lambda: CatBoostClassifier(
                iterations=1200, depth=6, learning_rate=0.03, l2_leaf_reg=3.0,
                loss_function="MultiClass", eval_metric="MultiClass",
                task_type="GPU" if use_gpu else "CPU", devices="0",
                random_seed=SEED, verbose=False),
            "full")

    if "et" in names:
        reg["et"] = (
            lambda: ExtraTreesClassifier(
                n_estimators=800, max_depth=None, min_samples_leaf=5,
                max_features="sqrt", n_jobs=-1, random_state=SEED),
            "full")

    if "rf" in names:
        reg["rf"] = (
            lambda: RandomForestClassifier(
                n_estimators=800, max_depth=None, min_samples_leaf=5,
                max_features="sqrt", n_jobs=-1, random_state=SEED),
            "full")

    return reg


def aligned_proba(clf, X):
    """Return predict_proba reindexed into CANONICAL CLASSES order.
    Models are trained on integer-encoded labels (see ENCODE), so clf.classes_
    holds integers; we map each canonical class to its encoded value to find the
    right column. Prevents silently averaging mismatched columns when ensembling."""
    p = clf.predict_proba(X)
    idx = [list(clf.classes_).index(ENCODE[c]) for c in CLASSES]
    return p[:, idx]


def fit_predict(factory, policy, train, test, feats):
    """Fit one model on `train` per its policy and return aligned probabilities on `test`."""
    if policy == "tabpfn":
        train = train.tail(TABPFN_TRAIN_CAP)        # most recent rows only
    clf = factory()
    y = np.array([ENCODE[v] for v in train["outcome"].values])  # int-encode labels
    clf.fit(train[feats].values, y)
    return aligned_proba(clf, test[feats].values)


# ----------------------------------------------------------------------------- #
# Walk-forward backtest. Train strictly on the past, test on the next window,
# step forward. Pool OOS predictions so ensemble weights are fit honestly.
# ----------------------------------------------------------------------------- #
def walk_forward(played, model_defs, feats, n_folds=8, fold_freq="MS",
                 min_train=3000, min_test=10, verbose=True):
    """
    Returns:
      scores: {name: {'logloss','accuracy','brier','n'}}
      oos:    {name: np.ndarray of pooled OOS probabilities}  (aligned to CLASSES)
      y_oos:  np.ndarray of pooled true labels
      idx_oos: index of pooled OOS rows (for stacking)
    """
    # Fold boundaries: the last `n_folds` period-starts that have data after them.
    start = played["date"].min().to_period("M").start_time  # floor to month start
    period_starts = pd.date_range(start, played["date"].max(), freq=fold_freq)
    period_starts = period_starts[-(n_folds + 1):]  # need an end edge for the last fold

    oos = {name: [] for name in model_defs}
    y_oos, idx_oos = [], []
    fold_logged = 0

    for i in range(len(period_starts) - 1):
        f_start, f_end = period_starts[i], period_starts[i + 1]
        train = played[played["date"] < f_start]
        test = played[(played["date"] >= f_start) & (played["date"] < f_end)]
        if len(train) < min_train or len(test) < min_test:
            continue
        y_oos.append(test["outcome"].values)
        idx_oos.append(test.index.values)
        for name, (factory, policy) in model_defs.items():
            t0 = time.time()
            p = fit_predict(factory, policy, train, test, feats)
            oos[name].append(p)
            if verbose:
                ll = log_loss(test["outcome"].values, p, labels=CLASSES)
                print(f"  fold {fold_logged:>2} {f_start.date()}  "
                      f"{name:<7} ll={ll:.4f}  ({len(test)} matches, {time.time()-t0:.1f}s)")
        fold_logged += 1

    # Pool folds and score each model over all OOS predictions.
    y_oos = np.concatenate(y_oos)
    idx_oos = np.concatenate(idx_oos)
    scores, oos_arr = {}, {}
    for name in model_defs:
        p = np.vstack(oos[name])
        oos_arr[name] = p
        pred = np.array(CLASSES)[p.argmax(1)]
        # Brier: mean squared error vs one-hot truth across the 3 classes.
        onehot = np.array([[int(c == y) for c in CLASSES] for y in y_oos])
        scores[name] = {
            "logloss": log_loss(y_oos, p, labels=CLASSES),
            "accuracy": accuracy_score(y_oos, pred),
            "brier": np.mean(np.sum((p - onehot) ** 2, axis=1)),
            "n": len(y_oos),
        }
    return scores, oos_arr, y_oos, idx_oos


# ----------------------------------------------------------------------------- #
# Ensembling over pooled OOS predictions.
# ----------------------------------------------------------------------------- #
def ensemble_scores(oos_arr, y_oos):
    """Evaluate (a) equal-weight arithmetic mean, (b) equal-weight geometric mean,
    and (c) a log-loss-minimizing convex weight blend, all on pooled OOS."""
    names = list(oos_arr)
    stack = np.stack([oos_arr[n] for n in names])  # (n_models, n_rows, 3)

    def renorm(p):
        return p / p.sum(1, keepdims=True)

    results = {}
    # Arithmetic mean.
    results["ens_mean"] = log_loss(y_oos, renorm(stack.mean(0)), labels=CLASSES)
    # Geometric mean (often better for log-loss; averages in log space).
    geo = renorm(np.exp(np.log(np.clip(stack, 1e-15, 1)).mean(0)))
    results["ens_geo"] = log_loss(y_oos, geo, labels=CLASSES)

    # Convex-weighted blend: minimize OOS log-loss over the simplex.
    try:
        from scipy.optimize import minimize
        m = len(names)

        def obj(w):
            w = np.clip(w, 0, None); w = w / w.sum()
            blend = renorm((stack * w[:, None, None]).sum(0))
            return log_loss(y_oos, blend, labels=CLASSES)

        res = minimize(obj, np.ones(m) / m, method="SLSQP",
                       bounds=[(0, 1)] * m,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        w = np.clip(res.x, 0, None); w = w / w.sum()
        results["ens_weighted"] = (res.fun, dict(zip(names, np.round(w, 3))))
    except ImportError:
        pass
    return results


# ----------------------------------------------------------------------------- #
# Feature-group ablation: drop one group at a time, measure OOS log-loss delta.
# Positive delta (worse without it) => the group earns its keep.
# ----------------------------------------------------------------------------- #
def run_ablation(played, model_name, use_gpu, n_folds):
    """Leave-one-group-out ablation for a single model. Prints log-loss deltas."""
    groups = list(FEATURE_GROUPS)
    base = active_features(groups)
    defs = make_models([model_name], use_gpu)
    s, *_ = walk_forward(played, defs, base, n_folds=n_folds, verbose=False)
    base_ll = s[model_name]["logloss"]
    print(f"\nAblation for '{model_name}'  (baseline log-loss = {base_ll:.4f})")
    print(f"  {'dropped group':<14} {'log-loss':>9} {'delta':>8}")
    rows = []
    for g in groups:
        feats = active_features([x for x in groups if x != g])
        s, *_ = walk_forward(played, defs, feats, n_folds=n_folds, verbose=False)
        ll = s[model_name]["logloss"]
        rows.append((g, ll, ll - base_ll))
    for g, ll, d in sorted(rows, key=lambda x: -x[2]):  # most valuable first
        flag = "  <-- helps" if d > 0.0005 else ("  (noise/hurts)" if d < -0.0005 else "")
        print(f"  {g:<14} {ll:>9.4f} {d:>+8.4f}{flag}")


# ----------------------------------------------------------------------------- #
# Optional stacking: LogisticRegression meta-learner over OOF model probabilities.
# Cheap stand-in for a full StackingClassifier (which refits base models per fold).
# ----------------------------------------------------------------------------- #
def stack_oof(oos_arr, y_oos):
    """Fit a multinomial logistic meta-learner on OOF base probabilities.
    Reports in-sample-on-OOF log-loss (optimistic; use a held-out fold for the truth)."""
    from sklearn.linear_model import LogisticRegression
    names = list(oos_arr)
    # Meta-features = concatenated base-model probabilities.
    X = np.hstack([oos_arr[n] for n in names])
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(X, y_oos)
    p = meta.predict_proba(X)
    idx = [list(meta.classes_).index(c) for c in CLASSES]
    return log_loss(y_oos, p[:, idx], labels=CLASSES)


# ----------------------------------------------------------------------------- #
# Main
# ----------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Re-download dataset")
    ap.add_argument("--models", nargs="+",
                    default=["tabpfn", "xgb", "cat", "et", "rf"],
                    help="Subset of: tabpfn xgb cat et rf")
    ap.add_argument("--folds", type=int, default=8, help="Walk-forward folds")
    ap.add_argument("--ablation", action="store_true", help="Run feature ablation")
    ap.add_argument("--stack", action="store_true", help="Add stacking meta-learner")
    ap.add_argument("--no-gpu", action="store_true", help="Force CPU for GBDTs")
    ap.add_argument("--quick", action="store_true",
                    help="CPU-only smoke test: rf+et, few folds, small forests")
    args = ap.parse_args()

    use_gpu = not (args.no_gpu or args.quick)
    if args.quick:
        args.models = ["rf", "et"]
        args.folds = min(args.folds, 4)

    # ---- data + features ----
    df = load_data(refresh=args.refresh)
    latest = df[df["date"].notna()]["date"].max()
    print(f"Latest game: {latest.date()} | freshness: {pd.Timestamp.now() - latest}")
    feats_all = active_features()
    t0 = time.time()
    feat_df = build_features(df)
    print(f"Built {len(feats_all)} features over {len(df)} rows in {time.time()-t0:.1f}s")

    played = feat_df[feat_df["outcome"].notna() & (feat_df["date"] >= TRAIN_START)]
    future = feat_df[feat_df["home_score"].isna() & (feat_df["date"] > TODAY)].sort_values("date")

    # ---- ablation mode ----
    if args.ablation:
        run_ablation(played, args.models[0], use_gpu, args.folds)
        return

    # ---- walk-forward backtest ----
    model_defs = make_models(args.models, use_gpu)
    print(f"\nWalk-forward backtest: {args.models}  ({args.folds} folds)")
    scores, oos_arr, y_oos, idx_oos = walk_forward(
        played, model_defs, feats_all, n_folds=args.folds)

    print(f"\n{'model':<12} {'log-loss':>9} {'accuracy':>9} {'brier':>8}   (n={scores[args.models[0]]['n']})")
    for name in sorted(scores, key=lambda n: scores[n]["logloss"]):
        s = scores[name]
        print(f"  {name:<10} {s['logloss']:>9.4f} {s['accuracy']:>8.1%} {s['brier']:>8.4f}")

    if len(oos_arr) > 1:
        print("\nEnsembles (pooled OOS log-loss):")
        for k, v in ensemble_scores(oos_arr, y_oos).items():
            if isinstance(v, tuple):
                print(f"  {k:<14} {v[0]:.4f}   weights={v[1]}")
            else:
                print(f"  {k:<14} {v:.4f}")

    if args.stack and len(oos_arr) > 1:
        print(f"\nStacking (LogReg over OOF, optimistic): {stack_oof(oos_arr, y_oos):.4f}")

    # ---- final fit on ALL played data, predict future fixtures ----
    if len(future) == 0:
        print("\nNo future fixtures in dataset to predict.")
        return
    print(f"\nRefitting on all data, predicting {len(future)} fixtures...")
    # Default to the best single model by OOS log-loss; swap to your chosen blend here.
    best = min(scores, key=lambda n: scores[n]["logloss"])
    factory, policy = model_defs[best]
    proba = fit_predict(factory, policy, played, future, feats_all)

    out = future[["date", "home_team", "away_team"]].copy()
    out["p_home_win"] = proba[:, CLASSES.index("home_win")]
    out["p_draw"] = proba[:, CLASSES.index("draw")]
    out["p_away_win"] = proba[:, CLASSES.index("away_win")]
    out["predicted"] = np.array(CLASSES)[proba.argmax(1)]

    fname = f"predictions_{pd.Timestamp.now():%Y%m%d}.csv"
    out.to_csv(fname, index=False)
    print(f"Wrote {fname} using model='{best}'.")
    # NOTE: match the competition's exact submission columns/format when it opens (27 Jun).
    for r in out.itertuples():
        print(f"  {r.date.date()}  {r.home_team:>18} vs {r.away_team:<18} "
              f"H {r.p_home_win:4.0%} | D {r.p_draw:4.0%} | A {r.p_away_win:4.0%}")


if __name__ == "__main__":
    main()
