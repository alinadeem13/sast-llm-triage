#!/usr/bin/env python3
"""
B2 — gradient-boosted classifier over cheap alert and file features.

Scored two ways:
  * per alert     — the classifier's own task
  * per test case — comparable with B0, since triage can only remove what
                    Semgrep already found; cases it never flagged stay false
                    negatives whatever the triage layer does.

The headline number is precision at a fixed recall retention, because a
filter that raises precision by discarding real findings is not a filter
worth having.

Usage:
  python src/train_b2.py --features out/features.csv \
      --truth BenchmarkJava/expectedresults-1.2.csv --outdir out
"""
import argparse, csv, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def grouped_folds(groups, n_splits, seed):
    """Seeded group k-fold. Written by hand rather than using GroupKFold so
    that each seed genuinely reshuffles the split: GroupKFold is
    deterministic, which would make repeated runs identical and the
    reported confidence intervals meaningless."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_of = np.array([assign[g] for g in groups])
    for k in range(n_splits):
        te = np.flatnonzero(fold_of == k)
        tr = np.flatnonzero(fold_of != k)
        yield tr, te


RETENTION = [0.95, 0.99]
SEEDS = [0, 1, 2, 3, 4]

def load_truth(path):
    truth = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].lstrip().startswith("#"):
                continue
            truth[row[0].strip()] = row[2].strip().lower() == "true"
    return truth

def prep(df):
    y = df["y"].to_numpy()
    groups = df["test_case"].to_numpy()
    X = df.drop(columns=["y", "test_case"]).copy()
    # non-numeric columns -> category codes (works on pandas 2.x and 3.x,
    # where plain strings no longer have dtype object)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
    return X.astype(float), y, groups, list(X.columns)

def case_metrics(cases_flagged, truth):
    tp = sum(1 for c, real in truth.items() if real and c in cases_flagged)
    fp = sum(1 for c, real in truth.items() if not real and c in cases_flagged)
    fn = sum(1 for c, real in truth.items() if real and c not in cases_flagged)
    tn = sum(1 for c, real in truth.items() if not real and c not in cases_flagged)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4), recall=round(rec, 4),
                f1=round(f1, 4), fpr=round(fpr, 4),
                youden_j=round(rec - fpr, 4))

def boot_ci(vals, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    if len(v) < 2:
        return [round(float(v.mean()), 4)] * 2
    d = rng.choice(v, (n, len(v)), replace=True).mean(axis=1)
    return [round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    truth = load_truth(a.truth)
    X, y, groups, names = prep(df)
    print(f"alerts {len(df)}  features {X.shape[1]}  positives {y.mean():.1%}")
    print(f"grouped {a.folds}-fold CV by test case, reshuffled per seed {SEEDS}\n")

    oof_runs, importances = [], np.zeros(X.shape[1])
    for seed in SEEDS:
        oof = np.zeros(len(df))
        for tr, te in grouped_folds(groups, a.folds, seed):
            m = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            m.fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        oof_runs.append(oof)

    results = {"approach": "B2_gradient_boosting",
               "seeds": SEEDS, "folds": a.folds,
               "n_alerts": int(len(df)), "n_features": int(X.shape[1])}

    for ret in RETENTION:
        per_seed = []
        for oof in oof_runs:
            # threshold that keeps `ret` of the actionable alerts
            thr = np.quantile(oof[y == 1], 1 - ret)
            keep = oof >= thr
            flagged = set(df.loc[keep, "test_case"])
            cm = case_metrics(flagged, truth)
            cm["threshold"] = round(float(thr), 4)
            cm["alerts_kept"] = int(keep.sum())
            per_seed.append(cm)

        agg = {}
        for k in ("precision", "recall", "f1", "fpr", "youden_j", "alerts_kept"):
            vals = [s[k] for s in per_seed]
            agg[k] = {"mean": round(float(np.mean(vals)), 4),
                      "sd": round(float(np.std(vals)), 4),
                      "ci95": boot_ci(vals)}
        agg["counts_seed0"] = {k: per_seed[0][k] for k in ("tp", "fp", "fn", "tn")}
        results[f"at_{int(ret*100)}pct_alert_recall"] = agg

        print(f"--- target alert-level recall retention {ret:.0%} ---")
        print(f"  alerts kept     {agg['alerts_kept']['mean']:.0f} of {len(df)}")
        for k in ("precision", "recall", "f1", "fpr"):
            m, c = agg[k]["mean"], agg[k]["ci95"]
            print(f"  case {k:<10} {m:.4f}   95% CI [{c[0]:.4f}, {c[1]:.4f}]")
        print()

    # permutation-free proxy: train once on everything for feature ranking
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                       max_depth=6, random_state=0).fit(X, y)
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(m, X, y, n_repeats=5, random_state=0, n_jobs=1)
    order = np.argsort(pi.importances_mean)[::-1][:15]
    results["top_features"] = [{"feature": names[i],
                                "importance": round(float(pi.importances_mean[i]), 5)}
                               for i in order]
    print("top features")
    for i in order[:10]:
        print(f"  {names[i]:<22} {pi.importances_mean[i]:.5f}")

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "results_b2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwritten {a.outdir}/results_b2.json")

if __name__ == "__main__":
    main()
