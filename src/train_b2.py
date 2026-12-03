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
    """test_case -> is_real. Also returns test_case -> CWE for fold grouping;
    the CWE is never used as a feature, only to decide fold membership."""
    truth, cwe = {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].lstrip().startswith("#"):
                continue
            truth[row[0].strip()] = row[2].strip().lower() == "true"
            cwe[row[0].strip()] = row[3].strip()
    return truth, cwe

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
    ap.add_argument("--clusters", default="",
                    help="clusters.csv from similarity.py, for --group-by cluster")
    ap.add_argument("--group-by", choices=["case", "cwe", "cluster"], default="case",
                    help="case: group folds by test case. cwe: group by CWE "
                         "category, so whole template families are held out. "
                         "Cases within a category are near-duplicates, so "
                         "grouping by case alone does not prevent leakage.")
    ap.add_argument("--drop-features", default="",
                    help="comma-separated feature names or prefixes to exclude, "
                         "e.g. f_struct_hardcoded,f_n_strings — for testing how "
                         "much of the result rests on benchmark-specific cues")
    ap.add_argument("--label", default="", help="tag for the output filename")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    truth, cwe_of = load_truth(a.truth)
    dropped = [c.strip() for c in a.drop_features.split(",") if c.strip()]
    if dropped:
        gone = [c for c in df.columns
                if c not in ("y", "test_case") and any(c == d or c.startswith(d)
                                                       for d in dropped)]
        df = df.drop(columns=gone)
        print(f"ablation: dropped {len(gone)} features -> {', '.join(gone)}")

    X, y, groups, names = prep(df)
    if a.group_by == "cwe":
        # Holds out a whole category. This removes template siblings, but it
        # also removes every training example of the class being tested, so
        # the two effects cannot be told apart from this run alone.
        groups = np.array([cwe_of.get(tc, "?") for tc in df["test_case"]])
        n_groups = len(set(groups))
        print(f"grouping folds by CWE category: {n_groups} groups")
        if a.folds > n_groups:
            a.folds = n_groups
            print(f"  folds reduced to {a.folds} (one category per fold)")
    elif a.group_by == "cluster":
        # The control for the above: holds out a template family while
        # leaving the rest of its category in training, so the model still
        # sees the vulnerability class and only the near-duplicates are gone.
        if not a.clusters or not os.path.exists(a.clusters):
            raise SystemExit("--group-by cluster needs --clusters pointing at "
                             "clusters.csv (run src/similarity.py first)")
        cl = pd.read_csv(a.clusters)
        cmap = dict(zip(cl["test_case"], cl["cluster"]))
        missing = sorted({tc for tc in df["test_case"] if tc not in cmap})
        if missing:
            raise SystemExit(
                f"{len(missing)} test cases are absent from {a.clusters} "
                f"(first: {missing[0]}). The clusters file must come from the "
                "same benchmark checkout as the alerts.")
        groups = np.array([cmap[tc] for tc in df["test_case"]])
        n_groups = len(set(groups))
        per_cwe = cl.groupby("cwe")["cluster"].nunique()
        print(f"grouping folds by template cluster: {n_groups} groups, "
              f"{per_cwe.min()}-{per_cwe.max()} clusters per category")
    print(f"alerts {len(df)}  features {X.shape[1]}  positives {y.mean():.1%}")
    print(f"grouped {a.folds}-fold CV by {a.group_by}, reshuffled per seed {SEEDS}\n")

    oof_runs, fold_runs, importances = [], [], np.zeros(X.shape[1])
    for seed in SEEDS:
        oof = np.zeros(len(df))
        fold_of = np.zeros(len(df), dtype=int)
        for k, (tr, te) in enumerate(grouped_folds(groups, a.folds, seed)):
            m = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            m.fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            fold_of[te] = k
        oof_runs.append(oof)
        fold_runs.append(fold_of)

    tag = a.label or (a.group_by + ("_ablated" if dropped else ""))
    results = {"approach": f"B2_gradient_boosting[{tag}]",
               "group_by": a.group_by, "dropped_features": dropped,
               "seeds": SEEDS, "folds": a.folds,
               "n_alerts": int(len(df)), "n_features": int(X.shape[1])}

    for ret in RETENTION:
        per_seed = []
        for oof, fold_of in zip(oof_runs, fold_runs):
            # The retention threshold is cross-fitted: for each fold it is
            # taken from the actionable alerts of the OTHER folds. Choosing
            # it once over all out-of-fold scores would use the test fold's
            # own labels to set the operating point.
            keep = np.zeros(len(df), dtype=bool)
            thr_k = []
            for k in range(a.folds):
                te = fold_of == k
                fit = (~te) & (y == 1)
                if not fit.any():
                    fit = (y == 1)
                t = np.quantile(oof[fit], 1 - ret)
                keep[te] = oof[te] >= t
                thr_k.append(float(t))
            thr = float(np.mean(thr_k))
            flagged = set(df.loc[keep, "test_case"])
            cm = case_metrics(flagged, truth)
            cm["threshold"] = round(float(thr), 4)
            cm["alerts_kept"] = int(keep.sum())
            per_seed.append(cm)

        agg = {}
        for k in ("precision", "recall", "f1", "fpr", "youden_j", "alerts_kept"):
            vals = [s[k] for s in per_seed]
            # This is the spread across seeds, NOT a sampling interval:
            # it describes how much the fold shuffle moves the estimate.
            # Sampling intervals come from src/stats.py, which resamples
            # test cases. Reporting this as a 95% CI would overstate it.
            agg[k] = {"mean": round(float(np.mean(vals)), 4),
                      "sd": round(float(np.std(vals)), 4),
                      "seed_range": [round(float(np.min(vals)), 4),
                                     round(float(np.max(vals)), 4)]}
        agg["counts_seed0"] = {k: per_seed[0][k] for k in ("tp", "fp", "fn", "tn")}
        results[f"at_{int(ret*100)}pct_alert_recall"] = agg

        print(f"--- target alert-level recall retention {ret:.0%} ---")
        print(f"  alerts kept     {agg['alerts_kept']['mean']:.0f} of {len(df)}")
        for k in ("precision", "recall", "f1", "fpr"):
            m, c = agg[k]["mean"], agg[k]["seed_range"]
            print(f"  case {k:<10} {m:.4f}   seed range [{c[0]:.4f}, {c[1]:.4f}]")
        print()

    # out-of-fold scores, averaged over seeds — needed for precision-recall curves
    oof_mean = np.mean(np.vstack(oof_runs), axis=0)
    oof_path = os.path.join(a.outdir, f"b2_oof_scores_{tag}.csv")
    pd.DataFrame({"test_case": df["test_case"], "y": y,
                  "score": np.round(oof_mean, 6),
                  "fold": fold_runs[0]}).to_csv(oof_path, index=False)
    print(f"out-of-fold scores -> {oof_path}\n")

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
    with open(os.path.join(a.outdir, f"results_b2_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwritten {a.outdir}/results_b2_{tag}.json")

if __name__ == "__main__":
    main()
