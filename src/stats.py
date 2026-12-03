#!/usr/bin/env python3
"""One significance standard for every comparison in the paper.

Supervisor's points 2 and 7. The intervals previously reported came from
bootstrapping five per-seed estimates, which measures how much the fold
shuffle moves the number, not sampling uncertainty, and the values quoted
in Section IV-A were precision intervals labelled as F1.

Here every interval is a cluster bootstrap over TEST CASES, because alerts
on the same case are not independent, and every comparison is PAIRED: the
same resampled cases are scored under both systems, so the difference is
not inflated by variation the two share.

  python src/stats.py --alerts out/alerts.csv \
      --truth BenchmarkJava/expectedresults-1.2.csv \
      --b2 case=out/b2_oof_scores_case.csv --b2 cwe=out/b2_oof_scores_cwe.csv \
      --llm haiku=out/llm_snippet_claude-haiku-4-5-20251001.csv \
      --retention 0.95 --outdir out
"""
import argparse, json, os
import numpy as np, pandas as pd

B = 5000


def load_truth(path):
    t = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in f:
            if row.startswith("#") or not row.strip():
                continue
            p = [x.strip() for x in row.split(",")]
            if len(p) < 4 or not p[0].startswith("BenchmarkTest"):
                continue
            t[p[0]] = p[2].lower() == "true"
    return t


def metrics(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return {"precision": p, "recall": r, "f1": f1, "fpr": fpr}


def case_counts(flagged_mask, real_mask, w):
    """Weighted case-level confusion. w = how often each case was drawn."""
    tp = float((w * (flagged_mask & real_mask)).sum())
    fp = float((w * (flagged_mask & ~real_mask)).sum())
    fn = float((w * (~flagged_mask & real_mask)).sum())
    tn = float((w * (~flagged_mask & ~real_mask)).sum())
    return tp, fp, fn, tn


def retention_threshold(score, y, ret):
    """Keep `ret` of the actionable alerts. Uses labels, so where a system
    has folds the caller should pass a cross-fitted keep vector instead."""
    s = np.asarray(score, float)[np.asarray(y) == 1]
    return float(np.quantile(s, 1 - ret)) if len(s) else -np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--b2", action="append", default=[], metavar="TAG=PATH")
    ap.add_argument("--llm", action="append", default=[], metavar="TAG=PATH")
    ap.add_argument("--retention", type=float, default=0.95)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    alerts = pd.read_csv(a.alerts)
    truth = load_truth(a.truth)
    cases = np.array(sorted(truth))
    cidx = {c: i for i, c in enumerate(cases)}
    real = np.array([truth[c] for c in cases])
    acase = alerts["test_case"].map(cidx).to_numpy()
    y_alert = alerts["label_actionable"].to_numpy()
    # The Benchmark scores a detection only when the reported CWE matches the
    # expected one, so an alert of the wrong class does not count as finding
    # the case. Counting any alert as a detection inflates B0 by 25 cases.
    counts = alerts["cwe_match"].to_numpy().astype(bool)

    systems = {}   # name -> boolean keep-vector over alerts.csv rows

    systems["B0 analyser"] = np.ones(len(alerts), bool)

    for spec in a.b2:
        tag, path = spec.split("=", 1)
        d = pd.read_csv(path)
        if len(d) != len(alerts):
            raise SystemExit(f"{path} has {len(d)} rows, alerts has {len(alerts)}")
        if "fold" in d.columns:
            # cross-fitted: each fold's threshold comes from the other folds
            keep = np.zeros(len(d), bool)
            for k in d["fold"].unique():
                te = (d["fold"] == k).to_numpy()
                t = retention_threshold(d.loc[~te, "score"], d.loc[~te, "y"], a.retention)
                keep[te] = d.loc[te, "score"].to_numpy() >= t
            note = "cross-fitted threshold"
        else:
            t = retention_threshold(d["score"], d["y"], a.retention)
            keep = d["score"].to_numpy() >= t
            note = "threshold set on all out-of-fold scores (optimistic)"
        systems[f"B2 {tag}"] = keep
        print(f"B2 {tag}: keeps {keep.sum()} of {len(keep)} alerts, {note}")

    for spec in a.llm:
        tag, path = spec.split("=", 1)
        d = pd.read_csv(path)
        d = d[pd.to_numeric(d["pred"], errors="coerce").notna()]
        if "idx" not in d.columns:
            raise SystemExit(f"{path} has no idx column; cannot align to alerts")
        pos = d["idx"].astype(int).to_numpy()
        # A subsampled run is scored on its own cases only; mixing it with a
        # full run on one axis is what made Fig. 2 incomparable.
        full = len(d) == len(alerts)
        keep = np.zeros(len(alerts), bool)
        keep[pos] = d["pred"].astype(int).to_numpy() == 1
        systems[f"LLM {tag} own verdict"] = keep if full else ("subset", pos, keep)
        conf = pd.to_numeric(d["confidence"], errors="coerce").to_numpy()
        yy = d["y"].to_numpy()
        ok = ~np.isnan(conf)
        t = retention_threshold(conf[ok], yy[ok], a.retention)
        keep2 = np.zeros(len(alerts), bool)
        keep2[pos[ok]] = conf[ok] >= t
        systems[f"LLM {tag} at {int(a.retention*100)}% retention"] = (
            keep2 if full else ("subset", pos, keep2))
        print(f"LLM {tag}: {len(d)} verdicts, {'full set' if full else 'SUBSET'}")

    # ---- point estimates and paired bootstrap ---------------------------
    rng = np.random.default_rng(a.seed)
    draws = rng.integers(0, len(cases), size=(B, len(cases)))
    W = np.zeros((B, len(cases)), np.int32)
    for b in range(B):
        W[b] = np.bincount(draws[b], minlength=len(cases))

    def flagged_of(keep):
        f = np.zeros(len(cases), bool)
        np.logical_or.at(f, acase, keep & counts)
        return f

    report, boot = {}, {}
    for name, spec in systems.items():
        if isinstance(spec, tuple):
            _, pos, keep = spec
            sub = np.zeros(len(cases), bool)
            sub[np.unique(acase[pos])] = True
            f = flagged_of(keep)
            m = metrics(*case_counts(f[sub], real[sub], np.ones(sub.sum())))
            m["scope"] = f"subset of {int(sub.sum())} test cases"
            report[name] = m
            continue
        f = flagged_of(spec)
        report[name] = metrics(*case_counts(f, real, np.ones(len(cases))))
        report[name]["scope"] = "all test cases"
        vals = np.empty((B, 4))
        for b in range(B):
            vals[b] = list(metrics(*case_counts(f, real, W[b])).values())
        boot[name] = vals
        for i, k in enumerate(("precision", "recall", "f1", "fpr")):
            lo, hi = np.percentile(vals[:, i], [2.5, 97.5])
            report[name][k + "_ci95"] = [round(float(lo), 4), round(float(hi), 4)]

    pairs, keys = {}, ("precision", "recall", "f1", "fpr")
    names = list(boot)
    for i, A in enumerate(names):
        for Bn in names[i + 1:]:
            d = boot[A] - boot[Bn]
            pairs[f"{A} - {Bn}"] = {
                k: {"diff": round(float(report[A][k] - report[Bn][k]), 4),
                    "ci95": [round(float(np.percentile(d[:, j], 2.5)), 4),
                             round(float(np.percentile(d[:, j], 97.5)), 4)],
                    "excludes_zero": bool(
                        np.percentile(d[:, j], 2.5) > 0 or
                        np.percentile(d[:, j], 97.5) < 0)}
                for j, k in enumerate(keys)}

    os.makedirs(a.outdir, exist_ok=True)
    out = {"bootstrap": {"resamples": B, "unit": "test case", "paired": True},
           "retention": a.retention, "n_cases": len(cases),
           "n_alerts": int(len(alerts)),
           "systems": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                           for kk, vv in v.items()} for k, v in report.items()},
           "pairwise": pairs}
    p = os.path.join(a.outdir, "stats.json")
    json.dump(out, open(p, "w"), indent=2)

    print("\n=== point estimates, case level ===")
    for n, m in report.items():
        if "f1_ci95" in m:
            print(f"{n:<34} F1 {m['f1']:.3f} [{m['f1_ci95'][0]:.3f}, {m['f1_ci95'][1]:.3f}]"
                  f"   FPR {m['fpr']:.3f} [{m['fpr_ci95'][0]:.3f}, {m['fpr_ci95'][1]:.3f}]")
        else:
            print(f"{n:<34} F1 {m['f1']:.3f}   FPR {m['fpr']:.3f}   ({m['scope']})")
    print("\n=== paired differences (F1), 95% CI ===")
    for n, v in pairs.items():
        f = v["f1"]
        star = "  *" if f["excludes_zero"] else ""
        print(f"{n:<52} {f['diff']:+.4f} [{f['ci95'][0]:+.4f}, {f['ci95'][1]:+.4f}]{star}")
    print(f"\n* interval excludes zero\n-> {p}")


if __name__ == "__main__":
    main()
