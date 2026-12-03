#!/usr/bin/env python3
"""
Put every approach in one table, scored the same way.

Each approach is compared at a matched recall retention so the numbers mean
something: a filter that raises precision by throwing away real findings is
not an improvement, and only fixing recall makes that visible.

The LLM's per-alert confidence is turned into a single score,
  p(actionable) = confidence if it said actionable else 1 - confidence,
so its threshold can be swept exactly like the classifier's.

Usage:
  python src/compare.py --truth BenchmarkJava/expectedresults-1.2.csv \\
      --alerts out/alerts.csv --outdir out
"""
import argparse, csv, glob, json, os
import numpy as np

def load_truth(path):
    t = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0].lstrip().startswith("#"):
                continue
            t[r[0].strip()] = r[2].strip().lower() == "true"
    return t

def case_metrics(flagged, truth):
    tp = sum(1 for c, real in truth.items() if real and c in flagged)
    fp = sum(1 for c, real in truth.items() if not real and c in flagged)
    fn = sum(1 for c, real in truth.items() if real and c not in flagged)
    tn = sum(1 for c, real in truth.items() if not real and c not in flagged)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4), recall=round(rec, 4),
                f1=round(f1, 4), fpr=round(fpr, 4),
                youden_j=round(rec - fpr, 4))


def alert_metrics(kept_mask, labels):
    """Workload as a reviewer experiences it: how many alerts land in the
    queue, how many are worth opening, and how many must be read per genuine
    finding. Per-case scoring hides all three."""
    kept = int(sum(kept_mask))
    total = len(labels)
    tp = int(sum(1 for k, y in zip(kept_mask, labels) if k and y == 1))
    fp = kept - tp
    all_pos = int(sum(1 for y in labels if y == 1))
    return {
        "alerts_total": total,
        "alerts_kept": kept,
        "workload_cut_pct": round(100.0 * (1 - kept / total), 1) if total else 0.0,
        "alert_precision": round(tp / kept, 4) if kept else 0.0,
        "alert_recall": round(tp / all_pos, 4) if all_pos else 0.0,
        "alerts_per_true_finding": round(kept / tp, 2) if tp else None,
    }

def boot_ci(scores, labels, cases, truth, ret, n=400, seed=0):
    """Bootstrap over alerts, re-deriving the threshold each resample."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(scores))
    out = {"precision": [], "recall": [], "fpr": []}
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        sc, lb = scores[s], labels[s]
        if lb.sum() == 0:
            continue
        thr = np.quantile(sc[lb == 1], 1 - ret)
        flagged = {cases[i] for i, k in zip(s, sc >= thr) if k}
        m = case_metrics(flagged, truth)
        for k in out:
            out[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4),
                round(float(np.percentile(v, 97.5)), 4)] if v else None
            for k, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--retention", type=float, default=0.95)
    a = ap.parse_args()

    truth = load_truth(a.truth)
    rows = []

    # ---- B0: unfiltered analyser -------------------------------------
    b0p = os.path.join(a.outdir, "baseline_b0.json")
    if os.path.exists(b0p):
        b0 = json.load(open(b0p, encoding="utf-8"))
        rows.append({"approach": "B0 Semgrep (unfiltered)", "n": b0.get("alerts_total"),
                     "precision": b0["precision"], "recall": b0["recall"],
                     "f1": b0["f1"], "fpr": b0["fpr"],
                     "cost_per_1k": 0.0, "note": "baseline"})

    # ---- B2: every classifier variant that has been run ----------------
    # Each grouping/ablation writes its own results file. They are all shown,
    # because the difference between them is itself a finding.
    for b2p in sorted(glob.glob(os.path.join(a.outdir, "results_b2*.json"))):
        b2 = json.load(open(b2p, encoding="utf-8"))
        key = f"at_{int(a.retention*100)}pct_alert_recall"
        if key not in b2:
            continue
        g = b2[key]
        base = os.path.basename(b2p)[len("results_b2"):-len(".json")].lstrip("_")
        grp = b2.get("group_by", "?")
        abl = " -artefacts" if b2.get("dropped_features") else ""
        label = f"B2 grad.boost [{base or grp}{abl}]"
        rows.append({"approach": label, "n": b2.get("n_alerts"),
                     "precision": g["precision"]["mean"], "recall": g["recall"]["mean"],
                     "f1": g["f1"]["mean"], "fpr": g["fpr"]["mean"],
                     "cost_per_1k": 0.0,
                     "note": f"CI {g['precision']['ci95']}"})

    # ---- LLM conditions ------------------------------------------------
    for path in sorted(glob.glob(os.path.join(a.outdir, "llm_*.csv"))):
        with open(path, newline="", encoding="utf-8") as f:
            recs = [r for r in csv.DictReader(f) if r.get("parsed_ok") == "1"]
        if not recs:
            continue
        cases = [r["test_case"] for r in recs]
        labels = np.array([int(r["y"]) for r in recs])
        scores = np.array([
            float(r["confidence"]) if r["pred"] == "1" else 1.0 - float(r["confidence"])
            for r in recs])

        if labels.sum() == 0:
            continue
        thr = np.quantile(scores[labels == 1], 1 - a.retention)
        flagged = {c for c, k in zip(cases, scores >= thr) if k}
        m = case_metrics(flagged, truth)
        ci = boot_ci(scores, labels, cases, truth, a.retention)

        # The sweep above thresholds the model's SELF-REPORTED confidence.
        # If that score is uninformative the sweep flatters or penalises the
        # model for the wrong reason, so also score the model at its own
        # stated verdict, with no threshold applied at all.
        raw_flagged = {r["test_case"] for r in recs if r["pred"] == "1"}
        raw = case_metrics(raw_flagged, truth)
        conf = np.array([float(r["confidence"]) for r in recs])
        # how much signal is in the confidence score
        sep = (float(conf[labels == 1].mean()) - float(conf[labels == 0].mean())
               if (labels == 1).any() and (labels == 0).any() else 0.0)
        uniq = len(set(np.round(conf, 2)))

        name = os.path.basename(path)[4:-4]
        parts = name.split("_", 1)
        cond = parts[0]
        # short model tag, so two models in the same condition are distinguishable
        mdl = parts[1] if len(parts) > 1 else "?"
        mdl = mdl.replace("claude-", "").replace("-20251001", "")
        tag = f"{cond}/{mdl}"
        # prefer the model-specific summary; fall back to the old shared name
        summ_p = os.path.join(a.outdir, f"llm_{name}_summary.json")
        if not os.path.exists(summ_p):
            summ_p = os.path.join(a.outdir, f"llm_{cond}_summary.json")
        cost = None
        if os.path.exists(summ_p):
            cost = json.load(open(summ_p, encoding="utf-8")).get("cost_usd_per_1k_alerts")

        partial = "" if len(recs) >= int(0.9 * sum(1 for _ in open(a.alerts))) \
                     else f"  PILOT n={len(recs)}"
        rows.append({"approach": f"LLM {tag} @{int(a.retention*100)}%", "n": len(recs),
                     "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "fpr": m["fpr"],
                     "cost_per_1k": cost,
                     "note": f"CI {ci['precision']}{partial}"})
        rows.append({"approach": f"LLM {tag} (own)", "n": len(recs),
                     "precision": raw["precision"], "recall": raw["recall"],
                     "f1": raw["f1"], "fpr": raw["fpr"],
                     "cost_per_1k": cost,
                     "note": f"conf sep {sep:+.3f}, {uniq} distinct values"})

    w = max(len(r["approach"]) for r in rows) + 2
    print(f"\nScored per test case, at {a.retention:.0%} alert-level recall retention\n")
    print(f"{'approach':<{w}}{'n':>6}{'prec':>8}{'rec':>8}{'F1':>8}{'FPR':>8}{'$/1k':>8}   note")
    print("-" * (w + 46 + 8))
    for r in rows:
        c = "—" if not r["cost_per_1k"] else f"{r['cost_per_1k']:.2f}"
        print(f"{r['approach']:<{w}}{r['n']:>6}{r['precision']:>8.4f}{r['recall']:>8.4f}"
              f"{r['f1']:>8.4f}{r['fpr']:>8.4f}{c:>8}   {r['note']}")

    # ---- matched subset -------------------------------------------------
    # Runs of different sizes cannot be compared directly. Where several LLM
    # runs exist, score each on the alerts they all share.
    llm_paths = sorted(glob.glob(os.path.join(a.outdir, "llm_*.csv")))
    loaded = {}
    for p in llm_paths:
        with open(p, newline="", encoding="utf-8") as f:
            rs = [x for x in csv.DictReader(f) if x.get("parsed_ok") == "1"]
        if rs and "idx" in rs[0]:
            loaded[os.path.basename(p)[4:-4]] = {int(x["idx"]): x for x in rs}

    # B2's out-of-fold scores sit in alerts.csv row order, so row n is alert n
    cands = [os.path.join(a.outdir, n) for n in
             ("b2_oof_scores_cwe.csv", "b2_oof_scores_case.csv", "b2_oof_scores.csv")]
    b2_oof = next((p for p in cands if os.path.exists(p)), cands[-1])
    if len(loaded) > 1 and os.path.exists(b2_oof):
        with open(b2_oof, newline="", encoding="utf-8") as f:
            b2rows = list(csv.DictReader(f))
        common_now = set.intersection(*(set(v) for v in loaded.values()))
        sc = {i: float(b2rows[i]["score"]) for i in common_now if i < len(b2rows)}
        lab = {i: int(b2rows[i]["y"]) for i in sc}
        pos = [sc[i] for i in sc if lab[i] == 1]
        if pos:
            thr = float(np.quantile(pos, 1 - a.retention))
            loaded[f"B2 ({os.path.basename(b2_oof)[14:-4]})"] = {
                i: {"test_case": b2rows[i]["test_case"],
                    "pred": "1" if sc[i] >= thr else "0"} for i in sc}

    if len(loaded) > 1:
        common = set.intersection(*(set(v) for v in loaded.values()))
        if common:
            print(f"\nMatched subset: {len(common)} alerts common to "
                  f"{len(loaded)} runs\n")
            w2 = max(len(k) for k in loaded) + 2
            print(f"{'run':<{w2}}{'prec':>8}{'rec':>8}{'F1':>8}{'FPR':>8}")
            print("-" * (w2 + 32))
            sub_truth = {}
            for i in common:
                tc = next(iter(loaded.values()))[i]["test_case"]
                if tc in truth:
                    sub_truth[tc] = truth[tc]
            for name, d in loaded.items():
                flagged = {d[i]["test_case"] for i in common if d[i]["pred"] == "1"}
                m = case_metrics(flagged, sub_truth)
                print(f"{name:<{w2}}{m['precision']:>8.4f}{m['recall']:>8.4f}"
                      f"{m['f1']:>8.4f}{m['fpr']:>8.4f}")
            print("\nScored at each model's own verdict, over the test cases "
                  "touched by the shared alerts.")
    elif llm_paths and not loaded:
        print("\n(matched subset needs an 'idx' column — rerun the LLM script; "
              "cached calls make it free)")

    # ---- alert-level view ------------------------------------------------
    import csv as _csv
    with open(a.alerts, newline="", encoding="utf-8") as f:
        _al = list(_csv.DictReader(f))
    y_all = [int(r["label_actionable"]) for r in _al]
    arows = [("B0 analyser (no filter)", alert_metrics([True] * len(y_all), y_all), 0.0)]

    for p in sorted(glob.glob(os.path.join(a.outdir, "b2_oof_scores_*.csv"))):
        with open(p, newline="", encoding="utf-8") as f:
            rs = list(_csv.DictReader(f))
        sc = np.array([float(r["score"]) for r in rs])
        yy = [int(r["y"]) for r in rs]
        if sum(yy) == 0:
            continue
        thr = np.quantile(sc[np.array(yy) == 1], 1 - a.retention)
        arows.append((f"B2 [{os.path.basename(p)[14:-4]}]",
                      alert_metrics(list(sc >= thr), yy), 0.0))

    for p in sorted(glob.glob(os.path.join(a.outdir, "llm_*.csv"))):
        with open(p, newline="", encoding="utf-8") as f:
            rs = [x for x in _csv.DictReader(f) if x.get("parsed_ok") == "1"]
        if not rs:
            continue
        nm = os.path.basename(p)[4:-4].replace("claude-", "").replace("-20251001", "")
        cond = nm.split("_")[0]
        summ = os.path.join(a.outdir, f"llm_{os.path.basename(p)[4:-4]}_summary.json")
        if not os.path.exists(summ):
            summ = os.path.join(a.outdir, f"llm_{cond}_summary.json")
        c1k = json.load(open(summ, encoding="utf-8")).get("cost_usd_per_1k_alerts", 0.0) \
            if os.path.exists(summ) else 0.0
        arows.append((f"LLM {nm} (own)",
                      alert_metrics([x["pred"] == "1" for x in rs],
                                    [int(x["y"]) for x in rs]), c1k))

    w3 = max(len(r[0]) for r in arows) + 2
    print("\n\nAlert-level view — what reaches a reviewer\n")
    print(f"{'approach':<{w3}}{'alerts':>8}{'kept':>8}{'cut %':>8}"
          f"{'prec':>8}{'rec':>8}{'per find':>10}{'$/1k':>8}")
    print("-" * (w3 + 58))
    for nm, m, c1k in arows:
        per = "—" if m["alerts_per_true_finding"] is None else f"{m['alerts_per_true_finding']:.2f}"
        cost = "—" if not c1k else f"{c1k:.2f}"
        print(f"{nm:<{w3}}{m['alerts_total']:>8}{m['alerts_kept']:>8}"
              f"{m['workload_cut_pct']:>8.1f}{m['alert_precision']:>8.4f}"
              f"{m['alert_recall']:>8.4f}{per:>10}{cost:>8}")
    print("\nalerts_kept is the queue a developer actually faces; 'per find' is "
          "how many must be read for each genuine vulnerability.")
    json.dump([{"approach": n, **m, "cost_per_1k": c} for n, m, c in arows],
              open(os.path.join(a.outdir, "alert_level.json"), "w", encoding="utf-8"),
              indent=2)

    outp = os.path.join(a.outdir, f"comparison_{int(a.retention*100)}.json")
    json.dump(rows, open(outp, "w", encoding="utf-8"), indent=2)
    print(f"\nwritten {outp}")
    print("\nNote: LLM rows scored only over the alerts actually sent. A pilot "
          "row is not comparable with a full run — rerun this once the full "
          "condition has completed.")

if __name__ == "__main__":
    main()
