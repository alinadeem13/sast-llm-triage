#!/usr/bin/env python3
"""Supervisor points 3, 6 and 8.

3. A matched workload row: the LLM at the same 95% retention the classifier
   is held to, instead of its own verdict against the classifier's 0.950.
6. The same comparison under strict CWE matching, for the LLM as well as
   the classifier, to see whether the ordering holds under both rules.
8. How the 300-alert Sonnet sample was drawn and what is in it.
"""
import json, sys
import numpy as np, pandas as pd

OUT = "out"
truth = {}
for row in open("/home/claude/bench/expectedresults-1.2.csv"):
    p = [x.strip() for x in row.split(",")]
    if len(p) < 4 or not p[0].startswith("BenchmarkTest"):
        continue
    truth[p[0]] = p[2].lower() == "true"

a = pd.read_csv(f"{OUT}/alerts.csv")
real_case = a["test_case"].map(truth).to_numpy()
lenient = a["cwe_match"].to_numpy().astype(bool)
strict = (a["expected_cwe"].to_numpy() == a["reported_cwe"].to_numpy())
print(f"CWE matching: lenient counts {lenient.sum()} alerts, strict {strict.sum()}; "
      f"{int((lenient != strict).sum())} alerts differ\n")


def case_scores(keep, counts):
    fl = set(a.loc[keep & counts, "test_case"])
    tp = sum(1 for c, r in truth.items() if r and c in fl)
    fp = sum(1 for c, r in truth.items() if not r and c in fl)
    fn = sum(1 for c, r in truth.items() if r and c not in fl)
    tn = sum(1 for c, r in truth.items() if not r and c not in fl)
    return (2 * tp / (2 * tp + fp + fn), fp / (fp + tn),
            tp / (tp + fp), tp / (tp + fn))


def alert_workload(keep, y):
    """What the reviewer actually faces: queue length and hit rate."""
    n = len(keep)
    kept = int(keep.sum())
    real_kept = int((keep & y).sum())
    return {"cut_pct": 100 * (n - kept) / n,
            "alerts_per_find": kept / real_kept if real_kept else float("nan"),
            "kept": kept, "real_kept": real_kept,
            "real_lost_pct": 100 * (y.sum() - real_kept) / y.sum()}


def xfit_keep(path):
    d = pd.read_csv(path)
    k = np.zeros(len(d), bool)
    for f in d["fold"].unique():
        te = (d["fold"] == f).to_numpy()
        k[te] = d.loc[te, "score"].to_numpy() >= np.quantile(
            d.loc[~te & (d.y == 1), "score"], 0.05)
    return k


h = pd.read_csv(f"{OUT}/llm_snippet_claude-haiku-4-5-20251001.csv")
hk = np.zeros(len(a), bool)
hk[h["idx"].astype(int)] = h["pred"].astype(int) == 1
conf = np.full(len(a), np.nan)
conf[h["idx"].astype(int)] = pd.to_numeric(h["confidence"], errors="coerce")

for rule, counts in (("lenient", lenient), ("strict", strict)):
    y = real_case & counts                       # actionable under this rule
    thr = np.nanquantile(conf[y], 0.05)          # keep 95% of actionable alerts
    hk95 = np.nan_to_num(conf, nan=-1) >= thr
    systems = {
        "B0 analyser": np.ones(len(a), bool),
        "B2 grouped by CWE": xfit_keep(f"{OUT}/b2_oof_scores_cwe.csv"),
        "B2 grouped by case": xfit_keep(f"{OUT}/b2_oof_scores_case.csv"),
        "LLM Haiku own verdict": hk,
        "LLM Haiku at 95% retention": hk95,
    }
    print(f"=== {rule} CWE matching — actionable alerts {int(y.sum())} of {len(a)} ===")
    print(f"{'system':<30}{'F1':>7}{'FPR':>8}{'cut %':>8}{'per find':>10}{'lost %':>8}")
    for name, keep in systems.items():
        f1, fpr, _, _ = case_scores(keep, counts)
        w = alert_workload(keep, y)
        print(f"{name:<30}{f1:>7.3f}{fpr:>8.3f}{w['cut_pct']:>8.1f}"
              f"{w['alerts_per_find']:>10.2f}{w['real_lost_pct']:>8.1f}")
    print()

# ---- point 8: what is in the Sonnet sample ---------------------------
s = pd.read_csv(f"{OUT}/llm_snippet_claude-sonnet-5-5.csv")
si = s["idx"].astype(int).to_numpy()
sub, full = a.iloc[si], a
print("=== 300-alert Sonnet sample against the full set ===")
print(f"{'':<14}{'sample':>10}{'full':>10}")
print(f"{'alerts':<14}{len(sub):>10}{len(full):>10}")
print(f"{'actionable %':<14}{100*sub.label_actionable.mean():>10.1f}{100*full.label_actionable.mean():>10.1f}")
print(f"{'unique cases':<14}{sub.test_case.nunique():>10}{full.test_case.nunique():>10}")
print("\nclass mix (% of alerts):")
cs, cf = sub.category.value_counts(normalize=True)*100, full.category.value_counts(normalize=True)*100
for c in cf.index:
    print(f"  {c:<14}{cs.get(c,0):>9.1f}{cf[c]:>10.1f}")
dup = len(si) - len(set(si))
print(f"\nduplicate idx in sample: {dup}  (sampling was without replacement)" if not dup
      else f"\nduplicate idx in sample: {dup}")
