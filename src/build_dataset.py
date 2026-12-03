#!/usr/bin/env python3
"""
Align Semgrep findings to OWASP Benchmark ground truth and emit a labelled
alert dataset plus the unfiltered-analyser baseline (B0).

Usage:
    python src/build_dataset.py --semgrep out/semgrep.json \
                                --truth  bench/expectedresults-1.2.csv \
                                --outdir out
"""
import argparse, csv, json, re, sys
from collections import defaultdict

TEST_RE = re.compile(r"(BenchmarkTest\d{5})")
CWE_RE  = re.compile(r"CWE[-_ ]?(\d+)", re.I)

# CWEs Semgrep may report that should count as a hit for the benchmark's CWE.
# Start permissive, tighten once you have seen the real confusion pairs.
CWE_EQUIV = {
    78:  {78, 77},        # OS command injection
    89:  {89, 564},       # SQL injection
    327: {327, 326, 328},  # weak crypto / weak hash
    328: {328, 327, 326},
    330: {330, 338},      # weak randomness
    22:  {22, 23, 36},    # path traversal
}

def equiv(expected: int, mapping: str = "lenient") -> set:
    """Which reported CWEs count as a hit for the expected one.

    strict  : only the exact CWE.
    lenient : the exact CWE plus closely related classes (CWE_EQUIV).

    The choice shifts every label in the dataset, so results are reported
    under both to show how much rests on it.
    """
    if mapping == "strict":
        return {expected}
    return CWE_EQUIV.get(expected, {expected})

def load_truth(path):
    truth = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].lstrip().startswith("#"):
                continue
            name, category, real, cwe = row[0].strip(), row[1].strip(), row[2].strip(), row[3].strip()
            truth[name] = {"category": category,
                           "real": real.lower() == "true",
                           "cwe": int(cwe)}
    return truth

def cwes_of(finding):
    """Pull every CWE number out of a Semgrep finding's metadata."""
    meta = finding.get("extra", {}).get("metadata", {}) or {}
    raw = meta.get("cwe", [])
    if isinstance(raw, str):
        raw = [raw]
    nums = set()
    for item in raw:
        nums.update(int(m) for m in CWE_RE.findall(str(item)))
    return nums

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semgrep", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--mapping", choices=["lenient", "strict"], default="lenient",
                    help="how a reported CWE is matched to the expected one; "
                         "run both and report the difference")
    a = ap.parse_args()

    truth = load_truth(a.truth)
    with open(a.semgrep, encoding="utf-8") as f:
        sg = json.load(f)
    findings = sg.get("results", [])

    alerts, unmapped = [], 0
    # per test case: did Semgrep report a CWE-matching finding?
    reported = defaultdict(bool)

    for fd in findings:
        m = TEST_RE.search(fd.get("path", ""))
        if not m:
            unmapped += 1
            continue
        name = m.group(1)
        gt = truth.get(name)
        if gt is None:
            unmapped += 1
            continue

        found = cwes_of(fd)
        matches = bool(found & equiv(gt["cwe"], a.mapping))
        if matches:
            reported[name] = True

        alerts.append({
            "test_case":    name,
            "category":     gt["category"],
            "expected_cwe": gt["cwe"],
            "reported_cwe": ";".join(str(c) for c in sorted(found)) or "",
            "cwe_match":    int(matches),
            "rule_id":      fd.get("check_id", ""),
            "severity":     fd.get("extra", {}).get("severity", ""),
            "path":         fd.get("path", ""),
            "line":         fd.get("start", {}).get("line", ""),
            "end_line":     fd.get("end", {}).get("line", ""),
            "message":      (fd.get("extra", {}).get("message", "") or "").replace("\n", " ")[:500],
            # the triage label: a CWE-matching alert on a genuinely vulnerable
            # case is actionable; anything else the analyser raised is not.
            "label_actionable": int(matches and gt["real"]),
        })

    # ---- B0: unfiltered analyser, scored per test case ----
    tp = sum(1 for n, g in truth.items() if g["real"] and reported[n])
    fp = sum(1 for n, g in truth.items() if not g["real"] and reported[n])
    fn = sum(1 for n, g in truth.items() if g["real"] and not reported[n])
    tn = sum(1 for n, g in truth.items() if not g["real"] and not reported[n])

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec  = tp / (tp + fn) if tp + fn else 0.0
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr  = fp / (fp + tn) if fp + tn else 0.0

    import os
    os.makedirs(a.outdir, exist_ok=True)

    alerts_path = os.path.join(a.outdir, "alerts.csv")
    with open(alerts_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(alerts[0].keys()) if alerts else ["test_case"])
        w.writeheader(); w.writerows(alerts)

    b0 = {"approach": "B0_unfiltered_semgrep", "cwe_mapping": a.mapping,
          "tp": tp, "fp": fp, "fn": fn, "tn": tn,
          "precision": round(prec, 4), "recall": round(rec, 4),
          "f1": round(f1, 4), "fpr": round(fpr, 4),
          "youden_j": round(rec - fpr, 4),
          "alerts_total": len(alerts),
          "test_cases": len(truth),
          "unmapped_findings": unmapped}
    with open(os.path.join(a.outdir, "baseline_b0.json"), "w", encoding="utf-8") as f:
        json.dump(b0, f, indent=2)

    print(f"cwe mapping    : {a.mapping}")
    print(f"alerts written : {len(alerts)}  -> {alerts_path}")
    print(f"unmapped       : {unmapped}")
    print()
    print("B0 — unfiltered Semgrep (per test case)")
    for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "youden_j"):
        print(f"  {k:<10} {b0[k]}")

if __name__ == "__main__":
    main()
