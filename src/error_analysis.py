#!/usr/bin/env python3
"""Error analysis for LLM-assisted triage (supervisor point 7).

Answers: what did the triage layer wrongly suppress, what did it wrongly keep,
is its self-reported confidence informative, does it cite the right line, and
does it agree with the learned baseline.

Usage
-----
python src/error_analysis.py \
    --llm out/llm_snippet_claude-haiku-4-5-20251001.csv \
    --alerts out/alerts.csv \
    --b2 out/b2_oof_scores_cwe.csv \
    --outdir out --tag haiku_snippet
"""
import argparse, json, os
import numpy as np
import pandas as pd

RET = 0.95   # recall retention used for the B2 operating point, as in compare.py


def md_table(df, floatfmt="{:.3f}"):
    """Markdown table, so rows can be pasted straight into the paper."""
    def cell(v):
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return dict(
        tp=int(((y == 1) & (pred == 1)).sum()),   # real, kept        - correct
        fn=int(((y == 1) & (pred == 0)).sum()),   # real, suppressed  - DANGEROUS
        fp=int(((y == 0) & (pred == 1)).sum()),   # safe, kept        - noise left
        tn=int(((y == 0) & (pred == 0)).sum()),   # safe, suppressed  - the win
    )


def rates(c):
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    return dict(
        n=tp + fn + fp + tn,
        precision=tp / (tp + fp) if tp + fp else float("nan"),
        recall=tp / (tp + fn) if tp + fn else float("nan"),
        f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        fp_removed=tn / (tn + fp) if tn + fp else float("nan"),
        tp_lost=fn / (tp + fn) if tp + fn else float("nan"),
    )


def group_breakdown(df, by):
    """Confusion + rates per level of `by`, sorted by how much is at stake."""
    out = []
    for g, sub in df.groupby(by, dropna=False):
        c = confusion(sub["y"], sub["pred"])
        r = rates(c)
        out.append({by: g, "n": r["n"], "real": c["tp"] + c["fn"],
                    "safe": c["fp"] + c["tn"],
                    "fp_removed": r["fp_removed"], "tp_lost": r["tp_lost"],
                    "precision": r["precision"], "recall": r["recall"],
                    "f1": r["f1"]})
    return pd.DataFrame(out).sort_values("n", ascending=False).reset_index(drop=True)


def calibration(df, bins=(0.0, 0.5, 0.7, 0.85, 0.95, 1.01)):
    """Is the model's stated confidence worth anything?"""
    d = df.dropna(subset=["confidence"]).copy()
    if d.empty:
        return pd.DataFrame(), {}
    d["correct"] = (d["y"] == d["pred"]).astype(int)
    d["bin"] = pd.cut(d["confidence"], list(bins), right=False)
    tab = (d.groupby("bin", observed=True)
             .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                  mean_conf=("confidence", "mean"))
             .reset_index())
    tab["bin"] = tab["bin"].astype(str)
    tab["gap"] = tab["mean_conf"] - tab["accuracy"]      # >0 means overconfident
    summary = dict(
        mean_conf_when_right=float(d.loc[d.correct == 1, "confidence"].mean()),
        mean_conf_when_wrong=float(d.loc[d.correct == 0, "confidence"].mean()),
        overconfidence=float(d["confidence"].mean() - d["correct"].mean()),
    )
    # Does confidence rank correct above incorrect? AUC via rank statistic.
    pos = d.loc[d.correct == 1, "confidence"].values
    neg = d.loc[d.correct == 0, "confidence"].values
    if len(pos) and len(neg):
        ranks = pd.Series(np.concatenate([pos, neg])).rank().values
        summary["auc_conf_vs_correct"] = float(
            (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
            / (len(pos) * len(neg)))
    return tab, summary


def line_agreement(df, slack=3):
    """Does the cited line fall inside the alert's own span?

    OWASP Benchmark carries file-level ground truth only, so this cannot be
    scored against truth. It measures something narrower but still useful:
    whether the model is reasoning about the code the analyser flagged.
    """
    d = df.dropna(subset=["cited_line"]).copy()
    if d.empty:
        return {}
    lo = d["line"].astype(float)
    hi = d["end_line"].fillna(d["line"]).astype(float)
    cl = d["cited_line"].astype(float)
    inside = ((cl >= lo) & (cl <= hi))
    near = ((cl >= lo - slack) & (cl <= hi + slack))
    d["inside"] = inside.values
    out = dict(
        n_cited=int(len(d)),
        n_missing=int(df["cited_line"].isna().sum()),
        inside_span=float(inside.mean()),
        within_slack=float(near.mean()),
        median_abs_offset=float((cl - lo).abs().median()),
    )
    corr = d["y"] == d["pred"]
    if corr.any() and (~corr).any():
        out["inside_span_when_correct"] = float(d.loc[corr, "inside"].mean())
        out["inside_span_when_wrong"] = float(d.loc[~corr, "inside"].mean())
    return out


def b2_comparison(df):
    """Where the learned baseline and the LLM disagree, and who is right.

    B2 is thresholded on this subset at the same recall-retention target used
    elsewhere, so the two are compared at a comparable operating point rather
    than at B2's full-dataset threshold.
    """
    d = df.dropna(subset=["b2_score"]).copy()
    if d.empty or (d["y"] == 1).sum() == 0:
        return pd.DataFrame(), {}
    thr = float(np.quantile(d.loc[d.y == 1, "b2_score"], 1 - RET))
    d["b2_pred"] = (d["b2_score"] >= thr).astype(int)
    rows = []
    for (b2p, llmp), sub in d.groupby(["b2_pred", "pred"]):
        rows.append({"b2": "keep" if b2p else "drop",
                     "llm": "keep" if llmp else "drop",
                     "n": len(sub),
                     "real": int((sub["y"] == 1).sum()),
                     "safe": int((sub["y"] == 0).sum())})
    agree = pd.DataFrame(rows)
    both = confusion(d["y"], ((d.b2_pred == 1) & (d.pred == 1)).astype(int))
    either = confusion(d["y"], ((d.b2_pred == 1) | (d.pred == 1)).astype(int))
    summary = dict(
        b2_threshold=thr,
        agreement=float((d.b2_pred == d.pred).mean()),
        b2_alone=rates(confusion(d["y"], d["b2_pred"])),
        llm_alone=rates(confusion(d["y"], d["pred"])),
        intersection_keep=rates(both),     # stricter: both must keep
        union_keep=rates(either),          # safer: either keeps
    )
    return agree, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="llm_<condition>_<model>.csv")
    ap.add_argument("--alerts", default="out/alerts.csv")
    ap.add_argument("--b2", default="", help="b2_oof_scores_<tag>.csv (optional)")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--tag", default="llm")
    ap.add_argument("--n-examples", type=int, default=25)
    a = ap.parse_args()

    alerts = pd.read_csv(a.alerts)
    llm = pd.read_csv(a.llm)

    # B2 out-of-fold scores are written in alerts.csv row order, so they are
    # attached to the alert table before joining rather than afterwards. That
    # keeps the comparison available even when the LLM run predates --idx.
    if a.b2 and os.path.exists(a.b2):
        b2 = pd.read_csv(a.b2)
        if len(b2) != len(alerts):
            raise SystemExit(
                f"--b2 has {len(b2)} rows but --alerts has {len(alerts)}; "
                "they must come from the same build_dataset run.")
        if "test_case" in b2.columns and not (
                b2["test_case"].values == alerts["test_case"].values).all():
            raise SystemExit("--b2 row order does not match --alerts; refusing "
                             "to join on position.")
        alerts["b2_score"] = b2["score"].values

    # ---- join -----------------------------------------------------------
    # `idx` is the alert's row position in alerts.csv, assigned before the
    # sample was shuffled, so it is the only safe key. Without it, fall back
    # to (test_case, rule_id) and say so.
    keep_cols = ["category", "expected_cwe", "reported_cwe", "cwe_match",
                 "severity", "path", "line", "end_line", "message"]
    if "b2_score" in alerts.columns:
        keep_cols.append("b2_score")
    if "idx" in llm.columns:
        meta = alerts[keep_cols].copy()
        meta["idx"] = np.arange(len(alerts))
        df = llm.merge(meta, on="idx", how="left", validate="one_to_one")
        join = "idx (positional)"
    else:
        df = llm.merge(alerts[["test_case", "rule_id"] + keep_cols],
                       on=["test_case", "rule_id"], how="left")
        join = "(test_case, rule_id) - idx column absent"

    # The labels in the LLM run and in --alerts must come from the same
    # build_dataset invocation. Row counts and ordering are identical between
    # the strict and lenient CWE mappings, so only the labels reveal a mix-up,
    # and a mix-up here would silently corrupt every number below.
    MIX_UP_FRACTION = 0.01
    dropped = pd.DataFrame()
    if "label_actionable" in alerts.columns and "idx" in llm.columns:
        truth = alerts["label_actionable"].values[df["idx"].astype(int)]
        bad = pd.Series(truth).values != df["y"].values
        n_bad = int(bad.sum())
        if n_bad / max(len(df), 1) > MIX_UP_FRACTION:
            raise SystemExit(
                f"{n_bad} of {len(df)} labels ({n_bad / len(df):.1%}) in "
                f"{a.llm} disagree with {a.alerts}. That is too many to be "
                "incidental: rebuild the alerts file the triage was scored "
                "against, or rerun the triage.")
        if n_bad:
            dropped = df.loc[bad, ["test_case", "rule_id", "y"]].copy()
            dropped["label_in_alerts"] = pd.Series(truth).values[bad]
            df = df.loc[~bad].copy()
            print(f"note: {n_bad} alert(s) dropped - label differs from the triage run.")

    for c in ("confidence", "cited_line", "pred"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    n_total = len(df)
    unparsed = df[df["pred"].isna()]
    df = df.dropna(subset=["pred"]).copy()
    df["pred"] = df["pred"].astype(int)

    if "b2_score" not in df.columns:
        df["b2_score"] = np.nan

    # ---- analysis -------------------------------------------------------
    overall = confusion(df["y"], df["pred"])
    overall_r = rates(overall)
    by_cat = group_breakdown(df, "category")
    by_rule = group_breakdown(df, "rule_id")
    cal, cal_sum = calibration(df)
    lines = line_agreement(df)
    agree, b2_sum = b2_comparison(df)

    # Confidently wrong suppressions are the cases worth reading by hand.
    fn = df[(df.y == 1) & (df.pred == 0)].sort_values(
        "confidence", ascending=False, na_position="last")
    fp = df[(df.y == 0) & (df.pred == 1)].sort_values(
        "confidence", ascending=False, na_position="last")
    ex_cols = ["test_case", "category", "expected_cwe", "reported_cwe",
               "cwe_match", "rule_id", "confidence", "cited_line", "line",
               "path", "message"]
    ex_cols = [c for c in ex_cols if c in df.columns]
    examples = pd.concat([
        fn.head(a.n_examples).assign(error_type="false_negative_suppressed"),
        fp.head(a.n_examples).assign(error_type="false_positive_kept"),
    ])[["error_type"] + ex_cols]

    os.makedirs(a.outdir, exist_ok=True)
    ex_path = os.path.join(a.outdir, f"errors_{a.tag}.csv")
    examples.to_csv(ex_path, index=False)

    report = dict(
        inputs=dict(llm=a.llm, alerts=a.alerts, b2=a.b2 or None, join=join),
        counts=dict(alerts_in_run=n_total, parsed=len(df),
                    unparsed=int(len(unparsed))),
        overall=dict(**overall, **overall_r),
        calibration=cal_sum,
        line_citation=lines,
        b2_vs_llm=b2_sum,
    )
    if len(dropped):
        report["label_disagreements_dropped"] = dropped.to_dict("records")
    if len(unparsed):
        report["unparsed_by_category"] = (
            unparsed.groupby("category").size().to_dict())

    json_path = os.path.join(a.outdir, f"error_analysis_{a.tag}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # ---- markdown, for pasting -----------------------------------------
    md = [f"# Error analysis - {a.tag}", "",
          f"Join: {join}. {len(df)} of {n_total} alerts parsed"
          f"{f', {len(unparsed)} unparsed' if len(unparsed) else ''}.", "",
          "## Overall (alert level)", "",
          f"- real alerts kept (TP): {overall['tp']}",
          f"- real alerts suppressed (FN): {overall['fn']}  <- the harmful error",
          f"- safe alerts kept (FP): {overall['fp']}",
          f"- safe alerts suppressed (TN): {overall['tn']}",
          f"- precision {overall_r['precision']:.3f}, recall {overall_r['recall']:.3f},"
          f" F1 {overall_r['f1']:.3f}",
          f"- false positives removed: {overall_r['fp_removed']:.1%}"
          f" | real alerts lost: {overall_r['tp_lost']:.1%}", "",
          "## By CWE category", "", md_table(by_cat), "",
          "## By Semgrep rule", "", md_table(by_rule), ""]
    if not cal.empty:
        md += ["## Confidence calibration", "", md_table(cal), "",
               f"- mean confidence when right: {cal_sum['mean_conf_when_right']:.3f}",
               f"- mean confidence when wrong: {cal_sum['mean_conf_when_wrong']:.3f}",
               f"- overconfidence (mean conf - accuracy): {cal_sum['overconfidence']:+.3f}",
               f"- AUC of confidence against correctness: "
               f"{cal_sum.get('auc_conf_vs_correct', float('nan')):.3f}"
               f" (0.5 = confidence carries no information)", ""]
    if lines:
        md += ["## Cited line against the alert span", "",
               f"- cited a line in {lines['n_cited']} of {len(df)} verdicts",
               f"- inside the alert's own span: {lines['inside_span']:.1%}",
               f"- within 3 lines of it: {lines['within_slack']:.1%}"]
        if "inside_span_when_correct" in lines:
            md += [f"- inside span when the verdict was right: "
                   f"{lines['inside_span_when_correct']:.1%}; when wrong: "
                   f"{lines['inside_span_when_wrong']:.1%}"]
        md += ["", "Ground truth is file level, so this measures whether the model"
               " reasoned about the flagged code, not whether the line is the"
               " true defect site.", ""]
    if not agree.empty:
        md += ["## Learned baseline against LLM", "", md_table(agree), "",
               f"- the two agree on {b2_sum['agreement']:.1%} of this subset",
               f"- B2 alone: P {b2_sum['b2_alone']['precision']:.3f} /"
               f" R {b2_sum['b2_alone']['recall']:.3f} /"
               f" F1 {b2_sum['b2_alone']['f1']:.3f}",
               f"- LLM alone: P {b2_sum['llm_alone']['precision']:.3f} /"
               f" R {b2_sum['llm_alone']['recall']:.3f} /"
               f" F1 {b2_sum['llm_alone']['f1']:.3f}",
               f"- keep only if both keep: P {b2_sum['intersection_keep']['precision']:.3f} /"
               f" R {b2_sum['intersection_keep']['recall']:.3f} /"
               f" F1 {b2_sum['intersection_keep']['f1']:.3f}",
               f"- keep if either keeps: P {b2_sum['union_keep']['precision']:.3f} /"
               f" R {b2_sum['union_keep']['recall']:.3f} /"
               f" F1 {b2_sum['union_keep']['f1']:.3f}", ""]
    md += [f"## Cases to read by hand", "",
           f"Written to `{ex_path}`: the {a.n_examples} most confident wrong"
           " suppressions and the most confident wrong retentions.", ""]

    md_path = os.path.join(a.outdir, f"error_analysis_{a.tag}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md))

    print("\n".join(md))
    print(f"\n-> {json_path}\n-> {md_path}\n-> {ex_path}")


if __name__ == "__main__":
    main()
