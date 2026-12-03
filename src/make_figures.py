#!/usr/bin/env python3
"""
Figures for the IEEE paper, built from the pipeline's own outputs.

Designed for print: every series is distinguished by marker and line style as
well as colour, so the figures survive greyscale reproduction. The palette is
colour-vision-deficiency safe.

Usage:
  python src/make_figures.py --outdir out --figdir figures \
      --truth BenchmarkJava/expectedresults-1.2.csv
"""
import argparse, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CVD-safe, validated; distinguished further by marker and line style
C = {"b0": "#0072B2", "b2": "#009E73", "llm": "#D55E00", "alt": "#CC79A7"}
MK = {"b0": "s", "b2": "o", "llm": "^", "alt": "D"}
LS = {"b0": ":", "b2": "-", "llm": "--", "alt": "-."}
INK, MUTED = "#1a1a1a", "#6b6b6b"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e3e3e0", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1, W2 = 3.4, 7.0          # IEEE single- and double-column widths, inches

def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)

def load_truth(path):
    t = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0].lstrip().startswith("#"):
                continue
            t[r[0].strip()] = {"real": r[2].strip().lower() == "true",
                               "cwe": r[3].strip()}
    return t

def pr_sweep(scores, labels, cases, truth, points=60):
    """Precision and recall per test case as the alert threshold sweeps."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if labels.sum() == 0:
        return [], []
    qs = np.linspace(0.0, 0.999, points)
    out_p, out_r = [], []
    for q in qs:
        thr = np.quantile(scores[labels == 1], q)
        flagged = {c for c, k in zip(cases, scores >= thr) if k}
        tp = sum(1 for c, g in truth.items() if g["real"] and c in flagged)
        fp = sum(1 for c, g in truth.items() if not g["real"] and c in flagged)
        fn = sum(1 for c, g in truth.items() if g["real"] and c not in flagged)
        if tp + fp == 0 or tp + fn == 0:
            continue
        out_p.append(tp / (tp + fp)); out_r.append(tp / (tp + fn))
    return out_r, out_p

# ------------------------------------------------------------------ fig 1
def fig_pr(args, truth, llm_files):
    import pandas as pd
    # Both fold assignments are drawn. The gap between them is the paper's
    # central finding, so a figure showing only the case-grouped curve would
    # state the opposite of the result. They are the same method under two
    # protocols, so they share a hue and are separated by line style and marker.
    curves = [(args.b2_main, "grouped by case", LS["b2"], MK["b2"]),
              (args.b2_ood,  "grouped by CWE",  "--",     "v")]
    drawn = 0
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    for name, label, ls, mk in curves:
        b2p = os.path.join(args.outdir, name)
        if not os.path.exists(b2p):
            print(f"skip fig1 curve: {name} missing (rerun train_b2.py)")
            continue
        b2 = pd.read_csv(b2p)
        r, p = pr_sweep(b2["score"], b2["y"], list(b2["test_case"]), truth)
        ax.plot(r, p, color=C["b2"], ls=ls, lw=1.6, label=f"B2 {label}",
                marker=mk, markevery=12, ms=4)
        drawn += 1
    if not drawn:
        plt.close(fig); print("skip fig1: no B2 score files found"); return

    for path, key in zip(llm_files, ("llm", "alt")):
        with open(path, newline="", encoding="utf-8") as f:
            recs = [x for x in csv.DictReader(f) if x.get("parsed_ok") == "1"]
        if not recs:
            continue
        # Recall here is per test case over the whole benchmark, so a run that
        # covers only a sample of alerts cannot reach the recall range of a
        # full run and would be drawn off-axis, leaving a legend entry for a
        # curve the reader cannot see. Such runs are reported in the matched
        # subset table instead.
        covered = len({x["test_case"] for x in recs}) / max(len(truth), 1)
        if covered < 0.5:
            print(f"skip fig1 curve {os.path.basename(path)}: covers "
                  f"{covered:.0%} of test cases (subsample)")
            continue
        sc = [float(x["confidence"]) if x["pred"] == "1" else 1 - float(x["confidence"])
              for x in recs]
        r2, p2 = pr_sweep(sc, [int(x["y"]) for x in recs],
                          [x["test_case"] for x in recs], truth)
        # Both runs share the "snippet" condition, so the condition alone
        # produced two identical legend entries. Name them by model.
        stem = os.path.basename(path)[4:-4]
        name = stem.split("_", 1)[1] if "_" in stem else stem
        for drop in ("claude-", "-20251001"):
            name = name.replace(drop, "")
        ax.plot(r2, p2, color=C[key], ls=LS[key], lw=1.6,
                label=f"B4 LLM ({name})", marker=MK[key], markevery=12, ms=4)

    b0 = os.path.join(args.outdir, "baseline_b0.json")
    if os.path.exists(b0):
        d = json.load(open(b0, encoding="utf-8"))
        ax.plot(d["recall"], d["precision"], marker=MK["b0"], ms=7,
                color=C["b0"], ls="none", label="B0 unfiltered analyser")

    ax.set_xlabel("Recall (per test case)"); ax.set_ylabel("Precision")
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False, loc="lower left")
    tidy(ax)
    out = os.path.join(args.figdir, "fig1_precision_recall.png")
    fig.savefig(out); plt.close(fig); print("wrote", out)

# ------------------------------------------------------------------ fig 2
def fig_cost(args):
    cmp_path = os.path.join(args.outdir, f"comparison_{int(args.retention*100)}.json")
    if not os.path.exists(cmp_path):
        print("skip fig2: comparison json missing (run compare.py)")
        return
    rows = json.load(open(cmp_path, encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(W2, 2.8))

    pts = []
    for row in rows:
        name = (row["approach"].replace(" (unfiltered)", "")
                               .replace("Gradient boosting", "Grad. boost")
                               .replace("claude-", "").replace("-20251001", ""))
        cost = row.get("cost_per_1k") or 0.0
        key = "b0" if name.startswith("B0") else "b2" if name.startswith("B2") else "llm"
        pts.append((cost, row["fpr"], name, key))

    for cost, fpr, name, key in pts:
        ax.scatter(cost, fpr, s=46, color=C[key], marker=MK[key],
                   zorder=3, edgecolor="white", linewidth=0.8)

    # Place each label above or below its marker depending on what is already
    # occupying that space, so points at similar coordinates do not overprint.
    # Labels are stacked by their final position on the page, not by their
    # offset: two markers at different heights given different offsets can
    # still land on the same spot, which is how "B0 Semgrep" came to overprint
    # "B2 grad.boost [cwe]". Within each cost cluster the labels are spread
    # vertically with a fixed minimum gap and joined to their marker by a
    # leader, so proximity no longer decides legibility.
    fig.canvas.draw()
    xs_all = [p[0] for p in pts]
    span = (max(xs_all) - min(xs_all)) or 1.0
    order = sorted(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    clusters, cur = [], [order[0]]
    for i in order[1:]:
        if abs(pts[i][0] - pts[cur[-1]][0]) < 0.12 * span:
            cur.append(i)
        else:
            clusters.append(cur); cur = [i]
    clusters.append(cur)

    GAP = 13.0                      # points; a little over one line of 6.5pt text
    for cl in clusters:
        disp = [ax.transData.transform((pts[i][0], pts[i][1]))[1] for i in cl]
        want = [d + 7 for d in disp]
        for k in range(1, len(want)):          # push apart, preserving order
            want[k] = max(want[k], want[k - 1] + GAP)
        shift = (sum(d + 7 for d in disp) - sum(want)) / len(want)
        want = [w + shift for w in want]
        for i, d, w in zip(cl, disp, want):
            cost, fpr, name, key = pts[i]
            ax.annotate(name, (cost, fpr), textcoords="offset points",
                        xytext=(11, w - d), fontsize=6.5, color=INK,
                        annotation_clip=False, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5,
                                        shrinkA=1, shrinkB=3))

    # Limits follow the data; a hardcoded range silently clipped the larger model.
    xs = [p[0] for p in pts]
    pad = max(0.35, 0.08 * (max(xs) - min(xs)))
    ax.set_xlim(min(xs) - pad, max(xs) + pad * 3.2)
    ax.set_ylim(0, max(p[1] for p in pts) * 1.15)
    ax.set_xlabel("Inference cost (USD per 1,000 alerts)")
    ax.set_ylabel("False-positive rate")
    ax.annotate("better", xy=(0.08, 0.12), xycoords="axes fraction",
                fontsize=6.5, color=MUTED, style="italic")
    ax.annotate("", xy=(0.03, 0.05), xytext=(0.17, 0.17), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    tidy(ax)
    out = os.path.join(args.figdir, "fig2_cost_vs_fpr.png")
    fig.savefig(out); plt.close(fig); print("wrote", out)

# ------------------------------------------------------------------ fig 3
def fig_per_cwe(args, truth, llm_files):
    """F1 per CWE class, analyser vs each triage approach."""
    import pandas as pd
    alerts = pd.read_csv(os.path.join(args.outdir, "alerts.csv"))
    cwes = sorted({g["cwe"] for g in truth.values()}, key=lambda x: int(x))
    cwes = [c for c in cwes if sum(1 for g in truth.values() if g["cwe"] == c) >= 20]

    def f1_for(flagged, cwe):
        sub = {c: g for c, g in truth.items() if g["cwe"] == cwe}
        tp = sum(1 for c, g in sub.items() if g["real"] and c in flagged)
        fp = sum(1 for c, g in sub.items() if not g["real"] and c in flagged)
        fn = sum(1 for c, g in sub.items() if g["real"] and c not in flagged)
        if tp == 0: return 0.0
        p, r = tp / (tp + fp), tp / (tp + fn)
        return 2 * p * r / (p + r)

    series = {}
    series["B0 analyser"] = {c: f1_for(set(alerts["test_case"]), c) for c in cwes}

    b2p = os.path.join(args.outdir, args.b2_ood)
    if os.path.exists(b2p):
        b2 = pd.read_csv(b2p)
        thr = np.quantile(b2.loc[b2.y == 1, "score"], 1 - args.retention)
        fl = set(b2.loc[b2.score >= thr, "test_case"])
        series["B2 grad. boost"] = {c: f1_for(fl, c) for c in cwes}

    if llm_files:
        with open(llm_files[0], newline="", encoding="utf-8") as f:
            recs = [x for x in csv.DictReader(f) if x.get("parsed_ok") == "1"]
        fl = {x["test_case"] for x in recs if x["pred"] == "1"}
        series["B4 LLM"] = {c: f1_for(fl, c) for c in cwes}

    fig, ax = plt.subplots(figsize=(W2, 2.5))
    keys = list(series); n = len(keys)
    x = np.arange(len(cwes)); w = 0.8 / n
    hatches = ["", "///", "..."]
    for i, k in enumerate(keys):
        ck = "b0" if k.startswith("B0") else "b2" if k.startswith("B2") else "llm"
        ax.bar(x + i * w - 0.4 + w / 2, [series[k][c] for c in cwes], w * 0.9,
               label=k, color=C[ck], hatch=hatches[i % 3],
               edgecolor="white", linewidth=0.8)
    # Repeating "CWE-" on every tick ran the labels together once all eleven
    # classes were shown; the prefix moves to the axis label instead.
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in cwes], rotation=0)
    ax.set_xlabel("CWE class")
    ax.set_ylabel("F1"); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    tidy(ax)
    out = os.path.join(args.figdir, "fig3_per_cwe_f1.png")
    fig.savefig(out); plt.close(fig); print("wrote", out)

# ------------------------------------------------------------------ fig 4
def fig_conf(args, llm_files):
    """Accuracy against stated confidence, one panel per model.

    The previous version overlaid two translucent histograms, so the region
    where they met rendered in a blended colour belonging to neither series.
    Bars are now drawn side by side at each confidence level the model
    actually emits, which is a small discrete set rather than a continuum.
    """
    if not llm_files:
        print("skip fig4: no LLM output"); return

    panels = []
    for path in llm_files:
        with open(path, newline="", encoding="utf-8") as f:
            recs = [x for x in csv.DictReader(f) if x.get("parsed_ok") == "1"]
        recs = [x for x in recs if x["confidence"] not in ("", None)]
        if not recs:
            continue
        stem = os.path.basename(path)[4:-4]
        name = stem.split("_", 1)[1] if "_" in stem else stem
        for drop in ("claude-", "-20251001"):
            name = name.replace(drop, "")
        panels.append((name, recs))
    if not panels:
        print("skip fig4: no parsed confidences"); return

    fig, axes = plt.subplots(1, len(panels), figsize=(W2, 2.4), sharey=True,
                             squeeze=False)
    for ax, (name, recs) in zip(axes[0], panels):
        conf = np.array([float(x["confidence"]) for x in recs])
        correct = np.array([int(x["y"]) == int(x["pred"]) for x in recs])
        levels = np.unique(np.round(conf, 2))
        if len(levels) > 12:                       # bin only if truly continuous
            edges = np.linspace(conf.min(), conf.max(), 9)
            idx = np.clip(np.digitize(conf, edges) - 1, 0, len(edges) - 2)
            levels = np.round((edges[:-1] + edges[1:]) / 2, 2)
            at = [correct[idx == i] for i in range(len(levels))]
        else:
            at = [correct[np.round(conf, 2) == L] for L in levels]

        keep = [i for i, a in enumerate(at) if len(a)]
        levels = levels[keep]; at = [at[i] for i in keep]
        acc = np.array([a.mean() for a in at])
        n = np.array([len(a) for a in at])

        w = 0.8 * (np.diff(levels).min() if len(levels) > 1 else 0.08)
        ax.bar(levels, acc, w, color=C["b2"], edgecolor="white", linewidth=0.8,
               zorder=3, label="Observed accuracy")
        lim = [min(levels.min(), acc.min()) - 0.05, 1.02]
        ax.plot(lim, lim, color=MUTED, ls=":", lw=0.9, zorder=2,
                label="Perfect calibration")
        for L, a, c in zip(levels, acc, n):        # counts, so thin bars are read correctly
            ax.annotate(str(c), (L, a), textcoords="offset points",
                        xytext=(0, 2), ha="center", fontsize=5.5, color=MUTED)

        auc = float("nan")
        p, q = conf[correct], conf[~correct]
        if len(p) and len(q):
            import pandas as pd
            r = pd.Series(np.concatenate([p, q])).rank().values
            auc = (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q))
        ax.set_title(f"{name}  (AUC {auc:.3f})", fontsize=7.5)
        ax.set_xlabel("Stated confidence")
        ax.set_xlim(lim); ax.set_ylim(0, 1.05)
        tidy(ax)
    axes[0][0].set_ylabel("Fraction correct")
    # The bars fill the plot area at every x, so an in-axes legend would sit on
    # top of the data wherever it is placed. Put it below the panels.
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(args.figdir, "fig4_confidence.png")
    fig.savefig(out); plt.close(fig); print("wrote", out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--b2-main", default="b2_oof_scores.csv",
                    help="within-distribution (case-grouped) scores")
    ap.add_argument("--b2-ood", default="b2_oof_scores_cwe.csv",
                    help="held-out-by-CWE scores; used for the per-class figure")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--retention", type=float, default=0.95)
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    truth = load_truth(a.truth)
    llm_files = sorted(glob.glob(os.path.join(a.outdir, "llm_*.csv")))
    print(f"truth {len(truth)} cases · LLM files {len(llm_files)}")
    fig_pr(a, truth, llm_files)
    fig_cost(a)
    fig_per_cwe(a, truth, llm_files)
    fig_conf(a, llm_files)

if __name__ == "__main__":
    main()
