#!/usr/bin/env python3
"""Template-duplication evidence and a within-category holdout control.

Supervisor's point 4: grouping folds by CWE category removes template
siblings, but it also removes every training example of the class under
test, so the observed drop cannot be attributed to template leakage alone.

This script separates the two. It measures how near-duplicate the test
cases are, and it builds template clusters *inside* each category so a
fold assignment can hold out a template family while leaving same-class
training data in place.

  python src/similarity.py --bench BenchmarkJava \
      --truth BenchmarkJava/expectedresults-1.2.csv --outdir out
"""
import argparse, json, os, re, glob
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

LICENCE_END = re.compile(r"\*/\s*", re.S)
STR = re.compile(r'"(?:[^"\\]|\\.)*"')
NUM = re.compile(r"\b\d+\b")


def normalise(src: str, case: str) -> str:
    """Strip the parts that trivially differ between any two test cases.

    The licence header is identical everywhere, and the class name and
    servlet path carry the case number. Leaving them in would make every
    pair look similar for reasons that have nothing to do with structure;
    stripping them makes the similarity a claim about the code itself.
    """
    m = LICENCE_END.search(src)
    if m:
        src = src[m.end():]
    src = src.replace(case, "CASE")
    src = STR.sub('"S"', src)
    src = NUM.sub("N", src)
    return " ".join(src.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="OWASP Benchmark checkout")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--threshold", type=float, default=0.95,
                    help="cosine similarity at which two cases are one template")
    a = ap.parse_args()

    truth = {}
    with open(a.truth, newline="", encoding="utf-8") as f:
        for row in f:
            if row.startswith("#") or not row.strip():
                continue
            p = [x.strip() for x in row.split(",")]
            if len(p) < 4 or not p[0].startswith("BenchmarkTest"):
                continue
            truth[p[0]] = {"category": p[1], "real": p[2].lower() == "true",
                           "cwe": int(p[3])}

    files = sorted(glob.glob(os.path.join(
        a.bench, "src/main/java/org/owasp/benchmark/testcode/BenchmarkTest*.java")))
    cases, docs = [], []
    for fp in files:
        case = os.path.basename(fp)[:-5]
        if case not in truth:
            continue
        cases.append(case)
        docs.append(normalise(open(fp, encoding="utf-8", errors="replace").read(), case))
    print(f"{len(cases)} test cases read")

    # Character n-grams rather than words: they capture the shape of the
    # code, which is what a template shares, and are robust to identifier
    # renaming between siblings.
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5),
                        min_df=2, max_features=200_000,
                        sublinear_tf=True).fit_transform(docs)
    print(f"tf-idf matrix {X.shape}")

    cat = np.array([truth[c]["cwe"] for c in cases])
    out_rows, nn_all, nn_same, nn_diff = [], [], [], []
    clusters = np.full(len(cases), -1)
    next_id = 0

    for cwe in np.unique(cat):
        idx = np.flatnonzero(cat == cwe)
        S = cosine_similarity(X[idx])
        np.fill_diagonal(S, -1.0)

        # nearest neighbour inside the same category
        nn_in = S.max(axis=1)
        nn_same.extend(nn_in.tolist())

        # template clusters: connected components above the threshold
        A = csr_matrix(S >= a.threshold)
        n_comp, lab = connected_components(A, directed=False)
        clusters[idx] = lab + next_id
        next_id += n_comp
        print(f"  CWE-{cwe}: {len(idx)} cases -> {n_comp} template clusters, "
              f"median nearest-neighbour similarity {np.median(nn_in):.3f}")

        for j, i in enumerate(idx):
            out_rows.append({"test_case": cases[i], "cwe": int(cwe),
                             "cluster": int(lab[j] + next_id - n_comp),
                             "nn_same_cwe": float(nn_in[j])})

    # nearest neighbour anywhere, and in a different category, on a sample
    # (the full 2,740 x 2,740 dense matrix is avoidable and unnecessary)
    rng = np.random.default_rng(0)
    probe = rng.choice(len(cases), size=min(400, len(cases)), replace=False)
    S = cosine_similarity(X[probe], X)
    for r, i in enumerate(probe):
        row = S[r].copy(); row[i] = -1.0
        nn_all.append(float(row.max()))
        other = np.flatnonzero(cat != cat[i])
        nn_diff.append(float(row[other].max()))

    df = pd.DataFrame(out_rows)
    os.makedirs(a.outdir, exist_ok=True)
    cpath = os.path.join(a.outdir, "clusters.csv")
    df.to_csv(cpath, index=False)

    sizes = df.groupby("cluster").size()
    summary = {
        "threshold": a.threshold,
        "n_cases": len(cases),
        "n_clusters": int(df.cluster.nunique()),
        "clusters_per_cwe": df.groupby("cwe")["cluster"].nunique().to_dict(),
        "median_cluster_size": float(sizes.median()),
        "max_cluster_size": int(sizes.max()),
        "cases_in_multi_case_clusters": int(sizes[sizes > 1].sum()),
        "share_in_multi_case_clusters": float(sizes[sizes > 1].sum() / len(cases)),
        "nn_same_cwe_median": float(np.median(nn_same)),
        "nn_same_cwe_p90": float(np.percentile(nn_same, 90)),
        "nn_any_median": float(np.median(nn_all)),
        "nn_other_cwe_median": float(np.median(nn_diff)),
    }
    spath = os.path.join(a.outdir, "similarity.json")
    json.dump(summary, open(spath, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n-> {cpath}\n-> {spath}")


if __name__ == "__main__":
    main()
