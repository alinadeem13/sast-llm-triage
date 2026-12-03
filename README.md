# Reducing false positives in SAST: classical and LLM-assisted triage

Code and derived data for the MSc dissertation *What Fold Assignment Hides:
Re-evaluating Classical and LLM-Assisted Triage of Static Analysis Alerts*
(Ali Nadeem, Ulster University, 2026).

The paper compares a gradient-boosted classifier against zero-shot LLM triage
on 2,163 Semgrep alerts over the OWASP Benchmark v1.2, and shows that the
comparison depends on how cross-validation folds are assigned.

## What is here

| Path | Contents |
| --- | --- |
| `src/build_dataset.py` | Aligns Semgrep output to benchmark ground truth |
| `src/extract_features.py` | 44 features per alert, no CWE-match leakage |
| `src/similarity.py` | Template-duplication evidence and cluster assignment |
| `src/train_b2.py` | Gradient-boosted classifier, four fold assignments |
| `src/llm_triage.py` | LLM triage runner with response caching |
| `src/compare.py` | Comparison tables |
| `src/stats.py` | Paired bootstrap over test cases |
| `src/error_analysis.py` | Per-class, calibration and agreement analysis |
| `src/extras.py` | Matched operating points and strict re-scoring |
| `src/make_figures.py` | The four figures in the paper |
| `out/alerts.csv` | Derived alert table, 2,163 rows |
| `out/clusters.csv` | Template cluster assignment per test case |

The OWASP Benchmark source and `expectedresults-1.2.csv` are **not**
redistributed here. Clone them from the project's own distribution:

    git clone https://github.com/OWASP-Benchmark/BenchmarkJava.git

## Reproducing the paper

With Python 3.12 and a virtual environment:

    pip install -r requirements.txt

    # 1. scan and label (lenient CWE matching is the default)
    python src/build_dataset.py --semgrep out/semgrep.json \
        --truth BenchmarkJava/expectedresults-1.2.csv --outdir out

    # 2. features
    python src/extract_features.py --outdir out

    # 3. template duplication and clusters
    python src/similarity.py --bench BenchmarkJava \
        --truth BenchmarkJava/expectedresults-1.2.csv --outdir out

    # 4. classifier, four fold assignments
    python src/train_b2.py --features out/features.csv --truth BenchmarkJava/expectedresults-1.2.csv --outdir out --group-by case
    python src/train_b2.py --features out/features.csv --truth BenchmarkJava/expectedresults-1.2.csv --outdir out --group-by cluster --clusters out/clusters.csv
    python src/train_b2.py --features out/features.csv --truth BenchmarkJava/expectedresults-1.2.csv --outdir out --group-by cwe
    python src/train_b2.py --features out/features.csv --truth BenchmarkJava/expectedresults-1.2.csv --outdir out --group-by cwe --label cwe_ablated \
        --drop-features f_n_strings,f_n_concat,f_struct_hardcoded

    # 5. LLM triage (needs ANTHROPIC_API_KEY in .env)
    python src/llm_triage.py --condition snippet --model claude-haiku-4-5-20251001 --outdir out
    python src/llm_triage.py --condition snippet --model claude-sonnet-5-5 --sample 300 --outdir out

    # 6. statistics, error analysis, figures
    python src/stats.py --alerts out/alerts.csv --truth BenchmarkJava/expectedresults-1.2.csv \
        --b2 case=out/b2_oof_scores_case.csv --b2 cluster=out/b2_oof_scores_cluster.csv \
        --b2 cwe=out/b2_oof_scores_cwe.csv \
        --llm haiku=out/llm_snippet_claude-haiku-4-5-20251001.csv --outdir out
    python src/extras.py
    python src/error_analysis.py --llm out/llm_snippet_claude-haiku-4-5-20251001.csv \
        --alerts out/alerts.csv --b2 out/b2_oof_scores_cwe.csv --outdir out --tag haiku
    python src/make_figures.py --outdir out --figdir figures \
        --truth BenchmarkJava/expectedresults-1.2.csv

## Notes on reproducibility

Fold assignment is seeded, so a given seed gives a given split; five seeds are
run and their spread is reported as a range, which is **not** a confidence
interval. Confidence intervals come from `stats.py`, which resamples test
cases rather than alerts, because alerts on one file are not independent.

The retention threshold is cross-fitted: for each fold it is taken from the
actionable alerts of the other folds. Selecting it once over all out-of-fold
predictions is worth 0.088 F1 under category grouping and 0.001 under case
grouping, so the distinction matters.

LLM verdicts are cached on a hash of model, prompt and condition. A re-run
against a populated cache reproduces the published verdicts exactly and costs
nothing; deleting the cache and re-running will give slightly different
verdicts, which is a property of the method rather than a defect.

## Cost

The full Haiku 4.5 run over 2,163 alerts cost $3.28 ($1.52 per thousand
alerts). The 300-alert Sonnet 5.5 run cost $1.59 ($5.30 per thousand).

## Licence

Code is released under the MIT Licence. The OWASP Benchmark is distributed
separately under its own terms and is not included here.
