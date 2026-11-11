# LLM-Assisted Triage of SAST Alerts

MSc dissertation pipeline. Ali Nadeem, Ulster University London, COM748.

**Research question.** To what extent can an LLM-assisted triage layer reduce
false-positive alerts from a static analyser without losing detection recall,
and how does it compare on accuracy and cost with a classical ML classifier?

## Setup

```bash
git clone https://github.com/OWASP-Benchmark/BenchmarkJava.git
python3 -m venv .venv && source .venv/bin/activate
pip install semgrep pandas scikit-learn lightgbm matplotlib
```

## Pipeline

```bash
./run_semgrep.sh ../BenchmarkJava                 # 1. generate alerts
python src/build_dataset.py \                     # 2. label them + B0 baseline
    --semgrep out/semgrep.json \
    --truth ../BenchmarkJava/expectedresults-1.2.csv \
    --outdir out
```

Outputs `out/alerts.csv` (one row per finding, labelled) and
`out/baseline_b0.json`.

## Sanity check

Published work using Semgrep CE on OWASP Benchmark v1.2 reports roughly
precision 0.70, recall 0.90, F1 0.78, FPR 0.42 for the unfiltered analyser.
If your B0 is far from that, the alignment or the ruleset is wrong — fix it
before going further.

## Ground truth

`expectedresults-1.2.csv`: 2,740 test cases, 1,415 genuinely vulnerable,
1,325 not, across 11 CWE classes. **Labels are file-level: there is no line
number.** Line-level localisation cannot be evaluated on this dataset without
deriving separate ground truth.

## Approaches compared

| ID | Approach | Status |
|----|----------|--------|
| B0 | Unfiltered Semgrep | baseline |
| B2 | Gradient-boosted classifier on cheap features | strong comparator |
| B3 | LLM, alert metadata only | |
| B4 | LLM, alert + surrounding code | |

Primary metric: false-positive reduction at 95% recall retention.
Cost and latency per alert are reported for every approach.

## Reproducibility

Record for every run: Semgrep version, ruleset, model name and version,
decoding parameters, random seeds. All result tables regenerate from
`make results`.
