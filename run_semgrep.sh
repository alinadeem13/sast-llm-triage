#!/usr/bin/env bash
# Run Semgrep over the OWASP Benchmark Java test cases.
# Usage: ./run_semgrep.sh /path/to/BenchmarkJava
set -euo pipefail
BENCH="${1:?usage: ./run_semgrep.sh /path/to/BenchmarkJava}"
SRC="$BENCH/src/main/java/org/owasp/benchmark/testcode"
mkdir -p out

[ -d "$SRC" ] || { echo "testcode dir not found: $SRC"; exit 1; }
echo "test case files: $(ls "$SRC"/*.java 2>/dev/null | wc -l)"

# --config auto needs a login; p/java is the free registry ruleset.
# Record the versions: they belong in the dissertation's reproducibility section.
semgrep --version | tee out/semgrep_version.txt

time semgrep scan \
  --config p/java \
  --config p/security-audit \
  --json \
  --no-git-ignore \
  --timeout 60 \
  --output out/semgrep.json \
  "$SRC"

echo "findings: $(python3 -c 'import json;print(len(json.load(open("out/semgrep.json"))["results"]))')"
