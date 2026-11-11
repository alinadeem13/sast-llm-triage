#!/usr/bin/env python3
"""
Turn labelled Semgrep alerts into a feature table for the classical baseline (B2).

Features are limited to what a triage system could actually see at inference
time: the alert itself and the source file it points at. Nothing derived from
the benchmark's answer key is used as a feature.

Usage:
  python src/extract_features.py --alerts out/alerts.csv \
      --src BenchmarkJava/src/main/java/org/owasp/benchmark/testcode \
      --out out/features.csv
"""
import argparse, csv, os, re, sys
from collections import Counter

# Tokens a reviewer would actually look for. Grouped so the feature names
# stay interpretable in the dissertation's feature-importance discussion.
TOKENS = {
    # --- taint sources -------------------------------------------------
    "src_getparameter":   r"getParameter\s*\(",
    "src_getcookies":     r"getCookies\s*\(",
    "src_getheader":      r"getHeader\s*\(",
    "src_getquerystring": r"getQueryString\s*\(",
    # --- sanitisation / safe APIs --------------------------------------
    "san_esapi":          r"ESAPI\b",
    "san_encodefor":      r"encodeFor\w+\s*\(",
    "san_preparedstmt":   r"PreparedStatement\b",
    "san_setstring":      r"\.setString\s*\(",
    "san_escapehtml":     r"escapeHtml\w*\s*\(",
    "san_canonical":      r"getCanonicalPath\s*\(",
    "san_pattern":        r"Pattern\s*\.\s*(matches|compile)\s*\(",
    "san_securerandom":   r"SecureRandom\b",
    # --- dangerous sinks ------------------------------------------------
    "sink_createstmt":    r"createStatement\s*\(",
    "sink_executequery":  r"execute(Query|Update|Batch)?\s*\(",
    "sink_runtime":       r"Runtime\s*\.\s*getRuntime\s*\(",
    "sink_processbuilder":r"ProcessBuilder\b",
    "sink_fileinput":     r"FileInputStream\b",
    "sink_fileoutput":    r"FileOutputStream\b",
    "sink_writer_println":r"getWriter\s*\(\s*\)\s*\.\s*(println|print|write)",
    "sink_rd_include":    r"RequestDispatcher\b",
    # --- weak crypto / randomness ---------------------------------------
    "crypto_des":         r"\bDES\b|\bDESede\b",
    "crypto_md5":         r"\"MD5\"|\bMD5\b",
    "crypto_sha1":        r"\"SHA-?1\"",
    "crypto_sha256":      r"\"SHA-?256\"",
    "crypto_aes":         r"\bAES\b",
    "crypto_javarandom":  r"new\s+java\.util\.Random\s*\(|new\s+Random\s*\(",
    # --- structure -------------------------------------------------------
    "struct_switch":      r"\bswitch\s*\(",
    "struct_trycatch":    r"\bcatch\s*\(",
    "struct_hardcoded":   r'=\s*"[^"]{4,}"\s*;',
}
COMPILED = {k: re.compile(v) for k, v in TOKENS.items()}

def file_features(path):
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except OSError:
        return None
    lines = text.count("\n") + 1
    feats = {"f_loc": lines,
             "f_chars": len(text),
             "f_n_methods": len(re.findall(r"\b(public|private|protected)\s+\w[\w<>\[\]]*\s+\w+\s*\(", text)),
             "f_n_strings": text.count('"') // 2,
             "f_n_concat": len(re.findall(r'"\s*\+|\+\s*"', text))}
    for name, rx in COMPILED.items():
        feats[f"f_{name}"] = len(rx.findall(text))
    return feats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--src", required=True, help="testcode directory of BenchmarkJava")
    ap.add_argument("--out", default="out/features.csv")
    a = ap.parse_args()

    with open(a.alerts, newline="", encoding="utf-8") as f:
        alerts = list(csv.DictReader(f))
    if not alerts:
        sys.exit("no alerts found")

    # how many findings share a file, and how common each rule is overall
    per_file = Counter(r["test_case"] for r in alerts)
    rule_freq = Counter(r["rule_id"] for r in alerts)

    cache, rows, missing = {}, [], 0
    for r in alerts:
        tc = r["test_case"]
        if tc not in cache:
            cache[tc] = file_features(os.path.join(a.src, tc + ".java"))
        ff = cache[tc]
        if ff is None:
            missing += 1
            continue

        try:
            line = int(r.get("line") or 0)
            end  = int(r.get("end_line") or 0)
        except ValueError:
            line = end = 0

        row = {
            "test_case": tc,                       # group key, not a feature
            "y": int(r["label_actionable"]),       # target
            # ---- alert-level features ----
            "a_rule_id": r["rule_id"],
            "a_severity": r["severity"],
            "a_reported_cwe": (r["reported_cwe"].split(";")[0] or "0"),
            "a_n_cwes": len([c for c in r["reported_cwe"].split(";") if c]),
            "a_line": line,
            "a_span": max(0, end - line),
            "a_rel_pos": round(line / ff["f_loc"], 4) if ff["f_loc"] else 0.0,
            "a_msg_len": len(r.get("message", "")),
            "a_alerts_in_file": per_file[tc],
            "a_rule_freq": rule_freq[r["rule_id"]],
        }
        row.update(ff)
        rows.append(row)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    pos = sum(r["y"] for r in rows)
    print(f"rows          : {len(rows)}")
    print(f"features      : {len(rows[0]) - 2}")
    print(f"positives     : {pos} ({pos/len(rows):.1%})")
    print(f"source missing: {missing}")
    print(f"written       : {a.out}")

if __name__ == "__main__":
    main()
