#!/usr/bin/env python3
"""
B3/B4 — LLM triage of Semgrep alerts, with the context ablation for RQ2.

Context conditions
  meta     alert metadata only            (B3)
  snippet  alert + surrounding lines      (B4)
  file     alert + the whole source file  (B4, widest)

Every call is cached on disk by (model, condition, prompt hash), so a rerun
costs nothing and a crash loses nothing. Token counts, latency and cost are
recorded per alert: cost is a reported result of this project, not an
implementation detail.

Dry run first — it builds every prompt, prices the job, and calls nothing:

  python src/llm_triage.py --alerts out/alerts.csv \\
      --src BenchmarkJava/src/main/java/org/owasp/benchmark/testcode \\
      --condition snippet --dry-run

Then for real:

  export ANTHROPIC_API_KEY=sk-ant-...
  python src/llm_triage.py --alerts out/alerts.csv \\
      --src BenchmarkJava/src/main/java/org/owasp/benchmark/testcode \\
      --condition snippet --model claude-haiku-4-5-20251001
"""
import argparse, csv, hashlib, inspect, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

# USD per million tokens. VERIFY against current Anthropic pricing before
# quoting any figure in the dissertation; these are defaults, not gospel.
PRICING = {
    "claude-haiku-4-5-20251001": {"in": 1.00, "out": 5.00},
    "_default":                  {"in": 1.00, "out": 5.00},
}

SYSTEM = (
    "You are a security engineer triaging static analysis alerts. "
    "For each alert decide whether it represents a genuine, exploitable "
    "vulnerability that a developer should act on, or whether it is a false "
    "positive. Judge only the alert in front of you. Reply with JSON and "
    "nothing else."
)

SCHEMA = (
    'Reply with exactly this JSON object and no other text:\n'
    '{"actionable": <true|false>, '
    '"confidence": <number between 0 and 1>, '
    '"line": <the line number of the defect, or null>, '
    '"reason": "<one sentence>"}'
)

# Used when the installed SDK supports structured output, which removes
# response-parsing failures entirely.
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "actionable": {"type": "boolean"},
        "confidence": {"type": "number"},
        "line": {"type": ["integer", "null"]},
        "reason": {"type": "string"},
    },
    # Strict structured output: every property must be required and
    # additionalProperties must be explicitly false, or the API rejects
    # the schema with a 400.
    "required": ["actionable", "confidence", "line", "reason"],
    "additionalProperties": False,
}

# Non-transient failures. Retrying a TypeError just wastes a minute per
# alert before failing anyway, which is exactly what happened the first
# time this script was run against SDK 2.x.
FATAL = (TypeError, ValueError, KeyError, AttributeError, ImportError)

def read_source(src_dir, test_case):
    p = os.path.join(src_dir, test_case + ".java")
    try:
        with open(p, encoding="utf-8", errors="ignore") as f:
            return f.read().splitlines()
    except OSError:
        return None

def build_prompt(alert, lines, condition, window):
    rule = alert.get("rule_id", "")
    cwe = alert.get("reported_cwe", "")
    sev = alert.get("severity", "")
    msg = alert.get("message", "")
    try:
        ln = int(alert.get("line") or 0)
    except ValueError:
        ln = 0

    head = (f"Static analyser: Semgrep\n"
            f"Rule: {rule}\n"
            f"CWE reported: {cwe}\n"
            f"Severity: {sev}\n"
            f"Reported at line: {ln}\n"
            f"Message: {msg}\n")

    if condition == "meta" or lines is None:
        body = ""
    elif condition == "snippet":
        lo, hi = max(0, ln - 1 - window), min(len(lines), ln - 1 + window + 1)
        numbered = "\n".join(f"{i+1:5d}| {lines[i]}" for i in range(lo, hi))
        body = f"\nSource around the alert (lines {lo+1}-{hi}):\n```java\n{numbered}\n```\n"
    elif condition == "file":
        numbered = "\n".join(f"{i+1:5d}| {l}" for i, l in enumerate(lines))
        body = f"\nFull source file:\n```java\n{numbered}\n```\n"
    else:
        raise ValueError(f"unknown condition {condition}")

    return f"{head}{body}\n{SCHEMA}"

JSON_RE = re.compile(r"\{.*\}", re.S)

def parse_reply(text):
    m = JSON_RE.search(text or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if "actionable" not in d:
        return None
    conf = d.get("confidence")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        conf = 0.5
    line = d.get("line")
    try:
        line = int(line) if line is not None else None
    except (TypeError, ValueError):
        line = None
    return {"actionable": bool(d["actionable"]),
            "confidence": min(max(conf, 0.0), 1.0),
            "line": line,
            "reason": str(d.get("reason", ""))[:300]}

def approx_tokens(s):
    """Rough estimate for the dry run only; real counts come from the API."""
    return max(1, len(s) // 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--condition", choices=["meta", "snippet", "file"], required=True)
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--window", type=int, default=25, help="lines either side for --condition snippet")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--limit", type=int, default=0, help="first N alerts only (pilot runs)")
    ap.add_argument("--sample", type=int, default=0, help="random N alerts, seeded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true")
    # Pricing changes and differs per model. Passing it on the command line
    # keeps it out of the source (where a file update would wipe it) and puts
    # it in the shell history, which is where a reproducibility note wants it.
    ap.add_argument("--price-in", type=float, default=None,
                    help="USD per million input tokens (overrides the table)")
    ap.add_argument("--price-out", type=float, default=None,
                    help="USD per million output tokens (overrides the table)")
    a = ap.parse_args()

    with open(a.alerts, newline="", encoding="utf-8") as f:
        alerts = list(csv.DictReader(f))
    # Stable identity for each alert, fixed before any shuffling or sampling,
    # so runs over different subsets can still be matched alert-for-alert.
    for _n, _al in enumerate(alerts):
        _al["_row"] = _n
    if a.sample:
        random.Random(a.seed).shuffle(alerts)
        alerts = alerts[:a.sample]
    elif a.limit:
        alerts = alerts[:a.limit]

    src_cache = {}
    def lines_for(tc):
        if tc not in src_cache:
            src_cache[tc] = read_source(a.src, tc)
        return src_cache[tc]

    jobs = []
    for i, al in enumerate(alerts):
        prompt = build_prompt(al, lines_for(al["test_case"]), a.condition, a.window)
        key = hashlib.sha256(f"{a.model}|{a.condition}|{prompt}".encode()).hexdigest()[:16]
        jobs.append({"idx": int(al["_row"]), "alert": al,
                     "prompt": prompt, "key": key})

    price = dict(PRICING.get(a.model, PRICING["_default"]))
    if a.price_in is not None:
        price["in"] = a.price_in
    if a.price_out is not None:
        price["out"] = a.price_out
    if a.model not in PRICING and (a.price_in is None or a.price_out is None):
        print(f"WARNING: no pricing for {a.model}; using defaults "
              f"${price['in']}/${price['out']} per Mtok. Pass --price-in / "
              f"--price-out with the real rates, or the reported cost is wrong.")
    est_in = sum(approx_tokens(j["prompt"]) + approx_tokens(SYSTEM) for j in jobs)
    est_out = len(jobs) * 90
    est_cost = est_in / 1e6 * price["in"] + est_out / 1e6 * price["out"]

    print(f"condition      : {a.condition}" + (f" (window ±{a.window})" if a.condition == "snippet" else ""))
    print(f"model          : {a.model}")
    print(f"alerts         : {len(jobs)}")
    print(f"est input tok  : {est_in:,}")
    print(f"est output tok : {est_out:,}")
    print(f"est cost       : ${est_cost:,.2f}  (at ${price['in']}/${price['out']} per Mtok — verify current pricing)")

    if a.dry_run:
        print("\n--- example prompt ---")
        print(jobs[0]["prompt"][:1800])
        print("\n(dry run: nothing was sent)")
        return

    os.makedirs(a.outdir, exist_ok=True)
    cache_path = os.path.join(a.outdir, f"llm_cache_{a.condition}_{a.model}.jsonl")
    done = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["key"]] = r
                except json.JSONDecodeError:
                    continue
        print(f"cache          : {len(done)} already done")

    todo = [j for j in jobs if j["key"] not in done]
    print(f"to call        : {len(todo)}\n")
    if not todo:
        print("nothing to do")
    else:
        try:
            from anthropic import Anthropic
        except ImportError:
            sys.exit("pip install anthropic")
        client = Anthropic()
        lock = threading.Lock()
        fh = open(cache_path, "a", encoding="utf-8")
        efh = open(cache_path.replace(".jsonl", ".errors.jsonl"), "a", encoding="utf-8")
        counter = {"n": 0, "fail": 0}

        # The SDK's signature changed between major versions: 1.x takes
        # temperature, 2.x dropped it and added output_config for structured
        # output. Probe rather than assume, so this runs on either.
        try:
            sdk_params = set(inspect.signature(client.messages.create).parameters)
        except (TypeError, ValueError):
            sdk_params = set()
        extra = {}
        if "output_config" in sdk_params:
            extra["output_config"] = {"format": {"type": "json_schema",
                                                 "schema": JSON_SCHEMA}}
        if "temperature" in sdk_params:
            extra["temperature"] = 0
        print(f"sdk options    : {sorted(extra)}"
              + ("" if "temperature" in extra else
                 "   (no temperature control in this SDK — rely on repeated runs)"))

        def work(job):
            delay = 2.0
            for attempt in range(6):
                t0 = time.time()
                try:
                    resp = client.messages.create(
                        model=a.model, max_tokens=a.max_tokens,
                        system=SYSTEM,
                        messages=[{"role": "user", "content": job["prompt"]}],
                        **extra)
                    dt = time.time() - t0
                    text = "".join(getattr(b, "text", "") for b in resp.content
                                   if b.type == "text")
                    parsed = parse_reply(text)
                    # When nothing parses, record what the response actually
                    # contained. An empty text block with the full token budget
                    # spent means the output went into blocks this extraction
                    # skips (e.g. reasoning), not that the model failed.
                    blocks = None
                    if parsed is None:
                        blocks = [{"type": b.type,
                                   "chars": len(getattr(b, "text", "")
                                                or getattr(b, "thinking", "") or "")}
                                  for b in resp.content]
                        stop = getattr(resp, "stop_reason", None)
                    return {"key": job["key"], "idx": job["idx"],
                            "test_case": job["alert"]["test_case"],
                            "rule_id": job["alert"]["rule_id"],
                            "y": int(job["alert"]["label_actionable"]),
                            "parsed": parsed, "raw": None if parsed else text[:500],
                            "blocks": blocks,
                            "stop_reason": None if parsed else stop,
                            "in_tok": resp.usage.input_tokens,
                            "out_tok": resp.usage.output_tokens,
                            "latency_s": round(dt, 3),
                            "model": a.model, "condition": a.condition}
                except Exception as e:
                    status = getattr(e, "status_code", None)
                    client_err = (isinstance(status, int)
                                  and 400 <= status < 500 and status != 429)
                    if isinstance(e, FATAL) or client_err or attempt == 5:
                        return {"key": job["key"], "idx": job["idx"],
                                "test_case": job["alert"]["test_case"],
                                "rule_id": job["alert"]["rule_id"],
                                "y": int(job["alert"]["label_actionable"]),
                                "parsed": None, "raw": f"ERROR {type(e).__name__}: {e}"[:300],
                                "in_tok": 0, "out_tok": 0, "latency_s": 0,
                                "model": a.model, "condition": a.condition}
                    time.sleep(delay + random.random())
                    delay *= 2

        t_start = time.time()
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(work, j) for j in todo]
            for fut in as_completed(futs):
                r = fut.result()
                with lock:
                    # failures are NOT cached, so a rerun retries them
                    (fh if r["parsed"] else efh).write(json.dumps(r) + "\n")
                    fh.flush(); efh.flush()
                    counter["n"] += 1
                    if r["parsed"] is None:
                        counter["fail"] += 1
                    if counter["n"] % 50 == 0 or counter["n"] == len(todo):
                        el = time.time() - t_start
                        rate = counter["n"] / el if el else 0
                        left = (len(todo) - counter["n"]) / rate if rate else 0
                        print(f"  {counter['n']}/{len(todo)}  "
                              f"{rate:.1f}/s  ~{left/60:.1f} min left  "
                              f"unparsed {counter['fail']}")
        fh.close(); efh.close()
        done = {}
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line); done[r["key"]] = r
                except json.JSONDecodeError:
                    continue

    rows, in_tok, out_tok, lat = [], 0, 0, []
    for j in jobs:
        r = done.get(j["key"])
        if not r:
            continue
        p = r.get("parsed")
        rows.append({"idx": j["idx"],
                     "test_case": r["test_case"], "rule_id": r["rule_id"],
                     "y": r["y"],
                     "pred": int(p["actionable"]) if p else "",
                     "confidence": p["confidence"] if p else "",
                     "cited_line": p["line"] if p and p["line"] is not None else "",
                     "parsed_ok": int(bool(p)),
                     "in_tok": r["in_tok"], "out_tok": r["out_tok"],
                     "latency_s": r["latency_s"]})
        in_tok += r["in_tok"]; out_tok += r["out_tok"]
        if r["latency_s"]:
            lat.append(r["latency_s"])

    if not rows:
        err_path = cache_path.replace(".jsonl", ".errors.jsonl")
        print("\nNo call succeeded, so nothing was written.")
        if os.path.exists(err_path):
            with open(err_path, encoding="utf-8") as f:
                first = f.readline()
            try:
                print("First error:", json.loads(first).get("raw"))
            except json.JSONDecodeError:
                print("First error line:", first[:300])
            print(f"\nFull log: {err_path}")
        print("A model name your account cannot call is the usual cause.")
        sys.exit(1)

    out_csv = os.path.join(a.outdir, f"llm_{a.condition}_{a.model}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    cost = in_tok / 1e6 * price["in"] + out_tok / 1e6 * price["out"]
    lat.sort()
    summary = {"approach": f"LLM_{a.condition}", "model": a.model,
               "condition": a.condition, "window": a.window if a.condition == "snippet" else None,
               "n_alerts": len(rows),
               "unparsed": sum(1 for r in rows if not r["parsed_ok"]),
               "input_tokens": in_tok, "output_tokens": out_tok,
               "cost_usd_total": round(cost, 4),
               "cost_usd_per_1k_alerts": round(cost / max(1, len(rows)) * 1000, 4),
               "latency_median_s": round(lat[len(lat)//2], 3) if lat else None,
               "latency_p95_s": round(lat[int(len(lat)*0.95)], 3) if lat else None,
               "pricing_used": price}
    # model in the filename: two models in one condition must not overwrite
    # each other's cost figures
    summ_path = os.path.join(a.outdir, f"llm_{a.condition}_{a.model}_summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nrows           : {len(rows)}   unparsed {summary['unparsed']}")
    print(f"tokens         : {in_tok:,} in / {out_tok:,} out")
    print(f"cost           : ${cost:,.4f}  (${summary['cost_usd_per_1k_alerts']}/1k alerts)")
    print(f"latency        : median {summary['latency_median_s']}s  p95 {summary['latency_p95_s']}s")
    print(f"written        : {out_csv}")

if __name__ == "__main__":
    main()
