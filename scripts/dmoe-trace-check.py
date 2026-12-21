#!/usr/bin/env python3
"""Runtime check for the Dynamic MoE routing trace and profile seeding (patch 0127).

Two server runs on the same fixed workload, per docs/benchmark-protocol.md:

  1. cold   - TOSH_DMOE_TRACE_OUT writes the routing trace at shutdown
  2. seeded - TOSH_DMOE_PROFILE=<the cold trace> seeds the residency scores
  3. cold2  - a second cold run, as the variance control for the comparison

and compares what the engine's own logs say: the seed confirmation line, the
running residency stats, and the trace totals. Nothing here is a performance
claim - it verifies the mechanism works end to end on a configuration where
DMoE is viable.

The server runs with -lv 4 (TRACE): libllama INFO lines map to LOG_LEVEL_TRACE
and the default threshold (LOG_DEFAULT_LLAMA = INFO = 3) silently drops them,
which would hide the seed and residency confirmations.

    python3 scripts/dmoe-trace-check.py --model /path/to/moe.gguf \
        --env TOSH_AUTO=dmoe TOSH_AUTO_MIN_ARENA_MIB=300 --out /tmp/g5-check.json
"""
import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

# Routing-diverse workload: two rewrite-style prompts (long verbatim stretches),
# one open question, one code-style task. Short generations keep the marathon
# bounded; the trace counts every routing, not every token of answer.
WORKLOAD = [
    ("rewrite_a", "Below is a JSON service configuration. Reproduce it exactly, with two changes: rename every key \"timeout\" to \"deadline\", and change every value 30 to 45. Output only the JSON.\n\n{\n  \"service\": \"orders\",\n  \"timeout\": 30,\n  \"retries\": 3,\n  \"endpoints\": [\n    {\"name\": \"create\", \"timeout\": 30, \"path\": \"/orders\"},\n    {\"name\": \"status\", \"timeout\": 30, \"path\": \"/orders/:id\"},\n    {\"name\": \"cancel\", \"timeout\": 30, \"path\": \"/orders/:id/cancel\"}\n  ],\n  \"limits\": {\"concurrency\": 30, \"queue\": 100},\n  \"logging\": {\"level\": \"info\", \"timeout\": 30}\n}"),
    ("rewrite_b", "Below is a Markdown release-notes draft. Reproduce it exactly, with two changes: replace every occurrence of \"v1.2.3\" with \"v2.0.0\", and replace every \"- [ ]\" with \"- [x]\". Output only the Markdown.\n\n# v1.2.3 notes\n\n- [ ] Fix the parser for nested lists\n- [ ] Improve startup time by 30 ms\n- [ ] Update the v1.2.3 migration guide\n\n## v1.2.3 details\n\nThe v1.2.3 release fixes the following:\n\n- [ ] Server restarts now keep open connections\n- [ ] The v1.2.3 installer no longer asks for admin rights"),
    ("prose", "Explain, in three short paragraphs, why sunsets are red and why the same effect is stronger after volcanic eruptions."),
    ("code", "Write a Python function that merges two sorted integer lists into one sorted list without using the sorted() builtin, then explain its complexity in two sentences."),
]

RE_SEED = re.compile(r"seeded residency scores from (\S+) \((\d+) routings, (\d+) experts")
RE_STATS = re.compile(r"tosh_dmoe: graph (\d+) \| slots resident (\d+) pending (\d+) retiring (\d+) prefill (\d+) \| promotions (\d+) evictions (\d+) re-promotions (\d+) \| changed-slot hits (\d+), failed (\d+)")
RE_TRACE_LOG = re.compile(r"routing trace of (\d+) routings \(dropped (\d+)\) written to (\S+)")
RE_RESIDENCY = re.compile(r"dynamic residency, (\d+) slots per layer")


def chat(port, prompt, max_tokens, timeout=600):
    body = {"messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode())
    return resp, time.time() - t0


def wait_health(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2.0)
    return False


def read_trace(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        header = f.readline().split()
        rows = [list(map(int, line.split())) for line in f if line.strip()]
    if len(header) != 5 or header[0] != "tosh-dmoe-trace":
        return {"error": f"bad header: {header}"}
    total = sum(sum(r) for r in rows)
    nonzero = sum(1 for r in rows for c in r if c > 0)
    return {"layers": int(header[2]), "experts": int(header[3]),
            "header_total": int(header[4]), "matrix_total": total,
            "rows": len(rows), "nonzero_entries": nonzero}


def run(label, binary, model, port, base_env, extra_env, ctx, max_tokens,
        trace_out, load_timeout, lv=4):
    log_path = f"/tmp/dmoe-check-{label}.log"
    stderr_path = f"/tmp/dmoe-check-{label}.stderr"
    env = dict(os.environ)
    env.update(base_env)
    env.update(extra_env)
    if trace_out:
        env["TOSH_DMOE_TRACE_OUT"] = trace_out
        if os.path.exists(trace_out):
            os.remove(trace_out)
    cmd = [binary, "-m", model, "-ngl", "auto", "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(port), "--log-file", log_path,
           "-lv", str(lv)]
    print(f"[{label}] starting server (log {log_path}, stderr {stderr_path}) ...", flush=True)
    t0 = time.time()
    errf = open(stderr_path, "wb")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf, env=env)
    finally:
        errf.close()
    result = {"label": label, "cmd": cmd, "extra_env": extra_env}
    try:
        if not wait_health(port, load_timeout):
            result["error"] = "server did not become healthy"
            return result
        result["load_s"] = round(time.time() - t0, 1)
        print(f"[{label}] healthy after {result['load_s']}s; warmup ...", flush=True)
        chat(port, WORKLOAD[2][1], 32)
        requests = []
        for name, prompt in WORKLOAD:
            resp, wall = chat(port, prompt, max_tokens)
            usage = resp.get("usage", {})
            requests.append({"prompt": name, "wall_s": round(wall, 1),
                             "completion_tokens": usage.get("completion_tokens")})
            print(f"[{label}]   {name}: {usage.get('completion_tokens')} tok in {wall:.0f}s "
                  f"({(usage.get('completion_tokens') or 0)/max(wall,0.01):.1f} t/s)", flush=True)
        result["requests"] = requests
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    # The stats and trace-dump lines go to raw stderr (fprintf), the seed and
    # residency confirmations to the llama log (--log-file); search both.
    text = open(log_path, encoding="utf-8", errors="replace").read()
    text += "\n" + open(stderr_path, encoding="utf-8", errors="replace").read()
    result["log_path"] = log_path
    result["stderr_path"] = stderr_path
    result["seed_line"] = (m := RE_SEED.search(text)) and {"path": m.group(1),
                        "routings": int(m.group(2)), "experts": int(m.group(3))}
    stats = [{"graph": int(g), "resident": int(res), "promotions": int(promo),
              "evictions": int(evi), "hits": int(hits), "failed": int(fail)}
             for g, res, _p, _r, _pre, promo, evi, _re, hits, fail in RE_STATS.findall(text)]
    result["stats_lines"] = len(stats)
    result["first_stats"] = stats[0] if stats else None
    result["last_stats"] = stats[-1] if stats else None
    if stats:
        result["median_tps"] = round(statistics.median(
            r["completion_tokens"] / r["wall_s"] for r in requests
            if r.get("completion_tokens") and r["wall_s"] > 0), 2) if requests else None
    m = RE_TRACE_LOG.search(text)
    result["trace_log"] = m and {"routings": int(m.group(1)), "dropped": int(m.group(2)),
                                 "path": m.group(3)}
    result["residency_line"] = bool(RE_RESIDENCY.search(text))
    result["trace"] = read_trace(trace_out) if trace_out else None
    result["log_bytes"] = len(text)
    print(f"[{label}] done: residency={result['residency_line']} seed={bool(result['seed_line'])} "
          f"trace={result['trace'] and result['trace'].get('matrix_total')}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default="vendor/llama.cpp/build-static/bin/llama-server")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--load-timeout", type=int, default=1200)
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--lv", type=int, default=4,
                    help="server log verbosity; 4 (TRACE) makes the libllama INFO "
                         "confirmations visible (the default 3 hides them)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = {"GGML_SCHED_PREFETCH_EXPERTS": "1", "GGML_CPU_NO_REPACK": "1",
            "TOSH_DMOE_STATS": "1", "TOSH_DMOE_STATS_EVERY": "64"}
    for item in args.env:
        k, v = item.split("=", 1)
        base[k] = v

    model = os.path.abspath(os.path.expanduser(args.model))
    cold_trace = "/tmp/dmoe-check-cold.trace"
    seeded_trace = "/tmp/dmoe-check-seeded.trace"
    cold2_trace = "/tmp/dmoe-check-cold2.trace"

    record = {"protocol": "docs/benchmark-protocol.md", "purpose": "G5 phase-1 mechanism check",
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model": model, "ctx": args.ctx, "max_tokens": args.max_tokens, "lv": args.lv,
              "workload": [n for n, _ in WORKLOAD], "runs": []}

    print("== cold run (trace on) ==", flush=True)
    cold = run("cold", args.binary, model, args.port, base, {},
               args.ctx, args.max_tokens, cold_trace, args.load_timeout, args.lv)
    record["runs"].append(cold)
    if cold.get("error") or not cold.get("trace"):
        print("cold run failed to produce a trace; aborting before the seeded run")
        record["verdict"] = "cold run failed"
    else:
        print("== seeded run (profile on) ==", flush=True)
        seeded = run("seeded", args.binary, model, args.port + 1, base,
                     {"TOSH_DMOE_PROFILE": cold_trace},
                     args.ctx, args.max_tokens, seeded_trace, args.load_timeout, args.lv)
        record["runs"].append(seeded)
        print("== cold2 run (variance control) ==", flush=True)
        cold2 = run("cold2", args.binary, model, args.port + 2, base, {},
                    args.ctx, args.max_tokens, cold2_trace, args.load_timeout, args.lv)
        record["runs"].append(cold2)
        ok_seed_line = bool(seeded.get("seed_line"))
        ok_trace = bool(seeded.get("trace")) and seeded["trace"].get("matrix_total", 0) > 0
        record["verdict"] = {
            "seed_line_logged": ok_seed_line,
            "seeded_trace_written": ok_trace,
            "cold_trace_routings": cold["trace"]["matrix_total"],
            "seeded_trace_routings": seeded["trace"]["matrix_total"] if seeded.get("trace") else None,
            "cold_first_stats": cold.get("first_stats"),
            "seeded_first_stats": seeded.get("first_stats"),
            "cold2_first_stats": cold2.get("first_stats"),
        }
        print("verdict:", json.dumps(record["verdict"], indent=1))

    out = args.out or f"/tmp/dmoe-trace-check-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    print(f"record: {out}")
    v = record.get("verdict")
    return 0 if isinstance(v, dict) and v.get("seed_line_logged") else 1


if __name__ == "__main__":
    sys.exit(main())
