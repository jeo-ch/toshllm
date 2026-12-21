#!/usr/bin/env python3
"""Interleaved A/B for the bounded admission calibration (patch 0128, TOSH_DMOE_CALIB).

Per docs/benchmark-protocol.md: same-day contrast, one fresh server per round
(restart between arms), interleaved rounds (off, on, off, on, ...), the engine
log as the timing source (print_timing lines), and the greedy output recorded
for the correctness gate.

Unlike the ngram A/B, exact output identity is not the gate here: DMoE
residency depends on policy-thread timing, and GPU-resident vs host-computed
experts are not bit-identical across backends, so even two "off" rounds can
diverge at some token. The harness therefore measures a baseline (off vs off)
and compares the on-vs-off divergence against it. A speed effect is only
credited to the calibration if its divergence stays inside the inherent
run-to-run band; anything beyond gets flagged for investigation.

The prompts mirror scripts/dmoe-trace-check.py (kept in sync by hand, the
same way ngram-ab.py keeps its own set).

    python3 scripts/dmoe-calib-ab.py --model /path/to/moe.gguf \
        --env TOSH_AUTO=dmoe --env TOSH_AUTO_MIN_ARENA_MIB=300 \
        --rounds 3 --out /tmp/calib-ab.json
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

# mirrors scripts/dmoe-trace-check.py WORKLOAD
WORKLOAD = [
    ("rewrite_a", "Below is a JSON service configuration. Reproduce it exactly, with two changes: rename every key \"timeout\" to \"deadline\", and change every value 30 to 45. Output only the JSON.\n\n{\n  \"service\": \"orders\",\n  \"timeout\": 30,\n  \"retries\": 3,\n  \"endpoints\": [\n    {\"name\": \"create\", \"timeout\": 30, \"path\": \"/orders\"},\n    {\"name\": \"status\", \"timeout\": 30, \"path\": \"/orders/:id\"},\n    {\"name\": \"cancel\", \"timeout\": 30, \"path\": \"/orders/:id/cancel\"}\n  ],\n  \"limits\": {\"concurrency\": 30, \"queue\": 100},\n  \"logging\": {\"level\": \"info\", \"timeout\": 30}\n}"),
    ("rewrite_b", "Below is a Markdown release-notes draft. Reproduce it exactly, with two changes: replace every occurrence of \"v1.2.3\" with \"v2.0.0\", and replace every \"- [ ]\" with \"- [x]\". Output only the Markdown.\n\n# v1.2.3 notes\n\n- [ ] Fix the parser for nested lists\n- [ ] Improve startup time by 30 ms\n- [ ] Update the v1.2.3 migration guide\n\n## v1.2.3 details\n\nThe v1.2.3 release fixes the following:\n\n- [ ] Server restarts now keep open connections\n- [ ] The v1.2.3 installer no longer asks for admin rights"),
    ("prose", "Explain, in three short paragraphs, why sunsets are red and why the same effect is stronger after volcanic eruptions."),
    ("code", "Write a Python function that merges two sorted integer lists into one sorted list without using the sorted() builtin, then explain its complexity in two sentences."),
]

RE_PP = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens\s*\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second")
RE_TG = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens\s*\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second")
RE_CALIB = re.compile(r"tosh_dmoe: calib: admit ([\d.]+) -> ([\d.]+) \((.+)\)")
RE_CALIB_FROZEN = re.compile(r"tosh_dmoe: calib: frozen after (\d+) changes at admit ([\d.]+)")
RE_CALIB_SUMMARY = re.compile(r"tosh_dmoe: calib: (\d+) changes, admit ended at ([\d.]+)")
RE_HITRATE = re.compile(r"jobs \d+, routed \d+, host \d+, hit rate ([\d.]+)%")
RE_USES_PER_PROMO = re.compile(r"uses per promotion \(evicted \+ live\) ([\d.]+)")
RE_PER_GRAPH = re.compile(r"per graph: promotions ([\d.]+), evictions ([\d.]+)")
RE_STATS = re.compile(r"tosh_dmoe: graph (\d+) \| slots resident (\d+) pending (\d+) retiring (\d+) prefill (\d+) \| promotions (\d+) evictions (\d+)")


def chat(port, prompt, max_tokens, timeout=900):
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


def first_diff(a, b):
    """Character position where two completions first differ, or None if identical."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run_round(label, binary, model, port, env, ctx, max_tokens, load_timeout):
    log_path = f"/tmp/calib-ab-{label}.log"
    stderr_path = f"/tmp/calib-ab-{label}.stderr"
    cmd = [binary, "-m", model, "-ngl", "auto", "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(port), "--log-file", log_path,
           "-lv", "4"]
    print(f"[{label}] starting server (log {log_path}) ...", flush=True)
    t0 = time.time()
    result = {"label": label, "cmd": cmd}
    with open(stderr_path, "wb") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf, env=env)
        try:
            if not wait_health(port, load_timeout):
                result["error"] = "server did not become healthy"
                return result
            result["load_s"] = round(time.time() - t0, 1)
            chat(port, WORKLOAD[2][1], 32)  # warmup, discarded
            results = []
            for name, prompt in WORKLOAD:
                resp, wall = chat(port, prompt, max_tokens)
                usage = resp.get("usage", {})
                content = resp["choices"][0]["message"]["content"]
                results.append({"prompt": name, "wall_s": round(wall, 1),
                                "completion_tokens": usage.get("completion_tokens"),
                                "content": content})
                print(f"[{label}]   {name}: {usage.get('completion_tokens')} tok in {wall:.0f}s", flush=True)
            result["results"] = results
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    log_text = open(log_path, encoding="utf-8", errors="replace").read()
    err_text = open(stderr_path, encoding="utf-8", errors="replace").read()
    # the engine log is the timing source: pair print_timing lines with requests in order.
    # the warmup request emits its own pair first - drop it when the counts line up.
    pps = [(float(ms), int(n), float(t)) for ms, n, t in RE_PP.findall(log_text)]
    tgs = [(float(ms), int(n), float(t)) for ms, n, t in RE_TG.findall(log_text)]
    if len(pps) == len(result.get("results", [])) + 1:
        pps = pps[1:]
    if len(tgs) == len(result.get("results", [])) + 1:
        tgs = tgs[1:]
    for i, res in enumerate(result.get("results", [])):
        if i < len(pps):
            res["pp_ms"], res["pp_tokens"], res["pp_tps"] = pps[i]
        if i < len(tgs):
            res["tg_ms"], res["tg_tokens"], res["tg_tps"] = tgs[i]
    result["calib_changes"] = [{"to": float(b), "why": w} for a, b, w in RE_CALIB.findall(err_text)]
    m = RE_CALIB_FROZEN.search(err_text)
    result["calib_frozen"] = bool(m)
    m = RE_CALIB_SUMMARY.search(err_text)
    result["calib_summary"] = m and {"changes": int(m.group(1)), "admit_end": float(m.group(2))}
    m = RE_HITRATE.search(err_text)
    result["hit_rate_pct"] = float(m.group(1)) if m else None
    m = RE_USES_PER_PROMO.search(err_text)
    result["uses_per_promotion"] = float(m.group(1)) if m else None
    m = RE_PER_GRAPH.search(err_text)
    result["promotions_per_graph"] = float(m.group(1)) if m else None
    result["stats_lines"] = len(RE_STATS.findall(err_text))
    tgs_list = [r["tg_tps"] for r in result.get("results", []) if r.get("tg_tps")]
    result["median_tps"] = round(statistics.median(tgs_list), 2) if tgs_list else None
    print(f"[{label}] done: median {result['median_tps']} t/s, hit {result['hit_rate_pct']}%, "
          f"calib {len(result['calib_changes'])} changes", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default="vendor/llama.cpp/build-static/bin/llama-server")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8520)
    ap.add_argument("--load-timeout", type=int, default=1200)
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = {"GGML_SCHED_PREFETCH_EXPERTS": "1", "GGML_CPU_NO_REPACK": "1",
            "TOSH_DMOE_STATS": "1", "TOSH_DMOE_STATS_EVERY": "64"}
    for item in args.env:
        k, v = item.split("=", 1)
        base[k] = v
    arms = {"off": dict(base), "on": {**base, "TOSH_DMOE_CALIB": "1"}}

    model = os.path.abspath(os.path.expanduser(args.model))
    record = {"protocol": "docs/benchmark-protocol.md",
              "purpose": "G1-P2 bounded admission calibration A/B",
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model": model, "ctx": args.ctx, "max_tokens": args.max_tokens,
              "rounds": args.rounds, "workload": [n for n, _ in WORKLOAD],
              "interleaving": "off,on per round; fresh server per round", "runs": []}

    for r in range(args.rounds):
        for arm in ("off", "on"):
            label = f"r{r+1}-{arm}"
            env = dict(arms[arm])
            rec = run_round(label, args.binary, model, args.port, env,
                            args.ctx, args.max_tokens, args.load_timeout)
            rec["round"], rec["arm"] = r + 1, arm
            record["runs"].append(rec)
            args.port += 1

    # correctness gate: divergence of the on arm against the inherent off-vs-off band
    by_prompt = {}
    for rec in record["runs"]:
        for res in rec.get("results", []):
            by_prompt.setdefault(res["prompt"], {"off": [], "on": []})[rec["arm"]].append(
                {"round": rec["round"], "content": res["content"]})
    gate = {}
    for name, per in by_prompt.items():
        off, on = per["off"], per["on"]
        base_diffs = [first_diff(a["content"], b["content"])
                      for i, a in enumerate(off) for b in off[i+1:]]
        on_diffs = [first_diff(o["content"], s["content"])
                    for o in off for s in on]
        base_min = min((d for d in base_diffs if d is not None), default=None)
        on_min = min((d for d in on_diffs if d is not None), default=None)
        identical_off = all(d is None for d in base_diffs)
        beyond = on_min is not None and (identical_off or on_min < (base_min if base_min is not None else 0))
        gate[name] = {"off_off_first_diff": base_diffs, "on_off_first_diff": on_diffs,
                      "off_arm_all_identical": identical_off, "beyond_baseline": beyond}
        print(f"[gate] {name}: off-vs-off {base_diffs}, on-vs-off {on_diffs}"
              f"{'  <-- BEYOND BASELINE' if beyond else ''}", flush=True)
    record["output_gate"] = gate
    record["gate_verdict"] = "within inherent band" if not any(
        g["beyond_baseline"] for g in gate.values()) else "DIVERGES BEYOND BASELINE - investigate"

    # speed summary: median tg per arm per prompt, and the arm medians
    summary = {}
    for arm in ("off", "on"):
        per_prompt = {}
        for name, per in by_prompt.items():
            recs = [r for r in record["runs"] if r["arm"] == arm]
            tps = [next((x["tg_tps"] for x in r.get("results", []) if x["prompt"] == name
                         and x.get("tg_tps")), None) for r in recs]
            tps = [t for t in tps if t]
            if tps:
                per_prompt[name] = round(statistics.median(tps), 2)
        all_tps = [r["median_tps"] for r in record["runs"] if r["arm"] == arm and r.get("median_tps")]
        summary[arm] = {"per_prompt_median_tps": per_prompt,
                        "run_median_tps": round(statistics.median(all_tps), 2) if all_tps else None}
    record["speed_summary"] = summary
    print("\n== speed (engine-log tg, median tok/s) ==")
    for arm, s in summary.items():
        print(f"  {arm}: {s['per_prompt_median_tps']}  run-median {s['run_median_tps']}")
    print("gate verdict:", record["gate_verdict"])

    # calibration behavior of the on arm
    on_runs = [r for r in record["runs"] if r["arm"] == "on"]
    record["calib_behavior"] = [{"round": r["round"], "changes": len(r.get("calib_changes", [])),
                                 "frozen": r.get("calib_frozen"),
                                 "summary": r.get("calib_summary"),
                                 "hit_rate_pct": r.get("hit_rate_pct"),
                                 "uses_per_promotion": r.get("uses_per_promotion")}
                                for r in on_runs]
    print("calib behavior (on arm):", json.dumps(record["calib_behavior"], indent=1))

    out = args.out or f"/tmp/calib-ab-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    print(f"record: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
