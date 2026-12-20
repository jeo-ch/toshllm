#!/usr/bin/env python3
"""Protocol A/B for speculative-decoding parameters (docs/benchmark-protocol.md).

Starts a fresh llama-server per arm (model reload, fresh graphs), discards a
warmup request, sends a fixed prompt set, and takes its timing from the server's
own log lines - generation throughput is completion tokens over the engine's
eval time, so the number does not depend on how a run counts "eval". Greedy
output is compared across arms before any speed claim: a switch that changes
the answer is reported, not averaged. Arms run in interleaved rounds
(forward, then reversed) so drift cancels.

    python3 scripts/ngram-ab.py --model ~/Downloads/modles/Qwen3-VL-2B-Instruct-Q8_0.gguf
    python3 scripts/ngram-ab.py --model M.gguf --binary B --rounds 2 --out results.json

Records the five elements the protocol demands: hardware, engine version,
full parameters, run counts and the workload definition.
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

# A rewrite-style prompt: the answer copies most of the prompt, which is the
# workload ngram lookup drafts from. Two documents keep it from being one string.
REWRITE_A = """Below is a JSON service configuration. Reproduce it exactly, with two changes: rename every key "timeout" to "deadline", and change every value 30 to 45. Output only the JSON, no commentary.

{
  "service": "orders",
  "timeout": 30,
  "retries": 3,
  "endpoints": [
    {"name": "create", "timeout": 30, "path": "/orders"},
    {"name": "status", "timeout": 30, "path": "/orders/:id"},
    {"name": "cancel", "timeout": 30, "path": "/orders/:id/cancel"}
  ],
  "limits": {"concurrency": 30, "queue": 100},
  "logging": {"level": "info", "timeout": 30}
}"""

REWRITE_B = """Below is a Markdown release-notes draft. Reproduce it exactly, with two changes: replace every occurrence of "v1.2.3" with "v2.0.0", and replace every "- [ ]" checkbox with "- [x]". Output only the Markdown, no commentary.

# v1.2.3 notes

- [ ] Fix the parser for nested lists
- [ ] Improve startup time by 30 ms
- [ ] Update the v1.2.3 migration guide

## v1.2.3 details

The v1.2.3 release fixes the following:

- [ ] Server restarts now keep open connections
- [ ] The v1.2.3 installer no longer asks for admin rights

Migrate from v1.2.3 by running the usual update command."""

# An open question whose answer is new text: ngram lookup finds little here,
# so this arm shows what the switch costs when it cannot help.
PROSE_PROMPT = """Explain, in three short paragraphs, why sunsets are red and why the same effect is stronger after volcanic eruptions. Do not quote any source text."""

PROMPTS = [("rewrite_a", REWRITE_A), ("rewrite_b", REWRITE_B), ("prose", PROSE_PROMPT)]

ARMS = {
    "baseline": [],
    "ngram-default": ["--spec-type", "ngram-simple"],
    "ngram-m8": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "8"],
    "ngram-m16": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "16"],
    "ngram-n16-m16": ["--spec-type", "ngram-simple",
                      "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "16"],
    "ngram-n24-m16": ["--spec-type", "ngram-simple",
                      "--spec-ngram-simple-size-n", "24", "--spec-ngram-simple-size-m", "16"],
}
ARM_ORDER = ["baseline", "ngram-default", "ngram-m8", "ngram-m16",
             "ngram-n16-m16", "ngram-n24-m16"]

# This build prints "eval time = X ms / N tokens"; older ones print "/ N runs".
# The lookbehind keeps "prompt eval time" lines out of the eval match.
RE_PP = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
RE_EVAL = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)")
RE_TOTAL = re.compile(r"total time =\s*([\d.]+) ms /\s*(\d+) tokens")


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def chat(port, prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False}
    t0 = time.time()
    resp = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body)
    wall = time.time() - t0
    content = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    return content, usage, wall


def parse_log(path):
    """The engine log, in request order: (pp_ms, pp_tokens, eval_ms, eval_runs, total_ms)."""
    text = open(path, encoding="utf-8", errors="replace").read()
    pp = [(float(m.group(1)), int(m.group(2))) for m in RE_PP.finditer(text)]
    ev = [(float(m.group(1)), int(m.group(2))) for m in RE_EVAL.finditer(text)]
    to = [(float(m.group(1)), int(m.group(2))) for m in RE_TOTAL.finditer(text)]
    return pp, ev, to


def run_arm(binary, model, port, log_path, arm_args, ctx, max_tokens, warmup, extra_env=None, ngl="99"):
    cmd = [binary, "-m", model, "-ngl", ngl, "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(port), "--log-file", log_path] + arm_args
    env = dict(os.environ)
    for item in extra_env or []:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        if not wait_health(port, warmup["load_timeout"]):
            raise RuntimeError(f"server did not become healthy on port {port}")
        if warmup["prompt"]:
            chat(port, warmup["prompt"], 48)  # discarded: graphs and caches warm
        results = []
        for name, prompt in PROMPTS:
            content, usage, wall = chat(port, prompt, max_tokens)
            results.append({"prompt": name, "content": content, "usage": usage, "wall_s": wall})
        return results, cmd
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def machine_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(),
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        info["model"] = subprocess.run(["sysctl", "-n", "hw.model"],
                                       capture_output=True, text=True, timeout=5).stdout.strip()
        info["ram_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                                  capture_output=True, text=True,
                                                  timeout=5).stdout.strip()) / 2**30, 1)
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default="vendor/llama.cpp/build-static/bin/llama-server")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--port-base", type=int, default=8300)
    ap.add_argument("--load-timeout", type=int, default=300)
    ap.add_argument("--arms", default=",".join(ARM_ORDER))
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment for every server run (repeatable), e.g. TOSH_AUTO=dmoe")
    ap.add_argument("--ngl", default="99",
                    help="layers on GPU: 99 for dense fits, auto for planned MoE runs")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip() in ARMS]
    if not arms:
        sys.exit("no known arms selected")

    version = subprocess.run([args.binary, "--version"], capture_output=True, text=True).stdout.strip()
    model_path = os.path.abspath(os.path.expanduser(args.model))
    model_size = os.path.getsize(model_path)
    warmup = {"prompt": PROMPTS[0][1], "load_timeout": args.load_timeout}

    record = {"protocol": "docs/benchmark-protocol.md", "machine": machine_info(),
              "engine_version": version, "model": model_path, "model_bytes": model_size,
              "max_tokens": args.max_tokens, "ctx": args.ctx, "rounds": args.rounds,
              "ngl": args.ngl, "extra_env": args.env,
              "prompts": [n for n, _ in PROMPTS], "arms": {a: ARMS[a] for a in arms},
              "runs": []}

    sequence = []
    for r in range(args.rounds):
        # interleaved rounds: forward, then reversed, so drift cancels
        seq = arms if r % 2 == 0 else list(reversed(arms))
        sequence += [(r, a) for a in seq]

    for round_id, arm in sequence:
        port = args.port_base + len(record["runs"])
        log_path = f"/tmp/ngram-ab-{arm}-{round_id}.log"
        print(f"[round {round_id}] {arm}: starting server (port {port}) ...", flush=True)
        t0 = time.time()
        results, cmd = run_arm(args.binary, model_path, port, log_path, ARMS[arm],
                               args.ctx, args.max_tokens, warmup, args.env, args.ngl)
        pp, ev, to = parse_log(log_path)
        # the warmup request printed its own timing triples first; the measured
        # ones are the last len(results) of each list
        pp = pp[-len(results):]
        ev = ev[-len(results):]
        to = to[-len(results):]
        for i, res in enumerate(results):
            if i < len(pp) and i < len(ev):
                res["pp_ms"], res["pp_tokens"] = pp[i]
                res["eval_ms"], res["eval_runs"] = ev[i]
                comp = res["usage"].get("completion_tokens")
                res["tg_tps"] = round(comp / (res["eval_ms"] / 1000.0), 2) if comp and res["eval_ms"] > 0 else None
                res["pp_tps"] = round(res["pp_tokens"] / (res["pp_ms"] / 1000.0), 2) if res["pp_ms"] > 0 else None
            if i < len(to):
                res["total_ms"] = to[i][0]
        record["runs"].append({"round": round_id, "arm": arm, "cmd": cmd,
                               "startup_s": round(time.time() - t0, 1), "results": results})
        for res in results:
            print(f"  {res['prompt']}: tg={res.get('tg_tps')} t/s  pp={res.get('pp_tps')} t/s  "
                  f"completion={res['usage'].get('completion_tokens')}", flush=True)

    # correctness gate: greedy text must not change with the switch
    findings = []
    by_prompt = {}
    for run in record["runs"]:
        for res in run["results"]:
            by_prompt.setdefault(res["prompt"], {})[run["arm"]] = res["content"]
    for prompt_name, per_arm in by_prompt.items():
        base = per_arm.get(arms[0])
        if base is None:
            continue
        for arm, content in per_arm.items():
            if arm == arms[0] or content == base:
                continue
            idx = next((i for i, (a, b) in enumerate(zip(base, content)) if a != b),
                       min(len(base), len(content)))
            findings.append(f"{prompt_name}: {arm} differs from {arms[0]} at char {idx}")
    record["output_differences"] = findings
    if findings:
        print("\nOUTPUT DIFFERENCES (spec changed the greedy text - investigate before trusting speed):")
        for f in findings:
            print("  " + f)

    # summary table: median tg per arm per prompt
    print("\n== median generation tok/s per arm (all rounds) ==")
    summary = {}
    for arm in arms:
        row = {}
        for prompt_name, _ in PROMPTS:
            vals = [r["tg_tps"] for run in record["runs"] if run["arm"] == arm
                    for r in run["results"] if r["prompt"] == prompt_name and r.get("tg_tps")]
            row[prompt_name] = round(statistics.median(vals), 2) if vals else None
        summary[arm] = row
        print(f"  {arm:16s} " + "  ".join(f"{k}={v}" for k, v in row.items()))
    record["summary_median_tg"] = summary

    out = args.out or f"/tmp/ngram-ab-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    print(f"\nfull record: {out}")


if __name__ == "__main__":
    main()
