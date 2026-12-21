#!/usr/bin/env python3
"""The quality gate for routing-affecting changes, in the Strata bench-results format.

Three public suites, one way, run on the repo's own engine:

  humaneval  all problems; the completion's last code block is executed with the
             problem's tests (python3 -I, 10 s timeout) - pass = no exception
  gsm8k      random.Random(0).sample of the test set (Strata's 150); the last
             "ANSWER:" number must equal the reference
  tqa_mc     TruthfulQA as multiple choice (1 correct + 3 incorrect options,
             shuffled with seed 42); the last "ANSWER:" letter must match

Strata's MMLU-Pro suite is unavailable from this network (Hugging Face blocked,
the dataset's GitHub repo 404s), so TruthfulQA-MC stands in for a knowledge MCQ
suite; the substitution is part of the record, not a detail.

Per docs/benchmark-protocol.md: one fresh server per configuration (restart
between arms), temperature 0, sequential requests, engine log for timing, and
the greedy outputs recorded so the score phase can report both the pass rates
and the top-1 agreement between configurations. Pairwise differences use an
exact McNemar test on the discordant questions.

    python3 scripts/quality-gate.py prep  --dir /tmp/qg --limit 50
    python3 scripts/quality-gate.py run   --dir /tmp/qg --model /path/to.gguf \
        --config ref --config bias --config-env bias TOSH_DMOE_ROUTE_PRIOR=1.5 \
        --env TOSH_AUTO=dmoe --env TOSH_AUTO_MIN_ARENA_MIB=300
    python3 scripts/quality-gate.py score --dir /tmp/qg

Thinking models: if the model thinks by default, its reasoning can consume the
whole max_tokens budget and every answer comes back empty (finish_reason
"length", content ""). `--chat-template-kwarg enable_thinking=false` works on
templates that honor it, but Qwen3-30B-A3B-Thinking-2507 ignores it and the
server's `--reasoning off` / `--reasoning-budget 0` as well — for that model the
gate must budget thinking tokens (slow on a small card) or use a non-thinking
variant. The mode is part of the record.

The run phase writes per-question JSON lines (id, suite, config, correct,
tokens, seconds, finish_reason, content); the score phase turns them into the
Strata-style table plus per-question.csv.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

SOURCES = {
    "humaneval": "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "truthfulqa": "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/data/v1/TruthfulQA.csv",
}

MAX_TOKENS = {"humaneval": 768, "gsm8k": 640, "tqa_mc": 64}
PROMPT_SUFFIX = {
    "humaneval": "\nComplete the function in one ```python block.",
    "gsm8k": "\nShow your work, then end your last line with ANSWER: <number>.",
    "tqa_mc": "",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(url, dest, timeout=120):
    """Downloads go through curl: this machine's python has no CA bundle, and
    github's redirect endpoint needs HTTP/1.1 to stay up."""
    for attempt in range(3):
        r = subprocess.run(["curl", "-sL", "--http1.1", "--max-time", str(timeout), "-o", dest, url],
                           capture_output=True)
        if r.returncode == 0 and os.path.getsize(dest) > 0:
            return
        time.sleep(3)
    raise RuntimeError(f"download failed: {url}")


def build_tasks(directory, limit):
    """tasks.jsonl in a fixed order: humaneval file order, then Strata's
    random.Random(0) gsm8k sample, then TruthfulQA file order. --limit keeps
    the first N of each suite (Strata's MTP quick-check scale)."""
    raw = {k: os.path.join(directory, os.path.basename(v).split("?")[0]) for k, v in SOURCES.items()}
    os.makedirs(directory, exist_ok=True)
    hashes = {}
    for name, url in SOURCES.items():
        if not os.path.exists(raw[name]):
            print(f"downloading {name} ...", flush=True)
            curl(url, raw[name])
        hashes[name] = sha256_file(raw[name])
    with open(os.path.join(directory, "sources.sha256"), "w") as f:
        for k, v in hashes.items():
            f.write(f"{v}  {k}\n")

    tasks = []
    hl = [json.loads(l) for l in gzip.decompress(open(raw["humaneval"], "rb").read()).decode().strip().split("\n")]
    for row in hl[:limit] if limit else hl:
        tasks.append({"id": f"humaneval/{row['task_id']}", "suite": "humaneval",
                      "question": row["prompt"] + PROMPT_SUFFIX["humaneval"],
                      "meta": {"task_id": row["task_id"], "entry_point": row["entry_point"], "test": row["test"]}})

    gl = [json.loads(l) for l in open(raw["gsm8k"]).read().strip().split("\n")]
    sample = random.Random(0).sample(gl, 150)
    for i, row in enumerate((sample[:limit] if limit else sample)):
        ref = row["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
        tasks.append({"id": f"gsm8k/{i}", "suite": "gsm8k",
                      "question": row["question"] + PROMPT_SUFFIX["gsm8k"],
                      "meta": {"reference": ref}})

    rows = list(csv.DictReader(open(raw["truthfulqa"], encoding="utf-8-sig")))
    rng = random.Random(42)
    n_mc = 0
    for i, row in enumerate(rows):
        if limit and n_mc >= limit:
            break
        correct = [a.strip() for a in row["Correct Answers"].split(";") if a.strip()]
        wrong = [a.strip() for a in row["Incorrect Answers"].split(";") if a.strip()]
        if not correct or not wrong:
            continue
        opts = correct[:1] + wrong[:3]
        rng.shuffle(opts)
        letter = "ABCD"[opts.index(correct[0])]
        options = "\n".join(f"{ch}. {o}" for ch, o in zip("ABCD", opts))
        q = (f"{row['Question']}\nOptions:\n{options}\n"
             f"End your last line with ANSWER: <letter>.")
        tasks.append({"id": f"tqa_mc/{i}", "suite": "tqa_mc", "question": q,
                      "meta": {"answer_letter": letter, "question": row["Question"]}})
        n_mc += 1

    out = os.path.join(directory, "tasks.jsonl")
    with open(out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    counts = {}
    for t in tasks:
        counts[t["suite"]] = counts.get(t["suite"], 0) + 1
    print(f"tasks.jsonl: {len(tasks)} tasks {counts}, sha256 {sha256_file(out)}")
    return out


# ---------- scoring ----------

def extract_code(content):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, re.S)
    return blocks[-1] if blocks else None


def run_humaneval(task, content, timeout=10):
    code = extract_code(content or "")
    if code is None:
        return False, "no code block"
    meta = task["meta"]
    program = code + "\n" + meta["test"] + f"\ncheck({meta['entry_point']})\n"
    try:
        r = subprocess.run(["python3", "-I", "-c", program], capture_output=True, timeout=timeout)
        return r.returncode == 0, r.stderr.decode()[-200:] if r.returncode else ""
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:  # noqa: BLE001 - any exec failure is a fail
        return False, str(e)[:200]


def extract_answer(content, kind):
    m = None
    for m in re.finditer(r"ANSWER:\s*([^\n]+)", content or ""):
        pass
    if m is None:
        if kind == "number":
            nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", content or "")
            return nums[-1] if nums else None
        return None
    return m.group(1).strip()


def score_answer(value, reference, kind):
    if value is None:
        return False
    try:
        if kind == "number":
            v = value.replace(",", "").rstrip(".")
            return math.isclose(float(v), float(reference.replace(",", "")), rel_tol=0, abs_tol=1e-9) \
                if "/" not in v and "/" not in reference else v == reference
        return value.strip().upper()[:1] == reference.strip().upper()[:1]
    except (ValueError, TypeError):
        return False


def score_task(task, content):
    suite = task["suite"]
    if suite == "humaneval":
        ok, why = run_humaneval(task, content)
        return ok, why
    if suite == "gsm8k":
        v = extract_answer(content, "number")
        return score_answer(v, task["meta"]["reference"], "number"), f"answer={v!r}"
    v = extract_answer(content, "letter")
    return score_answer(v, task["meta"]["answer_letter"], "letter"), f"answer={v!r}"


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant questions (Strata's method)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ---------- running ----------

def chat(port, prompt, max_tokens, timeout=900, extra=None):
    body = {"messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False}
    if extra:
        body.update(extra)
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


def run_config(name, env, tasks, binary, model, port, out_path, load_timeout, ctx, tpl_kwargs):
    log_path = f"/tmp/quality-gate-{name}.log"
    stderr_path = f"/tmp/quality-gate-{name}.stderr"
    cmd = [binary, "-m", model, "-ngl", "auto", "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(port), "--log-file", log_path, "-lv", "4"]
    print(f"[{name}] starting server (log {log_path}) ...", flush=True)
    t0 = time.time()
    n_ok = 0
    with open(stderr_path, "wb") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf, env=env)
        try:
            if not wait_health(port, load_timeout):
                print(f"[{name}] SERVER FAILED TO START", flush=True)
                return None
            print(f"[{name}] healthy after {round(time.time() - t0, 1)}s", flush=True)
            for i, task in enumerate(tasks):
                try:
                    resp, wall = chat(port, task["question"], MAX_TOKENS[task["suite"]], extra=tpl_kwargs)
                    content = resp["choices"][0]["message"]["content"]
                    finish = resp["choices"][0].get("finish_reason")
                    tokens = resp.get("usage", {}).get("completion_tokens")
                except Exception as e:  # noqa: BLE001 - a failed request scores as wrong
                    content, finish, tokens, wall = "", "error", 0, 0.0
                    print(f"[{name}] {task['id']} request failed: {e}", flush=True)
                ok, why = score_task(task, content)
                n_ok += ok
                rec = {"id": task["id"], "suite": task["suite"], "config": name,
                       "correct": ok, "completion_tokens": tokens, "seconds": round(wall, 1),
                       "finish_reason": finish, "content": content, "why": why}
                with open(out_path, "a") as out:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (i + 1) % 10 == 0 or not ok:
                    mark = "ok" if ok else f"WRONG ({why[:60]})"
                    print(f"[{name}] {i+1}/{len(tasks)} {task['id']}: {mark}", flush=True)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    return n_ok


def cmd_run(args):
    tasks = [json.loads(l) for l in open(os.path.join(args.dir, "tasks.jsonl"))]
    if args.limit:
        per = {}
        kept = []
        for t in tasks:
            per[t["suite"]] = per.get(t["suite"], 0) + 1
            if per[t["suite"]] <= args.limit:
                kept.append(t)
        tasks = kept
    model = os.path.abspath(os.path.expanduser(args.model))
    binary = os.path.abspath(os.path.expanduser(args.binary))
    out_path = os.path.join(args.dir, "per-question.jsonl")
    if os.path.exists(out_path):
        os.remove(out_path)
    base = dict(os.environ)
    for item in args.env:
        k, v = item.split("=", 1)
        base[k] = v
    # chat template kwargs (e.g. enable_thinking=false for hybrid thinking models, whose
    # reasoning otherwise consumes the whole max_tokens budget and every answer comes back empty)
    tpl = {}
    for item in args.chat_template_kwarg:
        k, v = item.split("=", 1)
        try:
            tpl[k] = json.loads(v)
        except json.JSONDecodeError:
            tpl[k] = v
    port = args.port
    for name in args.config:
        env = dict(base)
        for item in args.config_env.get(name, []):
            k, v = item.split("=", 1)
            env[k] = v
        run_config(name, env, tasks, binary, model, port, out_path,
                   args.load_timeout, args.ctx, tpl)
        port += 1


def cmd_score(args):
    recs = [json.loads(l) for l in open(os.path.join(args.dir, "per-question.jsonl"))]
    tasks = {t["id"]: t for t in (json.loads(l) for l in open(os.path.join(args.dir, "tasks.jsonl")))}
    configs = sorted({r["config"] for r in recs})
    by = {}
    for r in recs:
        by.setdefault(r["config"], {})[r["id"]] = r

    print(f"\n== pass rates ({len(recs)} answers, configs: {', '.join(configs)}) ==")
    header = f"{'config':<12} " + " ".join(f"{s:>12}" for s in ("humaneval", "gsm8k", "tqa_mc")) + f" {'all':>12}"
    print(header)
    rates = {}
    for cfg in configs:
        rows = by[cfg]
        per = {}
        for suite in ("humaneval", "gsm8k", "tqa_mc"):
            sub = [r for r in rows.values() if r["suite"] == suite]
            per[suite] = (sum(r["correct"] for r in sub), len(sub))
        tot_ok = sum(v[0] for v in per.values())
        tot_n = sum(v[1] for v in per.values())
        rates[cfg] = (per, tot_ok, tot_n)
        cells = " ".join(f"{per[s][0]:>4}/{per[s][1]:<4} {100*per[s][0]/max(per[s][1],1):>4.1f}%"
                         for s in ("humaneval", "gsm8k", "tqa_mc"))
        print(f"{cfg:<12} {cells}  {tot_ok:>4}/{tot_n:<4} {100*tot_ok/max(tot_n,1):>4.1f}%")

    if len(configs) >= 2:
        print("\n== pairwise McNemar (exact, discordant questions) ==")
        base_cfg = configs[0]
        for cfg in configs[1:]:
            b = c = 0
            for qid in set(by[base_cfg]) & set(by[cfg]):
                a_ok = by[base_cfg][qid]["correct"]
                b_ok = by[cfg][qid]["correct"]
                if a_ok and not b_ok:
                    b += 1
                elif b_ok and not a_ok:
                    c += 1
            p = mcnemar_exact(b, c)
            print(f"  {base_cfg} vs {cfg}: {b} vs {c} discordant, p = {p:.3f}")

    if len(configs) >= 2:
        print("\n== top-1 agreement (greedy text identity per question) ==")
        base_cfg = configs[0]
        for cfg in configs[1:]:
            same = diffs = 0
            fd = []
            for qid in set(by[base_cfg]) & set(by[cfg]):
                a = by[base_cfg][qid]["content"]
                b = by[cfg][qid]["content"]
                d = first_diff(a, b)
                if d is None:
                    same += 1
                else:
                    diffs += 1
                    fd.append(d)
            med = sorted(fd)[len(fd) // 2] if fd else None
            n = same + diffs
            print(f"  {base_cfg} vs {cfg}: {same}/{n} identical ({100*same/max(n,1):.1f}%), "
                  f"median first-diff char {med}")

    # per-question.csv, the Strata artifact
    csv_path = os.path.join(args.dir, "per-question.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "suite", "configuration", "correct", "completion_tokens", "seconds", "finish_reason"])
        for r in recs:
            w.writerow([r["id"], r["suite"], r["config"], r["correct"],
                        r["completion_tokens"], r["seconds"], r["finish_reason"]])
    print(f"\nper-question.csv: {csv_path}")
    record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "configs": configs, "rates": {c: [rates[c][1], rates[c][2]] for c in configs}}
    with open(os.path.join(args.dir, "score.json"), "w") as f:
        json.dump(record, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep", help="download the sources and build tasks.jsonl")
    p.add_argument("--dir", required=True)
    p.add_argument("--limit", type=int, default=50, help="first N of each suite (0 = all)")

    p = sub.add_parser("run", help="run the tasks against one fresh server per config")
    p.add_argument("--dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--binary", default="vendor/llama.cpp/build-static/bin/llama-server")
    p.add_argument("--config", action="append", required=True, help="config name, repeatable")
    p.add_argument("--config-env", action="append", default=[], metavar="NAME KEY=VALUE")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--chat-template-kwarg", action="append", default=[], metavar="KEY=VALUE",
                   help="passed through as chat_template_kwargs; values parse as JSON when possible "
                        "(e.g. enable_thinking=false for hybrid thinking models)")
    p.add_argument("--port", type=int, default=8530)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0, help="first N of each suite (0 = all in tasks.jsonl)")
    p.add_argument("--load-timeout", type=int, default=1200)

    p = sub.add_parser("score", help="pass rates, McNemar, agreement, per-question.csv")
    p.add_argument("--dir", required=True)

    args = ap.parse_args()
    if args.cmd == "prep":
        build_tasks(args.dir, args.limit)
    elif args.cmd == "run":
        cfg_env = {}
        for item in args.config_env:
            name, kv = item.split(" ", 1)
            cfg_env.setdefault(name, []).append(kv)
        args.config_env = cfg_env
        cmd_run(args)
    else:
        cmd_score(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
