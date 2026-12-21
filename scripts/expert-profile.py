#!/usr/bin/env python3
"""Expert-heat profile tooling for the Dynamic MoE residency policy.

The engine writes a routing trace with TOSH_DMOE_TRACE_OUT=<path> (patch 0127):
a header line "tosh-dmoe-trace 1 <layers> <experts> <total>", then one line per
layer with that layer's per-expert routing counts. A trace (or a merge of
several) seeds the next session with TOSH_DMOE_PROFILE=<path>, so residency
starts warm instead of learning from zero.

    python3 scripts/expert-profile.py merge t1.txt t2.txt -o profile.txt
    python3 scripts/expert-profile.py rank profile.txt --top 8
    python3 scripts/expert-profile.py rank profile.txt --layer 12 --top 16

Merging refuses traces of different shapes - a profile only seeds the model it
was measured on, exactly like the engine's own check.
"""
import argparse
import sys


def read_trace(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().split()
        if len(header) != 5 or header[0] != "tosh-dmoe-trace" or header[1] != "1":
            sys.exit(f"{path}: not a tosh-dmoe trace (header: {' '.join(header[:4])})")
        n_layer, n_expert, total = int(header[2]), int(header[3]), int(header[4])
        counts = []
        for _ in range(n_layer):
            row = [int(x) for x in f.readline().split()]
            if len(row) != n_expert:
                sys.exit(f"{path}: layer row has {len(row)} experts, header says {n_expert}")
            counts.append(row)
        return n_layer, n_expert, total, counts


def write_trace(path, n_layer, n_expert, counts):
    total = sum(sum(row) for row in counts)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"tosh-dmoe-trace 1 {n_layer} {n_expert} {total}\n")
        for row in counts:
            f.write(" ".join(str(c) for c in row) + "\n")
    return total


def cmd_merge(args):
    if len(args.inputs) < 1:
        sys.exit("merge needs at least one trace")
    n_layer, n_expert, total, merged = None, None, 0, None
    for path in args.inputs:
        nl, ne, t, counts = read_trace(path)
        if merged is None:
            n_layer, n_expert = nl, ne
            merged = [[0]*ne for _ in range(nl)]
        elif (nl, ne) != (n_layer, n_expert):
            sys.exit(f"{path}: shape {nl}x{ne} does not match {n_layer}x{n_expert} - "
                     "a profile only seeds the model it was measured on")
        for i in range(n_layer):
            for e in range(n_expert):
                merged[i][e] += counts[i][e]
        total += t
        print(f"  {path}: {t} routings over {nl}x{ne}")
    out = write_trace(args.out, n_layer, n_expert, merged)
    print(f"merged {total} routings -> {args.out} (header total {out})")


def cmd_rank(args):
    n_layer, n_expert, total, counts = read_trace(args.input)
    if total == 0:
        print("the trace holds no routings")
        return
    layers = [args.layer] if args.layer is not None else range(n_layer)
    for il in layers:
        row = sorted(range(n_expert), key=lambda e: -counts[il][e])
        top = [e for e in row[:args.top] if counts[il][e] > 0]
        heat = sum(counts[il]) or 1
        shown = ", ".join(f"e{e}={counts[il][e]}({100.0*counts[il][e]/heat:.1f}%)" for e in top)
        zero = sum(1 for e in row if counts[il][e] == 0)
        print(f"layer {il:3d}: {shown}" + (f" | {zero} experts never routed" if zero else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="combine traces into one seed profile")
    m.add_argument("inputs", nargs="+")
    m.add_argument("-o", "--out", required=True)
    m.set_defaults(func=cmd_merge)
    r = sub.add_parser("rank", help="show per-layer expert heat")
    r.add_argument("input")
    r.add_argument("--top", type=int, default=8)
    r.add_argument("--layer", type=int, default=None)
    r.set_defaults(func=cmd_rank)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
