#!/usr/bin/env python3
"""
Generator + validator of PHWH benchmark instances (hierarchical expressions).

Notation (one job per line, operation = time:machine, machines are 1-based):
    { ... }  any order
    ( ... )  sequential order
    [ ... ]  strict sequential order (no-wait)

Usage:
    python generate_benchmark.py                 # writes the default suite
    python generate_benchmark.py 12 8 --seed 5   # one instance: 12 jobs, 8 machines
    python generate_benchmark.py --check file.txt [file2.txt ...]
"""
import argparse
import math
import random
import re
import sys
from collections import Counter

OPEN, SEQ, NW = "{", "(", "["
CLOSE = {OPEN: "}", SEQ: ")", NW: "]"}


# --------------------------------------------------------------------------- #
#  Generation
# --------------------------------------------------------------------------- #
PROFILES = {
    "bottleneck": {
        "balanced": False,
        "archetypes": [("jobshop", 0.20), ("openshop", 0.15), ("groupshop", 0.20),
                       ("nowait", 0.10), ("random", 0.35)],
        "embed_prob": (0.40, 0.30),   # (jobshop, openshop)
        "nw_max_len": 6,
    },
    "balanced": {
        "balanced": True,
        "archetypes": [("jobshop", 0.30), ("openshop", 0.15), ("groupshop", 0.20),
                       ("nowait", 0.10), ("random", 0.25)],
        "embed_prob": (0.40, 0.30),
        "nw_max_len": 6,
    },
    "nowait_heavy": {
        "balanced": True,
        "archetypes": [("jobshop", 0.20), ("openshop", 0.05), ("groupshop", 0.15),
                       ("nowait", 0.40), ("random", 0.20)],
        "embed_prob": (0.80, 0.60),
        "nw_max_len": 8,
    },
}

def make_machine_factors(m, rng, balanced=False):
    if balanced:
        return [rng.uniform(0.9, 1.1) for _ in range(m)]
    f = [rng.uniform(0.7, 1.4) for _ in range(m)]
    for i in rng.sample(range(m), k=1 if m < 8 else 2):
        f[i] *= rng.uniform(1.5, 1.9)
    return f


def draw_time(machine, factors, rng):
    base = rng.lognormvariate(math.log(8.0), 0.5)          # right-skewed
    t = base * factors[machine]
    t = min(max(t, 1.0), 40.0)
    return round(t * 2) / 2                                   # step 0.5


def fmt_op(t, machine):
    return f"{t:.1f}:{machine + 1}"


def partition(n, k, rng):
    """Random composition of n into k positive parts."""
    cuts = sorted(rng.sample(range(1, n), k - 1))
    return [b - a for a, b in zip([0] + cuts, cuts + [n])]


def wrap(kind, children):
    return kind + ",".join(children) + CLOSE[kind]


def build(ops, rng, depth=0, parent=None, forced=None, max_depth=3):
    """Random hierarchical expression over the list of operation strings `ops`.
    A child never has the same bracket type as its parent (that would be
    redundant), and no-wait chains are capped at 5 operations."""
    n = len(ops)
    if n == 1:
        return ops[0]
    if forced:
        kind = forced
    else:
        kinds = [(SEQ, 0.40), (OPEN, 0.35), (NW, 0.25 if n <= 5 else 0.0)]
        kinds = [(k, w) for k, w in kinds if k != parent and w > 0]
        kind = rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
    flat = depth >= max_depth or n <= 2 or (n <= 3 and rng.random() < 0.7)
    if flat:
        return wrap(kind, ops)
    k = rng.randint(2, min(n, 4))
    sizes = partition(n, k, rng)
    children, pos = [], 0
    for s in sizes:
        children.append(build(ops[pos:pos + s], rng, depth + 1, kind, None, max_depth))
        pos += s
    return wrap(kind, children)


def embed_chain(ops, rng):
    """Replace one random adjacent pair by a no-wait pair [a,b]."""
    if len(ops) < 3:
        return ops
    i = rng.randrange(len(ops) - 1)
    return ops[:i] + [f"[{ops[i]},{ops[i + 1]}]"] + ops[i + 2:]


ARCHETYPES = [("jobshop", 0.20), ("openshop", 0.15), ("groupshop", 0.20),
              ("nowait", 0.10), ("random", 0.35)]


def make_job(m, factors, rng, cfg):
    archs = cfg["archetypes"]
    arch = rng.choices([a for a, _ in archs], [w for _, w in archs])[0]
    lo = max(3, math.ceil(0.5 * m))
    n_ops = rng.randint(lo, m) if rng.random() > 0.15 else rng.randint(3, lo)
    if arch == "nowait":
        n_ops = rng.randint(3, min(cfg["nw_max_len"], max(3, m)))
    n_ops = min(n_ops, m)
    machines = rng.sample(range(m), n_ops)
    ops = [fmt_op(draw_time(mc, factors, rng), mc) for mc in machines]

    p_js, p_os = cfg["embed_prob"]
    if arch == "jobshop":
        parts = embed_chain(ops, rng) if rng.random() < p_js else ops
        return wrap(SEQ, parts)
    if arch == "openshop":
        parts = embed_chain(ops, rng) if rng.random() < p_os else ops
        return wrap(OPEN, parts)
    # ... rest of make_job unchanged ...
    if arch == "groupshop":
        k = rng.randint(2, min(4, n_ops))
        groups, pos = [], 0
        for s in partition(n_ops, k, rng):
            g = ops[pos:pos + s]
            groups.append(g[0] if s == 1 else wrap(OPEN, g))
            pos += s
        return wrap(SEQ, groups)
    if arch == "nowait":
        if n_ops >= 4 and rng.random() < 0.5:               # inner {} inside the chain
            i = rng.randrange(n_ops - 1)
            ops = ops[:i] + [wrap(OPEN, ops[i:i + 2])] + ops[i + 2:]
        return wrap(NW, ops)
    return build(ops, rng, forced=rng.choice([SEQ, OPEN, SEQ]))


def generate(n, m, seed, profile="bottleneck"):
    cfg = PROFILES[profile]
    rng = random.Random(seed)
    factors = make_machine_factors(m, rng, balanced=cfg["balanced"])
    jobs = [make_job(m, factors, rng, cfg) for _ in range(n)]
    # every machine must be used at least once
    used = {int(x) for j in jobs for x in re.findall(r":(\d+)", j)}
    return jobs if used == set(range(1, m + 1)) else generate(n, m, seed + 1000, profile)


# --------------------------------------------------------------------------- #
#  Parsing + validation
# --------------------------------------------------------------------------- #
TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?:\d+|[{}()\[\],])")


def parse(line):
    """Returns a tree: ('op', t, m) or (kind, [children])."""
    tokens = TOKEN.findall(line)
    if "".join(tokens) != re.sub(r"\s+", "", line):
        raise ValueError("unexpected characters")
    pos = 0

    def expr():
        nonlocal pos
        tok = tokens[pos]
        if tok in "{([":
            pos += 1
            kids = [expr()]
            while tokens[pos] == ",":
                pos += 1
                kids.append(expr())
            if tokens[pos] != CLOSE[tok]:
                raise ValueError(f"expected {CLOSE[tok]}, got {tokens[pos]}")
            pos += 1
            if len(kids) < 2:
                raise ValueError("bracket with a single child")
            return (tok, kids)
        t, mach = tok.split(":")
        pos += 1
        return ("op", float(t), int(mach))

    tree = expr()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return tree


def walk_ops(tree):
    if tree[0] == "op":
        yield tree
    else:
        for c in tree[1]:
            yield from walk_ops(c)


def depth(tree):
    return 0 if tree[0] == "op" else 1 + max(depth(c) for c in tree[1])


def shape(tree):
    return "o" if tree[0] == "op" else tree[0] + ",".join(shape(c) for c in tree[1]) + CLOSE[tree[0]]


def linearize(tree, rng):
    """One valid serial order of a job (respects precedence, keeps no-wait
    chains contiguous). Its existence is what makes an instance feasible: jobs
    can always be run one after another."""
    if tree[0] == "op":
        return [tree]
    kids = list(tree[1])
    if tree[0] == OPEN:
        rng.shuffle(kids)
    out = []
    for c in kids:
        out += linearize(c, rng)
    return out


def check_file(path, verbose=True):
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    trees = []
    for i, l in enumerate(lines, 1):
        try:
            trees.append(parse(l))
        except Exception as e:
            sys.exit(f"{path}: job {i}: {e}")
    machines = sorted({o[2] for t in trees for o in walk_ops(t)})
    m = max(machines)
    problems = []
    if machines != list(range(1, m + 1)):
        problems.append(f"machines used {machines} are not 1..{m}")
    brackets = Counter()
    nw_ops = total_ops = 0
    load = Counter()
    sizes = []
    for i, t in enumerate(trees, 1):
        ops = list(walk_ops(t))
        mach = [o[2] for o in ops]
        if len(set(mach)) != len(mach):
            problems.append(f"job {i}: a machine appears twice")
        if len(linearize(t, random.Random(0))) != len(ops):
            problems.append(f"job {i}: linearization failed")
        sizes.append(len(ops))
        total_ops += len(ops)
        for o in ops:
            load[o[2]] += o[1]

        def count(x, in_nw=False):
            nonlocal nw_ops
            if x[0] == "op":
                nw_ops += in_nw
                return
            brackets[x[0]] += 1
            for c in x[1]:
                count(c, in_nw or x[0] == NW)
        count(t)
    shapes = Counter(shape(t) for t in trees)
    if verbose:
        print(f"{path}")
        print(f"  jobs={len(trees)} machines={m} operations={total_ops}  "
              f"ops/job min/avg/max={min(sizes)}/{total_ops / len(sizes):.1f}/{max(sizes)}")
        print(f"  expressions: {{}}={brackets[OPEN]}  ()={brackets[SEQ]}  []={brackets[NW]}  "
              f"max nesting depth={max(depth(t) for t in trees)}")
        print(f"  operations inside no-wait chains: {100 * nw_ops / total_ops:.0f}%")
        print(f"  distinct job structures: {len(shapes)} of {len(trees)}")
        ld = [load[k] for k in sorted(load)]
        print(f"  machine load min/avg/max = {min(ld):.1f}/{sum(ld) / len(ld):.1f}/{max(ld):.1f}")
        print("  problems:", problems or "none")
    return problems


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
SUITE = [("benchmark_5x5.txt", 5, 5, 11), ("benchmark_10x10.txt", 10, 10, 21),
         ("benchmark_15x10.txt", 15, 10, 31), ("benchmark_20x15.txt", 20, 15, 41)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("m", nargs="?", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", nargs="+", metavar="FILE")
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="bottleneck")
    a = ap.parse_args()

    if a.check:
        bad = False
        for f in a.check:
            bad |= bool(check_file(f))
        sys.exit(1 if bad else 0)

    targets = [(a.out or f"benchmark_{a.n}x{a.m}.txt", a.n, a.m, a.seed)] if a.n and a.m else SUITE
    for path, n, m, seed in targets:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(generate(n, m, seed, profile=a.profile)) + "\n")
        check_file(path)


if __name__ == "__main__":
    main()
