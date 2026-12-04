"""Run the recall sweeps and print the tables.

    python demo.py            # everything (a few seconds)
    python demo.py --quick    # one seed instead of five

All numbers are means over seeds. Deterministic: same output every run.
"""

import argparse

import numpy as np

from deltanet import (
    DeltaState,
    GatedDeltaState,
    GatedLinearState,
    LeastSquaresOracle,
    LinearState,
    SoftmaxCache,
)
from tasks import (
    blocksparse_task,
    capacity_task,
    capacity_task_multipass,
    overwrite_task,
    shift_task,
)

D = 64


def make_softmax(d):
    return SoftmaxCache()


def make_linear(d):
    return LinearState(d, d)


def make_gated_linear(d):
    return GatedLinearState(d, d, alpha=0.99)


def make_delta(d):
    return DeltaState(d, d, beta=1.0)


def make_delta_gentle(d):
    return DeltaState(d, d, beta=0.3)


def make_gated_delta(d):
    return GatedDeltaState(d, d, beta=1.0)


def make_oracle(d):
    return LeastSquaresOracle(d, d)


CAPACITY_MECHANISMS = [
    ("softmax (full cache)", make_softmax),
    ("linear (additive)", make_linear),
    ("gated linear a=.99", make_gated_linear),
    ("delta b=1.0", make_delta),
    ("delta b=0.3", make_delta_gentle),
    ("LS oracle (ceiling)", make_oracle),
]


def mean_over_seeds(fn, seeds):
    return float(np.mean([fn(s) for s in seeds]))


def capacity_table(seeds):
    print(f"== capacity: recall vs stored pairs (d={D}, state {D}x{D}, "
          "one streaming pass) ==")
    sizes = [8, 16, 32, 64, 96, 128, 192, 256]
    print("pairs  " + "  ".join(f"{name:>20}" for name, _ in
                                CAPACITY_MECHANISMS))
    for n in sizes:
        cells = []
        for name, maker in CAPACITY_MECHANISMS:
            acc = mean_over_seeds(
                lambda s, m=maker, n=n: capacity_task(m, n, d=D, seed=s),
                seeds)
            cells.append(f"{acc:20.3f}")
        print(f"{n:<6} " + "  ".join(cells))


def passes_table(seeds):
    print("\n== what extra passes buy (training-side diagnostic, "
          "not streaming) ==")
    print("the delta rule is an online least-squares solver; passes show "
          "convergence vs cycling")
    rows = [
        ("delta b=1.0 x1 pass", lambda s, n: capacity_task_multipass(
            make_delta, n, 1, d=D, seed=s)),
        ("delta b=1.0 x5 passes", lambda s, n: capacity_task_multipass(
            make_delta, n, 5, d=D, seed=s)),
        ("delta b=0.5 x5 passes", lambda s, n: capacity_task_multipass(
            lambda d: DeltaState(d, d, beta=0.5), n, 5, d=D, seed=s)),
        ("LS oracle", lambda s, n: capacity_task(
            make_oracle, n, d=D, seed=s)),
    ]
    print("pairs  " + "  ".join(f"{name:>20}" for name, _ in rows))
    for n in [128, 256, 512]:
        cells = []
        for name, fn in rows:
            acc = mean_over_seeds(lambda s, f=fn, n=n: f(s, n), seeds)
            cells.append(f"{acc:20.3f}")
        print(f"{n:<6} " + "  ".join(cells))


def overwrite_table(seeds):
    print("\n== overwrite: 48 pairs, then 16 keys rewritten ==")
    print("correct = the new value comes back")
    entries = [
        ("softmax (full cache)", make_softmax),
        ("linear (additive)", make_linear),
        ("gated linear a=.99", make_gated_linear),
        ("delta b=1.0", make_delta),
        ("delta b=0.3", make_delta_gentle),
    ]
    for name, maker in entries:
        acc = mean_over_seeds(
            lambda s, m=maker: overwrite_task(m, d=D, seed=s), seeds)
        print(f"  {name:<24} {acc:.3f}")


def shift_table(seeds):
    print("\n== context shift: A (40 pairs) -> B (20 rewrites + 20 new) ==")
    print("b_recall = B associations intact; a_leakage = stale A answers "
          "still served (lower is better)")
    entries = [
        ("linear (additive)", make_linear, False),
        ("gated linear a=.99", make_gated_linear, False),
        ("delta b=1.0", make_delta, False),
        ("gated delta + flush", make_gated_delta, True),
    ]
    for name, maker, gated in entries:
        b = mean_over_seeds(
            lambda s, m=maker, g=gated: shift_task(m, d=D, seed=s,
                                                   gated=g)[0], seeds)
        leak = mean_over_seeds(
            lambda s, m=maker, g=gated: shift_task(m, d=D, seed=s,
                                                   gated=g)[1], seeds)
        print(f"  {name:<24} b_recall {b:.3f}   a_leakage {leak:.3f}")


def blocksparse_table(seeds):
    print("\n== block-sparse exact attention (QSA miniature), 256 pairs, "
          "blocks of 4 ==")
    print("budget = blocks the indexer may open per query "
          "(64 blocks total)")
    for budget in [1, 2, 4, 8, 16, 64]:
        acc = mean_over_seeds(
            lambda s, b=budget: blocksparse_task(
                n_pairs=256, budget_blocks=b, d=D, seed=s), seeds)
        print(f"  budget {budget:>3} blocks ({budget * 4:>3} tokens)  "
              f"recall {acc:.3f}")


def memory_table():
    print("\n== memory accounting (fp32) ==")
    state = DeltaState(D, D).memory_bytes()
    print(f"  toy recurrent state ({D}x{D}): {state / 1024:.0f} KiB, "
          "constant at any length")
    for n in [256, 4096, 1_000_000]:
        cache = n * (D + D) * 4
        print(f"  toy KV cache at {n:>9,} pairs: {cache / 1024**2:,.1f} MiB")
    print("  Qwen4-35B-A3B, config arithmetic (not a measurement):")
    print("    30 Gated DeltaNet layers x 32 heads x 128x128 x 4B "
          "= 60 MiB, fixed")
    print("    10 sparse-attention layers, BF16 KV: 20 KiB/token "
          "-> 20 GiB at 1M tokens")
    print("    same 1M context with full attention in all 40 layers: "
          "~80 GiB BF16")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="one seed instead of five")
    args = parser.parse_args()
    seeds = [0] if args.quick else [0, 1, 2, 3, 4]
    capacity_table(seeds)
    passes_table(seeds)
    overwrite_table(seeds)
    shift_table(seeds)
    blocksparse_table(seeds)
    memory_table()


if __name__ == "__main__":
    main()
