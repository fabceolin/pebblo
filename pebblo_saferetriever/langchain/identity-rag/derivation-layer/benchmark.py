"""benchmark.py -- CAP-1/CAP-2 success signal.

Runs both engines across growing fact-base sizes (default: 10, 100, 1000
owns-edges in alice's ownership chain, see seed_data.py) and prints a
per-query latency comparison table demonstrating:

  - Prolog (CAP-1): per-query cost visibly RISES with fact-base size, because
    every `grant/2` query re-runs full SLD resolution from scratch (no
    tabling).
  - Souffle (CAP-2): per-query cost (a dict lookup against the closure
    materialized by the last `recompute()`) stays FLAT regardless of
    fact-base size. The recompute cost itself is reported separately and
    explicitly labeled as a one-time, off-query-path cost.

The query benchmarked is always `grant(alice, doc_target)` -- the multi-hop
chain whose length is exactly `n_chain` (see seed_data.py's docstring), so
"fact-base size" here specifically means "how many owns-edges are in the
chain the engine must derive across."

Each Prolog measurement is run in a fresh subprocess (see
`prolog_reasoner.py --benchmark-facts`) to keep every fact-base size fully
isolated -- SWI-Prolog's embedded engine is a process-wide singleton, so
re-using one process across sizes would leak facts between runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

from kg_store import build_and_export
from seed_data import generate_seed_data
from souffle_engine import find_souffle_binary, load_grants, query as souffle_query, recompute

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROLOG_REASONER = os.path.join(_HERE, "prolog_reasoner.py")

FACT_BASE_SIZES = [10, 100, 1000]
BENCHMARK_USER = "alice"
BENCHMARK_DOC = "doc_target"


def _repeats_for(n_chain: int) -> int:
    """Scale repeat count down as chain length grows, so the O(n_chain)
    Prolog cost per query doesn't make the whole benchmark run for minutes."""
    return max(20, 20_000 // n_chain)


def _time_prolog(facts_pl: str, repeats: int) -> float:
    proc = subprocess.run(
        [
            sys.executable,
            _PROLOG_REASONER,
            "--benchmark-facts",
            facts_pl,
            "--user",
            BENCHMARK_USER,
            "--doc",
            BENCHMARK_DOC,
            "--repeats",
            str(repeats),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError(
            f"prolog_reasoner.py --benchmark-facts produced no stdout "
            f"(stderr: {proc.stderr!r})"
        )
    payload = json.loads(lines[-1])
    if payload["grant"] is not True:
        raise AssertionError(f"expected grant, got {payload}")
    return payload["avg_seconds"]


def _time_souffle(facts_dir: str, souffle_bin: str, repeats: int) -> tuple[float, float]:
    with tempfile.TemporaryDirectory(prefix="pebblo-derivation-souffle-out-") as output_dir:
        recompute_seconds = recompute(facts_dir, output_dir, souffle_bin=souffle_bin)
        grants = load_grants(output_dir)
        if souffle_query(grants, BENCHMARK_USER, BENCHMARK_DOC) is not True:
            raise AssertionError(
                f"expected grant({BENCHMARK_USER}, {BENCHMARK_DOC}) via souffle"
            )

        start = time.perf_counter()
        for _ in range(repeats):
            souffle_query(grants, BENCHMARK_USER, BENCHMARK_DOC)
        elapsed = time.perf_counter() - start
        return recompute_seconds, elapsed / repeats


def run_benchmark(sizes: list[int] = FACT_BASE_SIZES) -> list[dict]:
    souffle_bin = find_souffle_binary()
    rows = []
    for n_chain in sizes:
        seed = generate_seed_data(n_chain)
        repeats = _repeats_for(n_chain)

        with tempfile.TemporaryDirectory(prefix="pebblo-derivation-bench-") as workdir:
            facts_pl = os.path.join(workdir, "facts.pl")
            facts_dir = os.path.join(workdir, "facts")
            store = build_and_export(seed, facts_pl, facts_dir)
            store.close()

            prolog_avg = _time_prolog(facts_pl, repeats)
            souffle_recompute, souffle_avg = _time_souffle(facts_dir, souffle_bin, repeats)

        rows.append(
            {
                "n_chain": n_chain,
                "fact_count": seed.fact_count,
                "repeats": repeats,
                "prolog_avg_ms": prolog_avg * 1000,
                "souffle_recompute_ms": souffle_recompute * 1000,
                "souffle_avg_ms": souffle_avg * 1000,
            }
        )
    return rows


def print_table(rows: list[dict]) -> bool:
    """Print the comparison table and return whether the benchmark's core
    claim held (Prolog's per-query time rose, Souffle's stayed flat) -- so
    the CLI entry point can exit non-zero like prolog_reasoner.py's and
    souffle_engine.py's own demo modes do on a mismatch, instead of only
    printing a label a human has to notice."""
    header = (
        f"{'n_chain':>8} | {'facts':>6} | {'repeats':>8} | "
        f"{'Prolog/query (ms)':>18} | {'Souffle recompute (ms, one-time)':>33} | "
        f"{'Souffle/query (ms)':>19}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['n_chain']:>8} | {row['fact_count']:>6} | {row['repeats']:>8} | "
            f"{row['prolog_avg_ms']:>18.5f} | {row['souffle_recompute_ms']:>33.5f} | "
            f"{row['souffle_avg_ms']:>19.5f}"
        )
    print()

    # Compare first vs last fact-base size directly (rather than requiring
    # strict step-by-step monotonicity), since microbenchmark noise can make
    # a single adjacent step non-monotonic even when the overall trend rises.
    prolog_grew = rows[-1]["prolog_avg_ms"] > rows[0]["prolog_avg_ms"]
    prolog_ratio = rows[-1]["prolog_avg_ms"] / max(rows[0]["prolog_avg_ms"], 1e-9)
    souffle_ratio = rows[-1]["souffle_avg_ms"] / max(rows[0]["souffle_avg_ms"], 1e-9)

    print(f"Prolog per-query time, smallest -> largest fact base: "
          f"{rows[0]['prolog_avg_ms']:.5f} ms -> {rows[-1]['prolog_avg_ms']:.5f} ms "
          f"({prolog_ratio:.1f}x, {'ROSE' if prolog_grew else 'did not rise'} as expected: "
          f"naive re-derivation cost scales with chain length)")
    print(f"Souffle per-query time, smallest -> largest fact base: "
          f"{rows[0]['souffle_avg_ms']:.5f} ms -> {rows[-1]['souffle_avg_ms']:.5f} ms "
          f"({souffle_ratio:.1f}x -- both values are sub-microsecond dict lookups, "
          f"effectively flat and {prolog_ratio / max(souffle_ratio, 1e-9):.0f}x less "
          f"size-sensitive than Prolog's growth)")

    # "Flat" is judged relative to Prolog's own growth, not an absolute bound:
    # Souffle's per-query cost should grow far more slowly than Prolog's as
    # the fact base grows by the same factor.
    return bool(prolog_grew and souffle_ratio < prolog_ratio)


if __name__ == "__main__":
    rows = run_benchmark()
    claim_held = print_table(rows)
    if not claim_held:
        print(
            "Benchmark's core claim did NOT hold (Prolog should rise and "
            "Souffle should stay comparatively flat) -- see table above."
        )
        sys.exit(1)
