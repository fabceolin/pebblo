"""prolog_reasoner.py -- CAP-1: naive, per-query Prolog derivation.

Embeds SWI-Prolog (via pyswip) and defines a transitive `grant/2` rule over
the `member_of/2` and `owns/2` facts exported by `kg_store.py`:

    edge(A, B) :- member_of(A, B).
    edge(A, B) :- owns(A, B).

    grant(A, B) :- edge(A, B).
    grant(A, B) :- edge(A, C), grant(C, B).

Deliberately NOT tabled (no `:- table grant/2.`): every call to `grant/2`
re-runs full SLD resolution + backtracking against the fact base from
scratch. This is the "current/naive path" in Diagram 1 of
`architecture-diagrams.md` -- the cost of proving a multi-hop chain grows with
how deep that chain is, because nothing is cached across queries or across
processes.

Note on process isolation: SWI-Prolog's embedded engine (via pyswip) is a
process-wide singleton -- you cannot cleanly "unload" a fact base and load a
different one in the same process without retracting everything first. To
keep benchmark timings honest and each fact-base size fully isolated,
`benchmark.py` shells out to this module as a fresh subprocess (see the
`--benchmark-facts` CLI mode below) for every measurement rather than
re-using one long-lived interpreter.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pyswip import Prolog

# The transitive grant rule, mirrored 1:1 (predicate names and clause shape)
# by souffle_rules.dl so both engines are provably solving the same relation.
_RULES = [
    "(edge(A, B) :- member_of(A, B))",
    "(edge(A, B) :- owns(A, B))",
    "(grant(A, B) :- edge(A, B))",
    "(grant(A, B) :- edge(A, C), grant(C, B))",
]


class PrologReasoner:
    """Loads facts + the naive grant/2 rule into an embedded SWI-Prolog engine."""

    def __init__(self, facts_path: str):
        self.prolog = Prolog()
        self.prolog.consult(facts_path)
        for rule in _RULES:
            self.prolog.assertz(rule)

    def grant(self, user: str, doc: str) -> bool:
        """Naive per-query check: re-proves the whole chain, no memoization."""
        return bool(list(self.prolog.query(f"grant({user}, {doc})")))

    def timed_grant(self, user: str, doc: str, repeats: int = 1) -> "TimedResult":
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        start = time.perf_counter()
        result = True
        for _ in range(repeats):
            result = self.grant(user, doc)
        elapsed = time.perf_counter() - start
        return TimedResult(
            grant=result,
            repeats=repeats,
            total_seconds=elapsed,
            avg_seconds=elapsed / repeats,
        )


class TimedResult:
    def __init__(self, grant: bool, repeats: int, total_seconds: float, avg_seconds: float):
        self.grant = grant
        self.repeats = repeats
        self.total_seconds = total_seconds
        self.avg_seconds = avg_seconds

    def as_dict(self) -> dict:
        return {
            "grant": self.grant,
            "repeats": self.repeats,
            "total_seconds": self.total_seconds,
            "avg_seconds": self.avg_seconds,
        }


def _run_benchmark_mode(facts_path: str, user: str, doc: str, repeats: int) -> None:
    """Machine-readable mode used by benchmark.py (fresh subprocess per call).

    Prints a single JSON object to stdout and nothing else, so the parent
    process can safely `json.loads` it.
    """
    reasoner = PrologReasoner(facts_path)
    result = reasoner.timed_grant(user, doc, repeats=repeats)
    payload = {"user": user, "doc": doc, **result.as_dict()}
    print(json.dumps(payload))


def _format_chains(seed) -> list:
    """Render each member_of-rooted ownership chain in `seed` as one
    human-readable line, walking `owns` edges from each user's starting dept
    until a node with no further owns edge is reached. Derived straight from
    the actual facts (not a hardcoded shape), so it never drifts from what
    `n_chain` really produced."""
    owns_map = dict(seed.owns)
    lines = []
    for user, start in seed.member_of:
        chain = [start]
        node = start
        while node in owns_map:
            node = owns_map[node]
            chain.append(node)
        lines.append(f"  {user} --member_of--> " + " --owns--> ".join(chain))
    return lines


def _run_demo(n_chain: int) -> None:
    """Human-readable demo: builds the default seed graph and runs the core
    access-check scenarios from seed_data.py's I/O matrix."""
    import os
    import tempfile

    from kg_store import build_and_export
    from seed_data import generate_seed_data

    seed = generate_seed_data(n_chain)
    workdir = tempfile.mkdtemp(prefix="pebblo-derivation-prolog-")
    facts_path = os.path.join(workdir, "facts.pl")
    store = build_and_export(seed, facts_path, os.path.join(workdir, "facts"))
    store.close()

    print(f"CAP-1: Prolog naive per-query reasoner  (n_chain={n_chain}, "
          f"fact-base size={seed.fact_count})")
    print(f"Facts loaded from: {facts_path}\n")

    print("Graph shape:")
    for line in _format_chains(seed):
        print(line)
    print()

    reasoner = PrologReasoner(facts_path)
    all_ok = True
    for case in seed.core_cases:
        timed = reasoner.timed_grant(case.user, case.doc, repeats=1)
        verdict = "GRANT" if timed.grant else "DENY"
        expected = "GRANT" if case.expected_grant else "DENY"
        ok = timed.grant == case.expected_grant
        all_ok = all_ok and ok
        status = "OK" if ok else "MISMATCH"
        print(
            f"  [{status}] grant({case.user}, {case.doc}) = {verdict} "
            f"(expected {expected}, {timed.avg_seconds * 1000:.3f} ms) -- {case.description}"
        )

    print()
    if all_ok:
        print("All core access-check scenarios matched expectations.")
    else:
        print("Some scenarios did NOT match expectations -- see MISMATCH lines above.")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-facts",
        help="Path to a facts.pl file (machine-readable JSON mode for benchmark.py)",
    )
    parser.add_argument("--user", help="User to query (benchmark mode)")
    parser.add_argument("--doc", help="Doc to query (benchmark mode)")
    parser.add_argument(
        "--repeats", type=int, default=1, help="Repeat count for timing (benchmark mode)"
    )
    parser.add_argument(
        "--n-chain",
        type=int,
        default=10,
        help="Chain length for the standalone demo (ignored in benchmark mode)",
    )
    args = parser.parse_args()

    if args.benchmark_facts:
        if not (args.user and args.doc):
            parser.error("--benchmark-facts requires --user and --doc")
        _run_benchmark_mode(args.benchmark_facts, args.user, args.doc, args.repeats)
    else:
        _run_demo(args.n_chain)


if __name__ == "__main__":
    main()
