"""seed_data.py

Synthetic users/depts/projects/docs plus `member_of`/`owns` edges -- the single
shared fact source consumed by both the Prolog engine (CAP-1) and the Souffle
engine (CAP-2). `n_chain` is the configurable size knob `benchmark.py` grows
across (e.g. 10 -> 100 -> 1000) to demonstrate how each engine's per-query cost
scales with fact-base size.

Graph shape produced by `generate_seed_data(n_chain)`:

  alice --member_of--> dept_0 --owns--> dept_1 --owns--> ... --owns--> dept_k
                                                   dept_k --owns--> proj_final
                                                   proj_final --owns--> doc_target

  `n_chain` is exactly the number of `owns` edges in that chain (the dept-to-
  dept hops, plus the final dept->project hop, plus the project->doc hop), so
  growing `n_chain` from 10 to 1000 literally grows the fact base by that many
  owns-edges, matching the acceptance criteria's "10, 100, 1000 owns-edges"
  framing. `doc_target` carries no direct identity of its own -- the only way
  to reach it is by walking the whole chain, which is what makes it a genuine
  multi-hop (in fact many-hop) grant case.

  Two more fixed, small scenarios ride alongside the chain, independent of
  `n_chain`, so the benchmark's growing chain never contaminates them:

  - bob --member_of--> dept_other --owns--> doc_other
    bob has a single-hop grant to doc_other, but dept_other is never referenced
    anywhere in alice's chain, so bob has NO path at all to doc_target --
    the "no relationship path" / deny case.

  - carol --member_of--> dept_direct --owns--> doc_direct
    a plain single-hop grant, kept around purely for variety in the demo
    output (also has no path to doc_target).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

# kg_store.py writes ids verbatim into Prolog facts (`owns(a, b).`) and
# tab-separated Souffle CSVs. An id that isn't a simple lowercase identifier
# would either be parsed as a Prolog *variable* (any capitalized atom) instead
# of a constant -- silently turning a fact into a wildcard rule -- or corrupt
# the tab-separated Souffle facts. Every id in this module is generated here,
# so enforcing the shape once at the source keeps both exports safe by
# construction instead of trusting each consumer to re-validate.
_VALID_ID = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class Node:
    id: str
    type: str  # "user" | "dept" | "project" | "doc"


@dataclass(frozen=True)
class CoreCase:
    """A named (user, doc) access-check scenario with its expected verdict."""

    user: str
    doc: str
    expected_grant: bool
    description: str


@dataclass
class SeedData:
    n_chain: int
    nodes: List[Node]
    member_of: List[Tuple[str, str]]  # (user, dept)
    owns: List[Tuple[str, str]]  # (owner, owned)
    users: List[str] = field(default_factory=list)
    docs: List[str] = field(default_factory=list)
    core_cases: List[CoreCase] = field(default_factory=list)

    @property
    def fact_count(self) -> int:
        """Total number of member_of + owns edges (the 'fact-base size')."""
        return len(self.member_of) + len(self.owns)


def generate_seed_data(n_chain: int = 10) -> SeedData:
    """Generate the synthetic graph described in the module docstring.

    Args:
        n_chain: number of `owns` edges in alice's multi-hop chain down to
            `doc_target`. Must be >= 2 (at least one dept, plus the
            dept->project and project->doc hops).
    """
    if n_chain < 2:
        raise ValueError("n_chain must be >= 2")

    nodes: List[Node] = []
    member_of: List[Tuple[str, str]] = []
    owns: List[Tuple[str, str]] = []

    def add(node_id: str, node_type: str) -> None:
        nodes.append(Node(node_id, node_type))

    # --- Users ---
    for user in ("alice", "bob", "carol"):
        add(user, "user")

    # --- Scenario 1: alice's multi-hop ownership chain to doc_target ---
    # n_chain - 1 depts (dept_0 .. dept_{n_chain-2}); owns edges:
    #   (n_chain - 2) dept->dept hops + 1 dept->project hop + 1 project->doc
    #   hop == n_chain edges total.
    n_depts = n_chain - 1
    depts = [f"dept_{i}" for i in range(n_depts)]
    for d in depts:
        add(d, "dept")
    add("proj_final", "project")
    add("doc_target", "doc")

    member_of.append(("alice", depts[0]))
    for i in range(len(depts) - 1):
        owns.append((depts[i], depts[i + 1]))
    owns.append((depts[-1], "proj_final"))
    owns.append(("proj_final", "doc_target"))

    # --- Scenario 2: bob, single-hop grant to doc_other, NO path to doc_target ---
    add("dept_other", "dept")
    add("doc_other", "doc")
    member_of.append(("bob", "dept_other"))
    owns.append(("dept_other", "doc_other"))

    # --- Scenario 3: carol, single-hop grant to doc_direct (extra variety) ---
    add("dept_direct", "dept")
    add("doc_direct", "doc")
    member_of.append(("carol", "dept_direct"))
    owns.append(("dept_direct", "doc_direct"))

    users = ["alice", "bob", "carol"]
    docs = ["doc_target", "doc_other", "doc_direct"]

    core_cases = [
        CoreCase(
            "alice",
            "doc_target",
            True,
            f"{n_chain}-hop ownership chain (dept x{n_depts - 1} -> project -> doc); "
            "doc_target has no direct identity of its own",
        ),
        CoreCase(
            "bob",
            "doc_target",
            False,
            "bob's dept (dept_other) is disconnected from alice's chain -- no path exists",
        ),
        CoreCase(
            "bob",
            "doc_other",
            True,
            "bob's dept directly owns doc_other (single hop)",
        ),
        CoreCase(
            "carol",
            "doc_direct",
            True,
            "carol's dept directly owns doc_direct (single hop)",
        ),
        CoreCase(
            "carol",
            "doc_target",
            False,
            "carol has no relationship path to doc_target",
        ),
    ]

    for node in nodes:
        if not _VALID_ID.match(node.id):
            raise ValueError(
                f"generated node id {node.id!r} is not a valid lowercase "
                f"identifier -- would be unsafe to write into Prolog/Souffle facts"
            )

    return SeedData(
        n_chain=n_chain,
        nodes=nodes,
        member_of=member_of,
        owns=owns,
        users=users,
        docs=docs,
        core_cases=core_cases,
    )


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seed = generate_seed_data(n)
    print(f"n_chain={n}")
    print(f"nodes: {len(seed.nodes)}")
    print(f"member_of edges: {len(seed.member_of)}")
    print(f"owns edges: {len(seed.owns)}")
    print(f"total facts (fact-base size): {seed.fact_count}")
    print("\ncore access-check cases:")
    for case in seed.core_cases:
        verdict = "GRANT" if case.expected_grant else "DENY"
        print(f"  ({case.user}, {case.doc}) -> expect {verdict}: {case.description}")
