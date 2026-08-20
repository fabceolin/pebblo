# Pebblo Access-Derivation Layer Prototype

A standalone demo module showing two ways to *derive* multi-hop access grants
(user -> dept -> project -> doc) over a synthetic graph, and how either
derived identity set can be fed into Pebblo's real, unmocked
`PebbloRetrievalQA` enforcement path as `authorized_identities`.

Pebblo's OSS enforcement grants access by intersecting a document's flat
`authorized_identities` list with the requesting user's identities -- it does
not walk a relationship graph. This prototype adds a derivation layer in
front of that filter: given `member_of`/`owns` facts, it derives who *should*
be in `authorized_identities` for a document, including users who only reach
it through a chain of intermediate departments/projects.

Two engines compute the same transitive `grant/2` relation over the same
facts, with very different cost profiles:

- **CAP-1 -- `prolog_reasoner.py`**: SWI-Prolog (via `pyswip`), naive,
  untabled recursion. Every query re-proves the whole chain from scratch.
- **CAP-2 -- `souffle_engine.py` + `souffle_rules.dl`**: Souffle Datalog,
  compiled once; the transitive closure is materialized by an explicit
  `recompute()` step, and queries afterward are flat dict/CSV lookups.

See `architecture-diagrams.md` (linked below) for the two cost-shape diagrams
this prototype is deliberately built to match.

## "Incremental" -- an honest caveat

This prototype's "incremental" story is intentionally simple, and simpler
than it might sound:

**`souffle_engine.recompute()` is a full batch recompute of the whole
transitive closure, triggered explicitly whenever facts change, off the query
path.** It is NOT true incremental/differential computation in the
DDlog/Feldera sense (no delta propagation, no maintaining the closure
row-by-row as individual facts are added or removed). Every `recompute()`
call re-derives the entire `grant` relation from scratch via Souffle's
semi-naive fixpoint evaluation -- it is just fast and only paid once per
fact-change batch, rather than once per query. If this were a production
Zanzibar-style system, the compiled path would maintain the closure
incrementally (and would need consistency/staleness guarantees this demo
does not attempt). Here, "recompute is explicit and off the query path" is
the entire incrementality claim.

A direct consequence: **between a fact change and the next explicit
`recompute()` call, the Souffle path serves the stale closure.** That is
simulated in this demo by only ever calling `recompute()` explicitly (e.g. in
`benchmark.py`, once per fact-base size) -- never automatically, never on a
filesystem watcher, never on the query path. This is a known, deliberate lag,
not a bug.

## Setup

```bash
cd pebblo_saferetriever/langchain/identity-rag/derivation-layer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires:
- `swipl` (SWI-Prolog) available on the system -- install via your package
  manager, e.g. `apt install swi-prolog` (verified against SWI-Prolog 9.2.9).
- `souffle` (the Datalog compiler), which has **no apt/snap/conda package** in
  many minimal environments (this one included). Two options:
  - Standard install where available: `apt install souffle`.
  - No-root fallback (what this repo does automatically): `souffle_engine.py`
    checks `PATH` first, then downloads the official GitHub release asset
    (`souffle-lang/souffle` v2.5,
    `x86_64-ubuntu-2404-souffle-2.5-Linux.deb`) and extracts it without root
    via `dpkg-deb -x <deb> derivation-layer/.tools/souffle/` on first use.
    This vendored copy lives under the gitignored `.tools/` directory. If
    your OS/arch doesn't match that asset, install souffle manually and make
    sure it's on `PATH` instead.

## Running each script

```bash
# CAP-1: Prolog demo -- builds the seed graph, runs the 5 core access-check
# scenarios, prints GRANT/DENY per case.
python3 prolog_reasoner.py --n-chain 10

# CAP-2: Souffle demo -- same scenarios, via the compiled path (vendors
# souffle into .tools/ on first run if not found on PATH).
python3 souffle_engine.py --n-chain 10

# CAP-1 + CAP-2: latency comparison across growing fact-base sizes
# (10, 100, 1000 owns-edges in alice's chain). Prints a table showing
# Prolog's per-query cost rising while Souffle's per-query cost (after its
# one-time recompute) stays flat.
python3 benchmark.py

# CAP-3: derive an identity set (default engine: souffle; pass
# --engine prolog to use the other) and feed it into a REAL, unmocked
# PebbloRetrievalQA.from_chain_type(...) call against an in-memory Qdrant
# collection. Prints granted vs. denied documents per user.
python3 pebblo_integration.py
python3 pebblo_integration.py --engine prolog
```

`seed_data.py` and `kg_store.py` are library modules used by all of the
above, but can also be run standalone for inspection:

```bash
python3 seed_data.py 10   # print the generated graph's shape
python3 kg_store.py 10    # load into KuzuDB, export facts, print a preview
```

## Graph shape

`seed_data.py` generates:

- `alice --member_of--> dept_0 --owns--> dept_1 --owns--> ... --owns--> proj_final --owns--> doc_target`
  -- a chain whose owns-edge count is exactly the `n_chain` parameter (this is
  the knob `benchmark.py` grows). `doc_target` carries **no direct identity of
  its own** -- the only way to reach it is by deriving the whole chain.
- `bob --member_of--> dept_other --owns--> doc_other` -- bob has a genuine
  single-hop grant to `doc_other`, but `dept_other` is never referenced
  anywhere in alice's chain, so bob has **no path at all** to `doc_target`.
- `carol --member_of--> dept_direct --owns--> doc_direct` -- another plain
  single-hop grant, kept for variety.

## Architecture reference

The two cost-shape diagrams this prototype is built to match (naive Prolog
re-proving vs. compiled+materialized Souffle) live in
[`architecture-diagrams.md`](architecture-diagrams.md).

## Known compatibility shims (documented, not silent)

`langchain_community==0.4.1`'s `Qdrant` vectorstore predates several breaking
changes in `qdrant-client==1.18.0` (`QdrantClient.search()` was renamed to
`query_points()`; `recreate_collection()` no longer accepts `init_from`).
`pebblo_integration.py` builds the Qdrant collection manually and patches a
thin `.search()` shim onto the client instance that forwards to
`query_points()`, and adds a one-field `NamedFakeEmbeddings` subclass so
`PebbloRetrievalQA`'s telemetry introspection (which expects an
`.model` attribute, present on real embedding classes like
`OpenAIEmbeddings` but not on `FakeEmbeddings`) doesn't crash. Both shims are
isolated to `pebblo_integration.py` -- no Pebblo or LangChain source is
modified, and the real `PebbloRetrievalQA` / `AuthContext` / `ChainInput` /
`set_enforcement_filters` code path runs unmocked. See that file's module
docstring for the full detail.

You will also see `Unable to reach server http://localhost:8000/...` warnings
in the output of `pebblo_integration.py` -- this is `PebbloRetrievalQA`'s own
(unmodified) telemetry client trying to reach a local Pebblo classifier
server that isn't running in this zero-infra demo. It is caught and logged as
a warning by Pebblo's own code, not a bug in this prototype.
