# Architecture diagrams

The two cost shapes this prototype is deliberately built to match: the naive path that re-proves
every query, and the compiled path that reads an already-materialized closure.

## Diagram 1 — current/naive path (CAP-1 baseline)

Prolog engine proving access by backtracking directly against the knowledge graph, on every query.
Red highlights the cost point that grows with the size of the fact base.

```mermaid
flowchart TB
    subgraph ING["Ingestion"]
        DOC["Documents"] --> CLASS["Entity / topic classifier"]
    end

    CLASS --> KG[("Knowledge Graph, KuzuDB")]

    subgraph QUERY["On every query"]
        USR["User / RAG query"] --> ENGINE["Prolog engine, SLD resolution + backtracking"]
        KG --> ENGINE
        ENGINE --> DEC["Access decision"]
    end

    ENGINE -.->|"re-proves the whole derivation chain, every time"| BOTTLENECK["Cost grows with the size of the fact base"]

    style ENGINE fill:#f4b6b6,stroke:#a33,stroke-width:2px
    style BOTTLENECK fill:#f4b6b6,stroke:#a33,stroke-width:1px,stroke-dasharray: 4 2
```

## Diagram 2 — evolved/compiled path (CAP-2 target)

Rules compiled once (compile-time); dynamic facts feed a graph with a materialized, incrementally
updated transitive closure (Zanzibar style); the real-time query only reads the already-computed
closure. Blue marks rule compilation, green marks the fast read path at query time.

```mermaid
flowchart TB
    subgraph COMPILE["Compile-time, stable rules"]
        RULES["Derivation rules, e.g. dept owns project owns doc"] --> COMPILER["Datalog compiler, Souffle / DDlog style"]
    end

    subgraph ING["Ingestion, dynamic facts"]
        DOC["Documents"] --> CLASS["Entity / topic classifier"]
        CLASS --> FACTS[("Facts: identities, hierarchy, ownership")]
    end

    COMPILER --> CLOSURE
    FACTS -->|"incremental update whenever a fact changes"| CLOSURE[("Relation graph with materialized transitive closure, Zanzibar style")]

    subgraph QUERY["On every query"]
        USR["User / RAG query"] --> CHECK["Access check, reads the pre-computed closure"]
        CLOSURE --> CHECK
        CHECK --> DEC["Access decision"]
    end

    style CLOSURE fill:#b7e4b7,stroke:#2a7a2a,stroke-width:2px
    style CHECK fill:#b7e4b7,stroke:#2a7a2a,stroke-width:2px
    style COMPILER fill:#cfe8ff,stroke:#2a5a9a,stroke-width:1px
```

## Where CAP-3 attaches

Neither diagram shows Pebblo's existing enforcement explicitly. CAP-3 sits downstream of the
"Access decision" node in both diagrams: the derivation layer's output (a grant/deny, or a derived
identity/permission set) is what Pebblo's existing `authorized_identities` membership filter and
deny-lists would consume, not a replacement for that filter.
