"""pebblo_integration.py -- CAP-3: feeding a derived identity set into the
real, unmocked `PebbloRetrievalQA` enforcement path.

This is the point where the derivation layer attaches to Pebblo's existing
enforcement, per "Where CAP-3 attaches" in architecture-diagrams.md: neither
CAP-1 (Prolog) nor CAP-2 (Souffle) replaces Pebblo's `authorized_identities`
membership filter -- they compute the identity set that filter consumes.

Concretely:
  1. Pick an engine (`--engine prolog|souffle`, default souffle) and derive,
     for every (user, doc) pair in the seed graph, whether `grant/2` holds.
  2. For each doc, collect the set of users granted access (via ANY path --
     direct or multi-hop) into `authorized_identities` metadata.
  3. Build real `langchain_core.documents.Document` objects carrying that
     metadata, load them into an in-memory Qdrant collection (FakeEmbeddings,
     zero external services), and construct a real, unmocked
     `PebbloRetrievalQA.from_chain_type(...)` with a `FakeListLLM` (zero API
     keys).
  4. For a few different users, build a real `AuthContext`/`ChainInput`, call
     `.invoke()`, and separately call the retriever directly (after
     `set_enforcement_filters` runs, exactly as `PebbloRetrievalQA._get_docs`
     does internally) to print exactly which documents were granted vs.
     denied for that user -- the honest signal that enforcement actually
     happened, since `.invoke()` itself only returns the LLM's canned answer.

Compatibility shims (both isolated to this file, NOT edits to Pebblo or
LangChain source):

  - `qdrant-client` 1.18.0 removed `QdrantClient.search()` (renamed to
    `query_points()`); `langchain_community`'s `Qdrant` vectorstore (0.4.1)
    still calls the old `.search()` name, and its `from_documents()` path also
    passes a now-removed `init_from` kwarg into `recreate_collection()`. We
    build the Qdrant collection manually (`QdrantClient.create_collection` +
    `Qdrant(client=..., ...)` + `.add_documents(...)`) and monkeypatch a
    `.search()` shim onto the client instance that forwards to
    `query_points()`. This keeps the real `PebbloRetrievalQA` /
    `set_enforcement_filters` / `Qdrant` retrieval code path unmocked and
    exercised exactly as it runs in production -- only the client-library
    version gap is bridged.
  - `PebbloRetrievalQA.get_chain_details()` introspects
    `retriever.vectorstore._embeddings.model` for telemetry; `FakeEmbeddings`
    has no `.model` field. `NamedFakeEmbeddings` below is a one-field subclass
    that supplies it, so the real telemetry code path doesn't crash on a
    fake embeddings backend that no production embeddings class would lack.
"""

from __future__ import annotations

import argparse
import types
from typing import Dict, List, Set

from langchain_community.chains import PebbloRetrievalQA
from langchain_community.chains.pebblo_retrieval.enforcement_filters import (
    set_enforcement_filters,
)
from langchain_community.chains.pebblo_retrieval.models import AuthContext, ChainInput
from langchain_community.vectorstores.qdrant import Qdrant
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake import FakeListLLM
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from kg_store import build_and_export
from prolog_reasoner import PrologReasoner
from seed_data import SeedData, generate_seed_data
from souffle_engine import find_souffle_binary, load_grants, query as souffle_query, recompute

EMBEDDING_SIZE = 64


class NamedFakeEmbeddings(FakeEmbeddings):
    """FakeEmbeddings + a `.model` field so PebbloRetrievalQA's telemetry
    introspection (`get_chain_details`) doesn't AttributeError on a fake
    embeddings backend. See module docstring."""

    model: str = "fake-embeddings-derivation-demo"


def _patch_qdrant_client_search_compat(client: QdrantClient) -> None:
    """Bridge qdrant-client 1.18.0's removal of `.search()` (-> `.query_points()`)
    so langchain_community's (older) `Qdrant` vectorstore keeps working
    unmodified. See module docstring."""

    def _compat_search(
        self,
        collection_name,
        query_vector,
        query_filter=None,
        search_params=None,
        limit=10,
        offset=0,
        with_payload=True,
        with_vectors=False,
        score_threshold=None,
        consistency=None,
        **kwargs,
    ):
        if isinstance(query_vector, tuple):
            using, vector = query_vector
        else:
            using, vector = None, query_vector
        response = self.query_points(
            collection_name=collection_name,
            query=vector,
            using=using,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            consistency=consistency,
            **kwargs,
        )
        return response.points

    client.search = types.MethodType(_compat_search, client)


def derive_grants(engine: str, seed: SeedData) -> Dict[str, Set[str]]:
    """Brute-force every (user, doc) pair through the chosen engine's real
    grant/2 derivation and return {doc_id: {authorized user_ids}}.

    This is intentionally exhaustive (users x docs) rather than clever: the
    seed graph is small by design (synthetic demo data), and the point of
    this function is to turn the derivation layer's per-pair grant/deny
    verdicts into the flat `authorized_identities` list shape Pebblo's
    enforcement filter already knows how to consume.
    """
    grants_by_doc: Dict[str, Set[str]] = {doc: set() for doc in seed.docs}

    if engine == "prolog":
        import os
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pebblo-derivation-cap3-prolog-") as workdir:
            facts_pl = os.path.join(workdir, "facts.pl")
            store = build_and_export(seed, facts_pl, os.path.join(workdir, "facts"))
            store.close()
            reasoner = PrologReasoner(facts_pl)
            for user in seed.users:
                for doc in seed.docs:
                    if reasoner.grant(user, doc):
                        grants_by_doc[doc].add(user)

    elif engine == "souffle":
        import os
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pebblo-derivation-cap3-souffle-") as workdir:
            facts_dir = os.path.join(workdir, "facts")
            output_dir = os.path.join(workdir, "output")
            store = build_and_export(seed, os.path.join(workdir, "facts.pl"), facts_dir)
            store.close()
            souffle_bin = find_souffle_binary()
            recompute(facts_dir, output_dir, souffle_bin=souffle_bin)
            grants = load_grants(output_dir)
            for user in seed.users:
                for doc in seed.docs:
                    if souffle_query(grants, user, doc):
                        grants_by_doc[doc].add(user)
    else:
        raise ValueError(f"Unknown engine: {engine!r} (expected 'prolog' or 'souffle')")

    return grants_by_doc


def build_documents(grants_by_doc: Dict[str, Set[str]]) -> List[Document]:
    """Build synthetic Documents carrying the *derived* identity set as
    `authorized_identities` metadata -- the exact field Pebblo's real
    `_apply_qdrant_authorization_filter` intersects against `AuthContext.user_auth`.
    """
    documents = []
    for doc_id, authorized_users in grants_by_doc.items():
        documents.append(
            Document(
                page_content=(
                    f"Confidential content of '{doc_id}'. Only users whose derived "
                    f"access includes {sorted(authorized_users)} may read this."
                ),
                metadata={
                    "doc_id": doc_id,
                    "authorized_identities": sorted(authorized_users),
                },
            )
        )
    return documents


def build_vectorstore(documents: List[Document]) -> Qdrant:
    embeddings = NamedFakeEmbeddings(size=EMBEDDING_SIZE)
    client = QdrantClient(location=":memory:")
    _patch_qdrant_client_search_compat(client)
    client.create_collection(
        collection_name="derivation-layer-demo",
        vectors_config=rest.VectorParams(size=EMBEDDING_SIZE, distance=rest.Distance.COSINE),
    )
    vectordb = Qdrant(client=client, collection_name="derivation-layer-demo", embeddings=embeddings)
    vectordb.add_documents(documents)
    return vectordb


def run_demo(engine: str, n_chain: int) -> None:
    seed = generate_seed_data(n_chain)
    print(f"Deriving authorized_identities via engine={engine!r} (n_chain={n_chain})...")
    grants_by_doc = derive_grants(engine, seed)

    print("\nDerived authorized_identities per document:")
    for doc_id, users in grants_by_doc.items():
        print(f"  {doc_id}: {sorted(users)}")

    documents = build_documents(grants_by_doc)
    all_doc_ids = {d.metadata["doc_id"] for d in documents}

    vectordb = build_vectorstore(documents)
    llm = FakeListLLM(responses=["This is a canned answer from the fake LLM."] * 20)
    retriever = vectordb.as_retriever(search_kwargs={"k": len(documents) + 5})

    retrieval_chain = PebbloRetrievalQA.from_chain_type(
        llm=llm,
        app_name="pebblo-derivation-layer-demo",
        owner="derivation-layer-prototype",
        description=(
            "CAP-3 demo: authorized_identities fed from a Prolog/Souffle-derived "
            "multi-hop grant set into the real PebbloRetrievalQA enforcement path."
        ),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    print("\n--- Real PebbloRetrievalQA.invoke() calls, per user ---")
    for user in seed.users:
        auth_context = AuthContext(user_id=user, user_auth=[user])
        chain_input = ChainInput(
            query=f"What documents can {user} see? Summarize everything available.",
            auth_context=auth_context,
        )
        response = retrieval_chain.invoke(chain_input.dict())
        invoked_doc_ids = {d.metadata["doc_id"] for d in response["source_documents"]}

        # Also call the retriever directly with the enforcement filters set,
        # exactly as PebbloRetrievalQA._get_docs does internally, so we have
        # an independent, explicit view of what was granted vs. denied (the
        # chain's own return value is just the LLM's canned text answer).
        set_enforcement_filters(retriever, auth_context, None)
        directly_retrieved = retriever.invoke(chain_input.query)
        granted_doc_ids = {d.metadata["doc_id"] for d in directly_retrieved}
        denied_doc_ids = all_doc_ids - granted_doc_ids

        # Not a bare `assert`: this is the one check that actually proves CAP-3's
        # acceptance criterion, and `assert` is stripped entirely under `python -O`,
        # which would let a broken enforcement path print output and exit 0.
        if granted_doc_ids != invoked_doc_ids:
            raise AssertionError(
                "chain.invoke() source_documents should match the directly-filtered "
                "retriever result -- enforcement filters must be applied before the "
                "retriever call in both cases"
            )

        print(f"\nUser: {user}  (user_auth=[{user!r}])")
        print(f"  LLM answer      : {response['result']}")
        print(f"  GRANTED docs    : {sorted(granted_doc_ids) or '(none)'}")
        print(f"  DENIED docs     : {sorted(denied_doc_ids) or '(none)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        choices=["prolog", "souffle"],
        default="souffle",
        help="Which derivation engine's grant/2 output to feed into PebbloRetrievalQA",
    )
    parser.add_argument(
        "--n-chain",
        type=int,
        default=6,
        help="Chain length for the seed graph (kept small here; see benchmark.py for scaling)",
    )
    args = parser.parse_args()
    run_demo(args.engine, args.n_chain)
