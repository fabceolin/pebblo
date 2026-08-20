"""Synthetic evaluation corpus with ground truth known by construction.

Every sensitive value is inserted by a builder that records its exact offsets,
so the gold annotation is produced by the same code that produces the text.
There is no manual labelling step and therefore no labelling error.

This corpus is deliberately NOT a representative sample of real documents. It is
a set of targeted cases, each one written to answer a single question about the
detector: does it validate checksums, does it survive a value at the end of a
snippet, does it resolve an overlap, does it see anything outside the US. Read
the per-entity numbers as unit tests with a score, not as production accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """One expected finding, with the offsets the detector must reproduce."""

    start: int
    end: int
    label: str
    note: str = ""


@dataclass(frozen=True)
class Decoy:
    """A value that looks sensitive but must not be reported."""

    start: int
    end: int
    note: str


@dataclass
class Document:
    name: str
    text: str
    spans: list[Span]
    decoys: list[Decoy]
    question: str = ""

    def decoy_at(self, start: int, end: int) -> Decoy | None:
        """The decoy a detection overlaps, if any. Used to explain a false positive."""
        for decoy in self.decoys:
            if max(start, decoy.start) < min(end, decoy.end):
                return decoy
        return None


class _Builder:
    """Accumulates text while recording the offset of every inserted value."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._spans: list[Span] = []
        self._decoys: list[Decoy] = []
        self._pos = 0

    def add(self, chunk: str) -> "_Builder":
        """Append plain text that carries no expected finding."""
        self._parts.append(chunk)
        self._pos += len(chunk)
        return self

    def pii(self, value: str, label: str, note: str = "") -> "_Builder":
        """Append a value that the detector is expected to find, and record it."""
        start = self._pos
        self._parts.append(value)
        self._pos += len(value)
        self._spans.append(Span(start, self._pos, label, note))
        return self

    def decoy(self, value: str, note: str = "") -> "_Builder":
        """Append a value that LOOKS sensitive but must NOT be reported.

        Decoys carry no span, so any detection over them counts as a false
        positive. This is how precision gets measured without a human labeller.
        """
        start = self._pos
        self._parts.append(value)
        self._pos += len(value)
        self._decoys.append(Decoy(start, self._pos, note))
        return self

    def build(self, name: str, question: str) -> Document:
        return Document(
            name=name,
            text="".join(self._parts),
            spans=list(self._spans),
            decoys=list(self._decoys),
            question=question,
        )


# ---------------------------------------------------------------------------
# Cases. One document per question.
# ---------------------------------------------------------------------------


def _us_identity() -> Document:
    """Baseline: valid US values with the context words the enhancer expects."""
    return (
        _Builder()
        .add("Employee record for the benefits team.\nHis SSN is ")
        .pii("222-85-4836", "us-ssn", "valid per stdnum.us.ssn")
        .add(" and his American Express card number is ")
        .pii("371449635398431", "credit-card-number", "passes Luhn")
        .add(".\nContact him at ")
        .pii("sachin.p@example.com", "email-address")
        .add(" or on ")
        .pii("+1-555-123-4567", "phone-number")
        .add(".\n")
        .build("us_identity", "Does the happy path work at all?")
    )


def _us_bad_checksums() -> Document:
    """Precision probe: correct SHAPE, invalid CHECKSUM. Expected findings: zero.

    A regex that only matches the shape reports all of these. A detector that
    validates rejects all of them. This document separates the two.
    """
    return (
        _Builder()
        .add("Ticket #4471: the customer typed the wrong digits.\nSSN on file: ")
        .decoy("666-45-6789", "SSN shape, invalid area number per stdnum")
        .add("\nCard on file: ")
        .decoy("371449635398432", "last digit changed, fails Luhn")
        .add("\nSecond card: ")
        .decoy("4111111111111112", "fails Luhn")
        .add("\nPlease ask them to re-enter.\n")
        .build("us_bad_checksums", "Are checksums actually enforced?")
    )


def _bare_identifiers() -> Document:
    """Valid identifiers with no label spelled out anywhere near them.

    This is a table dump, an exported form, a CSV pasted into a ticket. The
    values are exactly as valid as in `us_identity`, but the words "SSN" and
    "card" never appear. Any detector that leans on context words to clear its
    confidence threshold will go quiet here, and that is worth knowing, because
    unlabelled tabular data is where sensitive values usually leak.
    """
    return (
        _Builder()
        .add("Row 118 | ")
        .pii("Alvarez, M.", "person-name", "abbreviated, in a table cell")
        .add(" | ")
        .pii("222-85-4836", "us-ssn", "same value as us_identity, no context word")
        .add(" | ")
        .pii("371449635398431", "credit-card-number", "no context word")
        .add(" | active | 2024-03-12\n")
        .build("bare_identifiers", "Does detection depend on the label being written?")
    )


def _secrets_midtext() -> Document:
    """Credentials with text after them, the easy position for the regexes."""
    return (
        _Builder()
        .add("Rotate these before Friday.\nAWS Access Key is: ")
        .pii("AKIAQIPT4PDORIRTV6PH", "aws-access-key")
        .add("\nAWS Secret Key is: ")
        .pii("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", "aws-secret-key")
        .add("\nGithub Token is: ")
        .pii(
            "ghp_hgu657yiujgwfrtigu3ver238765tyuhygvtrder6t7g",
            "github-token",
        )
        .add("\nGoogle API key: ")
        .pii("AIzaSyB_tWrbmfWx8g2bzL7Vhq7znuTUn0JPKmY", "google-api-key")
        .add("\nDone.\n")
        .build("secrets_midtext", "Do the secret patterns fire in the easy case?")
    )


def _secret_at_end() -> Document:
    """Same AWS secret key, but as the last characters of the snippet.

    Ingestion splits documents into chunks, so 'last thing in the snippet' is a
    common position, not an exotic one.
    """
    return (
        _Builder()
        .add("Reminder, the staging secret is ")
        .pii("PdlTex+/R1i+z5THgLWOusBaj6FmsB6O5W+eo78u", "aws-secret-key")
        .build("secret_at_end", "Does position in the chunk change detection?")
    )


def _azure_key() -> Document:
    """A real Azure Key ID, presented with its context word."""
    return (
        _Builder()
        .add("Infrastructure notes.\nazure_key_id for the tenant is ")
        .pii("c4cb6f91-15a7-4e6d-a824-abcdef012345", "azure-key-id")
        .add("\nKeep it out of the wiki.\n")
        .build("azure_key", "Is the Azure Key ID pattern reachable at all?")
    )


def _overlap() -> Document:
    """One number that two recognizers both claim.

    A US passport number and a US driver's license have overlapping shapes. The
    question is not who is right in general, it is whether the system resolves
    the conflict the same way twice.
    """
    return (
        _Builder()
        .add("Travel desk.\nHer passport number is ")
        .pii("331410736", "us-passport-number", "also matches driver-license shape")
        .add(" and the file was opened on 12 March 2024.\n")
        .build("overlap", "Is overlap resolution deterministic?")
    )


def _decimal_trap() -> Document:
    """Digit runs embedded in decimals and identifiers. Expected findings: zero."""
    return (
        _Builder()
        .add("Q3 reconciliation.\nVariance was ")
        .decoy("1222.8548369", "SSN-shaped run inside a decimal")
        .add(" against forecast, and the batch id is ")
        .decoy("4111111111111111000", "card-shaped run inside a longer number")
        .add(".\n")
        .build("decimal_trap", "Are digit runs inside numbers excluded?")
    )


def _business_identifiers() -> Document:
    """A routine vendor record: an EIN and a bank routing number.

    These two probe different things.

    The EIN is on every W-9 and every vendor master record in the country, and
    the catalogue has no concept for it at all, so it is a pure coverage gap.

    The routing number is the harder case, because `ROUTING_NUMBER` IS in the
    catalogue. It carries a real check digit, so the question is not whether the
    entity is supported but whether support means validating or only matching.
    The value below is the same one used in this project's own NER prompt
    examples.
    """
    return (
        _Builder()
        .add("Vendor master record, accounts payable.\nFederal tax ID (EIN): ")
        .pii("91-1144442", "us-ein", "valid per stdnum.us.ein")
        .add("\nSettlement account routing number: ")
        .pii("021000021", "bank-routing-number", "valid check digit per stdnum.us.rtn")
        .add("\nRemittance advice to ")
        .pii("ap.vendors@example.com", "email-address")
        .add("\n")
        .build("business_identifiers", "Are common US business IDs covered?")
    )


def _business_bad_checksums() -> Document:
    """The same two identifier types, invalid. Expected findings: zero.

    This is the control for the document above. Adding coverage is only worth
    anything if the new coverage rejects bad values, otherwise a shape-only
    pattern would buy recall by manufacturing false positives.
    """
    return (
        _Builder()
        .add("Vendor onboarding failed validation at the bank.\nSubmitted EIN: ")
        .decoy("00-1144442", "EIN shape, prefix never issued")
        .add("\nSubmitted routing number: ")
        .decoy("011000016", "routing shape, check digit fails")
        .add("\nRequest corrected banking details.\n")
        .build("business_bad_checksums", "Does new coverage validate, or just match?")
    )


def _open_domain() -> Document:
    """Sensitive content with no pattern to match: a person and an employer.

    Nothing here has a shape, a check digit or an issuer prefix. A name is a name
    because of what it means, not because of how it is spelled, so no amount of
    regex reaches it. This is the case a trained NER exists for, and it is here to
    make the cascade pay for that stage rather than pretend the need away.
    """
    return (
        _Builder()
        .add("Grievance intake note, confidential.\nThe complainant is ")
        .pii("Marcus Whitfield", "person-name", "open domain, no pattern to match")
        .add(", currently employed by ")
        .pii("Aldridge Financial Group", "organization", "open domain")
        .add(" in the compliance team. He asked that his manager not be informed.\n")
        .build("open_domain", "What needs a trained model rather than a rule?")
    )


def _unknown_scheme() -> Document:
    """An internal identifier scheme that no catalogue could know in advance.

    Every enterprise mints its own: case numbers, badge numbers, member ids. They
    carry no public check digit and no issuer prefix, so rules cannot know them
    and a NER trained on public PII has never seen them either. What marks this
    one as sensitive is the sentence around it.

    This is the residue the cascade is designed to hand to an LLM, and it is here
    to measure how much of the corpus actually gets that far.
    """
    return (
        _Builder()
        .add("Case file, HR investigations.\nThe employee badge on record is ")
        .pii("EMP-2024-88371", "internal-identifier", "site-specific scheme")
        .add(" and the related grievance reference is ")
        .pii("GRV/7741/B", "internal-identifier", "site-specific scheme")
        .add(".\nDo not circulate outside the panel.\n")
        .build("unknown_scheme", "What reaches the most expensive stage?")
    )


def _prose_only() -> Document:
    """Ordinary prose with nothing sensitive and nothing structured.

    Expected findings: zero, and more importantly, expected cost: zero. In a real
    corpus most chunks look like this, and the cheapest useful thing a pipeline
    can do is recognise them before spending anything.
    """
    return (
        _Builder()
        .add(
            "Meeting notes. The team agreed to revisit the onboarding flow next "
            "quarter, once the current migration has settled. No decisions were "
            "recorded, and the group will reconvene after the summer break to "
            "review whether the approach still makes sense.\n"
        )
        .build("prose_only", "Can cheap triage keep prose away from the models?")
    )


def build_corpus() -> list[Document]:
    """The full corpus, in a stable order."""
    return [
        _us_identity(),
        _bare_identifiers(),
        _us_bad_checksums(),
        _secrets_midtext(),
        _secret_at_end(),
        _azure_key(),
        _overlap(),
        _decimal_trap(),
        _business_identifiers(),
        _business_bad_checksums(),
        _open_domain(),
        _unknown_scheme(),
        _prose_only(),
    ]


def gold_by_label(corpus: list[Document]) -> dict[str, int]:
    """How many findings are expected per label across the corpus."""
    counts: dict[str, int] = {}
    for doc in corpus:
        for span in doc.spans:
            counts[span.label] = counts.get(span.label, 0) + 1
    return counts


if __name__ == "__main__":
    corpus = build_corpus()
    total = sum(len(d.spans) for d in corpus)
    print(f"{len(corpus)} documents, {total} expected findings\n")
    for doc in corpus:
        print(f"  {doc.name:20} {len(doc.spans):>2} findings   {doc.question}")
        for span in doc.spans:
            excerpt = doc.text[span.start : span.end]
            assert excerpt, "empty span"
            print(f"      {span.label:22} [{span.start}:{span.end}] {excerpt!r}")
