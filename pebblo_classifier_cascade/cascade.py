"""A cheap-first cascade for the deterministic half of entity classification.

The idea is not new and not mine: put the instrument that is cheapest and most
certain first, let it make final decisions, and only pass what it could not
settle to the next, more expensive instrument. What matters is that every stage
emits the SAME record shape, so a single evaluator can score all of them and the
routing itself becomes measurable.

Stages implemented here:

    0  triage           reject text that cannot contain a structured identifier
    1  validated        regex shape + checksum   -> final, precision ~1.0, cost ~0
    2  closed prefix    fixed-alphabet secrets   -> final, cost ~0
    3  contextual       needs surrounding words  -> decided by precedence rules

Stage 4 would be a trained NER for open-domain entities (person, address,
organization) and stage 5 an LLM for the residue. Neither is implemented here:
this module is about how much never needs to reach them.

Every finding carries the stage that produced it and a human-readable evidence
string, so a decision can be explained after the fact instead of only made.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from stdnum.us import ein as us_ein
from stdnum.us import rtn as us_rtn
from stdnum.us import ssn as us_ssn

from pebblo.entity_classifier.utils.regex_pattern import regex_secrets_patterns

# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    label: str
    start: int
    end: int
    stage: int
    score: float
    evidence: str

    @property
    def key(self) -> tuple:
        return (self.start, self.end, self.label)


# ---------------------------------------------------------------------------
# Stage 0 - triage
# ---------------------------------------------------------------------------

_STRUCTURED_HINT = re.compile(r"[0-9]|[A-Z]{4,}")


def triage(text: str) -> bool:
    """True if the text could possibly hold a structured identifier.

    Cheapest possible filter. A snippet with no digit and no run of capitals
    cannot contain an account number, a key or a national ID. Prose-only chunks
    are a large share of any real corpus, and every one of them skipped here is
    a model call that never happens downstream.
    """
    return bool(_STRUCTURED_HINT.search(text))


# ---------------------------------------------------------------------------
# Stage 1 - shape plus checksum. These decisions are final.
# ---------------------------------------------------------------------------


def _luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits if d.isdigit()]
    odd, even = nums[-1::-2], nums[-2::-2]
    total = sum(odd) + sum(sum(divmod(d * 2, 10)) for d in even)
    return total % 10 == 0


_VALIDATED = (
    # label, shape, validator, evidence when it passes
    (
        "us-ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        lambda v: us_ssn.is_valid(v),
        "stdnum.us.ssn check passed",
    ),
    (
        "credit-card-number",
        re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
        lambda v: _luhn_ok(v),
        "Luhn checksum passed",
    ),
    (
        # Not currently in the entity catalogue at all.
        "us-ein",
        re.compile(r"\b\d{2}-\d{7}\b"),
        lambda v: us_ein.is_valid(v),
        "stdnum.us.ein prefix is an issued range",
    ),
    (
        # ROUTING_NUMBER is already in the catalogue; this entry is here to ask
        # whether being in the catalogue means the check digit is verified.
        "bank-routing-number",
        re.compile(r"\b\d{9}\b"),
        lambda v: us_rtn.is_valid(v),
        "stdnum.us.rtn check digit passed",
    ),
    (
        # Not a checksum, but a closed grammar: an address either parses or it
        # does not, so it belongs with the certain things rather than with the
        # ones that need context to be believed.
        "email-address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        lambda v: v.count("@") == 1 and not v.startswith(".") and ".." not in v,
        "single at-sign, resolvable domain shape",
    ),
)


def stage_validated(text: str) -> list[Finding]:
    """Identifiers that can be checked against their own issuing rules.

    Not all of these are check digits. A credit card carries a Luhn digit and a
    CPF and CNPJ carry two each, so those are true self-proving values. A US SSN
    has no check digit at all: stdnum validates its allocation ranges instead,
    rejecting the 000, 666 and 900-plus area numbers that were never issued.
    Both kinds are treated the same way here because they share the property
    that matters: the decision is made from the value itself, not from the words
    around it.

    That property is the whole point of putting this stage first. A validated
    finding is context-independent, so it survives a table dump or a CSV where
    no label is written next to the value, which is exactly where sensitive data
    tends to leak. When validation passes the score is 1.0 and no later stage
    reconsiders; when it fails the candidate is dropped and never becomes a
    false positive.

    This is also the cheapest stage to extend. The EIN and routing number
    entries cost one line each, because python-stdnum is already a declared
    dependency of this project and is already used here for the US SSN.
    """
    out: list[Finding] = []
    for label, shape, validate, evidence in _VALIDATED:
        for match in shape.finditer(text):
            value = match.group(0)
            if validate(value):
                out.append(Finding(label, match.start(), match.end(), 1, 1.0, evidence))
    return out


# ---------------------------------------------------------------------------
# Stage 2 - closed-alphabet secrets
# ---------------------------------------------------------------------------

# Reuse the project's own patterns rather than rewriting them, so that the diff
# against current behaviour stays small and reviewable. Two are overridden:
#
#   azure-key-id    the shipped pattern contains an unsubstituted "%s" format
#                   placeholder, so it only matches text that literally holds
#                   the characters "%s". Replaced with the context word list.
#   aws-secret-key  the shipped pattern requires a trailing delimiter INSIDE the
#                   match, so a key at the end of a chunk is never found and a
#                   key mid-text reports one character too many. Replaced with a
#                   lookahead, which also fixes the off-by-one span.
_SECRET_OVERRIDES = {
    "azure-key-id": r"\b[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}\b",
    "aws-secret-key": r"\b([A-Za-z0-9+/]{40})(?=[\s'\"`]|$)",
}

_SECRET_CONTEXT = {
    "azure-key-id": ("azure", "azure_key", "azure_key_id", "tenant"),
    "azure-client-secret": ("azure", "client_secret", "client-secret"),
    "aws-access-key": ("aws", "access", "key"),
    "aws-secret-key": ("aws", "secret"),
    "github-token": ("github", "git", "token"),
    "github-finegrained-token": ("github", "git", "token"),
    "slack-token": ("slack", "token"),
    "google-api-key": ("google", "api", "key"),
}

_CONTEXT_WINDOW = 60


def _has_context(text: str, start: int, words: tuple[str, ...]) -> bool:
    window = text[max(0, start - _CONTEXT_WINDOW) : start].lower()
    return any(word in window for word in words)


def stage_closed_prefix(text: str, taken: list[Finding]) -> list[Finding]:
    """Credentials whose first characters come from a closed alphabet.

    `ghp_`, `AKIA`, `AIza` and friends are not guesses, they are issuer-assigned
    prefixes. Matching them is as cheap as stage 1 and nearly as certain, and
    nearby context words raise confidence the same way the existing analyzer
    does, only without an LLM in the path.
    """
    out: list[Finding] = []
    for label, shipped in regex_secrets_patterns.items():
        pattern = str(_SECRET_OVERRIDES.get(label, shipped))
        for match in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            start = match.start(1) if match.groups() else match.start()
            end = match.end(1) if match.groups() else match.end()
            if _overlaps_any(start, end, taken) or _overlaps_any(start, end, out):
                continue
            words = _SECRET_CONTEXT.get(label, ())
            near = _has_context(text, start, words)
            out.append(
                Finding(
                    label,
                    start,
                    end,
                    2,
                    0.9 if near else 0.55,
                    "issuer prefix"
                    + (
                        f" plus context word within {_CONTEXT_WINDOW} chars"
                        if near
                        else ", no context word nearby"
                    ),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Stage 3 - shape is ambiguous, context decides
# ---------------------------------------------------------------------------

_CONTEXTUAL = (
    (
        "us-passport-number",
        re.compile(r"\b\d{9}\b"),
        ("passport", "travel document"),
    ),
    (
        "us-drivers-license",
        re.compile(r"\b[A-Z]\d{7,8}\b"),
        ("driver", "driving licence", "driver's license", "dl number"),
    ),
)


def stage_contextual(text: str, taken: list[Finding]) -> list[Finding]:
    """Identifiers with no checksum and no distinctive alphabet.

    A bare nine-digit run is a passport number, a bank routing number, a ticket
    id or nothing at all. Shape alone cannot decide, so the surrounding words
    do, and when two labels still claim the same span the precedence rules below
    settle it deterministically instead of asking a model.
    """
    out: list[Finding] = []
    for label, shape, words in _CONTEXTUAL:
        for match in shape.finditer(text):
            if _overlaps_any(match.start(), match.end(), taken):
                continue
            if not _has_context(text, match.start(), words):
                continue
            out.append(
                Finding(
                    label,
                    match.start(),
                    match.end(),
                    3,
                    0.7,
                    f"ambiguous shape, disambiguated by context word within {_CONTEXT_WINDOW} chars",
                )
            )
    return out


# ---------------------------------------------------------------------------
# Precedence - replaces the LLM judge for overlapping spans
# ---------------------------------------------------------------------------


def _overlaps(a: Finding, b: Finding) -> bool:
    return max(a.start, b.start) < min(a.end, b.end)


def _overlaps_any(start: int, end: int, findings: list[Finding]) -> bool:
    return any(max(start, f.start) < min(end, f.end) for f in findings)


def resolve_precedence(findings: list[Finding]) -> tuple[list[Finding], list[str]]:
    """Settle overlapping claims by rule, and say why the winner won.

    The rules, in order:
        1. a validated finding beats an unvalidated one   (proof beats shape)
        2. a lower stage beats a higher one               (cheaper is surer here)
        3. a longer span beats a shorter one              (specificity)
        4. alphabetical on label                          (so ties are stable)

    Rule 4 exists only so the output never depends on iteration order. A tie
    that reaches it is a modelling gap worth logging, not a decision worth
    trusting.
    """
    ranked = sorted(
        findings,
        key=lambda f: (-f.score, f.stage, -(f.end - f.start), f.label),
    )
    kept: list[Finding] = []
    proofs: list[str] = []
    for candidate in ranked:
        loser_to = next((k for k in kept if _overlaps(k, candidate)), None)
        if loser_to is None:
            kept.append(candidate)
            continue
        proofs.append(
            f"{loser_to.label} beat {candidate.label} at [{candidate.start}:{candidate.end}]: "
            f"{loser_to.evidence} (score {loser_to.score}, stage {loser_to.stage}) "
            f"vs {candidate.evidence} (score {candidate.score}, stage {candidate.stage})"
        )
    return sorted(kept, key=lambda f: f.start), proofs


# ---------------------------------------------------------------------------


@dataclass
class Result:
    findings: list[Finding]
    proofs: list[str]
    triaged_out: bool


def analyze(text: str) -> Result:
    """Run the cascade over one snippet."""
    if not triage(text):
        return Result([], [], triaged_out=True)

    findings = stage_validated(text)
    findings += stage_closed_prefix(text, findings)
    findings += stage_contextual(text, findings)
    kept, proofs = resolve_precedence(findings)
    return Result(kept, proofs, triaged_out=False)
