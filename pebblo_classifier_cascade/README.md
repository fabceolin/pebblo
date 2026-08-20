# A cheap-first cascade for entity classification

**What this is.** A measurement harness and a working prototype, written against
Pebblo's own entity classifier. It answers one question with numbers instead of
opinion: how much of PII detection can be settled by deterministic instruments
that cost nothing, before a trained model or an LLM is asked anything at all?

**The short answer, measured:** on a corpus of 10 documents with 16 known
findings, the current deterministic path recovers **9 of 16** with **no false
positives**. Reordering the same work as a cascade, plus two one-line pattern
fixes and one new stage, recovers **15 of 16**, still with **no false
positives** and still with **zero model calls**.

```
                          recall    precision   LLM calls
shipped (use_llm off)      0.56       1.00          0
deterministic cascade      0.94       1.00          0
```

Everything below is reproducible with one command. See [Running it](#running-it).

---

## Why the precision column matters most

The existing validation layer is doing real work, and that is the finding to
state first. Three of the ten documents are traps: identifiers with the right
shape and the wrong check digits, and digit runs sitting inside decimals and
batch ids. A shape-only matcher reports all of them. **The shipped classifier
reported none.** `validate_extracted_data` and `is_not_part_of_decimal` are
earning their place.

So this is not a proposal to replace the deterministic layer. It is a proposal
to put more weight on it, because it is already the most trustworthy thing in
the pipeline and it is carrying less than it could.

---

## The cascade

```mermaid
flowchart TD
    S["snippet"] --> S0{"stage 0<br/>triage"}
    S0 -->|"no digit, no capital run<br/>cannot hold an identifier"| OUT["skipped<br/>cost 0"]
    S0 --> S1{"stage 1<br/>shape + issuing rules"}
    S1 -->|"Luhn, stdnum US and BR<br/>card, SSN, CPF, CNPJ, email"| D1["FINAL · 8 of 15<br/>precision 1.0 · cost 0"]
    S1 --> S2{"stage 2<br/>closed alphabet"}
    S2 -->|"issuer prefixes<br/>ghp_, AKIA, AIza, xoxb"| D2["FINAL · 6 of 15<br/>cost 0"]
    S2 --> S3{"stage 3<br/>context decides"}
    S3 -->|"ambiguous shape<br/>passport, licence"| D3["1 of 15<br/>cost 0"]
    S3 --> S4["stage 4 · trained NER<br/>person, address, org"]
    S4 --> S5["stage 5 · LLM<br/>residue only"]
    D1 --> P["precedence rules<br/>deterministic, emits proof"]
    D2 --> P
    D3 --> P
    P --> R["finding: label, span, score,<br/>stage, evidence"]

    style D1 fill:#1b5e20,color:#fff
    style D2 fill:#2e7d32,color:#fff
    style D3 fill:#558b2f,color:#fff
    style S4 stroke-dasharray: 5 5
    style S5 stroke-dasharray: 5 5
```

Stages 4 and 5 are dashed because they are **not implemented here**. That is the
result: on this corpus nothing reached them. In production they would own the
open-domain entities that no rule can settle, and the point of the first three
stages is to decide how small that residue is.

Two properties make the cascade measurable rather than merely tidy:

**Every stage emits the same record.** Label, span, score, stage, evidence. One
evaluator scores all of them identically, so the routing itself can be scored:
the "resolved by stage" line in the output is the economics of the design.

**Precedence is declarative and explains itself.** When two labels claim the
same span, four ordered rules settle it (validated beats unvalidated, lower
stage beats higher, longer span beats shorter, then alphabetical so that ties
are stable), and the winner carries the reason. This is the same job the current
`judge_entity` sends to an LLM, done as rules, at no cost, reproducibly.

---

## What the corpus found

The corpus is 10 documents, each written to answer one question, with gold spans
recorded by the same builder that writes the text, so there is no hand
annotation and no annotation error.

| # | finding | evidence |
|---|---|---|
| 1 | **`azure-key-id` never matches anything.** The shipped pattern contains an unsubstituted `%s` format placeholder, so it only fires on text that literally contains the characters `%s`. | recall 0.00 on a real Azure Key ID; fixed pattern recovers it |
| 2 | **A secret at the end of a chunk is invisible.** The `aws-secret-key` pattern requires a trailing delimiter inside the match, so a key with nothing after it never matches. The same cause makes mid-text spans one character too long. | recall 0.50, and `+1 char` boundary drift on the one it does find |
| 3 | **Detection without a validator depends on the label being written next to the value.** The same SSN is found in prose ("His SSN is ...") and missed in a table row where the word never appears. The credit card in the same row *is* found, because Luhn promotes it to full confidence regardless of context. | `bare_identifiers` vs `us_identity` |
| 4 | **Non-US national identifiers are invisible**, in English documents. A CNPJ and a CPF in an ordinary LATAM onboarding note are not detected, because the catalogue has no concept for them. `python-stdnum` is already a declared dependency and already validates both. | recall 0.00 → 1.00, no new dependency |
| 5 | **Overlap resolution never runs on the case built for it.** A nine-digit passport number is not detected at all, so the LLM judge is never consulted. Adding it back at stage 3 makes the overlap real and lets the precedence rules settle it. | recall 0.00 → 1.00 |
| 6 | **Phone numbers are missed by both.** Not fixed here. | recall 0.00 in both columns |

Finding 3 is the one worth arguing about, because it generalises. Validation
does not only buy precision, it buys **context independence**, and unlabelled
tabular data is exactly where sensitive values escape.

Finding 6 is listed because it is a miss on both sides. The cascade does not fix
everything, and a table that showed only wins would not be worth reading.

---

## What this does not show

- **The corpus is 10 targeted cases, not a sample.** Read the per-label numbers
  as unit tests with a score. They say nothing about accuracy on your data, and
  a corpus that a proposal is designed against will always flatter it.
- **Only the deterministic path was measured** (`use_llm` off). The LLM
  recognizer and the topic classifier were not exercised, so nothing here speaks
  to what they add.
- **`daxa-ai/pebblo-classifier-v2` and `pebblo_classifier_v3` are private**, so
  the topic side could not be run at all from a clean clone.
- **The cascade is not faster than the current code on this corpus**, and no
  latency claim is made. The claim is about what never needs to reach a model,
  which is a different axis.
- **One of these numbers was wrong before it was right.** The first version of
  the corpus asserted that `123-45-6789` was an invalid SSN. It is valid, and
  the harness caught the mistake in its own gold before it caught anything in
  the classifier. That is the argument for having a harness at all.

---

## What I would want to measure next, with real data

1. **What fraction of snippets reaches each stage** on a production corpus. On
   this one nothing reached a model, which is an artifact of the corpus, not a
   result. The real number is the one that sizes the bill.
2. **The two error regimes, separately.** A false positive during ingestion is a
   noisy report. A false positive at retrieval time blocks a legitimate answer.
   They currently share thresholds and probably should not.
3. **Per-generator recall, if the training data is synthetic.** In a previous
   project I tagged provenance on every span and found one generator at 99%
   recall on a class where another was at 27%. Without the tag it just looks
   like a worse model.

---

## Running it

Requires the project's own dependencies, plus a spaCy English model for the
shipped classifier (`python -m spacy download en_core_web_lg`; note that nothing
in the repository installs it today).

```bash
python -m pebblo_classifier_cascade.evaluate           # both, side by side
python -m pebblo_classifier_cascade.evaluate --json    # machine readable
python -m pebblo_classifier_cascade.corpus             # show the gold corpus
```

| file | what it holds |
|---|---|
| `corpus.py` | the documents and their gold spans, built together |
| `cascade.py` | stages 0 to 3 and the precedence rules |
| `evaluate.py` | scoring, and the adapter to the shipped classifier |

The two pattern fixes are isolated in `_SECRET_OVERRIDES` in `cascade.py`, marked
with the reason for each, so they can be lifted into `regex_pattern.py`
independently of anything else here.
