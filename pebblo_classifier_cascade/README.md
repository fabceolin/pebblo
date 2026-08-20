# A cheap-first cascade for entity classification

**What this is.** A measurement harness and a working prototype, written against
Pebblo's own entity classifier. It answers one question with numbers instead of
opinion: how much of PII detection can be settled by deterministic instruments
that cost nothing, before a trained model or an LLM is asked anything at all?

**The short answer, measured** on a corpus of 10 documents holding 16 known
findings, in three configurations:

```
                                  recall  precision   wall, 10 docs   LLM calls
shipped, no LLM reachable          0.50      1.00           1.011 s       1
shipped, judge LLM reachable       0.56      0.90          63.564 s       1
deterministic cascade              0.94      1.00           0.002 s       0
```

Reading the rows in order: with `use_llm` off and no endpoint available, the
classifier still tries to call one, and quietly loses a whole document when it
fails. Give it a healthy endpoint and it recovers one finding, spends 63 seconds
doing it, and picks the wrong label on another. Do the same work as a cascade of
deterministic stages and 15 of the 16 findings resolve with no model in the path
at all.

Everything below is reproducible with one command. See [Running it](#running-it).

---

## First, the thing that is working

The existing validation layer is sound, and that is the finding to state before
any other. Three of the ten documents are traps: identifiers with the right
shape and the wrong check digits, and digit runs sitting inside decimals and
batch ids. A shape-only matcher reports all of them. **The shipped classifier
reported none of them.** `validate_extracted_data` and `is_not_part_of_decimal`
are earning their place.

So this is not a proposal to replace the deterministic layer. It is a proposal
to put more weight on it, because it is already the most trustworthy component
in the pipeline and it is currently carrying less than it could.

---

## The finding I would want to see first

**When the overlap judge cannot reach its LLM, a document with sensitive data in
it is reported as clean. No exception surfaces.**

The chain, reproduced end to end by the harness:

1. A snippet contains two entity spans that overlap.
2. `analyze_response` calls `judge_results` to resolve them. That call is
   **unconditional**: there is no `use_llm` guard on it, so the deterministic
   configuration still has an LLM on its critical path.
3. The endpoint is unreachable, `generate()` returns `None`, and
   `ast.literal_eval(None)` raises.
4. `presidio_entity_classifier_and_anonymizer` catches it and returns a
   **three-value tuple**, where its success path returns four, with `entities`
   already empty.
5. `doc_helper` and `classification` both unpack four values, so they get a
   `ValueError` that names nothing about the real cause.
6. `doc_helper` catches that too, and returns `entityCount=0`.

The document is filed as containing nothing sensitive.

Two properties make this worse than an ordinary bug. The trigger is **span
overlap**, so the denser the sensitive data in a snippet, the likelier the
silence. And the blast radius is the **whole document**: in the run below, the
e-mail address in that document was perfectly detectable and was lost with
everything else, which is why `email-address` shows 0.50 in the shipped column.

This is a fail-open failure on a control whose entire job is to not fail open,
in a configuration the operator explicitly selected. With a healthy endpoint it
never fires, which is presumably why it has not been seen.

The cascade's answer is that overlap resolution should not be a network call at
all. Four ordered precedence rules settle it locally and record why the winner
won.

---

## What the judge does when it *can* reach a model

Giving the judge a healthy endpoint removes the silent failure, so it is the
fairer comparison and the more interesting one. The document that triggers it
contains `021000021`, which two recognizers both claim: `ROUTING_NUMBER` and
`US_BANK_NUMBER`. The judge was asked to pick.

It answered **`us-bank-account-number`**, and dropped the routing number.

That value is a real Federal Reserve routing number whose check digit validates,
and it is the same value this repository's own NER prompt lists under
`BANK_ROUTING_NUMBER` in its examples. The correct answer was available from the
number itself, and it is also written into the project's own prompt library.

The call took **63.4 seconds**, and the other nine documents together took under
a tenth of a second. That shape matters more than the absolute number: LLM cost
here is not spread evenly, it lands entirely on documents with overlapping
spans, which are the documents with the densest sensitive data. This is tail
latency that arrives exactly when the content is most sensitive.

In the cascade the same ambiguity never reaches a judge, because the check digit
settles it first, in microseconds. Two nine-digit runs in this corpus show both
directions of that:

```
021000021   rtn check digit passes  -> claimed at stage 1 as bank-routing-number
331410736   rtn check digit fails   -> released by stage 1, falls to stage 3,
                                       where "passport" nearby claims it
```

Validation is doing double duty there: it claims the value it can prove and
releases the one it cannot, which is what leaves the genuinely ambiguous case
for context to decide.

Worth stating plainly: **the precedence rules never fired on this corpus.** Zero
proofs were emitted, because validation resolved every conflict before one could
form. The rules are there for the cases this corpus does not contain, and on
this evidence they are untested.

**The honest caveat, which matters:** 63.4 s is a 35B-parameter reasoning model
quantized to IQ4_XS, running on the hardware named under
[Running it](#running-it), answering one request with no batching. It is not
your production model and the absolute number should not be read as yours. What
survives the caveat is structural: an overlap that a check digit decides in
microseconds was routed to a language model, which was slower by orders of
magnitude and got it wrong. A smaller model would be faster; it would not make
the routing correct.

---

## The cascade

```mermaid
flowchart TD
    S["snippet"] --> S0{"stage 0<br/>triage"}
    S0 -->|"no digit, no capital run<br/>cannot hold an identifier"| OUT["skipped<br/>cost 0"]
    S0 --> S1{"stage 1<br/>shape + issuing rules"}
    S1 -->|"Luhn, stdnum SSN EIN RTN<br/>card, e-mail"| D1["FINAL · 8 of 15<br/>context-independent · cost 0"]
    S1 --> S2{"stage 2<br/>closed alphabet"}
    S2 -->|"issuer prefixes<br/>ghp_, AKIA, AIza, xoxb"| D2["FINAL · 6 of 15<br/>cost 0"]
    S2 --> S3{"stage 3<br/>context decides"}
    S3 -->|"ambiguous shape<br/>passport, licence"| D3["1 of 15<br/>cost 0"]
    S3 --> S4["stage 4 · trained NER<br/>person, address, org"]
    S4 --> S5["stage 5 · LLM<br/>residue only"]
    D1 --> P["precedence rules<br/>local, deterministic, emits proof"]
    D2 --> P
    D3 --> P
    P --> R["finding: label, span, score,<br/>stage, evidence"]

    style D1 fill:#1b5e20,color:#fff
    style D2 fill:#2e7d32,color:#fff
    style D3 fill:#558b2f,color:#fff
    style S4 stroke-dasharray: 5 5
    style S5 stroke-dasharray: 5 5
```

Stages 4 and 5 are dashed because they are **not implemented**. That is the
result, not an omission: on this corpus nothing reached them. In production they
would own the open-domain entities that no rule can settle, and the job of the
first three stages is to make that residue small and known.

Two properties make the cascade measurable rather than merely tidy:

**Every stage emits the same record.** Label, span, score, stage, evidence. One
evaluator scores all of them identically, so the routing itself gets scored: the
"resolved by stage" line in the output is the economics of the design, and it is
the number that would size the bill on a real corpus.

**Precedence is declarative and explains itself.** Validated beats unvalidated,
lower stage beats higher, longer span beats shorter, then alphabetical so ties
are stable. The winner carries its reason. A tie that reaches the fourth rule is
a modelling gap worth logging, not a decision worth trusting.

---

## What else the corpus found

| finding | evidence |
|---|---|
| **`azure-key-id` never matches anything.** The shipped pattern carries an unsubstituted `%s` format placeholder, so it only fires on text that literally contains the characters `%s`. | recall 0.00 against a real Azure Key ID; the fixed pattern recovers it |
| **A secret at the end of a chunk is invisible.** `aws-secret-key` requires a trailing delimiter inside the match, so a key with nothing after it never matches. The same cause makes mid-text spans one character too long. | recall 0.50, plus `+1 char` boundary drift on the one it does find |
| **Without a validator, detection depends on the label being written next to the value.** The same SSN is found in prose ("His SSN is ...") and missed in a table row where the word never appears. The credit card in that same row *is* found, because Luhn promotes it to full confidence regardless of context. | `bare_identifiers` vs `us_identity` |
| **EIN is not in the catalogue**, though it appears on every W-9 and vendor master record. `python-stdnum` is already a declared dependency and validates it in one line. | recall 0.00 → 1.00, no new dependency |
| **`ROUTING_NUMBER` is in the catalogue but the check digit is not verified.** Being supported and being validated are different things. | recall 0.00 → 1.00 |
| **The nine-digit passport case is never detected**, so overlap resolution never runs on the case built for it. | recall 0.00 → 1.00 |
| **Phone numbers are missed by both.** Not fixed here. | recall 0.00 in both columns |

The third row is the one that generalises. Validation does not only buy
precision, it buys **context independence**, and unlabelled tabular data is
exactly where sensitive values escape.

The last row is listed because it is a miss on both sides. A table showing only
wins would not be worth reading.

---

## What this does not show

- **The corpus is 10 targeted cases, not a sample.** Read the per-label numbers
  as unit tests with a score. They say nothing about accuracy on real data, and
  a corpus written alongside a proposal will always flatter it.
- **Only the deterministic path was measured** (`use_llm` off). Nothing here
  speaks to what the LLM recognizer adds when it is switched on and healthy.
- **The fail-open chain needs an unreachable endpoint.** With a working LLM the
  judge returns and that particular failure does not occur.
- **The topic classifier was not measured at all**, because
  `daxa-ai/pebblo-classifier-v2` and `pebblo_classifier_v3` are private and a
  clean clone cannot load them.
- **The judge was driven by a substitute model**, not yours: a 35B-A3B reasoning
  model at IQ4_XS on local hardware. One run, temperature 0, no batching. The
  wrong-label result is one sample on one document, and a different model may
  well answer correctly. Treat the latency figure as illustrative of shape, not
  as a measurement of your stack.
- **The cascade's 0.002 s covers only stages 0 to 3.** A real deployment would
  add a trained NER for open-domain entities, and that is not free. The claim is
  about what never needs to reach it.
- **One of these numbers was wrong before it was right.** The first version of
  this corpus asserted that `123-45-6789` was an invalid SSN. It is valid, and
  the harness caught the error in its own gold before it caught anything in the
  classifier. That is the argument for having a harness at all.

---

## What I would want to measure next, with real data

1. **What fraction of snippets reaches each stage** on a production corpus. On
   this one nothing reached a model, which is an artifact of the corpus rather
   than a result. The real number is the one that sizes the bill.
2. **The two error regimes, separately.** A false positive during ingestion is a
   noisy report; a false positive at retrieval time blocks a legitimate answer.
   They currently share thresholds, and the fail-open path above suggests the
   failure modes deserve separating too.
3. **Per-generator recall, if training data is synthetic.** On an earlier project
   I tagged provenance on every span and found one generator at 99% recall on a
   class where another sat at 27%. Without the tag that just looks like a worse
   model.
4. **Coverage beyond the US catalogue.** The EIN gap above is the domestic case
   of a general one: any customer with international counterparties has
   identifiers in their documents that the catalogue has no concept for, and
   `stdnum` already validates most national schemes.

---

## Running it

Requires the project's own dependencies, plus a spaCy English model for the
shipped classifier (`python -m spacy download en_core_web_lg`; nothing in the
repository installs it today).

```bash
python -m pebblo_classifier_cascade.evaluate           # both, side by side
python -m pebblo_classifier_cascade.evaluate --json    # machine readable
python -m pebblo_classifier_cascade.corpus             # print the gold corpus

# to give the overlap judge a reachable endpoint, any OpenAI-compatible one:
API_BASE_URL=http://localhost:8000/v1 MODEL_NAME=your-model \
  python -m pebblo_classifier_cascade.evaluate --with-llm
```

**Where the numbers came from.** Every figure above was measured, none is
estimated. The classifier and the cascade ran on an Intel i3-10105, 8 threads,
Linux 6.8, Python 3.12, with the project's pinned dependencies. The judge model
was `Qwen3.6-35B-A3B` at `UD-IQ4_XS`, served by Ollama on the same host, which
carries 4× RTX 3060 12 GB and a Tesla P40 24 GB. Timing brackets the
classification call only, excluding process start, model load and corpus
construction. LLM round trips are counted by wrapping `TextGeneration.generate`
from the harness, so the code under test is unmodified.

| file | what it holds |
|---|---|
| `corpus.py` | the documents and their gold spans, built together |
| `cascade.py` | stages 0 to 3, and the precedence rules |
| `evaluate.py` | scoring, and the adapter to the shipped classifier |

The two pattern fixes are isolated in `_SECRET_OVERRIDES` in `cascade.py`, each
marked with its reason, so they can be lifted into `regex_pattern.py`
independently of everything else here.
