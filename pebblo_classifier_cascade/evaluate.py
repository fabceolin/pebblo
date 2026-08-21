"""Score the shipped classifier and the cascade against the same gold corpus.

Usage:
    python -m pebblo_classifier_cascade.evaluate            # both, side by side
    python -m pebblo_classifier_cascade.evaluate --json     # machine readable

A detection counts as correct when its label matches and its span overlaps the
gold span. Exact-offset matching was deliberately not used: an off-by-one at the
span boundary is a real defect but a different one from failing to see the value
at all, and collapsing the two would hide both. Boundary drift is reported
separately, at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field

from pebblo_classifier_cascade import cascade
from pebblo_classifier_cascade.corpus import Document, build_corpus


@dataclass
class Detection:
    label: str
    start: int
    end: int
    stage: int | None = None


@dataclass
class Timing:
    """Wall clock per document, plus how many LLM round trips it took.

    Timed strictly around the classification call, so it excludes model loading,
    process start and corpus construction. Absolute numbers are specific to the
    machine that produced them; the ratio between the rows is the part that
    carries over.
    """

    per_doc: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0

    @property
    def total(self) -> float:
        return sum(self.per_doc.values())

    @property
    def slowest(self) -> tuple[str, float]:
        if not self.per_doc:
            return ("-", 0.0)
        return max(self.per_doc.items(), key=lambda kv: kv[1])

    @property
    def median(self) -> float:
        return statistics.median(self.per_doc.values()) if self.per_doc else 0.0


# ---------------------------------------------------------------------------
# Adapters. Each returns detections in a common shape.
# ---------------------------------------------------------------------------


SHIPPED_DEGRADED: dict[str, str] = {}


def run_shipped(docs: list[Document], timing: Timing) -> dict[str, list[Detection]]:
    """The project's own EntityClassifier, deterministic path (use_llm off).

    Imported lazily because it pulls in Presidio, spaCy and the whole app
    config, which takes a few seconds and is not needed for the cascade run, and
    because the LLM endpoint has to be set in the environment before
    `text_generation` is imported: it reads BACKEND, MODEL_NAME and API_BASE_URL
    into module-level constants at import time.

    The success path of `presidio_entity_classifier_and_anonymizer` returns four
    values and its exception path returns three, so unpacking four is what
    `doc_helper` and `classification` both do and what raises a confusing
    ValueError when anything inside fails. This adapter accepts either arity and
    records the degradation instead, because reproducing the production symptom
    is more useful here than crashing on it.
    """
    from pebblo.entity_classifier.entity_classifier import EntityClassifier
    from pebblo.text_generation.text_generation import TextGeneration

    # Count LLM round trips without touching the code under test. The judge is
    # reached through this method, so wrapping it counts every call the
    # classifier makes, including the ones it makes when use_llm is off.
    original_generate = TextGeneration.generate

    def counting_generate(self, *args, **kwargs):
        timing.llm_calls += 1
        return original_generate(self, *args, **kwargs)

    TextGeneration.generate = counting_generate  # type: ignore[method-assign]

    classifier = EntityClassifier()
    out: dict[str, list[Detection]] = {}
    for doc in docs:
        details: dict | None = None
        started = time.perf_counter()
        try:
            returned = classifier.presidio_entity_classifier_and_anonymizer(doc.text)
            if len(returned) == 4:
                details = returned[3]
            else:
                SHIPPED_DEGRADED[doc.name] = (
                    "classifier returned the 3-value exception tuple; a caller "
                    "unpacking 4 gets ValueError and reports zero findings"
                )
        except Exception as exc:  # noqa: BLE001 - mirroring doc_helper's own catch
            SHIPPED_DEGRADED[doc.name] = f"{type(exc).__name__}: {exc}"
        timing.per_doc[doc.name] = time.perf_counter() - started

        found: list[Detection] = []
        for label, items in (details or {}).items():
            for item in items:
                start, end = item["location"].split("_")
                found.append(Detection(label, int(start), int(end)))
        out[doc.name] = found

    TextGeneration.generate = original_generate  # type: ignore[method-assign]
    return out


CASCADE_ROUTING = {"triaged_out": 0, "reached_ner": 0, "reached_llm": 0}


def run_cascade(
    docs: list[Document], timing: Timing, with_llm: bool = False
) -> dict[str, list[Detection]]:
    """Run the cascade, optionally letting stage 5 reach a model.

    Without `with_llm` the cascade stops after stage 4, which is a real
    deployment choice rather than a degraded one: no LLM in the path at all.
    """
    generate = None
    if with_llm:
        from pebblo.text_generation.text_generation import TextGeneration

        text_gen = TextGeneration()

        def generate(messages):  # noqa: F811
            timing.llm_calls += 1
            return text_gen.generate(messages)

    out: dict[str, list[Detection]] = {}
    for doc in docs:
        started = time.perf_counter()
        result = cascade.analyze(doc.text, generate=generate)
        timing.per_doc[doc.name] = time.perf_counter() - started

        CASCADE_ROUTING["triaged_out"] += int(result.triaged_out)
        CASCADE_ROUTING["reached_ner"] += int(result.reached_ner)
        CASCADE_ROUTING["reached_llm"] += int(result.reached_llm)

        out[doc.name] = [
            Detection(f.label, f.start, f.end, f.stage) for f in result.findings
        ]
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


@dataclass
class Score:
    per_label: dict[str, dict[str, int]]
    false_positives: list[tuple[str, str, str]]  # doc, label, explanation
    boundary_drift: list[tuple[str, str, int]]  # doc, label, char delta
    by_stage: dict[int, int]

    @property
    def totals(self) -> tuple[int, int, int]:
        tp = sum(v["tp"] for v in self.per_label.values())
        fn = sum(v["fn"] for v in self.per_label.values())
        fp = sum(v["fp"] for v in self.per_label.values())
        return tp, fn, fp


def score(docs: list[Document], runs: dict[str, list[Detection]]) -> Score:
    per_label: dict[str, dict[str, int]] = {}
    false_positives: list[tuple[str, str, str]] = []
    boundary_drift: list[tuple[str, str, int]] = []
    by_stage: dict[int, int] = {}

    def bucket(label: str) -> dict[str, int]:
        return per_label.setdefault(label, {"tp": 0, "fn": 0, "fp": 0})

    for doc in docs:
        found = runs.get(doc.name, [])
        claimed: set[int] = set()

        for span in doc.spans:
            hit = next(
                (
                    d
                    for i, d in enumerate(found)
                    if i not in claimed
                    and d.label == span.label
                    and _overlaps(d.start, d.end, span.start, span.end)
                ),
                None,
            )
            if hit is None:
                bucket(span.label)["fn"] += 1
                continue
            claimed.add(found.index(hit))
            bucket(span.label)["tp"] += 1
            if hit.stage is not None:
                by_stage[hit.stage] = by_stage.get(hit.stage, 0) + 1
            if (hit.start, hit.end) != (span.start, span.end):
                boundary_drift.append(
                    (
                        doc.name,
                        span.label,
                        (hit.end - hit.start) - (span.end - span.start),
                    )
                )

        for i, detection in enumerate(found):
            if i in claimed:
                continue
            if any(
                detection.label == s.label
                and _overlaps(detection.start, detection.end, s.start, s.end)
                for s in doc.spans
            ):
                continue
            bucket(detection.label)["fp"] += 1
            decoy = doc.decoy_at(detection.start, detection.end)
            why = decoy.note if decoy else "not an expected finding"
            false_positives.append((doc.name, detection.label, why))

    return Score(per_label, false_positives, boundary_drift, by_stage)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _rate(num: int, den: int) -> str:
    return f"{num / den:.2f}" if den else "  -"


def report(name: str, scored: Score) -> None:
    tp, fn, fp = scored.totals
    print(f"\n{'=' * 66}\n{name}\n{'=' * 66}")
    print(f"{'label':24} {'gold':>5} {'found':>6} {'recall':>7} {'prec':>6}")
    print("-" * 66)
    for label in sorted(scored.per_label):
        counts = scored.per_label[label]
        gold = counts["tp"] + counts["fn"]
        found = counts["tp"] + counts["fp"]
        print(
            f"{label:24} {gold:>5} {found:>6} "
            f"{_rate(counts['tp'], gold):>7} {_rate(counts['tp'], found):>6}"
        )
    print("-" * 66)
    print(
        f"{'TOTAL':24} {tp + fn:>5} {tp + fp:>6} "
        f"{_rate(tp, tp + fn):>7} {_rate(tp, tp + fp):>6}"
    )

    if scored.by_stage:
        names = {
            1: "validated",
            2: "closed prefix",
            3: "contextual",
            4: "trained NER",
            5: "LLM residue",
        }
        print("\nresolved by stage:")
        for stage, title in names.items():
            count = scored.by_stage.get(stage, 0)
            print(
                f"  stage {stage} ({title:14}): {count:>3} "
                f"({count / max(tp, 1):>4.0%} of correct findings)"
            )

    if scored.false_positives:
        print("\nfalse positives:")
        for doc, label, why in scored.false_positives:
            print(f"  {doc}: {label}  ({why})")

    if scored.boundary_drift:
        print("\nboundary drift on otherwise correct findings:")
        for doc, label, delta in scored.boundary_drift:
            print(f"  {doc}: {label}  {delta:+d} chars")

    if SHIPPED_DEGRADED and name.startswith("shipped"):
        print("\nsilent degradation (reported zero findings, did not raise):")
        for doc, why in SHIPPED_DEGRADED.items():
            print(f"  {doc}: {why}")


def report_timing(name: str, timing: Timing) -> None:
    if not timing.per_doc:
        return
    slowest_doc, slowest_secs = timing.slowest
    print("\nwall clock:")
    print(f"  total for {len(timing.per_doc)} documents : {timing.total:8.3f} s")
    print(f"  median per document          : {timing.median:8.3f} s")
    print(f"  slowest document             : {slowest_secs:8.3f} s  ({slowest_doc})")
    print(f"  LLM round trips              : {timing.llm_calls:8d}")
    if name.startswith("proposed"):
        total = len(timing.per_doc)
        print("\nrouting (what each stage was asked to look at):")
        print(
            f"  stopped at triage            : {CASCADE_ROUTING['triaged_out']:3} of {total}"
        )
        print(
            f"  reached stage 4, trained NER : {CASCADE_ROUTING['reached_ner']:3} of {total}"
        )
        print(
            f"  reached stage 5, LLM         : {CASCADE_ROUTING['reached_llm']:3} of {total}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument(
        "--only",
        choices=["shipped", "cascade"],
        help="run just one of the two",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help=(
            "point the shipped classifier's overlap judge at a reachable LLM. "
            "Requires API_BASE_URL and MODEL_NAME in the environment. Without "
            "this the judge has nowhere to call, which is itself a measured case."
        ),
    )
    args = parser.parse_args()

    if args.with_llm and not os.environ.get("API_BASE_URL"):
        print("--with-llm needs API_BASE_URL set in the environment", file=sys.stderr)
        return 2

    docs = build_corpus()
    results: dict[str, Score] = {}
    timings: dict[str, Timing] = {}

    if args.only != "cascade":
        label = (
            "shipped: EntityClassifier, judge LLM reachable"
            if args.with_llm
            else "shipped: EntityClassifier, no LLM reachable"
        )
        timings[label] = Timing()
        results[label] = score(docs, run_shipped(docs, timings[label]))
    if args.only != "shipped":
        label = (
            "proposed: cascade, stages 0-5"
            if args.with_llm
            else "proposed: cascade, stages 0-4 (no LLM in the path)"
        )
        timings[label] = Timing()
        results[label] = score(docs, run_cascade(docs, timings[label], args.with_llm))

    if args.json:
        print(
            json.dumps(
                {
                    name: {
                        "per_label": s.per_label,
                        "totals": dict(zip(("tp", "fn", "fp"), s.totals)),
                        "by_stage": s.by_stage,
                        "false_positives": s.false_positives,
                        "boundary_drift": s.boundary_drift,
                        "wall_seconds_total": round(timings[name].total, 4),
                        "wall_seconds_median": round(timings[name].median, 4),
                        "wall_seconds_per_doc": {
                            k: round(v, 4) for k, v in timings[name].per_doc.items()
                        },
                        "llm_calls": timings[name].llm_calls,
                        "degraded": SHIPPED_DEGRADED
                        if name.startswith("shipped")
                        else {},
                    }
                    for name, s in results.items()
                },
                indent=2,
            )
        )
        return 0

    for name, scored in results.items():
        report(name, scored)
        report_timing(name, timings[name])

    if len(results) == 2:
        (b_name, before), (a_name, after) = results.items()
        b_tp, b_fn, b_fp = before.totals
        a_tp, a_fn, a_fp = after.totals
        b_time, a_time = timings[b_name], timings[a_name]
        print(f"\n{'=' * 66}\ndelta\n{'=' * 66}")
        print(
            f"recall     {_rate(b_tp, b_tp + b_fn)} -> {_rate(a_tp, a_tp + a_fn)}"
            f"      ({b_tp}/{b_tp + b_fn} -> {a_tp}/{a_tp + a_fn} findings)"
        )
        print(
            f"precision  {_rate(b_tp, b_tp + b_fp)} -> {_rate(a_tp, a_tp + a_fp)}"
            f"      ({b_fp} -> {a_fp} false positives)"
        )
        print(
            f"wall total {b_time.total:7.3f}s -> {a_time.total:7.3f}s"
            + (f"   ({b_time.total / a_time.total:.0f}x)" if a_time.total > 0 else "")
        )
        print(f"LLM calls  {b_time.llm_calls:7d}  -> {a_time.llm_calls:7d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
