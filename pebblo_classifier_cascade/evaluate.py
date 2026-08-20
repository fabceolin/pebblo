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
import sys
from dataclasses import dataclass

from pebblo_classifier_cascade import cascade
from pebblo_classifier_cascade.corpus import Document, build_corpus


@dataclass
class Detection:
    label: str
    start: int
    end: int
    stage: int | None = None


# ---------------------------------------------------------------------------
# Adapters. Each returns detections in a common shape.
# ---------------------------------------------------------------------------


SHIPPED_DEGRADED: dict[str, str] = {}


def run_shipped(docs: list[Document]) -> dict[str, list[Detection]]:
    """The project's own EntityClassifier, deterministic path (use_llm off).

    Imported lazily because it pulls in Presidio, spaCy and the whole app
    config, which takes a few seconds and is not needed for the cascade run.

    The success path of `presidio_entity_classifier_and_anonymizer` returns four
    values and its exception path returns three, so unpacking four is what
    `doc_helper` and `classification` both do and what raises a confusing
    ValueError when anything inside fails. This adapter accepts either arity and
    records the degradation instead, because reproducing the production symptom
    is more useful here than crashing on it.
    """
    from pebblo.entity_classifier.entity_classifier import EntityClassifier

    classifier = EntityClassifier()
    out: dict[str, list[Detection]] = {}
    for doc in docs:
        details: dict | None = None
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

        found: list[Detection] = []
        for label, items in (details or {}).items():
            for item in items:
                start, end = item["location"].split("_")
                found.append(Detection(label, int(start), int(end)))
        out[doc.name] = found
    return out


def run_cascade(docs: list[Document]) -> dict[str, list[Detection]]:
    out: dict[str, list[Detection]] = {}
    for doc in docs:
        result = cascade.analyze(doc.text)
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
        print("\nresolved by stage:")
        names = {0: "triaged out", 1: "validated", 2: "closed prefix", 3: "contextual"}
        for stage in sorted(scored.by_stage):
            count = scored.by_stage[stage]
            print(
                f"  stage {stage} ({names.get(stage, '?')}): {count} "
                f"({count / max(tp, 1):.0%} of correct findings)"
            )
        print("  stage 4 (trained NER) : 0")
        print("  stage 5 (LLM)         : 0")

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument(
        "--only",
        choices=["shipped", "cascade"],
        help="run just one of the two",
    )
    args = parser.parse_args()

    docs = build_corpus()
    results: dict[str, Score] = {}

    if args.only != "cascade":
        results["shipped: EntityClassifier (use_llm off)"] = score(
            docs, run_shipped(docs)
        )
    if args.only != "shipped":
        results["proposed: deterministic cascade"] = score(docs, run_cascade(docs))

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
                    }
                    for name, s in results.items()
                },
                indent=2,
            )
        )
        return 0

    for name, scored in results.items():
        report(name, scored)

    if len(results) == 2:
        (_, before), (_, after) = results.items()
        b_tp, b_fn, b_fp = before.totals
        a_tp, a_fn, a_fp = after.totals
        print(f"\n{'=' * 66}\ndelta\n{'=' * 66}")
        print(
            f"recall    {_rate(b_tp, b_tp + b_fn)} -> {_rate(a_tp, a_tp + a_fn)}"
            f"      ({b_tp}/{b_tp + b_fn} -> {a_tp}/{a_tp + a_fn} findings)"
        )
        print(
            f"precision {_rate(b_tp, b_tp + b_fp)} -> {_rate(a_tp, a_tp + a_fp)}"
            f"      ({b_fp} -> {a_fp} false positives)"
        )
        print("model calls   0 -> 0        LLM calls   0 -> 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
