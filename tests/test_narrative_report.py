"""narrative.report: the report text on a small synthetic input."""

from telltale.narrative import evaluation as ev
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.narrative_config import NarrativeConfig
from telltale.narrative.report import build_report

LETTERS = {tag: letter for letter, tag in CANDIDATES.items()}
B = CANDIDATES["B"]


def item(n, kind, accepted, rules=()):
    return ev.Item(
        f"{kind}/{n % 3}/{n}",
        kind,
        f"{kind}/{n % 3}",
        f"Text {n}.",
        {"kind": kind},
        accepted,
        tuple(rules),
        "stop",
        f"k{n}",
    )


def make_input():
    items = [item(i, "rul", i % 4 != 0, ("number",) if i % 4 == 0 else ()) for i in range(40)]
    items += [
        item(100 + i, "anomaly", i % 3 != 0, ("kind",) if i % 3 == 0 else ()) for i in range(30)
    ]
    by_model = {B: items, CANDIDATES["A"]: items[:10], CANDIDATES["C"]: items[:10]}
    sample = ev.draw_sample(items, per_arm=5)
    key = ev.key_document(sample)
    ids = [e.sample_id for e in sample]
    original = {i: {"label": "consistent", "note": ""} for i in ids}
    original[ids[0]] = {"label": "inconsistent", "note": ""}
    corrected = {k: dict(v) for k, v in original.items()}
    corrected[ids[0]] = {"label": "consistent", "note": ""}
    corrections = {ids[0]: {"was": "inconsistent", "label": "consistent", "reason": "misread"}}
    rater2 = {k: dict(v) for k, v in corrected.items()}
    config = NarrativeConfig(
        "ollama", B, "ab" * 32, dict(GENERATION_OPTIONS), THINK, "v4", "cd" * 32, "development set"
    )
    return dict(
        config=config,
        checker_sha256="ef" * 32,
        items_by_model=by_model,
        letters=LETTERS,
        key=key,
        original=original,
        corrected=corrected,
        corrections=corrections,
        rater2=rater2,
        rater2_info={"rater": "Claude (chat)", "conditions": "Saw the labels."},
        template_passes=[True] * sum(not i.accepted for i in items),
        examples=[("rul/0/0", "number", "A rejected text.")],
        template_examples=[("rul/0/0", "A template text.")],
    )


def test_the_report_has_every_section_and_says_how_labels_were_produced():
    text = build_report(**make_input())
    for heading in (
        "# Stage 4: narrative consistency",
        "## How the labels were produced",
        "## Raw consistency of the primary model",
        "### Primary: corrected labels",
        "### Secondary: original labels",
        "## Second rater (original labels)",
        "## Other models (context only)",
        "## Description only: examples",
        "## Limitations",
    ):
        assert heading in text
    assert "not** independent" in text and "Saw the labels." in text
    assert "by construction" in text and "1 of 1" in text
    assert "rejected examples; they are never shown by the API" in text
    assert "reproduced only after Ganesh reruns" in text


def test_the_report_carries_both_verdicts_for_both_label_sets():
    text = build_report(**make_input())
    assert (
        text.count("**H4.2:**") == 2 and text.count("**Narrative half of the Stage 4 exit:**") == 2
    )


def test_the_report_names_the_primary_and_marks_the_others_as_context():
    text = build_report(**make_input())
    assert f"Primary model: {B}" in text
    assert text.count("context only") >= 1
    assert f"| A {CANDIDATES['A']}" in text and f"| C {CANDIDATES['C']}" in text
