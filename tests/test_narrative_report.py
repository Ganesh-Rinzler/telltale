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
    labels = {i: {"label": "consistent", "note": ""} for i in ids}
    labels[ids[0]] = {"label": "inconsistent", "note": ""}
    labels[ids[1]] = {"label": "unsure", "note": "could not tell"}
    rater2 = {k: dict(v) for k, v in labels.items()}
    rater2[ids[2]] = {"label": "inconsistent", "note": ""}
    config = NarrativeConfig(
        "ollama", B, "ab" * 32, dict(GENERATION_OPTIONS), THINK, "v6", "cd" * 32, "development set"
    )
    return dict(
        config=config,
        checker_sha256="ef" * 32,
        points_sha256="12" * 32,
        items_by_model=by_model,
        letters=LETTERS,
        key=key,
        labels=labels,
        rater2=rater2,
        rater2_info={"rater": "Claude (chat)", "conditions": "Saw the sample alone."},
        template_passes=[True] * sum(not i.accepted for i in items),
        examples=[("rul/0/0", "number", "A rejected text.")],
        template_examples=[("rul/0/0", "A template text.")],
        tight_strata=[(57, 1, 2), (3, 4, 9), (5, 0, 9)],
    )


def test_the_report_has_every_section_and_says_there_was_no_correction_round():
    text = build_report(**make_input())
    for heading in (
        "# Stage 4, round 2: narrative consistency, validation data",
        "## What was evaluated",
        "## How the labels were produced",
        "## Raw consistency of the primary model",
        "## Hand labels of the primary model",
        "### `unsure` labels, verbatim",
        "## Second rater",
        "## Other models (context only)",
        "## Description only: examples",
        "## Limitations",
    ):
        assert heading in text
    assert "there was no correction round" in text and "Saw the sample alone." in text
    assert "could not tell" in text
    assert "rejected examples; they are never shown by the API" in text
    assert "correlated with round 1's" in text
    assert "(57, 1, 2)" in text and "121212121212" in text
    assert "reproduced only after Ganesh reruns" in text


def test_the_report_carries_one_verdict_of_each_kind():
    text = build_report(**make_input())
    assert text.count("**H4.2:**") == 1
    assert text.count("**Narrative half of the Stage 4 exit:**") == 1


def test_the_report_without_a_second_rater_says_so():
    args = make_input()
    args["rater2"] = None
    args["rater2_info"] = None
    text = build_report(**args)
    assert "No second rater was used." in text
    assert "## Second rater" not in text


def test_the_report_names_the_primary_and_marks_the_others_as_context():
    text = build_report(**make_input())
    assert f"Primary model: {B}" in text
    assert text.count("context only") >= 1
    assert f"| A {CANDIDATES['A']}" in text and f"| C {CANDIDATES['C']}" in text
