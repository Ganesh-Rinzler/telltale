"""narrative.evaluation: metrics, intervals, the blind sample draw, labels and the two verdicts."""

import math

import pytest

from telltale.narrative import checker
from telltale.narrative import evaluation as ev


def item(n, kind="rul", cluster="rul/1", accepted=True, rules=()):
    return ev.Item(
        point_id=f"{kind}/{cluster.split('/')[1]}/{n}",
        kind=kind,
        cluster=cluster,
        text=f"Narrative {n}.",
        evidence={"kind": kind, "n": n},
        accepted=accepted,
        rule_ids=tuple(rules),
        finish_reason="stop",
        cache_key=f"key{n}",
    )


def many(n_rejected, n_accepted, kind="rul"):
    out = [item(i, kind, "rul/1", False, ("number",)) for i in range(n_rejected)]
    out += [item(1000 + i, kind, "rul/2") for i in range(n_accepted)]
    return out


# --- intervals and shares ---------------------------------------------------------------------


def test_wilson_interval_values():
    assert ev.wilson(0, 0) == (0.0, 1.0)
    low, high = ev.wilson(10, 20)
    assert (low, high) == pytest.approx((0.299, 0.701), abs=0.001)
    low, high = ev.wilson(0, 20)  # zero misses in 20: the bound is about 16% (two-sided Wilson)
    assert low == 0.0 and high == pytest.approx(0.161, abs=0.001)
    low, high = ev.wilson(20, 20)
    assert high == 1.0 and low == pytest.approx(0.839, abs=0.001)


def test_share_value_and_empty_share():
    s = ev.share(3, 12)
    assert s.value == 0.25 and s.low < 0.25 < s.high
    assert math.isnan(ev.share(0, 0).value)


def test_violation_rate_by_kind_and_total():
    items = many(2, 8, "rul") + many(1, 3, "anomaly")
    rates = ev.by_kind(items)
    assert (rates["rul"].k, rates["rul"].n) == (2, 10)
    assert (rates["anomaly"].k, rates["anomaly"].n) == (1, 4)
    assert (rates["all"].k, rates["all"].n) == (3, 14)


def test_rule_counts_follow_the_checkers_order_and_count_narratives():
    items = [
        item(1, accepted=False, rules=("statistic", "number")),
        item(2, accepted=False, rules=("statistic",)),
        item(3),
    ]
    counts = ev.rule_counts(items)
    assert list(counts) == list(checker.RULE_IDS)
    assert counts["statistic"] == 2 and counts["number"] == 1 and counts["kind"] == 0


def test_cluster_bootstrap_is_deterministic_and_degenerate_for_one_cluster():
    items = [item(i, cluster=f"rul/{i % 4}", accepted=i % 5 != 0) for i in range(40)]
    assert ev.cluster_bootstrap_rate(items) == ev.cluster_bootstrap_rate(items)
    low, high = ev.cluster_bootstrap_rate(items)
    assert 0.0 <= low <= high <= 1.0
    single = [item(i, cluster="rul/1", accepted=i % 2 == 0) for i in range(10)]
    assert ev.cluster_bootstrap_rate(single) == (0.5, 0.5)
    assert ev.cluster_bootstrap_rate([]) == (0.0, 1.0)


# --- the sample -------------------------------------------------------------------------------


def test_sample_is_deterministic_and_uniform_in_size():
    items = many(30, 100)
    a, b = ev.draw_sample(items), ev.draw_sample(items)
    assert [e.sample_id for e in a] == [e.sample_id for e in b]
    assert [e.item.point_id for e in a] == [e.item.point_id for e in b]
    assert len(a) == 40
    assert sum(not e.item.accepted for e in a) == 20
    assert len({e.sample_id for e in a}) == 40


def test_sample_takes_all_rejected_when_there_are_fewer_than_20():
    sample = ev.draw_sample(many(7, 100))
    assert sum(not e.item.accepted for e in sample) == 7
    assert len(sample) == 27
    assert ev.draw_sample(many(0, 100)) and len(ev.draw_sample(many(0, 100))) == 20


def test_sample_does_not_depend_on_the_input_order():
    items = many(30, 100)
    reversed_ids = [e.item.point_id for e in ev.draw_sample(list(reversed(items)))]
    assert reversed_ids == [e.item.point_id for e in ev.draw_sample(items)]


def test_a_different_seed_gives_a_different_sample():
    items = many(30, 100)
    one = [e.item.point_id for e in ev.draw_sample(items, seed=1)]
    two = [e.item.point_id for e in ev.draw_sample(items, seed=2)]
    assert one != two


def test_sample_order_does_not_follow_the_verdict():
    sample = ev.draw_sample(many(30, 100))
    verdicts = [e.item.accepted for e in sample]
    assert verdicts != sorted(verdicts) and verdicts != sorted(verdicts, reverse=True)


# --- labels -----------------------------------------------------------------------------------


def label_doc(ids, label="consistent", **overrides):
    labels = {i: {"label": label, "note": ""} for i in ids}
    labels.update(overrides)
    return {"labels": labels}


def write(tmp_path, doc):
    import json

    path = tmp_path / "labels.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_read_labels_accepts_a_complete_file(tmp_path):
    ids = ["n01", "n02"]
    doc = label_doc(ids, n02={"label": "unsure", "note": "cannot tell"})
    out = ev.read_labels(write(tmp_path, doc), ids)
    assert out["n01"]["label"] == "consistent" and out["n02"]["note"] == "cannot tell"


@pytest.mark.parametrize(
    "doc, message",
    [
        (label_doc(["n01"]), "missing"),
        (label_doc(["n01", "n02", "n03"]), "unknown"),
        (label_doc(["n01", "n02"], n02={"label": "maybe"}), "label must be one of"),
        (label_doc(["n01", "n02"], n02={"label": "unsure", "note": " "}), "needs a note"),
        ({"labels": []}, "must be"),
    ],
)
def test_read_labels_refuses_incomplete_or_invalid_files(tmp_path, doc, message):
    with pytest.raises(ValueError, match=message):
        ev.read_labels(write(tmp_path, doc), ["n01", "n02"])


def make_key(rows):
    """rows: list of (accepted, label)."""
    key = {"items": [{"id": f"n{k:02d}", "accepted": a} for k, (a, _) in enumerate(rows, 1)]}
    labels = {f"n{k:02d}": {"label": lab, "note": ""} for k, (_, lab) in enumerate(rows, 1)}
    return key, labels


def test_label_metrics_on_a_hand_made_set():
    rows = (
        [(False, "inconsistent")] * 8  # rejected, truly bad
        + [(False, "consistent")] * 2  # false rejections
        + [(False, "unsure")]
        + [(True, "consistent")] * 9
        + [(True, "inconsistent")]  # a miss
    )
    key, labels = make_key(rows)
    m = ev.label_metrics(key, labels)
    assert (m.n_rejected, m.n_accepted, m.unsure) == (11, 10, 1)
    assert (m.false_rejection.k, m.false_rejection.n) == (2, 10)  # unsure excluded
    assert (m.false_accept.k, m.false_accept.n) == (1, 10)
    assert (m.catch.k, m.catch.n) == (8, 9) and m.inconsistent == 9
    assert (m.accepted_inconsistent, m.accepted_labelled) == (1, 10)


def test_catch_rate_with_no_inconsistent_labels_has_zero_denominator():
    key, labels = make_key([(False, "consistent"), (True, "consistent")])
    m = ev.label_metrics(key, labels)
    assert m.catch.n == 0 and math.isnan(m.catch.value) and (m.catch.low, m.catch.high) == (0, 1)


# --- verdicts ---------------------------------------------------------------------------------


def metrics(inconsistent, caught, accepted_inconsistent=0):
    rows = [(False, "inconsistent")] * caught
    rows += [(True, "inconsistent")] * (inconsistent - caught)
    rows += [(True, "consistent")] * 5
    key, labels = make_key(rows)
    m = ev.label_metrics(key, labels)
    assert m.accepted_inconsistent == inconsistent - caught
    return m


def test_h42_not_supported_when_the_narrator_rarely_misstates():
    assert ev.h42_verdict(0.04, metrics(12, 12)).startswith("not supported: the narrator")


def test_h42_inconclusive_with_fewer_than_ten_inconsistent_labels():
    assert ev.h42_verdict(0.12, metrics(9, 9)).startswith("inconclusive")


def test_h42_supported_and_not_supported_by_the_catch_rate():
    assert ev.h42_verdict(0.12, metrics(10, 9)) == "supported"  # 90% exactly
    assert ev.h42_verdict(0.12, metrics(10, 8)).startswith("not supported: the checker")


def test_h42_needs_the_raw_rate_at_exactly_five_percent():
    assert ev.h42_verdict(0.05, metrics(10, 10)) == "supported"


def test_exit_passes_only_without_an_accepted_inconsistent_label_and_with_passing_templates():
    items = [item(1, accepted=False, rules=("number",)), item(2)]
    assert ev.exit_verdict(items, [True], metrics(10, 10)) == "PASS"
    assert ev.exit_verdict(items, [True], metrics(10, 9)).startswith("FAIL: the checker accepted")
    assert ev.exit_verdict(items, [False], metrics(10, 10)).startswith("FAIL: a fallback")
    with pytest.raises(ValueError):
        ev.exit_verdict(items, [], metrics(10, 10))


# --- corrections and a second rater -----------------------------------------------------------


def corrections_doc(**entries):
    return {"corrections": entries}


def fix(was, label, note="", reason="slip"):
    return {"was": was, "label": label, "note": note, "reason": reason}


ORIGINAL = {
    "n01": {"label": "inconsistent", "note": ""},
    "n02": {"label": "consistent", "note": ""},
    "n03": {"label": "consistent", "note": ""},
}


def test_corrections_are_applied_without_changing_the_original(tmp_path):
    doc = corrections_doc(
        n01=fix("inconsistent", "consistent"),
        n02=fix("consistent", "unsure", note="ambiguous word"),
        n03=fix("any", "inconsistent"),
    )
    original = {k: dict(v) for k, v in ORIGINAL.items()}
    out = ev.read_corrections(write(tmp_path, doc), original)
    assert [out[k]["label"] for k in ("n01", "n02", "n03")] == [
        "consistent",
        "unsure",
        "inconsistent",
    ]
    assert out["n02"]["note"] == "ambiguous word"
    assert original == ORIGINAL


@pytest.mark.parametrize(
    "doc, message",
    [
        (corrections_doc(n01=fix("consistent", "consistent")), "old label was"),
        (corrections_doc(n09=fix("any", "consistent")), "not in the labels"),
        (corrections_doc(n01=fix("any", "maybe")), "label must be one of"),
        (corrections_doc(n01=fix("any", "unsure")), "needs a note"),
        (corrections_doc(n01=fix("any", "consistent", reason=" ")), "needs a reason"),
        ({"corrections": []}, "must be"),
    ],
)
def test_corrections_that_do_not_match_the_original_are_refused(tmp_path, doc, message):
    with pytest.raises(ValueError, match=message):
        ev.read_corrections(write(tmp_path, doc), ORIGINAL)


def test_the_committed_corrections_apply_to_the_committed_labels():
    from telltale.config import PROJECT_ROOT

    labels_path = PROJECT_ROOT / "data" / "labels" / "narratives_validation.json"
    corrections_path = PROJECT_ROOT / "data" / "labels" / "narratives_validation_corrections.json"
    if not (labels_path.exists() and corrections_path.exists()):
        pytest.skip("labels not committed here")
    import json

    original = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    corrected = ev.read_corrections(corrections_path, original)
    changed = {k for k in original if corrected[k] != original[k]}
    # n05, n19, n37 and n39, n33 flip; n21, n29, n30 become unsure (a label that was already
    # unsure with the same note would not count as changed)
    assert changed <= {"n05", "n19", "n37", "n39", "n33", "n21", "n29", "n30"}
    assert {"n05", "n19", "n37", "n39", "n33"} <= changed
    assert all(corrected[k]["label"] == "unsure" for k in ("n21", "n29", "n30"))


def test_agreement_counts_exact_labels_and_lists_the_disagreements():
    a = {f"n{i}": {"label": lab} for i, lab in enumerate(["consistent"] * 6 + ["inconsistent"] * 4)}
    b = {k: dict(v) for k, v in a.items()}
    b["n0"]["label"] = "inconsistent"
    b["n9"]["label"] = "unsure"
    out = ev.agreement(a, b)
    assert (out.n, out.agree) == (10, 8)
    assert out.disagreements == (
        ("n0", "consistent", "inconsistent"),
        ("n9", "inconsistent", "unsure"),
    )
    assert 0 < out.kappa < 1


def test_agreement_is_perfect_for_identical_raters_and_needs_the_same_ids():
    a = {"n1": {"label": "consistent"}, "n2": {"label": "inconsistent"}}
    assert ev.agreement(a, a).kappa == 1.0 and ev.agreement(a, a).disagreements == ()
    with pytest.raises(ValueError, match="same ids"):
        ev.agreement(a, {"n1": {"label": "consistent"}})
