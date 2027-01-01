"""narrative.selection: the rule that picks the (prompt, model) pair on the development set."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from telltale.config import LLM_CACHE_EVAL_DIR, NARRATIVE_CACHE_FILE, PROJECT_ROOT
from telltale.narrative import prompt as pr
from telltale.narrative import selection as sel
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.llm import CachedClient, LlmResponse, ResponseCache
from telltale.narrative.narrative_config import read_narrative_config
from telltale.narrative.template import template

LETTERS = tuple(CANDIDATES)
BAD = "You should inspect the engine."


def result(group, letter, passed, n=45, system_hash=None, version=None):
    return sel.PairResult(
        group=group,
        version=version or f"v{group}",
        system_hash=system_hash or f"h{group}",
        letter=letter,
        model=CANDIDATES[letter],
        n=n,
        passed=passed,
        provider="ollama",
        digest="ab" * 32,
        options=dict(GENERATION_OPTIONS),
        think=THINK,
    )


def full(group, a, b, c, **kw):
    return [result(group, "A", a, **kw), result(group, "B", b, **kw), result(group, "C", c, **kw)]


# --- the rule ---------------------------------------------------------------------------------


def test_the_highest_pass_count_wins():
    results = full(1, 19, 39, 21) + full(2, 9, 27, 21) + full(3, 26, 40, 34)
    chosen = sel.choose(results)
    assert (chosen.group, chosen.letter, chosen.passed) == (3, "B", 40)


def test_the_earlier_prompt_wins_when_it_has_more_passes():
    results = full(1, 19, 41, 21) + full(2, 9, 27, 21) + full(3, 26, 40, 34)
    assert sel.choose(results).group == 1


def test_a_tie_goes_to_the_later_prompt():
    results = full(1, 19, 40, 21) + full(2, 9, 27, 21) + full(3, 26, 40, 34)
    chosen = sel.choose(results)
    assert (chosen.group, chosen.letter) == (3, "B")
    # also when the later prompt is not last in the list
    assert sel.choose(full(3, 26, 40, 34) + full(1, 19, 40, 21)).group == 3


def test_a_tie_between_models_under_the_same_prompt_is_not_decided_by_the_rule():
    with pytest.raises(ValueError, match="tie"):
        sel.choose(full(1, 19, 40, 40))


def test_a_tie_between_models_does_not_matter_if_a_later_prompt_is_better():
    assert sel.choose(full(1, 40, 40, 1) + full(2, 1, 41, 1)).group == 2


def test_the_rule_refuses_an_incomplete_group():
    with pytest.raises(ValueError, match="expected 45"):
        sel.choose(full(1, 19, 39, 21) + [result(2, "A", 20, n=44), *full(2, 1, 1, 1)[1:]])
    with pytest.raises(ValueError, match="all candidate"):
        sel.choose(full(1, 19, 39, 21)[:2])
    with pytest.raises(ValueError):
        sel.choose([])


def test_the_pass_rate_is_passes_over_narratives():
    assert result(1, "A", 9).pass_rate == pytest.approx(0.2)


# --- reading a cache --------------------------------------------------------------------------


def build_cache(narrative_world, tmp_path, plan):
    """plan: list of (prompt version, model letter, good entries, all entries[, "eval"]).

    Entries are for the development point (the RUL evidence) unless the plan row ends in "eval",
    which gives them another point's evidence (an evaluation point). Each prompt version gets its
    own generation time, earlier for the version that appears first in the plan. The system text
    is the version's text for the kind of the entry's evidence.
    """
    cache = ResponseCache(tmp_path / "seed.jsonl")
    texts = {CANDIDATES["A"]: template(narrative_world.rul_evidence)}

    class Scripted:
        def generate(self, request):
            return LlmResponse(
                text=texts[request.model],
                model=request.model,
                digest="ab" * 32,
                provider="ollama",
                provider_version="0",
                finish_reason="stop",
                created_utc="2026-12-28T10:00:00+00:00",
                seconds=0.0,
            )

    request = pr.build_request(
        narrative_world.rul_evidence, CANDIDATES["A"], GENERATION_OPTIONS, THINK
    )
    CachedClient(Scripted(), cache).generate(request)
    base = json.loads((tmp_path / "seed.jsonl").read_text(encoding="utf-8").splitlines()[0])
    lines = []
    times = {}
    for system, letter, good, total, *flag in plan:
        times.setdefault(system, f"2026-12-28T10:{len(times):02d}:00+00:00")
        for i in range(total):
            entry = copy.deepcopy(base)
            entry["response"]["created_utc"] = times[system]
            if flag:
                entry["request"]["prompt"] = pr.build_prompt(narrative_world.anomaly_evidence)
            entry["request"]["system"] = pr.system_for("anomaly" if flag else "rul", system)
            entry["request"]["model"] = CANDIDATES[letter]
            entry["response"]["model"] = CANDIDATES[letter]
            entry["response"]["text"] = base["response"]["text"] if i < good else BAD
            lines.append(json.dumps(entry))
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def dev_prompts(narrative_world):
    return {pr.build_prompt(narrative_world.rul_evidence)}


def test_tally_counts_passes_per_prompt_and_model(narrative_world, tmp_path):
    plan = [("v5", "A", 2, 4), ("v5", "B", 4, 4), (pr.PROMPT_VERSION, "A", 3, 4)]
    results = sel.tally(build_cache(narrative_world, tmp_path, plan), dev_prompts(narrative_world))
    assert [(r.group, r.letter, r.passed, r.n) for r in results] == [
        (1, "A", 2, 4),
        (1, "B", 4, 4),
        (2, "A", 3, 4),
    ]
    assert results[2].system_hash == pr.prompt_sha256()
    assert results[0].system_hash == pr.prompt_sha256("v5")
    assert (results[0].version, results[2].version) == ("v5", "v6")
    assert results[0].digest == "ab" * 32 and results[0].provider == "ollama"


def test_every_system_text_belongs_to_exactly_one_version():
    seen = {}
    for version, texts in pr.VERSION_TEXTS.items():
        assert set(texts) == set(pr.KINDS)
        for text in texts.values():
            assert pr.version_of(text) == version
            seen.setdefault(text, set()).add(version)
    assert all(len(v) == 1 for v in seen.values())
    assert pr.prompt_sha256("v5") != pr.prompt_sha256("v6")
    with pytest.raises(ValueError, match="no known prompt version"):
        pr.version_of("some other text")


def test_a_cache_entry_with_an_unknown_system_text_is_refused(narrative_world, tmp_path):
    path = build_cache(narrative_world, tmp_path, [(pr.PROMPT_VERSION, "A", 1, 1)])
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["request"]["system"] = "An older system text."
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no known prompt version"):
        sel.tally(path, dev_prompts(narrative_world))


def test_a_model_that_is_not_a_candidate_is_refused(narrative_world, tmp_path):
    path = build_cache(narrative_world, tmp_path, [(pr.PROMPT_VERSION, "A", 1, 1)])
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["request"]["model"] = "other:1b"
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="candidates"):
        sel.tally(path, dev_prompts(narrative_world))


def test_entries_of_one_pair_with_two_digests_are_refused(narrative_world, tmp_path):
    path = build_cache(narrative_world, tmp_path, [(pr.PROMPT_VERSION, "A", 2, 2)])
    lines = path.read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[1])
    second["response"]["digest"] = "cd" * 32
    path.write_text(lines[0] + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        sel.tally(path, dev_prompts(narrative_world))


# --- the config -------------------------------------------------------------------------------


def test_config_for_a_pair_under_the_current_prompt(narrative_world, tmp_path):
    current = result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    config = sel.config_for(current)
    assert config.model == CANDIDATES["B"]
    assert config.digest == "ab" * 32
    assert config.prompt_version == pr.PROMPT_VERSION
    assert config.prompt_sha256 == pr.prompt_sha256()
    assert config.selected_on == "development set"
    assert config.options == dict(GENERATION_OPTIONS)


def test_config_for_refuses_a_prompt_that_is_not_the_current_one():
    with pytest.raises(ValueError, match="not the one in prompt.py"):
        sel.config_for(result(1, "B", 40, system_hash="not the current prompt"))


def test_config_for_refuses_other_generation_options():
    other = result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    other = sel.PairResult(**{**other.__dict__, "options": {"temperature": 0.7}})
    with pytest.raises(ValueError, match="options"):
        sel.config_for(other)


# --- the script and the committed cache -------------------------------------------------------

SCRIPT = PROJECT_ROOT / "scripts" / "select_narrative_model.py"
CACHE = LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE


def load_script():
    spec = importlib.util.spec_from_file_location("select_narrative_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_refuses_a_cache_that_is_not_45_narratives_per_pair(
    narrative_world, tmp_path, capsys
):
    cache = build_cache(
        narrative_world, tmp_path, [(pr.PROMPT_VERSION, letter, 1, 1) for letter in LETTERS]
    )
    config = tmp_path / "narrative.json"
    code = load_script().main(
        ["--cache", str(cache), "--config", str(config)], dev_prompts(narrative_world)
    )
    assert code == 1 and "expected 45" in capsys.readouterr().out
    assert not config.exists()


def test_the_script_writes_settings_only_and_never_overwrites(narrative_world, tmp_path, capsys):
    plan = [
        (pr.PROMPT_VERSION, "A", 45, 45),
        (pr.PROMPT_VERSION, "B", 10, 45),
        (pr.PROMPT_VERSION, "C", 10, 45),
    ]
    cache = build_cache(narrative_world, tmp_path, plan)
    config = tmp_path / "narrative.json"
    script = load_script()
    prompts = dev_prompts(narrative_world)
    assert script.main(["--cache", str(cache), "--config", str(config), "--dry-run"], prompts) == 0
    assert not config.exists()
    assert script.main(["--cache", str(cache), "--config", str(config)], prompts) == 0
    out = capsys.readouterr().out
    assert (
        f"chosen: prompt group 1 ({pr.PROMPT_VERSION}), model A" in out and "45 of 45 passed" in out
    )
    assert read_narrative_config(config).model == CANDIDATES["A"]
    before = config.read_text(encoding="utf-8")
    assert script.main(["--cache", str(cache), "--config", str(config)], prompts) == 1
    assert config.read_text(encoding="utf-8") == before


def real_development_prompts():
    """The development prompts from the real validation data.

    Skips (never fails) if the built models are absent or do not match their manifest, or if the
    raw FD001 or SKAB data is not downloaded: CI has neither, like the other data-dependent tests.
    """
    from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR, SPLITS_DIR
    from telltale.data import skab_source
    from telltale.narrative.inputs import ValidationSource
    from telltale.serving import manifest as manifest_module

    problems = manifest_module.verify_manifest(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR)
    if problems:
        pytest.skip(f"built models are absent or do not match their manifest: {problems[0]}")
    if not (CMAPSS_RAW_DIR / "train_FD001.txt").exists():
        pytest.skip("raw data for cmapss_fd001 is not downloaded (train_FD001.txt missing)")
    if not (SKAB_RAW_DIR / skab_source.DOWNLOAD_RECORD).exists():
        pytest.skip("raw SKAB data is not downloaded")
    source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    return sel.development_prompts(source)


@pytest.mark.skipif(not CACHE.exists(), reason="no committed round-2 narrative cache")
def test_the_committed_cache_gives_the_reproduced_table_and_the_chosen_pair():
    # Round 1's table (v2 to v4) is reproduced at the tag stage4-narratives-r1.
    results = sel.tally(CACHE, real_development_prompts())
    table = {(r.version, r.letter): r.passed for r in results}
    # Reproduced by Ganesh on 2026-12-31 (decisions.md): passes out of 45 for v5 and v6
    assert table == {
        ("v5", "A"): 39,
        ("v5", "B"): 38,
        ("v5", "C"): 24,
        ("v6", "A"): 44,
        ("v6", "B"): 42,
        ("v6", "C"): 23,
    }
    assert {r.n for r in results} == {45}
    chosen = sel.choose(results)
    assert (chosen.version, chosen.letter) == ("v6", "A")
    config = sel.config_for(chosen)
    assert config.model == "qwen3:4b-instruct-2507-q4_K_M" and config.prompt_version == "v6"


def test_a_written_config_reads_back_and_holds_no_metric(tmp_path):
    from telltale.narrative.narrative_config import write_narrative_config

    config = sel.config_for(
        result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    )
    path = Path(tmp_path) / "narrative.json"
    write_narrative_config(config, path)
    assert read_narrative_config(path) == config
    keys = set(json.loads(path.read_text(encoding="utf-8")))
    assert keys == {
        "provider",
        "model",
        "digest",
        "options",
        "think",
        "prompt_version",
        "prompt_sha256",
        "selected_on",
    }  # settings only: no key can hold a count or a rate


# --- the evaluation-set generation script -------------------------------------------------------


def load_eval_script():
    spec = importlib.util.spec_from_file_location(
        "narrate_eval", PROJECT_ROOT / "scripts" / "narrate_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generation_order_puts_the_chosen_model_first():
    config = sel.config_for(
        result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    )
    assert sel.generation_order(config) == [CANDIDATES["B"], CANDIDATES["A"], CANDIDATES["C"]]


def test_known_digests_lists_each_models_development_digests():
    known = sel.known_digests(full(1, 1, 2, 3) + full(2, 1, 2, 3))
    assert known == {CANDIDATES[letter]: {"ab" * 32} for letter in LETTERS}


def test_narrate_eval_refuses_without_a_config_or_with_another_prompt(tmp_path, capsys):
    script = load_eval_script()
    assert script.main(["--config", str(tmp_path / "missing.json")]) == 1
    assert "does not exist" in capsys.readouterr().out
    other = sel.config_for(
        result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    )
    other = type(other)(**{**other.__dict__, "prompt_sha256": "0" * 64})
    from telltale.narrative.narrative_config import write_narrative_config

    path = tmp_path / "narrative.json"
    write_narrative_config(other, path)
    assert script.main(["--config", str(path)]) == 1
    assert "not the one" in capsys.readouterr().out


def test_narrate_eval_refuses_a_missing_or_altered_points_file(tmp_path, capsys):
    import json

    script = load_eval_script()
    good = sel.config_for(
        result(1, "B", 40, version=pr.PROMPT_VERSION, system_hash=pr.prompt_sha256())
    )
    from telltale.narrative.narrative_config import write_narrative_config

    config = tmp_path / "narrative_round2.json"
    write_narrative_config(good, config)
    hashes = tmp_path / "manifest_hashes.json"
    hashes.write_text(json.dumps({"narrative_round2_points.json": "0" * 64}), encoding="utf-8")
    args = ["--config", str(config), "--hashes", str(hashes)]
    assert script.main([*args, "--points", str(tmp_path / "missing.json")]) == 1
    assert "does not exist" in capsys.readouterr().out
    altered = tmp_path / "narrative_round2_points.json"
    altered.write_text("{}", encoding="utf-8")
    assert script.main([*args, "--points", str(altered)]) == 1
    assert "PROBLEM: cannot read" in capsys.readouterr().out


def test_entries_of_other_points_are_ignored(narrative_world, tmp_path):
    plan = [(pr.PROMPT_VERSION, "A", 40, 45), (pr.PROMPT_VERSION, "A", 0, 10, "eval")]
    path = build_cache(narrative_world, tmp_path, plan)
    assert len(sel.development_entries(path, dev_prompts(narrative_world))) == 45
    results = sel.tally(path, dev_prompts(narrative_world))
    assert [(r.passed, r.n) for r in results] == [(40, 45)]


def test_reordering_the_cache_file_gives_the_same_counts_and_groups(narrative_world, tmp_path):
    import random

    plan = [
        ("v5", "A", 3, 5),
        ("v5", "B", 5, 5),
        (pr.PROMPT_VERSION, "A", 4, 5),
        (pr.PROMPT_VERSION, "B", 2, 5),
        (pr.PROMPT_VERSION, "A", 0, 7, "eval"),
        ("v5", "C", 0, 4, "eval"),
    ]
    path = build_cache(narrative_world, tmp_path, plan)
    prompts = dev_prompts(narrative_world)
    before = sel.tally(path, prompts)
    lines = path.read_text(encoding="utf-8").splitlines()
    random.Random(7).shuffle(lines)
    assert lines != path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert sel.tally(path, prompts) == before
    assert [(r.group, r.letter, r.passed, r.n) for r in before] == [
        (1, "A", 3, 5),
        (1, "B", 5, 5),
        (2, "A", 4, 5),
        (2, "B", 2, 5),
    ]
    assert before[0].system_hash == pr.prompt_sha256("v5")


def test_development_prompts_are_the_development_points_and_refuse_a_shared_prompt(narrative_world):
    from telltale.narrative.points import Point

    dev_point, eval_point = Point("rul", "1", 5), Point("rul", "2", 5)

    class Source:
        def __init__(self, same=False):
            self.same = same

        def points(self):
            return [dev_point], [eval_point]

        def evidence(self, points):
            rul, anomaly = narrative_world.rul_evidence, narrative_world.anomaly_evidence
            return {p: (rul if (p == dev_point or self.same) else anomaly) for p in points}

    assert sel.development_prompts(Source()) == {pr.build_prompt(narrative_world.rul_evidence)}
    with pytest.raises(ValueError, match="same prompt"):
        sel.development_prompts(Source(same=True))
