"""The narrative checker: rules, not a second model.

Input: the narrative text, the evidence it was written from, and the finish reason. Output: a
Verdict, accepted or rejected, with the rule ids and the offending snippets (snippets go to the
evaluation report and to logs, never to the API response). All violations are collected.

Rules (docs/plans/28-12-2026_plan_narratives.md section 4, version 6; round 2 adds `unlisted` and
`base` and widens `name`, docs/plans/29-12-2026_plan_narratives-round-2.md section 2):
  form         empty, cut off, too long, or not plain text
  number       a number that is not an evidence number (rounding allowed, invented precision not)
  unit         a unit word after a number that no matching evidence number has
  sign         an explicit sign that no matching evidence number has
  name         a sensor that is not in the evidence, or one that does not exist (round 2: every
               SKAB sensor name counts as a mention anywhere, with or without the word "sensor")
  statistic    a statistic phrase that the sensors named in the sentence do not have
  direction    raises/lowers opposite to the evidence, in a sentence naming exactly one sensor
  unlisted     (round 2) raises/lowers said of the one sensor a sentence names, which the evidence
               lists no feature for (it is at most in deviation.outside)
  base         (round 2) a clause with "recent" and the base value's number: the base value
               called a recent average (the fix round narrowed it from the sentence)
  unsupported  causal, diagnostic, time, advice, certainty or first-person wording
  side         (anomaly) an inside/outside count claim that contradicts the evidence
  kind         (anomaly) a word that cannot belong to this kind of narrative ("interval")

What it cannot do: it checks form, numbers, names and word lists, not meaning. A sentence that
reuses allowed numbers and names in the wrong place passes unless a rule above happens to see it
(tests/test_narrative_checker.py documents these blind spots). Round 1's version was frozen at the
end of TAT-86 (the tag stage4-narratives-r1). This version is round 2's; it is developed on the
development set, has one fix round, and is frozen again with a new hash pin (TAT-92). Any later
change is a recorded change and invalidates the labelled sample.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from telltale.narrative.evidence import (
    DP_CYCLES,
    DP_PERCENT,
    DP_RANGE_WIDTHS,
    DP_SCORE,
    SKAB_SENSORS,
    check_evidence,
    round_half_up,
)

RULE_IDS = (
    "form",
    "number",
    "unit",
    "sign",
    "name",
    "statistic",
    "direction",
    "unlisted",
    "base",
    "unsupported",
    "side",
    "kind",
)
MAX_WORDS = 160
MAX_SENTENCES = 8

NUMBER_WORDS = {
    word: i
    for i, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split(),
        start=1,
    )
}
WORDS_RE = "|".join(NUMBER_WORDS)
COUNTED_NOUNS = r"(?:sensors?|features?|cycles?|rows?|readings?)"

# Words that cannot belong to a narrative of this kind of evidence. One constant, a test per entry.
KIND_WORDS: dict[str, tuple[str, ...]] = {"anomaly": ("interval",)}

# (label, pattern, flags). A test per label. Matching is on the text with the evidence's own
# caveat strings masked out, so a model that quotes them whole is not penalised.
LEXICON: tuple[tuple[str, str, int], ...] = (
    ("cause", r"\bcaus(?:e|es|ed|ing)\b", re.I),
    ("because", r"\bbecause\b", re.I),
    ("due to", r"\bdue\s+to\b", re.I),
    ("owing to", r"\bowing\s+to\b", re.I),
    ("result of", r"\bresult\s+of\b", re.I),
    ("leads to", r"\b(?:leads?|led|leading)\s+to\b", re.I),
    ("responsible for", r"\bresponsible\s+for\b", re.I),
    ("root cause", r"\broot\s+cause\b", re.I),
    ("driven by", r"\bdriven\s+by\b", re.I),
    ("fault", r"\bfaults?\b", re.I),
    ("malfunction", r"\bmalfunction(?:s|ed|ing)?\b", re.I),
    ("failing", r"\bfailing\b", re.I),
    ("failure of", r"\bfailures?\s+of\b", re.I),
    ("defect", r"\bdefects?\b", re.I),
    (
        "time claim",
        rf"\b(?:\d+(?:\.\d+)?|{WORDS_RE})\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\b",
        re.I,
    ),
    ("soon", r"\bsoon\b", re.I),
    ("imminent", r"\bimminent\b", re.I),
    ("about to", r"\babout\s+to\b", re.I),
    ("should", r"\bshould\b", re.I),
    ("must", r"\bmust\b", re.I),
    ("recommend", r"\brecommend(?:s|ed)?\b", re.I),
    ("advise", r"\badvis(?:e|es|ed)\b", re.I),
    ("need to", r"\bneeds?\s+to\b", re.I),
    ("inspect", r"\binspect(?:s|ed|ion)?\b", re.I),
    ("replace", r"\breplac(?:e|es|ed|ement)\b", re.I),
    ("repair", r"\brepair(?:s|ed)?\b", re.I),
    ("maintenance", r"\bmaintenance\b", re.I),
    ("definitely", r"\bdefinitely\b", re.I),
    ("certainly", r"\bcertainly\b", re.I),
    ("proves", r"\bproves\b", re.I),
    ("confirms", r"\bconfirms\b", re.I),
    ("guarantees", r"\bguarantees?\b", re.I),
    ("first person", r"\bI\b", 0),
    ("as an AI", r"\bas\s+an\s+ai\b", re.I),
)

# A denial of cause is not a claim of cause: "cause", "causes" or "caused" directly after not, no,
# nor, without, or "do/does not indicate" (with only these filler words between) is masked before
# the lexicon runs. Everything else is still scanned: "not caused by", "because", "due to".
# Round 2 fix round (TAT-92, F2): "actual" and "what" are filler words, "caused" is covered and
# "do/does not indicate" opens a denial, so "not the actual causes", "not what causes it" and "do
# not indicate actual causes" pass (round 1, version 7, had left the last two rejected).
NEGATED_CAUSE = re.compile(
    r"\b(?:not|no|nor|without|(?:do|does)\s+not\s+indicate)\s+"
    r"(?:(?:on|the|of|any|a|an|by|for|to|root|actual|what)\s+)*caus(?:e|es|ed)\b",
    re.I,
)

# Verb forms only: bare "lower" is also the interval's "lower" bound, so it is not a direction word.
UP_WORDS = re.compile(
    r"\b(?:raises?|raised|raising|increases?|increased|increasing|adds|"
    r"push(?:es)?\s+up|lengthens?|lengthened)\b",
    re.I,
)
DOWN_WORDS = re.compile(
    r"\b(?:lowers|lowered|lowering|reduces?|reduced|reducing|decreases?|decreased|decreasing|"
    r"push(?:es)?\s+down|shortens?|shortened)\b",
    re.I,
)

# statistic phrases -> the evidence statistics (RUL) or feature groups (anomaly) they can mean
GAP_PHRASE = re.compile(r"\bgap\b[^.;]{0,80}?\brecent\s+average\b", re.I)
STATISTIC_PHRASES: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\blatest\s+value\b", re.I), frozenset({"last", "raw"})),
    (re.compile(r"\brecent\s+average\b", re.I), frozenset({"mean"})),
    (re.compile(r"\brecent\s+variability\b", re.I), frozenset({"std"})),
    (re.compile(r"\brecent\s+trend\b", re.I), frozenset({"slope"})),
    (re.compile(r"\blast\b", re.I), frozenset({"last"})),
    (re.compile(r"\bmean\b", re.I), frozenset({"mean"})),
    (re.compile(r"\bstd\b", re.I), frozenset({"std"})),
    (re.compile(r"\bslope\b", re.I), frozenset({"slope"})),
    (re.compile(r"\bdev\b", re.I), frozenset({"dev"})),
)
DEV_ONLY = frozenset({"dev"})

INSIDE_WORD = re.compile(r"\b(?:inside|within)\b", re.I)
OUTSIDE_WORD = re.compile(
    r"\b(?:outside|beyond)\b"
    r"|\b(?:above|below)\s+(?:its|their|the)\s+(?:normal\s+)?(?:training\s+)?ranges?\b"
    r"|\bout[\s-]of[\s-](?:range|bounds)\b",
    re.I,
)
CLAUSE_SPLIT = re.compile(r",|;|\b(?:and|but|while|whereas|although)\b", re.I)
INT = rf"(?<![\w.])(?:\d+|{WORDS_RE})(?![\w.])"
K_OF_N = re.compile(rf"(?P<k>{INT})\s+(?:out\s+of|of)\s+(?:the\s+)?(?P<n>{INT})", re.I)
BARE_COUNT = re.compile(rf"(?P<k>{INT})\s+(?:\w+\s+)?sensors?\b", re.I)
ALL_WORD = re.compile(r"\b(?:all|every)\b", re.I)
NONE_WORD = re.compile(r"\b(?:none|no\s+(?:\w+\s+)?sensors?)\b", re.I)

UNIT_AFTER = re.compile(
    r"^\s*(?:(?P<pct>%|percent\b)|(?P<cyc>cycles?\b)|(?P<rw>range[\s-]+widths?\b)"
    r"|(?P<cnt>(?:rows?|sensors?|features?)\b))",
    re.I,
)
DIGITS = re.compile(
    r"(?<![\w.])(?P<sign>[+\-\u2212])?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
)
WORD_NUMBER = re.compile(rf"\b(?P<word>{WORDS_RE})\b(?=\s+{COUNTED_NOUNS}\b)", re.I)
SIGN_WORD = re.compile(r"\b(?P<w>minus|negative|plus|positive)\s+$", re.I)

FORM_PATTERNS: tuple[tuple[str, str], ...] = (
    ("url", r"https?://|\bwww\."),
    ("code mark", r"`"),
    ("emphasis mark", r"\*"),
    ("braces", r"[{}]"),
    ("table mark", r"\|"),
    ("link", r"\[[^\]]*\]\([^)]*\)"),
    ("heading", r"(?m)^\s*#{1,6}\s"),
    ("bullet", r"(?m)^\s*(?:[-\u2022]|\d+[.)])\s+"),
)


@dataclass(frozen=True)
class Violation:
    rule: str
    snippet: str


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    violations: tuple[Violation, ...]
    unchecked_direction: int  # sentences with a direction word that the rule could not check
    unchecked_statistic: int  # sentences with a statistic phrase that the rule could not check

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """Distinct rule ids, in the order of RULE_IDS."""
        found = {v.rule for v in self.violations}
        return tuple(rule for rule in RULE_IDS if rule in found)


@dataclass(frozen=True)
class EvNumber:
    value: float
    decimals: int
    tag: str  # cycles, percent, score, range_widths, count
    field: str


def evidence_numbers(evidence: Mapping[str, Any]) -> list[EvNumber]:
    """Every number the evidence holds, with the decimals it is shown with and its unit tag."""
    out: list[EvNumber] = []

    def add(value: float, decimals: int, tag: str, field: str) -> None:
        out.append(EvNumber(float(value), decimals, tag, field))

    e = evidence
    if e["kind"] == "rul":
        add(e["cycles_observed"], 0, "cycles", "cycles_observed")
        for key in ("point_cycles", "base_cycles", "other_contribution_cycles"):
            add(e[key], DP_CYCLES, "cycles", key)
        for key in ("lower", "upper", "width"):
            add(e["interval"][key], DP_CYCLES, "cycles", f"interval.{key}")
        add(e["interval"]["level_percent"], DP_PERCENT, "percent", "level_percent")
        for f in e["top_features"]:
            add(f["contribution_cycles"], DP_CYCLES, "cycles", "contribution_cycles")
        for s in e["top_sensors"]:
            add(s["contribution_cycles"], DP_CYCLES, "cycles", "sensor contribution_cycles")
        add(e["facts"]["n_features_listed"], 0, "count", "n_features_listed")
        add(e["facts"]["n_sensors_total"], 0, "count", "n_sensors_total")
    else:
        for key in ("score", "base_score", "threshold", "margin_over_threshold"):
            add(e[key], DP_SCORE, "score", key)
        add(e["other_contribution_score"], DP_SCORE, "score", "other_contribution_score")
        for f in e["top_features"]:
            add(f["contribution_score"], DP_SCORE, "score", "contribution_score")
        for o in e["deviation"]["outside"]:
            add(o["range_widths"], DP_RANGE_WIDTHS, "range_widths", "range_widths")
        d = e["deviation"]
        add(d["n_inside"], 0, "count", "n_inside")
        add(d["n_sensors"], 0, "count", "n_sensors")
        # derived once, here, so that "none are outside" and "1 of 8 is outside" can be stated
        add(d["n_sensors"] - d["n_inside"], 0, "count", "n_outside")
        add(e["facts"]["n_features_listed"], 0, "count", "n_features_listed")
    return out


def evidence_sensors(evidence: Mapping[str, Any]) -> set[str]:
    """Every sensor the evidence names."""
    names = {f["sensor"] for f in evidence["top_features"]}
    names |= {s["sensor"] for s in evidence.get("top_sensors", [])}
    if evidence["kind"] == "anomaly":
        names |= {o["sensor"] for o in evidence["deviation"]["outside"]}
    return names


def sensor_statistics(evidence: Mapping[str, Any]) -> dict[str, set[str]]:
    """Per sensor, the statistics (RUL) or feature groups (anomaly) the evidence lists for it."""
    key = "statistic" if evidence["kind"] == "rul" else "group"
    out: dict[str, set[str]] = {}
    for f in evidence["top_features"]:
        out.setdefault(f["sensor"], set()).add(f[key])
    return out


def sensor_signs(evidence: Mapping[str, Any]) -> dict[str, set[str]]:
    """Per sensor, the signs ('+', '-') of its signed contributions in the evidence."""
    out: dict[str, set[str]] = {}

    def add(sensor: str, value: float) -> None:
        if value != 0:
            out.setdefault(sensor, set()).add("+" if value > 0 else "-")

    if evidence["kind"] == "rul":
        for f in evidence["top_features"]:
            add(f["sensor"], f["contribution_cycles"])
        for s in evidence["top_sensors"]:
            add(s["sensor"], s["contribution_cycles"])
    else:
        for f in evidence["top_features"]:
            add(f["sensor"], f["contribution_score"])
    return out


# --- text helpers ---


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence: split after . ! ? followed by white space."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+", text):
        if text[start : m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _name_pattern(name: str) -> str:
    parts = re.findall(r"[a-z]+|\d+", name)
    return "(?<![a-z0-9])" + r"[\s_\-]*".join(parts) + "(?![a-z0-9])"


# Round 2: every SKAB sensor name is a mention anywhere in the text (a bare "pressure" too).
_NAMED = [(re.compile(_name_pattern(n), re.I), n) for n in SKAB_SENSORS]
_IDENTIFIER = re.compile(r"(?<![a-z0-9_])(sensor|setting)[\s_\-]*(\d+)(?![a-z0-9]|\.\d)", re.I)


@dataclass(frozen=True)
class SensorMention:
    start: int
    end: int
    name: str  # normalised: sensor_4, setting_1, thermocouple, volume_flow_rate_rms
    text: str


def sensor_mentions(text: str) -> list[SensorMention]:
    """Every sensor named in the text, normalised; overlaps keep the earliest, longest."""
    found: list[SensorMention] = []
    for m in _IDENTIFIER.finditer(text):
        found.append(SensorMention(m.start(), m.end(), f"{m[1].lower()}_{int(m[2])}", m[0]))
    for pattern, name in _NAMED:
        for m in pattern.finditer(text):
            found.append(SensorMention(m.start(), m.end(), name, m[0]))
    found.sort(key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[SensorMention] = []
    for mention in found:
        if not kept or mention.start >= kept[-1].end:
            kept.append(mention)
    return kept


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)


@dataclass(frozen=True)
class NumberMention:
    text: str
    value: Decimal  # magnitude
    decimals: int
    sign: str | None  # "+", "-" or None
    unit: str | None  # cycles, percent, range_widths, count or None


def number_mentions(masked: str) -> list[NumberMention]:
    """Numbers in text whose sensor names are already masked out."""
    out: list[NumberMention] = []
    for m in DIGITS.finditer(masked):
        digits = m["int"].replace(",", "")
        frac = m["frac"] or ""
        sign = m["sign"]
        if sign is None:
            word = SIGN_WORD.search(masked[: m.start()])
            sign = (
                {"minus": "-", "negative": "-", "plus": "+", "positive": "+"}[word["w"].lower()]
                if word
                else None
            )
        elif sign in "-\u2212":
            sign = "-"
        unit = None
        after = UNIT_AFTER.match(masked[m.end() :])
        if after:
            unit = (
                "percent" if after["pct"] else "cycles" if after["cyc"]
                else "range_widths" if after["rw"] else "count"
            )  # fmt: skip
        out.append(
            NumberMention(m[0], Decimal(digits + frac), len(frac) - 1 if frac else 0, sign, unit)
        )
    for m in WORD_NUMBER.finditer(masked):
        noun = re.match(rf"\s+({COUNTED_NOUNS})", masked[m.end() :], re.I)[1].lower()
        unit = "cycles" if noun.startswith("cycle") else "count"
        out.append(NumberMention(m[0], Decimal(NUMBER_WORDS[m["word"].lower()]), 0, None, unit))
    return out


def number_matches(mention: NumberMention, ev: EvNumber) -> bool:
    """x with d decimals matches v shown with e decimals when d <= e and round(|v|, d) == |x|."""
    if mention.decimals > ev.decimals:
        return False
    return Decimal(repr(round_half_up(abs(ev.value), mention.decimals))) == mention.value


def _count_value(text: str) -> int:
    return NUMBER_WORDS[text.lower()] if text.lower() in NUMBER_WORDS else int(text)


# --- the rules ---


def _form(text: str, finish_reason: str) -> list[Violation]:
    out: list[Violation] = []
    if not text.strip():
        return [Violation("form", "empty")]
    if finish_reason != "stop":
        out.append(Violation("form", f"finish reason {finish_reason!r}, not 'stop'"))
    words = len(text.split())
    if words > MAX_WORDS:
        out.append(Violation("form", f"{words} words, at most {MAX_WORDS}"))
    sentences = len(sentence_spans(text))
    if sentences > MAX_SENTENCES:
        out.append(Violation("form", f"{sentences} sentences, at most {MAX_SENTENCES}"))
    for label, pattern in FORM_PATTERNS:
        m = re.search(pattern, text)
        if m:
            out.append(Violation("form", f"{label}: {m[0].strip()!r}"))
    return out


def _numbers(masked: str, numbers: list[EvNumber]) -> list[Violation]:
    out: list[Violation] = []
    for mention in number_mentions(masked):
        candidates = [ev for ev in numbers if number_matches(mention, ev)]
        if not candidates:
            out.append(Violation("number", mention.text.strip()))
            continue
        compatible = candidates
        if mention.unit:
            compatible = [ev for ev in candidates if ev.tag == mention.unit]
            if not compatible:
                out.append(Violation("unit", f"{mention.text.strip()} {mention.unit}"))
                compatible = candidates
        if mention.sign and not any(
            ev.value == 0 or (ev.value > 0) == (mention.sign == "+") for ev in compatible
        ):
            out.append(Violation("sign", f"{mention.sign}{mention.value}"))
    return out


def _names(mentions: list[SensorMention], allowed: set[str]) -> list[Violation]:
    return [Violation("name", m.text) for m in mentions if m.name not in allowed]


def _statistic_and_direction(
    text: str,
    spans: list[tuple[int, int]],
    mentions: list[SensorMention],
    evidence: Mapping[str, Any],
) -> tuple[list[Violation], int, int]:
    stats_of = sensor_statistics(evidence)
    signs_of = sensor_signs(evidence)
    allowed = evidence_sensors(evidence)
    out: list[Violation] = []
    unchecked_direction = unchecked_statistic = 0
    for start, end in spans:
        sentence = text[start:end]
        named = {m.name for m in mentions if start <= m.start < end and m.name in allowed}

        phrases: list[frozenset[str]] = []
        rest = sentence
        for gap in GAP_PHRASE.finditer(sentence):
            phrases.append(DEV_ONLY)
            rest = rest.replace(gap[0], " " * len(gap[0]))
        for pattern, meaning in STATISTIC_PHRASES:
            phrases += [meaning] * len(pattern.findall(rest))
        if phrases:
            if not named:
                unchecked_statistic += 1
            else:
                listed = set().union(*(stats_of.get(s, set()) for s in named))
                for meaning in phrases:
                    if not meaning & listed:
                        out.append(Violation("statistic", sentence.strip()))
                        break

        ups, downs = UP_WORDS.findall(sentence), DOWN_WORDS.findall(sentence)
        if ups or downs:
            if len(named) != 1:
                unchecked_direction += 1
            else:
                (sensor,) = named
                signs = signs_of.get(sensor, set())
                if not signs:
                    # round 2 (unlisted): the sensor has no listed feature, so it cannot be said
                    # to raise or lower the output
                    out.append(Violation("unlisted", sentence.strip()))
                elif (ups and "+" not in signs) or (downs and "-" not in signs):
                    out.append(Violation("direction", sentence.strip()))
    return out, unchecked_direction, unchecked_statistic


RECENT = re.compile(r"\brecent\b", re.I)


def _base(
    text: str,
    spans: list[tuple[int, int]],
    masked: str,
    evidence: Mapping[str, Any],
) -> list[Violation]:
    """Round 2: a sentence with "recent" and the base value's number (the base called a recent
    average). `masked` is the text with sensor names blanked, so "sensor_4" is not a number."""
    if evidence["kind"] == "rul":
        base = EvNumber(float(evidence["base_cycles"]), DP_CYCLES, "cycles", "base_cycles")
    else:
        base = EvNumber(float(evidence["base_score"]), DP_SCORE, "score", "base_score")
    out: list[Violation] = []
    for start, end in spans:
        # Round 2 fix round (TAT-92, F1): the clause, not the whole sentence. The template says
        # "Compared with the model's average prediction of 103.9 cycles, the prediction depends
        # most on the recent average of sensor_4", which is one sentence but two clauses.
        sentence = text[start:end]
        bounds = [0]
        for m in CLAUSE_SPLIT.finditer(sentence):
            bounds += [m.start(), m.end()]
        bounds.append(len(sentence))
        for a, b in zip(bounds[::2], bounds[1::2], strict=True):
            clause = sentence[a:b]
            if not RECENT.search(clause):
                continue
            if any(number_matches(m, base) for m in number_mentions(masked[start + a : start + b])):
                out.append(Violation("base", clause.strip()))
    return out


def _lexicon(text: str, evidence: Mapping[str, Any]) -> list[Violation]:
    masked = text
    for caveat in evidence["caveats"].values():
        pattern = r"\s+".join(re.escape(word) for word in caveat.split())
        masked = re.sub(rf"\b{pattern}\b", " ", masked, flags=re.I)
    masked = NEGATED_CAUSE.sub(" ", masked)
    out: list[Violation] = []
    for label, pattern, flags in LEXICON:
        m = re.search(pattern, masked, flags)
        if m:
            out.append(Violation("unsupported", f"{label}: {m[0]!r}"))
    return out


def _side(text: str, spans: list[tuple[int, int]], evidence: Mapping[str, Any]) -> list[Violation]:
    d = evidence["deviation"]
    n_in, n_total = d["n_inside"], d["n_sensors"]
    n_out = n_total - n_in
    out: list[Violation] = []
    for start, end in spans:
        for clause in CLAUSE_SPLIT.split(text[start:end]):
            clause_text = clause or ""
            inside, outside = INSIDE_WORD.search(clause_text), OUTSIDE_WORD.search(clause_text)
            if not (inside or outside):
                continue
            wanted = ({n_in} if inside else set()) | ({n_out} if outside else set())
            bad = False
            rest = clause_text
            for m in K_OF_N.finditer(clause_text):
                if _count_value(m["n"]) != n_total or _count_value(m["k"]) not in wanted:
                    bad = True
                rest = rest.replace(m[0], " " * len(m[0]))
            for m in BARE_COUNT.finditer(rest):
                if _count_value(m["k"]) not in wanted:
                    bad = True
            has_sensors = re.search(r"\bsensors?\b", clause_text, re.I)
            if ALL_WORD.search(rest) and has_sensors and n_total not in wanted:
                bad = True
            if NONE_WORD.search(rest) and 0 not in wanted:
                bad = True
            if bad:
                out.append(Violation("side", clause_text.strip()))
    return out


def _kind(text: str, kind: str) -> list[Violation]:
    out = []
    for word in KIND_WORDS.get(kind, ()):
        m = re.search(rf"\b{re.escape(word)}s?\b", text, re.I)
        if m:
            out.append(Violation("kind", m[0]))
    return out


def check(text: str, evidence: Mapping[str, Any], finish_reason: str = "stop") -> Verdict:
    """Apply every rule to a narrative. Raises ValueError if the evidence is not valid evidence."""
    check_evidence(evidence)
    violations = _form(text, finish_reason)
    spans = sentence_spans(text)
    mentions = sensor_mentions(text)
    masked = _mask(text, [(m.start, m.end) for m in mentions])

    violations += _numbers(masked, evidence_numbers(evidence))
    violations += _names(mentions, evidence_sensors(evidence))
    more, unchecked_direction, unchecked_statistic = _statistic_and_direction(
        text, spans, mentions, evidence
    )
    violations += more
    violations += _base(text, spans, masked, evidence)
    violations += _lexicon(text, evidence)
    if evidence["kind"] == "anomaly":
        violations += _side(text, spans, evidence)
    violations += _kind(text, evidence["kind"])

    order = {rule: i for i, rule in enumerate(RULE_IDS)}
    violations.sort(key=lambda v: order[v.rule])
    return Verdict(not violations, tuple(violations), unchecked_direction, unchecked_statistic)
