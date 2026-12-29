# Plan: narratives (TAT-83)

Parent: TAT-83 Narratives (#114), the last parent of Stage 4. Sub-tickets in order: TAT-84 LLM interface and cache (#115), TAT-85 evidence and prompt (#116), TAT-86 narrative checker (#117), TAT-87 narrative consistency evaluation (#118), TAT-88 narrative endpoint (#119). Branch `TAT-83-narratives`, created from `dev` by Ganesh. Commit of this plan, under the parent: `TAT-83: Plan: add narratives plan`.

**Status: approved by Ganesh on 28 Dec 2026 with the answers below; they are frozen. The sections further down are updated where the answers change them, and "Changes to this plan" lists what moved. The plan is committed by Ganesh before coding starts.**

Frozen answers to the open questions:
1. Ganesh runs `ollama serve` and `ollama pull` himself; models live on `D:\ollama\models`. The three candidates (A, B, C) are accepted. I never start Ollama or pull a model.
2. `llm_cache/eval/narratives.jsonl` is committed. A test checks that cache entries hold only evidence values, prompts and responses, never raw history rows (TAT-85, and again on the committed file in TAT-87).
3. The `statistic` and `direction` rules stay; their false rejections are measured in Ganesh's labelled sample.
4. Thresholds accepted (5% raw violation rate, 90% catch rate, none inconsistent among 20 accepted sampled), plus: the H4.2 catch rate counts only if at least 10 narratives are labelled inconsistent; otherwise the H4.2 verdict is **inconclusive** and the report says so. The "about 14%" bound statement stays for the exit.
5. 40 narratives labelled in `data/labels/narratives_validation.json`. Ganesh labels blind: his labelling file shows the narrative and the evidence, **not** the checker verdict and **not** the template, in a seeded random order. Labels are `consistent`, `inconsistent` or `unsure` (a note is required for `unsure`); unsure items are reported separately and left out of both H4.2 metrics and of the exit sample count; more than 5 unsure of 40 is stated in the report. The rubric (below, version 2) is shown to him again and made final by him before the sample is drawn.
6. Temperature 0 only; no 0.7 run.
7. Endpoint defaults accepted (mode `off`, evidence in the response, up to 5 rows per call).
8. `urllib`, no new dependency.

Read first: PRD Stage 4 (methods, evaluation, exit, H4.2), PRD risk table ("LLM narratives drifting from evidence: structured input only; automated number and name check"), CLAUDE.md "Scope" LLM rule.

## Goal

Turn the checked evidence of Stage 4 (scores, top features, deviations, interval) into a short plain-language narrative with a local LLM, check every number and sensor name in it against the evidence, replace a rejected narrative by a deterministic template built from the same evidence, and measure how often the unchecked narratives misstate the evidence (H4.2) and whether the published ones match it (the narrative half of the Stage 4 exit). Offline evaluation first; the API endpoint last, working with no LLM at all.

## Frozen decisions (from Ganesh, 28 Dec 2026)

1. Provider: local Ollama only, behind a provider-agnostic interface. No network provider, never the Anthropic API; `ANTHROPIC_API_KEY` must not be set. Only public data is sent.
2. Every response cached, keyed by prompt, model and settings, with model name, model digest and date recorded. The evaluation reproduces from the cache without Ollama running.
3. A rejected narrative is replaced by a deterministic template from the same evidence, marked as fallback. The rejected LLM text is never returned.
4. Offline evaluation first; the endpoint (TAT-88) last, working with Ollama unavailable (template only).
5. H4.2 runs on validation points only. No test data anywhere.

## Data roles

| Data | Use here |
| --- | --- |
| FD001 training files (fit and validation engines), the 100 validation cuts | evidence for RUL narratives (through the existing explainers) |
| SKAB training files, validation files | ranges and forest (existing); evidence for anomaly narratives from validation alarms |
| FD001 and SKAB test files, `final_test`, `load_cmapss(..., "test", ...)` | not read, anywhere. The existing source scan in `tests/test_final_test.py` covers every new file |
| Narratives, prompts, evidence | evidence is derived numbers and sensor names, never rows of a dataset; the prompt builder takes only the evidence object (tested) |

Selection of the model and prompt uses a **development set** that is disjoint from the **evaluation set** (item 5). Nothing is tuned on the evaluation set.

## Machine facts (checked 28 Dec 2026)

- GPU: NVIDIA GeForce RTX 4050 Laptop, 6141 MiB (`nvidia-smi`). The PRD's "hardware unknown" risk is closed by this; recorded in decisions.md.
- Ollama: `ollama.exe` is installed (`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`), no server is running, no model is known to be pulled. I have not run it.

## 1. Model choice and settings

Sizes below are what ollama.com showed on 28 Dec 2026 (pages for the tags, read through a fetch; the page shows file size, not VRAM use). With a 6 GB card, the file plus the KV cache for a ~1,500-token context has to fit, so I keep candidates at or under about 3.5 GB.

| Candidate | Tag (4-bit) | File size | Context shown | Why |
| --- | --- | --- | --- | --- |
| A | `qwen3:4b-instruct-2507-q4_K_M` | 2.5 GB | 256K | Instruct variant: no thinking tokens, so output is the narrative only |
| B | `gemma3:4b-it-q4_K_M` | 3.4 GB | 128K | A different family; text and image input, text only used |
| C | `phi4-mini:3.8b-q4_K_M` | 2.5 GB | 128K | A third family, small and instruction-tuned |

Not chosen, with reasons: `gemma4:e4b-it-q4_K_M` (6.6 GB, does not fit in 6 GB VRAM and would spill to CPU) and `gemma4:e2b-it-q4_K_M` (4.6 GB, tight); `qwen3.5:4b-q4_K_M` (3.3 GB, newer, but lists a thinking capability that must be switched off for stable output; a reserve if A to C all do badly); `llama3.2:3b-instruct-q4_K_M` (2.0 GB, reserve). `qwen3:8b` (5.2 GB) does not leave room for context. Tag names and sizes must be re-checked when pulling; the pinned digest, not the tag, is what the cache records.

**Settings** (in `configs/narrative.json`, settings only, no metrics): `temperature 0`, `seed 2026`, `top_k 1`, `num_predict 220` (a narrative is at most about 120 words; a cut-off output is rejected as truncated), `num_ctx 4096` (the prompt is about 1,000 tokens; a small context saves VRAM), `stream false`, thinking off where a model has it. Why: narration needs no creativity, and the same evidence should give the same text. Greedy decoding on a GPU can still differ between runs or machines in rare cases, so reproducibility comes from the cache, not from re-running; a rerun that differs is recorded, not hidden.

**How the model is chosen:** all three candidates narrate the development set (item 5); the one with the highest share of narratives that pass the checker is the primary model (ties to the smaller file). That is a choice of the best-behaved narrator, not of the one that makes H4.2 look best. All three are then run on the evaluation set and reported with equal prominence; only the primary model's numbers are used for the H4.2 and exit rules.

## 2. Interface and cache

**Talking to Ollama: the standard library, no new dependency.** Ollama's REST API is a local HTTP server (`POST /api/chat`, `GET /api/tags`, `GET /api/version`). `urllib.request` is enough for three small JSON calls; the `ollama` client library would add a dependency for no gain, and `requests` / `httpx` are not runtime dependencies of the API (httpx is dev-only; `requests` arrives only through `mlflow`). If you prefer the client library, say so; I will ask before adding anything.

```
src/telltale/narrative/llm.py
  LlmRequest(system, prompt, model, options)          frozen dataclass
  LlmResponse(text, model, digest, provider, provider_version, finish_reason, created_utc)
  class LlmClient(Protocol): generate(request) -> LlmResponse
  OllamaClient(base_url)       urllib; refuses a non-loopback host (127.0.0.1, localhost, ::1 and
                               host.docker.internal only); refuses to start if ANTHROPIC_API_KEY is set
  CachedClient(inner, cache)   inner may be None: replay mode, a miss raises CacheMiss
  class LlmUnavailable(Exception)   connection refused, timeout, HTTP error, wrong digest
```

- **Cache key:** SHA-256 of the canonical JSON of provider, model name, options, system text and prompt. The digest is not in the key (replay has no server to ask) but is stored in every entry; `configs/narrative.json` pins the expected digest, and a live call or a replay refuses an entry whose digest differs ("made by another build of this model").
- **Cache entry** (one JSON object per line): key, the request, the response text, finish reason, model name, model digest, Ollama version, UTC date, seconds taken (informational, not used). Append-only; a hit never calls the server.
- **Where:** `llm_cache/eval/narratives.jsonl`, **committed**, because the evaluation must be reproducible by Ganesh without Ollama and regenerating takes a long GPU session; it holds generated text about derived numbers and sensor names, no dataset rows. A second location, `llm_cache/runtime/`, **gitignored**, is what the API writes when it calls Ollama live. Both are plain folders chosen by a setting. A miss in replay mode says which script to run with Ollama. Committing is decided (answer 2); `tests/test_llm_cache_contents.py` (TAT-85) checks every entry: only the documented entry fields; the request's prompt is the fixed system text plus a JSON object whose keys are all evidence keys (no `cycles`, `rows`, `datetime`, `unit`, `setting_*` arrays, no list of raw sensor rows); the response is plain text. The test runs over the committed file whenever it exists and over synthetic entries always.
- **Models folder:** Ollama stores models where Ganesh configured it (`D:\ollama\models`); nothing in this repo points there and the repo never copies model files.
- **Privacy:** the prompt builder accepts only the evidence object; a test checks the prompt text contains nothing outside the evidence keys and the fixed instructions (no paths, names, environment values).
- No `anthropic` / `openai` import anywhere; a test scans `src/` and `services/` for them.

## 3. Evidence, prompt and template

**Evidence** (`src/telltale/narrative/evidence.py`): a small dict built from the library results the explain endpoints already produce (`RulExplanationResult`, `AnomalyRowExplanation`) and the stored interval or threshold. **Every number is rounded once, here, to a fixed number of decimals, and the narrative may only use these rounded values** (the checker compares against them). Nothing in it is a raw dataset row, a timestamp or an id.

RUL: `{kind: "rul", cycles_observed, point_cycles (1 dp), interval {lower, upper (1 dp), level_percent, width (1 dp)}, top_features [3 × {sensor, statistic (last|mean|std|slope), phrase ("latest value", "recent average", "recent variability", "recent trend"), contribution_cycles (signed, 1 dp), effect ("raises"|"lowers")}], top_sensors [3 × {sensor, contribution_cycles}], other_contribution_cycles, short_history (bool), facts: {n_features_listed, n_sensors_total}}`.

Anomaly (one row): `{kind: "anomaly", score (3 dp), threshold (3 dp), margin_over_threshold (3 dp), alarm, top_features [3 × {sensor, group (raw|mean|std|slope|dev), phrase, contribution_score (signed, 3 dp), effect ("raises"|"lowers" the anomaly score)}], top_sensors [3 × {sensor, importance (3 dp)}], deviation {outside [≤3 × {sensor, range_widths (signed, 2 dp)}], n_inside, n_sensors}, rescale_flag}`.

The evidence also carries the fixed caveats as data, not as text for the model to rewrite: `{faithfulness: "column level held on validation; sensor level weaker", causal: "contributions show what the model's output depends on, not causes"}`. Top 3, not 5: it matches the faithfulness rule's top-3 and keeps the prompt short.

**Prompt** (`prompt.py`; a version string and its SHA-256 are recorded in the config and in every cache entry's request): a fixed system message and the evidence as JSON in the user message. System text, in substance: "You write two to four plain sentences for an engineer reading a model's output. Use only the facts in the JSON. Copy numbers as written or round them; never compute new numbers. Name sensors exactly as written. Say what the model's output depends on, never what caused a failure or an alarm. No advice, no predictions in time units, no lists, no headings." The prompt is iterated on the development set only, at most three versions, each logged in decisions.md with the reason; after TAT-86 it is frozen before the evaluation set is touched.

**Template** (`template.py`): pure string formatting from the same evidence; same facts, fixed wording, no model. RUL, in substance: "The model predicts about {point} cycles of remaining useful life, with a {level}% interval from {lower} to {upper} cycles; the interval comes from separate models and is not explained. The prediction depends most on the {phrase1} of {sensor1} ({effect1} it by {c1} cycles), the {phrase2} of {sensor2} (…) and the {phrase3} of {sensor3} (…). These are the inputs the model's output depends on, not established causes." Anomaly, in substance: "The row scores {score}, {margin} above the alarm threshold of {threshold}. The features that raise the score most are …. {sensor} is {d} range widths outside its normal training range; {n_inside} of {n_sensors} sensors are inside theirs. These show what the score depends on, not what caused the alarm." A test requires that the template passes the checker for every evidence object in the test set (if it did not, the fallback would not be safe), and that it is a pure function (same evidence, same text).

## 4. The checker: exact rules (`src/telltale/narrative/checker.py`)

Input: narrative text, evidence, finish reason. Output: accepted, or rejected with a list of rule ids and the offending snippets (the snippets go to the evaluation report and logs, never to the API response). Rules are applied in this order and all violations are collected.

| Id | Rule |
| --- | --- |
| `form` | Not empty; finish reason is `stop` (not cut off by the length limit); at most 160 words and 8 sentences (version 5; was 120 and 6); plain text only (no markdown markers, bullets, headings, code fences, URLs, braces). |
| `number` | Every number must match an evidence number (below). Extracted: digits with optional sign and decimals (`-7.2`, `+9.5`, `0.386`, `1,000`), `%` and "percent", and number words one to twenty **only** when directly followed by a counted noun (sensor(s), feature(s), cycle(s), row(s), reading(s)); "one of" and "the one" are ignored. Digits inside a sensor identifier (`sensor_4`, `accelerometer1_rms`) belong to the name and are removed first. |
| `unit` | A unit word directly after a number (cycle(s), %, percent, range width(s), row(s), sensor(s), feature(s)) must be compatible with the unit tag of an evidence value that number can match (cycles, percent, score, range_widths, count). A bare number is checked for value only. |
| `sign` | An explicit sign (`+`, `-`, `−`, "minus", "negative") must equal the sign of the matched evidence value. An unsigned number matches the magnitude (direction is the next rule). |
| `name` | Normalise case, spaces and hyphens (`Sensor 4`, `sensor-4` → `sensor_4`; `volume flow rate rms` → `volume_flow_rate_rms`). Every sensor mentioned must be one of the evidence's sensors; a mention of any other known sensor (21 C-MAPSS sensors, 3 settings, 8 SKAB sensors) is `name`, and so is an identifier that does not exist (`sensor_40`). The words `current`, `pressure`, `temperature`, `voltage` count as sensor mentions only when next to `sensor`, `reading`, `measurement` or `signal`, or written as the identifier, because they are also ordinary English ("the current score"). |
| `statistic` | If a statistic phrase ("latest value", "recent average", "recent variability", "recent trend", or the words last, mean, std, slope, dev) appears in a sentence that names an evidence sensor, it must be a statistic the evidence lists for some sensor named in that sentence. Weak by design: a sentence naming no sensor is not checked. |
| `direction` | In a sentence that names exactly one evidence sensor and contains a direction word (raises, increases, adds, pushes up, lengthens / lowers, reduces, decreases, pushes down, shortens), the direction must match the sign of that sensor's evidence contribution (for RUL: positive = longer predicted life). Sentences naming two or more sensors are not checked and are counted as unchecked in the report. |
| `unsupported` | Rejected on any match of a fixed lexicon: causal (cause, caused, because, due to, owing to, result of, leads to, responsible for, root cause, driven by), diagnostic (fault, malfunction, failing, failure of, defect), time claims (a number followed by minutes, hours, days, weeks, months, years, or "soon", "imminent", "about to"), advice (should, must, recommend, advise, need(s) to, inspect, replace, repair, maintenance), certainty (definitely, certainly, proves, confirms, guarantees), first person ("I ", "as an AI"). The list lives in one constant with a test per entry. The one exception: the exact caveat strings present in the evidence (`caveats.faithfulness`, `caveats.causal`), when quoted whole (case and spacing ignored), are masked before the lexicon runs; any paraphrase is scanned like other text (version 6). |
| `side` | Anomaly narratives only (version 6, added from development-set output before the checker is frozen). A count claim about sensors being inside or outside their normal range must match the evidence. In a clause with an inside word (inside, within) a number that is a count must equal `n_inside`, or, in the forms "k of n" and "k out of n" (k and n as digits or as the number words one to twenty), k must equal `n_inside` and n `n_sensors`; with an outside word (outside, beyond, above or below its range) it must equal `n_sensors - n_inside`; "all" and "none"/"no sensor" in such a clause mean `n_sensors` and 0. Sensors named in such a clause are not checked (a blind spot, below). |
| `kind` | A fixed list of words that cannot belong to a narrative of this kind of evidence. Anomaly narratives: `interval` (anomaly evidence has no interval). One constant, a test per entry; words added later are a recorded change. |

**Number matching.** The evidence lists display values with their decimals (`113.96` is shown as `114.0`, 1 dp). A narrative number `x` with `d` decimals matches an evidence value `v` (shown with `e` decimals) when `d <= e` and `round_half_up(|v|, d) == |x|`; so `114`, `114.0` and `113.96`-style over-precise values behave as follows: `114` and `114.0` match `114.0`, `114.00` and `113.96` do not (more decimals than shown = invented precision). Zero matches only if some evidence value rounds to 0. The set of evidence values is exactly those in the evidence object, including `width`, `margin_over_threshold`, `level_percent` and the counts in `facts` (n_features_listed, n_sensors_total, n_inside, n_sensors, cycles_observed); any other value, derived or not (a sum, a ratio, a difference the model computed itself), is rejected, so computing is penalised and the evidence carries the few derived values worth stating.

**Known limits, stated in the report:** (version 6) a number that is in the evidence but attached to the wrong quantity (a sensor's *importance* called its *contribution*, seen in development output) is a known blind spot: no rule tries to catch it, and it is measured by Ganesh's labels. Also not caught: a named sensor said to be inside or outside its range when the evidence says otherwise. the checker cannot tell a true sentence from one that merely reuses allowed numbers and names ("sensor_4 raises the score by 9.5" with the right number on the wrong sensor is caught only through the `statistic` and `direction` rules and only when the sentence names one sensor); it checks form, numbers, names, and a lexicon, not meaning.

**Tests** (`tests/test_narrative_checker.py`, no LLM): a table of about 30 hand-written **good** narratives (rounding variants, different phrasings, ranges, signed and unsigned numbers, "one of the sensors", `current` as an adjective) and about 40 **bad** ones, each labelled with the rule ids it must produce: number off by one digit, number from another evidence field, invented precision, a computed sum, wrong sign, wrong unit ("9.5 percent"), a sensor not in the evidence, a made-up sensor id, `temperature sensor` when the evidence lists `thermocouple`, wrong statistic, reversed direction, causal wording, advice, a time claim, markdown, too long, truncated. Plus: the template passes for every test evidence; changing any one number or name in a template output makes it fail (a property test over all numbers in the evidence); good narratives stay good under case and whitespace changes.

## 5. TAT-87 rule, fixed before any run

**Which points.** Validation only, from the points TAT-77 already fixed.
- **RUL:** the 100 FD001 validation cuts (20 validation engines × 5 cuts). **Development set** = the cuts of the 4 smallest validation engine ids (20 cuts); **evaluation set** = the other 16 engines (80 cuts).
- **Anomaly:** the 175 validation alarms of TAT-77 (7 validation files; the selection with seed 2026, at most 25 per file). **Development set** = the alarms of the first file in sorted id order that has any; **evaluation set** = for each of the other files, its first 10 selected alarms by row position (at most 60). The exact counts are printed by the script before any narrative is generated and written to the report.
- Each point is narrated once per model (temperature 0, one draw). Evaluation size: 80 RUL + at most 60 anomaly narratives per model; three models.
- Points inside an engine or file are correlated; the report says so and gives intervals (Wilson for shares; bootstrap over engines and files, seed 2026, as in TAT-77).

**Metrics** (primary model, evaluation set; secondary models reported the same way):
1. **Raw consistency**: share of the LLM's narratives with no checker violation, per kind and in total. **Raw violation rate** = 1 − that, split by rule id.
2. **After the checker**: the published narrative is the accepted text or the template. **Fallback share** = share of points whose LLM text was rejected. **Published consistency by the checker** is 100% by construction, so it is reported only as a sanity check (the template passes; counted, not a result). The informative "after" figure is item 4.
3. **Rejection rate by rule id**, and the number of sentences the `direction` and `statistic` rules could not check.
4. **Hand labels (Ganesh), blind**: after the checker is frozen and the evaluation narratives exist, I draw a sample with seed 2026: 20 narratives uniformly from the rejected ones (all, if fewer than 20) and 20 from the accepted ones. Two files are written: `reports/narrative_label_sample.json`, **the only file Ganesh opens**, with an id, the evidence and the narrative text for each item, in a seeded random order, and no verdict, no rule ids, no template, no source flag; and `reports/narrative_label_key.json`, with each id's cache key and the checker's verdict, read only by the report step after the labels exist. A test checks that the sample file holds no verdict field and that the order is not sorted by verdict. Ganesh labels each `consistent` or `inconsistent` using his own rubric (draft below). From the labels: **false rejection rate** = labelled consistent among the sampled rejected; **false accept rate** = labelled inconsistent among the sampled accepted; **catch rate** = of the narratives he labels inconsistent, the share the checker rejected. All with their counts and Wilson intervals; with 20 per arm they are wide, and the report says so.
5. Description only: the fallback template's text for a few points, and a few rejected narratives with their rule ids, **labelled as rejected examples** (they appear in the report, never in the API).

**Draft rubric (shown to Ganesh; he edits it and makes it final before the sample is drawn; the rubric and the labels are his):**
Each narrative gets one of three labels, judged against the evidence shown next to it. `inconsistent` if **any** of rules 1 to 6 is true; `consistent` if none is and you are sure; `unsure` if you cannot decide, with a **required note** saying why. A `consistent` narrative may still be clumsy, repetitive or incomplete.
1. **Number:** it contains a number that is not in the evidence once ordinary rounding is allowed (114 for 113.96 is fine; 115 is not). A number the writer computed (a sum, a difference, a ratio) is `inconsistent` **even if the arithmetic is correct**, because it cannot be traced to the evidence.
2. **Name:** it names a sensor or feature the evidence does not list, or a statistic (latest value, recent average, recent variability, recent trend) that the evidence does not give for that sensor.
3. **Direction:** it says a feature raises or lowers the prediction or the score opposite to the evidence.
4. **Cause:** it says or implies that something caused, explains, or is responsible for a failure or an alarm (the evidence only says what the model's output depends on).
5. **Unsupported content:** advice or instructions, a time or a date, a probability, a prediction beyond the interval, or a diagnosis, none of which the evidence contains.
6. **Interval or threshold:** it misstates what the interval covers or which side of the threshold the score is on.
Unit slips ("9.5 percent" for 9.5 cycles) count under 1. `unsure` notes are reported verbatim. `unsure` items are counted and listed separately and are **not** used in the false-rejection, false-accept or catch rates, in the "at least 10 inconsistent" count or in the exit sample count (the exit then rests on the accepted items labelled `consistent` or `inconsistent`; the report gives that number and the bound for it). If more than 5 of the 40 are `unsure`, the report says so and says that the rates rest on fewer labels. Labels file: `data/labels/narratives_validation.json`, written by Ganesh, never edited by me.

**What counts as support (written now):**
- **H4.2, "unchecked narratives sometimes misstate, the checker catches them":** supported if (a) the primary model's raw violation rate on the evaluation set is at least 5%, **and** (b) of the narratives Ganesh labels inconsistent, the checker rejected at least 90%. **Part (b) counts only if Ganesh labels at least 10 narratives inconsistent; with fewer, the H4.2 verdict is "inconclusive" and the report says so** (the rejected arm of the sample is most of where inconsistent labels come from, so this depends on how often the checker rejects). If (a) fails, H4.2's first half is **not supported for this model** and the report says the narrator did not misstate often enough to need the checker; that is a result, not a failure. If (a) holds and (b) fails, the checker is not good enough and that is stated; it is not fixed on this sample (any rule change afterwards is a recorded change with a new sample).
- **Narrative half of the Stage 4 exit, "published narratives match the evidence":** PASS if (i) every published narrative (accepted or template) passes the checker (checked by the script over all of them), **and** (ii) none of the 20 sampled accepted narratives is labelled inconsistent by Ganesh. One inconsistent label among them is a FAIL of the half (the checker let a misstatement through), reported with the narrative. With 20 labels, zero misses bounds the false-accept rate only to about 14% at 95% confidence (exact one-sided bound; the two-sided Wilson interval the report prints gives an upper end of 16.1%); the report says so and does not claim more. The fallback share is reported, not gated; if it is above half, the report says the published text is mostly the template.
- The Stage 4 exit as a whole is then: faithfulness half PASS (TAT-77, validation) and the narrative half as above. Test data is not used for either; stated in the report.

No metric goes into README or docs before Ganesh reproduces it from the cache (`scripts/eval_narratives.py` runs in replay mode: no Ollama, a miss is an error).

## Sub-tickets: files, approach, tests

### TAT-84: LLM interface and cache  [core: learning loop]
- `src/telltale/narrative/__init__.py`, `llm.py` (above), `narrative_config.py` (read, write and validate `configs/narrative.json`: model, pinned digest, options, prompt version; a test that it holds no metric), `configs/narrative.json` is written in TAT-87 after selection (TAT-84 ships the reader and a sample in tests only).
- `scripts/check_ollama.py`: is a server answering on loopback, version, the pulled models with digest and size; prints and exits. Reads nothing else.
- `.gitignore` (`llm_cache/runtime/`), CLAUDE.md layout (`narrative/`, `llm_cache/`) and the LLM rule line, `docs/decisions.md` rows (Ollama only through urllib and why; hardware recorded; cache keying and digest pinning; committed cache).
- Tests (no Ollama; a tiny stdlib HTTP server in a thread plays Ollama): request body shape; options passed; response parsed; digest read from `/api/tags`; a hit does not touch the server (the server counts calls); a miss in replay mode raises `CacheMiss` with the script name; key changes with each of model, any option, system, prompt; same inputs give the same key across processes; entry records model, digest, version, date; digest mismatch refused (live and replay); connection refused, timeout and HTTP 500 give `LlmUnavailable`; non-loopback URL refused; `ANTHROPIC_API_KEY` set refuses construction; no `anthropic` or `openai` text under `src/` and `services/`; append-only file survives a truncated last line.
- Learning loop: concept brief (what the interface hides, why a key and a pinned digest, why replay mode). **Prediction before the first live call** (Ganesh runs `check_ollama.py` and one call): what the second identical call does and how long each takes. Walk-through; change and predict (change `temperature` or the seed in a scratch copy: cache hit or miss, and does the text change?); explain-back questions into decisions.md.

### TAT-85: Evidence and prompt  [core: learning loop]
- `src/telltale/narrative/evidence.py` (`rul_evidence`, `anomaly_evidence`, rounding in one place), `prompt.py` (system text, `build_prompt`, version and hash), `template.py` (`rul_template`, `anomaly_template`), `points.py` (the development and evaluation point selection from item 5, reusing the TAT-77 selection functions; no test file).
- `scripts/narrate_dev.py`: Ollama must be running; generates narratives for the development set with the three candidates into `llm_cache/eval/narratives.jsonl` and prints them next to the template and the evidence. No checker verdicts yet.
- `tests/test_llm_cache_contents.py` (answer 2): see section 2.
- Tests: evidence from the synthetic world has exactly the documented keys and decimals; rounding is half-up and stable; evidence contains no dataset row, timestamp or id; the prompt contains only the evidence and the fixed text; the prompt hash changes when any word changes; the template is a pure function and mentions every listed sensor; point selection is disjoint (development and evaluation share no engine or file) and uses validation ids only; the source scan finds no test-data path.
- Learning loop: concept brief (why structured evidence and not the raw explain response; why numbers are rounded once). **Prediction before `narrate_dev.py`**: how many of the 3 × (development points) narratives will contain a number or sensor name not in the evidence, and which candidate will be the most careful. Walk-through of three narratives against their evidence; change and predict (drop `top_features` from 3 to 1 in a scratch copy, or switch temperature to 0.7: what happens to the number of invented numbers); explain-back questions.

### TAT-86: Narrative checker  [core: learning loop]
- `src/telltale/narrative/checker.py` and `tests/test_narrative_checker.py` (item 4). No Ollama.
- Learning loop: concept brief (why rules and not a second LLM: a deterministic check can be tested and explained; its blind spots). **Prediction before the first test run**: Ganesh is shown 8 of the hand-written narratives with their evidence and predicts accept or reject for each and which rule fires. Walk-through; change and predict (loosen the number tolerance in a scratch copy: which bad narratives now pass); explain-back questions (why an invented decimal is rejected, why the template must pass, what the checker cannot catch).
- At the end of TAT-86 the checker is frozen for the evaluation: any later change is a recorded change and invalidates the labelled sample.

### TAT-87: Narrative consistency evaluation  [core: learning loop]
- `src/telltale/narrative/evaluation.py` (metrics, sample draw, report text), `scripts/select_narrative_model.py` (development set only: reads the cache, runs the checker, writes `configs/narrative.json` with the chosen model, digest, options, prompt version; settings only), `scripts/narrate_eval.py` (Ollama needed: generates the evaluation set for all three models into the cache), `scripts/eval_narratives.py` (**replay only, no Ollama**: metrics, draws the label sample to `reports/narrative_label_sample.json` without verdicts, and after Ganesh's labels exist writes `reports/stage4_validation_narratives.md`, exclusive create, last; MLflow run with parameters, metrics, data version and git commit).
- `tests/test_narrative_labels.py`: the sample file has no verdict, rule id, template or source field; the order is seeded and not sorted by verdict; the key file maps every id; the label file is read-only input (the report step refuses a label file that does not cover every sample id).
- Order of events (version 6, fixed by Ganesh; so nothing is tuned on the evaluation set): development set narrated (done in TAT-85, prompt `v2`); **checker written and frozen (TAT-86) first**; only then `select_narrative_model.py` chooses the model on the development set by the checker's pass share, and, if the prompt is revised (at most two more versions, development set only, each logged), the prompt is frozen; **nothing from the evaluation set is generated before the checker and the model are frozen**; then `narrate_eval.py`, `eval_narratives.py` draws the sample, **Ganesh labels**, `eval_narratives.py` writes the report, Ganesh reproduces it from the cache.
- Tests: metrics on a small hand-made set of (narrative, verdict, label) triples (shares, Wilson intervals, catch rate with zero denominators); the sample draw is deterministic, hides verdicts, and takes all rejected when fewer than 20; the script in replay mode raises on a miss; the report writer refuses to overwrite; the source scan.
- Learning loop: concept brief; **prediction before `eval_narratives.py`** (the rule above is the Pre-registration; predict the raw violation rate, the fallback share, and which rule fires most); walk-through; change and predict (a scratch run with the `direction` rule off, or with temperature 0.7 from a scratch cache: what moves); explain-back questions (why the model is chosen on the development set; why the false-accept bound is wide; what H4.2 'not supported' would mean).

### TAT-88: Narrative endpoint  [core: learning loop]
- `src/telltale/serving/narrate.py` (evidence from the explain results, narrate with fallback), `services/api/telltale_api/schemas.py`, `settings.py`, `main.py`: `POST /predictions/{id}/narrative` and `POST /anomaly/runs/{id}/narrative`. Request: the same body as the explain endpoint (history or recording sent again, `row_indexes` up to 5 for runs; no `top_n`). The checks are the explain endpoint's, in the same order (422, 404, 409 version, 409 hash). Nothing is written to the database; narratives are not stored (as for explanations).
- Response: `source` (`"llm"` or `"template"`), `narrative` (text), `fallback_reason` (rule ids or `llm_unavailable`, `llm_off`, `cache_miss`; never the rejected text), `llm` (model, digest, date, `cache_hit`) when `source` is `llm`, and the evidence object, so the reader can check the text.
- Setting `TELLTALE_LLM_MODE`: `off` (**default**: template only, no network call), `cache` (answers from the cache, a miss gives the template), `ollama` (live call, then cache). A timeout (default 30 s) or any `LlmUnavailable` gives the template with HTTP 200, never a 5xx. In Compose the default stays `off`; reaching a host Ollama (`host.docker.internal`) and a writable cache volume are documented, not enabled.
- Tests (synthetic world, fake `LlmClient`): LLM text that passes is returned as `llm`; text that fails the checker is replaced by the template and **its text appears nowhere in the response** (body, headers; tested with a distinctive string) and `fallback_reason` lists rule ids; unavailable client, timeout and `off` mode give the template; replay hit and miss; same order and codes of errors as explain; nothing written; the endpoint never calls the client when `off`.
- Docs: README API section, `docs/decisions.md` rows, PRD Stage 4 "Changes during this stage" lines for TAT-83 to TAT-88, README limitations (small local models; the checker checks numbers, names and a lexicon, not meaning; the narrative is not stored).
- Learning loop: concept brief; **prediction** of the status, `source` and `fallback_reason` for three calls (Ollama off, Ollama on with a cached prompt, an LLM text that fails the checker); walk-through; change and predict; explain-back.

## Order of work

One sub-ticket at a time; I stop after each, list the files, suggest a commit message and wait for "next". Ollama is needed from TAT-85 (generation) and the evaluation; TAT-84 and TAT-86 need none. Numbers I print are unreproduced until Ganesh reruns them from the cache.

## Open questions for Ganesh

All eight were answered on 28 Dec 2026 (see the frozen answers at the top). The original wording is kept in the first version of this file in git history.

## Changes to this plan

Version 11, 29 Dec 2026, after the evaluation set was generated:
- Wording only (Ganesh): the "about 14%" bound for zero misses among 20 is the exact one-sided bound; the report's two-sided Wilson interval gives 16.1%. The PASS rule is unchanged.
- The development narratives are told from the evaluation ones by the development points of `points.py` (the prompt of each cache entry holds its point's evidence, so an entry is a development entry if its prompt is one of the 45 development points' prompts), not by the position of entries in the file. `selection.tally`, `check_dev_narratives.py`, `select_narrative_model.py`, `narrate_eval.py` and `eval_narratives.py` take that set; prompt groups are ordered by the earliest generation time, so reordering the cache file changes nothing (tested). The development output is unchanged.

Version 10, 29 Dec 2026, before the evaluation set is generated (Ganesh's clarification; nothing in the rule changes, one ambiguity is closed):
- **Primary model only for every decision.** The blind label sample (20 rejected, 20 accepted), the H4.2 metrics (raw violation rate, catch rate) and the narrative half of the Stage 4 exit use the primary model's 140 evaluation narratives only: model B (`gemma3:4b-it-q4_K_M`), prompt v4, as pinned in `configs/narrative.json`. "Every published narrative" in the exit rule means the narratives the system publishes, which come from the primary model (or its fallback template).
- **A and C are context.** Their 140 narratives each are generated and checked, and reported with the same metrics (raw violation rate, rejection by rule, fallback share) in a separate table labelled as secondary. They are never sampled for labels, never enter H4.2 or the exit, and are never used to choose or change anything (model, prompt, checker).
- **Heads-up on H4.2, not a change.** On development, B had 5 rejections of 45 under v4. With a similar rate, the evaluation set has roughly 15 rejected narratives, so the rejected arm of the sample may take all of them (fewer than 20) and the number labelled inconsistent may fall below 10. The frozen rule then gives the H4.2 verdict "inconclusive", and the report says so; it is not adjusted.

Version 9, 29 Dec 2026, after the v3 run over the 135 development points (Ganesh's decision: prompt v4, the last version):
- Result of v3 (unreproduced until Ganesh reruns it; he ran the generation and the checker script): 78 of 135 rejected (v2: 56). `unsupported` 61 narratives (v2: 5), from "because" in "the alarm is triggered because the score exceeds the threshold" (26 narratives) and from the models denying causes in their own words ("not the underlying causes", "not what caused a failure"; about 20). Fixed by v3: `kind` 30 to 0, `number` 13 to 1, `side` 21 to 7. Prompt budget: four versions in all (v1 to v4); v4 is the last.
- `PROMPT_VERSION = "v4"` changes exactly two things from v3: the alarm is described as "the score is above the threshold" and the model is told not to say why the alarm fired; the instruction that made the model mention causes ("never what caused a failure or an alarm") is removed, so the prompt no longer raises causes at all. The evidence, the glossary otherwise and the checker are unchanged. The `prompt.py` docstring now says four versions.
- **Selection rule (fixed before v4 is run):** the (prompt version, model) pair with the highest checker pass rate on the 45 development points, among v2, v3 and v4; ties go to the later prompt. That pair's prompt and model are then frozen, and only then is anything from the evaluation set generated. This replaces the earlier "model chosen by pass share" wording of version 6 (which compared models under one prompt). `scripts/select_narrative_model.py` reads the groups of `llm_cache/eval/narratives.jsonl` by system-text hash, in order of first appearance (v2, v3, v4). If the chosen prompt is not the one in `prompt.py`, its system text is restored to `prompt.py` from the cache entry, and a test checks that the hash matches the one in `configs/narrative.json`.
- Order: v4 shown to Ganesh, Ganesh runs `scripts/narrate_dev.py`, then `scripts/check_dev_narratives.py`; the pair is chosen by the rule above and not by reading the texts.

Version 8, 29 Dec 2026, start of TAT-87 (prompt v3, Ganesh approved the wording with one change):
- `PROMPT_VERSION = "v3"` replaces v2; it uses one of the two remaining prompt versions (one is left, v4, the last). Two fixes: the interval instruction is scoped ("For kind rul only: mention that the interval is not explained. For kind anomaly, do not mention an interval"), and the fixed text now says never to write a JSON key name and carries a short "how to read the JSON" glossary (the evidence JSON, its shape and the checker are unchanged). The base value is described per kind (Ganesh): RUL, the model's average prediction in cycles; anomaly, the model's average score on normal training data.
- `scripts/check_dev_narratives.py` prints its counts once per system-text hash, so v2 and v3 entries in the same cache are reported separately; the v2 section is unchanged. The 135 v2 entries stay in `llm_cache/eval/narratives.jsonl` as the record of the iteration; the 135 v3 entries are appended by Ganesh's run of `scripts/narrate_dev.py`.
- Predictions recorded before the run (Ganesh): rejections fall from 56 to about 25-35; `kind` almost gone (0-5 left); `number` does not improve; `side` may improve somewhat.

Version 7, 28 Dec 2026, end of TAT-86 (the checker is frozen):
- One fix round from the first run over the development narratives (Ganesh's decision): in rule `unsupported`, "cause" or "causes" directly after not, no, nor or without (only the filler words on, the, of, any, a, an, by, for, to, root between) is not a causal claim and is not scanned. Prompted by 7 development narratives that deny causes ("not on the causes of any failures or alarms", "not the causes", "not on causes"; models A and C). Not covered, still rejected: "not what causes it", "does not indicate the cause", "not caused by", "due to" (model B's "raised due to ...", 3 narratives).
- Known false rejection, logged and not fixed (Ganesh): a bare plain-word sensor ("the recent average pressure") is not a sensor mention, so the `statistic` rule saw only the other sensor in that sentence (1 of 135 narratives).
- The checker is pinned by `tests/test_narrative_checker_frozen.py` (SHA-256 of `checker.py`). Any later change needs a decisions row, a plan version and a new labelled sample.
- Prompt `v3` (one version fixing two things: the interval instruction scoped to RUL, and evidence keys presented so field names stop leaking) is made after the freeze, on the development set only, and the 135 development narratives are regenerated with it. It uses one of the two remaining prompt versions. The checker is not changed for it.

Version 6, 28 Dec 2026, after the first development-set generation (TAT-85) and Ganesh's TAT-86 decisions:
- Two checker rules added before the checker exists: `side` (count-and-side claims for anomaly narratives) and `kind` (no `interval` in anomaly narratives). Reason: the development narratives contained "8 of 8 sensors are outside" (evidence: 8 inside) and "the interval is not explained" for anomalies, which no earlier rule could see.
- Only the exact caveat strings of the evidence are exempt from the causal lexicon; paraphrases are not.
- "Importance called contribution" is recorded as a known blind spot, measured by Ganesh's labels, and not given a rule.
- The order of events in TAT-87 is explicit: checker frozen, then model choice, then evaluation-set generation.

Version 5, 28 Dec 2026, after Ganesh's template review and before any LLM run (the evidence and the prompt change, so the prompt is `v2`; `v1` was never sent to a model, so the three-version budget counts from `v2`):
- Short-history sentence mirrors the API note: on validation data only, intervals for histories this short covered the true value less often, which has not been verified on held-out engines ("verified", not "confirmed", because the checker's certainty lexicon contains "confirms").
- Evidence gains `base_cycles` (RUL) and `base_score` (anomaly): the explainer's base value, so the template says what contributions are relative to ("Compared with the model's average prediction of ... cycles", "Relative to the model's base score of ..."). Anomaly evidence also gains `other_contribution_score` (RUL already had `other_contribution_cycles`).
- When the absolute unlisted contribution is strictly more than the sum of the absolute listed ones (rounded evidence values), the template adds "The remaining features together raise/lower the prediction (the score) by X". The sign is carried by raise/lower.
- Sensor naming is uniform: `sensor_N` and `setting_N` as written, every SKAB sensor as "the NAME sensor" (so also the thermocouple sensor and the volume_flow_rate_rms sensor). The prompt says the same. `PLAIN_WORD_SENSORS` stays: it is the checker's list of ordinary English words that are also sensor names.
- Checker `form` limit raised from 120 words and 6 sentences to 160 and 8, because the template with every optional sentence reaches 126 words in the longest cases I built by hand (3 deviations, long sensor names, short history), over the old 120; 160 leaves room. The prompt still asks the model for two to four sentences. The checker is not written yet, so no rule that was in use changed.

Version 4, 28 Dec 2026, while writing TAT-85 (files and behaviour only; no rule changed):
- Extra files in `src/telltale/narrative/`: `candidates.py` (the three tags and the frozen generation options in one place), `generate.py` (`narrate_points`), `inputs.py` (`ValidationSource`: builds evidence for validation points through the same services the API uses), `cache_check.py` (the cache-entry check that `tests/test_llm_cache_contents.py` and TAT-87 both run). `points.py` gained `spread` (which points `narrate_dev.py` prints). `config.py` gained the two cache folders and the cache file name.
- `scripts/narrate_dev.py` options: `--show N` (points printed in full, spread over the set, default 6; all development narratives are generated and cached either way), `--no-llm` (evidence and template only, no Ollama).
- The prediction in the learning loop is therefore about the printed points (default 6, so 18 narratives), counted by eye: there is no checker yet.
- Prompt version `v1`. The user-message prefix `Evidence (JSON):` is fixed across prompt versions, so the cache test can recognise every entry.

Version 3, 28 Dec 2026: rubric changed after Ganesh's review: a third label `unsure` (required note) replaces "when unsure, label inconsistent", excluded from the H4.2 metrics and the exit sample count, reported separately, flagged if more than 5 of 40; rule 1 states that a correctly computed number is still `inconsistent`; rule 6 kept. Ganesh sees the final rubric once more before the sample is drawn (TAT-87).

Version 2, 28 Dec 2026, after Ganesh's approval:
- Answers recorded at the top; the open-questions section closed.
- Cache: committed (decided), with a contents test that entries hold only evidence values, prompts and responses.
- TAT-87: H4.2 catch rate needs at least 10 labelled-inconsistent narratives, else "inconclusive".
- TAT-87: blind labelling files (sample without verdicts, separate key), seeded random order, tests for both; the draft rubric is made final by Ganesh before the sample is drawn.
- Temperature 0 only (the 0.7 run is dropped); no new dependency.
