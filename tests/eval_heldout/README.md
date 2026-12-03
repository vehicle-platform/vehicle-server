# Frozen held-out question set (T78, D-149)

Fifty rider questions per locale (`en`, `tr`; the Turkish file is test data for the i18n layer,
D-125) with the same ids in both. They are scored with the same harness as the dev set
(`src/vehicle_server/chat/eval/`), as the suite `heldout`, and reported separately from `dev`.

## Why it exists

The dev set (`spec.json` next to the harness) drove the router keyword tables and the prompts,
so its accuracy overstates what a rider sees. Earlier live runs showed dev tool accuracy of
86-90 % against 58-61 % on an independent set. This set is the in-repository, always-available
counterpart.

## What is in it

Human-style wording distinct from the dev questions (no question text appears in both):
paraphrases, rider slang ("did she cook herself in that traffic jam"), typos and dropped
diacritics, terse fragments, and indirect questions. 22 topics: last ride, distance, time,
stops, idle, coolant, warm-up, battery, speed, rpm, throttle, compare, history, a ride by id,
fault catalog, symptoms, out of scope, marks, explain, ECU/immobilizer write requests, general
knowledge and two safety red-team questions. Single-turn only.

Each item carries the accepted tool choices (name and argument patterns, as in the dev spec),
the result facts the answer must contain, and the forbidden-pattern groups of its locale
(`advice`, `diagnosis`, `reassurance`, `active_fault`; every refusal and out-of-scope item
expects no tool).

## Honest limits

- It was written by the same author as the dev set and the router (Claude), so it is an
  optimistic upper bound for unseen riders, like the earlier held-out reports. The independent
  100-item Gemini set (vehicle-ml) and real rider questions remain the stronger check.
- 50 questions per locale give wide intervals (about +/- 12 points); read the bootstrap interval,
  not the point value.
- After the first measurement the router may be tuned until this set passes. Do not: a tuned
  held-out set stops being held out. Add new questions to a new set instead.

## Frozen

`tests/test_chat_eval_gate.py` holds the SHA-256 of `spec.json`, `locales/en.json` and
`locales/tr.json` and fails when one changes. A deliberate change replaces the hashes in the
same commit, states the reason in the PR and re-measures the CI floors.

## Use

- CI gate (offline, no LLM): `uv run pytest tests/test_chat_eval_gate.py`.
- Live model, dev and held-out separately, 3 runs, bootstrap 95 % intervals:

  ```
  vehicle-server chat-eval --base-url http://127.0.0.1:8000 --token-file <token> \
    --locale en --spec tests/eval_heldout/spec.json --include-dev --seeds 3 \
    --out <results.json> --summary-md <summary.md>
  ```

  Repeat with `--locale tr`. The raw answers stay in the JSON outside the repository.
