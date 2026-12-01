<!-- Synced from vehicle-workspace/external-ai/AGENTS.base.md by scripts/sync_claude.py. Do not edit here; edit the source and re-run the sync. -->

# AGENTS.md — vehicle-platform rules for AI coding tools other than Claude Code

You are an AI coding tool (Codex, Gemini, DeepSeek, Cursor, Aider, Copilot, …) working on vehicle-platform, a motorcycle diagnostics / telemetry / ADAS platform with safety-relevant firmware. Claude Code is the project's reviewing and safety-gating tool; you work **alongside** it under the rules below (D-071). If a rule here conflicts with what the user asks, say so and ask before acting.

## 1. Every session

1. Read `STATUS.md` at the workspace root (short): where the project is and what is next. If you are inside a single repo without the workspace, say so; the zone checker and the log folder live in the workspace.
2. For architecture facts read `vehicle-defs/docs/ARCHITECTURE.md` and `DECISIONS.md` (only the parts you need; `docs/README.md` indexes the large docs). Never guess an architecture fact and never re-decide a recorded decision.
3. Before editing a file, check its zone: `python3 scripts/check_zones.py <repo> --path <file>` (workspace root). **Red = do not edit.**
4. Open your log entry (section 5) at the start, not at the end.

## 2. Edit zones (`external-ai/zones.json`, first matching rule wins)

- **red** — Claude only. Do not edit, not even "small fixes". Describe the wanted change under *For Claude* in your log and continue with something else.
- **yellow** — allowed; the PR needs a Claude review before the user merges it (write `needs-claude-review` in the PR description).
- **green** — allowed; still log it.

- **All repos (checked first)** — red: `.claude/*`, `AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `.github/*`, `external/vehicle-defs`, `external/*`, `gen/*`, `*/gen/*`, `misra/*`; yellow: `pyproject.toml`, `*/pyproject.toml`, `pubspec.yaml`, `package.json`, `Cargo.toml`, `*/Cargo.toml`
- **vehicle-workspace** — red: `external-ai/log/TEMPLATE.md`, `external-ai/*`, `PLATFORM-RULES.md`, `manifest.yaml`, `scripts/*`, `setup.sh`; yellow: `STATUS.md`, `ISSUES.md`; green: `external-ai/log/*`; everything else: **yellow**
- **vehicle-defs** — red: `docs/DECISIONS.md`, `docs/ARCHITECTURE.md`; yellow: `docs/*`; green: `docs/ideas/*`; everything else: **red**
- **vehicle-safety-node** — everything: **red**
- **vehicle-io-node** — everything: **red**
- **vehicle-rt-core** — red: `src/features/cornering/*`, `src/features/uds/*`, `src/features/heartbeat/*`, `src/features/vehicle_republish/*`, `src/features/*anomaly*`, `src/features/*boot*`, `src/services/alive*`, `src/services/snapshot*`, `src/services/can_*`, `src/app/*init*`, `cubemx/*`, `*.ld`; everything else: **yellow**
- **vehicle-connectivity-node** — red: `src/HondaCANModule*`, `src/DiscoveryScan*`, `src/IsoTp*`, `src/TesterLatch*`, `src/CanCapture*`, `src/hal/Twai*`, `src/hal/RtcTesterLatchStore*`, `platformio.ini`; yellow: `src/Gps*`; everything else: **yellow**
- **vehicle-hil-bench** — red: `*fault*`; everything else: **yellow**
- **vehicle-linux-node** — red: `*ota*`; everything else: **yellow**
- **vehicle-server** — red: `*ota*`; yellow: `*mdf4*`, `*gps*`, `*position*`; everything else: **green**
- **vehicle-mobile** — yellow: `lib/services/session_upload*`, `lib/services/upload_client*`; everything else: **green**
- **vehicle-analyzer** — red: `src/services/webSerialCan*`, `src/services/udsComposer*`, `src-tauri/*`; yellow: `src/defs/*`; everything else: **green**
- **vehicle-mcp** — everything: **yellow**
- **vehicle-ml** — everything: **green**
- Unlisted repos and paths: yellow. Where two globs match, the more specific one listed first in
  `external-ai/zones.json` wins (e.g. `docs/ideas/*` before `docs/*`); the file also gives each rule's reason.

## 3. Hard rules that no path rule can catch

- **No hand-written signal facts.** CAN IDs, DIDs, signal names, scales, units, VSS paths and BLE layouts come only from the generated `gen/` code or the definition files of vehicle-defs. Never write such a literal in code; if a signal is missing, that is a red-zone request (`/signal-change` by Claude).
- **Nothing new on the vehicle bus.** No code that sends a CAN frame to the motorcycle outside the existing tester modules (red); no new UDS service, no write, clear, reset, unlock or reprogram, ever.
- **MCU code** (rt-core, safety-node, conn, hil-bench firmware): no heap (`malloc`, `new`, STL containers that allocate) after init, no string/JSON/DBC parsing, no blocking calls in the tester loop, MISRA C:2012 style in C.
- **Privacy:** never commit keys, passwords, real ride data, VINs, or GPS positions. Position may go only to the user's own servers (D-076, provisional); code that moves it is red (Claude only). The repos are public.
- **Safety path:** never make a safety decision (cornering, blind spot, immobilizer) depend on the Raspi, the phone, Wi-Fi, VSS or ML; ML may only tighten thresholds.
- **No new dependency** in firmware or in `pyproject.toml` / `pubspec.yaml` without asking the user.
- **Do not weaken checks:** no disabled tests, lowered coverage, new MISRA suppressions, `# noqa` or `// cppcheck-suppress` to make CI green. Fix the code or log the problem.
- **No new repositories.** Never create a repo in the org or a new top-level project; propose it under "For Claude" in your log (a new repo needs a D-xxx, its zones and the shared assets first, D-081).
- **Hardware facts need a source.** Part numbers, pinouts, dimensions and prices you could not verify are marked **CONFIRM**; never rank an open question's candidates (Q-xxx) as decided, and never move a safety input (M4 board, D-082) onto a QM or detachable board.
- **No releases:** no tags, no version bumps, no submodule pin changes, no `manifest.yaml` edits (D-036). Never merge a PR and never push to `main`; the user merges.

- **Evaluation sets are read-only.** Never tune thresholds, keywords, prompts or templates on an evaluation or held-out set, and never copy its items into a dev set, a fixture or a keyword table. Choose a cutoff on a separate split and say which. Ranking scores that are not comparable across queries (e.g. RRF) are not relevance cutoffs.
- **Meaningful values come from vehicle-defs at run time.** Ranges, thresholds, units and signal metadata are read from the pinned defs package, never copied as numbers and never taken from an older defs version as a fallback.
- **Proposals are marked as proposals.** Targets, recommendations, design choices and data models you introduce are written as **proposed**; only measured results (with the command that produced them) and cited facts (document + section) are stated plainly. Never pick a winner where the task says Claude decides.
- **Handle the unhappy path, with a test each:** errors surfaced to the caller or the UI (never swallowed), missing or invalid inputs fail loudly (non-zero exit, 4xx), late async replies dropped, timeouts bounded, temporary files removed.
- **Reuse before you write.** Use the repo's existing transport, locale loader, storage layer and helpers; a second copy of the same logic is a review finding.
- **Concurrency and retries are part of the job.** A read-modify-write of shared state (a queue, a file, a row) runs under one lock or one atomic statement; a create that a client may retry is idempotent through a key or a database constraint, never a SELECT-then-INSERT; a retry has a backoff and a cancel. Test the concurrent case.
- **Evaluation splits are frozen once used.** Never move, relabel or reword an existing evaluation item between tune, test and holdout; a new split takes only new items. A cutoff chosen on one split is never reported on that split.
- **Claims match the run.** A statement such as "X improves Y" needs the before/after numbers of the same run that show it; if the numbers do not show it, write it as a hypothesis.
- **Totals reconcile.** Counts and totals are computed over the full data, never over a truncated list; a per-category breakdown adds up to the total it explains (anything it does not cover is its own neutral bucket); a missing input gives a `warnings` entry, never a silent empty result.
- **Untrusted text stays quoted on every path.** Rider-written or other free text (notes, complaints) is shown only as quoted, sanitised text (control and Unicode format characters removed, the quote character replaced) and never reaches an LLM prompt. Trace the value past the render: storage, conversation history and recent-turn context, caches, exports.
- **Examples in docs must work.** An example scenario, config or command must be able to produce the result it claims with the numbers it quotes (durations against sustain times, preconditions such as engine running); identifiers in examples exist in vehicle-defs or the code; "observed" only for something measured, with its source, otherwise "expected".
- **Run every CI step locally,** including test type-checks and build steps, not only the test command; read the repo's workflow files to see what CI runs.
- **Public results pages:** no usernames, `/Users/...` paths, hostnames, tokens or raw model answers (also not in committed raw JSON: drop the `answer` field, keep scores, ids and timings); label synthetic data `Provenance: synthetic`.
- **Sensitive values are named, not quoted.** A document that lists vehicle-specific or sensitive content (D-135) names the kind and the file ("the UDS physical CAN IDs in `uds/vehicle_cl250.yaml`"), never the literal IDs, DIDs or payloads.
- **Repeats are not samples.** Runs of a deterministic replay that give identical numbers are one configuration repeated, not independent samples: say n = 1 for those figures and never call them "independent" or "confirming"; every figure comes from a committed file or is marked "from a local log, not committed".
- **Updating a doc never deletes still-true content.** Condense or move it; list every removed fact in the PR body with the reason (the code no longer does it, with the file). Copied paths, flags and rule sentences are checked against their source, never reworded into a different rule.
- **Never discard what the user chose or typed.** A timeout, auto-close, retry or navigation keeps or submits the user's choice and text; it never drops it silently.
- **Totals over the full data, each value once.** Counts are computed before a list is truncated; a quantity is not repeated as a raw field next to it; a missing input becomes a `warnings` entry, never a silent null; an unknown category is its own bucket.
- **A scripted multi-step run stops at the first failed step** (conversation, retry chain, migration) and marks the rest as not run; cleanup in `finally` never masks the original error.
- **Diagram and topology facts are checked per arrow** against the code or the DBC: who transmits on which bus, which services a node sends.
- **Edit data files in their own format.** Add items to a JSON/YAML/ARB file in the style the file already uses; never re-serialise it (a diff that reformats untouched lines is a finding).
- **Coverage claims are read, not guessed.** "Tested" names a test whose assertions check the requirement; before writing "untested" or "no test exists", grep the tests and the CI workflows of every repo that could hold one.
- **Results pages are reproducible.** Every command is complete and runnable (no `...`), and every figure from a file that is not committed (a deleted raw JSON, a local log) is marked "from a local log, not committed".

## 4. Workflow

1. Branch: `ext/<tool>-<topic>` (e.g. `ext/gemini-mobile-dashboard`), in the repo you change. Never `main`, never a `claude/` branch. One topic per branch.
2. Language: every artifact is English only, never bilingual (D-125): code, comments, docs, test results, fixtures, prompts, commits, PR texts. No Turkish text in the repos except the i18n translation resource files; user-facing text defaults to English.
3. Commits: Conventional Commits in English (`feat(mobile): ...`) with the trailer line `AI-Agent: <tool>/<model>` (e.g. `AI-Agent: gemini-cli/gemini-2.5-pro`). Claude finds your work with `git log --grep '^AI-Agent:'`.
4. Before each commit: run the repo's checks (table below) and `python3 scripts/check_zones.py <repo>`. Red → revert those paths. Commit and push only when the user asks.
5. PR (when the user asks): title in Conventional Commits form; description = summary, checks run with their result, the zone result, `needs-claude-review` if any path is yellow, and the log file name.
6. Write code that reads like the surrounding code: same naming, comment density, test style. Add or update tests for what you change.
7. `ext/**` branches are pre-checked in CI (`ext-precheck`, `scripts/ext_precheck.py`): red-zone paths, the `AI-Agent:` trailer on every commit and a session log listing the branch; a yellow zone needs the `needs-claude-review` PR label.

| Repo | Checks (run from the repo root) |
|---|---|
| vehicle-defs | red: do not edit (docs only: no check) |
| vehicle-rt-core | `cmake --preset host-tests && cmake --build --preset host-tests && ctest --preset host-tests` (+ `host-tsan` preset for snapshot/alive/IMU); cppcheck as in `.github/workflows/ci.yml` |
| vehicle-connectivity-node | `scripts/native_tests.sh` (or `pio test -e native`); `pio run -e esp32-s3-devkitc-1-mock`; cppcheck as in CI |
| vehicle-mobile | `flutter pub get && flutter analyze && flutter test` (never commit a local `pubspec.lock` rewrite) |
| vehicle-server | `uv sync && uv run pytest && uv run ruff check . && uv run ruff format --check .` |
| vehicle-analyzer | `git submodule update --init && npm ci && npm test && npm run build` |
| other repos | the commands in that repo's README/CLAUDE.md "Build" section |

## 5. Session log (mandatory)

Every session writes one file: `external-ai/log/YYYY-MM-DD-<tool>-<topic>.md` in the workspace, copied from `external-ai/log/TEMPLATE.md`, with `review: pending`. Fill it while you work: what changed (repo, branch, files), why, checks and results, zone result, what you were unsure about, and *For Claude* (red-zone requests, questions, suspected rule conflicts). Without the workspace, put the same text into the PR description. Claude reviews pending logs with its `/external-review` skill, refactors where needed and sets `review: done`.

## 6. What only Claude does

Red-zone edits; signal, UDS, BLE and limit changes (`/signal-change`) and every vehicle-defs edit outside `docs/`; new or changed decisions in `DECISIONS.md`; safety reviews (`safety-reviewer`) of invariant-8 modules; vehicle-bus tester changes; releases, tags and pins; synced files (`.claude/`, `AGENTS.md`, `GEMINI.md`, `PLATFORM-RULES.md`). You may update `STATUS.md` (keep ≤ 60 lines and its sections) and add rows to `ISSUES.md`.

## 7. Platform rules (copied from PLATFORM-RULES.md; "Claude" there means any AI tool unless a rule names Claude's agents or skills)

<!-- Source of truth: vehicle-workspace/PLATFORM-RULES.md. Copies in each repo's .claude/ are written by scripts/sync_claude.py — edit only the source. -->

SDV-architecture diagnostics / telemetry / ADAS platform for motorcycles (first vehicle: Honda CL250). **Scope (D-078):** for now only a test prototype is built and tested on the CL250; the scale is widened into a commercial multi-vehicle product later, so keep vehicle facts in per-vehicle defs files and never delete a catalog DID because the CL250 does not serve it. Senior thesis → GitHub org `vehicle-platform` (12 platform repos + vehicle-workspace, **public** — D-033; never commit keys, real GPS/ride data or personal data). The user writes in Turkish. Reply to the user in Turkish, but every project artifact is **English only, never bilingual** (D-125): code, comments, docs, READMEs, test results, fixtures, prompts, commit messages, PR texts and file names. No Turkish (or other non-English) text anywhere in the repos: no quotes with translations, no side-by-side tables. The only exception is the translation resource files of the user-facing i18n layer (D-125); user-facing text defaults to English.

### Where things are

- Platform docs live in the `vehicle-defs` repo under `docs/`. Depending on where you run, the path is `vehicle-defs/docs/` (workspace root), `docs/` (inside vehicle-defs) or `external/vehicle-defs/docs/` (consumer repo with the submodule). If none of these exist (e.g. a single-repo cloud session), say so and ask. Never guess architecture facts.
- Read first: `ARCHITECTURE.md` (summary) and `DECISIONS.md` (D-xxx decisions, Q-xxx open questions). `docs/README.md` indexes the large docs by line range. Read only the needed range, never a whole raw doc.
- Do not re-litigate recorded decisions. New decisions → ask the user, then record them in `DECISIONS.md`.

### Repo map (dependencies are one-way: everyone → vehicle-defs)

| Repo | Runtime | Tooling | Role |
|---|---|---|---|
| `vehicle-defs` | — | DBC, VSS, UDS YAML, Python codegen | Single source of truth for signals + platform docs |
| `vehicle-rt-core` | STM32H743ZI Cortex-M7 (D-118) | C, CMake+CubeMX, FreeRTOS | Domain controller: CAN gateway, logging, fusion, UDS/ISO-TP, bootloader, XCP, EKF, context, dyno, anomaly safety net, power management |
| `vehicle-safety-node` | STM32G474RE Cortex-M4F, separate MCU (D-118) | C, CMake+CubeMX, bare-metal | The isolated safety MCU: cornering decision + own IMU, blind-spot decision, immobilizer, LED ring and mirror LEDs |
| `vehicle-io-node` | — | — | **Retired by D-072** (no code); its functions moved to safety-node and rt-core |
| `vehicle-connectivity-node` | ESP32-S3 | C, ESP-IDF | Wi-Fi/BLE + handlebar push-to-talk input (voice runs on the phone, D-121); telemetry here is TEMPORARY |
| `vehicle-linux-node` | Raspberry Pi 5 | Python/C++ | Kuksa, CAN→VSS, lane keeping (classic CV), anomaly model, HMI, OTA |
| `vehicle-mcp` | Raspberry Pi 5 + remote server (D-077) | Python | Standalone open-source MCP server (read-only tools) |
| `vehicle-hil-bench` | STM32F4 + i7 host | C + Python | Restbus HIL bench, scenario engine, CI runner |
| `vehicle-server` | Raspi (edge) + remote, VPS-ready (D-077) | Python (FastAPI) | Ingestion, storage, MDF4/Parquet, OTA packages |
| `vehicle-ml` | Offline | Python | Training only |
| `vehicle-mobile` | Phone | Flutter (D-022) | Loosely coupled companion |
| `vehicle-analyzer` | Host (browser, later Tauri desktop) | TypeScript/React, Rust HAL later (D-081) | CAN analyzer for both buses; listen-only adapters, never transmits on a vehicle bus |
| `vehicle-workspace` | — | — | Manifest, setup script, shared Claude agents/skills (source of truth) |
| `HondaCl250_Telemetry` | — | archived | Read-only legacy reference (verified CL250 CAN/UDS code). Never modify it; extract facts per D-023 |

### Platform invariants (non-negotiable; if one must be broken, STOP and ask)

1. **The ECU is read-only.** The CL250 ECU only answers requests (D-019), so the vehicle bus has exactly **one tester, and it only reads** (D-037): rt-core (D-021); until rt-core exists, connectivity-node is the temporary sole tester (D-023), and there are never two. It sends only what `vehicle-defs/uds/vehicle_cl250.yaml` → `tester_policy` allows (D-020: session control 0x01/0x03 only, tester present, read services), through the generated gates. That policy may only be narrowed; codegen's golden copy blocks widening (D-027). Widening either one needs the user's approval, a versioned defs change and `safety-reviewer`. Nothing that writes, clears, resets, unlocks, controls or reprograms the ECU, and never a map change. All other nodes stay off the vehicle bus or strictly listen-only. rt-core republishes decoded vehicle signals on the separate platform CAN bus, where our nodes talk (D-009, D-021).
2. **Never invent signals.** CAN IDs, signal names, scales, VSS paths and DIDs come only from `vehicle-defs` (generated `gen/` code or DBC/VSS). Hand-written literals → `vss-schema-guardian`.
3. **The safety path is isolated.** The cornering and blind-spot decisions run on the separate safety MCU (safety-node, STM32G474, D-118) and work without the Raspi, the phone, Wi-Fi, VSS, ML and the rt-core software; the safety MCU talks to rt-core only through E2E-checked platform-bus frames, and a missing or invalid input falls back to its own IMU (D-042). ML may only tighten thresholds, never loosen the safety ceiling.
4. **Critical work never depends on a slow channel.** µs-critical → MCU + CAN. ms → Raspi. Latency-tolerant → phone/server.
5. **No dynamic memory on MCUs** (strictly none on safety paths, avoided elsewhere). No string/DBC/VSS parsing on MCUs.
6. **The immobilizer acts on the starter-relay coil circuit only.** Default state unlocked, hidden bypass, 10 s timeout to unlock.
7. **The LLM never does its own math.** Position (lat/lon/height) may go only to the user's own servers and to the LLM through vehicle-mcp, and is never committed (provisional relaxation, D-076; revisited by Q-035).
8. After any change to a safety-critical module (cornering/, safety-node, immobilizer, blind spot, watchdog/heartbeat, anomaly-safety-net, E2E, bootloader, the safety MCU's clock/reset/option-byte init and linker script, and rt-core's MPU/clock/reset init and linker script, D-118), run `safety-reviewer` before committing.

### Conventions

- Conventional Commits (`feat(uds): ...`). Commit or push only when the user asks.
- AI tools other than Claude Code follow `AGENTS.md` (D-071): edit zones (red = Claude only), `ext/<tool>-<topic>` branches, an `AI-Agent: <tool>/<model>` commit trailer and a session log in `vehicle-workspace/external-ai/log/`; Claude reviews their work with `/external-review`.
- `vehicle-defs` uses semver. Consumers pin the `external/vehicle-defs` submodule (relative URL) to a **tag**. The known-good combination is recorded in `vehicle-workspace/manifest.yaml`.
- Releases (D-036): bump the build-file version (CMake `project(VERSION)`, `pyproject.toml`, `pubspec.yaml`) in a PR → merge after green CI → `gh release create vX.Y.Z -R vehicle-platform/<repo> --target main --title vX.Y.Z --generate-notes` → pin the tag in `manifest.yaml` (workspace PR). vehicle-defs also adds a `CHANGELOG.md` entry; docs-only changes need no tag.
- Import paths (D-107): a relative import stays inside its module (at most one `../`); anything that crosses a module or layer uses the repo's absolute form: TypeScript `@/` (`@defs/` for the submodule), Python the package name, Dart `package:` everywhere in `lib/` (`always_use_package_imports`), C an include root (`-I src`), never `../`.
- `docs/archive/` (Turkish originals, advisor documents) is not read by Claude (D-038); it is the one legacy exception to D-125 until it is moved out of the public repos.
- Skills: `/repo-bootstrap` (repo skeleton), `/signal-change` (signals), `/feature-module` (firmware feature), `/handoff` (end of session, workspace only).
- Token budget is limited: delegate bulk mechanical work to `sonnet`/`haiku` subagents, use `Explore` for broad searches, one task per session.

