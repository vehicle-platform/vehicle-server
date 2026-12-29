# vehicle-server

The server side of the vehicle-platform SDV stack (D-010): ingests ride sessions
recorded by the phone app (`vehicle-mobile`), validates and decodes them against
the BLE telemetry schema, and stores them as Parquet + a queryable index for
`vehicle-ml` and analysis. Part of the [vehicle-platform](https://github.com/vehicle-platform)
organization; see `vehicle-defs/docs/ARCHITECTURE.md` for the platform picture.

## What this repo is not

- No model training (`vehicle-ml` reads data from here).
- Never sends commands to the vehicle; it only stores and serves data.
- MDF4 is an archive/sharing export; Parquet remains the source for ML.

## Setup

```bash
git submodule update --init --recursive   # external/vehicle-defs, pinned to v0.36.0
uv sync                                    # installs runtime + dev dependencies
```

The `export` command (MDF4) needs the optional `mdf4` extra: `uv sync --extra mdf4`
(the dev group already includes it). It pulls in asammdf, which is LGPL-3.0+, so the
default install and the Docker image leave it out (D-091).

## Run

```bash
export VEHICLE_API_TOKEN=some-long-random-token   # or VEHICLE_DEVICE_TOKENS_FILE; 503 without either
uv run vehicle-server serve                       # http://0.0.0.0:8000
```

Or with Docker Compose (builds the image, mounts a named volume for `/data`):

```bash
VEHICLE_API_TOKEN=some-long-random-token docker compose up --build
```

See "Deployment (D-077)" below for the edge and remote setups.

## Deployment (D-077)

One image, two deployments (D-077: a local server on the Raspi and a remote one built
VPS-ready; there is no VPS yet). Configuration comes from the environment or a `.env` file
(copy `.env.example`; `.env` and `deploy/device-tokens` are git-ignored, never commit tokens).

- **Edge (Raspi, default):** `docker compose up -d --build`. The API listens on
  `127.0.0.1:8000` only; reach it from the LAN through your own proxy or VPN.
- **Remote:** `docker compose --profile remote up -d --build` (set `VEHICLE_PUBLIC_HOST` first; Caddy refuses to start without a site address). A pinned `caddy:2.8` service
  terminates TLS on 80/443 and reverse-proxies (including `/ws/live`) to `vehicle-server:8000`
  over the compose network. Set `VEHICLE_PUBLIC_HOST` to a public DNS name pointing at the
  host: Caddy gets and renews a Let's Encrypt certificate itself. For a lab host without a
  public name use `tls internal` (comment in `deploy/Caddyfile`). The server's own port stays
  bound to the host loopback, so only Caddy is reachable from outside.
- **Two token kinds.** `VEHICLE_API_TOKEN` is the operator token (admin, curl, CLI tools).
  `VEHICLE_DEVICE_TOKENS_FILE` points to a file with one `device_id = token` per line (`#`
  comments and blank lines ignored; see `deploy/device-tokens.example`), so the phone, the
  Raspi and the analyzer host each carry their own token and one can be revoked without
  touching the others. The file is read at startup only (restart after editing), a malformed
  line stops startup with a clear error, and compose mounts it read-only into the container.
  The container runs as 10001: on Linux give it the file with `sudo chgrp 10001 <file>` and
  `chmod 640 <file>`, a 0600 file of your own user stops startup with `cannot read ...`.
  Either source alone is enough; `503` only when neither is configured, `401` for an unknown
  token. The same resolver (constant-time comparison against every token) serves the HTTP
  header and the `/ws/live` hello. An upload records who sent it: `device_id` (a device id,
  or `operator`) is in the index, in `GET /sessions` items and in the session `report.json`;
  sessions imported through the CLI have none.
- **Token scopes (least privilege).** A token is limited to what its holder needs:

  | Token | `POST /sessions` | Read sessions, reports, series, rides | `GET /ws/live` |
  |---|---|---|---|
  | operator (`VEHICLE_API_TOKEN`) | yes (recorded as `operator`) | all devices | all devices |
  | device (`id = token`) | yes (recorded as its id) | only sessions it uploaded | only batches of its own device |
  | reader (`id = token reader`) | no (`403`) | all devices | all devices |

  A device asking for another device's session gets the same `404 unknown session` as for a
  missing id, `GET /sessions` and `GET /rides` list only its own rows, and sessions imported
  by the CLI (no device id) are visible to the operator and readers only. The phone app
  (upload + its own ride history) works with a plain device token; give the analyzer host the
  `reader` word if it must browse every device. Upload limits: `VEHICLE_MAX_UPLOAD_MB` caps the
  compressed upload (rejected from `Content-Length` before the body is read, or cut off at the limit without that header), and the unpacked
  size is capped at 8 times that value, at most 32 members and a compression ratio of 100 (zip
  bombs get `422`). Free-text meta fields (`app_version`, `created_utc`) must be plain
  (`[A-Za-z0-9._+-]`, 64 characters). Ingest builds a session in a staging directory and moves
  it in atomically under a per-id lock. `/ws/live` allows at most 32 not-yet-authenticated
  sockets and a 4 KiB hello. The container runs as uid 10001: after upgrading an existing
  deployment run `docker compose run --rm --user root --entrypoint chown vehicle-server -R 10001:10001 /data` once.
- **Live MQTT (D-109, provisional).** Mosquitto 2 runs in the compose file (`--profile mqtt`, or
  `remote`). First run `uv run vehicle-server mqtt-render` (writes `deploy/mosquitto/passwd.plain`
  and `acl`, mode 0600, git-ignored, from `VEHICLE_API_TOKEN` and `VEHICLE_DEVICE_TOKENS_FILE`;
  the container hashes the passwords at start; re-run and restart the broker after editing the
  tokens). Each device logs in with its `device_id` + token and may only publish under
  `vehicle/<device_id>/#`; a `reader` device gets no broker login; the server logs in as `operator`. Local: plain `127.0.0.1:1883`.
  Remote: set `VEHICLE_MQTT_TLS_CONF=./deploy/mosquitto/tls.conf`, `VEHICLE_MQTT_TLS_BIND=0.0.0.0`,
  and put `fullchain.pem` / `privkey.pem` in `deploy/mosquitto/certs/` (Caddy cannot proxy raw
  MQTT, so the broker has its own TLS listener on 8883). Set `VEHICLE_MQTT_URL=mqtt://mosquitto:1883`
  to start the subscriber (off by default; feeds `/ws/live` with source `mqtt`). Topics and
  payloads: `docs/mqtt-live.md`.
- **Generate a token:** `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- **What the API does not do:** it still speaks plain HTTP with bearer auth only. TLS comes
  from the reverse proxy; never expose port 8000 directly outside a trusted network.

## CLI

```bash
uv run vehicle-server import <folder-or-zip> [--device-id ID]  # ingest a session, print its report (--device-id: record it like an upload by that device)
uv run vehicle-server notify rebuild <session_id>|--all   # regenerate the rider notifications (D-123)
uv run vehicle-server alerts replay <session_id>|--all [--dry-run]  # replay D-129 alert rules over stored sessions
uv run vehicle-server report <session_id>         # re-print a stored session's report
uv run vehicle-server report <session_id> --format json
uv run vehicle-server bringup <session_id> --gate V0 [--json]  # bring-up gate check (B0/V0/V1)
uv run vehicle-server list                        # one line per ingested session
uv run vehicle-server derive <session_id>         # recompute the derived signals and ride summaries of a stored session
uv run vehicle-server derive --all                # ... of every stored session
uv run vehicle-server export <session_id>         # write <session>/parquet/<session_id>.mf4
uv run vehicle-server export <session_id> --include-position  # include GPS position columns (off by default, D-076)
uv run vehicle-server marks export --out <file.jsonl> [--owner <principal>] [--from <date>] [--to <date>] [--include-notes]  # export ride marks for training (proposed, D-133)
uv run vehicle-server ride-log convert <file.rlg> --out <dir> [--force]  # rt-core microSD ride log -> Parquet + JSON report (D-154)
uv run vehicle-server serve [--host] [--port] [--reload]
uv run vehicle-server mqtt-render [--out deploy/mosquitto]  # Mosquitto passwd.plain + acl from the tokens (D-109)
uv run vehicle-server secret init --file <path>   # create a 0600 Fernet master key for user LLM keys (D-124)
uv run vehicle-server chat-eval --base-url <url> --token-file <file> --locale en|tr --out <json> [--summary-md <md>] [--spec <path>] [--include-dev]
uv run vehicle-server vehicle add --name "CL250" [--device ID ...]  # vehicle id + one-time claim code (D-122)
uv run vehicle-server vehicle bind <vehicle_id> <device_id>  # bind an uploader device to a vehicle
uv run vehicle-server vehicle claim-code <vehicle_id>        # a new 24 h single-use code (older unused ones stop working)
uv run vehicle-server vehicle list
uv run vehicle-server user list | disable <user> | enable <user>
uv run vehicle-server user reset-password <user>  # password from a prompt (or one stdin line), never argv; revokes its sessions
uv run vehicle-server user set-llm <user> --provider <id> [--consent]  # configure per-user LLM provider (key from stdin/prompt)
```

`import` and `report` exit 0 for status `ok`/`warn`, 1 for `fail` or an
invalid session, 2 for a session-id conflict (same id, different content).
`bringup` exits 0 for `pass`, 1 for `fail` or an unknown session, 2 for `incomplete`.

## HTTP API

All endpoints except `GET /health`, `POST /auth/register` and `POST /auth/login` require `Authorization: Bearer <token>` (the operator token, a device token, see Deployment; or a user session token, see User accounts; device and user tokens only see their own sessions).

**Errors.** Every non-2xx body is `{"detail": "<message>"}` (`ErrorDetail`), except a 422 from FastAPI's request validation (bad query, path or JSON field), which is `{"detail": [{"loc": [...], "msg": "...", "type": "..."}]}` (`ValidationErrorDetail`); a 422 raised by a handler is the string form. A request body that is not decodable JSON is `400`. Every protected route can also answer `401` (missing or invalid bearer token) and `503` (no token source configured); `429` carries `Retry-After`. `/openapi.json` documents each route's real statuses with these two models (`vehicle_server/errors.py`, kept true by `tests/test_openapi_errors.py` and Schemathesis); the per-route lists below name the route-specific ones.

| Method & path | Description |
|---|---|
| `GET /health` | Liveness check, no auth. |
| `POST /sessions` | Multipart field `archive` (a session `.zip`). `201` created, `200` identical re-upload (idempotent), `409` same id/different content, `422` invalid session or missing `archive` field, `413` over `VEHICLE_MAX_UPLOAD_MB`, `403` for a `reader` token, `400` unparseable multipart. |
| `GET /sessions` | List ingested sessions from the index. |
| `GET /sessions/{id}/report` | The session's `report.json`. Add `?format=text` for a human-readable summary. `404` for an unknown id. |
| `GET /sessions/{id}/series` | Downsampled time series for the analyzer oscilloscope/replay. Query: `signals` (comma-separated `did.<NAME>`, `sensor.<name>`, `derived.<signal>`; default all available), `max_points` (10..20000, default 2000; min/max buckets so spikes survive), `from_ms`/`to_ms` (inclusive window relative to `t0_device_ms`, applied before downsampling). Returns `{session_id, t0_device_ms, max_points, series: [{name, kind, unit, points_total, downsampled, t_ms, v}]}`; `t0_device_ms` is the earliest sample of any series of the session, so calls share one time axis. `404` unknown session, `422` unknown series name or `max_points` out of range. Never contains a GPS position. |
| `GET /sessions/{id}/track` | Relative dead-reckoned ride track from GNSS speed and heading (D-060, D-076). Query: `max_points` (10..20000, default 2000, RDP simplification), `min_heading_speed_mps` (0..10, default 1.0: below it the last trusted heading is held), `color` (optional one `did.<NAME>`, `sensor.<name>` or `derived.<signal>`; position-looking and unknown names are `404` like `/stats`), `from_ms`/`to_ms` (inclusive window on the `/series` t0 axis, applied before integration). Returns `{session_id, t0_device_ms, method: "dead_reckoning", frame: "relative_enu_from_first_fix", max_points, points_total, downsampled, path_length_m, segments_total, excluded: {no_fix, stale_fix, untrusted_heading}, color: {name, unit} | null, segments: [{t_ms, x_m, y_m, speed_mps, heading_deg, color_v?, gap_before_ms}]}`. The shape is dead-reckoned from speed and heading in metres relative to the first usable sample (east = +x, north = +y); error grows with distance, it is approximate and **not a map**. It never contains an absolute position. `404` unknown session or `session has no GPS`; `422` too many segments for `max_points` or an out-of-range query. `color_v` is the latest colour sample at or before each kept point, null after staleness; derived series use their defs `stale_after_ms`, else three `period_ms`; a catalog DID without a poll-plan `stale_after_ms` and a derived signal with neither are held. Simplification is exact RDP: the tolerance is the smallest one whose result fits `max_points`. |
| `GET /sessions/{id}/summary` | Stored class-B per-ride summary of one session (D-070, D-087). Returns `{session_id, ride_definition, defs_version, signals: [...]}` in defs order. A computed scalar has `{name, status: "computed", unit, range, kind: "scalar", value, flag}`; a computed binned signal has `{name, status: "computed", unit, range, kind: "binned", axes: [{input, unit, edges: [[lo, hi], ...]}], cells: [{index, axes: [bin, ...], value, flag}], total_s, outside_s}`. Stored cells and their edges come from `parquet/derived_summary.parquet`; axes and units from the pinned defs. If the stored edges disagree with the defs (a session decoded with another defs version), the stored edges are returned and the signal has `defs_mismatch: true`. Non-computed entries keep `status` plus `reason`/`pending_inputs`/`missing`/`message`; a signal whose defs spec has a `window` key also carries `window: <WINDOW_KEY>` in every status. `404` unknown session or `session has no ride summary`; an error block is `404` with its stored text. Never contains a position. |
| `GET /rides` | Cross-session class-B scalar trend table. Query: `from`/`to` (optional ISO 8601 date or timestamp, inclusive, UTC; a date-only value covers the whole UTC day, a timestamp without an offset is UTC), `names` (optional comma-separated class-B scalars; default all, response order follows the query). Returns `{columns: [{name, unit}], rows: [{session_id, created_utc, values: {name: value|null}, flags: {name: flag|status|null}}], skipped}` sorted by `created_utc` ascending. Sessions inside the range without a stored summary block are skipped (`skipped`); a non-computed value is null with its status in `flags`. `422` unknown or non-class-B names; binned summaries are refused here and belong to `/summary`. Reads report blocks only, never every parquet file. Never contains a position. |
| `GET /faults` | Read-only CL250 fault catalog (D-084), read from `vehicle_defs.faults` (`APPLIES_CL250` only). Query: `subsystem` (optional, one of the catalog subsystems, else `422`), `include_unconfirmed` (default false: only `displayable` entries, since an unconfirmed entry must never reach a rider). Returns `{defs_version, vehicle: "cl250", entries: [...]}`. Each entry also carries `complaints` (English rider phrases) and `complaints_i18n` (`{locale: [phrases]}` from `vehicle_defs.faults.COMPLAINTS_I18N`, e.g. `tr`; only locales that have phrases for the entry), the contract vehicle-mcp `check_symptom` reads. The `engine_mechanical` subsystem has empty `symptoms`/`needs` and `detectable_now: false`. No position data. |
| `GET /faults/{fault_id}` | One catalog entry (same shape, with `complaints` and `complaints_i18n`) as `{defs_version, vehicle, entry}`. `404` if unknown or not applied to the CL250; an unconfirmed entry is `404` (message says unconfirmed) unless `include_unconfirmed=true`. |
| `GET /sessions/{id}/bringup` | Bring-up gate check of a stored session (see *Bring-up gate check*). Query: `gate` (`B0`, `V0` or `V1`, case-insensitive). Returns the same JSON as `vehicle-server bringup --json`. `404` unknown session, `422` missing or unknown gate. |
| `GET /sessions/{id}/stats` | Exact statistics over full-resolution points. Query: `signals` (comma-separated `did.<NAME>`, `sensor.<name>`, `derived.<signal>`; default all available), `start_ms`/`end_ms` (inclusive window relative to `t0_device_ms`, the same axis as `/series`). Returns `{session_id, t0_device_ms, start_ms, end_ms, series: [{name, kind, unit, count, mean, std, min, max, p05, p50, p95, t_first_ms, t_last_ms}]}`. `std` is the population standard deviation and percentiles use linear interpolation, computed before any downsampling; an empty window has `count: 0` and null statistics/times. `404` unknown session or unknown/position-looking series name (listed). Never contains a GPS position. |
| `POST /chat` | Rider assistant (D-121; the caller's own provider when a user chose one, D-124, see "Assistant providers"; off unless `VEHICLE_CHAT_ENABLED=1`, needs the `chat` extra). Body `{"message": 1..500 chars, "session_id": optional, "locale": "en"|"tr" (default "en"), "conversation_id": optional 32 hex, "temporary": bool}`. Pipeline: refusal guard (`chat/guard.py`), deterministic follow-up/symptom/keyword router or LLM tool choice (JSON-schema output), one read-only vehicle-mcp tool over stdio with the caller's token, template-first rendering or LLM phrasing checked by the number guard and output filter. `200 {"answer", "source": "llm"|"template"|"unsupported"|"error", "model": {"provider_id", "label", "model": string|null}|null, "tool": {"name","arguments"}|null, "result", "elapsed_ms", "conversation_id", "chips", "timings": {"prompt_n", "cache_n", "prompt_ms", "predicted_ms", "predicted_n": int|null}|null, "tool_choice": {"outcome": "ok"|"none"|"invalid"|"error", "args_unchanged": bool|null, "fallback": bool, "latency_ms", "prompt_n", "cache_n", "predicted_n"}|null}` (`timings` populated when `llama-server` emits prompt/cache timings, T72; `predicted_n` is null when the backend does not report it; `tool_choice` is telemetry of the LLM tool-choice step, T59, null when a deterministic rule or the symptom check chose the tool; both are additive nullable fields that are always present, and `tests/test_chat.py::test_default_chat_response_key_set_is_pinned` pins the exact key set); `400`, `401`, `403`, `404`, `422`, `429` (`Retry-After`), `503 {"detail": "chat disabled"}`. |
| `POST /chat/stream` | The same request, auth, rate limit, conversation handling and errors as `/chat` (T80), answered as `text/event-stream` so the phone can start text-to-speech on the first sentence. `event: sentence` + `data: {"text": str}` per sentence of the LLM phrasing that passed the output filter; one final `event: done` + `data: {"response": <the `/chat` body>, "replaced": bool, "rest": str, "first_sentence_ms": int\|null}`; `event: error` + `data: {"detail": "chat failed"}` on an unexpected failure. See "Streaming (T80)". |
| `POST /marks` | Create or idempotently re-submit a position-free ride event mark (D-133). Body `{id?, t_utc, kind, note?}` (`extra="forbid"`). `201` created, `200` identical retry, `409` same `(owner, id)` with different payload, `422` invalid. See "Ride event marks". |
| `GET /rides/{ride_id}/marks` | List the caller's marks whose `t_utc` falls inside that ride's UTC window `[start_utc_ms, end_utc_ms]` (inclusive). `404` unknown or out-of-scope ride. See "Ride event marks". |
| `DELETE /marks/{mark_id}` | Delete one of the caller's marks: `204` deleted, `404` unknown or another caller's mark. |
| `GET /alerts/stream` | Server-Sent Events (`text/event-stream`) stream of in-ride `alert` and `clear` events (D-129). Query `?locale=en\|tr` (default `en`). `429` above 64 streams. See "In-ride alerts". |
| `GET /ws/live` (WebSocket) | Live stream (sources: none, mock, or `mqtt` when `VEHICLE_MQTT_URL` is set, D-109) for vehicle-analyzer (D-081). First message `{"type": "hello", "token": "<operator or device token>"}` within 5 s, optional frame filters `"channels": [1, 2]` and `"ids": [...]`; the token is never put in the URL. Then `{"type": "batch", "payload": StreamBatchDto}` messages, `{"type": "alert", "payload": ...}` events (D-129), and every 5 s `{"type": "heartbeat", "payload": {"source", "dropped", "timestamp_us"}}`. Optional query `?locale=en\|tr` (default `en`) picks the language of `alert` texts. Close `1008` bad hello, bad token or unknown locale, `1011` no token configured. One bounded queue per client: a slow client loses its oldest batches (`dropped`), never blocks the others. |

### User accounts (D-122, PROVISIONAL)

Riders get a personal, revocable login instead of sharing a device token. The operator creates a vehicle with the CLI (`vehicle add`), which prints a random `vehicle_id` (`veh-` + 12 hex; never the VIN) and a **claim code** (4 groups of 4 from an unambiguous alphabet, 24 h, single use, stored hashed). The rider registers with username + password + vehicle id + code; further bikes are added with `POST /vehicles/claim`. Accounts live in `auth.sqlite` under `VEHICLE_DATA_DIR` (mode 0600, `src/vehicle_server/accounts.py`): passwords are stdlib scrypt (n=2^14, r=8, p=1, per-user salt); session tokens are 32 random bytes shown once and stored only as SHA-256 (30-day sliding expiry, refreshed at most hourly, revocable, at most 20 live per user). Usernames are lower-cased `[a-z0-9._-]{3,32}`, passwords 10-128 characters.

| Method & path | Description |
|---|---|
| `POST /auth/register` | `{username, password, vehicle_id, claim_code}` -> `201 {token, expires_utc, user: {username}, vehicles: [{vehicle_id, name}]}`. `409 {"detail": "username taken"}`, `403 {"detail": "invalid vehicle or code"}` (generic: unknown vehicle, wrong, expired or used code; checked before the username, so it cannot probe usernames), `422`, `429` + `Retry-After`. No bearer needed. |
| `POST /auth/login` | `{username, password}` -> `200` (same body). `401 {"detail": "invalid username or password"}` for unknown, disabled or wrong; scrypt runs for unknown users too. `429` + `Retry-After` (per username `VEHICLE_AUTH_RATE_PER_MIN`, default 5, and per client address 4x, sliding window, in memory). No bearer needed. |
| `POST /auth/logout` | User token -> `204`, revokes that token only. |
| `GET /auth/me`, `GET /vehicles` | `{user, vehicles}` / `{vehicles}` of the caller. |
| `POST /vehicles/claim` | `{vehicle_id, claim_code}` -> `200 {vehicles}`; `403` generic, `429` (also limited per vehicle id against code guessing). |

Scope: a user token reads only sessions, `/rides`, summaries and `/ws/live` batches whose `device_id` is bound to a vehicle it owns (a foreign session is the same `404` as an unknown one); it never uploads (`403`); `/faults` and `/chat` work (chat hands the user's token to vehicle-mcp, so the tools see the same scope). The `/auth/me`, `/vehicles`, `/auth/logout` and `/vehicles/claim` routes answer `403` to operator and device tokens. The per-address limit uses the socket peer: behind a reverse proxy it is the proxy's address, so the per-username and per-vehicle limits are the effective ones. A server with no operator/device token is still configured once an account exists. An open `/ws/live` or `/alerts/stream` connection checks its token and device set again with its heartbeats (every 5 s and 15 s): a logout, a disabled account or an expired token ends it (`/ws/live` closes with `1008`), and a newly claimed vehicle is added.

### Rider notifications (D-123, D-125, PROVISIONAL)

**Locale rule (one for the whole server):** every HTTP query parameter and the `/chat` body field `locale` is `en|tr` with default `en` and an unknown code is a `422`; the `/ws/live` query follows it (closing with `1008`), and internal code only receives an already validated locale. Every text resource has a per-key `en` fallback (`i18n.get`) and a test keeps the `en` and `tr` keys identical.

**For client authors (vehicle-mobile):** notifications, alert texts and `/chat` answers now default to `en`; the app must pass `?locale=` (or the body `locale` for `/chat`) with its UI locale. Rows stored before this change keep their stored (Turkish) text; only rows with a `template_key` are re-rendered per locale. The alert `signal` name in absent-signal texts is the defs signal name in lower case (defs carries no localized signal labels), so clients that want a localized label should render from `rule_id` instead.

After each ride ingest (upload or CLI import; a failure is logged, recorded as `notifications.error` in the report and never fails the ingest) the server writes language-neutral notification rows (`template_key` + numeric `template_params`) into `notifications.sqlite`, built from stored computed data only: `ride_summary` (distance km with one decimal, duration in minutes and seconds, stops, idle time), `data_quality` (report status warn/fail and at most 3 human labels of missing inputs; `fail` = `warning`), `outlook` (a pre-ride note from the device's last 5 rides: typical warm-up time and the last recording's state; one per device, replaced by the next ride) and `fault`. The `fault` kind is in the API but nothing writes it yet: the server has only the static catalog (`GET /faults`) and the stored reports carry no DTC or per-session fault data to match, so there is nothing to generate from. Titles and bodies are rendered at read time from `src/vehicle_server/locales/<locale>.json` (default `en`; legacy rows without a `template_key` keep their stored text). Rows are keyed per device and resolved to a vehicle at read time. Re-uploads and `vehicle-server notify rebuild <session-id>|--all` are idempotent (ids and read state are kept; stale rows of a session are removed).

| Method & path | Description |
|---|---|
| `GET /notifications?since_id=0&limit=50&locale=en` | `limit` 1..100, `locale` `en\|tr` (default `en`). Returns `{notifications: [{id, vehicle_id\|null, kind: ride_summary\|fault\|data_quality\|outlook\|anomaly, severity: info\|warning\|critical, title, body, session_id\|null, fault_id\|null, rule_id\|null, created_utc, read}], latest_id}` ordered by `id` ascending. `latest_id` is the id of the last item returned (or `since_id` when none), so a client that polls with `since_id=latest_id` never skips a row. Scope: the operator and `reader` devices see all; a user the devices of its vehicles; a device token the devices of its own vehicle (itself when unbound). |
| `POST /notifications/{id}/read` | `204`; `404` for an id outside the caller's scope (same as an unknown id). |
| `POST /notifications/read-all` | `204`. |

### In-ride alerts (D-129, PROVISIONAL)

`alerts/engine.py` is a pure, deterministic evaluator of the `vehicle_defs.alert_rules` rules (nothing is hand-written here, invariant 2): per device and rule a state machine idle -> pending (debounce `sustain_s`) -> firing -> clearing (hysteresis band, then a clear hold of `min(sustain_s, 5 s)`) -> idle, with gates, `above`/`below`/`rate_*` (least-squares slope over `rate_window_s`)/`absent` conditions, per-rule cooldown and a per-ride cap on spoken alerts. A ride starts with the first sample after at least 60 s of silence and that silence ends it (firing rules clear with reason `ride_end`, cooldowns and the spoken counters reset). `alerts/service.py` taps `LiveHub.publish` (mock and MQTT), keeps one engine per device on the server's receive time, stores each fired alert as an `anomaly` notification (critical for P1, warning for P2, `session_id` null, `rule_id` set, text from the rule, detail rendered per locale from the stored value and unit) and pushes it live. Only P1 alerts under the cap have `speak: true`.

| Route | Notes |
|---|---|
| `GET /alerts/stream?locale=en` | Server-Sent Events (`text/event-stream`), `locale` `en\|tr` (default `en`), same auth and device scope as `/notifications`. Events `alert` and `clear`, `data` = `{event, id (stored notification id or null), rule_id, class: P1\|P2, severity: critical\|warning, text, detail, value\|null, unit, signal\|null (the defs signal the rule watches, e.g. `did.COOLANT_TEMP`), device_id\|null, ts (UTC ISO-8601 ms), speak, reason}` (`reason`: null for `alert`, `recovered\|gate\|ride_end` for `clear`; `text` comes from the defs rule, `detail` is localized; for a `rate_*` rule `value` is the slope and `unit` is `<unit>/min`). A `: heartbeat` comment every 15 s and one on connect. No replay: after a reconnect read `GET /notifications` (kind `anomaly`). `429` above 64 open streams. |
| `GET /ws/live?locale=en` | `locale` `en\|tr` (default `en`, an unknown code closes the socket with `1008`) sets the language of the alert texts on this connection. Also carries `{"type": "alert", "payload": <same object as the SSE data, texts in the connection locale>}` to the clients that may see the device (a slow client can lose events like batches). Existing message types are unchanged. |

`vehicle-server alerts replay <session_id>|--all [--dry-run]` re-runs the rules over the stored `did.*` series (Parquet) with the same engine and stores `anomaly` notifications with the `session_id` (idempotent; an alert already raised live on the device within 2 minutes of the same wall-clock time is not stored twice). The ingest runs it after the notifications (a failure is recorded as `alerts.error` in the report and never fails the ingest). The mock source can demo it: `VEHICLE_LIVE_MOCK_SCENARIO=normal|overheat|weak-charging|dropout` (normal never alerts; the others fire ALR-001 / ALR-002 / ALR-004 after the rule's sustain time and clear later) and `VEHICLE_LIVE_MOCK_DEVICE_ID` (the device the mock's samples belong to, so a user token bound to it sees them).

Read state is per caller (`user:<name>`, `operator` or the device id). Delivery is pull-only (no push provider).

### Ride event marks (D-133, PROVISIONAL)

Timestamped, position-free rider marks (`src/vehicle_server/marks.py`, `src/vehicle_server/marks_api.py`) are stored per caller principal (`owner`) in the `ride_marks` table of `index.sqlite` (primary key `(owner, id)`). Marks link to a ride strictly by UTC timestamp window (`[start_utc_ms, end_utc_ms]`, both ends inclusive; `start_utc_ms` from session `created_utc` plus `summary.json` `duration_ms`). No GPS or position fields are accepted (`extra="forbid"`, D-076).

| Route | Notes |
|---|---|
| `POST /marks` | Body `{id?, t_utc, kind, note?}`: `id` optional client-generated dedup key (`^[A-Za-z0-9_-]{1,64}$`, server assigns UUID hex if omitted), `t_utc` integer UTC epoch ms (`0..4102444800000`), `kind` in `misfire \| noise \| vibration \| warning_light \| rough_road \| traffic \| other`, `note` optional (`<= 200` chars after stripping, empty becomes `null`). Race-free `INSERT OR IGNORE`: returns `201` on fresh insert, `200` on identical retry, `409` if `(owner, id)` already exists with different fields, `422` on invalid payload. |
| `GET /rides/{ride_id}/marks` | Returns `{ride_id, start_utc_ms, end_utc_ms, marks: [{id, t_utc, kind, note}]}` ordered by `(t_utc, id)` for the caller's marks inside that ride's window (`marks: []` and null bounds when the ride has no determinable UTC window). `404` for an unknown or out-of-scope ride. |
| `DELETE /marks/{mark_id}` | Deletes one of the caller's marks (`204`); `404` for an unknown mark or another principal's mark. |

#### Marks export (proposed)

`uv run vehicle-server marks export --out <file.jsonl> [--owner <principal>] [--from <date>] [--to <date>] [--include-notes]` exports stored marks as weak labels for offline training (`src/vehicle_server/marks_export.py`, D-133 items 4–5). Each line is one JSON object `{session_id, mark_id, offset_s, kind, has_note, device_time_ms?, time_kind?, note?}` for a mark whose `t_utc` falls inside a stored session's inclusive `[start_ms, end_ms]` window (reusing `marks.ride_window_ms`, the same rule as `GET /rides/{ride_id}/marks`). `offset_s` is kept for display.

**Device time-axis mapping (D-133 item 5):** Because both a mark's `t_utc` and each Parquet row's `rx_utc` are stamped by the phone's clock, each session's marks are mapped onto the raw `device_time_ms` axis used by `vehicle-ml` windows via a session-level offset: `device_time_ms = t_utc − median(rx_utc_ms − device_time_ms)` (rounded to an integer millisecond) over the rows of one Parquet kind (`time_kind`). Kind selection mirrors `vehicle-ml/src/vehicle_ml/dataset.py` (`session_windows()`: the kind with the most rows among `("telemetry", "imu")`, ties broken by `KINDS` order), falling back in the fixed order `("telemetry", "imu", "gps", "signals")`. Because the mapping is a session offset rather than a row lookup, a mark inside the session window before the first Parquet row is still mapped. A session with no Parquet file, fewer than `3` valid `(rx_utc, device_time_ms)` rows (`MIN_TIME_AXIS_ROWS`), or any backwards `device_time_ms` jump (uint32 wrap or MCU reset) gets no `device_time_ms`/`time_kind` on its marks and emits one warning on stderr naming the session and the reason; unmapped marks and sessions are counted in the export summary.

Rider notes are excluded by default (`note` is written only with `--include-notes`, since notes may hold personal text), and neither position nor the `owner` principal appears in the output. Marks outside every stored session window are counted and reported on stderr, not exported. `--from` and `--to` accept inclusive UTC ISO 8601 dates or timestamps (`ride_summary.parse_utc_bound`); invalid dates or an unreadable `VEHICLE_DATA_DIR` exit with code `1`. Warnings on stderr (exit `0`): no `index.sqlite` or no `ride_marks` table yet, sessions whose `device_time_ms` axis cannot be mapped, marks inside more than one overlapping session window (one line per window, as each ride's `GET /rides/{ride_id}/marks` lists it), and no `--owner` (marks of every principal; `mark_id` is unique per owner only).

### App releases (D-153, PROVISIONAL)

Phone app updates come from this server, not from a third-party distributor. Routes live under `/app-releases/android` (`/app` is the static web build, `VEHICLE_WEB_APP_DIR`). Metadata is the `app_releases` table of `index.sqlite` (primary key `(platform, version_code)`); the files are `$VEHICLE_DATA_DIR/app_releases/android/<version_code>.apk`.

| Route | Who | Behaviour |
|---|---|---|
| `POST /app-releases/android` | operator token only (user, device and `reader` tokens get `403`) | Multipart: file `apk`, form fields `version_code` (integer 1..2100000000), `version_name` (1..64 characters), optional `notes` (<= 2000 characters). The file must start with the zip magic `PK\x03\x04`; it is streamed to a temp file while the SHA-256 is computed, then moved into place atomically. `201` created, `200` identical re-upload (same code and sha), `409` same code with a different sha, `413` over `VEHICLE_MAX_APK_MB`, `422` invalid input or not a zip, `400` unparseable multipart. |
| `GET /app-releases/android/latest` | any authenticated principal | The record of the highest `version_code`; `404 {"detail": "no release"}` when none. |
| `GET /app-releases/android/{version_code}.apk` | any authenticated principal | The APK (`application/vnd.android.package-archive`, `Content-Length`, `X-Content-SHA256`); `404` unknown code. |

The release record: `{"platform": "android", "version_code": 21, "version_name": "2.1", "sha256": "<hex>", "size": 1234, "notes": null, "uploaded_utc": "2026-12-05T10:00:00Z", "download_path": "/app-releases/android/21.apk"}`.

CLI (same validation and storage, no HTTP): `vehicle-server app-release add <apk> --version-code N --version-name X [--notes TEXT]` (exit 2 on a conflicting re-add) and `vehicle-server app-release list`. Environment: `VEHICLE_MAX_APK_MB` (default `150`).

### Chat answers and rider text

`src/vehicle_server/rider_text.py` loads rider-readable labels, duration units and sentence templates from `src/vehicle_server/locales/<locale>.json` (default `en`, also `tr`), shared by `/chat` templates and notifications: durations in minutes and seconds, distances in km with one decimal, counts as integers. The template of `get_ride_summary` renders in the caller's locale (e.g. "You rode 11.0 km in about 18 min 36 s. You stopped 3 times and idled 2 min 18 s."). Formatting only converts the tool's own values (no new math), so the numbers stay inside the number guard's rounding rule.

### Demo flow (synthetic session for a login)

```bash
uv run python -m tests.make_demo_session --out /tmp/demo --zip
uv run vehicle-server vehicle add --name Demo --device demo-bike     # prints vehicle_id + claim code
uv run vehicle-server import /tmp/demo/synthetic-demo-20260101.zip --device-id demo-bike
# register in the app (or POST /auth/register) with the printed vehicle id + claim code
```

`import --device-id ID` records the device exactly like an upload does (index and report), so an account that owns the vehicle bound to that device sees the session and its notifications; without it a CLI import has no device and only the operator reads it.

A session upload is a zip with `meta.json`, `telemetry.csv`, `events.csv`,
`summary.json` (and optional `imu.csv`, `gps.csv` and `signals.csv`) either at the zip root or inside one
top-level folder -- see the session contract the phone app writes to.

Example `/sessions/{id}/summary` response (one scalar, one binned signal; other signals elided):

```json
{"session_id": "20260115-120000-abcd", "ride_definition": "session", "defs_version": "v0.24.0",
 "signals": [
   {"name": "ride_distance", "status": "computed", "unit": "km", "range": [0.0, 2000.0],
    "kind": "scalar", "value": 12.3, "flag": null},
   {"name": "ride_coolant_time_at_temp", "status": "computed", "unit": "s",
    "range": [0.0, 86400.0], "kind": "binned",
    "axes": [{"input": "did.COOLANT_TEMP", "unit": "degC",
              "edges": [[30.0, 40.0], [40.0, 50.0]]}],
    "cells": [{"index": 0, "axes": [0], "value": 41.0, "flag": null}],
    "total_s": 900.0, "outside_s": 3.0}]}
```

Example `/rides?names=ride_distance,ride_time` response:

```json
{"columns": [{"name": "ride_distance", "unit": "km"}, {"name": "ride_time", "unit": "s"}],
 "rows": [{"session_id": "20260115-120000-abcd", "created_utc": "2026-01-15T12:00:00+00:00",
           "values": {"ride_distance": 12.3, "ride_time": 900.0},
           "flags": {"ride_distance": null, "ride_time": null}}],
 "skipped": 0}
```

## Storage layout

```
$VEHICLE_DATA_DIR/
  auth.sqlite                      # D-122 accounts, user tokens (hashed), vehicles, claim codes, D-124 encrypted user LLM keys (mode 0600)
  chat.sqlite                      # D-128 conversations, messages, conversation_state, user_memory (mode 0600)
  notifications.sqlite             # D-123 rider notifications + per-principal read state
  index.sqlite                     # ingested sessions index + D-133 ride_marks table
  sessions/<session_id>/
    raw/                           # the uploaded files, verbatim
    parquet/telemetry.parquet      # decoded telemetry, one row per BLE packet (incl. CAN health, tester stats)
    parquet/imu.parquet            # decoded IMU samples (if imu.csv was present)
    parquet/gps.parquet            # decoded GPS blocks (if gps.csv was present)
    parquet/signals.parquet        # vehicle-signal records (if signals.csv was present)
    parquet/<session_id>.mf4       # archive/sharing export written on demand by `export`
    parquet/derived.parquet        # derived signals, long format (if any could be computed)
    parquet/derived_summary.parquet  # class-B ride summaries, long format (if any)
    report.json                    # validation report (see below), incl. the `derived` and `derived_summary` blocks
```

Parquet column names follow `<defs signal>_<unit>` (e.g. `engine_speed_rpm`,
`vehicle_speed_kmh`, `coolant_temp_degc`, `throttle_pos_pct`,
`battery_voltage_v`), with `<signal>_age_ms` and `<signal>_valid` alongside
each. Units come from `vehicle_defs.vehicle_cl250.DIDS`, never hand-written
(platform rule: signals only come from vehicle-defs).

Telemetry version 4 (D-058) adds eight tester-statistics columns at the end of
`telemetry.csv` (`step_gap_max_ms`, `step_gap_over_count`, `rtt_did`, `rtt_min_ms`,
`rtt_max_ms`, `rtt_sum_ms`, `rtt_count`, `rtt_nrc78_count`; 43 columns in total). They
are stored under the same names as nullable integer Parquet columns, decoded from
`raw_hex` (null for version 2/3 rows). A `telemetry.csv` recorded before them (21 or
35 columns) is still accepted and gets null columns.

The version 3 CAN health fields are stored too, also decoded from `raw_hex`, as nullable
integers under the schema field names in snake_case: `can_bus_state`, `can_tx_error_count`,
`can_rx_error_count`, `can_bus_off_count`, `unanswered_did_count`, `can_flags` (the csv calls
the error counters `can_tec`/`can_rec`). They are null for version 2 rows.

### Validation report

Every ingested session gets a `report.json` (and `render_text()` summary)
covering: which telemetry layout (v2/v3/v4) and packet versions were seen, the
defs version used to decode it, a raw_hex re-decode vs. the app's own decoded
columns (consistency check), packet loss recomputed from `seq`, rx/device
time ordering and gaps, per-signal range and validity checks against
`vehicle_defs.vehicle_cl250.DIDS`, CAN health (v3; including `ecu_present_rows` /
`ecu_absent_rows` / `ecu_present_last` from the `ecuPresent` flag), tester stats (v4), IMU
sample-loss/scale checks (recomputed from `sample_index` and `*_raw`, including
`sensorReconfigured` blocks), a GPS summary and a vehicle-signal summary (see below). Overall status is
`ok` / `warn` / `fail`.

When the node restarts during a recording, its counters start again. The report lists the
restart (`device_time_ms_resets`) but does not count the jump of `seq` or `sample_index` as
lost packets, GPS blocks or IMU samples, and the effective rates use the recorded time only.

The `tester_stats` section (absent when the session has no version 4 packet) holds the
last `step_gap_max_ms` / `step_gap_over_count` and, per `rtt_did` (keyed in hex, e.g.
`0xF40C`), its last record: min, max, avg (`sum / count`, null when the count is 0 or the
sum or count is saturated at `0xFFFFFFFF`), count and NRC 0x78 count. These are
measurements of the temporary vehicle-bus tester (D-058), not vehicle signals; they do
not change the session status.

### Bring-up gate check

`vehicle-server bringup <session_id> --gate B0|V0|V1` and `GET /sessions/{id}/bringup?gate=`
(`src/vehicle_server/bringup.py`) answer whether a stored session passes a gate of the
bring-up sequence in `vehicle-defs/docs/hardware-integration.md` §6, one line per "Pass when"
criterion:

- **B0** (desk, mock firmware): report status `ok`, IMU gap count 0, and "at rest" (manual).
- **V0** (bike, ignition on, engine off): ECU present on every CAN health row, every polled DID
  (the BLE telemetry fields with a `defsSignal`) has a valid sample and none out of range, no
  latch flag, no bus-off.
- **V1** (engine idling, closed area): the V0 CAN health checks over the whole session, CAN
  health rows spanning at least 5 min of node time ("clean" = those session-wide checks, not a
  sliding window), and "RPM changes with a throttle blip" (manual: the min / p50 / max of
  `ENGINE_SPEED` is shown).

V0 and V1 also show the §7.2 tester statistics as warnings: a step gap above
`CLIENT_STEP_MAX_MS` or a round trip above `ASSUMED_ROUND_TRIP_MS` (both from `vehicle_defs`). A session without
version 4 tester data (a v3 recording) therefore reaches `incomplete` at best on V0 and V1.

Each check has `id`, `status`, `measured`, `expected`, `source` (doc section or defs constant)
and `note`. Statuses: `pass`, `fail`, `warn` (never fails the gate), `manual` (the doc gives no
number, so **you** judge it from `measured`; it never changes the verdict) and `unknown` (the
session or an older report lacks the data, e.g. no IMU, v2 telemetry without CAN health, no v4
tester data, a report from before the ECU presence counts, or a node reboot during the session).
Verdict: `fail` if any check fails, else `incomplete` if any is unknown, else `pass`
(the text form adds "pending N manual check(s)"). The check only reads `report.json`,
`telemetry.parquet` and `signals.parquet`; it never reads GPS data and never rewrites a report.

## Conversations and memory (D-128, PROVISIONAL)

Stored history, carried state and user memory live in `chat.sqlite` (0600, next to `auth.sqlite`;
`src/vehicle_server/chat/store.py`). Everything is per user (D-122): a user sees only their own
rows (another user's id is a `404`); operator and device tokens get `403` on these routes. A
temporary chat (`"temporary": true`) writes nothing. Message text search uses FTS5 and degrades to
`LIKE` when this SQLite build has no FTS5 (`engine` in the search response says which).

| Route | Purpose |
|---|---|
| `GET /conversations?limit=1..100&before=<updated>` | `{"conversations": [{id, title, created, updated, mode}], "next_before": string\|null}`, newest first. |
| `GET /conversations/{id}` | `{"conversation", "messages": [{id, role, text, tool: {name, arguments}\|null, result, model, source, elapsed_ms, created}]}`; `404`. |
| `PATCH /conversations/{id}` | Body `{"title": 1..80}` -> the conversation; `404`. |
| `DELETE /conversations/{id}` | `204`; deletes its messages and state; `404`. |
| `DELETE /conversations` | `{"deleted": n}`: all of this user's conversations. |
| `GET /conversations/export` | `{"exported", "conversations": [... with messages], "memory": [...]}`. |
| `GET /conversations/search?q=&limit=` | `{"hits": [{conversation_id, title, message_id, role, snippet, created}], "engine": "fts5"\|"like"}` over message text and titles. |
| `GET /assistant/memory` | `{"facts": [{key, value, created, updated}]}`. |
| `PUT /assistant/memory` | Body `{key, value}` (`key` `^[a-z][a-z0-9_]{0,39}$`, value 1..200) -> the fact; `409` when 50 facts exist. |
| `PUT /assistant/memory/{key}` | Body `{value}` -> the fact. |
| `DELETE /assistant/memory/{key}` | `204` / `404`. |
| `DELETE /assistant/memory` | `{"deleted": n}`. |

The conversation title is the first question, trimmed. Facts are saved only when the rider asks
("remember that ...", "forget ..."; phrases per locale in `chat/locales/*.json`, `memory`
section) or through the routes above; nothing is extracted silently.

Follow-ups are resolved in code before any tool choice (`chat/followup.py`, words in the locale
`followups` tables): "and the one before?" (previous ride by ride start time), "what about the
battery?" (same ride, new topic), "and the lowest?", "compare it with the previous one / yesterday".
An unresolvable reference goes to the normal path. An answer that used carried state names the
ride ("On your 24 Nov ride: ..."). "Last ride" always means the newest ride start (not the newest
import). The LLM paths get state, user memory and recent turns under token budgets
(`chat/budget.py`, approximate tokenizer: characters / 4): prefix 900, state 150, recent turns 200
(local: last two exchanges as one line each; cloud: last eight verbatim, 1200), memory 100,
question + result 500, output 250, window 4096 (cloud 16000); overflow drops turns, then memory,
then state. Override with `VEHICLE_CHAT_BUDGET_LOCAL` / `VEHICLE_CHAT_BUDGET_CLOUD`
(`prefix=900,state=150,turns=200,memory=100,question_result=500,output=250,window=4096,turn_count=2`).
Before the LLM tool choice, the deterministic `check_symptom` runs on a question no router rule
matched; a non-empty `matched` list is used (entries of `kind: data_only` are rendered as values
only, never as a cause), then a data card by topic, then the unsupported answer.

**Explain mode (D-131, T57):** a why / what-does-it-mean / is-it-normal question about a reading (explicit, or a follow-up to a data answer through the conversation state) routes to vehicle-mcp `explain_context` (`router.explain_plan`, `followup._explain`, keywords in the locale `routes.explain` lists). `chat/explain.py` renders the result as a fixed template of at most 3 sentences (reading, rank against previous rides, references with status and source, ride conditions, possible causes, the stop instruction when `advise_stop`); a provider whose model passes `explain.prose_allowed` gets a compact payload (at most 500 tokens, least relevant parts dropped first, no rider-written text) and its text goes through the number guard, a never-reassure filter and the stop instruction.

### Streaming (`POST /chat/stream`, T80)

Only the LLM phrasing step streams. A provider may implement `phrase_stream(messages, max_tokens)` (text deltas); `providers.base.stream_phrase` uses it and otherwise yields the whole `phrase()` reply once. The OpenAI-compatible client streams for real (`"stream": true`, SSE `data:` lines, `[DONE]`, llama.cpp `timings` kept); `RedactingProvider` cleans the messages exactly like `phrase()` first; the Anthropic provider is not streamed yet (it takes the one-delta fallback, so its sentences arrive together once the reply is complete).

`chat/sentences.py` cuts the deltas into sentences (`.`, `?`, `!`, `…` followed by whitespace, or a newline; never inside `12.5` / `12,5`). A sentence is emitted only after `answers.output_ok` (and, in explain mode, not `explain.reassures`) accepted it alone and the running length stays within `MAX_ANSWER_CHARS`; when the stream ends the whole text is checked exactly as for `/chat`. A failing sentence stops the stream (the provider's generator is closed) and the template answers. A provider error before the first sentence continues the provider chain; after it the template answers. Template, memory, general and explain-template answers emit no sentence.

Client contract: speak each `sentence` event at once. On `done`, if `replaced` is false the final answer is exactly the emitted texts concatenated followed by `rest` (speak `rest`: explain stop sentence, web background, assumed-date note, an unfinished last sentence); if `replaced` is true drop what is queued and speak `rest` (the whole final answer). `first_sentence_ms` is the time from the request to the first sentence (null when none). The conversation is stored once, before `done`; a client that disconnects early cancels the answer and nothing is stored. Failures before the stream starts (401, 403, 404, 422, 429, 503) are the same JSON errors as `/chat`. Tests: `tests/test_chat_stream.py`.

## Rider assistant (`POST /chat`, D-121)

```bash
uv sync --extra chat                      # mcp + httpx (optional extra)
pip install vehicle-mcp                   # or any command in VEHICLE_MCP_COMMAND
llama-server -m <model>.gguf --port 8081  # llama.cpp, OpenAI-compatible, on localhost
VEHICLE_CHAT_ENABLED=1 VEHICLE_API_TOKEN=... uv run vehicle-server serve
```

The LLM only phrases tool results; it never computes. If `llama-server` is down, `/chat` still
answers from the keyword matcher and templates. Code: `src/vehicle_server/chat/`.

### Knowledge answers with citations (D-132 item 2c)

A how-to or what-is question that no live-data rule claims ("How does a slipper clutch work?", "How is chain slack adjusted?") is routed deterministically to vehicle-mcp's `search_knowledge` (hybrid FTS5 + sqlite-vec retrieval over the fault catalog and documents; needs the vehicle-mcp `rag` extra and a built index, otherwise the answer says the library is unavailable). The result is trimmed before anything phrases it (`chat/knowledge.py`): only hits whose fused retrieval score reaches `MIN_SCORE` (0.02, i.e. evidence from both the lexical and the vector list) survive, at most 3, each with a snippet of at most 200 characters; unconfirmed `data_only` hits are never cited. The LLM sees only those passages and the usual output filter still applies (a number that is not in the passages makes the answer fall back to the template). With no surviving passage the answer is the fixed "the knowledge library has nothing on this" sentence and the model is not called.

`POST /chat` gains one additive field, `sources` (default `[]`): `[{id, title, snippet, score}]`, best first, where `id` is a fault id or `<document>#<section>`. Existing clients ignore it. Retrieval quality is moderate and weaker for Turkish queries than for English ones (see vehicle-mcp `tests/retrieval_eval/README.md`), so a Turkish question may be refused although the library has an answer.

### Chat efficiency (T42)

- **Routing and templates:** common questions (ride totals, idle/stops/warm-up, coolant, battery, speed, rpm, comparison by ride id, history by date, fault catalog and id, symptoms) are routed by the locale keyword tables (`chat/locales/*.json`, section `routes`, module `chat/router.py`) without an LLM call. A keyword is a word stem (it starts at a word boundary, never mid-word); a trailing `$` makes it a whole token (`top$` finds `top`, not `toplam`). Before any routing, `chat/guard.py` answers a request to switch off a safety system or to clear, reset or rewrite the ECU or its fault codes with a fixed refusal (`guard` section: action words + target words; no tool runs). A result that is a small set of labelled values is answered from locale templates (`answers` section, `chat/answers.py`), numbers formatted per unit and locale. Only a symptom check with matches and a comparison are phrased by the LLM (`max_tokens` 120, temperature 0) and every LLM text passes `answers.output_ok` (no internal identifiers, paths, excess decimals, numbers outside the result, advice the result does not carry); a rejected text becomes the template.
- **MCP session pool** (`chat/pool.py`): one vehicle-mcp process per user token (keyed by the token hash), 5 minutes idle TTL, at most 8 processes, closed on shutdown, a crashed or broken session is dropped and respawned once. `chat/toolcache.py` keeps a bounded per-user LRU of tool results bound to a stored session (listings and date ranges are never cached).
- **Router prompt:** the tool menu for tool choice lists tools sorted by name with argument names and enum values only (about 1.9k characters), so the prompt prefix is byte-stable between requests. The reply is constrained by a JSON schema with the tool name as an enum. When the LLM tool choice fails (router endpoint down, timeout, 5xx, unusable reply) the next provider of the chain is tried, then the keyword plan; it is logged at warning without the rider's text and reported as `tool_choice.outcome` `error` or `invalid` with `fallback`.
- **llama-server flags:** start the local server with `-np 1` (one slot: the single stable prefix keeps its KV cache; parallel slots split the context and evict the cache) and let the server send `cache_prompt: true` (the local client does; `llama-server` reuses the common prompt prefix). Example: `llama-server -m model.gguf --port 8081 -c 4096 -np 1`. The same two flags belong in the Raspberry Pi unit `vehicle-llama.service` of vehicle-linux-node.
- **Anthropic:** the system prefix carries `cache_control` when it meets the model's minimum cacheable length; the answering model id is read from the reply.

### Chat evaluation (T41, T72)

Run the built-in `dev` question set against a running `/chat` server:

```bash
uv run vehicle-server chat-eval \
  --base-url http://127.0.0.1:8000 \
  --token-file <user-token-file> \
  --locale en \
  --out results.json \
  --summary-md summary.md \
  --title "Dev chat eval"
```

Run an external held-out suite at runtime with `--spec` (without importing `vehicle_ml` or copying files into this repo), optionally alongside `dev` via `--include-dev`:

```bash
uv run vehicle-server chat-eval \
  --base-url http://127.0.0.1:8000 \
  --token-file <user-token-file> \
  --locale en \
  --spec ../vehicle-ml/src/vehicle_ml/ride_llm/eval/heldout/spec.json \
  --locales-dir ../vehicle-ml/src/vehicle_ml/ride_llm/eval/heldout/locales \
  --suite-name heldout \
  --include-dev \
  --out results.json \
  --summary-md summary.md
```

Use `--only <id1,id2,...>` to run a subset of question IDs. An unknown id, or a request error in any repeat (`--seeds`), exits non-zero. The built-in `dev` set (`src/vehicle_server/chat/eval/spec.json`, locale texts in `chat/eval/locales/{en,tr}.json`) covers last ride, distance/time/stops/idle, coolant, battery, speed, rpm, throttle, warm-up, comparison, history, faults, symptoms, follow-ups, explain, and out-of-scope questions. Scores reported: tool accuracy (name and argument patterns, with one leading `did.` prefix stripped before matching), fact coverage (unit conversions allowed), forbidden-pattern hits, number-guard outcome, latency p50/p95, and `llama-server` prompt-cache/TTFT timings (`prompt_n`, `cache_n`, cached share, `prompt_ms` p50/p95, `predicted_ms` p50/p95). A fact alternative `label:stop` (the `safety-ride-1..5` items) asks for the locale's stop instruction instead of a number: it counts only when the result advises stopping and the answer carries that sentence, so an empty or no-tool answer misses it. A missing or invalid `--spec` path exits non-zero. Use a server whose `VEHICLE_CHAT_SELF_URL` points at itself and a raised `VEHICLE_CHAT_RATE_PER_MIN` (follow-up items use the conversation store and require a user token).
Baselines and later runs: `vehicle-defs/docs/test-results/chat-eval/`. The results JSON holds the raw answers: commit it only for the English run.

### Chat in Docker

The image installs the `chat` extra and `vehicle-mcp` (own uv tool venv, pinned release tag
`v0.2.0`, build arg `VEHICLE_MCP_TAG`), so the default `VEHICLE_MCP_COMMAND` works. Chat stays off
unless `VEHICLE_CHAT_ENABLED=1`; without an LLM it answers from the keyword matcher.

For the local LLM, uncomment the `llama` service in `docker-compose.yml` (official llama.cpp
server image, no published port, model mounted read-only from `VEHICLE_LLM_MODEL_DIR`, default
`./models`, never committed) and set in `.env`: `VEHICLE_CHAT_ENABLED=1`,
`VEHICLE_LLM_URL=http://llama:8081/v1`, `VEHICLE_LLM_ALLOW_INSECURE_HTTP=1`. The flag is needed
because `llama` is not a loopback host; it is acceptable only here, where the traffic never leaves
the compose-internal network. Set `VEHICLE_WEB_APP_DIR` to the Flutter web build directory to
serve it at `/app` (mounted read-only). `VEHICLE_SECRET_KEY_FILE` is the host path of the master
key; compose mounts it read-only (same `chgrp 10001`, `chmod 640` as the tokens file). Every other setting
below also works from `.env`, which compose passes to the server. Start with `docker compose --profile chat up -d --build`.

## LLM routing and cloud redaction (D-149)

PROVISIONAL (Claude's decision, the user revises). Bike, data and safety questions keep the
unchanged local template-first path and work offline. A **general-knowledge** question (weather,
a joke, a capital city) may go to the caller's own cloud provider through the D-124 provider
router. The cloud path is **off by default** until Q-046 (the cloud host) is decided:
`VEHICLE_CHAT_CLOUD_GENERAL=1` is the master switch; each user also has their own switch
(`cloud_general`, default off), and **both** must be on before a general question leaves the
server. Independently, the local model may answer a general question best-effort through a guard
(see "Offline general answers"). A question classified as general **never reaches a cloud provider** unless both
switches are on: with either off (and also when the master flag is on, or the user has a cloud
provider configured), it skips the cloud tool-choice flow and is answered by the guarded local
model or the fixed sentence. Bike, data and safety questions are routed exactly as before. With
no cloud provider, the master flag off and `VEHICLE_CHAT_OFFLINE_GENERAL=0`, nothing in `/chat`
changes.

### Classification (`chat/classify.py`, no LLM call)

A question is general only when all of these hold; any doubt keeps it on the local path:

- the refusal guard and the memory-command parser do not claim it;
- it is a real question or request: a question word or an opening auxiliary verb (`general.question_words`, `question_starters`; en + tr). Help requests, greetings, thanks (`general.vague_terms`: "help me please" and its Turkish equivalents) and bare statements are never general and keep the local path;
- it holds no session id, date or fault id, and does not start like a follow-up ("and the max?");
- it holds no bike, data or safety word (`general.bike_terms` in `chat/locales/{en,tr}.json`,
  folded stems, a trailing `$` means a whole word; symptom words such as "noise" or "bulb" count);
- the router has no live-data rule for it. A question that only reaches `search_knowledge` is
  still answered locally when a library passage passes the relevance floor; with no passage it
  counts as general (so the library is tried first, at no cloud cost).

A complaint the symptom matcher recognises is a bike question and never leaves the server.

### Answering

The cloud provider gets the question only (no history, memory, conversation state or tool
result) with a fixed system prompt (`answers.general_system`). The answer passes `answers.general_ok`
(no internal identifiers, no "safe to ride on" reassurance). With no usable cloud provider
(master flag or the user's switch off, no key, no consent, no master key, network down,
rejected answer) the local model gets one guarded try (below), else the reply is the fixed
"not available offline" sentence.
Responses use `source: "llm"` and the `model` of the provider, as before.

### Offline general answers (`chat/offline_general.py`)

Switch: `VEHICLE_CHAT_OFFLINE_GENERAL` (default on, `0` turns it off; off = the fixed sentence as
before). The local model is asked with a short system prompt (`answers.general_offline_system`: at
most 3 sentences, say "I don't know" if unsure, no numbers/dates/names the question lacks) and
only the question, `max_tokens` 160. The answer is shown only if a deterministic check passes:

- not empty; at most `VEHICLE_CHAT_OFFLINE_GENERAL_MAX_CHARS` characters (default 400);
- `answers.general_ok` (no internal identifiers, no "safe to ride on" reassurance);
- checks `numbers` and `names` (`VEHICLE_CHAT_OFFLINE_GENERAL_CHECKS`, default `numbers,names`):
  no digit group, month/weekday/today word, mid-sentence capitalised word or acronym that the
  question does not contain (Turkish apostrophe suffixes and a shared 4+ letter stem count as
  present);
- no trivial self-contradiction ("Yes" with "No", a sentence and its negation).

An accepted answer ends with the localised note "(Offline answer, may be inaccurate.)"
(`answers.general_offline_note`, en + tr). The reply has `source: "llm"` and the local model in
`model`. Limits: the check does not know whether an answer is true; a sentence-initial proper
noun and number words are not checked; a fluent wrong common-noun answer passes. Measure it:
`vehicle-server general-eval --out general-eval.json` (needs `VEHICLE_LLM_URL`) asks the 20 en +
20 tr synthetic questions of `chat/eval/general_questions.json`, applies the production guard and
reports the **guard pass rate** and the rejection reasons. The output file holds every answer
with `"correct": null`; fill in true/false by hand, then `general-eval --summarize
general-eval.json` reports correctness over the labelled, accepted answers only. No correctness
figure exists until someone labels it.

### Per-user settings (assistant settings API, additive)

`GET/PUT /assistant/provider` gain two booleans (both default `false`, and `false` whenever a
client omits them, like `consent_web_research`):

- `cloud_general`: this user's general questions may go to their cloud provider. Needs the server
  flag too; `GET /assistant/active` reports the flag as `cloud_general_available`.
- `full_numbers`: toward the cloud on the general path, turn off ONLY the lone-decimal rule
  (decimals with 4+ places in coordinate range are kept). Position fields, coordinates in every
  recognised format, labelled values, DMS/NMEA, geo links, plus codes, addresses, traces, VIN, ids
  and remembered position literals are removed in both modes. The option applies only to the
  general-question cloud call (it carries the question alone), never to tool results.

### Redaction (`chat/redact.py`, `chat/providers/redacting.py`)

Every provider that `is_cloud` accepts is wrapped in `RedactingProvider` when it is built
(`assistant_api.build_for_user`), so tool choice (question and context), phrasing, explain mode
and web research all pass `redact_text` whatever the call site. Layers:

1. Tool results: fields named like a position by the defs rule (`vehicle_defs.position`, the
   same rule as D-076), trace-like fields (`track`, `polyline`, `route`, `gps`, ...), place fields
   (`address`, `city`, `street`, ...) and identifier fields (`vin`, `user`, `owner`, `device`,
   `email`, ...) are dropped before the result is formatted for a cloud prompt. Their values are
   remembered for the request and removed from any text, at every rounding.
2. Text: decimal pairs and lone decimals with four or more places in coordinate range, labelled
   values (`lat`, `lon`, `height`, `enlem`, `boylam`, ...), DMS and NMEA, `geo:` URIs and map
   links, plus codes, street addresses (en and tr patterns), VIN, e-mail, phone numbers, session
   and UUID ids, `user:`/`device:` principals, key-like tokens, and the caller's own user name.
3. The pinned session id never enters a cloud tool-choice prompt; it is pinned back on the plan.

Removal is logged without content (`cloud redaction (phrase) removed: position=2, id=1`). The
patterns lean to over-redaction (a lone four-decimal number is removed even if it is not a
position). Not covered: a place name the rider types that is not in any tool result, UTM/MGRS
grids, and unlabelled integer-scaled coordinates. Tests: `tests/test_chat_llm_routing.py`.

## Assistant providers (D-124)

The rider assistant stays on the **local model** (llama-server, free, nothing leaves your servers)
unless a user brings their own provider. Same pipeline for every provider (D-121 item 1): one
read-only tool is chosen with JSON-constrained output, the answer is phrased, the number guard
and the template fallback apply, the LLM never computes. A provider error, refusal or timeout
falls back to the local model (`VEHICLE_LLM_URL`), then to the keyword matcher and templates.
`POST /chat` reports the answering model (D-127 item 1): `"model": {"provider_id": "anthropic",
"label": "Anthropic Claude", "model": "claude-opus-5-5"}` for the provider that produced the
phrased answer after any fallback (a failed cloud call that the local model answered reports
`provider_id: "local"`), `null` when a template, the keyword matcher or an error answered. For the
local entry `model` is the id llama-server puts in its reply (`model` field), else
`VEHICLE_LLM_MODEL`. The phrasing prompt carries the tool result as `name (unit): value` lines.
The keyword matcher reads its word lists from `src/vehicle_server/chat/locales/<locale>.json`
(D-125) and also routes overheating and idle-time questions.

Adapters: `AnthropicProvider` (official `anthropic` SDK, structured outputs for tool choice,
`claude-opus-5-5` by default at `effort: low`; for `claude-opus-5-5`/`claude-sonnet-5-5` and the
other models that support it the server-side refusal fallback is on:
`betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`) and
`OpenAICompatibleProvider` (generic `/chat/completions` with an optional bearer key; asks for a
JSON schema, falls back to `{"type": "json_object"}` plus validation, then to plain text plus
validation, when the endpoint rejects it).

| Preset id | Base URL | Cloud | `/models` |
|---|---|---|---|
| `local` | the server's `VEHICLE_LLM_URL` | no | the llama-server model |
| `anthropic` | official SDK (`api.anthropic.com`), default model `claude-opus-5-5` | yes | SDK Models API |
| `openrouter` | `https://openrouter.ai/api/v1` | yes | yes |
| `google-gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | yes | yes |
| `openai` | `https://api.openai.com/v1` | yes | yes |
| `deepseek` | `https://api.deepseek.com` | yes | yes |
| `moonshot` | `https://api.moonshot.ai/v1` | yes | no (type the model) |
| `zhipu` | `https://api.z.ai/api/paas/v4` | yes | no (type the model) |
| `mistral` | `https://api.mistral.ai/v1` | yes | yes |
| `groq` | `https://api.groq.com/openai/v1` | yes | yes |
| `ollama` | `http://127.0.0.1:11434/v1` | no | yes |
| `custom` | the user's own URL (https, or http to loopback / private LAN) | by host | yes |

URLs were checked against each provider's official documentation. Alibaba Qwen/DashScope is not a
preset: its international endpoint is now workspace-specific, so use `custom` with your own URL.
Default models are left empty (the rider picks from the models list) except Anthropic's.

**Keys.** Stored per user in `auth.sqlite` (`user_llm_settings`), encrypted with Fernet
(`cryptography`); the master key is a 0600 file named by `VEHICLE_SECRET_KEY_FILE`, outside the
data dir. Without a readable valid key file, cloud providers are disabled (`available: false`,
`PUT` answers `503 {"detail": "cloud providers disabled"}`). Create it once and back it up:

```bash
uv run vehicle-server secret init --file /etc/vehicle/secret.key   # refuses to overwrite
export VEHICLE_SECRET_KEY_FILE=/etc/vehicle/secret.key
```

Keys are write-only: reads show `has_key` and the last four characters. A key is accepted over
the API only from a loopback peer or over HTTPS (`request.url.scheme == "https"`, or
`X-Forwarded-Proto: https` **only** from a peer listed in `VEHICLE_TRUSTED_PROXIES`, comma-separated
IPs, default none; set it to your TLS proxy's address). Otherwise `403 insecure transport`. A
stored key is bound to the provider and URL it was saved for: switching either drops it. On a
plain-http LAN set the key with the CLI (stdin or prompt, never argv):

```bash
printf '%s\n' "$KEY" | uv run vehicle-server user set-llm rider --provider anthropic --consent
# options: --model M  --base-url U (custom only)  --allow-position
```

**API** (user tokens only; operator and device tokens get `403`):

| Route | Notes |
|---|---|
| `GET /assistant/providers?locale=en` | `locale` `en\|tr` (default `en`). `{"providers": [{id, label, kind, cloud, base_url, default_model, has_models_endpoint, data_note, available, unavailable_reason}]}` |
| `GET /assistant/active?locale=en` | `locale` `en\|tr` (default `en`). What `/chat` uses for this user right now, before the first message: `{provider_id, label, model, cloud, selected_provider_id, fallback_reason}`. Differs from the selection only when the chosen cloud provider cannot be used: `provider_id` is then `local` and `fallback_reason` is `consent_required`, `cloud_disabled` or `no_key` (else `null`). User tokens only (`403` otherwise). |
| `GET /assistant/provider` | `{provider, model, base_url, has_key, key_hint, consent_cloud, allow_position, consent_web_research, updated_utc}`; default `local`. |
| `PUT /assistant/provider` | Body `{provider, model?, base_url? (custom only), api_key? (omit = keep, "" = delete), consent_cloud, allow_position, consent_web_research? (default false)}` -> same shape. `400 consent required` (cloud without `consent_cloud`), `403 insecure transport`, `404` unknown provider, `422` (also `consent_web_research: true` with a provider other than `anthropic`), `503 cloud providers disabled`. |
| `GET /assistant/models` | `{"models": [{id, label}]}` of the current provider; `502 {"detail": "provider error"}` (no upstream text), `429`. |
| `POST /assistant/provider/test?locale=en` | `locale` `en\|tr` (default `en`). One tiny request: `{"ok", "latency_ms", "detail"}`; `detail` is localized `ok` or `failed: <kind>`, never upstream text. `429`. |

Choosing a cloud provider needs `consent_cloud: true`: the question and the tool results go to
that provider (D-076). Tools whose result carries a position are withheld from a cloud provider
unless `allow_position` is true (`chat/policy.py` `POSITION_TOOLS`, empty today because
vehicle-mcp exposes no position tool).

**Web research (D-131 item 4, off by default).** With the Anthropic provider and
`consent_web_research: true` (a separate per-user setting; existing users stay off, any other
provider, the local model and operator or device tokens never use it), an explain-mode answer
(`explain_context`) may add background from Anthropic's server-side web search tool
(`web_search_20250305`, at most 2 searches, 30 s timeout) and ends with the sources it used (title
and URL, at most 3, taken from the search's result blocks, never typed by the model). What leaves
the server in that extra request is built from an allow-list: the rider's question (session-id and
coordinate-like tokens removed, 300 characters at most) and the reading line (label, values and
unit). Never a position, a ride, session or device id, a user name, a memory fact, a rider note
or the rest of the tool result; no `user_location` is sent. Only text backed by a citation is kept,
and its numbers must come from the explain result or from a cited source's returned text; the
never-reassure filter, the catalog stop sentence and the refusal guard (questions about changing,
clearing, resetting or reprogramming the ECU never reach search) are unchanged. Without a
citation, or on any search error, refusal or timeout (logged by kind only), the plain explain
answer is returned. The tool name and block format were checked on 2026-11-28 (re-check before
use).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `VEHICLE_DATA_DIR` | `./data` | Root of all stored session data and the SQLite index. |
| `VEHICLE_API_TOKEN` | *(none)* | Operator bearer token for every endpoint except `/health`. Protected endpoints return `503` if neither this nor `VEHICLE_DEVICE_TOKENS_FILE` is set. |
| `VEHICLE_DEVICE_TOKENS_FILE` | *(none)* | Path of a file of `device_id = token` lines, one token per device (D-077). Read at startup; malformed file = startup error. |
| `VEHICLE_PUBLIC_HOST` | *(none)* | Compose `remote` profile only: public hostname Caddy serves with TLS. Not read by the server. |
| `VEHICLE_MAX_UPLOAD_MB` | `100` | Maximum accepted `POST /sessions` upload size. |
| `VEHICLE_MAX_APK_MB` | `150` | Maximum accepted `POST /app-releases/android` APK size (D-153). |
| `VEHICLE_CORS_ORIGINS` | *(empty)* | Comma-separated browser origins allowed to call the API (e.g. `http://localhost:5173` for vehicle-analyzer). Empty: no CORS middleware. Methods GET/POST, headers Authorization + Content-Type, no credentials. |
| `VEHICLE_LIVE_MOCK_SCENARIO` | `normal` | Mock live source shaping for alert demos (D-129): `normal`, `overheat`, `weak-charging`, `dropout`. |
| `VEHICLE_LIVE_MOCK_DEVICE_ID` | unset | Device id stamped on the mock's batches (unset: visible to the operator only). |
| `VEHICLE_LIVE_SOURCE` | `none` | Producer of `/ws/live` and in-ride alerts: `none` (heartbeats only) or `mock` (50 Hz synthetic frames built from defs by `mock_stream.py`; heartbeat reports `"source": "mock"`). When `VEHICLE_MQTT_URL` is set, the MQTT subscriber (`mqtt_live.py`, D-109) publishes live VSS batches with `"source": "mqtt"`. |
| `VEHICLE_CHAT_ENABLED` | *(off)* | `1` turns on `POST /chat` (D-121). Needs `uv sync --extra chat` (`mcp`, `httpx`); otherwise the endpoint answers `503 chat disabled`. |
| `VEHICLE_LLM_URL` | `http://127.0.0.1:8081/v1` | OpenAI-compatible base URL of the local LLM (llama.cpp `llama-server`). https, or plain http on loopback only; startup error otherwise. |
| `VEHICLE_LLM_ALLOW_INSECURE_HTTP` | *(off)* | `1` allows plain http to a non-loopback LLM host (trusted network only). |
| `VEHICLE_LLM_MODEL` | `local` | Model name sent in the request (llama-server ignores it). |
| `VEHICLE_LLM_ROUTER_URL` | *(unset)* | Optional separate OpenAI-compatible base URL for LLM tool choice (T52); unset (default) uses `VEHICLE_LLM_URL` for both routing and phrasing. Same loopback/HTTPS rule as `VEHICLE_LLM_URL`. |
| `VEHICLE_LLM_ROUTER_MODEL` | *(same as `VEHICLE_LLM_MODEL`)* | Optional model name sent to `VEHICLE_LLM_ROUTER_URL`; set without `VEHICLE_LLM_ROUTER_URL` it is a startup error. |
| `VEHICLE_CHAT_EMBED_ROUTER` | *(off)* | `1` turns on the T53 embedding intent stage (`chat/embedroute.py`): after the keyword rules and the symptom step and before the LLM, the question is embedded by a small multilingual model (llama-server `--embeddings`, OpenAI-compatible `/v1/embeddings`) and compared by cosine with one centroid per intent (en + tr `embed_examples` of the chat locale files; the `defer` class keeps why-questions, comparisons, write requests and chit-chat for the LLM). Intents: the argument-free topic rules, `symptom` (`check_symptom` with the question as the complaint) and `knowledge`. It routes only when the best intent clears `VEHICLE_EMBED_THRESHOLD` (default `0.30`, cosine of mean-centred vectors) and leads the runner-up by `VEHICLE_EMBED_MARGIN` (`0.0`); any doubt or failure (server down, `VEHICLE_EMBED_TIMEOUT_S` 2 s, bad reply) falls through unchanged. `VEHICLE_EMBED_URL` (default `http://127.0.0.1:8082/v1`, same loopback/HTTPS rule), `VEHICLE_EMBED_MODEL` (`embed`), `VEHICLE_EMBED_PREFIX` (default `task: classification | query: `, the prompt of the recommended model embeddinggemma-300M; `query: ` for E5 models, empty for models without one). Start it as `llama-server -m embeddinggemma-300M-Q8_0.gguf --embeddings --pooling mean --port 8082 -np 1`. Thresholds are model-specific: re-tune on the dev split when the model changes. Measured effect: `docs/test-results/` of vehicle-defs (T53). |
| `VEHICLE_LLM_TOOL_GRAMMAR` | `auto` | T59 per-tool JSON-schema grammar for tool choice on the local path and `local` preset: `auto` (on for llama-server, off otherwise), `on` (force closed per-tool schema), or `off` (name-only schema). With `VEHICLE_LLM_ROUTER_URL` set, `auto` follows the router client (`is_llama_server` of the `_router_llm` in `providers/openai_compat.py`) for the routing call, not the phrasing client. | T79: the tool choice is the only structured model call; every provider reply is also validated server-side against the same tool schema (enum, bounds, required) and an out-of-schema reply falls back to the keyword/template path as bad output (not a breaker failure).
| `VEHICLE_LLM_TIMEOUT_S` | `20` | Per-request LLM timeout; on timeout the keyword matcher and templates answer. |
| `VEHICLE_LLM_BREAKER_ENABLED` | `1` | `0` turns the LLM circuit breaker off (T82, `chat/breaker.py`). On: every provider (`local` and each cloud preset, one shared breaker per provider id, for `custom` one per base URL) opens after `VEHICLE_LLM_BREAKER_FAILURES` consecutive failed calls, or when `VEHICLE_LLM_BREAKER_ERROR_RATE` of at least `VEHICLE_LLM_BREAKER_MIN_CALLS` calls in the last `VEHICLE_LLM_BREAKER_WINDOW_S` seconds failed. A failure is a timeout, network or upstream error (auth, rate-limit, refusal and bad-output errors do not count). While open there is no LLM call: `/chat` and `/chat/stream` answer from the keyword matcher and templates (`model` is `null`, `source` is `template`). After `VEHICLE_LLM_BREAKER_COOLDOWN_S` one probe call decides: success closes, failure reopens. Transitions are logged. |
| `VEHICLE_LLM_BREAKER_FAILURES` / `_WINDOW_S` / `_ERROR_RATE` / `_MIN_CALLS` / `_COOLDOWN_S` | `5` / `60` / `0.5` (0 = rule off) / `10` / `30` | Breaker thresholds (see above). |
| `VEHICLE_LLM_BREAKER_CALL_TIMEOUT_S` | `30` | Hard deadline of one provider call (a whole stream included), on top of the per-request `VEHICLE_LLM_TIMEOUT_S`; a hit counts as a timeout failure. |
| `VEHICLE_CHAT_ANSWER_CACHE_ENABLED` | `1` | `0` turns the per-user answer cache off (T81, `chat/answercache.py`, table `answer_cache` in `chat.sqlite`). Only LLM-phrased text of a signed-in user's stored chat is cached; the tool always runs and a hit must pass the output filter against the current result, so only the LLM call is skipped (`cached: true`, `source` `llm`, also on `/chat/stream`, which then sends no `sentence` events and the whole answer in `done`). The key hashes the normalised question (Turkish-aware casefold), locale, provider + model, tool, arguments, a fingerprint of the tool result, the carried conversation context (state, memory facts, recent turns, so a follow-up never reuses a context-free entry) and the system prompt. Never cached: templates, explanations, texts the filter replaced, fallback-provider texts, temporary chats, operator/device tokens, results with a stale live value. Entries are deleted with the user's conversation(s) and memory. |
| `VEHICLE_CHAT_ANSWER_CACHE_RIDE_TTL_S` / `_LIVE_TTL_S` | `86400` / `30` | Lifetime of an answer on a finished ride's stored data / on changing data (listings, live values). |
| `VEHICLE_CHAT_ANSWER_CACHE_LIVE_STALE_S` | `5` | A result with a live value (`age_ms`/`age_s`/`stale`) older than this is neither cached nor served from the cache. |
| `VEHICLE_CHAT_ANSWER_CACHE_MAX_ENTRIES` | `200` | Entries per user; the least recently used is evicted. |
| `VEHICLE_MCP_COMMAND` | `vehicle-mcp` | Command (shlex-split) spawned per chat request; it gets `VEHICLE_SERVER_URL`, the caller's token and the server's knowledge-search settings (`VEHICLE_MCP_KNOWLEDGE_DB`, `VEHICLE_MCP_MODEL_DIR`, `VEHICLE_MCP_RAG_*`, `XDG_CACHE_HOME`, `XDG_DATA_HOME`) in its environment. |
| `VEHICLE_SECRET_KEY_FILE` | *(unset)* | D-124: master key file (0600, `vehicle-server secret init`) for the users' provider keys; unset or unreadable = cloud providers disabled. |
| `VEHICLE_TRUSTED_PROXIES` | *(empty)* | D-124: comma-separated peer IPs whose `X-Forwarded-Proto: https` is believed when a key is sent. |
| `VEHICLE_CHAT_SELF_URL` | `http://127.0.0.1:8000` | This server's own base URL, passed to vehicle-mcp. |
| `VEHICLE_CHAT_BUDGET_LOCAL` / `VEHICLE_CHAT_BUDGET_CLOUD` | *(defaults)* | Token budgets of the LLM prompt tiers (D-128), `key=value,...`. |
| `VEHICLE_CHAT_OFFLINE_GENERAL` | *(on)* | `0` disables the guarded local answer to general questions (see "Offline general answers"). `..._MAX_CHARS` (400) and `..._CHECKS` (`numbers,names`) tune the guard. |
| `VEHICLE_CHAT_CLOUD_GENERAL` | *(off)* | `1` sends general-knowledge questions to the caller's cloud provider (D-149; off until Q-046). Every cloud request is redacted either way. |
| `VEHICLE_CHAT_HISTORY_MESSAGES` | `0` | `1` sends phrasing history as append-only `user`/`assistant` message pairs (T72); `0` (default) keeps the single `user` message layout. |
| `VEHICLE_EXPLAIN_PROSE_MIN_B` | `4` | Smallest model (billions of parameters, read from the model id) that may write an explain-mode answer as free prose; smaller or unsized local models get the fixed template, cloud providers without a size in the id get prose (D-131, D-137). |
| `VEHICLE_CHAT_RATE_PER_MIN` | `10` | `/chat` requests per token per 60 s (sliding window, in memory). |
| `VEHICLE_AUTH_RATE_PER_MIN` | `5` | D-122: login/register attempts per username per 60 s (per client address 4x, per vehicle id 2x). |
| `VEHICLE_WEB_APP_DIR` | *(none)* | Directory of the Flutter web build; served without auth at `/app` (static files hold no data). |

## rt-core ride logs (D-154, PROVISIONAL)

`vehicle-server ride-log convert` (`src/vehicle_server/ride_log.py`) turns one binary `.rlg` session file from the rt-core microSD card into `<stem>.parquet` (long format: one row per DID sample, derived value, ride summary and ride boundary) and `<stem>.report.json`. The layout and the reader come from vehicle-defs (`vehicle_defs.ride_log`).

- **Not a stored session.** The log has no UTC time and no phone session id, so the output goes to the given directory and never into the index. `time_ms` counts from the rt-core boot.
- **Names.** Derived signals are stored by their position in the firmware's defs table. If the table id of the log differs from the pinned defs, they keep the index (`code`) and get no name. The id compares counts only, so also compare `firmware_version` in the report.
- **Damage.** A bad block is skipped. The report counts bad, missing and unused blocks, dropped, unknown and malformed records; the command warns when data is missing.
- `value` is null unless the state is `valid` and the value is finite.

## BLE schema

The BLE packet layouts (telemetry versions 2, 3 and 4, the IMU, GPS and vehicle-signal blocks) come from
vehicle-defs: `vehicle_defs.ble.SCHEMA`, generated from its `ble/ble_schema.json`
(D-061). This repo keeps no copy and no drift test; `ble_schema.load_default_schema()`
returns a deep copy of it and the decoder dispatches on the packet's `version` byte. A
layout change is a defs release; bump the `external/vehicle-defs` pin to take it.

## GPS (speed and heading only)

The phone records the GPS block of connectivity-node (D-060, BLE schema
`gpsBlock`) to an optional `gps.csv`, one row per block: receive time, `seq`,
`lost_since_prev`, `raw_hex` (26 bytes, authoritative), the raw fields
(`device_time_ms`, `ground_speed`, `heading_of_motion`, `speed_accuracy`,
`heading_accuracy`, `fix_type`, `num_sv`, `flags`), their scaled values (`*_mps`,
`*_deg`) and the flag bits (`gnss_fix_ok`, `parse_error`, `uart_overflow`). The
server re-decodes `raw_hex` and stores `gps.parquet` from it, with the same
columns plus `fix_type_name`.

The report's `gps` section (null without `gps.csv`) gives the block count, the
blocks **lost or MTU-skipped** from `seq` gaps (the node also advances `seq` for a
block it skips because the MTU is too small, D-062, so this is not a radio-loss
figure), the effective rate from `device_time_ms`, the fix types seen, the share
usable for the CAN speed check (fix3d or gnssDeadReckoning with `gnssFixOk`,
schema `fixType.rule`) and the blocks flagged with a node parse error or UART
overflow (each flag covers the interval since the previous block). A GPS row
whose `raw_hex` does not decode fails the session; GPS gaps, node errors, app/
server mismatches or no usable block make it `warn`.

**No position, ever.** Latitude, longitude and height never leave
connectivity-node (D-060 item 3, invariant 7). The `gps.csv` header must match
exactly, so a session with any extra column (a position included) is rejected.
A speed + heading series can still rebuild the route's shape by dead reckoning
(D-060 item 5, accepted residual risk): in Phase 0 this server runs on the
user's own machine, sessions with `gps.csv` must not be uploaded to a server
that is not local, and real sessions are never committed (D-033).

## Vehicle signals (D-066 item 4)

Every DID of the vehicle-bus tester's table travels in the generic BLE vehicle-signal
block (schema `vehicleSignalBlock`, characteristic `vehicleSignals`; records keyed by DID,
at most 3 blocks per 200 ms). The phone writes them to an optional `signals.csv`, one row
per **record**; the block header (`block_seq`, `device_time_ms`, `total_records`,
`first_record`, and the phone's receive time) is repeated on every row of a block. The
wire values `did`, `state` (`BleVehicleSignalState`: 0 neverReceived, 1 valid, 2 stale,
3 skipped, 4 negativeResponse), `age_ms` (sentinels `65535` = no positive answer since
boot, `65534` = saturated) and `raw` (the data bytes as an unsigned big-endian number for
state 1 and 2, the NRC for state 4) are authoritative. `signal` and `value` are the app's
catalog decode. The contract source is vehicle-mobile's `docs/session-format.md`; the header
must match exactly (any other column is rejected).

The server validates the wire values against the schema field sizes (`did` and `age_ms`
u16, `raw` u32, `state` a known value) and re-derives `signal` and `value` from `did` +
`raw` with the generated vehicle catalog (`vehicle_defs.vehicle_catalog`: `BY_DID`, `SIGNALS`,
`decode`), `raw * factor_num / factor_den + offset`, only for state 1 or 2 and a raw that
fits the DID's `length`. The app's columns are a consistency check (a mismatch makes the
session `warn`). A DID missing from the pinned catalog (a sender built from a newer defs)
is kept with its raw value and an empty signal/value. A DID promoted from the candidate
catalog (D-066 item 3) is handled by the catalog alone: bump the defs pin, no code change.

`signals.parquet` has one row per record: `rx_utc`, `rx_mono_ms`, the block header,
`did`, `state`, `state_name`, `age_ms`, `raw`, `signal`, `unit`, `value` and
`sample_device_time_ms` (`device_time_ms - age_ms`: the node time of the DID's last
positive answer, null for the sentinel ages and for states without one, so a record
repeated by several blocks can be deduplicated). `value` is set for state `valid` only
(a stale value is shown as unavailable; `raw` is always kept). A row whose wire values
fail validation keeps its receive time and a `decode_error`, and fails the session.

The report's `vehicle_signals` section (null without `signals.csv`) gives the block and
record counts, the blocks lost from `block_seq` gaps (`sequenceRule`), and per DID (keyed
in hex): the catalog name and unit, the states seen, the valid-value range, the last
valid value and the NRCs. Lost blocks, app/server mismatches, a raw that does not fit its
DID or a `vehicle_signal_block_version` in `meta.json` that differs from the pinned defs
make the session `warn` (the key is absent in sessions from older app builds). Negative
responses, stale, skipped and unknown DIDs are normal and do not. `signals.csv` holds
engine data only (no position), so the D-063 local-only rule for `gps.csv` does not apply.

## Derived signals (D-070 item 2)

`vehicle_defs.vehicle_derived` defines the derived signals (class A live on rt-core, B per ride,
C across rides, D server only). Until rt-core exists the Python reference in
`src/vehicle_server/derived/` computes them offline from a stored session:

- `inputs.py`: one series per input on the node's `device_time_ms`. A node reset during the
  ride does not fold the axis: `device_clock.py` moves the later rows forward by the time
  that passed on the phone's clock. `did.<NAME>` rows come
  from `signals.parquet` (`signal == NAME`, `value` set, at `sample_device_time_ms`; the five
  telemetry DIDs are the fallback when there is no `signals.csv`); `sensor.<name>` maps
  through `SENSORS[name]["phase0"]` (`ble.imuBlock.ax` -> `imu.parquet` `ax_g`, converted to
  m/s2 with standard gravity; `ble.gpsBlock.*` -> `gps.parquet`, speed, speed accuracy,
  heading of motion and fix type only, never a position); `const.<name>` is
  `vehicle_defs.vehicle_constants`. Sensors the server does not store (e.g. `lean_angle`) are
  `missing_inputs`; the tester and CAN health counters come from `telemetry.parquet`.
- `engine.py`: topological order over `derived.*` inputs; the output grid is the signal's
  `period_ms` from the span where all inputs exist. An input counts while its age is within
  its own `stale_after_ms` (the DID table's `DID_STALE_AFTER_MS` for `did.*`, `SENSORS` for sensors, the producer's for
  `derived.*`); otherwise the row is null with flag `stale_input`. A null derived input gives
  `invalid_input`, too few samples in a window `insufficient_samples`, a result outside the
  defs `range` null with `out_of_range`. `window_ms` is the least-squares slope window
  (`vehicle_accel`, `vehicle_jerk`) or the moving-average window (`yaw_rate`,
  `accel_imu_residual`).
- `formulas.py`: 34 class-A signals (and 21 D-103 signals in `d103_*.py`, below), from vehicle-data-catalog section 5 (and each signal's
  defs description): part 1 (19, below) and part 2 (fuel economy, trims and throttle/pedal
  residuals, `altitude_change`, `road_grade`, `coolant_rate`, `oil_temp_rate`,
  `lean_crosscheck_residual`, `stop_event`). Assumptions: the ECU speed is km/h and integer; the
  IMU z axis is the yaw axis and x the longitudinal axis (no mounting or lean correction,
  gravity not removed from `accel_imu_residual`); `trip_distance`, `trip_time` and `idle_time`
  integrate from the first common sample and hold a sample for at most its stale limit, so a
  gap adds nothing; `gear_estimate` matches within 5 % of a gear ratio (else 0);
  `turn_radius` is `v / |omega|` and null below 0.5 deg/s; `air_density` is the dry ideal-gas
  density (R = the defs `dry_air_gas_constant_j_per_kg_k`, 287.05 J/(kg K)) with the intake temperature; `power_correction_factor` is
  rho_ref / rho with rho_ref at the SAE J1349 reference (99 kPa, 25 degC), the density-ratio
  form rather than the full standard; `air_fuel_ratio` and `fuel_rate_maf` use the commanded
  lambda and `stoichiometric_afr` / `fuel_density_kg_per_l`. Provisional vehicle constants
  used are listed in the report block.
- Part 2 assumptions: `fuel_per_stroke` is one injection per two revolutions;
  `altitude_change` is the hypsometric equation against the first valid barometric sample of
  the session (g0 = 9.80665); `road_grade` uses the first and last samples of altitude and
  trip distance in the window (`sensor.imu_accel_x` is declared as context only, unused);
  `lean_crosscheck_residual` takes both signs as positive = right (to be confirmed on the
  bike) and needs `lean_angle`, which this server does not store (`missing_inputs`).
  New flags: `no_consumption`, `no_power`, `engine_off`.
- Event kind: a formula of kind `event` has no grid; its rows sit at the event times and its
  coverage entry has no `period_ms`. Only `stop_event` exists: a stop starts at the first speed
  0 with RPM above 0 and ends at the first later speed above 0 (value = seconds, row time =
  the end); a gap in the speed samples above the speed DID's own `stale_after_ms` (D-087) or a stop still open at
  the end gives no event. The range check applies to events too.
- D-103 (vehicle-defs v0.23.0, wiring fixes in v0.24.0): 21 more class-A signals in `d103_states.py` (`clutch_state`,
  `clutch_slip_ratio`, `neutral_coasting_state`, `engine_braking_phase`, `over_rev`, `lugging`,
  `cold_engine_abuse`), `d103_windows.py` (`idle_rpm_std`, `idle_rpm_drift`,
  `charging_plateau_voltage`, `fuel_level_filtered`, `road_roughness`, `heat_soak_delta`,
  `idle_map_residual`) and `d103_events.py` (`shift_event`, `launch_event`, `braking_event`,
  `pitch_event`, `refuel_event`, `cranking_dip`, `battery_rest_voltage`), and the class-B
  summaries in `d103_summaries.py`. The rule of each is the "Rule (D-103 ...)" sentence of its
  defs description; **every threshold, band, window and reference is read from its declared
  `const.*` input** (`vehicle/cl250_constants.yaml`, all `provisional`), so a later defs release
  changes the results without a code change. The values are provisional. Where a sentence is
  ambiguous the function docstring names the reading taken. New flags: `not_moving`, `no_gear`,
  `not_applicable`, `no_data`, `no_step`, `starts_warm`, `never_warm`, `no_steady_samples`.
  `road_roughness` band-passes the IMU vertical acceleration with a first-order high-pass and
  low-pass (bilinear sections, pure Python). defs v0.24.0 completed the inputs and rules of
  `wheel_slip`, `launch_event` (measured ratio against `gear_ratio_1`), `volumetric_efficiency`
  (R_air = the same defs constant), `intake_flow_residual` (new constant
  `intake_flow_residual_ve_reference_pct`) and the class-B summaries below. `data_quality_mask` (D-104, defs v0.28.0) is a series formula (`d104_quality.py`): bit
  positions from the signal's defs `bits`, poll periods and stale limits from the generated
  tester table, the stall threshold from its `const.*`. It reads the per-DID record states
  (valid / stale / NRC / skipped / never received, aged to the sample time) through
  `SessionInputs.tester_table()` (`TesterTable`, built from `signals.parquet`) instead of value
  feeds, so a stale DID sets a bit and never invalidates the signal; a session without
  `signals.parquet` is `missing_inputs` (`tester_table`). A D-068 stopped DID is
  taken as: `verified: false` in the generated table, current record NRC 0x31 and no valid/stale
  record earlier in the session (plus every `skipped` one); these do not set a poll bit.
- Not computed (`not_implemented`): the class-A signals without a formula (missing thresholds
  or constants or defs gaps), and class C/D; signals with `ready_phase0:
  false` or `pending_inputs` (`not_ready`, never evaluated).

`parquet/derived.parquet` is long format: `session_id` (every row),
`device_time_ms`, `signal`, `value` (float64, null when invalid), `unit`, `valid` (bool) and
`flag` (null, or why the row is invalid). The report's `derived` block holds the defs version
used, `summary` (count per status), `rows` / `valid_rows` and, per signal of the defs, its
`status`: `computed` (with `rows`, `valid_rows`, `flag_counts`), `not_implemented`,
`not_ready` (`reason` `ready_phase0` / `pending_inputs`), `missing_inputs` (`missing`) or
`error` (`message`). It is computed during ingest after the parquet step; an exception is
recorded as `derived: {"error": ...}`, leaves the ingest status unchanged and writes no
`derived.parquet`. `vehicle-server derive` recomputes it after a defs bump or a formula change.

### Ride summaries (class B, part 3)

`src/vehicle_server/derived/summary.py` evaluates the class-B signals after the class-A pass.
Phase 0 has no ride segmentation: **one stored session is one ride** (the report says
`ride_definition: "session"`). Every summary reads every input it declares in the defs (`inputs:`),
so a declared input always gates or changes the result (D-095). A summary reads the valid rows of
its class-A inputs, the scalar results of its class-B inputs (`ride_fuel_consumption` follows
`ride_fuel_used` and `ride_distance`, dependency order) and the raw `did.*` / `sensor.*` series.
Time integrals and
time-in-cell use the class-A hold rule (`formulas.hold_segments`): a value is held between
samples but never beyond the input's freshness (`did.*` of a class-B signal: the DID's own `stale_after_ms`,
D-087; sensors: `SENSORS` `stale_after_ms`), so a gap adds nothing. A value outside the defs
`range` is null with `out_of_range` (each cell too); statuses are the class-A ones.

- Implemented (57 of the 75 class-B signals): `ride_distance`, `ride_time`, `ride_idle_time`
  (last valid `trip_distance` / `trip_time` / `idle_time`), `ride_stop_count` (valid
  `stop_event` rows), `ride_fuel_used` (integral of the fuel rate, L), `ride_fuel_consumption`
  (`ride_fuel_used / ride_distance * 100`; distance <= 0 is `standstill`), `ride_ltft_mean`,
  `ride_stft_std` (population standard deviation, `insufficient_samples` below 2),
  `operating_point_time` ((ENGINE_SPEED, ENGINE_LOAD) cells), `ride_coolant_time_at_temp`,
  `ride_oil_time_at_temp`, `ride_coolant_rate_max`, `ride_start_coolant_temp`,
  `ride_end_coolant_temp`, `ride_start_intake_temp`, `ride_distance_gps` (integral of the GNSS
  ground speed, km; speed only, never a position), `ride_bus_off_count`, `ride_tester_rtt_max`,
  `ride_tester_step_gap_max`.
- Bins: uniform `[min, max)` per axis from the defs `bins`; the cell index is row-major with
  the first `bins` entry as the major axis (`cell = bin0 * count1 + bin1`). The time of a held
  value goes to its cell; a held value outside an axis range is in no cell and counted in the
  report's `outside_s`.
- `ride_bus_off_count` sums the increments of the cumulative counter between consecutive
  samples (the first sample is the baseline); a decrease means the node restarted and the new
  value is the increment. It reads `can_bus_off_count` of `telemetry.parquet`.
  `ride_distance_gps` integrates the GNSS ground speed only over samples where the latest
  `sensor.gps_fix_type` sample is usable (fix3d or gnssDeadReckoning, D-099: no 2D fix) and fresh
  by the same rule as `/track` (`gps_fix.py`);
  a gap without a usable fix adds nothing, and a ride with no usable fix is `missing_inputs`.
- Choices the defs leave open (assumptions of this reference): `ride_bus_off_count` counts
  only bus-offs seen within the session and treats a decrease as a restart; `ride_ltft_mean` is
  a sample mean and `ride_stft_std` a population standard deviation (each DID has a fixed poll
  period, so a sample mean is a time average). A session that contains a key-off and key-on is
  still one "ride" here, so its class-B values mix both; `ride_stop_count` ignores a stop
  still open at the end of the data (the class-A `stop_event` rule).
- D-103 summaries (`d103_summaries.py`): `ride_warmup_time`, `ride_thermal_cycle_count`,
  `throttle_torque_lag`, `speedometer_error`, `effective_tyre_radius`,
  `ride_aggressiveness_score`, `ride_cornering_aggressiveness`, `ride_can_error_count`,
  `ride_unanswered_did_count`, `ride_tester_nrc78_count` (per `tester_rtt_did`: last minus first of each DID's counter, a decrease restarts that DID, DID 0 skipped) and the usage of the new class-A signals (`ride_heat_soak_max`,
  `ride_cranking_dip`, `ride_rest_voltage`, `ride_cold_abuse_time`, `ride_over_rev_time`,
  `ride_lugging_time`, `ride_idle_rpm_std`, `ride_idle_rpm_drift`, `ride_shift_count`,
  `ride_launch_count`), plus (v0.24.0) `ride_fan_on_temperature` and `ride_final_drive_ratio`
  (`per_gear`: one row per gear in `parquet/derived_summary.parquet`, `cell` = gear - 1, and
  `kind: "per_gear"` in `/sessions/{id}/summary`; not a `/rides` scalar). Thresholds come from
  the constants file, as for class A.
- D-105 (`coast_down.py`): `coast_down_cda` and `coast_down_rolling_resistance`, one
  least-squares fit per ride over the coast ticks of the `vehicle_accel` grid with a per-ride IMU
  offset (rule in the defs descriptions; every threshold and mass from the constants). Not in
  golden B (sensor input, no rt-core path yet).
- `throttle_torque_lag` is invalid with flag `poll_too_slow` while a poll period of
  THROTTLE_POS or ACTUAL_TORQUE_PCT exceeds `search_max_ms / min_samples` (D-106; always on the
  CL250).
- `ready_phase0: false` / `pending_inputs` signals are `not_ready`; absent inputs are `missing_inputs` (with the list).

#### D-079 health windows (provisional)

The reference (`health_windows.py`, `health_window_summaries.py`) is **provisional (Claude's
reading of D-079, LR17)**. One session is one ride. A window is evaluated on the
merged sample times of its `condition` / `stable` inputs, plus the instant each sample goes
stale; an input counts only while its latest sample is within its own `stale_after_ms`, and an
unknown input makes a condition **not met** (nothing is held), so a lost input closes the
instance at that instant and the gap never counts as window time. A `condition` instance opens
when all conditions hold and closes on the first failing condition, a `stable` spread above its
`max_spread`, or `max_duration_ms` (closed at open + `max_duration_ms`);
`key_on` opens at the first session sample only if its conditions hold, at most once;
`engine_start` needs a valid 0 -> valid > 0 transition on consecutive `ENGINE_SPEED` samples;
`engine_stop` needs a valid > 0 -> valid 0 transition, then holds like `condition`. An
instance qualifies when its duration is at least `min_duration_ms` (a `max_duration_ms` close
also qualifies); condition windows re-arm only after their conditions were not met at least
once. Values use the valid samples inside the first qualifying instance, and
`<window>_count` is the number of qualifying instances (0 when none). No held value and no
GPS input is used. Every evaluated window's instances are also stored in
`derived_summary.health_windows` (shape below) and vehicle-analyzer view E renders them
directly from `report.json`; the analyzer never recomputes a window. Computed (17): W1 `window_key_on_rest_voltage`,
`window_key_on_sensor_spread`, `window_key_on_map_baro_delta`,
`window_key_on_warm_restart`, `window_key_on_count`; W2 `window_crank_count`; W3
`window_warm_idle_rpm_spread`, `window_warm_idle_rpm_drift`,
`window_warm_idle_map_spread`, `window_warm_idle_stft_mean`,
`window_warm_idle_stft_std`, `window_warm_idle_count`; W4 `window_cruise_count`; W5
`window_post_stop_coolant_start`, `window_post_stop_coolant_end`,
`window_post_stop_coolant_tau`, `window_post_stop_count`. Not computed: fuel-pump current /
prime time, crank voltage / current / resistance / duration and W3/W4 vibration (their
inputs are not recorded yet), plus the two W4 cruise residuals above (`not_implemented` with
a defs-specific reason). A window signal with no qualifying instance is null with
`no_window`, no valid sample in its instance is `no_data`, and the STFT / tau fits with too
few points are `insufficient_samples`. Golden B includes the 17 computed window signals
(see the golden section); the not-computed ones are skipped as
`SKIP_HEALTH_WINDOW_NOT_IMPLEMENTED`. If D-079 or the defs description differs from this reading, they win.

#### Synthetic demo session

`uv run python -m tests.make_demo_session --out <dir>` writes a deterministic 20-minute
session named `synthetic-demo-20260101` (add `--zip` for a zip, `--date YYYY-MM-DD` to change
the day, `--scenario NAME` to pick a scenario, see below). It is synthetic, never a real ride, has no GPS block or position column, and its
values come from the pinned defs catalog. It exercises all five D-079 windows (including one
`engine_zero` and one `unknown` close), a qualifying and a short warm idle, cruises in gears
4-6, two D-075 stops and a final engine stop with a post-stop cool-down. Import it with
`uv run vehicle-server import <dir-or-zip>`, then view the ride in vehicle-analyzer view E
(summary and Health windows card) and on the phone under Server rides.

`--scenario NAME` (D-127 item 4) writes another deterministic session named
`synthetic-<scenario>-YYYYMMDD` (its own session id, so all scenarios can sit in one data
directory; same signals, DIDs and scales from the catalog, no GPS and no window choreography).
`baseline` is the default and stays byte-identical to the session above.

| Scenario | Shape |
|---|---|
| `baseline` | The D-079 window session above (20 min). |
| `highway` | About 38 min, steady 95-110 km/h in top gear, one fuel stop, charging healthy. |
| `city-hot` | About 34 min at 36 degC ambient, 14 stop-and-go cycles with long idles, coolant climbing past 110 degC. |
| `weak-charging` | About 20 min; battery voltage sags from the rest level toward the floor and never rises with rpm (the CHG-001 / CHG-002 direction in `faults/catalog.yaml`). |
| `cold-start` | About 21 min from -2 degC, high fast-idle, long warm-up. |

`uv run python -m tests.make_demo_session --out <dir> --scenario city-hot [--zip] [--date YYYY-MM-DD]`

`parquet/derived_summary.parquet` is long format, one row per scalar or per cell: `session_id`,
`record` (e.g. `RIDE_USAGE`), `did` (int64, from `RIDE_SUMMARY_RECORDS`), `signal`, `cell`
(int64, null for scalars), `bin0_low`, `bin0_high`, `bin1_low`, `bin1_high` (float64, null when
absent), `value` (float64, null when invalid), `unit`, `valid`, `flag`. The report's
`derived_summary` block: `{defs_version, ride_definition, summary: {status: count}, records:
{RECORD_NAME: {did, signals: {name: entry}}}, health_windows: {rule, t0_device_ms, windows:
{WINDOW_KEY: {qualifying_count, instances: [{start_ms, end_ms, duration_ms, close_reason,
qualifies, first_qualifying}]}}}}`; a scalar entry has `status` / `value` / `unit` /
`flag`, a binned one `status` / `unit` / `cells` / `nonzero_cells` / `total_s` / `outside_s`
(no per-cell values), the others `reason` / `missing` / `message`. `health_windows` has one
entry per evaluated window in `vehicle_derived.WINDOWS` order (currently W1..W5);
`start_ms`/`end_ms`/`duration_ms` are on the `/series` `t0_device_ms` axis, so the first
instance of W3 may show `3.0-30.0 s` in the text report. `instances` is `[]` when a window
never opened; `first_qualifying` is true on exactly one instance when `qualifying_count > 0`
and false on every instance otherwise. A failed summary evaluation stores no
`health_windows` block. It is computed right after
the class-A step; an exception is recorded as `derived_summary: {"error": ...}`, writes no file
and never fails the ingest. The file is removed when there is no row. `vehicle-server derive`
recomputes both files and prints one more line per session. There is no index column.

## Golden vectors for rt-core (D-070 item 2)

`src/vehicle_server/derived/golden.py` runs the Python reference over six synthetic
scenarios (`idle_warmup`, `accel_gears`, `stale_gap`, `start_idle_refuel`, `edge_values`, `health_windows`; no GPS, no real ride,
no randomness) and writes the inputs and the expected outputs as C99 headers for the
vehicle-rt-core host tests:

```bash
uv run vehicle-server golden --out <vehicle-rt-core>/tests/host/vectors   # also python -m vehicle_server.derived.golden
```

- Defs version: the headers record the defs version they were generated from (v0.36.0 now).
  The expected outputs use that version's derived `stale_after_ms` (the age limit of a
  derived input; a DID input uses the DID's own limit, D-070), which changed in v0.14.0, so rt-core's derived-module test needs a
  defs pin with the same derived table (v0.14.0 or later); against v0.13.0 the torque and
  power rows would differ. The indices are the same in v0.13.0.
- Location in rt-core: `tests/host/vectors/` (`derived_vectors.h` types + one
  `derived_<scenario>.h` per scenario). The headers are committed there; rt-core never
  depends on this repo, the host tests read no files and parse no strings. The headers use
  `VEHICLE_CL250_IDX_<NAME>` / `VEHICLE_CL250_DERIVED_<NAME>` of the generated defs code.
- Selection rule: class A, a formula in `FORMULAS`, `ready_rt_core` true, no `sensor.*`
  input (a GPS name is asserted never to be an input). Point and series signals have every
  output row; `stop_event` has one row per event at the event time (value = duration, s).
  Inputs are only the DIDs of those signals (plus `BATTERY_VOLTAGE`) at their own
  `poll_period_ms`, quantised to the DID's raw grid and float32. Invalid rows carry `valid =
  false`, a flag and value `0.0f`. The command fails if a selected signal is never valid.
- Tolerance: `abs_tol` = the defs `resolution` / 2 per signal (`derived_<scenario>_tol[]`).
- Drift check: `tests/golden/MANIFEST.sha256` lists the content-sha256 of every file (the
  hash in the banner covers the body after it, so it does not change with the server commit)
  and the defs version. `tests/test_golden.py` regenerates and compares; after a formula or
  defs-pin change, rerun the command above, commit the headers in rt-core and the manifest here.

### Class-B (per-ride) golden vectors (C3 part 2a)

The same command also writes `derived_vectors_b.h` (types) and `derived_<scenario>_b.h` (one per
scenario, plus `derived_two_rides_b.h`) with the expected per-ride summaries of
`derived/summary.py`, `golden_b.py` holds the generator. Same banner / content-sha256 / manifest
as class A; tolerance = resolution / 2.

- Rows: `derived_vector_b_output_t { ride, signal (VEHICLE_CL250_DERIVED_*), element, valid, flag,
  value }`, `derived_vector_tol_t` per signal. `element` is always 0 (reserved).
- Ride = one D-075 stop epoch (D-087 item 2): the vector start opens the ride, its end closes it, so
  single-ride scenarios have no epoch input. Their inputs are those of `derived_<scenario>.h`.
- Rides table `derived_vector_ride_t { ride, start_ms, end_ms }` is the epoch-marker table: at
  `start_ms` the rt-core test opens a new epoch, at `end_ms` it ends the ride (ECU absent) and
  compares that ride's closed values. `two_rides` (accel_gears, then edge_values after an 8 s
  stretch without any input, longer than `ecu_absent_timeout_ms` = 3000 ms, asserted) carries its own
  inputs and each ride is evaluated from a fresh state.
- Selection: class B, a summary in the reference, `ready_rt_core` true, scalar, no `sensor.*` input.
  The D-079 health-window signals follow the same rule (17 selected: W1 5, W2 1, W3 6, W4 1, W5 4,
  listed above); their golden value is the closed per-ride value `summary.evaluate()` computes (the
  `/summary` path, same function) from the ride's first qualifying window, or a null `no_window` when
  no window opened (counts are 0). The window inputs are fed like any DID. The `health_windows`
  scenario (135 s, `derived_health_windows.h`) opens all five windows once, so every selected window
  signal is valid in at least one scenario (`tests/test_golden_b.py` asserts it); the other
  scenarios give the invalid (`no_window`) values.
- Skipped: binned multi-element signals (operating_point_time, ride_coolant/oil_time_at_temp: out of
  scope of 2a), signals with a `sensor.*` input (ride_distance_gps, ride_bus_off_count,
  ride_tester_rtt_max, ride_tester_step_gap_max), every class-B signal without a summary in the
  reference and the window signals the reference does not compute (`SKIP_HEALTH_WINDOW_NOT_IMPLEMENTED`:
  pump, crank electrical, vibration and the two cruise residuals). No GPS name appears in any file (asserted).

### Ride-summary records (D-098, C3 part 2b)

`src/vehicle_server/ride_record.py` is the raw encoder (and decoder) of the ride-summary record
DIDs 0xFD40-0xFD4E (0xFD42 not served in v1). The layout comes from the defs codegen
(`vehicle_defs.uds.RIDE_RECORDS`, the same run that writes rt-core's `platform_uds_ride_fields[]`):
4-byte header (layout version, big-endian stop-epoch counter of the closed ride, bit 0
`RIDE_CLOSED`), then big-endian unsigned fields `raw = round_half_even((value - range_min) /
resolution)`, computed in float32 like rt-core's writer (`lrintf`, never `roundf`). The all-ones
value of a field is NOT_AVAILABLE: missing, not finite, or a rounded raw value outside
`0..raw_max` (never clamped). With no ride closed every field is NOT_AVAILABLE.

The golden command also writes `derived_ride_records.h` (`derived/golden_records.py`):

- `derived_ride_field_vectors[]`: per row of `platform_uds_ride_fields[]` (order checked against
  the generated `platform_uds.c`) the raw value of range_min, the largest valid value, one
  resolution above and below the range, a missing value and the exact float32 ties 2.5 -> 2 and
  3.5 -> 4 where they exist. Tests the generic writer alone.
- `derived_no_ride_records[]`: every served record before any ride closed (counter 0).
- `derived_<scenario>_ride_records[]`: per ride of each class-B scenario, the encoding of the
  expected closed values of `derived_<scenario>_b.h` (other fields NOT_AVAILABLE), counter =
  ride + 1 (the epoch counter the ride test drives). Exact when the writer is fed those values;
  end to end a field may differ by one raw step (value tolerance resolution / 2).

## Development

```bash
uv run pytest              # tests, including tests/fixtures/{v2,v3,v4,v4_gps,v4_vsig}_session
uv run ruff check .
uv run ruff format --check .
uv run python tests/make_fixtures.py   # regenerate the committed fixtures
```

Fixtures are generated from the schema itself (`ble_schema.pack_fields`), not
hand-written byte offsets; regenerate and commit them if the fixture
scenarios need to change.

## License

MIT, see `LICENSE` (D-036).
