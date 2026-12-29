"""Command-line entry point: `vehicle-server <command>` (import, serve, report, bringup, list,
derive, golden, export, ride-log, marks, app-release, mqtt-render, vehicle, user, notify, secret,
chat-eval)."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from vehicle_server import accounts, app_releases, bringup, index, notifications, report
from vehicle_server.config import load_settings
from vehicle_server.ingest import (
    InvalidSessionError,
    SessionConflictError,
    ingest_path,
    rederive_session,
)

EXIT_OK_OR_WARN = 0
EXIT_FAIL_OR_ERROR = 1
EXIT_CONFLICT = 2

# `vehicle-server bringup`: exit code per gate verdict (an unknown session is EXIT_FAIL_OR_ERROR).
BRINGUP_EXIT = {"pass": 0, "fail": 1, "incomplete": 2}


def _print_eval_summary(suite: str, scores: dict[str, Any]) -> None:
    coverage = scores["fact_coverage"]
    print(
        f"[{suite}] {scores['questions']} questions: tool accuracy {scores['tool_accuracy']:.0%}, "
        f"fact coverage {'n/a' if coverage is None else format(coverage, '.0%')}, "
        f"forbidden answers {scores['answers_with_forbidden']}, "
        f"p50 {scores['latency_p50_ms']} ms, p95 {scores['latency_p95_ms']} ms"
    )
    cite = scores.get("citation")
    if isinstance(cite, dict) and cite["answerable"]:
        print(
            f"[{suite}] citations: recall@1 {cite['recall_at_1']:.0%}, "
            f"recall@3 {cite['recall_at_3']:.0%}, MRR {cite['mrr']:.3f}, "
            f"false {cite['false_citations']}/{cite['out_of_library']}"
        )


def _cmd_chat_eval(args: argparse.Namespace) -> int:
    """Post the dev and/or external question set to a running /chat and write scored JSON."""
    import httpx

    from vehicle_server.chat.eval import report, runner, spec

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    only = frozenset(args.only.split(",")) if args.only else None
    if not args.spec and (args.locales_dir or args.include_dev):
        print("--locales-dir and --include-dev need --spec", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    suites: list[spec.QuestionSet] = []
    try:
        if not args.spec or args.include_dev:
            suites.append(spec.load(args.locale))
        if args.spec:
            spec_path = Path(args.spec)
            locales_dir = (
                Path(args.locales_dir) if args.locales_dir else spec_path.parent / "locales"
            )
            suites.append(
                spec.load_external(args.locale, spec_path, locales_dir, suite=args.suite_name)
            )
    except ValueError as exc:
        print(f"chat-eval: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    known = {name for s in suites for i in s.items for name in (i.id, i.conversation)}
    unknown = sorted((only or frozenset()) - known)
    if unknown:
        print(f"chat-eval: unknown question id(s) in --only: {', '.join(unknown)}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    from vehicle_server.chat.eval import stats

    repeats: list[dict[str, Any]] = []
    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        for _ in range(max(1, args.seeds)):
            if len(suites) == 1:
                repeats.append(runner.run(client, suites[0], token, only=only))
            else:
                repeats.append(runner.run_suites(client, suites, token, only=only))
    payload = repeats[0]
    runs_by_suite = [stats.suite_runs(p) for p in repeats]
    intervals = {
        name: stats.summarize([r[name] for r in runs_by_suite]) for name in runs_by_suite[0]
    }
    payload["intervals"] = intervals
    errors = sum(int(run["scores"]["errors"]) for runs in runs_by_suite for run in runs.values())
    for name, suite_run in stats.suite_runs(payload).items():
        _print_eval_summary(name, suite_run["scores"])
        low, high = intervals[name]["metrics"]["tool_accuracy"]["ci95"]
        print(f"[{name}] tool accuracy 95% CI {low:.0%}-{high:.0%} over {len(repeats)} run(s)")
    if len(suites) == 1:
        md_text = report.markdown(payload, args.title) if args.summary_md else None
    else:
        md_text = report.markdown_suites(payload, args.title) if args.summary_md else None
    Path(args.out).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.summary_md and md_text is not None:
        Path(args.summary_md).write_text(md_text, encoding="utf-8")
    if errors:
        print(f"chat-eval: {errors} request error(s) over {len(repeats)} run(s)", file=sys.stderr)
    return EXIT_OK_OR_WARN if errors == 0 else EXIT_FAIL_OR_ERROR


def _cmd_general_eval(args: argparse.Namespace) -> int:
    """Guard pass rate of the local model on the general-question set, or a label summary."""
    from vehicle_server.chat.eval import general

    if args.summarize:
        scores = general.summarize(general.load_results(Path(args.summarize)))
        print(json.dumps(scores, indent=1))
        return EXIT_OK_OR_WARN
    from vehicle_server.chat import offline_general
    from vehicle_server.chat.providers.factory import build_local_provider

    settings = load_settings()
    try:
        config = offline_general.GuardConfig.parse(
            settings.chat_offline_general_max_chars, settings.chat_offline_general_checks
        )
    except ValueError as exc:
        print(f"general-eval: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    provider = build_local_provider(settings)
    payload = general.run_sync(provider, config)
    Path(args.out).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for locale, row in payload["scores"].items():
        print(
            f"[{locale}] guard passed {row['guard_passed']}/{row['questions']}, "
            f"rejected by {row['rejected_by']}; correctness: label `correct` in {args.out}, "
            f"then run with --summarize"
        )
    return EXIT_OK_OR_WARN


def _cmd_import(args: argparse.Namespace) -> int:
    settings = load_settings()
    source = Path(args.path).resolve()
    try:
        result = ingest_path(source, settings, device_id=args.device_id)
    except InvalidSessionError as exc:
        print(f"error: invalid session: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    except SessionConflictError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFLICT

    print(report.render_text(result.report), end="")
    return EXIT_OK_OR_WARN if result.report["status"] in ("ok", "warn") else EXIT_FAIL_OR_ERROR


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "vehicle_server.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        ws_max_size=64 * 1024,  # a live hello is ~100 bytes; refuse big frames (audit A-11)
    )
    return 0


def _cmd_mqtt_render(args: argparse.Namespace) -> int:
    from vehicle_server.mqtt_auth import MqttAuthError, write_broker_files

    settings = load_settings()
    try:
        passwd, acl = write_broker_files(
            Path(args.out), settings.api_token, settings.device_tokens, settings.reader_ids
        )
    except MqttAuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    print(f"wrote {passwd} and {acl} (mode 0600)")
    return EXIT_OK_OR_WARN


def _cmd_report(args: argparse.Namespace) -> int:
    settings = load_settings()
    report_path = settings.sessions_dir / args.session_id / "report.json"
    if not report_path.is_file():
        print(f"error: unknown session: {args.session_id}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR

    report_dict = json.loads(report_path.read_text())
    if args.format == "text":
        print(report.render_text(report_dict), end="")
    else:
        print(json.dumps(report_dict, indent=2))
    return EXIT_OK_OR_WARN if report_dict["status"] in ("ok", "warn") else EXIT_FAIL_OR_ERROR


def _cmd_bringup(args: argparse.Namespace) -> int:
    settings = load_settings()
    session_dir = settings.sessions_dir / args.session_id
    report_path = session_dir / "report.json"
    if not report_path.is_file():
        print(f"error: unknown session: {args.session_id}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR

    result = bringup.check_gate(
        args.gate, json.loads(report_path.read_text()), bringup.load_inputs(session_dir)
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(bringup.format_text(result), end="")
    return BRINGUP_EXIT[result.verdict]


def _cmd_list(_args: argparse.Namespace) -> int:
    settings = load_settings()
    for row in index.list_sessions(settings.index_db_path):
        print(
            f"{row.session_id}  status={row.status}  packets={row.packet_count}  "
            f"loss={row.loss_percent:.2f}%  imu={'yes' if row.has_imu else 'no'}  "
            f"gps={'yes' if row.has_gps else 'no'}  "
            f"signals={'yes' if row.has_vehicle_signals else 'no'}  "
            f"derived={'yes' if row.has_derived else 'no'}"
        )
    return EXIT_OK_OR_WARN


def _cmd_app_release(args: argparse.Namespace) -> int:
    settings = load_settings()
    if args.app_release_command == "list":
        for rec in app_releases.list_releases(settings.index_db_path):
            print(
                f"{rec['version_code']}  {rec['version_name']}  size={rec['size']}  "
                f"sha256={rec['sha256']}  uploaded={rec['uploaded_utc']}"
            )
        return EXIT_OK_OR_WARN
    source = Path(args.apk).resolve()
    if not source.is_file():
        print(f"error: not a file: {source}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    try:
        meta = app_releases.parse_meta(args.version_code, args.version_name, args.notes)
        record, created = app_releases.add_release_file(
            settings.app_releases_dir,
            settings.index_db_path,
            settings.max_apk_bytes,
            source,
            meta,
        )
    except (app_releases.ReleaseInputError, app_releases.ReleaseTooLargeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    except app_releases.ReleaseConflictError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFLICT
    print(f"{'added' if created else 'already stored'}: {json.dumps(record, sort_keys=True)}")
    return EXIT_OK_OR_WARN


def _cmd_derive(args: argparse.Namespace) -> int:
    settings = load_settings()
    if args.all:
        session_ids = [row.session_id for row in index.list_sessions(settings.index_db_path)]
    else:
        session_ids = [args.session_id]

    exit_code = EXIT_OK_OR_WARN
    for session_id in session_ids:
        try:
            block, summary_block = rederive_session(settings, session_id)
        except FileNotFoundError:
            print(f"error: unknown session: {session_id}", file=sys.stderr)
            exit_code = EXIT_FAIL_OR_ERROR
            continue
        if "error" in block:
            print(f"{session_id}  derived error: {block['error']}", file=sys.stderr)
            exit_code = EXIT_FAIL_OR_ERROR
            continue
        if "error" in summary_block:
            print(f"{session_id}  derived summary error: {summary_block['error']}", file=sys.stderr)
            exit_code = EXIT_FAIL_OR_ERROR
        summary = ", ".join(f"{n} {status}" for status, n in sorted(block["summary"].items()))
        print(f"{session_id}  derived rows={block['rows']} valid={block['valid_rows']}  {summary}")
        if "error" not in summary_block:
            counts = ", ".join(
                f"{n} {status}" for status, n in sorted(summary_block["summary"].items())
            )
            print(f"{session_id}  derived summary  {counts}")
    return exit_code


def _cmd_golden(args: argparse.Namespace) -> int:
    from vehicle_server.derived import golden

    return golden.run(args.out, args.manifest)


def _cmd_export(args: argparse.Namespace) -> int:
    try:
        from vehicle_server.mdf4 import export_mdf4
    except ModuleNotFoundError as exc:
        print(
            f"error: MDF4 export needs the mdf4 extra ({exc.name} is missing): "
            "uv sync --extra mdf4",
            file=sys.stderr,
        )
        return EXIT_FAIL_OR_ERROR

    settings = load_settings()
    session_dir = settings.sessions_dir / args.session_id
    try:
        output = export_mdf4(session_dir, include_position=args.include_position)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    print(output)
    return EXIT_OK_OR_WARN


def _accounts() -> accounts.AccountStore:
    return accounts.AccountStore(load_settings().auth_db_path)


def _cmd_vehicle(args: argparse.Namespace) -> int:
    store = _accounts()
    try:
        if args.vehicle_command == "add":
            vehicle_id, code = store.create_vehicle(args.name, tuple(args.device or ()))
            print(f"vehicle_id: {vehicle_id}")
            print(f"claim code: {code}  (valid 24 h, single use, shown only now)")
        elif args.vehicle_command == "bind":
            store.bind_device(args.vehicle_id, args.device_id)
            print(f"bound {args.device_id} to {args.vehicle_id}")
        elif args.vehicle_command == "claim-code":
            code = store.new_claim_code(args.vehicle_id)
            print(f"claim code: {code}  (valid 24 h, single use, shown only now)")
        else:
            for info in store.list_vehicles():
                devices = ",".join(info.devices) or "-"
                print(f"{info.vehicle_id}  {info.name}  devices={devices}  owners={info.owners}")
    except accounts.AccountError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    return EXIT_OK_OR_WARN


def _read_new_password() -> str:
    """Prompt twice on a terminal; one line from stdin otherwise. Never an argv value."""
    if sys.stdin.isatty():
        first = getpass.getpass("new password: ")
        if first != getpass.getpass("repeat: "):
            raise accounts.AccountError("passwords differ")
    else:
        first = sys.stdin.readline().rstrip("\r\n")
    if not 10 <= len(first) <= 128:
        raise accounts.AccountError("password must be 10..128 characters")
    return first


def _cmd_user(args: argparse.Namespace) -> int:
    store = _accounts()
    try:
        if args.user_command == "list":
            for user in store.list_users():
                state = "disabled" if user.disabled else "active"
                print(f"{user.username}  {state}  vehicles={user.vehicles}  {user.created_utc}")
        elif args.user_command == "set-llm":
            return _cmd_set_llm(args, store)
        elif args.user_command in ("disable", "enable"):
            store.set_disabled(args.username, args.user_command == "disable")
            print(f"{args.user_command}d {args.username}")
        else:
            store.set_password(args.username, _read_new_password())
            print(f"password of {args.username} replaced; its sessions are revoked")
    except accounts.AccountError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    return EXIT_OK_OR_WARN


def _read_api_key() -> str | None:
    """The provider key: prompted on a terminal, one stdin line otherwise. Never an argv value.

    An empty answer means "keep the stored key" (None).
    """
    if sys.stdin.isatty():
        line = getpass.getpass("API key (empty = keep the stored one): ")
    else:
        line = sys.stdin.readline().rstrip("\r\n")
    return line.strip() or None


def _cmd_set_llm(args: argparse.Namespace, store: accounts.AccountStore) -> int:
    """`user set-llm`: the documented way to set a key on a plain-http LAN server (D-124)."""
    from fastapi import HTTPException

    from vehicle_server import assistant_api, secretbox
    from vehicle_server.llm_settings import LlmSettingsStore

    settings = load_settings()
    try:
        box = secretbox.load_secretbox(settings.secret_key_file)
    except secretbox.SecretKeyError as exc:
        print(f"note: cloud providers are disabled ({exc})", file=sys.stderr)
        box = None
    body = assistant_api.ProviderIn(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=_read_api_key(),
        consent_cloud=args.consent,
        allow_position=args.allow_position,
    )
    try:
        saved = assistant_api.save_provider(
            LlmSettingsStore(store), box, args.username, body, secure=True
        )
    except HTTPException as exc:
        print(f"error: {exc.detail}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    hint = f" key=...{saved.key_hint}" if saved.key_hint else " key=none"
    print(f"{args.username}: provider={saved.provider} model={saved.model or '-'}{hint}")
    return EXIT_OK_OR_WARN


def _cmd_secret(args: argparse.Namespace) -> int:
    from vehicle_server import secretbox

    path = Path(args.file)
    try:
        secretbox.init_key_file(path)
    except (secretbox.SecretKeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    print(f"wrote a new master key to {path} (mode 0600); set VEHICLE_SECRET_KEY_FILE={path}")
    print("Back it up: without it the stored provider keys cannot be decrypted.")
    return EXIT_OK_OR_WARN


def _device_id(value: str) -> str:
    if not accounts.DEVICE_ID_RE.match(value) or value == "operator":
        raise argparse.ArgumentTypeError("invalid device id (letters, digits, . _ -)")
    return value


def _cmd_notify(args: argparse.Namespace) -> int:
    settings = load_settings()
    if args.all:
        session_ids = [row.session_id for row in index.list_sessions(settings.index_db_path)]
        session_ids.reverse()  # oldest first
    else:
        session_ids = [args.session_id]
    exit_code = EXIT_OK_OR_WARN
    for session_id in session_ids:
        try:
            count = notifications.generate_for_session(settings, session_id)
        except FileNotFoundError:
            print(f"error: unknown session: {session_id}", file=sys.stderr)
            exit_code = EXIT_FAIL_OR_ERROR
            continue
        print(f"{session_id}  notifications={count}")
    return exit_code


def _cmd_alerts(args: argparse.Namespace) -> int:
    from vehicle_server.alerts import replay

    settings = load_settings()
    if args.all:
        session_ids = [row.session_id for row in index.list_sessions(settings.index_db_path)]
        session_ids.reverse()  # oldest first
    else:
        session_ids = [args.session_id]
    exit_code = EXIT_OK_OR_WARN
    for session_id in session_ids:
        try:
            result = replay.replay_session(settings, session_id, store=not args.dry_run)
        except FileNotFoundError:
            print(f"error: unknown session: {session_id}", file=sys.stderr)
            exit_code = EXIT_FAIL_OR_ERROR
            continue
        print(
            f"{session_id}  alerts={len(result.alerts)} stored={result.stored} "
            f"already_live={result.skipped_live}"
        )
        for event in result.events:
            print("  " + replay.describe(event))
    return exit_code


def _add_account_parsers(subparsers: Any) -> None:
    vehicle_parser = subparsers.add_parser("vehicle", help="vehicles and claim codes (D-122)")
    vehicle_sub = vehicle_parser.add_subparsers(dest="vehicle_command", required=True)
    add = vehicle_sub.add_parser("add", help="create a vehicle, print its id and a claim code")
    add.add_argument("--name", required=True)
    add.add_argument("--device", action="append", metavar="ID", help="bind a device id (repeat)")
    bind = vehicle_sub.add_parser("bind", help="bind a device id to a vehicle")
    bind.add_argument("vehicle_id")
    bind.add_argument("device_id")
    code = vehicle_sub.add_parser("claim-code", help="issue a new claim code")
    code.add_argument("vehicle_id")
    vehicle_sub.add_parser("list", help="list vehicles")
    vehicle_parser.set_defaults(func=_cmd_vehicle)

    user_parser = subparsers.add_parser("user", help="user accounts (D-122)")
    user_sub = user_parser.add_subparsers(dest="user_command", required=True)
    user_sub.add_parser("list", help="list users")
    for name in ("disable", "enable", "reset-password"):
        sub = user_sub.add_parser(name)
        sub.add_argument("username")
    set_llm = user_sub.add_parser(
        "set-llm", help="set the assistant provider of a user; the API key is read from stdin"
    )
    set_llm.add_argument("username")
    set_llm.add_argument("--provider", required=True, metavar="ID")
    set_llm.add_argument("--model")
    set_llm.add_argument("--base-url", dest="base_url")
    set_llm.add_argument("--consent", action="store_true", help="consent to a cloud provider")
    set_llm.add_argument("--allow-position", action="store_true", help="allow position tools")
    user_parser.set_defaults(func=_cmd_user)

    secret_parser = subparsers.add_parser("secret", help="master key of the stored API keys")
    secret_sub = secret_parser.add_subparsers(dest="secret_command", required=True)
    init = secret_sub.add_parser("init", help="create a new 0600 master key file")
    init.add_argument("--file", required=True, metavar="PATH")
    secret_parser.set_defaults(func=_cmd_secret)


def _cmd_marks(args: argparse.Namespace) -> int:
    from vehicle_server import marks_export

    settings = load_settings()
    out_path = Path(args.out)
    try:
        summary = marks_export.export_marks(
            settings,
            out_path,
            owner=args.owner,
            from_date=args.from_date,
            to_date=args.to_date,
            include_notes=args.include_notes,
        )
    except marks_export.MarksExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    if summary.outside_window > 0:
        print(
            f"skipped {summary.outside_window} mark(s) outside every stored session window",
            file=sys.stderr,
        )
    for warning in summary.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if summary.unmapped_marks > 0:
        print(
            f"exported {summary.exported} mark(s) to {out_path} "
            f"({summary.unmapped_marks} without device_time_ms across "
            f"{summary.unmapped_sessions} session(s))"
        )
    else:
        print(f"exported {summary.exported} mark(s) to {out_path}")
    return EXIT_OK_OR_WARN


def _add_marks_parser(subparsers: Any) -> None:
    marks_parser = subparsers.add_parser("marks", help="ride event marks tools (D-133, proposed)")
    marks_sub = marks_parser.add_subparsers(dest="marks_command", required=True)
    export_cmd = marks_sub.add_parser(
        "export", help="export marks inside stored session windows as JSONL (proposed)"
    )
    export_cmd.add_argument("--out", required=True, metavar="FILE.JSONL", help="output JSONL path")
    export_cmd.add_argument(
        "--owner", default=None, metavar="PRINCIPAL", help="filter marks to one owner principal"
    )
    export_cmd.add_argument(
        "--from",
        dest="from_date",
        default=None,
        metavar="DATE",
        help="inclusive lower UTC date or ISO-8601 timestamp bound on mark t_utc",
    )
    export_cmd.add_argument(
        "--to",
        dest="to_date",
        default=None,
        metavar="DATE",
        help="inclusive upper UTC date or ISO-8601 timestamp bound on mark t_utc",
    )
    export_cmd.add_argument(
        "--include-notes",
        action="store_true",
        help="include rider note text (omitted by default; notes may hold personal text)",
    )
    marks_parser.set_defaults(func=_cmd_marks)


def _cmd_ride_log(args: argparse.Namespace) -> int:
    from vehicle_server import ride_log

    try:
        path, report = ride_log.convert(Path(args.file), Path(args.out), force=args.force)
    except (OSError, ride_log.RideLogError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAIL_OR_ERROR
    if not report["derived_names_known"]:
        print(
            "warning: the log was written with other vehicle-defs tables: "
            "derived signals keep their index and have no name",
            file=sys.stderr,
        )
    lost = {
        key: report[key]
        for key in ("bad_blocks", "missing_blocks", "dropped_records", "malformed_records")
        if report[key]
    }
    if lost:
        print(f"warning: data is missing from the log: {lost}", file=sys.stderr)
    print(f"{path}: {sum(report['records'].values())} rows, {report['duration_ms']} ms")
    return EXIT_OK_OR_WARN


def _add_ride_log_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("ride-log", help="binary ride logs of rt-core (D-154)")
    sub = parser.add_subparsers(dest="ride_log_command", required=True)
    convert = sub.add_parser("convert", help="convert one .rlg file to Parquet and a JSON report")
    convert.add_argument("file", help="session file from the rt-core microSD card")
    convert.add_argument("--out", required=True, metavar="DIR", help="output directory")
    convert.add_argument("--force", action="store_true", help="replace existing output files")
    parser.set_defaults(func=_cmd_ride_log)


def _add_alerts_parser(subparsers: Any) -> None:
    alerts_parser = subparsers.add_parser("alerts", help="in-ride alert rules (D-129)")
    alerts_sub = alerts_parser.add_subparsers(dest="alerts_command", required=True)
    replay_parser = alerts_sub.add_parser(
        "replay", help="re-run the alert rules over stored sessions and store anomaly notifications"
    )
    replay_parser.add_argument("session_id", nargs="?")
    replay_parser.add_argument("--all", action="store_true", help="every stored session")
    replay_parser.add_argument(
        "--dry-run", action="store_true", help="print the events, store nothing"
    )
    alerts_parser.set_defaults(func=_cmd_alerts)


def _add_app_release_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("app-release", help="phone app releases (D-153, PROVISIONAL)")
    sub = parser.add_subparsers(dest="app_release_command", required=True)
    add = sub.add_parser("add", help="store an Android APK as a release (no HTTP)")
    add.add_argument("apk", help="path to the .apk")
    add.add_argument("--version-code", required=True, help="integer versionCode (> 0)")
    add.add_argument("--version-name", required=True, help="versionName, 1..64 characters")
    add.add_argument("--notes", default=None, help="release notes, at most 2000 characters")
    sub.add_parser("list", help="list stored releases, newest first")
    parser.set_defaults(func=_cmd_app_release)


def _add_general_eval_parser(subparsers: Any) -> None:
    general_parser = subparsers.add_parser(
        "general-eval",
        help="guard pass rate of the local model on general questions (D-149); correctness "
        "is a manual label",
    )
    general_parser.add_argument("--out", default="general-eval.json", help="results + label file")
    general_parser.add_argument(
        "--summarize", default=None, help="summarize a results file after hand-labelling `correct`"
    )
    general_parser.set_defaults(func=_cmd_general_eval)


def _add_late_parsers(subparsers: Any) -> None:
    _add_general_eval_parser(subparsers)
    _add_account_parsers(subparsers)
    _add_ride_log_parser(subparsers)


def _add_eval_suite_options(eval_parser: argparse.ArgumentParser) -> None:
    """The held-out suite, repeat and timeout options of `chat-eval`."""
    eval_parser.add_argument(
        "--spec",
        default=None,
        help="optional external spec.json path (e.g. vehicle-ml held-out set)",
    )
    eval_parser.add_argument(
        "--locales-dir",
        default=None,
        help="directory holding <locale>.json for --spec (defaults to <spec-dir>/locales)",
    )
    eval_parser.add_argument(
        "--suite-name",
        default="heldout",
        help="label for the external suite in reports (default: heldout)",
    )
    eval_parser.add_argument(
        "--include-dev",
        action="store_true",
        help="with --spec, run the built-in dev suite too and report each suite separately",
    )
    eval_parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="repeat every suite this many times (T78: 3 for a live model; a deterministic "
        "path repeats identically); intervals pool the runs",
    )
    eval_parser.add_argument("--timeout", type=float, default=120.0, help="seconds per question")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vehicle-server")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="ingest a session folder or zip")
    import_parser.add_argument("path", help="path to a session folder or .zip file")
    import_parser.add_argument(
        "--device-id",
        type=_device_id,
        default=None,
        help="record this device id like an upload would (so an account owning it can read it)",
    )
    import_parser.set_defaults(func=_cmd_import)

    notify_parser = subparsers.add_parser("notify", help="rider notifications (D-123)")
    notify_sub = notify_parser.add_subparsers(dest="notify_command", required=True)
    rebuild = notify_sub.add_parser("rebuild", help="regenerate the notifications of sessions")
    rebuild.add_argument("session_id", nargs="?")
    rebuild.add_argument("--all", action="store_true", help="every stored session")
    notify_parser.set_defaults(func=_cmd_notify)

    _add_alerts_parser(subparsers)
    _add_marks_parser(subparsers)
    _add_app_release_parser(subparsers)

    serve_parser = subparsers.add_parser("serve", help="run the HTTP API (uvicorn)")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(func=_cmd_serve)

    mqtt_parser = subparsers.add_parser(
        "mqtt-render",
        help="render the Mosquitto passwd.plain + acl from the tokens (D-109)",
    )
    mqtt_parser.add_argument("--out", default="deploy/mosquitto", help="output directory")
    mqtt_parser.set_defaults(func=_cmd_mqtt_render)

    report_parser = subparsers.add_parser("report", help="print a session's report")
    report_parser.add_argument("session_id")
    report_parser.add_argument("--format", choices=["json", "text"], default="text")
    report_parser.set_defaults(func=_cmd_report)

    bringup_parser = subparsers.add_parser(
        "bringup", help="check a session against bring-up gate B0, V0 or V1"
    )
    bringup_parser.add_argument("session_id")
    bringup_parser.add_argument("--gate", required=True, type=str.upper, choices=bringup.GATES)
    bringup_parser.add_argument("--json", action="store_true", help="print the JSON result")
    bringup_parser.set_defaults(func=_cmd_bringup)

    list_parser = subparsers.add_parser("list", help="list ingested sessions")
    list_parser.set_defaults(func=_cmd_list)

    derive_parser = subparsers.add_parser(
        "derive", help="recompute the derived signals of stored sessions (D-070)"
    )
    derive_parser.add_argument("session_id", nargs="?", help="a stored session id")
    derive_parser.add_argument("--all", action="store_true", help="every stored session")
    derive_parser.set_defaults(func=_cmd_derive)

    golden_parser = subparsers.add_parser(
        "golden", help="write the golden C vectors for the rt-core host tests (D-070)"
    )
    from vehicle_server.derived import golden

    golden.add_arguments(golden_parser)
    golden_parser.set_defaults(func=_cmd_golden)

    export_parser = subparsers.add_parser(
        "export", help="write a session's MDF4 archive next to its parquet files"
    )
    export_parser.add_argument("session_id")
    export_parser.add_argument(
        "--include-position",
        action="store_true",
        help="include GPS position columns (off by default, D-076)",
    )
    export_parser.set_defaults(func=_cmd_export)

    eval_parser = subparsers.add_parser(
        "chat-eval", help="score the rider assistant's /chat on a fixed question set (T41)"
    )
    eval_parser.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
    eval_parser.add_argument("--token-file", required=True, help="file holding a user token")
    eval_parser.add_argument("--locale", choices=("en", "tr"), default="en")
    eval_parser.add_argument("--out", required=True, help="results JSON (holds the raw answers)")
    eval_parser.add_argument("--summary-md", default=None, help="aggregate-only markdown summary")
    eval_parser.add_argument("--title", default="Chat evaluation", help="summary heading")
    eval_parser.add_argument("--only", default=None, help="comma-separated question ids")
    _add_eval_suite_options(eval_parser)
    eval_parser.set_defaults(func=_cmd_chat_eval)

    _add_late_parsers(subparsers)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "derive" and bool(args.all) == bool(args.session_id):
        parser.error("derive needs exactly one of <session_id> or --all")
    if args.command == "notify" and bool(args.all) == bool(args.session_id):
        parser.error("notify rebuild needs exactly one of <session_id> or --all")
    if args.command == "alerts" and bool(args.all) == bool(args.session_id):
        parser.error("alerts replay needs exactly one of <session_id> or --all")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
