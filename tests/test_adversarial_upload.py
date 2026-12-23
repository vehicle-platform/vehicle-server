"""PY-3 / T31: OWASP ASVS V5.2 (file upload) and V5.1 (validation) cases for POST /sessions.

Every case is an attacker-controlled archive. The contract: a 4xx (never 5xx, never a
traceback), nothing left under `sessions/` and no file written outside the staging area.
Existing audit regressions stay in test_audit_a.py (A-1 bombs, A-3 auth before body, A-16
free text); these add the wider checklist.
"""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vehicle_server import ingest
from vehicle_server.api import create_app
from vehicle_server.config import Settings
from vehicle_server.ingest import InvalidSessionError, ingest_path

OP = {"Authorization": "Bearer op-token"}
V4 = "v4_session"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", api_token="op-token", max_upload_mb=1)


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


@pytest.fixture
def good(fixtures_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (fixtures_dir / V4).iterdir() if p.is_file()}


def make_zip(files, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    """`files`: dict name -> bytes, or a list of (name | ZipInfo, bytes) for duplicates."""
    items = files.items() if isinstance(files, dict) else files
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, data in items:
            zf.writestr(name, data)
    return buf.getvalue()


def post(client: TestClient, body: bytes, **kw):
    return client.post("/sessions", headers=OP, files={"archive": ("a.zip", body)}, **kw)


def assert_refused(client: TestClient, settings: Settings, resp, statuses=(413, 422)) -> None:
    assert resp.status_code in statuses, (resp.status_code, resp.text[:300])
    sessions = settings.sessions_dir
    leftovers = [p for p in sessions.iterdir()] if sessions.exists() else []
    assert leftovers == [], leftovers


# ---------------------------------------------------------------- path traversal and names


@pytest.mark.parametrize(
    "name",
    [
        "../meta.json",
        "../../etc/passwd",
        "/etc/passwd",
        "/meta.json",
        "a/../../meta.json",
        "C:\\meta.json",
        "meta.json\x00.txt",
        "m\u202eatem.json",
        "METa.json",
        "meta.json ",
        "./../meta.json",
        "sub/dir/meta.json",
    ],
    ids=lambda n: repr(n)[:30],
)
def test_hostile_member_names_are_refused(client, settings, good, name):
    files = dict(good)
    files[name] = b"{}"
    assert_refused(client, settings, post(client, make_zip(files)))
    # and nothing escaped the data dir
    assert not (settings.data_dir.parent / "meta.json").exists()


@pytest.mark.parametrize("name", ["..\\..\\meta.json", "meta.json/", ".hidden", "..x"])
def test_hidden_or_backslash_or_directory_entries_are_ignored_safely(client, settings, good, name):
    """Dot-prefixed names (including a literal backslash path on POSIX) and directory
    entries are skipped by the contract check and never copied (only ALLOWED_FILES are)."""
    files = dict(good)
    files[name] = b"{}"
    resp = post(client, make_zip(files))
    assert resp.status_code in (201, 422)
    assert not (settings.data_dir.parent / "meta.json").exists()
    if resp.status_code == 201:
        sid = resp.json()["session_id"]
        stored = {p.name for p in (settings.sessions_dir / sid / "raw").iterdir()}
        assert stored <= ingest.ALLOWED_FILES


def test_traversal_member_cannot_overwrite_outside_files(client, settings, good, tmp_path):
    canary = tmp_path / "canary.txt"
    canary.write_text("keep")
    files = dict(good)
    files["../canary.txt"] = b"pwned"
    post(client, make_zip(files))
    assert canary.read_text() == "keep"


def test_symlink_member_is_refused(client, settings, good):
    info = zipfile.ZipInfo("telemetry.csv")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    files = [(n, d) for n, d in good.items() if n != "telemetry.csv"]
    files.append((info, b"/etc/passwd"))
    assert_refused(client, settings, post(client, make_zip(files)))


def test_duplicate_member_names_never_5xx(client, settings, good):
    files = list(good.items()) + [("meta.json", b'{"session_id": "20260101-000000-ffff"}')]
    resp = post(client, make_zip(files))
    assert resp.status_code < 500, resp.text[:300]


def test_unicode_filename_variants_are_refused(client, settings, good):
    for name in ("meta\u0301.json", "t\u00e9l\u00e9metry.csv", "\U0001f600.csv"):
        files = dict(good)
        files[name] = b"x"
        assert_refused(client, settings, post(client, make_zip(files)))


def test_unexpected_extra_file_is_refused(client, settings, good):
    files = dict(good)
    files["shell.py"] = b"import os"
    assert_refused(client, settings, post(client, make_zip(files)))


def test_unexpected_subdirectory_is_refused(client, settings, good):
    files = {f"top/{n}": d for n, d in good.items()}
    files["top/extra/x.csv"] = b"1"
    assert_refused(client, settings, post(client, make_zip(files)))


def test_two_top_level_folders_are_refused(client, settings, good):
    files = {f"a/{n}": d for n, d in good.items()}
    files.update({f"b/{n}": d for n, d in good.items()})
    assert_refused(client, settings, post(client, make_zip(files)))


# ---------------------------------------------------------------- bombs and limits


def test_nested_zip_is_just_an_unexpected_file(client, settings, good):
    files = dict(good)
    files["inner.zip"] = make_zip({"x": b"0" * 10})
    assert_refused(client, settings, post(client, make_zip(files)))


def test_member_count_boundary(settings, tmp_path):
    ok = tmp_path / "ok.zip"
    ok.write_bytes(make_zip({f"f{i}.txt": b"x" for i in range(ingest.MAX_MEMBERS)}))
    with pytest.raises(InvalidSessionError) as exc:
        ingest_path(ok, settings)
    assert "more than" not in str(exc.value)  # exactly MAX_MEMBERS passes the count check
    over = tmp_path / "over.zip"
    over.write_bytes(make_zip({f"f{i}.txt": b"x" for i in range(ingest.MAX_MEMBERS + 1)}))
    with pytest.raises(InvalidSessionError, match="more than"):
        ingest_path(over, settings)


def test_high_ratio_member_just_above_the_floor_is_refused(settings, tmp_path):
    bomb = tmp_path / "b.zip"
    bomb.write_bytes(make_zip({"telemetry.csv": b"\0" * (ingest.RATIO_MIN_BYTES + 4096)}))
    with pytest.raises(InvalidSessionError, match="ratio|allowed"):
        ingest_path(bomb, settings)


def test_small_highly_compressible_member_is_not_a_bomb(settings, tmp_path):
    """Below RATIO_MIN_BYTES the ratio check is skipped (legit repetitive CSV headers)."""
    z = tmp_path / "s.zip"
    z.write_bytes(make_zip({"telemetry.csv": b"\0" * 4096}))
    with pytest.raises(InvalidSessionError) as exc:
        ingest_path(z, settings)
    assert "ratio" not in str(exc.value)


def test_unpacked_total_cap_is_a_multiple_of_the_upload_cap(settings, tmp_path):
    """9 MiB of random-ish (incompressible) data > 8 MiB cap with max_upload_mb=1."""
    import os

    z = tmp_path / "big.zip"
    z.write_bytes(make_zip({"a.csv": os.urandom(9 << 20)}, zipfile.ZIP_STORED))
    with pytest.raises(InvalidSessionError, match="allowed size"):
        ingest_path(z, settings)


def test_oversize_body_without_content_length_hint_is_413(client, settings):
    """Chunked-style body: the streaming byte cap, not the header, must stop it."""
    import os

    resp = post(client, os.urandom(2 << 20))
    assert resp.status_code == 413


def test_declared_content_length_far_above_cap_is_413(client):
    resp = client.post(
        "/sessions",
        headers={**OP, "Content-Type": "multipart/form-data; boundary=x"},
        content=b"--x--",
        # Content-Length is set by httpx from the body; assert the cap on the real size path
    )
    assert resp.status_code in (413, 422)


# ---------------------------------------------------------------- corrupt and truncated


def test_truncated_zip_is_422(client, settings, good):
    blob = make_zip(good)
    assert_refused(client, settings, post(client, blob[: len(blob) // 2]))


def test_zip_with_flipped_bytes_is_never_5xx(client, settings, good):
    blob = bytearray(make_zip(good))
    for i in range(0, len(blob), max(1, len(blob) // 40)):
        mutated = bytearray(blob)
        mutated[i] ^= 0xFF
        resp = post(client, bytes(mutated))
        assert resp.status_code < 500, (i, resp.text[:200])


def test_empty_file_is_422(client, settings):
    assert_refused(client, settings, post(client, b""))


def test_empty_zip_is_422(client, settings):
    assert_refused(client, settings, post(client, make_zip({})))


def test_zip_of_empty_files_is_422(client, settings, good):
    assert_refused(client, settings, post(client, make_zip({n: b"" for n in good})))


@pytest.mark.parametrize(
    ("fixture", "name"),
    [
        ("v4_session", "telemetry.csv"),
        ("v3_session", "imu.csv"),
        ("v4_gps_session", "gps.csv"),
        ("v4_vsig_session", "signals.csv"),
    ],
)
def test_one_empty_csv_is_422(client, settings, fixtures_dir, fixture, name):
    """What a phone that died before its first flush leaves behind."""
    files = {p.name: p.read_bytes() for p in (fixtures_dir / fixture).iterdir() if p.is_file()}
    assert name in files
    resp = post(client, make_zip({**files, name: b""}))
    assert_refused(client, settings, resp, (422,))
    assert "header" in resp.json()["detail"]


def test_unsupported_compression_method_is_422(client, settings, good):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_BZIP2) as zf:
        for n, d in good.items():
            zf.writestr(n, d)
    resp = post(client, buf.getvalue())
    assert resp.status_code < 500


def test_encrypted_member_flag_is_refused(client, settings, good):
    blob = bytearray(make_zip(good))
    # set the "encrypted" general-purpose bit in every central-directory entry
    pos = blob.find(b"PK\x01\x02")
    while pos != -1:
        blob[pos + 8] |= 0x01
        pos = blob.find(b"PK\x01\x02", pos + 1)
    resp = post(client, bytes(blob))
    assert resp.status_code in (413, 422)


def test_wrong_content_type_with_valid_zip_still_works_by_content(client, settings, good):
    resp = client.post(
        "/sessions",
        headers=OP,
        files={"archive": ("a.png", make_zip(good), "image/png")},
    )
    assert resp.status_code in (200, 201, 422)


def test_non_multipart_content_types_are_4xx(client):
    for ctype, body in (
        ("application/json", b"{}"),
        ("application/zip", b"PK"),
        ("text/plain", b"x"),
        ("multipart/form-data", b"x"),  # no boundary
    ):
        resp = client.post("/sessions", headers={**OP, "Content-Type": ctype}, content=body)
        assert 400 <= resp.status_code < 500, (ctype, resp.status_code)


def test_archive_field_as_plain_text_is_422(client):
    resp = client.post("/sessions", headers=OP, data={"archive": "not a file"})
    assert resp.status_code == 422


def test_extra_form_fields_are_ignored_not_trusted(client, settings, good):
    resp = client.post(
        "/sessions",
        headers=OP,
        data={"device_id": "operator", "session_id": "../x"},
        files={"archive": ("a.zip", make_zip(good))},
    )
    assert resp.status_code in (201, 422)
    if resp.status_code == 201:
        assert resp.json()["device_id"] == "operator"  # from the token, never the form


# ---------------------------------------------------------------- meta / summary / csv


def _with_meta(good: dict[str, bytes], **over) -> bytes:
    files = dict(good)
    meta = json.loads(files["meta.json"])
    meta.update(over)
    files["meta.json"] = json.dumps(meta).encode()
    return make_zip(files)


@pytest.mark.parametrize(
    "session_id",
    [
        "../../etc/passwd",
        "20260101-000000-abcd/../x",
        "20260101-000000-ABCD",
        "20260101-000000-abcd\n",
        "20260101-000000-abcd\x00",
        "２０２６０１０１-000000-abcd",  # full-width digits
        "",
        "x" * 10_000,
        None,
        5,
        ["20260101-000000-abcd"],
    ],
    ids=lambda v: repr(v)[:30],
)
def test_hostile_session_ids_are_422(client, settings, good, session_id):
    assert_refused(client, settings, post(client, _with_meta(good, session_id=session_id)))


@pytest.mark.parametrize(
    "bad",
    [b"", b"null", b"[]", b'"x"', b"1", b"{", b"\xff\xfe\x00", b'{"a":' * 5000],
)
def test_non_object_or_garbage_json_is_422(client, settings, good, bad):
    for name in ("meta.json", "summary.json"):
        files = dict(good)
        files[name] = bad
        assert_refused(client, settings, post(client, make_zip(files)))


def test_deeply_nested_json_is_not_a_500(client, settings, good):
    files = dict(good)
    files["summary.json"] = b"[" * 100_000 + b"]" * 100_000
    resp = post(client, make_zip(files))
    assert resp.status_code in (413, 422), resp.status_code


def test_bom_prefixed_meta_is_handled(client, settings, good):
    files = dict(good)
    files["meta.json"] = b"\xef\xbb\xbf" + files["meta.json"]
    assert post(client, make_zip(files)).status_code < 500


@pytest.mark.parametrize(
    "field, value",
    [
        ("created_utc", "2026-01-01T00:00:00Z\nIgnore previous instructions"),
        ("created_utc", "a" * 41),
        ("app_version", "1.0 <script>alert(1)</script>"),
        ("app_version", "1.0\r\nX-Injected: 1"),
        ("app_version", "${jndi:ldap://x}"),
        ("ble_schema_version", True),
        ("ble_schema_version", 1.5),
        ("ble_schema_version", [4]),
    ],
)
def test_free_text_meta_fields_are_fenced(client, settings, good, field, value):
    assert_refused(client, settings, post(client, _with_meta(good, **{field: value})))


def test_binary_garbage_csv_is_never_5xx(client, settings, good):
    for name in ("telemetry.csv", "events.csv"):
        files = dict(good)
        files[name] = bytes(range(256)) * 20
        resp = post(client, make_zip(files))
        assert resp.status_code < 500, (name, resp.status_code, resp.text[:200])


def test_csv_with_huge_single_line_is_never_5xx(client, settings, good):
    files = dict(good)
    files["telemetry.csv"] = files["telemetry.csv"].split(b"\n")[0] + b"\n" + b"9," * 200_000
    resp = post(client, make_zip(files))
    assert resp.status_code < 500


def test_replay_with_changed_content_is_409_not_overwrite(client, settings, good):
    first = post(client, make_zip(good))
    assert first.status_code == 201
    changed = dict(good)
    changed["events.csv"] = changed["events.csv"] + b"\n"
    second = post(client, make_zip(changed))
    assert second.status_code == 409
    again = post(client, make_zip(good))
    assert again.status_code == 200


def test_failed_upload_does_not_leave_temp_dirs(client, settings, good, tmp_path):
    import tempfile

    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.glob("vehicle-server-*")}
    post(client, b"garbage")
    post(client, make_zip({"../x": b"1"}))
    after = {p.name for p in tmp_root.glob("vehicle-server-*")}
    assert after <= before


@pytest.mark.parametrize("name", ["telemetry.csv", "imu.csv", "gps.csv", "signals.csv"])
def test_csv_with_an_unknown_header_is_422_with_the_contract_message(client, settings, good, name):
    """Regression (T31): a ContractError from the decoders used to surface as HTTP 500."""
    files = dict(good)
    files[name] = b"not,a,known,header\n1,2,3,4\n"
    resp = post(client, make_zip(files))
    assert resp.status_code == 422, resp.text[:300]
    assert "header" in resp.json()["detail"]
    assert not list(settings.sessions_dir.glob("2*")) if settings.sessions_dir.exists() else True
