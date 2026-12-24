"""Locale resource files: key parity, per-key fallback, one loader, pinned prompts (D-125)."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from vehicle_server import i18n, notifications
from vehicle_server.defs import alert_rules

PACKAGES = (i18n.MAIN_PACKAGE, i18n.CHAT_PACKAGE, "vehicle_server.chat.eval")

# SHA-256 of the system prompts as they were before they moved from Python into the chat locale
# files; a change here changes what the local model is told, so it must be deliberate.
PROMPT_SHA256 = {
    "en": "7d91906533a9474cfdfb98ce61f6e3c0967bd5f7b7386e1853d08fdebc155e05",
    "tr": "cc387051c67ee0f6274d15cefacc56978ddad7501a1777a7fc2eb0f64f8e861e",
}


def _key_paths(node: Any, prefix: str = "") -> set[str]:
    """Dotted paths of every object key (lists and scalars are leaves)."""
    paths: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            paths.add(path)
            paths |= _key_paths(value, path)
    return paths


@pytest.mark.parametrize("package", PACKAGES)
def test_locale_files_have_the_same_keys(package: str) -> None:
    raw = {loc: i18n.load_resource(package, loc, fallback=False) for loc in i18n.LOCALES}
    reference = _key_paths(raw[i18n.DEFAULT_LOCALE])
    for loc in i18n.LOCALES:
        paths = _key_paths(raw[loc])
        missing, extra = sorted(reference - paths), sorted(paths - reference)
        assert not missing and not extra, f"{package} {loc}: missing {missing}, extra {extra}"


def test_get_falls_back_to_english_per_key(monkeypatch: pytest.MonkeyPatch) -> None:
    english = {"a": {"x": "one", "y": "two"}, "b": "bee"}
    turkish = {"a": {"x": "bir"}}

    def fake_read(package: str, code: str) -> dict[str, Any]:
        return english if code == "en" else turkish

    monkeypatch.setattr(i18n, "_read", fake_read)
    i18n.load_resource.cache_clear()
    try:
        assert i18n.get("a.x", "tr", "fake.pkg") == "bir"
        assert i18n.get("a.y", "tr", "fake.pkg") == "two"
        assert i18n.get("b", "tr", "fake.pkg") == "bee"
        with pytest.raises(KeyError):
            i18n.get("a.missing", "tr", "fake.pkg")
    finally:
        monkeypatch.undo()
        i18n.load_resource.cache_clear()


def test_unknown_locale_resolves_to_english() -> None:
    assert i18n.resolve_locale("de") == "en"
    assert i18n.resolve_locale(None) == "en"
    assert i18n.load("de") == i18n.load("en")


def test_system_prompts_are_unchanged() -> None:
    for loc, digest in PROMPT_SHA256.items():
        prompt = str(i18n.load_chat(loc)["system_prompt"])
        assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == digest


def test_format_decimal_uses_the_locale_separator() -> None:
    assert i18n.format_decimal(3.5, 2, "en") == "3.50"
    assert i18n.format_decimal(3.5, 2, "en", strip=True) == "3.5"
    assert i18n.format_decimal(3.5, 2, "tr", strip=True) == "3,5"
    assert i18n.format_decimal(2.0, 2, "tr", strip=True) == "2"


def test_fold_is_shared_and_ascii() -> None:
    letters = "".join(pair[0] for pair in i18n.load_chat("tr")["fold"])
    assert i18n.fold(letters) == "ii"
    assert i18n.fold("ABC") == "abc"


def test_every_alert_rule_text_is_translated() -> None:
    """A changed defs text fails here until its translations are checked again."""
    texts = {loc: i18n.load(loc)["alerts"]["rule_text"] for loc in i18n.LOCALES}
    assert texts["en"] == {rule.id: rule.text for rule in alert_rules.ALERT_RULES}
    for loc in i18n.LOCALES:
        assert set(texts[loc]) == set(texts["en"]) and all(texts[loc].values())


def test_an_alert_text_of_another_defs_version_stays_as_stored() -> None:
    assert notifications.render_alert_title("ALR-001", "Old wording.", "tr") == "Old wording."
    assert notifications.render_alert_title("ALR-999", "New rule.", "tr") == "New rule."
    assert notifications.render_alert_title(None, "Text.", "tr") == "Text."
