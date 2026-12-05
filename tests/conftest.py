from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck
from hypothesis import settings as _hyp_settings

from vehicle_server.config import Settings

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        api_token="test-token",
        max_upload_mb=100,
    )


def zip_fixture(src_dir: Path, dest_zip: Path, wrap_in_folder: bool = False) -> Path:
    """Zips a fixture session directory. With wrap_in_folder, entries are
    nested under one top-level folder named after the source directory
    (the "zip-with-top-folder" case the contract also accepts)."""
    with zipfile.ZipFile(dest_zip, "w") as zf:
        for path in sorted(src_dir.iterdir()):
            if not path.is_file():
                continue
            arcname = f"{src_dir.name}/{path.name}" if wrap_in_folder else path.name
            zf.write(path, arcname)
    return dest_zip


def copy_fixture(src_dir: Path, dest_dir: Path) -> Path:
    shutil.copytree(src_dir, dest_dir)
    return dest_dir


# Hypothesis profiles (T31): bounded for PR CI; HYPOTHESIS_PROFILE=deep for the deep run.
_hyp_settings.register_profile(
    "ci", max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
_hyp_settings.register_profile(
    "deep", max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
_hyp_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture(autouse=True)
def _fresh_llm_breakers() -> None:
    """The LLM circuit breakers are process-wide (T82); no test inherits another's state."""
    try:
        from vehicle_server.chat.breaker import reset_breakers
    except ImportError:  # the optional `chat` extra is not installed
        return
    reset_breakers()
