from pathlib import Path
from typing import cast

import pytest

from tests.cli._app_fakes import FakeHITL
from ursa.cli.runtime import HITL
from ursa.cli.tui.app import UrsaTextualApp


@pytest.fixture
def app(tmp_path: Path) -> UrsaTextualApp:
    return UrsaTextualApp(cast(HITL, FakeHITL(tmp_path)))
