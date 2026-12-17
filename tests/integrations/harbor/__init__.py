"""The Harbor extra installs Harbor itself only on Python 3.12 and up."""

import pytest

from tests.conftest import extraskip

pytest.importorskip("harbor")
extraskip("harbor")
