import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def tmp_path():
    """Use a workspace-local temp dir to avoid locked Windows user temp roots."""
    base = ROOT / ".pytest-tmp"
    base.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="test_", dir=base))
    return path
