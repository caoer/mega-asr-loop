"""Every test cuts with tests/fake-asrbench; $MEGA_ASR_ASRBENCH as the run started is kept as REAL_ASRBENCH, which
tests/test_segment.py's parity test also runs when it names a real asrbench."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REAL_ASRBENCH = os.environ.get("MEGA_ASR_ASRBENCH")


@pytest.fixture(scope="session")
def fake_asrbench_bin(tmp_path_factory):
    p = tmp_path_factory.mktemp("asrbench") / "asrbench"
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake-asrbench"}" "$@"\n')
    p.chmod(0o755)
    return p


@pytest.fixture(autouse=True)
def fake_asrbench(fake_asrbench_bin, tmp_path, monkeypatch):
    """The fake asrbench; its calls go to <tmp_path>/asrbench.log."""
    monkeypatch.setenv("MEGA_ASR_ASRBENCH", str(fake_asrbench_bin))
    monkeypatch.setenv("FAKE_ASRBENCH_LOG", str(tmp_path / "asrbench.log"))
    return fake_asrbench_bin
