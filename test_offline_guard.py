"""Prove the shipped pytest guard catches swallowed and unswallowed I/O."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_offline_guard_rejects_even_swallowed_network_attempts(tmp_path):
    root = Path(__file__).resolve().parent
    shutil.copyfile(root / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_attempts.py").write_text(
        """
import socket
import requests

def test_http_exception_is_not_swallowed():
    try:
        requests.get("https://example.invalid/", timeout=1)
    except Exception:
        pass

def test_caught_baseexception_still_fails_teardown():
    try:
        socket.getaddrinfo("example.invalid", 443)
    except BaseException:
        pass
    assert True
""", encoding="utf-8")
    env = os.environ.copy()
    # pytest subprocess changes directory; preserve absolute import paths.
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep))
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_attempts.py"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Unexpected real network in offline test: HTTPAdapter.send" in result.stdout
    assert "Offline test attempted real network: socket.getaddrinfo" in result.stdout
    assert "1 failed, 1 passed, 2 errors" in result.stdout
