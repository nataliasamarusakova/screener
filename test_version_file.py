"""One authoritative root VERSION, no credentials required for --version."""
import os
from pathlib import Path
import subprocess
import sys
import pytest
import screener
from screener import VERSION, _read_version

def test_real_version_matches_root_file_and_cli_without_credentials():
    root=Path(__file__).resolve().parent
    assert VERSION==_read_version(root/"VERSION")
    assert (root/"VERSION").read_text().rstrip("\n")==VERSION
    env={k:v for k,v in os.environ.items() if not k.startswith(("COINALYZE_","TELEGRAM_"))}
    run=subprocess.run([sys.executable,"-m","screener","--version"],cwd=root,env=env,capture_output=True,text=True,check=True)
    assert run.stdout.strip()==VERSION

@pytest.mark.parametrize("text",["screener-v2.1","screener-v2.1.3\n","screener-v10.0\n"])
def test_future_versions_only_change_file(tmp_path,text):
    file=tmp_path/"VERSION"
    file.write_text(text)
    assert _read_version(file)==text.rstrip("\n")

@pytest.mark.parametrize("text",["","2.0","screener-v2.0\n\n","screener-v02.0","screener-v2.0 evil"," screener-v2.0","screener-v2.0\x00"])
def test_malformed_version_fails_closed(tmp_path,text):
    file=tmp_path/"VERSION";file.write_text(text)
    with pytest.raises(RuntimeError,match="Invalid root VERSION"):
        _read_version(file)

def test_missing_version_fails_closed(tmp_path):
    with pytest.raises(RuntimeError,match="Missing or unreadable"):
        _read_version(tmp_path/"VERSION")
