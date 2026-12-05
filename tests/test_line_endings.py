"""Rule B3 guard: no tracked text source or doc file holds CRLF line endings.

Why: the branch ``refactor/modular-experiments`` (2026-11-30) saved six whole files as CRLF; merging it with another
branch that touched a few lines of the same files conflicted on every line. ``.gitattributes`` keeps new checkouts
on LF; this test fails the PR that commits a CRLF file anyway."""

import subprocess

from tests.scan import ROOT

TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".ipynb"}


def test_tracked_text_files_use_lf():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    bad = []
    for name in out.decode().split("\0"):
        path = ROOT / name
        if name and path.suffix in TEXT_SUFFIXES and path.is_file() and b"\r" in path.read_bytes():
            bad.append(name)
    assert not bad, f"files with CR characters (save with LF; .gitattributes sets eol=lf): {bad}"
