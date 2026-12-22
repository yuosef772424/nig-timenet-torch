"""Official model code, fetched once and kept beside the data: Kronos (shiyu-coder), MASTER (SJTU-DMTai); both MIT."""
import sys
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com"
FILES = {"kronos": ("shiyu-coder/Kronos", ("model/__init__.py", "model/kronos.py", "model/module.py", "LICENSE")),
         "master": ("SJTU-DMTai/MASTER", ("master.py", "base_model.py", "LICENSE"))}


def fetch(name: str, root: str, ref: str = "master") -> None:
    repo, files = FILES[name]
    base = Path(root) / "official" / name
    for f in files:
        p = base / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(urllib.request.urlopen(f"{RAW}/{repo}/{ref}/{f}", timeout=60).read())
    sys.path.insert(0, str(base))
