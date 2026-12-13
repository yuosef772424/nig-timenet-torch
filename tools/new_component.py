"""Scaffold a component: `python -m tools.new_component --folder F --name snake_name --registry module:ATTR`.

PURPOSE:  Write `<folder>/<name>.py` (card, frozen params class, registration with every required declaration set to
  None, a function stub) and append `from . import <name>` to the folder's catalog.py.
TAGS:     tools, scaffold, component, catalog, registry, new file, template
PITFALLS: Refuses an existing file, a name that is not snake_case and a folder without catalog.py. The None
  declarations make importing the new module raise until they are filled, by design. The registry is imported to read
  its required declaration keys, so `module` must be importable (run from the repo root).
"""

from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path

SNAKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")

TEMPLATE = '''"""{name}: TODO one-line title.

PURPOSE:  TODO what the {name} component computes, in one or two sentences.
TAGS:     {name}, component, TODO
PITFALLS: none
"""

from dataclasses import dataclass

from {module} import {attr}


@dataclass(frozen=True)
class {camel}Params:
    pass


# the None declarations below MUST be filled (importing this module raises until they are)
@{attr}.register("{name}", params={camel}Params{decls})
def {name}(inputs, p: {camel}Params):
    raise NotImplementedError("{name}")
'''


def scaffold(folder: Path, name: str, registry: str) -> Path:
    """Write the module and the catalog line; returns the new file."""
    if not SNAKE.match(name):
        raise ValueError(f"component name {name!r} must be snake_case (lowercase letters, digits, underscores)")
    catalog = folder / "catalog.py"
    if not catalog.is_file():
        raise ValueError(f"{folder} has no catalog.py: it is not a component folder")
    target = folder / f"{name}.py"
    if target.exists():
        raise FileExistsError(f"{target} exists: refusing to overwrite")
    module, _, attr = registry.partition(":")
    if not module or not attr:
        raise ValueError(f"--registry must be <module>:<ATTR>, got {registry!r}")
    required = getattr(getattr(importlib.import_module(module), attr), "required", ())
    decls = "".join(f", {k}=None" for k in required)
    camel = "".join(p.capitalize() for p in name.split("_"))
    target.write_text(TEMPLATE.format(name=name, module=module, attr=attr, camel=camel, decls=decls),
                      encoding="utf-8")
    text = catalog.read_text(encoding="utf-8")
    catalog.write_text(text + ("" if text.endswith("\n") or not text else "\n") + f"from . import {name}\n",
                       encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.new_component", description=__doc__.splitlines()[0])
    ap.add_argument("--folder", required=True, type=Path, help="component folder holding catalog.py")
    ap.add_argument("--name", required=True, help="snake_case component name")
    ap.add_argument("--registry", required=True, help="<module>:<ATTR> of the ComponentRegistry")
    a = ap.parse_args(argv)
    print(f"wrote {scaffold(a.folder, a.name, a.registry)}; fill the None declarations and the TODOs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
