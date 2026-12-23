"""PURPOSE: ``python -m nig_timenet_torch.colab_ops <command>``: the Colab steps of every session as one CLI
    (rt, exec, start, wait, out, put, get, setup, arms, doctor, release).
TAGS: colab ops cli, setup runtime, start job, wait job, read output, fetch file, release runtime, repeated steps
PITFALLS: needs CB_URL and COLAB_BRIDGE_TOKEN in the environment; ``setup`` / ``arms`` / ``doctor`` start a BACKGROUND
    process and print its id (follow it with ``wait`` / ``out``); ``exec`` prints at most 30 kB of
    each stream and says when it cut one (``out <exec id> --all`` has the rest); ``release`` ends the runtime: what is
    not on Drive is lost.
"""

import argparse
import json
import sys
from pathlib import Path

from nig_timenet_torch.colab_ops import recipes
from nig_timenet_torch.colab_ops.bridge import from_env


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="colab_ops", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rt", help="GPU / cores / RAM / runtime id of the connected runtime")
    e = sub.add_parser("exec", help="run one command and wait")
    e.add_argument("command")
    e.add_argument("--timeout", type=float, default=120)
    s = sub.add_parser("start", help="start a background process")
    s.add_argument("command")
    s.add_argument("name")
    w = sub.add_parser("wait", help="wait for a process (long poll) and print its last lines")
    w.add_argument("pid")
    w.add_argument("--limit", type=float, default=400)
    w.add_argument("--lines", type=int, default=25)
    w.add_argument("--quiet", action="store_true", help="no progress lines (stderr) while waiting")
    o = sub.add_parser("out", help="last lines of a process")
    o.add_argument("pid")
    o.add_argument("--lines", type=int, default=40)
    o.add_argument("--all", action="store_true", help="the whole log, not the last lines")
    o.add_argument("--save", help="write it to this local file instead of printing it")
    u = sub.add_parser("put", help="copy a small file to the runtime")
    u.add_argument("local")
    u.add_argument("remote")
    g = sub.add_parser("get", help="copy a file of the runtime here (any size, checked)")
    g.add_argument("remote")
    g.add_argument("local")
    r = sub.add_parser("release", help="flush Drive and give the runtime back (refused while a process runs)")
    r.add_argument("--force", action="store_true", help="release even while a process runs")
    t = sub.add_parser("setup", help="clone / update a branch, install, copy the artifact (idempotent)")
    t.add_argument("branch")
    t.add_argument("--dest", default="/content/nig-timenet-torch")
    t.add_argument("--no-artifact", action="store_true")
    t.add_argument("--no-install", action="store_true")
    t.add_argument(
        "--torch-key", default=None, help="torch version the env cache key is for (a fresh Colab's, e.g. 2.14.1+cu130)"
    )
    a = sub.add_parser("arms", help="small-sample encoder x lr arms (quick_arms.py) in the background")
    a.add_argument("out")
    a.add_argument("--arms", default="gru:3e-4,transformer:3e-4")
    a.add_argument("--rows", type=int, default=20000)
    a.add_argument("--epochs", type=int, default=6)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default="cuda")
    a.add_argument("--no-battery", action="store_true")
    a.add_argument("--spe", type=int, default=1, help="steps_per_execution")
    a.add_argument("--n-variants", type=int, default=1)
    d = sub.add_parser("doctor", help="model doctor on a finished run's best weights, in the background")
    d.add_argument("run_dir")
    d.add_argument("out")
    d.add_argument("--encoder", default="gru")
    d.add_argument("--lr", type=float, default=3e-4)
    d.add_argument("--rows", type=int, default=20000)
    d.add_argument("--epochs", type=int, default=6)
    d.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(build_parser().parse_args(argv))
    except Exception as e:  # noqa: BLE001 - a bridge / network error should read as one line, not a traceback
        name = type(e).__name__
        if name in ("ConnectionFailure", "AuthFailure", "RemoteError", "ConfigError", "ValueError"):
            print(
                f"colab_ops: {name}: {e}\n(runtime restarted? take the new CB_URL and token from the bridge cell)",
                file=sys.stderr,
            )
            return 2
        raise


def _progress(seconds: float, line: str) -> None:
    print(f"[{seconds:.0f} s] {line[:200]}", file=sys.stderr, flush=True)


def _run(a) -> int:
    b = from_env()
    if a.cmd == "rt":
        print(json.dumps(b.runtime()))
    elif a.cmd == "exec":
        r = b.exec(a.command, a.timeout)
        print(r.get("stdout", ""), r.get("stderr", ""), f"exit {r.get('exit_code')}")
        if r.get("truncated"):
            print(f"(output cut: colab_ops out {r['exec_id']} --all)", file=sys.stderr)
    elif a.cmd == "start":
        print(b.start(a.command, a.name))
    elif a.cmd == "wait":
        st = b.wait(a.pid, a.limit, None if a.quiet else _progress)
        print(st["status"], st.get("exit_code"), round(st["duration_seconds"]))
        print(b.tail(a.pid, a.lines))
    elif a.cmd == "out":
        text = b.output(a.pid) if a.all else b.tail(a.pid, a.lines)
        if a.save:
            Path(a.save).write_text(text, encoding="utf-8")
            print(f"{a.save}: {len(text.splitlines())} lines")
        else:
            print(text)
    elif a.cmd == "put":
        print(b.put(a.local, a.remote).get("stdout", ""))
    elif a.cmd == "get":
        print(f"{a.local}: {b.get(a.remote, a.local)} bytes")
    elif a.cmd == "release":
        running = b.runtime()["processes_running"]
        if running and not a.force:
            raise ValueError(f"{running} process(es) still run: wait for them, or release --force")
        print(b.start(recipes.release_line(), "release"))
    elif a.cmd == "setup":
        r = b.exec(
            recipes.setup_script(
                a.branch, a.dest, artifact=not a.no_artifact, install=not a.no_install, torch_key=a.torch_key
            ),
            1500,
        )
        print(r.get("stdout", ""), r.get("stderr", ""), f"exit {r.get('exit_code')}")
        return int(r.get("exit_code") or 0)
    elif a.cmd == "arms":
        print(
            b.start(
                recipes.arms_line(
                    a.out,
                    arms=a.arms,
                    rows=a.rows,
                    epochs=a.epochs,
                    seed=a.seed,
                    device=a.device,
                    battery=not a.no_battery,
                    n_variants=a.n_variants,
                    spe=a.spe,
                ),
                "arms",
            )
        )
    elif a.cmd == "doctor":
        print(
            b.start(
                recipes.doctor_line(
                    a.run_dir, a.out, encoder=a.encoder, lr=a.lr, rows=a.rows, epochs=a.epochs, device=a.device
                ),
                "doctor",
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
