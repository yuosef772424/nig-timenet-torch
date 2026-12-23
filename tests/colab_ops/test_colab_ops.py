"""colab_ops: the recipes are pure text (no secret inside), the CLI parses, the bridge waits, refuses a missing URL."""

import base64
import hashlib
import subprocess
import sys

import pytest

from nig_timenet_torch.colab import paths
from nig_timenet_torch.colab_ops import __main__ as cli
from nig_timenet_torch.colab_ops import recipes
from nig_timenet_torch.colab_ops.__main__ import build_parser
from nig_timenet_torch.colab_ops.bridge import Bridge


def test_setup_script_is_valid_bash_idempotent_and_has_no_secret():
    s = recipes.setup_script("ccr-x/y z")
    assert subprocess.run(["bash", "-n"], input=s, text=True).returncode == 0
    assert "'ccr-x/y z'" in s  # the branch is shell-quoted
    assert paths.TOKEN_FILE in s and "x-access-token:%s" in s and "$T" in s
    assert "if [ -d" in s and "git fetch" in s and "git clone" in s  # update or clone
    assert "[ -d /content/art1 ] ||" in s  # the artifact copy is skipped when present
    assert "ensure_env('pyproject.toml', '/content/nig_venv', '/content/drive/MyDrive/crypto/nig_timenet_env'" in s
    assert "pip install" not in s  # Colab's torch is never replaced
    assert "ghp_" not in s and "github_pat" not in s


def test_setup_script_options():
    s = recipes.setup_script("b", artifact=False, install=False)
    assert "cp -r" not in s and "ensure_env" not in s


def test_env_script_keys_the_cache_on_the_requested_torch():
    e = recipes.env_script("/content/r", torch_key="2.14.1+cu130")
    assert subprocess.run(["bash", "-n"], input=e, text=True).returncode == 0
    assert "torch_version='2.14.1+cu130'" in e and "nig_env.sh" in e
    assert "torch_version=None" in recipes.env_script("/content/r")


def test_job_lines_load_the_cached_env_first():
    for line in (
        recipes.arms_line("/o", arms="gru:3e-4", rows=1, epochs=1, seed=0, device="cpu"),
        recipes.doctor_line("/r", "/o", encoder="gru", lr=1e-3, rows=1, epochs=1, device="cpu"),
    ):
        assert line.startswith(". /content/nig_env.sh && ")


def test_arms_and_doctor_lines():
    a = recipes.arms_line("/content/o", arms="gru:3e-4", rows=100, epochs=2, seed=1, device="cpu", n_variants=4)
    assert "--battery --n-variants 4" in a and "--device cpu" in a and "--seed 1" in a
    assert "--battery" not in recipes.arms_line(
        "/o", arms="gru:3e-4", rows=1, epochs=1, seed=0, device="cuda", battery=False
    )
    d = recipes.doctor_line("/r", "/o", encoder="transformer", lr=3e-4, rows=10, epochs=6, device="cuda")
    assert "--trained" in d and '"encoder": "transformer"' in d and "0.0003" in d


def test_cli_parses_every_command():
    p = build_parser()
    for argv in (
        ["rt"],
        ["exec", "ls"],
        ["start", "ls", "n"],
        ["wait", "p1", "--limit", "5"],
        ["out", "p1"],
        ["put", "a", "b"],
        ["get", "a", "b"],
        ["out", "p1", "--all", "--save", "f"],
        ["release"],
        ["setup", "br"],
        ["arms", "/o"],
        ["doctor", "/r", "/o"],
    ):
        assert p.parse_args(argv).cmd == argv[0]


def test_bridge_needs_url_and_token_and_waits(monkeypatch):
    with pytest.raises(ValueError):
        Bridge("", "")
    b = Bridge("https://x.trycloudflare.com", "t" * 40)
    seq = iter([{"status": "running"}, {"status": "running"}, {"status": "completed", "duration_seconds": 3}])
    monkeypatch.setattr(b, "status", lambda pid, wait=0.0: next(seq))
    assert b.wait("p", limit=100)["status"] == "completed"
    monkeypatch.setattr(b, "status", lambda pid, wait=0.0: {"status": "running"})
    assert b.wait("p", limit=0)["status"] == "running"  # gives up at the limit


class FakeAgent:
    """The bridge agent's answers for one log and one file, in small chunks, as colab_bridge.agent gives them."""

    def __init__(self, data: bytes, sha: str | None = None, running: int = 0):
        self.data, self.sha, self.running, self.started = data, sha or hashlib.sha256(data).hexdigest(), running, []

    def __call__(self, op, args=None, **_):
        args = args or {}
        if op == "file_stat":
            if args["path"] == "/no":
                return {"exists": False}
            return {"exists": True, "type": "file", "size": len(self.data), "sha256": self.sha}
        if op == "file_read":
            return {"data": base64.b64encode(self.data[args["offset"] : args["offset"] + 7]).decode()}
        if op == "process_output":
            end = min(args["offset"] + 7, len(self.data))
            text = self.data[args["offset"] : end].decode()
            return {"text": text, "next_offset": end, "has_more": end < len(self.data)}
        if op == "process_start":
            self.started.append(args)
            return {"process_id": "p9"}
        assert op == "runtime_status"
        return {"gpu": {"available": False}, "cpu": {"logical_cores": 2}, "ram": {"total_gb": 1},
                "processes_running": self.running}


def _bridge(monkeypatch, agent) -> Bridge:
    b = Bridge("https://x.trycloudflare.com", "t" * 40)
    monkeypatch.setattr(b, "call", agent)
    return b


def test_get_copies_a_file_in_chunks_and_refuses_a_changed_one(monkeypatch, tmp_path):
    data = bytes(range(256)) * 3
    b = _bridge(monkeypatch, FakeAgent(data))
    assert b.get("/content/a.bin", str(tmp_path)) == len(data)                  # a folder keeps the remote name
    assert (tmp_path / "a.bin").read_bytes() == data
    with pytest.raises(ValueError, match="not a file"):
        b.get("/no", str(tmp_path / "x"))
    b = _bridge(monkeypatch, FakeAgent(data, sha="0" * 64))
    with pytest.raises(ValueError, match="try again"):
        b.get("/content/a.bin", str(tmp_path / "b.bin"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin"]              # nothing half-written


def test_output_returns_the_whole_log_and_wait_reports_new_lines(monkeypatch):
    log = "".join(f"epoch {i}\n" for i in range(50))
    b = _bridge(monkeypatch, FakeAgent(log.encode()))
    assert b.output("p") == log
    states = iter(["running", "running", "running", "completed"])
    lines = iter(["epoch 1", "epoch 1", "epoch 2"])
    monkeypatch.setattr(b, "status", lambda pid, wait=0.0: {"status": next(states)})
    monkeypatch.setattr(b, "tail", lambda pid, n: next(lines))
    seen = []
    assert b.wait("p", 100, lambda s, line: seen.append(line))["status"] == "completed"
    assert seen == ["epoch 1", "epoch 2"]


def test_release_goes_through_the_kernel_and_waits_for_running_work(monkeypatch, capsys):
    script = recipes.release_line()
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    body = script.split("<<'PY'\n")[1].rsplit("\nPY", 1)[0]
    compile(body, "release", "exec")
    assert "runtime.unassign()" in body and "flush_and_unmount" in body
    busy, idle = FakeAgent(b"", running=1), FakeAgent(b"")
    monkeypatch.setattr(cli, "from_env", lambda: _bridge(monkeypatch, busy))
    assert cli.main(["release"]) == 2 and not busy.started and "still run" in capsys.readouterr().err
    assert cli.main(["release", "--force"]) == 0 and len(busy.started) == 1
    monkeypatch.setattr(cli, "from_env", lambda: _bridge(monkeypatch, idle))
    assert cli.main(["release"]) == 0 and len(idle.started) == 1


def test_importing_the_package_does_not_need_colab_bridge():
    code = (
        "import sys; sys.modules['colab_bridge'] = None; import nig_timenet_torch.colab_ops.bridge, "
        "nig_timenet_torch.colab_ops.__main__"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
