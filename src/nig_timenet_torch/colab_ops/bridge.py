"""PURPOSE: Synchronous client of the Colab bridge agent (exec, start, output, wait, runtime status, file put / get)
    over the signed HTTP protocol of colab-mcp-bridge; what the CLI and the notebooks call.
TAGS: colab bridge client, remote exec, background process, wait for process, runtime status, file put
PITFALLS: needs the optional ``colab_bridge`` package (imported on first use); URL / token only from CB_URL and
    COLAB_BRIDGE_TOKEN (never printed); ``wait`` long-polls <= 40 s per call, so a caller's own timeout must exceed
    its ``limit``; a process outlives a dropped tunnel, a runtime restart loses it; ``put`` is for small text files,
    ``get`` reads any file in chunks and checks its size and SHA-256.
"""

import asyncio
import base64
import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["Bridge", "from_env"]


def _client(url: str, token: str):
    from colab_bridge.local.client import BridgeClient
    from colab_bridge.local.config import Settings

    s = Settings.load()
    s.url, s.token = url.rstrip("/"), token
    return BridgeClient(s)


#: bytes asked for in one read (the agent caps a file chunk and a log chunk itself; a shorter answer is fine)
CHUNK = 1_000_000


class Bridge:
    def __init__(self, url: str, token: str):
        if not url or not token:
            raise ValueError("set CB_URL (the tunnel URL) and COLAB_BRIDGE_TOKEN (the BRIDGE_TOKEN of the runtime)")
        self.url, self._token = url, token

    def call(self, op: str, args: dict | None = None, *, mutating: bool = False, max_wait: float = 0.0) -> Any:
        async def go():
            c = _client(self.url, self._token)
            try:
                return await c.call(op, args or {}, mutating=mutating, max_wait=max_wait)
            finally:
                await c.aclose()

        return asyncio.run(go())

    def exec(self, command: str, timeout: float = 120.0, max_bytes: int = 30000) -> dict:
        return self.call(
            "exec",
            {"command": command, "timeout": timeout, "max_output_bytes": max_bytes},
            mutating=True,
            max_wait=timeout + 90,
        )

    def start(self, command: str, name: str) -> str:
        return self.call(
            "process_start", {"command": command, "name": name, "merge_stderr": True}, mutating=True, max_wait=120
        )["process_id"]

    def status(self, pid: str, wait: float = 0.0) -> dict:
        return self.call("process_status", {"process_id": pid, "wait_seconds": wait})

    def tail(self, pid: str, lines: int = 40) -> str:
        return self.call("process_output", {"process_id": pid, "tail_lines": lines}).get("text", "")

    def output(self, pid: str) -> str:
        """The whole log of a process (or of an ``exec``, by its ``exec_id``), read chunk by chunk from the start."""
        text, offset = [], 0
        while True:
            r = self.call("process_output", {"process_id": pid, "offset": offset, "max_bytes": CHUNK})
            text.append(r.get("text", ""))
            if not r.get("has_more") or r["next_offset"] <= offset:
                return "".join(text)
            offset = r["next_offset"]

    def wait(self, pid: str, limit: float = 400.0, on_line: Callable[[float, str], None] | None = None) -> dict:
        """Long-poll until the process leaves ``running`` or ``limit`` seconds pass; returns the last status.
        ``on_line(seconds, line)`` gets the newest log line after a poll that found a new one."""
        t0, last = time.time(), ""
        while True:
            st = self.status(pid, wait=min(40.0, max(1.0, limit - (time.time() - t0))))
            if st["status"] != "running" or time.time() - t0 >= limit:
                return st
            line = self.tail(pid, 1).strip() if on_line is not None else ""
            if line and line != last:
                last = line
                on_line(time.time() - t0, line)

    def runtime(self) -> dict:
        d = self.call("runtime_status")
        return {
            "gpu": d["gpu"]["devices"][0]["name"] if d["gpu"]["available"] else None,
            "cores": d["cpu"]["logical_cores"],
            "ram_gb": d["ram"]["total_gb"],
            "runtime_id": d.get("runtime_id"),
            "processes_running": d.get("processes_running"),
        }

    def put(self, local_path: str, remote_path: str) -> dict:
        """Copy a small text file to the runtime (base64 through exec)."""
        data = base64.b64encode(open(local_path, "rb").read()).decode()
        return self.exec(f"echo {data} | base64 -d > {remote_path} && wc -c {remote_path}")


    def get(self, remote_path: str, local_path: str) -> int:
        """Copy a remote file here (a folder: pack it first with ``exec``); returns its size. The local file appears
        only when the size and the SHA-256 agree."""
        st = self.call("file_stat", {"path": remote_path, "hash": True})
        if not st.get("exists") or st.get("type") != "file":
            raise ValueError(f"{remote_path} is not a file on the runtime")
        dest = Path(local_path)
        dest = dest / Path(remote_path).name if dest.is_dir() else dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part, digest, offset = dest.with_name(dest.name + ".part"), hashlib.sha256(), 0
        with open(part, "wb") as f:
            while offset < st["size"]:
                r = self.call("file_read", {"path": remote_path, "offset": offset, "length": CHUNK})
                data = base64.b64decode(r["data"])
                if not data:
                    break
                f.write(data)
                digest.update(data)
                offset += len(data)
        if offset != st["size"] or st.get("sha256", digest.hexdigest()) != digest.hexdigest():
            part.unlink()
            raise ValueError(f"{remote_path} changed while it was copied ({offset} of {st['size']} bytes): try again")
        os.replace(part, dest)
        return offset


def from_env() -> Bridge:
    return Bridge(os.environ.get("CB_URL", ""), os.environ.get("COLAB_BRIDGE_TOKEN", ""))
