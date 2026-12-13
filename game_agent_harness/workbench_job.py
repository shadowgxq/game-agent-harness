"""Stream one owned process to the Tk thread without blocking its event loop."""
from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time

from .workbench_tasks import ROOT


class Job:
    def __init__(self, argv: list[str], title: str, *, observe: bool = False, extra_env=None):
        self.title = title
        self.observe = observe
        self.agent = "--control-stdin" in argv and not observe
        self.live_input = "--live-input" in argv
        self.started = time.monotonic()
        self.stopping = False
        self.pausing = False
        self.outcome = None
        self.can_pause = False
        self.phase = ""
        self.events: queue.Queue[str | int] = queue.Queue(maxsize=256)
        self.process = subprocess.Popen(
            argv, cwd=ROOT, stdin=subprocess.PIPE if observe or self.agent else subprocess.DEVNULL,
            env={**os.environ, **extra_env} if extra_env else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        assert self.process.stdout is not None
        with self.process.stdout as stream:
            for line in stream:
                self.events.put(line)
        self.events.put(self.process.wait())

    def stop(self, *, pause=False):
        # Real input hosts own their release ledger. Never tear down a sender mid-key.
        if (self.live_input and not self.agent) or self.stopping or self.process.poll() is not None:
            return
        self.pausing = pause and self.agent
        self.stopping = True
        threading.Thread(target=self._stop, daemon=True).start()

    def _stop(self):
        proc = self.process
        if self.agent:
            try:
                with proc.stdin:
                    proc.stdin.write("pause\n" if self.pausing else "stop\n")
            except OSError:
                self.events.put("请按 F12 停止窗口任务。\n")
            return
        if self.observe and proc.stdin is not None:
            try:
                with proc.stdin:
                    proc.stdin.write("stop\n")
                proc.wait(timeout=6)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], check=True, timeout=8,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError) as exc:
            self.events.put(f"停止任务失败，请重试。{exc}\n")
            self.stopping = False
