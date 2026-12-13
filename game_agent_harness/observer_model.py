"""Own the loopback model process used by the Windows observation window."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
from threading import Event
import time

import httpx

from game_agent_harness.worker import WorkerError


class ModelStartupError(WorkerError):
    pass


class LocalObserverModel:
    def __init__(self, root: Path | None = None, *, startup_timeout: float = 90, port: int = 0):
        self.port = port
        self.root = root or Path(__file__).resolve().parents[1]
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen | None = None
        self.url: str | None = None
        self.cancelled = Event()

    def ensure_url(self) -> str:
        if self.cancelled.is_set():
            raise ModelStartupError('应用正在关闭。')
        if self.process is not None and self.process.poll() is None and self.url:
            return self.url
        self.stop_process()
        exe = self.root / 'bin/llama-b12977-cuda124/llama-server.exe'
        weights = self.root / 'models/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf'
        vision = self.root / 'models/qwen35-2b/mmproj-F16.gguf'
        for path in (exe, weights, vision):
            if not path.is_file():
                raise ModelStartupError(f'缺少本机模型文件：{path.name}。可先使用截图预览。')
        try:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', self.port))
                port = probe.getsockname()[1]
            base = f'http://127.0.0.1:{port}'
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith('LLAMA_ARG_')}
            self.process = subprocess.Popen(
                [str(exe), '-m', str(weights), '--mmproj', str(vision), '--host', '127.0.0.1',
                 '--port', str(port), '--alias', 'game-worker', '--reasoning', 'off', '--no-agent',
                 '--no-ui', '--no-ui-mcp-proxy', '--cors-origins', 'localhost', '--no-cors-credentials',
                 '-ngl', '99', '-c', '4096', '-np', '1'],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            deadline = time.monotonic() + self.startup_timeout
            with httpx.Client(base_url=base, trust_env=False, timeout=0.75) as client:
                while not self.cancelled.is_set() and time.monotonic() < deadline:
                    code = self.process.poll()
                    if code is not None:
                        raise ModelStartupError(f'本机模型退出（代码 {code}）。请确认显卡可用。')
                    try:
                        response = client.get('/props')
                        if (response.is_success and response.json().get('modalities', {}).get('vision') is True
                                and self.process.poll() is None and not self.cancelled.is_set()):
                            self.url = base + '/v1/chat/completions'
                            return self.url
                    except (httpx.RequestError, ValueError):
                        pass
                    self.cancelled.wait(0.25)
            raise ModelStartupError('应用正在关闭。' if self.cancelled.is_set() else '本机视觉模型启动超时。')
        except OSError as exc:
            raise ModelStartupError('无法启动本机模型，请检查 Windows 运行环境。') from exc
        finally:
            if self.url is None:
                self.stop_process()

    def stop_process(self) -> None:
        process, self.process = self.process, None
        self.url = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)

    def close(self) -> None:
        self.cancelled.set()
        self.stop_process()
