"""Run real local vision inference on explicitly synthetic images; never sends input."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import httpx
from PIL import Image, ImageDraw

from game_agent_harness.contracts import CandidateOption, CandidateSnapshot, Observation, Plan
from game_agent_harness.worker import LlamaCppWorkerClient, WorkerError


def _probe_runtime_replay(fixtures: Path, output_dir: Path, worker_url: str) -> bool:
    """Exercise video extraction and the actual CLI with real local Worker calls."""
    import cv2

    from game_agent_harness.cli import main as cli_main

    video = fixtures / 'synthetic.avi'
    recorder = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (640, 360))
    try:
        if not recorder.isOpened():
            raise RuntimeError('Could not create the synthetic MJPG test video')
        for i in range(9):
            recorder.write(cv2.imread(str(fixtures / f'frame_{i}.png')))
    finally:
        recorder.release()
    raw_dir = fixtures / 'raw'
    with redirect_stdout(io.StringIO()):
        code = cli_main(['dataset', 'extract-video', '--video', str(video), '--output-dir', str(raw_dir),
                         '--session-id', 'synthetic', '--source-group-id', 'synthetic', '--fps', '25'])
    if code != 0:
        raise RuntimeError('Synthetic video extraction failed')
    output = io.StringIO()
    with redirect_stdout(output):
        code = cli_main(['run', '--frame-index', str(raw_dir / 'frame_index.synthetic.episode_001.json'),
                         '--worker', 'llama-cpp', '--worker-url', worker_url, '--ticks', '8',
                         '--log-file', str(output_dir / 'runtime-replay-events.jsonl')])
    if code != 0:
        raise RuntimeError('Synthetic offline replay CLI failed')
    report = json.loads(output.getvalue())
    passed = (report['worker_valid_choices'] > 0 and report['guard_state'] == 'STOPPED'
              and report['live_input'] is False and not report['held_controls_after_stop']
              and report['visible_game_outcomes_confirmed'] == 0
              and report['input_sequences_completed'] == 0 and report['release_status'] == 'api_accepted'
              and report['risk_event'] in (None, 'review_requested'))
    report.update(synthetic_only=True, passed=passed)
    text = json.dumps(report, indent=2) + '\n'
    (output_dir / 'runtime-replay.json').write_text(text, encoding='utf-8')
    print(text, end='')
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, default=Path('bin/llama-b12977-cuda124/llama-server.exe'))
    parser.add_argument('--model', type=Path, default=Path('models/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf'))
    parser.add_argument('--mmproj', type=Path, default=Path('models/qwen35-2b/mmproj-F16.gguf'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--deadline-ms', type=int, default=900)
    parser.add_argument('--runtime-replay', action='store_true', help='Also verify synthetic video replay through the live local Worker')
    args = parser.parse_args()
    for artifact in (args.server, args.model, args.mmproj):
        if not artifact.is_file():
            parser.error(f'Missing local artifact: {artifact}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('LLAMA_ARG_')}
    cmd = [str(args.server.resolve()), '-m', str(args.model.resolve()), '--mmproj', str(args.mmproj.resolve()),
           '--host', '127.0.0.1', '--port', str(port), '--alias', 'game-worker', '--reasoning', 'off',
           '--no-agent', '--no-ui-mcp-proxy', '--no-ui', '--cors-origins', 'localhost',
           '--no-cors-credentials', '-ngl', '99', '-c', '4096', '-np', '1', '--no-warmup', '-lv', '4']
    with (args.output_dir / 'llama-server.log').open('wb') as log, tempfile.TemporaryDirectory() as fixtures:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            with httpx.Client(base_url=base, timeout=1, trust_env=False) as client:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f'llama-server exited with status {proc.returncode}; see server log')
                    try:
                        if client.get('/health').status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.25)
                else:
                    raise RuntimeError('llama-server startup timed out')
                props = client.get('/props').raise_for_status().json()
                if props.get('modalities', {}).get('vision') is not True:
                    raise RuntimeError('llama-server did not report vision support')

            # All images are generated, independent of the desktop or game. Vary the
            # positions so a warmed request cannot just replay the same exact image.
            worker = LlamaCppWorkerClient(url=base + '/v1/chat/completions', frame_root=Path(fixtures),
                                          deadline_ms=args.deadline_ms)
            options = tuple(CandidateOption(key, 'report', {}, f'Circle is in the {side} half of the image')
                            for key, side in (('L', 'left'), ('R', 'right')))
            plan = Plan('probe', 'synthetic', 1, 1, 'Which half of the image contains the only bright red circle?', 0, 60_000)
            records = []
            for i, side in enumerate('LRRLLRRLL'):
                image = Image.new('RGB', (640, 360), (35, 45, 55))
                x, y = (148 if side == 'L' else 492), 92 + i * 18
                ImageDraw.Draw(image).ellipse((x - 34, y - 34, x + 34, y + 34), fill=(255, 24, 28))
                name = f'frame_{i}.png'
                image.save(Path(fixtures) / name)
                obs = Observation(f'obs_{i}', 'synthetic', i, name)
                snap = CandidateSnapshot('probe_choices', 'synthetic', 1, obs.observation_id, i, options)
                started = time.perf_counter()
                try:
                    actual = worker.select_choice(observation=obs, plan=plan, snapshot=snap, now_mono_ms=i).choice
                    error = None
                except WorkerError as exc:
                    actual, error = None, str(exc)
                records.append({'expected': side, 'choice': actual, 'error': error,
                                'latency_ms': round((time.perf_counter() - started) * 1000, 2)})
            warm = records[1:]
            sorted_ms = sorted(row['latency_ms'] for row in warm)
            report = {'synthetic_only': True, 'vision_reported': True, 'model': args.model.name,
                      'mmproj': args.mmproj.name, 'cold': records[0], 'warm': warm,
                      'warm_correct': sum(row['choice'] == row['expected'] for row in warm),
                      'warm_p50_ms': sorted_ms[math.ceil(len(warm) * 0.5) - 1],
                      'warm_p95_ms': sorted_ms[math.ceil(len(warm) * 0.95) - 1],
                      'warm_correct_under_900ms': sum(row['choice'] == row['expected'] and row['latency_ms'] < 900 for row in warm)}
            text = json.dumps(report, indent=2) + '\n'
            (args.output_dir / 'worker-smoke.json').write_text(text, encoding='utf-8')
            print(text, end='')
            correct = all(row['choice'] == row['expected'] for row in records)
            replay_passed = not args.runtime_replay or _probe_runtime_replay(
                Path(fixtures), args.output_dir, base + '/v1/chat/completions',
            )
            return int(not (correct and replay_passed))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    raise SystemExit(main())
