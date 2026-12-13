import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.observe_desktop import (
    AnalysisResult,
    ObservationWindow,
    Observer,
    tk,
    validate_region,
)
from game_agent_harness.observer_model import LocalObserverModel, ModelStartupError
from game_agent_harness.window_locator import WindowInfo, list_visible_windows


def test_missing_local_model_is_reported_without_spawning(tmp_path):
    model = LocalObserverModel(tmp_path)
    with pytest.raises(ModelStartupError, match='缺少本机模型文件'):
        model.ensure_url()
    assert model.process is None


def test_video_preview_samples_frames(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    path = tmp_path / 'fixture.avi'
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
    assert video.isOpened()
    try:
        for i in range(45):
            video.write(np.full((48, 64, 3), i, dtype=np.uint8))
    finally:
        video.release()
    observer = Observer()
    seen = []

    def analyze(frame):
        assert frame.raw_bytes.startswith(b'\x89PNG')
        seen.append(frame.frame_id)
        return AnalysisResult('uncertain', 20, 0)

    monkeypatch.setattr(observer, 'analyze', analyze)
    rows = observer.analyze_video(str(path))
    assert [offset for offset, _ in rows] == [0, 2, 4, 6, 8]
    assert seen == ['video_0', 'video_2', 'video_4', 'video_6', 'video_8']


@pytest.mark.parametrize('values', [('0', '0', '0', '360', '3'), ('0', '0', '2000', '360', '3'),
                                   ('-1', '0', '640', '360', '3'), ('0', '0', '640', '360', '11')])
def test_invalid_capture_coordinates(values):
    with pytest.raises(ValueError):
        validate_region(list(values))


def test_window_enumeration_uses_read_only_provider():
    expected = [WindowInfo(42, 'Game Window', (120, 80, 920, 680))]

    class Api:
        def visible_windows(self):
            return expected

    assert list_visible_windows(Api()) == expected


def test_single_frame_desktop_interaction():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f'No graphical Tk session: {exc}')
    root.withdraw()
    image = BytesIO()
    Image.new('RGB', (640, 360), 'skyblue').save(image, format='PNG')
    raw = image.getvalue()
    calls = []

    def capture(clock, region, delay):
        calls.append(('capture', region, delay))
        return CapturedFrame('test', 'test://frame', clock.now_mono_ms(), 640, 360, 'fixture', raw_bytes=raw)

    class Worker:
        def __init__(self, *, url, deadline_ms):
            assert url.startswith('http://127.0.0.1:')
            assert deadline_ms == 3000

        def select_choice(self, **request):
            assert request['image_bytes'] == raw
            assert '冒险岛' in request['plan'].goal
            calls.append(('model', tuple(option.id for option in request['snapshot'].options)))
            return SimpleNamespace(choice='uncertain')

    selected = WindowInfo(42, 'Game Window', (120, 80, 760, 440))
    window = ObservationWindow(root, Observer(capture=capture, worker_factory=Worker),
                              window_provider=lambda: [selected], focus_provider=lambda: selected.hwnd)

    def finish():
        deadline = time.monotonic() + 5
        while window.pending and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert window.pending is None

    try:
        assert window.analyze_button.instate(['disabled'])
        window.window_selector.current(0)
        window.select_window()
        window.fields[4].delete(0, 'end')
        window.fields[4].insert(0, '0')
        window.capture_button.invoke()
        finish()
        assert window.photo is not None
        assert calls == [('capture', selected.region, 0)]
        window.analyze_button.invoke()
        finish()
        assert calls[-1] == ('model', ('gameplay', 'overlay', 'uncertain'))
        assert '无法判断' in window.result.cget('text')
        window.clear_button.invoke()
        assert window.photo is None and window.frame is None
        assert window.analyze_button.instate(['disabled'])
    finally:
        window.close()
        if window.pending:
            finish()
