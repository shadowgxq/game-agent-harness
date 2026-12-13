"""Read-only Windows observation window. Captures only on request, with no input backend."""
from __future__ import annotations

import base64
import json
import time
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from threading import Event
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from game_agent_harness.capture import (
    CapturedFrame,
    CaptureError,
    WindowsDesktopCaptureSource,
)
from game_agent_harness.clock import SystemClock
from game_agent_harness.contracts import (
    CandidateOption,
    CandidateSnapshot,
    Observation,
    Plan,
)
from game_agent_harness.observer_model import LocalObserverModel, ModelStartupError
from game_agent_harness.window_locator import (
    MAPLE_TITLE,
    WindowInfo,
    foreground_window,
    list_visible_windows,
    resolve_window,
)

WINDOW_STATES = {
    "loading_model": "正在加载本机 Qwen…",
    "waiting_focus": "等待目标窗口回到前台",
    "window_missing": "窗口已断开，等待原进程重建窗口",
    "minimized": "窗口已最小化，请还原并切回前台",
    "outside_display": "请将窗口完整移至主屏",
    "waiting_frame": "已连接，正在等待新画面",
    "window_changed": "窗口位置或尺寸变化，正在重新捕获",
    "capture_error": "采集失败，正在重试，请检查主屏范围",
    "connected": "已连接 · 前台",
}

from game_agent_harness.worker import (
    LlamaCppWorkerClient,
    WorkerDeadlineError,
    WorkerError,
)

DEFAULT_WORKER_URL = 'http://127.0.0.1:8080/v1/chat/completions'
OPTIONS = (
    CandidateOption('gameplay', 'report', {}, '可见游戏场景，且未见明显菜单或覆盖层'),
    CandidateOption('overlay', 'report', {}, '可见菜单、暂停画面或覆盖层'),
    CandidateOption('uncertain', 'report', {}, '截取范围不足、不是游戏或无法判断'),
)
LABELS = dict(zip((option.id for option in OPTIONS), ('游戏场景', '菜单或覆盖层', '无法判断')))


def validate_region(values: list[str]) -> tuple[tuple[int, int, int, int], int]:
    try:
        left, top, right, bottom, delay = map(int, values)
    except ValueError:
        raise ValueError('坐标与延时都必须是整数。') from None
    if (not all(0 <= n <= 16384 for n in (left, top, right, bottom))
            or not 0 < right - left <= 1920 or not 0 < bottom - top <= 1080
            or not 0 <= delay <= 10):
        raise ValueError('检查左、上、右、下坐标；最大 1920×1080，延时 0–10 秒。')
    return (left, top, right, bottom), delay


def capture_one(clock: SystemClock, region: tuple[int, int, int, int], delay: int) -> CapturedFrame:
    time.sleep(delay)
    with WindowsDesktopCaptureSource(clock, region=region) as source:
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            frame = source.next_frame()
            if frame is not None and frame.raw_bytes:
                return frame
            time.sleep(0.02)
    raise CaptureError('No frame received')


@dataclass(frozen=True)
class AnalysisResult:
    choice: str
    latency_ms: int
    frame_age_ms: int


class Observer:
    def __init__(self, worker_url=DEFAULT_WORKER_URL, *, capture=capture_one, worker_factory=LlamaCppWorkerClient):
        self.clock = SystemClock()
        self.capture = capture
        self.worker_url = worker_url
        self.model = LocalObserverModel() if worker_url is None else None
        self.worker_factory = worker_factory
        self.cancelled = Event()

    def cancel_startup(self) -> None:
        self.cancelled.set()
        if self.model is not None:
            self.model.cancelled.set()

    def close(self) -> None:
        if self.model is not None:
            self.model.close()

    def take_frame(self, region: tuple[int, int, int, int], delay: int) -> CapturedFrame:
        frame = self.capture(self.clock, region, delay)
        if not frame.raw_bytes or len(frame.raw_bytes) > 16 * 1024 * 1024:
            raise CaptureError('Invalid or oversized frame')
        return frame

    def analyze(self, frame: CapturedFrame) -> AnalysisResult:
        url = self.model.ensure_url() if self.model is not None else self.worker_url
        now = self.clock.now_mono_ms()
        worker = self.worker_factory(url=url, deadline_ms=3000)
        observation = Observation(frame.frame_id, 'local_observer', frame.captured_mono_ms,
                                  'memory-preview.png', unknown_fields=('scene',))
        goal = ('观察对象是《冒险岛》。仅依据这张截图判断是否看得到游戏场景或明显菜单、覆盖层。'
                '不是《冒险岛》、画面不完整或无法判断时，选择 uncertain。不判断操作安全性。')
        plan = Plan('observe', 'local_observer', 1, 1, goal, now, now + 5000)
        snapshot = CandidateSnapshot('preview_categories', 'local_observer', 1,
                                     observation.observation_id, now, OPTIONS)
        started = time.perf_counter()
        choice = worker.select_choice(observation=observation, plan=plan, snapshot=snapshot,
                                      now_mono_ms=now, image_bytes=frame.raw_bytes)
        return AnalysisResult(choice.choice, round((time.perf_counter() - started) * 1000),
                              max(0, now - frame.captured_mono_ms))

    def analyze_video(self, path: str) -> list[tuple[int, AnalysisResult]]:
        """Sample five seek positions; this is a preview, not a PTS-verified evaluation."""
        import cv2

        video = cv2.VideoCapture(path)
        rows = []
        try:
            if not video.isOpened():
                raise CaptureError('无法打开录像。请尝试本地 MP4 或 AVI。')
            for offset in (0, 2, 4, 6, 8):
                if self.cancelled.is_set():
                    break
                if offset and not video.set(cv2.CAP_PROP_POS_MSEC, offset * 1000):
                    break
                ok, pixels = video.read()
                if not ok:
                    break
                height, width = pixels.shape[:2]
                scale = min(1.0, 960 / width, 540 / height)
                if scale < 1:
                    width, height = max(1, round(width * scale)), max(1, round(height * scale))
                    pixels = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
                ok, png = cv2.imencode('.png', pixels)
                if not ok:
                    raise CaptureError('录像画帧无法解码。')
                frame = CapturedFrame(f'video_{offset}', 'offline://preview', self.clock.now_mono_ms(),
                                      width, height, 'offline_preview', raw_bytes=png.tobytes())
                rows.append((offset, self.analyze(frame)))
            if not rows:
                raise CaptureError('没有读到可分析的录像帧。')
            return rows
        finally:
            video.release()


class ObservationWindow:
    def __init__(self, root: tk.Misc, observer: Observer, *, window_provider=list_visible_windows,
                 on_live=None, on_stop=None, on_state=None, focus_provider=foreground_window):
        self.root = root
        self.observer = observer
        self.window_provider = window_provider
        self.focus_provider = focus_provider
        self.target = self.last_target = None
        self.manual = False
        self.on_target = self.on_preview = None
        self.windows: list[WindowInfo] = []
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='local-observer')
        self.pending: Future | None = None
        self.frame: CapturedFrame | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.closing = False
        self.operation = ''
        self.on_live, self.on_stop, self.on_state = on_live, on_stop, on_state
        self.live_running = False
        self.busy_elsewhere = False
        style = ttk.Style(root)
        style.configure('Section.TLabel', font=('Microsoft YaHei UI', 12, 'bold'))
        style.configure('Error.TLabel', foreground='#a52626')
        panel = ttk.Frame(root, padding=20)
        panel.pack(fill='both', expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)
        left = ttk.LabelFrame(panel, text='截图预览', padding=12)
        left.grid(row=2, column=0, sticky='nsew', padx=(0, 12))
        self.preview = ttk.Label(left, text='还没有截取画面', anchor='center')
        self.preview.pack(expand=True, fill='both')
        self.preview.configure(background='#eef4f8', foreground='#576c82')
        self.size = ttk.Label(left, text='选择窗口后自动填入客户区坐标，也可手动调整。', wraplength=460)
        self.size.pack(anchor='w', pady=(8, 0))
        right = ttk.LabelFrame(panel, text='单步操作', padding=12)
        right.grid(row=2, column=1, sticky='nsew')
        self.fields = []
        for i, (label, initial) in enumerate(zip(('左', '上', '右', '下', '延时／秒'), ('0', '0', '640', '360', '3'))):
            ttk.Label(right, text=label).grid(row=i // 4 * 2 + 2, column=i % 4, sticky='w', padx=(0, 5))
            entry = ttk.Entry(right, width=8)
            entry.insert(0, initial)
            entry.grid(row=i // 4 * 2 + 3, column=i % 4, sticky='w', padx=(0, 5), pady=(1, 8))
            self.fields.append(entry)
        controls = ttk.Frame(right)
        controls.grid(row=6, columnspan=4, sticky='w', pady=(2, 10))
        self.capture_button = ttk.Button(controls, text='截取一帧', command=self.start_capture)
        self.analyze_button = ttk.Button(controls, text='分析当前帧', command=self.start_analysis)
        self.clear_button = ttk.Button(controls, text='清空', command=self.clear)
        for column, button in enumerate((self.capture_button, self.analyze_button, self.clear_button)):
            button.grid(row=0, column=column, padx=(0, 5))
        self.video_button = ttk.Button(controls, text='分析录像…', command=self.start_video)
        self.video_button.grid(row=1, column=0, columnspan=3, sticky='w', pady=(6, 0))
        self.live_start_button = ttk.Button(controls, text='运行实时观察', command=self.start_live_observe)
        self.live_start_button.grid(row=2, column=0, padx=(0, 5), pady=(7, 0))
        self.live_stop_button = ttk.Button(controls, text='停止', command=self.on_stop, state='disabled')
        self.live_stop_button.grid(row=2, column=1, padx=(0, 5), pady=(7, 0))
        self.goal = tk.StringVar(root)
        ttk.Label(controls, text="观察目标（可选）").grid(row=4, columnspan=3, sticky="w", pady=(8, 2))
        ttk.Entry(controls, textvariable=self.goal).grid(row=5, columnspan=3, sticky="ew")
        window_row = ttk.Frame(right)
        window_row.grid(row=0, column=0, columnspan=4, sticky='ew', pady=(0, 8))
        self.window_selector = ttk.Combobox(window_row, state='readonly', width=30)
        self.window_selector.pack(side='left', fill='x', expand=True)
        self.window_selector.bind('<<ComboboxSelected>>', self.select_window)
        self.refresh_button = ttk.Button(window_row, text='重新捕获', command=self.refresh_windows)
        self.refresh_button.pack(side='left', padx=(6, 0))
        self.manual_button = ttk.Button(right, text='手动坐标', command=self.manual_region)
        self.manual_button.grid(row=5, column=1, columnspan=2, sticky='w')
        self.status = ttk.Label(right, text='选择目标窗口后可启动实时观察', wraplength=290)
        self.status.grid(row=7, columnspan=4, sticky='w', pady=(0, 12))
        ttk.Separator(right).grid(row=8, columnspan=4, sticky='ew', pady=(0, 12))
        ttk.Label(right, text='模型诊断', style='Section.TLabel').grid(row=9, columnspan=4, sticky='w')
        ttk.Label(right, text='候选：游戏场景 / 菜单或覆盖层 / 无法判断', wraplength=275).grid(row=10, columnspan=4, sticky='w')
        self.result = ttk.Label(right, text='模型结果：—', wraplength=275)
        self.result.grid(row=11, columnspan=4, sticky='w', pady=(8, 12))
        ttk.Label(right, text='单帧分析和实时观察仅使用本机模型。实时观察使用 FakeInput。', wraplength=275).grid(row=12, columnspan=4, sticky='w')
        self.refresh_buttons()
        self.refresh_windows()

    def refresh_windows(self, *, auto_maple=False):
        if self.pending or self.busy_elsewhere or self.closing:
            return
        try:
            windows = self.window_provider()
        except (OSError, AttributeError) as exc:
            self.bind_window([], None)
            self.message(str(exc), error=True)
            return
        window = resolve_window(windows, self.last_target, reconnect=True) if self.last_target else None
        if auto_maple and self.last_target is None and not self.manual:
            matches = [w for w in windows if w.title == MAPLE_TITLE]
            window = matches[0] if len(matches) == 1 else None
        self.bind_window(windows, window)
        return window

    def bind_window(self, windows, window):
        changed = self.target != window
        self.target = window
        self.windows = windows
        self.window_selector.configure(values=[str(w) for w in windows])
        if window:
            self.window_selector.current(windows.index(window))
            self.last_target, self.manual = window, False
            self.apply_window_region(window)
            self.message('窗口已最小化，请还原。' if window.minimized else '已定位客户区。截图时请将目标切到前台。')
        else:
            self.window_selector.set('手动坐标' if self.manual else '请选择目标窗口')
            if not self.manual:
                self.set_region(())
                self.size.configure(text='请选择目标窗口，或点击「手动坐标」。')
            self.message('窗口已断开，请重新选择。' if self.last_target else '请选择目标窗口。', error=bool(self.last_target))
        if changed or not window:
            self.discard_frame()
        self.refresh_buttons()
        if self.on_target:
            self.on_target(window)

    def select_window(self, _event=None):
        index = self.window_selector.current()
        if not self.busy_elsewhere and not self.pending and 0 <= index < len(self.windows):
            self.bind_window(self.windows, self.windows[index])

    def manual_region(self):
        self.last_target, self.manual = None, True
        self.bind_window(self.windows, None)
        self.set_region((0, 0, 640, 360))
        self.message('手动截取主屏固定区域，不跟随窗口。')

    def set_region(self, region):
        for i, field in enumerate(self.fields[:4]):
            field.configure(state='normal')
            field.delete(0, 'end')
            if region:
                field.insert(0, str(region[i]))
            if not self.manual:
                field.configure(state='readonly')

    def apply_window_region(self, window: WindowInfo):
        self.set_region(() if window.minimized else window.region)
        self.size.configure(text=f'已选：{window}')

    def discard_frame(self):
        self.frame = self.photo = None
        self.preview.configure(image='', text='还没有截取画面')
        self.result.configure(text='模型结果：—')
        if self.on_preview:
            self.on_preview(None)

    def message(self, text: str, *, error: bool = False) -> None:
        self.status.configure(text=text, style='Error.TLabel' if error else 'TLabel')

    def refresh_buttons(self) -> None:
        live_running = self.live_running
        busy = self.pending is not None or live_running or self.closing or self.busy_elsewhere
        self.window_selector.configure(state='disabled' if busy else 'readonly')
        for button in (self.refresh_button, self.manual_button, self.video_button):
            button.configure(state='disabled' if busy else 'normal')
        self.analyze_button.configure(state='normal' if self.frame is not None and not busy else 'disabled')
        can_clear = self.frame is not None or self.result.cget('text') != '模型结果：—'
        self.clear_button.configure(state='normal' if can_clear and not busy else 'disabled')
        has_window = 0 <= self.window_selector.current() < len(self.windows)
        can_capture = self.manual or (has_window and not self.windows[self.window_selector.current()].minimized)
        self.capture_button.configure(state='normal' if can_capture and not busy else 'disabled')
        self.live_start_button.configure(state='normal' if self.on_live and has_window and not busy else 'disabled')
        self.live_stop_button.configure(state='normal' if live_running and not self.closing else 'disabled')

    def clear(self):
        self.discard_frame()
        if self.target and not self.manual and self.window_selector.current() >= 0:
            self.apply_window_region(self.target)
        self.message('已清空。')
        self.refresh_buttons()

    def capture_window(self, target, delay):
        if self.observer.cancelled.wait(delay):
            raise CaptureError('截图已取消。')

        def current():
            window = resolve_window(self.window_provider(), target)
            if not window or window.minimized or self.focus_provider() != window.hwnd:
                raise CaptureError('窗口已关闭、最小化或不在前台，请重新捕获。')
            return window

        window = current()
        region, _ = validate_region([*map(str, window.region), '0'])
        frame = self.observer.take_frame(region, 0)
        if current() != window:
            raise CaptureError('截图期间窗口发生变化，已丢弃画面。')
        return frame, window

    def start_capture(self):
        if self.pending or self.closing or self.busy_elsewhere:
            return
        target = None if self.manual else self.refresh_windows()
        if not self.manual and (not target or target.minimized):
            return
        try:
            region, delay = validate_region([entry.get() for entry in self.fields])
        except ValueError as exc:
            self.message(str(exc), error=True)
            return
        self.discard_frame()
        self.message(f'{delay} 秒后截取，请切回目标窗口并避开敏感内容。')
        if target:
            self.submit('capture', lambda: self.capture_window(target, delay))
        else:
            self.submit('capture', lambda: (self.observer.take_frame(region, delay), None))

    def start_analysis(self) -> None:
        frame = self.frame
        if frame is None or self.pending or self.closing:
            return
        self.result.configure(text='模型结果：—')
        self.message('正在分析；首次需要加载本机视觉模型…')
        self.submit('analysis', lambda: self.observer.analyze(frame))

    def start_video(self) -> None:
        if self.pending or self.closing:
            return
        path = filedialog.askopenfilename(parent=self.root, title='选择授权的《冒险岛》录像',
                                         filetypes=[('MP4 / AVI / MKV', '*.mp4 *.avi *.mkv'), ('所有文件', '*.*')])
        if not path or not messagebox.askokcancel('确认内容', '仅分析有权使用且不含聊天、账号或验证码的录像。继续？', parent=self.root):
            return
        self.clear()
        self.message('正在抽样分析录像；首次需要加载本机模型…')
        self.submit('video', lambda: self.observer.analyze_video(path))

    def start_live_observe(self) -> None:
        target = self.refresh_windows()
        if self.on_live and target:
            self.on_live(target)

    def show_bitmap(self, bitmap):
        if self.on_preview:
            self.on_preview(bitmap.copy())
        width = self.preview.winfo_width()
        bitmap.thumbnail((min(585, width) if width > 1 else 585, 400))
        self.photo = ImageTk.PhotoImage(bitmap, master=self.root)
        self.preview.configure(image=self.photo, text='')

    def live_event(self, line: str) -> str:
        """Return a log line without including any preview pixels."""
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return '预览数据不完整，已丢弃。\n' if 'preview_png_base64' in line else line
        if not isinstance(event, dict):
            return line
        image_b64 = event.pop('preview_png_base64', None)
        if event.get('type') == 'window':
            state = event.get('state')
            if state != 'connected':
                self.discard_frame()
            elif self.target and event.get('region'):
                window = WindowInfo(event['hwnd'], self.target.title, tuple(event['region']), self.target.pid)
                windows = [w for w in self.windows if w.hwnd not in (window.hwnd, self.target.hwnd)]
                self.bind_window([window, *windows], window)
            self.message(WINDOW_STATES.get(state, state))
        elif event.get('type') == 'preview':
            if image_b64:
                with Image.open(BytesIO(base64.b64decode(image_b64))) as bitmap:
                    self.show_bitmap(bitmap)
            self.message(f"仅预览 · 第 {event.get('tick')} 帧 · 未调用模型")
            return ''
        elif event.get('type') == 'armed':
            self.message(f"运行中 · 规划器 {event.get('manager_model') or event.get('manager_provider')} · {event.get('plan_goal', '')}")
        elif event.get('type') == 'tick':
            if image_b64:
                with Image.open(BytesIO(base64.b64decode(image_b64))) as bitmap:
                    self.show_bitmap(bitmap)
            self.result.configure(text=(
                f"第 {event.get('tick')} 帧 · {event.get('guard_state')}\n"
                f"Qwen 选择：{event.get('worker_choice') or event.get('worker_status') or '等待结果'}"
            ))
            self.message(f"实时观察「{event.get('window_title')}」· 未发送系统输入")
        elif event.get('status'):
            self.result.configure(text=(
                f"结束 · 帧数 {event.get('frames_processed')} · 停止原因 {event.get('stop_event')}\n"
                f"Qwen 有效选择 {sum(row.get('status') == 'ok' for row in event.get('worker_audit', []))}"
            ))
        return json.dumps(event, ensure_ascii=False) + '\n'

    def submit(self, operation: str, task: Callable) -> None:
        self.operation = operation
        self.pending = self.executor.submit(task)
        if self.on_state:
            self.on_state()
        self.refresh_buttons()
        self.root.after(45, self.poll)

    def poll(self) -> None:
        future = self.pending
        if future is None:
            return
        if not future.done():
            self.root.after(45, self.poll)
            return
        self.pending = None
        if self.closing:
            self.close()
            return
        try:
            result = future.result()
            if self.operation == 'model':
                self.message(f'本机模型已启动 · {result}')
            elif self.operation == 'capture':
                result, window = result
                if window and window != self.target:
                    self.bind_window([window, *[w for w in self.windows if w.hwnd != window.hwnd]], window)
                with Image.open(BytesIO(result.raw_bytes)) as bitmap:
                    self.show_bitmap(bitmap)
                self.frame = result
                self.size.configure(text=f'{result.width} × {result.height} · 单帧保存在内存中')
                self.message('已截取。确认画面没有敏感内容后再点击分析。')
            elif self.operation == 'video':
                rows = '\n'.join(f'约 {offset} 秒：{LABELS[item.choice]} · {item.latency_ms} ms' for offset, item in result)
                self.result.configure(text=f'录像抽样结果（{len(result)} 帧）\n{rows}')
                self.message('自动分析完成；未向游戏发送输入。')
            else:
                self.result.configure(text=f'模型结果：{LABELS[result.choice]}｜{result.latency_ms} ms｜截取于 {result.frame_age_ms / 1000:.1f} 秒前')
                self.message('分析完成；未执行任何游戏输入。')
        except WorkerDeadlineError:
            self.message('本机模型请求超时，没有执行操作。', error=True)
        except ModelStartupError as exc:
            self.message(str(exc), error=True)
        except WorkerError:
            self.message('未收到有效模型结果。可重试；若指定了外部模型，请检查本机服务。', error=True)
        except (CaptureError, OSError, ValueError, ImportError) as exc:
            if self.operation == 'video':
                self.message(str(exc) if isinstance(exc, CaptureError) else '无法读取录像，请尝试本地 MP4 或 AVI。', error=True)
            else:
                if self.operation == 'capture' and not self.manual:
                    self.refresh_windows()
                self.message(f'未取得有效画面。{exc}', error=True)
        finally:
            self.refresh_buttons()
            if self.on_state:
                self.on_state()

    def close(self) -> None:
        self.closing = True
        self.observer.cancel_startup()
        if self.pending is not None:
            self.message('正在等待当前单步操作收尾，不再开始新的操作。')
            self.refresh_buttons()
            return
        self.finish_close()

    def finish_close(self) -> None:
        self.observer.cancel_startup()
        self.frame = self.photo = None
        self.executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.observer.close()
        finally:
            self.root.winfo_toplevel().destroy()
