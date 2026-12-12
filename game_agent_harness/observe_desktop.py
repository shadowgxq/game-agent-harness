"""Read-only Windows observation window. Captures only on request, with no input backend."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from threading import Event
from typing import Callable
import argparse
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from game_agent_harness.capture import CaptureError, CapturedFrame, WindowsDesktopCaptureSource
from game_agent_harness.clock import SystemClock
from game_agent_harness.contracts import CandidateOption, CandidateSnapshot, Observation, Plan
from game_agent_harness.observer_model import LocalObserverModel, ModelStartupError
from game_agent_harness.worker import LlamaCppWorkerClient, WorkerDeadlineError, WorkerError
from game_agent_harness.window_locator import WindowInfo, list_visible_windows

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
    def __init__(self, root: tk.Tk, observer: Observer, *, window_provider=list_visible_windows):
        self.root = root
        self.observer = observer
        self.window_provider = window_provider
        self.windows: list[WindowInfo] = []
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='local-observer')
        self.pending: Future | None = None
        self.frame: CapturedFrame | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.closing = False
        self.operation = ''
        root.title('冒险岛 · 本地观察台')
        root.geometry('1020x590')
        root.minsize(850, 500)
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(root)
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 21, 'bold'))
        style.configure('Section.TLabel', font=('Microsoft YaHei UI', 12, 'bold'))
        style.configure('Error.TLabel', foreground='#a52626')
        panel = ttk.Frame(root, padding=20)
        panel.pack(fill='both', expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)
        ttk.Label(panel, text='冒险岛 · 本地观察台', style='Title.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(panel, text='只读 · 单帧 · 不接管键鼠').grid(row=1, column=0, sticky='w', pady=(2, 14))
        left = ttk.LabelFrame(panel, text='截图预览', padding=12)
        left.grid(row=2, column=0, sticky='nsew', padx=(0, 12))
        self.preview = ttk.Label(left, text='还没有截取画面', anchor='center')
        self.preview.pack(expand=True, fill='both')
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
        window_row = ttk.Frame(right)
        window_row.grid(row=0, column=0, columnspan=4, sticky='ew', pady=(0, 8))
        self.window_selector = ttk.Combobox(window_row, state='readonly', width=30)
        self.window_selector.pack(side='left', fill='x', expand=True)
        self.window_selector.bind('<<ComboboxSelected>>', self.select_window)
        ttk.Button(window_row, text='刷新窗口', command=self.refresh_windows).pack(side='left', padx=(6, 0))
        self.status = ttk.Label(right, text='等待手动截取或选择离线录像', wraplength=275)
        self.status.grid(row=7, columnspan=4, sticky='w', pady=(0, 12))
        ttk.Separator(right).grid(row=8, columnspan=4, sticky='ew', pady=(0, 12))
        ttk.Label(right, text='模型诊断', style='Section.TLabel').grid(row=9, columnspan=4, sticky='w')
        ttk.Label(right, text='候选：游戏场景 / 菜单或覆盖层 / 无法判断', wraplength=275).grid(row=10, columnspan=4, sticky='w')
        self.result = ttk.Label(right, text='模型结果：—', wraplength=275)
        self.result.grid(row=11, columnspan=4, sticky='w', pady=(8, 12))
        ttk.Label(right, text='没有游戏场景标定。分类不是安全判断，也不会触发动作。截图仅在内存中，只有点击分析才会发送到本机模型。', wraplength=275).grid(row=12, columnspan=4, sticky='w')
        self.refresh_buttons()
        self.refresh_windows()

    def refresh_windows(self) -> None:
        try:
            self.windows = self.window_provider()
        except (OSError, AttributeError) as exc:
            self.windows = []
            self.message(str(exc), error=True)
        self.window_selector.configure(values=[str(window) for window in self.windows])
        if self.windows:
            self.window_selector.set('请选择目标窗口')
            self.message(f'发现 {len(self.windows)} 个可见窗口。请选择目标窗口后截图。')
        else:
            self.window_selector.set('未发现可选窗口')

    def select_window(self, _event=None) -> None:
        index = self.window_selector.current()
        if 0 <= index < len(self.windows):
            self.apply_window_region(self.windows[index])

    def apply_window_region(self, window: WindowInfo) -> None:
        left, top, right, bottom = window.region
        for field, value in zip(self.fields[:4], (left, top, right, bottom)):
            field.delete(0, 'end')
            field.insert(0, str(value))
        self.size.configure(text=f'已选：{window.title} · 客户区 {window.width}×{window.height}')

    def message(self, text: str, *, error: bool = False) -> None:
        self.status.configure(text=text, style='Error.TLabel' if error else 'TLabel')

    def refresh_buttons(self) -> None:
        busy = self.pending is not None or self.closing
        for button in (self.capture_button, self.video_button):
            button.configure(state='disabled' if busy else 'normal')
        self.analyze_button.configure(state='normal' if self.frame is not None and not busy else 'disabled')
        can_clear = self.frame is not None or self.result.cget('text') != '模型结果：—'
        self.clear_button.configure(state='normal' if can_clear and not busy else 'disabled')

    def clear(self) -> None:
        self.frame = self.photo = None
        self.preview.configure(image='', text='还没有截取画面')
        index = self.window_selector.current()
        if 0 <= index < len(self.windows):
            self.apply_window_region(self.windows[index])
        else:
            self.size.configure(text='可手动输入主显示器像素坐标，或刷新可见窗口列表。')
        self.result.configure(text='模型结果：—')
        self.message('已清空。')
        self.refresh_buttons()

    def start_capture(self) -> None:
        if self.pending or self.closing:
            return
        try:
            region, delay = validate_region([entry.get() for entry in self.fields])
        except ValueError as exc:
            self.message(str(exc), error=True)
            return
        self.clear()
        self.message(f'{delay} 秒后截取，可切回游戏。请避开敏感内容。')
        self.submit('capture', lambda: self.observer.take_frame(region, delay))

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

    def submit(self, operation: str, task: Callable) -> None:
        self.operation = operation
        self.pending = self.executor.submit(task)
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
            if self.operation == 'capture':
                with Image.open(BytesIO(result.raw_bytes)) as bitmap:
                    bitmap.thumbnail((585, 400))
                    self.photo = ImageTk.PhotoImage(bitmap, master=self.root)
                self.frame = result
                self.preview.configure(image=self.photo, text='')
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
                self.message('未取得有效画面。确认桌面可见、坐标位于主输出内，并尝试让游戏画面更新。', error=True)
        finally:
            self.refresh_buttons()

    def close(self) -> None:
        self.closing = True
        self.observer.cancel_startup()
        if self.pending is not None:
            self.message('正在等待当前单步操作收尾，不再开始新的操作。')
            self.refresh_buttons()
            return
        self.frame = self.photo = None
        self.executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.observer.close()
        finally:
            self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-url', help='Reuse an existing loopback Worker instead of starting one')
    args = parser.parse_args()
    try:
        if args.worker_url is not None:
            LlamaCppWorkerClient(url=args.worker_url)  # Refuse remote endpoints before any frame exists.
        root = tk.Tk()
    except (WorkerError, ValueError, tk.TclError) as exc:
        parser.exit(2, f'无法启动观察台：{exc}\n')
    ObservationWindow(root, Observer(args.worker_url))
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
