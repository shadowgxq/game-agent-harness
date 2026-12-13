"""Single local desktop client for Game Agent Harness."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import queue
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from urllib.parse import urlsplit

from PIL import ImageTk

from scripts.maple_controls import WorkbenchControls

from .config import load_runtime_config
from .manager import ManagerError, role_settings
from .observe_desktop import ObservationWindow, Observer
from .window_locator import (
    MAPLE_TITLE,
    enable_per_monitor_dpi_awareness,
    maple_window,
    request_maple_foreground,
)
from .workbench_job import Job
from .workbench_tasks import (
    GROUPS,
    MAPLE_DEFAULTS,
    MAPLE_WINDOW_TASKS,
    ROOT,
    SERVER,
    TASKS,
    TRAINER,
    Field,
    Task,
    build_command,
    cli,
    display_command,
    interpreter,
)
from .worker import LlamaCppWorkerClient, WorkerError

NAVY, DARK, TEAL = "#142337", "#0e1b2b", "#087e75"
TEXT, MUTED, LINE = "#16293f", "#576c82", "#dde5ec"
BG, LIGHT, MINT = "#f3f6fa", "#e1f5f1", "#66e0c4"
FONT = "Microsoft YaHei UI"
MONO = "Consolas"
OBSERVE = "画面观察"
TASK_STOPS = {
    "manual_takeover": ("已停止", "已按 F12 退出，键鼠已释放。"),
    "unreadable_hud": ("状态栏不清晰", "无法识别等级区域。请检查界面缩放和遮挡。"),
    "manager_required_offline": ("Manager 未启用", "当前步骤需要 Manager 决策。可在窗口任务中开启 Sol 与 Luna 云端规划后重试。"),
    "completion_unverified": ("未确认完成", "当前证据不足以确认目标已完成。请核对场景和任务目标。"),
    "stale_observation": ("画面过期", "未及时取得新画面，已停止操作。请检查实时预览是否持续更新。"),
}
PRESETS = {
    "观察当前画面": ("observation", "判断当前可见状态和下一步需要核对的证据"),
    "移动": ("navigation", "观察平台，移动到目标附近并站稳"),
    "训练": ("training", MAPLE_DEFAULTS["instruction"]),
}


def cloud_roles():
    return role_settings(load_runtime_config(ROOT / "configs/ori2.yaml").manager, ROOT / ".env")


def _f12_down():
    return sys.platform == "win32" and bool(ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000)


def label(parent, text, size=10, color=TEXT, bold=False, **kwargs):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, bd=0,
                    font=(FONT, size, "bold" if bold else "normal"), **kwargs)


def button(parent, text, command, *, bg=BG, fg=TEXT, **kwargs):
    return tk.Button(parent, text=text, command=command, font=(FONT, 10), bg=bg, fg=fg,
                     activebackground=LIGHT, activeforeground=TEAL, disabledforeground="#91a3b3",
                     cursor="hand2", relief="flat", bd=0, padx=12, pady=3, **kwargs)


class Switch(tk.Frame):
    """A keyboard-accessible toggle backed by the same StringVar as the command preview."""

    def __init__(self, parent, text, variable):
        super().__init__(parent, bg="white", takefocus=True, cursor="hand2",
                         highlightthickness=1, highlightbackground="white", highlightcolor=TEAL)
        self.variable = variable
        self.track = tk.Canvas(self, width=40, height=22, bg="white", bd=0, highlightthickness=0)
        self.track.pack(side="left")
        self.state_label = label(self, "", 9, bold=True)
        self.state_label.pack(side="left", padx=(7, 12))
        label(self, text).pack(side="left")
        for widget in (self, *self.winfo_children()):
            widget.bind("<Button-1>", self.toggle)
        self.bind("<space>", self.toggle)
        self.trace = variable.trace_add("write", self.draw)
        self.draw()

    def toggle(self, event=None):
        self.focus_set()
        self.variable.set("" if self.variable.get() == "1" else "1")
        return "break"

    def draw(self, *_):
        enabled = self.variable.get() == "1"
        color = TEAL if enabled else "#91a3b3"
        self.track.delete("all")
        for x in (0, 18):
            self.track.create_oval(x, 0, x + 22, 22, fill=color, outline="")
        self.track.create_rectangle(11, 0, 29, 22, fill=color, outline="")
        x = 21 if enabled else 3
        self.track.create_oval(x, 3, x + 16, 19, fill="white", outline="")
        self.state_label.configure(text="已开" if enabled else "已关", fg=TEAL if enabled else MUTED)

    def destroy(self):
        self.variable.trace_remove("write", self.trace)
        super().destroy()


class ScrollArea(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg="white")
        self.canvas = tk.Canvas(self, highlightthickness=0, bg="white")
        self.bar = ttk.Scrollbar(self, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")
        self.body = tk.Frame(self.canvas, bg="white")
        self.item = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.canvas.bind("<Configure>", self.resize)
        self.body.bind("<Configure>", self.resize)

    def resize(self, event=None):
        width = self.canvas.winfo_width()
        height = max(self.body.winfo_reqheight(), self.canvas.winfo_height())
        self.canvas.itemconfigure(self.item, width=width)
        self.canvas.configure(scrollregion=(0, 0, width, height))


class WindowBar(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=parent["bg"])
        self.app = app
        self.selector = ttk.Combobox(self, state="readonly", width=26)
        self.selector.pack(side="left", fill="x", expand=True)
        self.selector.bind("<<ComboboxSelected>>", self.pick)
        self.reconnect = button(self, "重新捕获", app.recapture, bg=LIGHT, fg=TEAL)
        self.reconnect.pack(side="left", padx=(6, 0))
        self.sync()

    def pick(self, event=None):
        obs = self.app.observation
        i = self.selector.current()
        if 0 <= i < len(obs.windows):
            obs.bind_window(obs.windows, obs.windows[i])

    def sync(self):
        obs = self.app.observation
        self.selector.configure(values=[str(w) for w in obs.windows])
        if obs.target in obs.windows:
            self.selector.current(obs.windows.index(obs.target))
        else:
            self.selector.set("窗口已断开，请重新选择" if obs.last_target else "选择目标窗口")

    def refresh(self, busy):
        self.selector.configure(state="disabled" if busy else "readonly")
        self.reconnect.configure(state="disabled" if busy else "normal")


class TaskHome(tk.Frame):
    """Prompt first. Plans are suggestions and never become shell commands."""

    def __init__(self, app):
        super().__init__(app.root, bg=BG)
        self.app = app
        bar = tk.Frame(self, bg=NAVY, padx=28, pady=13)
        bar.pack(fill="x")
        label(bar, "›_", 16, MINT, True).pack(side="left")
        label(bar, "Game Agent", 13, "white", True).pack(side="left", padx=12)
        label(bar, "冒险岛 N", 10, "#bfccdc").pack(side="left", padx=6)
        self.tools_button = button(bar, "工具箱   →", lambda: app.select(app.group), bg="#283e55", fg="white")
        self.tools_button.pack(side="right")
        center = tk.Frame(self, bg=BG, width=884)
        center.pack(expand=True, fill="y", pady=(16, 10))
        center.pack_propagate(False)
        panel = tk.Frame(center, bg="white", padx=14, pady=12, highlightthickness=1, highlightbackground=LINE)
        panel.pack(fill="x", pady=(0, 14))
        preview = tk.Frame(panel, bg=DARK, width=305, height=162)
        preview.pack(side="left", padx=(0, 18))
        preview.pack_propagate(False)
        self.picture = label(preview, "尚未开启预览", color="#cad7e6")
        self.picture.pack(fill="both", expand=True)
        label(panel, "目标窗口", 11, bold=True).pack(anchor="w")
        self.windows = WindowBar(panel, app)
        self.windows.pack(fill="x", pady=(6, 8))
        actions = tk.Frame(panel, bg="white")
        actions.pack(fill="x")
        self.watch = button(actions, "实时预览", self.toggle_preview, bg=TEAL, fg="white")
        self.watch.pack(side="left")
        button(actions, "画面观察 →", lambda: app.select(OBSERVE), bg="white", fg=TEAL).pack(side="left", padx=6)
        self.demo = button(actions, "玩家示范采集 →", self.open_demo, bg=LIGHT, fg=TEAL)
        self.demo.pack(side="left")
        self.connection = label(panel, "先选择窗口，再开启预览。请保持目标在前台。", color=MUTED,
                                anchor="w", justify="left", wraplength=494)
        self.connection.pack(fill="x", pady=(7, 0))
        label(center, "想让角色做什么？", 16, bold=True).pack(anchor="w", pady=(0, 9))
        chips = tk.Frame(center, bg=BG)
        chips.pack(fill="x", pady=(0, 12))
        self.chips = {}
        for title, (scope, text) in PRESETS.items():
            item = button(chips, title, lambda value=text, mode=scope: self.fill(value, mode), bg="white")
            item.pack(side="left", padx=(0, 8), ipady=1)
            self.chips[text] = item
        box = tk.Frame(center, bg="white", highlightthickness=1, highlightbackground=LINE, padx=20, pady=15)
        box.pack(fill="x")
        self.prompt = tk.Text(box, height=3, font=(FONT, 12), wrap="char", undo=True, bd=0,
                              highlightthickness=0, fg=TEXT, insertbackground=TEAL, spacing3=5)
        self.prompt.pack(fill="x")
        self.prompt.bind("<Control-Return>", app.shortcut)
        self.prompt.insert("1.0", MAPLE_DEFAULTS["instruction"])
        self.prompt.tag_add("sel", "1.0", "end-1c")
        self.scope = tk.StringVar(self, value=MAPLE_DEFAULTS["scope"])
        row = tk.Frame(center, bg=BG)
        row.pack(fill="x", pady=15)
        for value, title in (("observation","只观察"), ("navigation","移动与任务提示"), ("training","当前地图训练")):
            ttk.Radiobutton(row, text=title, value=value, variable=self.scope).pack(side="left", padx=6)
        self.start = button(row, "▶  开始任务", lambda: self.configure_task("start"), bg=TEAL, fg="white")
        self.start.pack(side="right")
        self.next = button(row, "配置窗口任务  →", self.configure_task, bg="white", fg=TEAL)
        self.next.pack(side="right", padx=8)
        self.quick = button(row, "只读运行", lambda: self.configure_task("read_only"), bg="white", fg=TEAL)
        self.quick.pack(side="right")
        label(center, "默认持续练级，失焦后尝试自动切回。按 F12 停止。启动前会确认云端调用和真实键鼠。", color=MUTED).pack(anchor="w")
        try:
            roles, endpoint = cloud_roles()
            text = "     ".join(f"{k.title()}  {v}" for k,v in roles.items()) + "    ·    " + urlsplit(endpoint).hostname
        except ManagerError:
            text = "云端配置无效，仍可使用本机观察"
        label(center, text, color=MUTED).pack(anchor="w", pady=8)

    def fill(self, value, scope=None):
        if scope is not None:
            self.scope.set(scope)
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", value)
        self.prompt.focus_set()

    def show_preview(self, bitmap):
        self.photo = None
        if bitmap:
            bitmap.thumbnail((305, 162))
            self.photo = ImageTk.PhotoImage(bitmap, master=self)
        self.picture.configure(image=self.photo or "", text="" if bitmap else "等待预览画面")

    def toggle_preview(self):
        if self.app.job:
            self.app.stop()
            return
        target = self.app.recapture()
        if target:
            self.app.start_live(target, preview_only=True)

    def open_demo(self):
        self.app.select("数据处理")
        self.app.show(TASKS["demo"])
        self.app.variables["demo", "goal"].set(self.prompt.get("1.0", "end-1c").strip() or MAPLE_DEFAULTS["instruction"])

    def configure_task(self, action="configure"):
        value = self.prompt.get("1.0", "end-1c").strip()
        if not value:
            self.connection.configure(text="请先填写任务目标。")
            self.prompt.focus_set()
            return
        if self.app.observation.pending:
            return
        if self.app.job:
            if self.app.job.observe and not self.app.job.stopping:
                self.app.after_preview = (value, self.scope.get(), action)
                self.app.stop()
            return
        self.open_task(value, self.scope.get(), action)

    def open_task(self, value, scope, action):
        self.app.select("窗口任务")
        self.app.show(TASKS["maple"])
        self.app.reset()
        self.app.load_preferences()
        self.app.variables["maple", "instruction"].set(value)
        self.app.variables["maple", "scope"].set(scope)
        if action == "read_only":
            for name in ("live-input", "cloud"):
                self.app.variables["maple", name].set("")
        if action in ("start", "read_only"):
            self.app.run()

    def refresh(self, busy):
        self.windows.refresh(busy)
        watching = self.app.job and self.app.job.observe
        enabled = not busy or (watching and not self.app.job.stopping)
        self.demo.configure(state="disabled" if busy else "normal")
        for item in (self.start, self.next, self.quick):
            item.configure(state="normal" if enabled else "disabled")
        self.watch.configure(text="停止预览" if watching else "实时预览",
                             state="normal" if enabled else "disabled")


class Workbench:
    def __init__(self, root: tk.Tk, worker_url=None):
        self.root = root
        self.job: Job | None = None
        self.demo_controls = WorkbenchControls()
        self.last_model_url = None
        self.closing = False
        self.group = ""
        self.variables = {}
        self.active = {group: tasks[0] for group, tasks in GROUPS.items()}
        self.nav = {}
        self.rows = {}
        self.worker_url = worker_url
        self.task = TASKS["doctor"]
        self.launched = None
        self.training_report = []
        self.paused = {}
        self.after_preview = None
        self.task_windows = None
        self.preferences = ROOT / "data/workbench.json"
        root.title("Game Agent  ·  本地工作台")
        root.configure(bg=BG)
        root.geometry(f"{min(1250, root.winfo_screenwidth()-48)}x{min(850, root.winfo_screenheight()-90)}")
        root.minsize(990, 640)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.tk.call("tk", "scaling", min(1.46, float(root.tk.call("tk", "scaling"))))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background="white", foreground=TEXT)
        style.configure("TEntry", padding=6, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        style.map("TEntry", bordercolor=[("focus", TEAL)])
        style.configure("TCombobox", padding=5, arrowsize=14)
        style.configure("TButton", padding=(7, 5), background=BG, borderwidth=0)
        style.configure("Vertical.TScrollbar", arrowsize=11, troughcolor="white", background=LINE)
        self.tools = tk.Frame(root, bg=BG)
        self.sidebar()
        main = tk.Frame(self.tools, bg=BG)
        main.pack(fill="both", expand=True, padx=22, pady=(16, 20))
        top = tk.Frame(main, bg=BG)
        top.pack(fill="x", pady=(0, 14))
        button(top, "←  任务首页", self.go_home, bg=LIGHT, fg=TEAL).pack(side="left", padx=(0, 14))
        self.heading = label(top, "", 18, bold=True)
        self.heading.pack(side="left")
        for text, folder in (("报告目录", "reports"), ("数据目录", "data"), ("项目目录", ".")):
            button(top, text, lambda f=folder: self.open_folder(f), fg=MUTED).pack(side="right")
        split = tk.PanedWindow(main, orient="vertical", bg=BG, bd=0, sashwidth=12, opaqueresize=True)
        split.pack(fill="both", expand=True)
        middle = tk.Frame(split, bg="white", highlightbackground=LINE, highlightthickness=1)
        split.add(middle, minsize=320, stretch="always")
        self.terminal(split)
        self.tasks = tk.Frame(middle, bg=LINE)
        self.menu = tk.Frame(self.tasks, bg="#fafdff", width=190)
        self.menu.pack_propagate(False)
        self.menu.pack(side="left", fill="y", padx=(0, 1))
        detail = tk.Frame(self.tasks, bg="white")
        detail.pack(fill="both", expand=True)
        self.footer(detail)
        self.form = ScrollArea(detail)
        self.form.pack(fill="both", expand=True)
        self.viewer = ScrollArea(middle)
        observer = Observer(worker_url)
        if observer.model:
            observer.model.port = 8080
        self.observation = ObservationWindow(self.viewer.body, observer, on_live=self.start_live,
                                             on_stop=self.stop, on_state=self.observer_state)
        self.root.bind_all("<MouseWheel>", self.scroll)
        self.home = TaskHome(self)
        self.observation.on_target = self.target_changed
        self.observation.on_preview = self.home.show_preview
        self.root.bind("<Control-Return>", self.shortcut)
        self.root.bind("<F12>", self.stop_live_task)
        self.select("脚本运行")
        self.go_home()
        self.recapture()
        self.write("工作台已就绪。点击「运行任务」或按 Ctrl + Enter 执行所选脚本。\n", "muted")
        self.timer = root.after(80, self.poll)

    def load_preferences(self, command="maple"):
        try:
            saved = json.loads(self.preferences.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return
        if isinstance(saved, dict):
            for name in ("key-preset", "character"):
                if (command, name) in self.variables and isinstance(saved.get(name), str) and saved[name]:
                    self.variables[command, name].set(saved[name])

    def save_preferences(self, values):
        prefs = {k: values[k] for k in ("key-preset", "character")}
        try:
            self.preferences.parent.mkdir(exist_ok=True)
            self.preferences.write_text(json.dumps(prefs, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            self.write(f"未能保存本机偏好  {exc}\n", "error")

    def target_changed(self, window):
        self.demo_controls.select(window)
        self.home.windows.sync()
        if self.task_windows:
            self.task_windows.sync()
        self.home.connection.configure(text=self.observation.status.cget("text"))
        if self.task.command in MAPLE_WINDOW_TASKS:
            self.update_preview()

    def recapture(self):
        return self.observation.refresh_windows(auto_maple=True)

    def focus_at_startup(self):
        """Run once after Tk maps the home page. Never follow a replacement window."""
        if self.closing or self.job or self.observation.pending or not self.home.winfo_manager():
            return
        target = self.observation.target
        if not target or target.title != MAPLE_TITLE:
            return
        try:
            current = maple_window(self.observation.window_provider())
            if (current.hwnd, current.pid) != (target.hwnd, target.pid):
                return
            request_maple_foreground(current)
        except (OSError, ValueError) as exc:
            self.home.connection.configure(text=f"未自动切换游戏窗口，{exc}")
            return
        self.root.after(350, lambda: self.check_startup_focus(target))

    def check_startup_focus(self, target):
        if self.closing or self.job or self.observation.pending or self.observation.target != target:
            return
        current = self.recapture()
        if current and (current.hwnd, current.pid) == (target.hwnd, target.pid):
            focused = not current.minimized and self.observation.focus_provider() == current.hwnd
            self.home.connection.configure(text="游戏已在前台，尚未启动任务。" if focused else
                                           "已定位游戏。启动任务时会再次尝试切到前台。")

    def go_home(self):
        if (self.job and not self.job.observe) or self.observation.pending:
            self.write("当前任务结束后可返回首页。\n", "muted")
            return
        self.tools.pack_forget()
        self.home.pack(fill="both", expand=True)
        self.home.prompt.focus_set()

    def shortcut(self, event):
        if self.home.winfo_manager():
            self.home.configure_task()
        elif self.group != OBSERVE:
            self.run()
        return "break"

    def sidebar(self):
        side = tk.Frame(self.tools, bg=NAVY, width=194)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        logo = tk.Frame(side, bg=NAVY)
        logo.pack(fill="x", padx=16, pady=(22, 28))
        mark = tk.Canvas(logo, width=34, height=34, bg=MINT, highlightthickness=0)
        mark.pack(side="left")
        mark.create_line(7, 9, 14, 16, 7, 23, width=3, fill=NAVY)
        mark.create_line(16, 23, 26, 23, width=3, fill=NAVY)
        label(logo, "Game Agent", 11, "white", True).pack(side="left", padx=8)
        label(side, "工作区", 9, "#93a9be").pack(anchor="w", padx=22, pady=(0, 8))
        for i, name in enumerate([*GROUPS, OBSERVE], start=1):
            item = button(side, f" {i:02}     {name}", lambda g=name: self.select(g),
                          bg=NAVY, fg="#cedae7", anchor="w")
            item.pack(fill="x", padx=10, pady=2, ipady=4)
            self.nav[name] = item
        box = tk.Frame(side, bg="#20344a")
        box.pack(side="bottom", fill="x", padx=12, pady=18)
        label(box, "本机视觉模型", 10, "white", True).pack(anchor="w", padx=12, pady=(12, 4))
        self.model_state = label(box, "", 9, MINT)
        self.model_state.pack(anchor="w", padx=12, pady=(0, 10))
        self.model_button = button(box, "启动服务", self.toggle_model, bg="#314b63", fg="white")
        self.model_button.pack(fill="x", padx=10, pady=(0, 10))

    def footer(self, parent):
        pane = tk.Frame(parent, bg="white", padx=22, pady=12)
        pane.pack(side="bottom", fill="x")
        tk.Frame(parent, bg=LINE, height=1).pack(side="bottom", fill="x")
        self.run_button = button(pane, "▶   运行任务", self.run, bg=TEAL, fg="white")
        self.run_button.pack(side="right", padx=(16, 0), ipady=6)
        bar = tk.Frame(pane, bg="white")
        bar.pack(fill="x")
        label(bar, "命令预览", 9, MUTED, True).pack(side="left")
        button(bar, "复制命令", self.copy_command, bg="white", fg=TEAL).pack(side="right")
        self.preview = tk.Text(pane, height=2, width=1, wrap="char", font=(MONO, 10), fg=TEXT, bg=BG,
                               padx=8, pady=6, bd=0, state="disabled")
        bar = ttk.Scrollbar(pane, command=self.preview.yview)
        bar.pack(side="right", fill="y")
        self.preview.configure(yscrollcommand=bar.set)
        self.preview.pack(fill="x")

    def terminal(self, split):
        panel = tk.Frame(split, bg=DARK, height=212)
        panel.pack_propagate(False)
        split.add(panel, minsize=112, stretch="never")
        header = tk.Frame(panel, bg=NAVY, padx=14, pady=4)
        header.pack(fill="x")
        label(header, "运行日志", 10, "white", True).pack(side="left")
        self.status = label(header, "空闲", 10, MINT)
        self.status.pack(side="left", padx=18)
        self.stop_button = button(header, "■  停止", self.stop, bg="#35445a", fg="#ffb1a6")
        self.stop_button.pack(side="right")
        self.resume_button = button(header, "继续", self.resume, bg=NAVY, fg=MINT)
        self.resume_button.pack(side="right")
        self.pause_button = button(header, "暂停", self.pause, bg=NAVY, fg=MINT)
        self.pause_button.pack(side="right")
        button(header, "清空", self.clear, bg=NAVY, fg="#cddceb").pack(side="right")
        button(header, "复制日志", self.copy_log, bg=NAVY, fg="#cddceb").pack(side="right")
        self.log = tk.Text(panel, bg=DARK, fg="#dae6f1", bd=0, font=(MONO, 11), padx=15, pady=10,
                           wrap="char", state="disabled", selectbackground=TEAL)
        bar = ttk.Scrollbar(panel, command=self.log.yview)
        bar.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=bar.set)
        self.log.pack(fill="both", expand=True)
        for tag, color in (("ok", MINT), ("muted", "#a1b6ce"), ("error", "#ffae99")):
            self.log.tag_configure(tag, foreground=color)

    def scroll(self, event):
        area = self.viewer if self.group == OBSERVE else self.form
        if str(event.widget).startswith(str(area)) and not isinstance(event.widget, ttk.Combobox):
            area.canvas.yview_scroll(-int(event.delta / 120), "units")

    def select(self, group):
        self.home.pack_forget()
        self.tools.pack(fill="both", expand=True)
        self.group = group
        self.heading.configure(text=group)
        for key, item in self.nav.items():
            item.configure(bg="#235152" if key == group else NAVY, fg=MINT if key == group else "#cedae7")
        self.tasks.pack_forget()
        self.viewer.pack_forget()
        if group == OBSERVE:
            self.viewer.pack(fill="both", expand=True)
            if not self.job and not self.observation.pending:
                self.observation.refresh_windows()
            return
        self.tasks.pack(fill="both", expand=True)
        for widget in self.menu.winfo_children():
            widget.destroy()
        label(self.menu, f"任务列表   /   {len(GROUPS[group]):02}", 9, MUTED, True).pack(anchor="w", padx=16, pady=12)
        self.rows.clear()
        for task in GROUPS[group]:
            row = button(self.menu, task.title, lambda t=task: self.show(t), anchor="w")
            row.pack(fill="x", padx=8, pady=2, ipady=0)
            self.rows[task.command] = row
        self.show(self.active[group])

    def show(self, task: Task):
        self.task_windows = None
        self.active[self.group] = self.task = task
        for key, row in self.rows.items():
            row.configure(bg=LIGHT if key == task.command else "#fafdff",
                          fg=TEAL if key == task.command else TEXT)
        for widget in self.form.body.winfo_children():
            widget.destroy()
        box = tk.Frame(self.form.body, bg="white", padx=24, pady=17)
        box.pack(fill="x")
        box.columnconfigure(1, weight=1)
        header = tk.Frame(box, bg="white")
        header.grid(row=0, columnspan=3, sticky="ew")
        label(header, task.title, 14, bold=True).pack(side="left")
        if task.fields:
            button(header, "恢复默认", self.reset, bg="white", fg=MUTED).pack(side="right")
        hint = task.hint
        if task.command.startswith("train "):
            if TRAINER.is_file():
                hint += "  当前环境为 .venv-train。"
            elif task.command in ("train plan", "train check"):
                hint += "  未找到 .venv-train，本次仅检查主环境。"
            else:
                hint += "  尚未创建 .venv-train，请按采集与训练手册准备。"
        info = label(box, hint, 10, MUTED, wraplength=470, justify="left", anchor="w")
        self.task_hint = info
        info.bind("<Configure>", lambda e: info.configure(wraplength=max(e.width-5, 100)))
        info.grid(row=1, columnspan=3, sticky="ew", pady=(6, 14))
        basic = [f for f in task.fields if f.required or f.kind == "flag" or f.choices
                 or f.name in ("instruction", "goal", "output", "output-dir", "frame-index", "fps", "seed", "ticks")]
        extra = [f for f in task.fields if f not in basic]
        if task.command == "doctor":
            basic, extra = [], list(task.fields)
            info.configure(text="默认检查冒险岛 N 只读配置、知识包和训练依赖。可以直接运行。")
        if task.command in MAPLE_WINDOW_TASKS:
            self.task_windows = WindowBar(box, self)
            self.task_windows.grid(row=2, columnspan=3, sticky="ew", pady=(0, 10))
        first_demo = task.command == "demo" and ("demo", "key-preset") not in self.variables
        for i, field in enumerate(basic, start=3):
            self.add_field(box, field, i)
        if extra:
            details = tk.Frame(box, bg="white")
            details.columnconfigure(1, weight=1)

            def toggle():
                if details.winfo_manager():
                    details.grid_remove()
                    expand.configure(text="＋  高级设置")
                else:
                    details.grid(row=len(basic)+4, columnspan=3, sticky="ew")
                    expand.configure(text="－  收起高级设置")

            expand = button(box, "＋  高级设置", toggle, fg=TEAL, bg="white")
            expand.grid(row=len(basic)+3, columnspan=3, sticky="w", pady=4)
            for i, field in enumerate(extra):
                self.add_field(details, field, i)
        if first_demo:
            self.load_preferences("demo")
        self.form.canvas.yview_moveto(0)
        self.update_preview()
        self.refresh()

    def variable(self, field, command=None):
        key = command or self.task.command, field.name
        if key not in self.variables:
            var = tk.StringVar(self.root, self.worker_url if field == SERVER and self.worker_url else field.default)
            var.trace_add("write", lambda *_: self.field_changed(key))
            self.variables[key] = var
        return self.variables[key]

    def field_changed(self, key):
        if key == ("demo", "allow-admin-controls") and self.variables[key].get() != "1":
            self.demo_controls.close()
        if key == ("maple", "cloud") and self.variables[key].get() != "1":
            self.variables["maple", "web"].set("")
        elif key == ("maple", "web") and self.variables[key].get() == "1":
            self.variables["maple", "cloud"].set("1")
        self.update_preview()

    def add_field(self, parent, field: Field, row):
        var = self.variable(field)
        if field.kind == "flag":
            if self.task.command == "maple":
                section = {"resume": "任务选项", "cloud": "联网选项"}.get(field.name)
                if section:
                    label(parent, section).grid(row=row, column=0, sticky="w", padx=(0, 16))
                Switch(parent, field.label, var).grid(row=row, column=1, columnspan=2, sticky="w", pady=5)
                return
            ttk.Checkbutton(parent, text=field.label, variable=var, onvalue="1", offvalue="").grid(
                row=row, column=1, columnspan=2, sticky="w", pady=7)
            return
        label(parent, field.label + (" *" if field.required else "")).grid(row=row, column=0, sticky="w", padx=(0, 16))
        if field.choices:
            entry = ttk.Combobox(parent, textvariable=var, values=field.choices, state="readonly")
        else:
            entry = ttk.Entry(parent, textvariable=var)
        browse = field.kind in ("file", "files", "dir", "save", "outdir")
        entry.grid(row=row, column=1, sticky="ew", columnspan=1 if browse else 2, pady=5)
        if browse:
            button(parent, "浏览", lambda: self.pick(field)).grid(row=row, column=2, padx=(8, 0), pady=4)

    def pick(self, field):
        var = self.variable(field)
        path = ROOT / var.get().split("|")[0].strip()
        folder = path if path.is_dir() else path.parent
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        opts = {"parent": self.root, "initialdir": folder, "title": field.label}
        if field.kind in ("dir", "outdir"):
            value = filedialog.askdirectory(**opts, mustexist=field.kind == "dir")
        elif field.kind == "save":
            value = filedialog.asksaveasfilename(**opts, initialfile=path.name if var.get() else "")
        elif field.kind == "files":
            value = " | ".join(filedialog.askopenfilenames(**opts))
        else:
            value = filedialog.askopenfilename(**opts)
        if value:
            var.set(value)

    def values(self):
        return {f.name: self.variable(f).get() for f in self.task.fields}

    def reset(self):
        for field in self.task.fields:
            self.variable(field).set(self.worker_url if field == SERVER and self.worker_url else field.default)

    def command(self, validate=True):
        values = self.values()
        if "worker-url" in values and not values["worker-url"] and self.model_url():
            values["worker-url"] = self.model_url()
        argv = build_command(self.task, values, validate=validate)
        target = self.observation.target
        if self.task.command in MAPLE_WINDOW_TASKS and target and target.title == MAPLE_TITLE:
            argv += [f"--window-hwnd={target.hwnd}", f"--window-pid={target.pid}"]
        return argv

    def update_preview(self):
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        argv = self.command(False)
        self.preview.insert("end", display_command(argv))
        if self.task.command == "maple":
            observing = self.variables["maple", "scope"].get() == "observation"
            self.task_hint.configure(
                text="当前只观察，不会移动或练级。要练级，请把「可用范围」改为 training。" if observing else self.task.hint,
                fg=TEAL if observing else MUTED,
            )
            self.run_button.configure(text="▶   确认运行" if "--live-input" in argv else "▶   只读运行")
        elif self.task.command == "demo":
            self.run_button.configure(text="▶   开始采集")
        else:
            self.run_button.configure(text="▶   运行任务")
        self.preview.configure(state="disabled")

    def copy_command(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.preview.get("1.0", "end-1c"))
        self.write("命令已复制。\n", "muted")

    def copy_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.log.get("1.0", "end-1c"))

    def open_folder(self, folder):
        try:
            path = ROOT / folder
            path.mkdir(exist_ok=True)
            if os.name == "nt":
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            self.write(f"{exc}\n", "error")

    def write(self, text, tag=""):
        follow = self.log.yview()[1] >= .995
        self.log.configure(state="normal")
        self.log.insert("end", text, tag)
        if int(self.log.index("end-1c").split(".")[0]) > 5000:
            self.log.delete("1.0", "501.0")
        if follow:
            self.log.see("end")
        self.log.configure(state="disabled")

    def clear(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def model_url(self):
        model = self.observation.observer.model
        if model and model.process and model.process.poll() is None:
            return model.url
        return self.worker_url

    def toggle_model(self):
        model = self.observation.observer.model
        if self.job or self.observation.pending or not model:
            return
        if self.model_url():
            model.stop_process()
            self.write("已关闭工作台启动的视觉模型。\n", "muted")
            self.refresh()
            self.update_preview()
        else:
            self.write("正在加载本机视觉模型，请等待服务就绪…\n", "muted")
            self.observation.submit("model", model.ensure_url)

    def observer_state(self):
        if self.observation.pending:
            self.status.configure(text="正在处理 · 本机观察", fg=MINT)
        else:
            self.status.configure(text="空闲", fg=MINT)
            self.write(self.observation.status.cget("text") + "\n", "muted")
            self.update_preview()
        self.refresh()

    def refresh(self):
        obs = self.observation
        busy = self.job or obs.pending or self.closing
        self.home.refresh(busy)
        if self.task_windows:
            self.task_windows.refresh(busy)
        can_pause = self.job and self.job.agent and self.job.can_pause and not self.job.stopping
        self.pause_button.configure(state="normal" if can_pause else "disabled")
        self.resume_button.configure(state="normal" if self.paused and not busy else "disabled")
        self.run_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if self.job and (not self.job.live_input or self.job.agent)
                                   and not self.job.stopping else "disabled")
        obs.live_running = bool(self.job and self.job.observe)
        obs.busy_elsewhere = self.job is not None
        obs.refresh_buttons()
        ready = self.last_model_url = self.model_url()
        self.model_state.configure(text="外部服务" if self.worker_url else
                                   "●  127.0.0.1:8080" if ready else "○  未启动")
        self.model_button.configure(text="停止服务" if ready else "启动服务",
                                    state="disabled" if busy or self.worker_url else "normal")

    def run(self):
        if self.job or self.observation.pending or self.closing:
            return
        key = self.task.command
        try:
            if interpreter(key) == TRAINER and not TRAINER.is_file():
                raise ValueError("缺少训练环境 .venv-train。请参阅 docs/COLLECT_AND_TRAIN_GUIDE.md 第 0 步。")
            if key in MAPLE_WINDOW_TASKS:
                target = self.recapture()
                if not target or target.title != MAPLE_TITLE:
                    raise ValueError("请先选择 MapleStory N 窗口，再点击运行。")
                if target.minimized and key != "maple":
                    raise ValueError("请先还原 MapleStory N 窗口，再点击运行。")
                maple_window(self.observation.windows, target.hwnd, target.pid)
            argv = self.command()
        except ValueError as exc:
            self.write(f"无法运行「{self.task.title}」  {exc}\n", "error")
            self.log.see("end")
            return
        values = {k: v.strip() for k, v in self.values().items()}
        live = "--live-input" in argv
        continuous = (key == "maple" and live and values["scope"] == "training"
                      and int(values["seconds"] or "0") == 0)
        if key == "maple" and "--cloud" in argv:
            try:
                roles, endpoint = cloud_roles()
            except ManagerError as exc:
                self.write(str(exc) + "\n", "error")
                return
            notice = (f"将目标、文本战况与相关本地知识发送到 {urlsplit(endpoint).hostname}，可能产生费用。"
                      f"\nSol   {roles['sol']}     Luna   {roles['luna']}\n不上传截图。")
            if continuous:
                notice += "\n本次练级不限时，运行期间可能多次调用云端模型并产生费用。"
            if "--web" in argv:
                notice += f"\nResearch   {roles['research']} 可独立检索公开资料。"
            if not messagebox.askokcancel("允许本次云端调用", notice, default="cancel", parent=self.root):
                return
        if key == "maple":
            values["live-input"] = "1" if live else ""
        elif live:
            self.variables[key, "live-input"].set("")
        if self.task.confirm and (live or "live-input" not in self.values()):
            warning = self.task.confirm
            if "--stay-resident" in argv:
                warning += "\n失焦会松键并尝试切回游戏，前台稳定后自动继续。按 F12 停止。"
            elif live:
                warning += "\n按 F12 或切出目标窗口停止。"
            if key == "maple":
                warning += f"\n目标窗口  {target}\n任务  {values['instruction']}  ·  {values['scope']}"
                if continuous:
                    warning += "\n持续运行，血量和蓝量只作记录。请确认游戏内自动补给已就绪。"
            elif key == "demo":
                warning += f"\n目标窗口  {target}\n键位  {values['key-preset']}\n素材目录  {values['output-dir']}"
                if values.get("allow-admin-controls") == "1":
                    warning += ("\n访问被拒时按需申请管理员授权。同一游戏窗口可复用，关闭工作台或关闭授权开关后失效。"
                                "\n仅在录制期间检测指定游戏前台的预设快捷键与鼠标按钮。")
            if not messagebox.askokcancel(self.task.title, warning, default="cancel", parent=self.root):
                return
        if key in ("train smoke", "train run", "smoke", "maple") and self.model_url() and not self.worker_url:
            if not messagebox.askokcancel("释放显存", "此任务需要独立加载模型。关闭工作台启动的模型服务并继续？",
                                          parent=self.root):
                return
            self.toggle_model()
        if key in ("eval offline", "eval run-worker", "dataset export-sft"):
            existing = [values[name] for name in ("output", "save-predictions")
                        if values.get(name) and (ROOT / values[name]).is_file()]
            if existing and not messagebox.askokcancel("覆盖已有输出", "以下文件将被覆盖，是否继续？\n" + "\n".join(existing),
                                                       default="cancel", parent=self.root):
                return
        self.training_report.clear()
        self.launched = (key, values)
        self.launch(argv, self.task.title, target if key == "maple" else None)

        if key == "maple" and self.job:
            self.save_preferences(values)

    def start_live(self, window, *, preview_only=False):
        if self.job or self.observation.pending or self.closing:
            return
        args = cli("live-observe") + [
            "--config", "configs/ori2.yaml", "--game-overlay", "configs/maplestory_window_observe.yaml",
            "--scene-config", "configs/scenes/maplestory_n_generic.yaml", "--window-hwnd", str(window.hwnd),
            "--window-pid", str(window.pid), "--exact-title=" + window.title,
            "--ticks", "100000", "--duration-s", "86400", "--progress", "--control-stdin", "--preview-frames",
        ]
        if preview_only:
            args += ["--preview-only", "--interval-ms", "180"]
        if not preview_only and self.observation.goal.get().strip():
            args.append("--goal=" + self.observation.goal.get().strip())
        if not preview_only and self.model_url():
            args.extend(["--worker-url", self.model_url()])
        self.observation.clear()
        self.observation.message(f"请切回「{window.title}」并保持前台。")
        self.launched = None
        self.home.connection.configure(text=self.observation.status.cget("text"))
        self.launch(args, "实时预览" if preview_only else "实时观察", observe=True)

    def launch(self, argv, title, focus_target=None, *, observe=False):
        self.write(f"\n{time.strftime('%H:%M:%S')}   {title}\n", "ok")
        self.write(display_command(argv) + "\n", "muted")
        self.log.see("end")
        try:
            extra_env = None
            if focus_target is not None:
                # Request from the foreground UI, before the child starts loading the model.
                request_maple_foreground(focus_target)
                argv = [*argv, "--focus-requested" if "--stay-resident" in argv else "--no-auto-focus"]
                self.write("已请求将所选游戏切到前台，正在核对窗口和键盘焦点。\n", "muted")
            if "--record-gameplay" in argv and "--allow-admin-controls" in argv:
                extra_env = self.demo_controls.begin(self.root.winfo_id(), self.observation.target)
            self.job = Job(argv, title, observe=observe, extra_env=extra_env)
        except (OSError, ValueError) as exc:
            self.demo_controls.finish()
            self.home.connection.configure(text=f"无法启动，请检查 {argv[0]}。")
            self.write(f"无法启动  {exc}  请检查 {argv[0]}。\n", "error")
            return
        if self.job.live_input:
            notice = ("失焦后尝试自动切回游戏。按 F12 停止。" if "--stay-resident" in argv
                      else "请按 F12 或切出目标窗口停止，等待脚本完成释放。")
            self.write("真实输入已启用。" + notice + "\n", "error")
        self.refresh()

    def forward(self, key, values):
        """Pass successful output paths to their consumers for this session."""
        def put(cmd, name, value):
            field = next(f for f in TASKS[cmd].fields if f.name == name)
            self.variable(field, cmd).set(str(value))

        if key == "demo" and values.get("csv"):
            work = Path(values["output-dir"])
            put("dataset import-csv", "csv", values["csv"])
            put("dataset import-csv", "output-jsonl", Path(values["csv"]).with_suffix(".jsonl"))
            for cmd in ("dataset validate", "dataset freeze"):
                put(cmd, "root", work)
            self.write("已将待审核表填入「合并审核结果」。请先打开 CSV 完成人工审核。\n", "ok")
        elif key in ("dataset ingest-images", "dataset extract-video"):
            work = Path(values["output-dir"])
            session = values["session-id"]
            index = work / f"frame_index.{session}.{values['episode-id']}.json"
            put("dataset make-csv", "frame-index", index)
            stem = session if values["episode-id"] == "episode_001" else f"{session}_{values['episode-id']}"
            put("dataset make-csv", "output-csv", f"data/raw/csv/{stem}.csv")
            put("dataset make-csv", "id-prefix", stem + "_")
            put("dataset import-csv", "output-jsonl", work / "raw_samples.jsonl")
            for cmd in ("dataset validate", "dataset freeze"):
                put(cmd, "root", work)
        elif key == "dataset import-csv":
            for cmd in ("dataset validate", "dataset freeze"):
                put(cmd, "samples", values["output-jsonl"])
        elif key in ("train plan", "train check"):
            try:
                report = json.loads("".join(self.training_report))
            except ValueError:
                return
            if report.get("environment", report).get("ready_for_gpu_training") is False:
                self.status.configure(text="检查已完成 · GPU 训练未就绪", fg="#ffbd75")
                self.write("当前环境尚不能进行 GPU 训练，请检查训练依赖和 CUDA。\n", "error")
        elif key == "dataset freeze":
            for cmd in ("dataset export-sft", "eval run-worker", "train plan", "train smoke", "train run"):
                put(cmd, "curated-dir", values["output"])
            path = ROOT / values["output"] / "manifest.json"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            put("eval run-worker", "manifest-sha256", digest)
            self.write(f"请独立保存本次清单 SHA-256   {digest}\n", "ok")

    def pause(self):
        if self.job and self.job.agent and self.job.can_pause:
            self.job.stop(pause=True)
            self.refresh()

    def resume(self):
        if self.job or not self.paused or self.observation.pending:
            return
        task_id = next(reversed(self.paused))
        saved = self.paused[task_id]
        self.select("窗口任务")
        self.show(TASKS["maple"])
        for name, value in saved.items():
            self.variables["maple", name].set(value)
        self.variables["maple", "task-id"].set(task_id)
        self.variables["maple", "resume"].set("1")
        if saved["live-input"]:
            self.write(f"已载入暂停任务 {task_id}。请核对窗口和真实键鼠开关，再确认运行。\n", "muted")
        else:
            self.run()

    def remember_outcome(self, job, code):
        outcome = job.outcome
        if not outcome or not self.launched:
            return False
        task_id = outcome["task"]
        lost_focus = outcome.get("reason") in ("focus_lost", "keyboard_focus_lost")
        self.paused.pop(task_id, None)
        if code == 0 and outcome["status"] == "paused" and outcome["released"] is True:
            self.paused[task_id] = self.launched[1].copy()
            cause = "游戏已失焦，键鼠已释放。" if lost_focus else ""
            self.write(f"{cause}任务 {task_id} 已暂停，点击「继续」载入原配置。\n", "ok")
            return True
        if lost_focus or job.pausing:
            self.write("任务已结束，未保存可继续的计划。\n", "muted")
        return False

    def stop(self):
        if self.job:
            self.job.stop()
            self.refresh()

    def stop_live_task(self, event=None):
        job = self.job
        if job and job.live_input and job.agent and not job.stopping:
            self.write("已收到 F12，正在请求任务停止并释放键鼠。\n", "muted")
            self.stop()

    def finish(self, code):
        job, self.job = self.job, None
        self.demo_controls.finish()
        result = "已停止" if job.stopping else "已完成" if code == 0 else "失败"
        if job.live_input and job.outcome and job.outcome.get("released") is False:
            self.closing = False
            result = "未确认键鼠释放"
            self.write("任务已退出，未确认键鼠释放。请检查按键状态后再关闭工作台。\n", "error")
        elif job.agent and self.remember_outcome(job, code):
            result = "已暂停"
        elif job.agent and job.outcome and job.outcome.get("reason") in TASK_STOPS:
            result, detail = TASK_STOPS[job.outcome["reason"]]
            self.write(detail + "\n", "muted")
        elif job.agent and job.outcome and job.outcome.get("reason") == "observed" and code == 0:
            result = "只读完成 · 未发送键鼠"
        self.status.configure(text=f"{job.title} · {result}", fg=MINT if code == 0 or job.stopping else "#ffae99")
        self.write(f"\n{result}   退出码 {code}   耗时 {time.monotonic()-job.started:.1f} 秒\n",
                   "ok" if code == 0 else "error")
        if job.observe:
            detail = self.observation.result.cget("text")
            if detail.startswith("结束"):
                detail = detail.splitlines()[0]
            else:
                detail = "详情见运行日志"
            self.observation.message(f"{job.title}{result} · {detail}", error=code != 0 and not job.stopping)
            self.home.connection.configure(text=self.observation.status.cget("text"))
            self.home.show_preview(None)
        elif self.launched and code == 0 and (not job.stopping or self.launched[0] == "demo"):
            try:
                self.forward(*self.launched)
            except OSError as exc:
                self.write(f"读取产物失败  {exc}\n", "error")
        self.refresh()
        if self.after_preview and not self.closing:
            pending, self.after_preview = self.after_preview, None
            self.home.open_task(*pending)

    def poll(self):
        job = self.job
        # The host may be waiting for worker startup or model loading, outside
        # its normal foreground/F12 checks. Keep the workbench stop path live.
        watch_f12 = job and job.live_input and job.agent and not job.stopping
        if watch_f12 and _f12_down():
            self.stop_live_task()
        if not self.observation.pending and self.last_model_url != self.model_url():
            self.refresh()
            self.update_preview()
        if job:
            seconds = int(time.monotonic() - job.started)
            mode = job.phase or ("F12 停止" if job.live_input else "运行中")
            if job.stopping:
                mode = "正在暂停" if job.pausing else "正在停止"
            self.status.configure(text=f"{job.title} · {mode}   {seconds//60:02}:{seconds%60:02}", fg=MINT)
            if not job.stopping and not job.live_input and self.stop_button["state"] == "disabled":
                self.refresh()
            for _ in range(64):
                try:
                    event = job.events.get_nowait()
                except queue.Empty:
                    break
                if isinstance(event, int):
                    self.finish(event)
                    break
                if job.agent and event.startswith("{"):
                    try:
                        record = json.loads(event)
                        if {"task", "status", "reason", "released", "report"} <= record.keys():
                            job.outcome = record
                        if record.get("kind") == "task":
                            self.paused.pop(record["task"], None)
                        kind = record.get("kind")
                        if kind == "resident_exit" and job.outcome and record["reason"] != "pause":
                            job.outcome.update(status="closed", reason=record["reason"])
                        if kind == "demo_progress":
                            job.phase = f"已采集 {record['actions']} 次动作"
                            recent = record["recent"] or "暂无"
                            hits = record["counts"].get("primary_skill", 0)
                            event = (f"收到 {record['screen_frames']} 帧 · {record['actions']} 次动作 · "
                                     f"主攻 {hits} 次 · {record['frames']} 张操作前画面 · 最近动作 {recent}\n")
                        if kind == "demonstration" and self.launched and self.launched[0] == "demo":
                            self.launched[1]["csv"] = record["csv"]
                            if record["reason"] == "input_access_denied":
                                job.phase = "Windows 拒绝键盘访问"
                        if kind in ("plan", "help", "replan", "task", "end"):
                            job.can_pause = kind == "plan" or (kind == "task" and record.get("resumed"))
                            self.refresh()
                        job.phase = {"input_preflight": "键鼠自检", "loading_model": "加载 Qwen",
                                     "waiting_focus": "等待游戏前台",
                                     "task": "核对场景", "plan": "执行计划", "help": "Manager 决策中",
                                     "replan": "Manager 重新规划",
                                     "end": "收尾中"}.get(kind, job.phase)
                        label = {"input_preflight":"已确认游戏前台，正在检查键鼠子进程",
                                 "loading_model":"正在加载本机 Qwen", "waiting_focus":"请手动切回所选游戏窗口",
                                 "task":"任务开始", "observation":"只观察 · 画面结果", "dispatch":"接手模型", "gap":"知识缺口", "help":"提交 Manager 决策", "plan":"计划修订",
                                 "replan":"Manager 重新规划",
                                 "research":"后台检索", "summary":"任务总结", "end":"输入已停止",
                                 "feedback":"战况", "choice":"Qwen 决策", "discard":"已废弃"}.get(record.get("kind"))
                        if kind == "waiting_focus" and record.get("resident"):
                            label = "已松键，等待游戏恢复前台"
                        elif kind == "resident_hold":
                            job.phase = "等待人工处理"
                            label = "任务常驻，输入暂停，按 F12 退出"
                        elif kind == "window_recaptured":
                            label = "已重新捕获原游戏窗口"
                        elif kind == "focus_requested":
                            label = "已请求自动前置"
                        elif kind == "focus_restored":
                            label = "已回到游戏，重新核对画面"
                            job.outcome = None
                        if label:
                            event = label + "  " + event
                    except (ValueError, KeyError, TypeError):
                        pass
                if job.observe:
                    try:
                        event = self.observation.live_event(event)
                        self.home.connection.configure(text=self.observation.status.cget("text"))
                    except (ValueError, OSError, tk.TclError):
                        event = "无法显示当前帧。\n"
                if self.launched and self.launched[0] in ("train check", "train plan"):
                    self.training_report.append(event)
                if event:
                    self.write(event)
        if self.closing and not self.job:
            self.demo_controls.close()
            self.observation.close()
            return
        self.timer = self.root.after(20 if watch_f12 else 80, self.poll)

    def close(self):
        if self.closing:
            return
        if self.job:
            if self.job.live_input and not self.job.agent:
                messagebox.showinfo("任务运行中", "请按 F12 停止，待键鼠释放后关闭工作台。", parent=self.root)
                return
            if self.job.live_input:
                self.write("正在停止任务，等待键鼠释放和任务退出后关闭工作台。\n", "muted")
            elif not messagebox.askokcancel("退出工作台", "停止当前任务并退出？未完成的输出可能不完整。",
                                           default="cancel", parent=self.root):
                return
            self.closing = True
            self.stop()
        else:
            self.closing = True
            self.root.after_cancel(self.timer)
            self.demo_controls.close()
            self.observation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", help="Reuse an existing loopback Worker")
    args = parser.parse_args()
    if args.worker_url:
        try:
            LlamaCppWorkerClient(url=args.worker_url)
        except (ValueError, WorkerError) as exc:
            parser.error(str(exc))
    if sys.platform == "win32":
        enable_per_monitor_dpi_awareness()
    root = tk.Tk()
    app = Workbench(root, args.worker_url)
    if sys.platform == "win32":
        root.after(150, app.focus_at_startup)
    root.mainloop()


if __name__ == "__main__":
    main()
