"""Desktop task catalogue. Values become individual argv entries, never shell code."""
from __future__ import annotations

import math
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
RUNTIME = ROOT / ".venv" / PYTHON
TRAINER = ROOT / ".venv-train" / PYTHON


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    default: str = ""
    kind: str = "text"
    required: bool = False
    choices: tuple[str, ...] = ()


def choice(name, label, *items):
    return Field(name, label, items[0], choices=items)


@dataclass(frozen=True)
class Task:
    command: str
    title: str
    hint: str
    fields: tuple[Field, ...] = ()
    confirm: str = ""


CONFIG = Field("config", "运行配置", "configs/ori2.yaml", "file", True)
DATASET = Field("dataset-config", "训练配置", "configs/dataset_500.yaml", "file", True)
OVERLAYS = (Field("game-overlay", "游戏配置", kind="file"), Field("hardware-overlay", "硬件配置", kind="file"))
PROFILE = Field("game-profile", "知识包", "games/maplestory_n/profile.yaml", "file", True)
PRESET = Field("key-preset", "键位预设", kind="file")
CURRENT = Field("key-preset", "当前键位", "data/keybindings/current.yaml"
                if (ROOT / "data/keybindings/current.yaml").is_file() else "", "file")
KNOWLEDGE = (Field("game-profile", "知识包", kind="file"), PRESET, Field("knowledge-sha256", "知识包 SHA-256"))
SCENE = Field("scene-config", "场景配置", kind="file")
GOAL = Field("goal", "任务目标", "到达目标平台并站稳", required=True)
IMAGE = Field("image", "截图文件", kind="file", required=True)
INDEX = Field("frame-index", "帧索引", "data/raw/work/frame_index.json", "file", True)
WORK = "data/raw/work"
SESSION = (
    Field("output-dir", "素材目录", WORK, "outdir", True),
    Field("session-id", "会话 ID", "session_01", required=True),
    Field("episode-id", "片段 ID", "episode_001", required=True),
    Field("source-group-id", "原始来源组"),
)
SAMPLES = Field("samples", "样本 JSONL", WORK + "/raw_samples.jsonl", "file", True)
SOURCE = (SAMPLES, Field("root", "素材目录", WORK, "dir", True))
CURATED = Field("curated-dir", "冻结数据集", "data/curated/v1", "dir", True)
SEED = Field("seed", "随机种子", "37", "int")
KEYS = (IMAGE, Field("key-preset", "键位文件", "data/keybindings/current.yaml", "file", True))
REFERENCE = "data/keybindings/reference.npz"
TRAIN = (DATASET, CURATED, Field("image-root", "图像镜像目录", kind="dir"))
TRAIN_OUTPUT = Field("output-dir", "输出目录", kind="outdir")
MODEL = (Field("run-id", "实验 ID", "baseline_val_v1"), Field("model-label", "模型标签", "qwen_baseline"))
SERVER = Field("worker-url", "本机模型地址", "http://127.0.0.1:8080/v1/chat/completions")
MAPLE = (Field("instruction", "任务指令", "在当前地图练级", required=True),
         choice("scope", "可用范围", "training", "navigation", "observation"),
         Field("seconds", "时限 / 秒（练级 0 不限）", "0", "int"), Field("focus-timeout", "前台等待 / 秒", "30", "int"),
         Field("task-id", "任务 ID"), Field("resume", "恢复匹配的暂停任务", "1", "flag"),
         Field("pause-on-limit", "到时暂停，保留计划", "1", "flag"),
         Field("stay-resident", "练级失焦后自动前置并继续", "1", "flag"),
         Field("live-input", "真实键鼠", "1", "flag"),
         Field("cloud", "启用 Sol 与 Luna 云端文本规划", "1", "flag"),
         Field("web", "允许 Research 检索公开资料", "", "flag"),
         Field("character", "本地角色代号", "local_main", required=True), PROFILE,
         Field("key-preset", "键位预设", "data/keybindings/current.yaml", "file", True))
MAPLE_DEFAULTS = {field.name: field.default for field in MAPLE}
INPUT = Field("live-input", "本次启用真实键鼠", kind="flag")
GPU = "本次会加载基础模型，可能下载权重并长时间占用 GPU。请确认输出位置并关闭占用显存的程序。"

DOCTOR = (
    CONFIG, DATASET, Field("game-overlay", "游戏配置", "configs/maplestory_window_observe.yaml", "file"),
    Field("hardware-overlay", "硬件配置（默认基础配置）", kind="file"),
    Field("game-profile", "知识包", PROFILE.default, "file"),
    Field("key-preset", "键位预设", "data/keybindings/current.yaml" if (ROOT / "data/keybindings/current.yaml").is_file()
          else "", "file"),
    Field("knowledge-sha256", "知识包哈希（可选）"),
)

GROUPS = {
    "脚本运行": (
        Task("doctor", "环境检查", "检查项目配置、运行环境与训练依赖。不会调用模型或发送输入。",
             DOCTOR),
        Task("run", "离线回放", "留空帧索引可运行内置演示。使用 llama-cpp 前请先启动本机模型。",
             (choice("worker", "决策方式", "rule", "llama-cpp"), Field("ticks", "运行步数", "4", "int"),
              Field("frame-index", "帧索引", kind="file"), GOAL, CONFIG, *OVERLAYS, SCENE,
              Field("log-file", "事件日志", kind="save"), SERVER, *KNOWLEDGE)),
        Task("sim input-variation", "输入仿真", "对比固定节奏与有界变化，全程使用 FakeInput。", (SEED,)),
        Task("capture-check", "采集检查", "检查主屏指定区域的 DXGI 采集。坐标依次为左、上、右、下。",
             (Field("region", "采集坐标", "0 0 320 240", "region", True), Field("timeout", "超时 / 秒", "5", "float"))),
        Task("smoke", "视觉模型自检", "用合成图片检查本机推理速度。输出目录需为新路径。",
             (Field("output-dir", "报告目录", "reports/worker-smoke", "outdir", True),
              Field("runtime-replay", "附加合成视频回放", kind="flag"))),
    ),
    "数据处理": (
        Task("demo", "玩家示范采集", "切回游戏后手动操作。按 F12、回车或切出窗口结束，自动生成待审核表。",
             (Field("goal", "示范目标", MAPLE_DEFAULTS["instruction"], required=True),
              Field("key-preset", "键位预设", MAPLE_DEFAULTS["key-preset"], "file", True),
              Field("allow-admin-controls", "访问被拒时申请管理员授权（本次工作台内同一游戏窗口复用）", "1", "flag"),
              Field("seconds", "时限 / 秒", "180", "int", True),
              Field("output-dir", "素材目录", WORK, "outdir", True),
              Field("focus-timeout", "前台等待 / 秒", "30", "int"), PROFILE, DATASET),
             "将本地保存预设中的游戏快捷键、鼠标按钮与点击位置、按下和松开时间及操作前的游戏画面。"
             "请先关闭聊天、登录和敏感窗口。采集期间请勿输入文字。按 F12、回车、聊天键或切出游戏结束。"),
        Task("dataset extract-video", "视频抽帧", "同一原始会话的片段共用来源组。只填写已验证的时钟偏移。",
             (Field("video", "视频文件", kind="file", required=True), *SESSION,
              Field("fps", "每秒采样帧数", "1.0", "float"), Field("max-frames", "最多帧数", kind="int"),
              Field("pts-to-mono-offset-ms", "时钟偏移 / ms", kind="int"))),
        Task("dataset ingest-images", "导入截图", "缺少真实采集时间的截图可以登记，不能用于正式标注。",
             (Field("source-dir", "截图目录", kind="dir", required=True), *SESSION,
              Field("capture-times-json", "时间映射 JSON", kind="file"))),
        Task("dataset make-csv", "生成标注表", "用 Excel 或 WPS 逐帧审核安全性、候选与答案。每个会话使用不同的 ID 前缀。",
             (INDEX, Field("output-csv", "标注表", "data/raw/csv/session_01.csv", "save", True),
              Field("id-prefix", "ID 前缀", "session_01_", required=True), GOAL, SCENE)),
        Task("dataset import-csv", "合并审核结果", "可多选文件，路径用 | 分隔。只导入通过人工审核的记录。",
             (Field("csv", "审核表 CSV", kind="files", required=True),
              Field("output-jsonl", "样本 JSONL", SAMPLES.default, "save", True))),
        Task("dataset validate", "校验样本", "检查图像、标签、候选与样本 ID。", SOURCE),
        Task("dataset freeze", "冻结数据集", "按来源分组去重与划分，至少需要三个独立来源组。请使用新的输出路径。",
             (*SOURCE, Field("output", "冻结目录", CURATED.default, "outdir", True), SEED)),
        Task("dataset export-sft", "导出 SFT", "将指定划分导出为视觉训练 JSONL。输出应放在冻结目录以外。",
             (CURATED, choice("split", "数据划分", "train", "validation", "test"),
              Field("output", "导出文件", "data/sft/train.jsonl", "save", True), *KNOWLEDGE)),
    ),
    "模型训练": (
        Task("train check", "训练环境检查", "核对 CUDA、显存与训练库。请以日志中的 ready_for_gpu_training 为准。"),
        Task("train plan", "生成训练计划", "核对冻结数据、超参数与模型版本，不启动训练。",
             (*TRAIN, choice("mode", "训练模式", "smoke", "full"), *KNOWLEDGE)),
        Task("train smoke", "小步试训", "按配置试训 20–50 步，检查损失、显存与重载。输出留空时自动生成目录。",
             (*TRAIN, TRAIN_OUTPUT, *KNOWLEDGE), GPU),
        Task("train run", "LoRA 训练", "使用干净的基础模型开始训练。输出留空时自动生成目录，完成后检查 run_manifest.json。",
             (*TRAIN, TRAIN_OUTPUT, *KNOWLEDGE), GPU),
    ),
    "模型评估": (
        Task("eval image", "单图推理", "用一张离线截图测试候选选择。地址留空时按需启动本机模型。",
             (IMAGE, Field("scene-config", "场景配置", "configs/scenes/maplestory_n_generic.yaml", "file", True),
              GOAL, Field("worker-url", "本机模型地址"), *KNOWLEDGE)),
        Task("eval run-worker", "冻结集评估", "先启动本机模型，再选择验证集或测试集。正式实验请填入冻结时保存的哈希。",
             (CURATED, choice("split", "数据划分", "validation", "test"), Field("manifest-sha256", "清单 SHA-256"),
              Field("require-experiment-500", "严格校验 500 条实验", kind="flag"), *MODEL,
              Field("output", "评估报告", "reports/baseline_val_v1.md", "save"),
              Field("save-predictions", "预测记录", "reports/baseline_val_preds.jsonl", "save"),
              SERVER, Field("worker-model", "模型别名", "game-worker"), Field("deadline-ms", "超时 / ms", "900", "int"),
              *KNOWLEDGE)),
        Task("eval offline", "离线评分", "对照样本与已有预测计算指标，不调用模型。",
             (SAMPLES, Field("predictions", "预测 JSONL", kind="file", required=True), *MODEL,
              Field("split-name", "数据划分", "validation"), Field("output", "评估报告", "reports/offline.md", "save"))),
    ),
    "知识与键位": (
        Task("knowledge validate", "校验知识包", "检查配置引用、上下文预算和待校准项目。", (PROFILE, CURRENT)),
        Task("knowledge preview", "预览上下文", "按角色查看模型将收到的知识片段。",
             (PROFILE, CURRENT, choice("role", "角色", "manager", "worker"), Field("scene-id", "场景 ID", "maplestory_n_generic"),
              Field("candidate-skill", "候选技能", "primary_skill"))),
        Task("knowledge diff-keys", "对比键位截图", "选择新的快捷键设置截图，检查与现有基准的差异。",
             (*KEYS, Field("reference", "对照文件", REFERENCE, "file", True))),
        Task("knowledge calibrate-keys", "标定键位基准", "从已审核的截图与现有预设生成新对照文件。已有基准不会被覆盖。",
             (*KEYS, Field("reference", "新对照文件", REFERENCE, "save", True))),
        Task("knowledge check-feedback", "复核任务反馈", "按时间从早到晚选择报告，路径用 | 分隔。",
             (Field("report", "任务报告", kind="files", required=True),)),
    ),
    "窗口任务": (
        Task("maple", "冒险岛 N 任务", "练级默认失焦松键，尝试自动切回游戏继续。按 F12 结束。", MAPLE,
             "确认后将尝试还原并激活所选游戏窗口，按授权范围移动、跳跃、使用快捷键或点击任务提示。请核对角色和键位。"),
        Task("manual", "手动移动检查", "按脚本提示手动按一次右方向键。只观察画面反馈，不发送输入。"),
        Task("input", "独立键鼠自检", "默认只检查 Python 3.13 及输入服务。启用输入后，请保持测试窗口在前台。", (INPUT,),
             "将向专用测试窗口发送左右方向键，移动鼠标并单击一次。"),
        Task("music", "网易云音乐检查", "默认只检查窗口。实测需要 1321 × 940 的浅色窗口及空白搜索框。", (INPUT,),
             "将点击网易云音乐搜索框，输入“晴天”并回车。"),
    ),
}
TASKS = {task.command: task for tasks in GROUPS.values() for task in tasks}
HOSTS = {"input": "input_host", "maple": "maple_host", "manual": "maple_manual_check", "music": "check_cloudmusic",
         "demo": "maple_demonstration"}
MAPLE_WINDOW_TASKS = ("maple", "manual", "demo")


def interpreter(command: str) -> Path:
    if command.startswith("train ") and (TRAINER.is_file() or command in ("train run", "train smoke")):
        return TRAINER
    if RUNTIME.is_file() or os.name == "nt":
        return RUNTIME
    return Path(sys.executable)


def cli(command: str) -> list[str]:
    return [str(interpreter(command)), "-X", "utf8", "-u", "-m", "game_agent_harness", *command.split()]


def build_command(task: Task, values: dict[str, str], *, validate: bool = True) -> list[str]:
    key = task.command
    if key in HOSTS:
        args = ["py.exe", "-3.13", "-I"]
        if key != "music":
            args.append("-S")
        args.extend(["-B", "-X", "utf8", "-u", f"scripts/{HOSTS[key]}.py"])
        if key == "maple":
            values = {**MAPLE_DEFAULTS, **values}
            args.append("--control-stdin")
            if validate and values.get("web") == "1" and values.get("cloud") != "1":
                raise ValueError("联网检索需要先启用云端规划。")
        if key == "manual":
            args.append("--observe-right-once")
        if key == "demo":
            args.extend(["--record-gameplay", "--control-stdin"])
        if key in ("input", "music") and values.get("live-input") != "1":
            args.append("--preflight")
    elif key == "smoke":
        args = [str(interpreter(key)), "-X", "utf8", "-u", "-m", "scripts.local_worker_smoke"]
    else:
        args = cli(key)
        if key == "knowledge diff-keys":
            args.append("--summary")
    for field in task.fields:
        value = values.get(field.name, field.default).strip()
        if not value:
            if validate and field.required:
                raise ValueError(f"请填写「{field.label}」。")
            continue
        option = "--" + field.name
        if field.kind == "flag":
            if key == "maple" and field.name == "stay-resident" and (
                values.get("scope") != "training" or values.get("live-input") != "1"
            ):
                continue
            if key == "maple" and field.name == "live-input" and values.get("scope") not in ("navigation", "training"):
                continue
            if value == "1":
                args.append(option)
            continue
        if field.kind in ("region", "files"):
            parts = value.split() if field.kind == "region" else [x.strip() for x in value.split("|") if x.strip()]
            if validate:
                if field.kind == "region":
                    if len(parts) != 4 or any(not x.isdecimal() for x in parts):
                        raise ValueError("采集坐标需要 4 个非负整数。")
                elif not parts or any(x.startswith("-") or not (ROOT / x).is_file() for x in parts):
                    raise ValueError(f"请检查「{field.label}」中的文件路径。")
            args.extend([option, *parts])
            continue
        if validate:
            if field.choices and value not in field.choices:
                raise ValueError(f"请检查「{field.label}」的选项。")
            if field.kind in ("int", "float"):
                try:
                    if field.kind == "int":
                        int(value)
                    elif not math.isfinite(float(value)):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"请检查「{field.label}」的数值。") from None
            if field.kind == "file" and not (ROOT / value).is_file():
                raise ValueError(f"找不到「{field.label}」文件 {value}")
            if field.kind == "dir" and not (ROOT / value).is_dir():
                raise ValueError(f"找不到「{field.label}」目录 {value}")
        args.append(f"{option}={value}")
    return args


def display_command(argv: list[str]) -> str:
    if os.name == "nt":
        exe = Path(argv[0])
        if exe.is_relative_to(ROOT):
            argv = [".\\" + str(exe.relative_to(ROOT)), *argv[1:]]
        return "& " + " ".join(part if all(c.isalnum() or c in r".\/_-" for c in part)
                               else "'" + part.replace("'", "''") + "'" for part in argv)
    return shlex.join(argv)
